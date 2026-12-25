"""
experiments/temporal_eligibility_counterfactual/run_counterfactual_experiments.py

Phase 2 & Phase 3 — Isolated Counterfactual Temporal-Eligibility Experimental Pipeline.

Compares:
  - Config A (`opening_time_baseline`):
      Exact replica of existing opening-time-only eligibility (`created_at < query_ts`,
      with `closed_at < query_ts` only for `fix_time`).
  - Config B (`strict_completion_time`):
      Enforces strict completion-time eligibility consistently across Stage-1 retrieval,
      developer experience, component/domain experience, recency features (30d/90d/recency_days),
      fix-time features, LTR training candidate construction, and baselines:
        * Mozilla Firefox, Mozilla Core, Thunderbird: exact joint raw MSR 2013
          `resolution.json` + `bug_status.json` as-of-query eligibility (`when < query_ts`).
        * Eclipse IDE: clearly labelled `conservative_csv_changed_proxy`
          (`created_at < query_ts AND closed_at < query_ts`; NOT an exact resolution event).
  - Config B-8184-Control (Mozilla Core sensitivity control):
      Isolates Bug #8184's incomplete 1999 bulk-reassignment `NEW` tail to determine
      whether Bug #8184 materially affects final Mozilla Core test results.

Strict safeguards:
- NEVER modifies `results/canonical_results.json`, `tables/`, `figures/`, `models/`,
  `data/`, `src/`, or official manuscript PDFs.
- NEVER reuses stale LTR or Transformer checkpoints: rebuilds every embedding matrix,
  candidate pool, feature matrix, and model strictly from scratch (`seed=42`).
- Requires `--msr-dir` explicitly and fails closed if any required MSR JSON is missing.
- Records exact SHA-256 hashes of source scripts, datasets, redacted raw MSR inputs,
  and freshly trained model artifacts; verifies zero local machine paths before writing.

Usage:
    python experiments/temporal_eligibility_counterfactual/run_counterfactual_experiments.py \
        --msr-dir msr2013-bug_dataset-master/msr2013-bug_dataset-master/data/v02/mozilla \
        --include-transformer thunderbird
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.dataset_utils import (
    DATASETS,
    apply_holm_bonferroni,
    compute_conditional_ranking_metrics,
    fold_stratified_paired_bootstrap_top1_and_mrr,
    load_canonical_split,
    mcnemar_test,
    paired_bootstrap_top1_and_mrr,
)
from src.loaders.base import build_developers_for_subset
from src.models.alkhazi_ltr import ALKHAZI_FEATURE_NAMES
from src.models.assigner import PROTOTYPE_SENTENCES, load_offline_sentence_transformer
from src.models.ltr_trainer import LTRTrainer
from src.models.transformer_classifier import TransformerBugClassifier

from experiments.temporal_eligibility_counterfactual.independent_discrepancy_reproduction import (
    REDACTED_MSR_LABEL,
    check_privacy_clean,
    git_head_sha,
    sha256_file,
)
from experiments.temporal_eligibility_counterfactual.temporal_eligibility import (
    RawMSRCache,
    TemporalEligibilitySchedule,
    build_eclipse_conservative_schedule,
    build_mozilla_strict_completion_schedule,
    build_opening_time_schedule,
)

SCRIPT_VERSION = "1.0.0-counterfactual-phase23"
GLOBAL_SEED = 42
DS_KEYS = ["eclipse", "firefox", "core", "thunderbird"]
BENEFIT_COLS = {0, 2, 4, 5}
CAT_A = [0, 1, 2, 3, 4, 5]
CAT_B = [6, 7, 8, 9]
CAT_C = [10, 11, 12]
CAT_D = [13, 14, 15, 16, 17, 18]

LTR_FEATURE_NAMES_19 = [
    "experience", "fix_time", "success_rate", "workload", "domain_skill", "knn_affinity",
    "component_match", "num_past_bugs_fixed", "cosine_sim_max", "cosine_sim_mean",
    "severity_is_critical", "severity_is_normal", "severity_is_minor",
    "proto_experience", "proto_fix_time", "proto_success_rate",
    "proto_workload", "proto_domain_skill", "proto_knn_affinity",
]
LTR_FEATURE_NAMES_22 = LTR_FEATURE_NAMES_19 + [
    "recent_activity_30d", "recent_activity_90d", "recency_days"
]

PROTO_TEXTS = list(PROTOTYPE_SENTENCES)


def set_all_seeds(seed: int = GLOBAL_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def hash_xgb_model(model: xgb.XGBRanker) -> str:
    """Compute exact SHA-256 of an XGBRanker JSON serialization via isolated temp file."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.json"
        model.save_model(str(p))
        return sha256_file(p)


def metrics_with_lists(rankings_per_bug: list[list[int]], eval_bugs: list, resolutions: dict) -> dict[str, Any]:
    n = len(eval_bugs)
    top1_hits: list[int] = []
    top3_hits: list[int] = []
    top5_hits: list[int] = []
    rr_list: list[float] = []
    for bug, ranked in zip(eval_bugs, rankings_per_bug):
        actual = resolutions[bug.id]
        top1_hits.append(1 if ranked and ranked[0] == actual else 0)
        top3_hits.append(1 if actual in ranked[:3] else 0)
        top5_hits.append(1 if actual in ranked[:5] else 0)
        try:
            rr_list.append(1.0 / (ranked.index(actual) + 1))
        except ValueError:
            rr_list.append(0.0)
    return {
        "n": n,
        "top1": round(sum(top1_hits) / max(n, 1) * 100.0, 2),
        "top3": round(sum(top3_hits) / max(n, 1) * 100.0, 2),
        "top5": round(sum(top5_hits) / max(n, 1) * 100.0, 2),
        "mrr": round(float(np.mean(rr_list)), 4) if rr_list else 0.0,
        "top1_hits": top1_hits,
        "rr_list": rr_list,
        "rankings_per_bug": rankings_per_bug,
    }


def strip_eval_lists(m: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in m.items() if k not in ("top1_hits", "rr_list", "rankings_per_bug")}


# ---------------------------------------------------------------------------
# Precomputed Fast Developer Index & Shared Eligibility-Aware Feature Engine
# ---------------------------------------------------------------------------

class EligibilityAwareCorpusIndex:
    """
    Holds precomputed dense/sparse representations, per-developer index arrays,
    and integer-encoded component/product IDs for a `train_bugs` corpus so that
    Config A and Config B execute identical feature formulas differing ONLY by
    the supplied `TemporalEligibilitySchedule`.
    """

    def __init__(
        self,
        train_bugs: list,
        train_devs: list,
        resolutions: dict,
        dense_embs: np.ndarray,
        sparse_mat,
        tfidf_vec: TfidfVectorizer,
        proto_vecs: np.ndarray,
    ) -> None:
        self.train_bugs = train_bugs
        self.train_devs = train_devs
        self.dev_by_id = {d.id: d for d in train_devs}
        self.dev_id_set = set(self.dev_by_id.keys())
        self.resolutions = resolutions
        self.n_train = len(train_bugs)

        self.dense = dense_embs.astype(np.float32, copy=False)
        self.dense_norm = self.dense / np.maximum(np.linalg.norm(self.dense, axis=1, keepdims=True), 1e-9)
        self.sparse = sparse_mat
        self.tfidf = tfidf_vec
        self.proto_vecs = proto_vecs
        self.proto_scores_all = ((cosine_similarity(self.dense, proto_vecs) + 1.0) / 2.0).astype(np.float64)

        valid_fts = [
            float(getattr(b, "fix_time_hours", 24.0))
            for b in train_bugs
            if float(getattr(b, "fix_time_hours", 0.0)) > 0.0
        ]
        self.default_fix_time = float(np.median(valid_fts)) if valid_fts else 24.0

        # Integer encode modules & products for ultra-fast vectorized counting
        comp_to_id: dict[str, int] = {}
        prod_to_id: dict[str, int] = {}
        self.bug_comp_id = np.empty(self.n_train, dtype=np.int32)
        self.bug_prod_id = np.empty(self.n_train, dtype=np.int32)
        self.bug_res_dev = np.full(self.n_train, -1, dtype=np.int64)
        self.bug_ft = np.empty(self.n_train, dtype=np.float64)
        self.bug_created = np.empty(self.n_train, dtype=np.float64)

        dev_idxs: dict[int, list[int]] = {}
        for i, b in enumerate(train_bugs):
            c = b.module
            if c not in comp_to_id:
                comp_to_id[c] = len(comp_to_id)
            self.bug_comp_id[i] = comp_to_id[c]

            p = getattr(b, "product", "") or ""
            if p not in prod_to_id:
                prod_to_id[p] = len(prod_to_id)
            self.bug_prod_id[i] = prod_to_id[p]

            did = resolutions.get(b.id)
            if did is not None:
                self.bug_res_dev[i] = int(did)
                dev_idxs.setdefault(int(did), []).append(i)
            self.bug_ft[i] = float(getattr(b, "fix_time_hours", 24.0))
            self.bug_created[i] = float(getattr(b, "created_at", 0.0))

        self.comp_to_id = comp_to_id
        self.prod_to_id = prod_to_id
        self.dev_ids_sorted = sorted(dev_idxs.keys())

        self.dev_idx_arr: dict[int, np.ndarray] = {}
        self.dev_created_arr: dict[int, np.ndarray] = {}
        self.dev_ft_arr: dict[int, np.ndarray] = {}
        self.dev_comp_arr: dict[int, np.ndarray] = {}
        self.dev_prod_arr: dict[int, np.ndarray] = {}
        for did, idxs in dev_idxs.items():
            arr = np.array(idxs, dtype=np.int32)
            self.dev_idx_arr[did] = arr
            self.dev_created_arr[did] = self.bug_created[arr]
            self.dev_ft_arr[did] = self.bug_ft[arr]
            self.dev_comp_arr[did] = self.bug_comp_id[arr]
            self.dev_prod_arr[did] = self.bug_prod_id[arr]

    def get_dev_stats(
        self,
        did: int,
        query_comp_id: int,
        query_prod_id: int,
        query_ts: float,
        elig_mask: np.ndarray,
        ft_mask: np.ndarray,
    ) -> tuple[np.ndarray, float, float, float, bool, float, float, float, float, float]:
        """
        Compute exact developer temporal attributes strictly over bugs passing `elig_mask`
        (and `ft_mask` for `fix_time`):
        Returns:
          (valid_indices, exp, ft, ds, comp_match, comp_cnt, prod_cnt, c30, c90, recency_days)
        """
        idx_arr = self.dev_idx_arr.get(did)
        if idx_arr is None or len(idx_arr) == 0:
            return (np.empty(0, dtype=np.int32), 0.0, self.default_fix_time, 50.0, False, 0.0, 0.0, 0.0, 0.0, 3650.0)

        v_sub = elig_mask[idx_arr]
        valid_indices = idx_arr[v_sub]
        exp = float(len(valid_indices))

        f_sub = ft_mask[idx_arr]
        if f_sub.any():
            ft = float(self.dev_ft_arr[did][f_sub].mean())
        else:
            ft = self.default_fix_time

        if len(valid_indices) > 0:
            v_comps = self.dev_comp_arr[did][v_sub]
            n_comps = int(len(np.unique(v_comps)))
            ds = min(100.0, 50.0 + n_comps * 10.0)
            comp_cnt = float(np.sum(v_comps == query_comp_id)) if query_comp_id >= 0 else 0.0
            comp_match = comp_cnt > 0.0

            v_prods = self.dev_prod_arr[did][v_sub]
            prod_cnt = float(np.sum(v_prods == query_prod_id)) if query_prod_id >= 0 else 0.0

            v_cr = self.dev_created_arr[did][v_sub]
            c30 = float(np.sum(v_cr >= query_ts - 30.0 * 86400.0))
            c90 = float(np.sum(v_cr >= query_ts - 90.0 * 86400.0))
            recency_days = max(0.0, (query_ts - float(v_cr.max())) / 86400.0)
        else:
            ds = 50.0
            comp_cnt = 0.0
            comp_match = False
            prod_cnt = 0.0
            c30 = 0.0
            c90 = 0.0
            recency_days = 3650.0

        return (valid_indices, exp, ft, ds, comp_match, comp_cnt, prod_cnt, c30, c90, recency_days)

    def build_ltr_training_data(
        self,
        schedule: TemporalEligibilitySchedule,
        *,
        k: int = 20,
        alpha: float = 0.5,
        batch_size: int = 512,
    ) -> dict[str, Any]:
        """
        Replay Stage-1 + candidate feature extraction for all `train_bugs` under `schedule`,
        producing BOTH the 22-dim feature matrix (first 19 cols == canonical 19-dim) AND
        row-key provenance `(bug_idx, dev_id)` for exact Config A vs. Config B feature diffing!
        """
        n = self.n_train
        w_d = float(alpha)
        w_s = 1.0 - w_d

        all_feats: list[list[float]] = []
        all_labels: list[float] = []
        row_keys: list[tuple[int, int]] = []
        group_bug_idxs: list[int] = []
        groups: list[int] = []
        skipped = 0

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            sim_d = self.dense_norm[start:end] @ self.dense_norm.T
            sim_s = (self.sparse[start:end] @ self.sparse.T).toarray().astype(np.float32)
            sims_batch = (sim_d * w_d) + (sim_s * w_s)

            for off, bug_idx in enumerate(range(start, end)):
                bug = self.train_bugs[bug_idx]
                actual_dev_id = self.resolutions.get(bug.id)
                if actual_dev_id is None:
                    skipped += 1
                    continue

                tq = float(bug.created_at)
                elig = schedule.eligible_mask(tq, exclude_idx=bug_idx)
                ft_m = schedule.fix_time_eligible_mask(tq, exclude_idx=bug_idx)

                sims = sims_batch[off]
                sims[~elig] = -1.0

                if len(sims) <= k:
                    top_k_idx = np.argsort(sims)[::-1]
                else:
                    part = np.argpartition(sims, -k)[-k:]
                    top_k_idx = part[np.argsort(sims[part])[::-1]]

                cand_ids: set[int] = set()
                for idx in top_k_idx:
                    if sims[idx] < 0:
                        continue
                    did = int(self.bug_res_dev[idx])
                    if did >= 0:
                        cand_ids.add(did)

                if actual_dev_id not in cand_ids or actual_dev_id not in self.dev_by_id:
                    skipped += 1
                    continue

                avail_ids = [did for did in sorted(cand_ids) if did in self.dev_by_id]
                if not avail_ids:
                    skipped += 1
                    continue

                proto_scores = list(self.proto_scores_all[bug_idx])
                sev_crit = 1.0 if bug.severity == "critical" else 0.0
                sev_norm = 1.0 if bug.severity == "normal" else 0.0
                sev_min = 1.0 if bug.severity == "minor" else 0.0
                q_cid = int(self.bug_comp_id[bug_idx])
                q_pid = int(self.bug_prod_id[bug_idx])

                g_feats: list[list[float]] = []
                g_labels: list[float] = []
                g_keys: list[tuple[int, int]] = []
                for did in avail_ids:
                    dev = self.dev_by_id[did]
                    valid_idx, exp, ft, ds, comp_match, _, _, c30, c90, rec_days = self.get_dev_stats(
                        did, q_cid, q_pid, tq, elig, ft_m
                    )
                    if len(valid_idx) > 0:
                        s_dev = sims[valid_idx]
                        knn_aff = float(s_dev.mean())
                        sim_max = float(s_dev.max())
                    else:
                        knn_aff = 0.0
                        sim_max = 0.0

                    feat = [
                        exp, ft, dev.success_rate, dev.workload, ds, knn_aff,
                        1.0 if comp_match else 0.0, float(len(valid_idx)), sim_max, knn_aff,
                        sev_crit, sev_norm, sev_min,
                        *proto_scores,
                        c30, c90, rec_days,
                    ]
                    g_feats.append(feat)
                    g_labels.append(1.0 if did == actual_dev_id else 0.0)
                    g_keys.append((bug_idx, did))

                all_feats.extend(g_feats)
                all_labels.extend(g_labels)
                row_keys.extend(g_keys)
                group_bug_idxs.append(bug_idx)
                groups.append(len(g_feats))

        X22 = np.array(all_feats, dtype=np.float64) if all_feats else np.empty((0, 22), dtype=np.float64)
        y = np.array(all_labels, dtype=np.float64)
        return {
            "X22": X22,
            "y": y,
            "groups": groups,
            "group_bug_idxs": group_bug_idxs,
            "row_keys": row_keys,
            "skipped": skipped,
            "unique_devs_in_groups": len({dk[1] for dk in row_keys}),
        }

    def build_alkhazi_training_data(
        self,
        schedule: TemporalEligibilitySchedule,
        *,
        k: int = 20,
        batch_size: int = 512,
    ) -> dict[str, Any]:
        """Replay Alkhazi et al. (2020) TF-IDF Stage-1 + 15-dim features under `schedule`."""
        n = self.n_train
        all_X: list[np.ndarray] = []
        all_y: list[float] = []
        row_keys: list[tuple[int, int]] = []
        group_bug_idxs: list[int] = []
        groups: list[int] = []
        skipped = 0

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            sims_batch = (self.sparse[start:end] @ self.sparse.T).toarray().astype(np.float32)
            for off, bug_idx in enumerate(range(start, end)):
                bug = self.train_bugs[bug_idx]
                actual = self.resolutions.get(bug.id)
                if actual is None:
                    skipped += 1
                    continue

                tq = float(bug.created_at)
                elig = schedule.eligible_mask(tq, exclude_idx=bug_idx)
                ft_m = schedule.fix_time_eligible_mask(tq, exclude_idx=bug_idx)

                sims = sims_batch[off]
                sims[~elig] = -1.0

                if len(sims) <= k:
                    top_k_idx = np.argsort(sims)[::-1]
                else:
                    part = np.argpartition(sims, -k)[-k:]
                    top_k_idx = part[np.argsort(sims[part])[::-1]]

                cand_ids: list[int] = []
                seen: set[int] = set()
                for idx in top_k_idx:
                    if sims[idx] < 0:
                        continue
                    did = int(self.bug_res_dev[idx])
                    if did >= 0 and did not in seen:
                        seen.add(did)
                        cand_ids.append(did)

                if actual not in seen or not cand_ids:
                    skipped += 1
                    continue

                X_bug = self.extract_alkhazi_features(
                    bug.module, getattr(bug, "product", "") or "", tq,
                    sims, top_k_idx, cand_ids, elig, ft_m,
                )
                all_X.append(X_bug)
                all_y.extend([1.0 if did == actual else 0.0 for did in cand_ids])
                row_keys.extend([(bug_idx, did) for did in cand_ids])
                group_bug_idxs.append(bug_idx)
                groups.append(len(cand_ids))

        X = np.vstack(all_X) if all_X else np.empty((0, 15), dtype=np.float64)
        y = np.array(all_y, dtype=np.float64)
        return {
            "X15": X,
            "y": y,
            "groups": groups,
            "group_bug_idxs": group_bug_idxs,
            "row_keys": row_keys,
            "skipped": skipped,
            "unique_devs_in_groups": len({dk[1] for dk in row_keys}),
        }

    def extract_alkhazi_features(
        self,
        comp_str: str,
        prod_str: str,
        query_ts: float,
        sims: np.ndarray,
        top_k_idx: np.ndarray,
        cand_ids: list[int],
        elig_mask: np.ndarray,
        ft_mask: np.ndarray,
    ) -> np.ndarray:
        topk_freq: dict[int, int] = {}
        topk_sim_sum: dict[int, float] = {}
        for idx in top_k_idx:
            sv = float(sims[idx])
            if sv < 0:
                continue
            did = int(self.bug_res_dev[idx])
            if did >= 0:
                topk_freq[did] = topk_freq.get(did, 0) + 1
                topk_sim_sum[did] = topk_sim_sum.get(did, 0.0) + sv

        q_cid = self.comp_to_id.get(comp_str, -1)
        q_pid = self.prod_to_id.get(prod_str, -1)

        rows: list[list[float]] = []
        for did in cand_ids:
            valid_idx, exp, mean_ft, _, comp_match, comp_cnt, prod_cnt, c30, c90, rec_days = self.get_dev_stats(
                did, q_cid, q_pid, query_ts, elig_mask, ft_mask
            )
            if len(valid_idx) > 0:
                d_sims = sims[valid_idx]
                sim_max = float(d_sims.max())
                sim_mean = float(d_sims.mean())
                sim_top5 = sim_mean if len(d_sims) <= 5 else float(np.partition(d_sims, -5)[-5:].mean())
            else:
                sim_max = sim_mean = sim_top5 = 0.0
            comp_ratio = comp_cnt / max(exp, 1.0)
            prod_match = 1.0 if prod_cnt > 0.0 else 0.0
            rows.append([
                sim_max, sim_mean, sim_top5,
                float(topk_freq.get(did, 0)), float(topk_sim_sum.get(did, 0.0)),
                1.0 if comp_match else 0.0, comp_cnt, comp_ratio,
                prod_match, prod_cnt,
                exp, c30, c90, rec_days, mean_ft,
            ])
        return np.array(rows, dtype=np.float64)


def compare_feature_matrices(
    res_a: dict[str, Any],
    res_b: dict[str, Any],
    x_key: str,
    feature_names: list[str],
) -> dict[str, Any]:
    """Quantify exact group, candidate-row, developer, and per-feature changes between Config A and B."""
    g_a = set(res_a["group_bug_idxs"])
    g_b = set(res_b["group_bug_idxs"])
    rk_a = {rk: idx for idx, rk in enumerate(res_a["row_keys"])}
    rk_b = {rk: idx for idx, rk in enumerate(res_b["row_keys"])}
    shared_keys = sorted(set(rk_a.keys()) & set(rk_b.keys()))

    Xa = res_a[x_key]
    Xb = res_b[x_key]
    per_feat_changed: dict[str, dict[str, Any]] = {}
    any_feat_changed_rows = 0
    if shared_keys:
        idx_a = np.array([rk_a[k] for k in shared_keys], dtype=np.int64)
        idx_b = np.array([rk_b[k] for k in shared_keys], dtype=np.int64)
        diff = np.abs(Xa[idx_a] - Xb[idx_b]) > 1e-9
        any_feat_changed_rows = int(np.sum(np.any(diff, axis=1)))
        for f_i, fname in enumerate(feature_names):
            cnt = int(np.sum(diff[:, f_i]))
            per_feat_changed[fname] = {
                "changed_rows": cnt,
                "pct_of_shared_rows": round(cnt / len(shared_keys) * 100.0, 2),
            }
    else:
        for fname in feature_names:
            per_feat_changed[fname] = {"changed_rows": 0, "pct_of_shared_rows": 0.0}

    return {
        "groups_config_a": len(g_a),
        "groups_config_b": len(g_b),
        "groups_shared": len(g_a & g_b),
        "groups_dropped_in_b": len(g_a - g_b),
        "groups_added_in_b": len(g_b - g_a),
        "candidate_rows_config_a": len(rk_a),
        "candidate_rows_config_b": len(rk_b),
        "candidate_rows_shared": len(shared_keys),
        "candidate_rows_dropped_in_b": len(rk_a) - len(shared_keys),
        "candidate_rows_added_in_b": len(rk_b) - len(shared_keys),
        "shared_rows_with_any_feature_change": any_feat_changed_rows,
        "shared_rows_with_any_feature_change_pct": round(
            any_feat_changed_rows / max(len(shared_keys), 1) * 100.0, 2
        ),
        "unique_devs_config_a": res_a["unique_devs_in_groups"],
        "unique_devs_config_b": res_b["unique_devs_in_groups"],
        "per_feature_changes_on_shared_rows": per_feat_changed,
    }


# ---------------------------------------------------------------------------
# Single-Split & Fold Evaluator for One Eligibility Configuration
# ---------------------------------------------------------------------------

def evaluate_config_on_split(
    corpus: EligibilityAwareCorpusIndex,
    schedule: TemporalEligibilitySchedule,
    eval_bugs: list,
    eval_dense: np.ndarray,
    eval_sparse,
    resolutions: dict,
    *,
    k: int = 20,
    alpha: float = 0.5,
    include_ir_baselines: bool = True,
    train_transformer: bool = False,
    transformer_epochs: int = 3,
    transformer_bs: int = 64,
) -> dict[str, Any]:
    """
    Train all LTR / Alkhazi / SVM / (optional Transformer) models strictly from scratch
    under `schedule` and evaluate all models on `eval_bugs`.
    """
    set_all_seeds(GLOBAL_SEED)
    t0 = time.time()

    # 1. Build LTR training data & train fresh XGBRanker models (19-dim, 22-dim +Recency, 13-dim w/o SPW)
    ltr_data = corpus.build_ltr_training_data(schedule, k=k, alpha=alpha)
    X22_tr = ltr_data["X22"]
    y_tr = ltr_data["y"]
    g_tr = ltr_data["groups"]

    m_ltr_19 = xgb.XGBRanker(**LTRTrainer.DEFAULT_PARAMS)
    m_ltr_19.fit(X22_tr[:, :19], y_tr, group=g_tr, verbose=False)

    m_ltr_22 = xgb.XGBRanker(**LTRTrainer.DEFAULT_PARAMS)
    m_ltr_22.fit(X22_tr, y_tr, group=g_tr, verbose=False)

    m_ltr_nospw = xgb.XGBRanker(**LTRTrainer.DEFAULT_PARAMS)
    m_ltr_nospw.fit(X22_tr[:, CAT_A + CAT_B + CAT_C], y_tr, group=g_tr, verbose=False)

    # 2. Build Alkhazi training data & train fresh Alkhazi XGBRanker
    alk_data = corpus.build_alkhazi_training_data(schedule, k=k)
    m_alk = xgb.XGBRanker(**LTRTrainer.DEFAULT_PARAMS)
    m_alk.fit(alk_data["X15"], alk_data["y"], group=alk_data["groups"], verbose=False)

    model_hashes = {
        "hybrid_spw_ltr_19_sha256": hash_xgb_model(m_ltr_19),
        "hybrid_spw_ltr_recency_22_sha256": hash_xgb_model(m_ltr_22),
        "ltr_no_spw_13_sha256": hash_xgb_model(m_ltr_nospw),
        "alkhazi_ltr_15_sha256": hash_xgb_model(m_alk),
    }

    # 3. Precompute test similarities
    eval_dense_32 = eval_dense.astype(np.float32, copy=False)
    sims_dense = cosine_similarity(eval_dense_32, corpus.dense)
    sims_sparse = cosine_similarity(eval_sparse, corpus.sparse)
    sims_hybrid = (sims_dense * alpha) + (sims_sparse * (1.0 - alpha))
    eval_proto_scores = ((cosine_similarity(eval_dense_32, corpus.proto_vecs) + 1.0) / 2.0).astype(np.float64)

    # 4. Evaluate Stage-1, LTR (19/22/no-SPW), WSM (SPW/Uniform), kNN, Popularity, Alkhazi (TF-IDF & Hybrid)
    rankings_ltr: list[list[int]] = []
    rankings_ltr_rec: list[list[int]] = []
    rankings_ltr_nospw: list[list[int]] = []
    rankings_wsm_spw: list[list[int]] = []
    rankings_wsm_uni: list[list[int]] = []
    rankings_knn: list[list[int]] = []
    rankings_pop: list[list[int]] = []
    rankings_alk_tfidf: list[list[int]] = []
    rankings_alk_hyb: list[list[int]] = []

    cand_pools: list[list[int]] = []
    top20_slot_ids: list[list[int]] = []
    pool_sizes: list[int] = []
    recall_hits = 0
    test_ltr_feat_rows: dict[tuple[int, int], np.ndarray] = {}

    for i, bug in enumerate(eval_bugs):
        tq = float(bug.created_at)
        actual = resolutions[bug.id]
        elig = schedule.eligible_mask(tq)
        ft_m = schedule.fix_time_eligible_mask(tq)

        # Hybrid Stage-1 Top-K
        s = sims_hybrid[i].copy()
        s[~elig] = -1.0
        if len(s) <= k:
            top_k_idx = np.argsort(s)[::-1]
        else:
            part = np.argpartition(s, -k)[-k:]
            top_k_idx = part[np.argsort(s[part])[::-1]]

        slot_ids = [int(idx) for idx in top_k_idx if s[idx] >= 0]
        top20_slot_ids.append(slot_ids)

        cands_set: set[int] = set()
        votes: dict[int, int] = {}
        vsims: dict[int, float] = {}
        for idx in slot_ids:
            did = int(corpus.bug_res_dev[idx])
            if did >= 0 and did in corpus.dev_id_set:
                cands_set.add(did)
                votes[did] = votes.get(did, 0) + 1
                vsims[did] = vsims.get(did, 0.0) + float(s[idx])

        if actual in cands_set:
            recall_hits += 1

        avail_ids = sorted(cands_set) if cands_set else [d.id for d in corpus.train_devs]
        cand_pools.append(avail_ids)
        pool_sizes.append(len(avail_ids))

        # kNN Majority Voting
        rk_knn = sorted(votes.keys(), key=lambda d: (votes[d], vsims[d]), reverse=True)
        for d in avail_ids:
            if d not in votes:
                rk_knn.append(d)
        rankings_knn.append(rk_knn)

        # Popularity (strictly over bugs eligible at tq!)
        elig_devs = corpus.bug_res_dev[elig]
        elig_devs = elig_devs[elig_devs >= 0]
        if len(elig_devs) > 0:
            uniq_d, cnts_d = np.unique(elig_devs, return_counts=True)
            order_pop = np.lexsort((uniq_d, -cnts_d))
            rankings_pop.append([int(uniq_d[p]) for p in order_pop])
        else:
            rankings_pop.append(list(corpus.dev_ids_sorted))

        # LTR & WSM candidate features
        q_cid = corpus.comp_to_id.get(bug.module, -1)
        q_pid = corpus.prod_to_id.get(getattr(bug, "product", "") or "", -1)
        proto_sc = list(eval_proto_scores[i])
        sev_crit = 1.0 if bug.severity == "critical" else 0.0
        sev_norm = 1.0 if bug.severity == "normal" else 0.0
        sev_min = 1.0 if bug.severity == "minor" else 0.0

        X_rows: list[list[float]] = []
        wsm_rows: list[list[float]] = []
        comp_matches: list[bool] = []
        for did in avail_ids:
            dev = corpus.dev_by_id[did]
            valid_idx, exp, ft, ds, comp_match, _, _, c30, c90, rec_days = corpus.get_dev_stats(
                did, q_cid, q_pid, tq, elig, ft_m
            )
            if len(valid_idx) > 0:
                s_dev = s[valid_idx]
                knn_aff = float(s_dev.mean())
                sim_max = float(s_dev.max())
            else:
                knn_aff = sim_max = 0.0
            feat = [
                exp, ft, dev.success_rate, dev.workload, ds, knn_aff,
                1.0 if comp_match else 0.0, float(len(valid_idx)), sim_max, knn_aff,
                sev_crit, sev_norm, sev_min,
                *proto_sc,
                c30, c90, rec_days,
            ]
            X_rows.append(feat)
            wsm_rows.append([exp, ft, dev.success_rate, dev.workload, ds, knn_aff])
            comp_matches.append(comp_match)
            test_ltr_feat_rows[(i, did)] = np.array(feat, dtype=np.float64)

        X22_te = np.array(X_rows, dtype=np.float64)
        sc19 = m_ltr_19.predict(X22_te[:, :19])
        rankings_ltr.append([avail_ids[j] for j in sc19.argsort()[::-1]])

        sc22 = m_ltr_22.predict(X22_te)
        rankings_ltr_rec.append([avail_ids[j] for j in sc22.argsort()[::-1]])

        sc_nd = m_ltr_nospw.predict(X22_te[:, CAT_A + CAT_B + CAT_C])
        rankings_ltr_nospw.append([avail_ids[j] for j in sc_nd.argsort()[::-1]])

        # WSM-SPW & WSM-Uniform
        mat = np.array(wsm_rows, dtype=np.float64)
        mins = mat.min(axis=0)
        maxs = mat.max(axis=0)
        norm = np.zeros_like(mat)
        for col_j in range(6):
            rng = maxs[col_j] - mins[col_j]
            if rng == 0:
                norm[:, col_j] = 1.0
            elif col_j in BENEFIT_COLS:
                norm[:, col_j] = (mat[:, col_j] - mins[col_j]) / rng
            else:
                norm[:, col_j] = (maxs[col_j] - mat[:, col_j]) / rng

        sev_score = {"critical": 1.0, "normal": 0.5, "minor": 0.0}.get(bug.severity, 0.5)
        sev_boost = np.ones(6, dtype=np.float64)
        sev_boost[1] *= 1.0 + 0.5 * sev_score
        sev_boost[2] *= 1.0 + 0.3 * sev_score
        sev_boost[3] *= 1.0 + 0.4 * (1.0 - sev_score)
        floored = eval_proto_scores[i] * sev_boost + 0.05
        w_spw = floored / floored.sum()
        w_uni = np.full(6, 1.0 / 6.0, dtype=np.float64)

        for w_vec, dest_list in [(w_spw, rankings_wsm_spw), (w_uni, rankings_wsm_uni)]:
            sc_w = norm @ w_vec
            for j_a in range(len(avail_ids)):
                if comp_matches[j_a]:
                    sc_w[j_a] *= 1.10
            dest_list.append([avail_ids[j] for j in sc_w.argsort()[::-1]])

        # Alkhazi TF-IDF Pool & Hybrid Pool
        s_sp = sims_sparse[i].copy()
        s_sp[~elig] = -1.0
        alk_topk = s_sp.argsort()[-k:][::-1]
        alk_cands: list[int] = []
        seen_a: set[int] = set()
        for idx in alk_topk:
            if s_sp[idx] < 0:
                continue
            did = int(corpus.bug_res_dev[idx])
            if did >= 0 and did not in seen_a:
                seen_a.add(did)
                alk_cands.append(did)
        if not alk_cands:
            alk_cands = list(corpus.dev_ids_sorted)

        Xa_t = corpus.extract_alkhazi_features(
            bug.module, getattr(bug, "product", "") or "", tq, s_sp, alk_topk, alk_cands, elig, ft_m
        )
        rankings_alk_tfidf.append([alk_cands[j] for j in m_alk.predict(Xa_t).argsort()[::-1]])

        Xa_h = corpus.extract_alkhazi_features(
            bug.module, getattr(bug, "product", "") or "", tq, s_sp, alk_topk, avail_ids, elig, ft_m
        )
        rankings_alk_hyb.append([avail_ids[j] for j in m_alk.predict(Xa_h).argsort()[::-1]])

    # 5. Batch Classifiers: SVM (Cand Space & Full Pool) trained strictly on bugs eligible at T_split!
    t_split = float(min(b.created_at for b in eval_bugs))
    elig_at_tsplit = schedule.eligible_mask(t_split)
    batch_train_bugs = [corpus.train_bugs[j] for j in range(corpus.n_train) if elig_at_tsplit[j]]
    n_batch_excluded = corpus.n_train - len(batch_train_bugs)

    vec_svm = TfidfVectorizer(stop_words="english", max_df=0.8, max_features=20000)
    X_svm_tr = vec_svm.fit_transform([b.description for b in batch_train_bugs])
    le_svm = LabelEncoder()
    y_svm_tr = le_svm.fit_transform([str(resolutions[b.id]) for b in batch_train_bugs])
    clf_svm = LinearSVC(C=1.0, max_iter=2000, dual=True, random_state=GLOBAL_SEED)
    clf_svm.fit(X_svm_tr, y_svm_tr)
    cmap = {int(c): idx for idx, c in enumerate(le_svm.classes_)}
    corder = np.array([int(c) for c in le_svm.classes_])
    dmat = clf_svm.decision_function(vec_svm.transform([b.description for b in eval_bugs]))
    rankings_svm_cand = [
        sorted(cand_pools[i], key=lambda cid: float(dmat[i][cmap[cid]]) if cid in cmap else -1e9, reverse=True)
        for i in range(len(eval_bugs))
    ]
    rankings_svm_full = [list(corder[np.argsort(dmat[i])[::-1]]) for i in range(len(eval_bugs))]

    raw_models: dict[str, dict[str, Any]] = {
        "Most-Frequent-Developer": metrics_with_lists(rankings_pop, eval_bugs, resolutions),
        "kNN Majority Voting": metrics_with_lists(rankings_knn, eval_bugs, resolutions),
        "SVM (Candidate Space)": metrics_with_lists(rankings_svm_cand, eval_bugs, resolutions),
        "SVM (Full Pool)": metrics_with_lists(rankings_svm_full, eval_bugs, resolutions),
        "Alkhazi et al. (2020) [TF-IDF Pool]": metrics_with_lists(rankings_alk_tfidf, eval_bugs, resolutions),
        "Alkhazi et al. (2020) [Hybrid Pool]": metrics_with_lists(rankings_alk_hyb, eval_bugs, resolutions),
        "WSM-Uniform": metrics_with_lists(rankings_wsm_uni, eval_bugs, resolutions),
        "WSM-SPW": metrics_with_lists(rankings_wsm_spw, eval_bugs, resolutions),
        "Hybrid SPW + LTR (Proposed)": metrics_with_lists(rankings_ltr, eval_bugs, resolutions),
        "Hybrid SPW + LTR + Recency": metrics_with_lists(rankings_ltr_rec, eval_bugs, resolutions),
        "LTR w/o SPW / Cat. D (13-dim)": metrics_with_lists(rankings_ltr_nospw, eval_bugs, resolutions),
    }

    # 6. Optional Upgraded IR Baselines (TF-IDF Max/Top5, SBERT Max/Top5 over eligible historical bugs)
    if include_ir_baselines:
        rankings_tfidf_top5: list[list[int]] = []
        rankings_sbert_top5: list[list[int]] = []
        for i, bug in enumerate(eval_bugs):
            tq = float(bug.created_at)
            elig = schedule.eligible_mask(tq)
            s_sp = sims_sparse[i]
            s_dn = sims_dense[i]
            tf_scores: list[tuple[float, int]] = []
            sb_scores: list[tuple[float, int]] = []
            for did in corpus.dev_ids_sorted:
                d_idxs = corpus.dev_idx_arr[did]
                v_idxs = d_idxs[elig[d_idxs]]
                if len(v_idxs) == 0:
                    continue
                vs = s_sp[v_idxs]
                vd = s_dn[v_idxs]
                sc_t = float(vs.mean()) if len(vs) <= 5 else float(np.partition(vs, -5)[-5:].mean())
                sc_d = float(vd.mean()) if len(vd) <= 5 else float(np.partition(vd, -5)[-5:].mean())
                tf_scores.append((sc_t, did))
                sb_scores.append((sc_d, did))
            tf_scores.sort(key=lambda x: (-x[0], x[1]))
            sb_scores.sort(key=lambda x: (-x[0], x[1]))
            rankings_tfidf_top5.append([d for _, d in tf_scores])
            rankings_sbert_top5.append([d for _, d in sb_scores])
        raw_models["TF-IDF + Cosine (Top-5 Profile)"] = metrics_with_lists(rankings_tfidf_top5, eval_bugs, resolutions)
        raw_models["SBERT + Cosine (Top-5 Profile)"] = metrics_with_lists(rankings_sbert_top5, eval_bugs, resolutions)

    # 7. Optional Fresh Fine-Tuned DistilRoBERTa (ZERO stale checkpoint reuse!)
    transformer_meta: dict[str, Any] | None = None
    if train_transformer:
        t_tr0 = time.time()
        with tempfile.TemporaryDirectory() as td:
            tr_save = Path(td) / "fresh_transformer"
            clf_tr = TransformerBugClassifier(model_name="distilroberta-base", max_length=48)
            clf_tr.fit(
                batch_train_bugs,
                resolutions,
                save_dir=tr_save,
                data_hash=f"cf_{schedule.dataset_key}_{schedule.mode}_{len(batch_train_bugs)}",
                epochs=transformer_epochs,
                batch_size=transformer_bs,
                lr=5e-5,
                seed=GLOBAL_SEED,
            )
            r_tr_full, r_tr_cand = clf_tr.rank_test_bugs(eval_bugs, cand_pools=cand_pools)
            raw_models["DistilRoBERTa (Full Pool)"] = metrics_with_lists(r_tr_full, eval_bugs, resolutions)
            raw_models["DistilRoBERTa (Cand Space)"] = metrics_with_lists(r_tr_cand, eval_bugs, resolutions)
            meta_p = tr_save / "meta.json"
            weights_p = tr_save / "model.safetensors"
            if not weights_p.exists():
                weights_p = tr_save / "pytorch_model.bin"
            transformer_meta = {
                "trained_from_scratch": True,
                "n_train_bugs": len(batch_train_bugs),
                "n_excluded_unclosed_at_tsplit": n_batch_excluded,
                "epochs": transformer_epochs,
                "batch_size": transformer_bs,
                "elapsed_seconds": round(time.time() - t_tr0, 2),
                "meta_sha256": sha256_file(meta_p) if meta_p.exists() else None,
                "weights_sha256": sha256_file(weights_p) if weights_p.exists() else None,
            }

    stage1_summary = {
        "recall_pct": round(recall_hits / max(len(eval_bugs), 1) * 100.0, 2),
        "hits": recall_hits,
        "total": len(eval_bugs),
        "avg_unique_candidates": round(float(np.mean(pool_sizes)), 2) if pool_sizes else 0.0,
    }
    cond_stage2 = {
        mname: compute_conditional_ranking_metrics(mval["rankings_per_bug"], cand_pools, eval_bugs, resolutions)
        for mname, mval in raw_models.items()
    }

    return {
        "schedule_summary": schedule.summary_dict(),
        "batch_classifier_train_bugs_eligible_at_tsplit": len(batch_train_bugs),
        "batch_classifier_train_bugs_excluded_at_tsplit": n_batch_excluded,
        "stage1_recall": stage1_summary,
        "models_summary": {k: strip_eval_lists(v) for k, v in raw_models.items()},
        "conditional_stage2": cond_stage2,
        "raw_models": raw_models,
        "cand_pools": cand_pools,
        "top20_slot_ids": top20_slot_ids,
        "ltr_train_data": ltr_data,
        "alkhazi_train_data": alk_data,
        "test_ltr_feat_rows": test_ltr_feat_rows,
        "model_hashes": model_hashes,
        "transformer_meta": transformer_meta,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def compute_within_config_significance(raw_models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Paired bootstrap + Holm-Bonferroni + exact McNemar for LTR vs baselines and +Recency vs Alkhazi."""
    prop = raw_models["Hybrid SPW + LTR (Proposed)"]
    vs_ltr: dict[str, Any] = {}
    for mname, mraw in raw_models.items():
        if mname == "Hybrid SPW + LTR (Proposed)":
            continue
        vs_ltr[mname] = {
            "paired_bootstrap": paired_bootstrap_top1_and_mrr(
                mraw["top1_hits"], prop["top1_hits"], mraw["rr_list"], prop["rr_list"]
            ),
            "mcnemar": mcnemar_test(mraw["top1_hits"], prop["top1_hits"]),
        }
    holm_keys = [
        k for k in vs_ltr.keys()
        if k not in ("Hybrid SPW + LTR + Recency", "LTR w/o SPW / Cat. D (13-dim)")
    ]
    adj_mrr = apply_holm_bonferroni({k: vs_ltr[k]["paired_bootstrap"]["delta_mrr"]["p_value_two_tailed"] for k in holm_keys})
    adj_t1 = apply_holm_bonferroni({k: vs_ltr[k]["paired_bootstrap"]["delta_top1_pp"]["p_value_two_tailed"] for k in holm_keys})
    for k in holm_keys:
        vs_ltr[k]["paired_bootstrap"]["delta_mrr"]["p_value_holm_two_tailed"] = adj_mrr[k]
        vs_ltr[k]["paired_bootstrap"]["delta_mrr"]["significant_holm_at_0.05"] = bool(adj_mrr[k] < 0.05)
        vs_ltr[k]["paired_bootstrap"]["delta_top1_pp"]["p_value_holm_two_tailed"] = adj_t1[k]
        vs_ltr[k]["paired_bootstrap"]["delta_top1_pp"]["significant_holm_at_0.05"] = bool(adj_t1[k] < 0.05)

    rec = raw_models["Hybrid SPW + LTR + Recency"]
    rec_vs: dict[str, Any] = {}
    for ref in [
        "Hybrid SPW + LTR (Proposed)",
        "Alkhazi et al. (2020) [TF-IDF Pool]",
        "Alkhazi et al. (2020) [Hybrid Pool]",
    ]:
        rraw = raw_models[ref]
        rec_vs[ref] = {
            "paired_bootstrap": paired_bootstrap_top1_and_mrr(
                rraw["top1_hits"], rec["top1_hits"], rraw["rr_list"], rec["rr_list"]
            ),
            "mcnemar": mcnemar_test(rraw["top1_hits"], rec["top1_hits"]),
        }
    return {"ltr_vs_baselines": vs_ltr, "holm_family_keys": holm_keys, "recency_vs_references": rec_vs}


def compare_configs_paired(res_a: dict[str, Any], res_b: dict[str, Any]) -> dict[str, Any]:
    """Direct Config B minus Config A paired statistical tests + Stage-1/feature diff accounting."""
    model_diffs: dict[str, Any] = {}
    for mname in res_a["raw_models"].keys():
        if mname not in res_b["raw_models"]:
            continue
        ma = res_a["raw_models"][mname]
        mb = res_b["raw_models"][mname]
        model_diffs[mname] = {
            "config_a": strip_eval_lists(ma),
            "config_b": strip_eval_lists(mb),
            "delta_top1_pp": round(mb["top1"] - ma["top1"], 2),
            "delta_top3_pp": round(mb["top3"] - ma["top3"], 2),
            "delta_top5_pp": round(mb["top5"] - ma["top5"], 2),
            "delta_mrr": round(mb["mrr"] - ma["mrr"], 4),
            "paired_bootstrap_b_minus_a": paired_bootstrap_top1_and_mrr(
                ma["top1_hits"], mb["top1_hits"], ma["rr_list"], mb["rr_list"]
            ),
            "mcnemar_b_vs_a": mcnemar_test(ma["top1_hits"], mb["top1_hits"]),
        }

    # Test-200 Stage-1 pool & feature diff accounting
    n_eval = len(res_a["cand_pools"])
    slots_changed_q = sum(1 for i in range(n_eval) if res_a["top20_slot_ids"][i] != res_b["top20_slot_ids"][i])
    pools_changed_q = sum(1 for i in range(n_eval) if set(res_a["cand_pools"][i]) != set(res_b["cand_pools"][i]))
    test_fa = res_a["test_ltr_feat_rows"]
    test_fb = res_b["test_ltr_feat_rows"]
    shared_te = sorted(set(test_fa.keys()) & set(test_fb.keys()))
    te_any_chg = sum(1 for k in shared_te if np.any(np.abs(test_fa[k] - test_fb[k]) > 1e-9))

    return {
        "stage1_recall_a": res_a["stage1_recall"],
        "stage1_recall_b": res_b["stage1_recall"],
        "delta_stage1_recall_pp": round(res_b["stage1_recall"]["recall_pct"] - res_a["stage1_recall"]["recall_pct"], 2),
        "test_queries_with_changed_top20_bug_slots": slots_changed_q,
        "test_queries_with_changed_candidate_dev_pool": pools_changed_q,
        "test_shared_cand_rows": len(shared_te),
        "test_shared_cand_rows_with_feature_change": te_any_chg,
        "test_shared_cand_rows_with_feature_change_pct": round(te_any_chg / max(len(shared_te), 1) * 100.0, 2),
        "ltr_training_data_diff": compare_feature_matrices(
            res_a["ltr_train_data"], res_b["ltr_train_data"], "X22", LTR_FEATURE_NAMES_22
        ),
        "alkhazi_training_data_diff": compare_feature_matrices(
            res_a["alkhazi_train_data"], res_b["alkhazi_train_data"], "X15", ALKHAZI_FEATURE_NAMES
        ),
        "per_model_b_minus_a": model_diffs,
    }


# ---------------------------------------------------------------------------
# Full 4-Dataset Counterfactual Runner (Single-Split + 5-Fold Temporal CV)
# ---------------------------------------------------------------------------

def run_dataset_counterfactual(
    key: str,
    sbert_model,
    proto_vecs: np.ndarray,
    msr_cache: RawMSRCache,
    *,
    run_cv: bool,
    train_transformer: bool,
    canon_ref: dict[str, Any] | None,
) -> dict[str, Any]:
    sp = load_canonical_split(key)
    all_bugs = sp["all_bugs"]
    train_bugs = sp["train_bugs"]
    test_bugs = sp["test_bugs"]
    resolutions = sp["resolutions"]
    id_to_name = sp["id_to_name"]
    train_devs = sp["train_devs"]
    ds_name = sp["name"]

    print(f"\n{'='*78}\n  COUNTERFACTUAL SUITE: {ds_name} (n_all={len(all_bugs):,}, n_train={len(train_bugs):,}, n_test={len(test_bugs)})\n{'='*78}", flush=True)

    # Encode ALL bugs once cleanly in-memory using pinned offline MiniLM (zero writes to models/)
    t_enc = time.time()
    all_dense = sbert_model.encode(
        [b.description for b in all_bugs], batch_size=64, show_progress_bar=False
    ).astype(np.float32)
    print(f"  Encoded {len(all_bugs):,} bugs fresh in {time.time() - t_enc:.1f}s (no stale cache).", flush=True)

    n_train = len(train_bugs)
    tr_dense = all_dense[:n_train]
    te_dense = all_dense[n_train:]

    tfidf_single = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
    tr_sparse = tfidf_single.fit_transform([b.description for b in train_bugs])
    te_sparse = tfidf_single.transform([b.description for b in test_bugs])

    corpus_single = EligibilityAwareCorpusIndex(
        train_bugs, train_devs, resolutions, tr_dense, tr_sparse, tfidf_single, proto_vecs
    )

    # Build schedules for Config A and Config B
    sched_a = build_opening_time_schedule(key, train_bugs)
    if key == "eclipse":
        sched_b = build_eclipse_conservative_schedule(train_bugs)
    else:
        sched_b = build_mozilla_strict_completion_schedule(key, train_bugs, msr_cache)

    tr_ep = 5 if key == "eclipse" else (2 if key == "core" else 3)
    tr_bs = 32 if key == "thunderbird" else 64

    print(f"  [1/3] Single-Split Config A (Opening-Time Baseline)...", flush=True)
    res_a = evaluate_config_on_split(
        corpus_single, sched_a, test_bugs, te_dense, te_sparse, resolutions,
        include_ir_baselines=True, train_transformer=train_transformer,
        transformer_epochs=tr_ep, transformer_bs=tr_bs,
    )
    print(f"        Config A: R@20={res_a['stage1_recall']['recall_pct']:.2f}% | LTR={res_a['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%/{res_a['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f} | +Rec={res_a['models_summary']['Hybrid SPW + LTR + Recency']['top1']:.2f}%/{res_a['models_summary']['Hybrid SPW + LTR + Recency']['mrr']:.4f} | Alk[H]={res_a['models_summary']['Alkhazi et al. (2020) [Hybrid Pool]']['top1']:.2f}%/{res_a['models_summary']['Alkhazi et al. (2020) [Hybrid Pool]']['mrr']:.4f} ({res_a['elapsed_seconds']}s)", flush=True)

    print(f"  [2/3] Single-Split Config B (Strict Completion-Time)...", flush=True)
    res_b = evaluate_config_on_split(
        corpus_single, sched_b, test_bugs, te_dense, te_sparse, resolutions,
        include_ir_baselines=True, train_transformer=train_transformer,
        transformer_epochs=tr_ep, transformer_bs=tr_bs,
    )
    print(f"        Config B: R@20={res_b['stage1_recall']['recall_pct']:.2f}% | LTR={res_b['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%/{res_b['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f} | +Rec={res_b['models_summary']['Hybrid SPW + LTR + Recency']['top1']:.2f}%/{res_b['models_summary']['Hybrid SPW + LTR + Recency']['mrr']:.4f} | Alk[H]={res_b['models_summary']['Alkhazi et al. (2020) [Hybrid Pool]']['top1']:.2f}%/{res_b['models_summary']['Alkhazi et al. (2020) [Hybrid Pool]']['mrr']:.4f} ({res_b['elapsed_seconds']}s)", flush=True)

    # Verify Config A parity against canonical_results.json (proves Config A reproduces existing baseline faithfully!)
    parity_checks: dict[str, Any] = {}
    if canon_ref is not None and ds_name in canon_ref.get("datasets", {}):
        c_ss = canon_ref["datasets"][ds_name]["single_split_test"]
        for mkey in [
            "Hybrid SPW + LTR (Proposed)",
            "Hybrid SPW + LTR + Recency",
            "WSM-SPW",
            "WSM-Uniform",
            "Most-Frequent-Developer",
            "kNN Majority Voting",
            "SVM (Candidate Space)",
            "SVM (Full Pool)",
            "Alkhazi et al. (2020) [TF-IDF Pool]",
            "Alkhazi et al. (2020) [Hybrid Pool]",
        ]:
            if mkey in c_ss and mkey in res_a["models_summary"]:
                ca = res_a["models_summary"][mkey]
                cc = c_ss[mkey]
                parity_checks[mkey] = {
                    "config_a_top1": ca["top1"], "canonical_top1": cc["top1"],
                    "config_a_mrr": ca["mrr"], "canonical_mrr": cc["mrr"],
                    "exact_match": (ca["top1"] == cc["top1"] and ca["mrr"] == cc["mrr"]),
                }
        parity_checks["Stage-1 Recall@20"] = {
            "config_a_recall": res_a["stage1_recall"]["recall_pct"],
            "canonical_recall": c_ss["Stage-1 Recall@20 (Upper Bound)"]["recall_pct"],
            "exact_match": res_a["stage1_recall"]["recall_pct"] == c_ss["Stage-1 Recall@20 (Upper Bound)"]["recall_pct"],
        }

    # Core Bug #8184 sensitivity control
    bug_8184_sensitivity: dict[str, Any] | None = None
    if key == "core":
        print(f"  [2b/3] Mozilla Core Bug #8184 Sensitivity Control...", flush=True)
        sched_b_8184 = build_mozilla_strict_completion_schedule(
            key, train_bugs, msr_cache, treat_bug_8184_as_closed_after_fix=True
        )
        res_b8184 = evaluate_config_on_split(
            corpus_single, sched_b_8184, test_bugs, te_dense, te_sparse, resolutions,
            include_ir_baselines=True, train_transformer=False,
        )
        bug_8184_sensitivity = {
            "description": (
                "Compares strict Config B (where Bug #8184 remains ineligible after its unclosed 1999-08-19 NEW status) "
                "against Config B-8184-Control (identical strict joint eligibility on all 50,639 other bugs while "
                "neutralizing solely Bug #8184's unclosed final NEW entry)."
            ),
            "config_b_8184_control_models": res_b8184["models_summary"],
            "config_b_8184_control_stage1": res_b8184["stage1_recall"],
            "config_b_8184_control_model_hashes": res_b8184["model_hashes"],
            "strict_b_minus_8184_control": compare_configs_paired(res_b8184, res_b),
        }
        print(
            f"        Bug #8184 Control: LTR={res_b8184['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%/"
            f"{res_b8184['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f} vs Strict B="
            f"{res_b['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%/"
            f"{res_b['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f}",
            flush=True,
        )

    single_split_out = {
        "config_a_opening_time": {
            "schedule": res_a["schedule_summary"],
            "batch_train_eligible_at_tsplit": res_a["batch_classifier_train_bugs_eligible_at_tsplit"],
            "batch_train_excluded_at_tsplit": res_a["batch_classifier_train_bugs_excluded_at_tsplit"],
            "stage1_recall": res_a["stage1_recall"],
            "models": res_a["models_summary"],
            "conditional_stage2": res_a["conditional_stage2"],
            "significance_within_config": compute_within_config_significance(res_a["raw_models"]),
            "model_hashes": res_a["model_hashes"],
            "transformer_meta": res_a["transformer_meta"],
            "elapsed_seconds": res_a["elapsed_seconds"],
        },
        "config_b_strict_completion": {
            "schedule": res_b["schedule_summary"],
            "batch_train_eligible_at_tsplit": res_b["batch_classifier_train_bugs_eligible_at_tsplit"],
            "batch_train_excluded_at_tsplit": res_b["batch_classifier_train_bugs_excluded_at_tsplit"],
            "stage1_recall": res_b["stage1_recall"],
            "models": res_b["models_summary"],
            "conditional_stage2": res_b["conditional_stage2"],
            "significance_within_config": compute_within_config_significance(res_b["raw_models"]),
            "model_hashes": res_b["model_hashes"],
            "transformer_meta": res_b["transformer_meta"],
            "elapsed_seconds": res_b["elapsed_seconds"],
        },
        "counterfactual_comparison_b_minus_a": compare_configs_paired(res_a, res_b),
        "config_a_parity_vs_canonical_results": parity_checks,
        "core_bug_8184_sensitivity": bug_8184_sensitivity,
    }

    # -----------------------------------------------------------------------
    # 5-Fold Expanding-Window Temporal CV (Config A vs Config B)
    # -----------------------------------------------------------------------
    cv_out: dict[str, Any] = {"status": "skipped"}
    if run_cv:
        print(f"  [3/3] 5-Fold Expanding-Window Temporal CV (Config A vs Config B)...", flush=True)
        n_all = len(all_bugs)
        fold_size = n_all // 5
        test_per_fold = min(500, max(100, fold_size // 4))
        cv_model_keys = [
            "Most-Frequent-Developer",
            "kNN Majority Voting",
            "SVM (Candidate Space)",
            "SVM (Full Pool)",
            "Alkhazi et al. (2020) [TF-IDF Pool]",
            "Alkhazi et al. (2020) [Hybrid Pool]",
            "WSM-Uniform",
            "WSM-SPW",
            "Hybrid SPW + LTR (Proposed)",
            "Hybrid SPW + LTR + Recency",
            "LTR w/o SPW / Cat. D (13-dim)",
        ]

        per_cfg_folds: dict[str, dict[str, Any]] = {}
        for cfg_tag in ("config_a", "config_b"):
            per_cfg_folds[cfg_tag] = {
                "stage1": [],
                "per_fold": {m: [] for m in cv_model_keys},
                "pooled": {m: {"top1_hits": [], "rr_list": [], "fold_top1": [], "fold_rr": []} for m in cv_model_keys},
                "cond_pooled": {m: {"rankings": [], "pools": [], "bugs": []} for m in cv_model_keys},
            }
        cv_fold_change_accounting: list[dict[str, Any]] = []

        for f_idx in range(1, 6):
            f_end = f_idx * fold_size
            f_start = f_end - test_per_fold
            f_train = all_bugs[:f_start]
            f_test = all_bugs[f_start:f_end]
            f_devs = build_developers_for_subset(f_train, resolutions, id_to_name)

            f_tr_dense = all_dense[:f_start]
            f_te_dense = all_dense[f_start:f_end]
            f_tfidf = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
            f_tr_sparse = f_tfidf.fit_transform([b.description for b in f_train])
            f_te_sparse = f_tfidf.transform([b.description for b in f_test])

            f_corpus = EligibilityAwareCorpusIndex(
                f_train, f_devs, resolutions, f_tr_dense, f_tr_sparse, f_tfidf, proto_vecs
            )
            f_sched_a = build_opening_time_schedule(key, f_train)
            if key == "eclipse":
                f_sched_b = build_eclipse_conservative_schedule(f_train)
            else:
                f_sched_b = build_mozilla_strict_completion_schedule(key, f_train, msr_cache)

            fa = evaluate_config_on_split(
                f_corpus, f_sched_a, f_test, f_te_dense, f_te_sparse, resolutions,
                include_ir_baselines=False, train_transformer=False,
            )
            fb = evaluate_config_on_split(
                f_corpus, f_sched_b, f_test, f_te_dense, f_te_sparse, resolutions,
                include_ir_baselines=False, train_transformer=False,
            )

            print(
                f"        Fold {f_idx}/5 (tr={len(f_train):,}, te={len(f_test)}): "
                f"R@20 {fa['stage1_recall']['recall_pct']:.2f}->{fb['stage1_recall']['recall_pct']:.2f}% | "
                f"LTR {fa['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f}->{fb['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f} | "
                f"+Rec {fa['models_summary']['Hybrid SPW + LTR + Recency']['mrr']:.4f}->{fb['models_summary']['Hybrid SPW + LTR + Recency']['mrr']:.4f} | "
                f"Alk[H] {fa['models_summary']['Alkhazi et al. (2020) [Hybrid Pool]']['mrr']:.4f}->{fb['models_summary']['Alkhazi et al. (2020) [Hybrid Pool]']['mrr']:.4f}",
                flush=True,
            )

            for cfg_tag, fres in (("config_a", fa), ("config_b", fb)):
                store = per_cfg_folds[cfg_tag]
                store["stage1"].append({"fold": f_idx, **fres["stage1_recall"]})
                for mname in cv_model_keys:
                    mm = fres["raw_models"][mname]
                    store["per_fold"][mname].append({"fold": f_idx, **strip_eval_lists(mm)})
                    store["pooled"][mname]["top1_hits"].extend(mm["top1_hits"])
                    store["pooled"][mname]["rr_list"].extend(mm["rr_list"])
                    store["pooled"][mname]["fold_top1"].append(mm["top1_hits"])
                    store["pooled"][mname]["fold_rr"].append(mm["rr_list"])
                    store["cond_pooled"][mname]["rankings"].extend(mm["rankings_per_bug"])
                    store["cond_pooled"][mname]["pools"].extend(fres["cand_pools"])
                    store["cond_pooled"][mname]["bugs"].extend(f_test)

            f_ltr_diff = compare_feature_matrices(
                fa["ltr_train_data"], fb["ltr_train_data"], "X22", LTR_FEATURE_NAMES_22
            )
            f_alk_diff = compare_feature_matrices(
                fa["alkhazi_train_data"], fb["alkhazi_train_data"], "X15", ALKHAZI_FEATURE_NAMES
            )
            cv_fold_change_accounting.append({
                "fold": f_idx,
                "train_size": len(f_train),
                "test_size": len(f_test),
                "batch_train_excluded_at_fold_tsplit": fb["batch_classifier_train_bugs_excluded_at_tsplit"],
                "stage1_recall_a": fa["stage1_recall"]["recall_pct"],
                "stage1_recall_b": fb["stage1_recall"]["recall_pct"],
                "delta_stage1_recall_pp": round(fb["stage1_recall"]["recall_pct"] - fa["stage1_recall"]["recall_pct"], 2),
                "test_queries_changed_cand_pool": sum(
                    1 for j in range(len(f_test)) if set(fa["cand_pools"][j]) != set(fb["cand_pools"][j])
                ),
                "ltr_groups_a": f_ltr_diff["groups_config_a"],
                "ltr_groups_b": f_ltr_diff["groups_config_b"],
                "ltr_shared_rows_changed_pct": f_ltr_diff["shared_rows_with_any_feature_change_pct"],
                "alkhazi_groups_a": f_alk_diff["groups_config_a"],
                "alkhazi_groups_b": f_alk_diff["groups_config_b"],
                "alkhazi_shared_rows_changed_pct": f_alk_diff["shared_rows_with_any_feature_change_pct"],
            })

        def _summarize_cv(store: dict[str, Any]) -> dict[str, Any]:
            s1_vals = [x["recall_pct"] for x in store["stage1"]]
            summary: dict[str, Any] = {
                "Stage-1 Recall@20": {
                    "recall_mean": round(float(np.mean(s1_vals)), 2),
                    "recall_std": round(float(np.std(s1_vals)), 2),
                    "per_fold": store["stage1"],
                }
            }
            cond_summary: dict[str, Any] = {}
            for mname in cv_model_keys:
                fl = store["per_fold"][mname]
                summary[mname] = {
                    "top1_mean": round(float(np.mean([f["top1"] for f in fl])), 2),
                    "top1_std": round(float(np.std([f["top1"] for f in fl])), 2),
                    "top3_mean": round(float(np.mean([f["top3"] for f in fl])), 2),
                    "top3_std": round(float(np.std([f["top3"] for f in fl])), 2),
                    "top5_mean": round(float(np.mean([f["top5"] for f in fl])), 2),
                    "top5_std": round(float(np.std([f["top5"] for f in fl])), 2),
                    "mrr_mean": round(float(np.mean([f["mrr"] for f in fl])), 4),
                    "mrr_std": round(float(np.std([f["mrr"] for f in fl])), 4),
                    "per_fold": fl,
                }
                cp = store["cond_pooled"][mname]
                cond_summary[mname] = compute_conditional_ranking_metrics(
                    cp["rankings"], cp["pools"], cp["bugs"], resolutions
                )

            # Within-config fold-stratified paired bootstrap + Holm-Bonferroni
            prop_p = store["pooled"]["Hybrid SPW + LTR (Proposed)"]
            holm_keys = [
                "WSM-SPW", "WSM-Uniform", "Most-Frequent-Developer",
                "kNN Majority Voting", "SVM (Candidate Space)",
                "Alkhazi et al. (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [Hybrid Pool]",
            ]
            strat_vs_ltr: dict[str, Any] = {}
            for mname in cv_model_keys:
                if mname == "Hybrid SPW + LTR (Proposed)":
                    continue
                strat_vs_ltr[mname] = fold_stratified_paired_bootstrap_top1_and_mrr(
                    store["pooled"][mname]["fold_top1"], prop_p["fold_top1"],
                    store["pooled"][mname]["fold_rr"], prop_p["fold_rr"],
                )
            adj_m = apply_holm_bonferroni({k: strat_vs_ltr[k]["delta_mrr"]["p_value_two_tailed"] for k in holm_keys})
            adj_t = apply_holm_bonferroni({k: strat_vs_ltr[k]["delta_top1_pp"]["p_value_two_tailed"] for k in holm_keys})
            for k in holm_keys:
                strat_vs_ltr[k]["delta_mrr"]["p_value_holm_two_tailed"] = adj_m[k]
                strat_vs_ltr[k]["delta_mrr"]["significant_holm_at_0.05"] = bool(adj_m[k] < 0.05)
                strat_vs_ltr[k]["delta_top1_pp"]["p_value_holm_two_tailed"] = adj_t[k]
                strat_vs_ltr[k]["delta_top1_pp"]["significant_holm_at_0.05"] = bool(adj_t[k] < 0.05)

            rec_p = store["pooled"]["Hybrid SPW + LTR + Recency"]
            rec_vs = {}
            for ref in [
                "Hybrid SPW + LTR (Proposed)",
                "Alkhazi et al. (2020) [TF-IDF Pool]",
                "Alkhazi et al. (2020) [Hybrid Pool]",
            ]:
                rec_vs[ref] = fold_stratified_paired_bootstrap_top1_and_mrr(
                    store["pooled"][ref]["fold_top1"], rec_p["fold_top1"],
                    store["pooled"][ref]["fold_rr"], rec_p["fold_rr"],
                )

            return {
                "summary": summary,
                "conditional_stage2_pooled": cond_summary,
                "fold_stratified_sig_vs_ltr": strat_vs_ltr,
                "holm_family_keys": holm_keys,
                "fold_stratified_sig_recency_vs_refs": rec_vs,
            }

        cv_a = _summarize_cv(per_cfg_folds["config_a"])
        cv_b = _summarize_cv(per_cfg_folds["config_b"])

        # Direct Config B minus Config A fold-stratified paired bootstrap across all CV models!
        cv_b_minus_a: dict[str, Any] = {}
        for mname in cv_model_keys:
            pa = per_cfg_folds["config_a"]["pooled"][mname]
            pb = per_cfg_folds["config_b"]["pooled"][mname]
            sa = cv_a["summary"][mname]
            sb = cv_b["summary"][mname]
            cv_b_minus_a[mname] = {
                "config_a_top1_mean": sa["top1_mean"],
                "config_b_top1_mean": sb["top1_mean"],
                "delta_top1_pp": round(sb["top1_mean"] - sa["top1_mean"], 2),
                "config_a_top3_mean": sa["top3_mean"],
                "config_b_top3_mean": sb["top3_mean"],
                "delta_top3_pp": round(sb["top3_mean"] - sa["top3_mean"], 2),
                "config_a_top5_mean": sa["top5_mean"],
                "config_b_top5_mean": sb["top5_mean"],
                "delta_top5_pp": round(sb["top5_mean"] - sa["top5_mean"], 2),
                "config_a_mrr_mean": sa["mrr_mean"],
                "config_b_mrr_mean": sb["mrr_mean"],
                "delta_mrr": round(sb["mrr_mean"] - sa["mrr_mean"], 4),
                "fold_stratified_paired_bootstrap_b_minus_a": fold_stratified_paired_bootstrap_top1_and_mrr(
                    pa["fold_top1"], pb["fold_top1"], pa["fold_rr"], pb["fold_rr"]
                ),
            }

        cv_out = {
            "status": "completed",
            "total_pooled_queries": 5 * test_per_fold,
            "config_a_opening_time": cv_a,
            "config_b_strict_completion": cv_b,
            "counterfactual_cv_b_minus_a": cv_b_minus_a,
            "delta_stage1_recall_mean_pp": round(
                cv_b["summary"]["Stage-1 Recall@20"]["recall_mean"]
                - cv_a["summary"]["Stage-1 Recall@20"]["recall_mean"],
                2,
            ),
            "per_fold_change_accounting": cv_fold_change_accounting,
        }

    return {
        "dataset_key": key,
        "dataset_name": ds_name,
        "eligibility_basis_config_b": sched_b.eligibility_basis,
        "single_split_test": single_split_out,
        "temporal_cv_5fold": cv_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Counterfactual Temporal-Eligibility Experiments")
    parser.add_argument(
        "--msr-dir",
        type=Path,
        required=True,
        help="Explicit local path to MSR 2013 raw Mozilla JSON directory (fails closed if missing).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DS_KEYS,
        choices=DS_KEYS,
        help="Datasets to run (default: all four).",
    )
    parser.add_argument(
        "--no-cv",
        action="store_true",
        help="Skip 5-fold expanding-window temporal CV (not recommended for full study).",
    )
    parser.add_argument(
        "--include-transformer",
        choices=["none", "thunderbird", "all"],
        default="thunderbird",
        help="Train fresh zero-cache DistilRoBERTa under Config A & B on selected datasets.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path(__file__).resolve().parent / "counterfactual_results.json",
        help="Output JSON file path.",
    )
    args = parser.parse_args(argv)

    t_global = time.time()
    set_all_seeds(GLOBAL_SEED)

    # Fail-closed check for explicit raw MSR 2013 directory
    msr_cache = RawMSRCache(args.msr_dir)

    # Record exact source, dataset, and redacted MSR input hashes
    input_hashes: dict[str, dict[str, Any]] = {}
    for rel in [
        "experiments/temporal_eligibility_counterfactual/independent_discrepancy_reproduction.py",
        "experiments/temporal_eligibility_counterfactual/temporal_eligibility.py",
        "experiments/temporal_eligibility_counterfactual/run_counterfactual_experiments.py",
        "results/canonical_results.json",
    ]:
        p = REPO_ROOT / rel
        if p.exists():
            input_hashes[rel] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    for key in args.datasets:
        csv_rel = DATASETS[key]["csv"]
        p = REPO_ROOT / csv_rel
        input_hashes[f"csv_{key}"] = {"path": csv_rel, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    for fn in ["resolution.json", "bug_status.json", "reports.json", "assigned_to.json"]:
        p = args.msr_dir / fn
        input_hashes[f"msr_raw_{fn}"] = {
            "path": f"{REDACTED_MSR_LABEL}/{fn}",
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    canon_path = REPO_ROOT / "results/canonical_results.json"
    canon_ref = json.loads(canon_path.read_text(encoding="utf-8")) if canon_path.exists() else None

    print("Loading pinned offline SentenceTransformer (all-MiniLM-L6-v2)...", flush=True)
    sbert = load_offline_sentence_transformer("all-MiniLM-L6-v2")
    proto_vecs = sbert.encode(PROTO_TEXTS, show_progress_bar=False).astype(np.float32)

    datasets_out: dict[str, Any] = {}
    for key in args.datasets:
        do_tr = (args.include_transformer == "all") or (
            args.include_transformer == "thunderbird" and key == "thunderbird"
        )
        ds_res = run_dataset_counterfactual(
            key, sbert, proto_vecs, msr_cache,
            run_cv=not args.no_cv,
            train_transformer=do_tr,
            canon_ref=canon_ref,
        )
        datasets_out[ds_res["dataset_name"]] = ds_res

    output = {
        "metadata": {
            "script": "experiments/temporal_eligibility_counterfactual/run_counterfactual_experiments.py",
            "script_version": SCRIPT_VERSION,
            "repo_head_sha": git_head_sha(REPO_ROOT),
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": GLOBAL_SEED,
            "msr_archive_label": REDACTED_MSR_LABEL,
            "reused_stale_checkpoints": False,
            "include_transformer_mode": args.include_transformer,
            "run_5fold_cv": not args.no_cv,
            "total_elapsed_seconds": round(time.time() - t_global, 2),
        },
        "input_hashes": input_hashes,
        "datasets": datasets_out,
    }

    serialized = json.dumps(output, indent=2)
    leaks = check_privacy_clean(serialized)
    if leaks:
        raise RuntimeError(f"Privacy violation detected in counterfactual JSON: {leaks}")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(serialized + "\n", encoding="utf-8")
    out_sha = sha256_file(args.output_json)
    print(f"\n[OK] Counterfactual experiments finished in {output['metadata']['total_elapsed_seconds']:.1f}s")
    print(f"[OK] Saved -> {args.output_json} (sha256={out_sha})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
