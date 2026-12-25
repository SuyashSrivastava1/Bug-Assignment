"""
experiments/temporal_eligibility_counterfactual/run_config_c_counterfactual.py

Full Isolated Counterfactual Runner for Config A (Exact Canonical Opening-Time),
Config B (Strict Completion-Time), Incremental Leak-Dimension Ablations, and
Config C (Strict Completion-Time + As-Of-Query Assignment-History + Exact Mozilla
FIXED Fix-Time + C-2 Opening-Time Metadata Reconstruction) across all 4 datasets
for IEEE Access Manuscript Access-2026-58588.

Key Guarantees:
  1. Strictly READ-ONLY toward all official repository artifacts (`results/canonical_results.json`,
     `tables/`, `figures/`, `final_revised_submission/`, `data/`, `src/`, `scripts/`, `models/`)
     AND preserves previous Config A/B outputs (`counterfactual_results.json`) untouched.
  2. Exact Canonical Config A Parity (Req #6): encodes `train_bugs` ALONE (`batch_size=32`) and
     `test_bugs` ALONE (`batch_size=32`) via pinned offline `all-MiniLM-L6-v2` (and per-fold
     `batch_size=32` in 5-fold CV), matching `BugAssigner` / `LTRDataBuilder` execution path
     for bit-exact 11/11 single-split parity across all 4 repositories.
  3. Zero Stale Checkpoints: trains all XGBRanker and DistilRoBERTa models fresh from scratch
     in isolated temporary directories (`seed=42`, `reused_stale_checkpoints=False`), hashing
     every trained checkpoint.
  4. Shared Embeddings Within Matched-Text Comparisons: Config A, Config B, B+Assign,
     B+Assign+FixTimeB, B+Assign+FixTimeC, and C_matched_text share the exact same `(tr_dense, te_dense)`
     matrix; Config C re-encodes opening-time `Summary` text via the exact same pinned MiniLM
     model at `batch_size=32`.
  5. Explicit Eclipse Separation: Eclipse IDE lacks raw Bugzilla transition histories and is
     labelled `conservative_csv_changed_proxy_only` (Config A vs Config B only; Config C is
     explicitly marked `not_applicable_no_raw_msr_history`, never fabricated).
  6. Rigorous Statistics (Req #5): explicit named test families with Holm-Bonferroni adjusted
     p-values (`p_holm_two_tailed`) alongside raw p-values (`p_raw_two_tailed`), 95% CIs, exact
     McNemar's tests (raw & Holm), AND temporal block-bootstrap sensitivity (`L=10`, `L=20`) on
     both single-split (`N=200`) and 5-fold expanding-window temporal CV (`N=8,010`).
  7. Full Provenance (Req #7): records live `HEAD`, `working_tree_dirty`, exact package versions,
     SHA-256 of every imported source module, CSV dataset, raw MSR JSON, model config, and fresh
     checkpoint, with strict privacy path-leak verification before writing output JSON.

Usage:
    python experiments/temporal_eligibility_counterfactual/run_config_c_counterfactual.py \
        --msr-dir <PATH_TO_MSR2013_MOZILLA_DIR> \
        --transformer-mode all \
        --output-json experiments/temporal_eligibility_counterfactual/config_c_counterfactual_results.json
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import random
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch
import transformers
import xgboost as xgb
import sentence_transformers
import huggingface_hub
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.dataset_utils import (
    DATASETS,
    compute_conditional_ranking_metrics,
    compute_ranking_metrics,
    load_canonical_split,
)

GLOBAL_SEED = 42
from src.models.assigner import (
    PINNED_SENTENCE_TRANSFORMER_REVISIONS,
    PROTOTYPE_SENTENCES,
    load_offline_sentence_transformer,
)
from src.models.developer import Developer
from src.models.transformer_classifier import (
    PINNED_TRANSFORMER_REVISIONS,
    TransformerBugClassifier,
)
from experiments.temporal_eligibility_counterfactual.assignment_history_audit import (
    AssignedToSchedule,
    build_mozilla_assigned_to_schedule,
    get_git_provenance,
    run_full_assignment_history_audit,
)
from experiments.temporal_eligibility_counterfactual.fix_time_and_c2_audit import (
    ExtendedMSRCache,
    FixTimeSchedule,
    audit_c2_opening_metadata,
    audit_fix_time_reconstruction,
    build_csv_fix_time_schedule,
    build_mozilla_fix_time_schedule,
    reconstruct_opening_metadata_bugs,
)
from experiments.temporal_eligibility_counterfactual.independent_discrepancy_reproduction import (
    REDACTED_MSR_LABEL,
    check_privacy_clean,
    sha256_file,
)
from experiments.temporal_eligibility_counterfactual.statistical_validation import (
    apply_holm_to_family_entries,
    build_cv_paired_entry,
    build_single_split_paired_entry,
)
from experiments.temporal_eligibility_counterfactual.temporal_eligibility import (
    TemporalEligibilitySchedule,
    build_eclipse_conservative_schedule,
    build_mozilla_strict_completion_schedule,
    build_opening_time_schedule,
)

RUNNER_VERSION = "2.0.0-config-c-full-temporal-validation"

LTR_HYPERPARAMS = {
    "objective": "rank:ndcg",
    "eval_metric": "ndcg@5",
    "tree_method": "hist",
    "n_estimators": 150,
    "max_depth": 4,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 5,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": GLOBAL_SEED,
}

ALKHAZI_HYPERPARAMS = dict(LTR_HYPERPARAMS)

LTR_FEATURE_NAMES_22 = [
    "experience", "fix_time", "success_rate", "workload", "domain_skill", "knn_affinity",
    "component_match", "num_past_bugs_fixed", "cosine_sim_max", "cosine_sim_mean",
    "severity_is_critical", "severity_is_normal", "severity_is_minor",
    "proto_experience", "proto_fix_time", "proto_success_rate",
    "proto_workload", "proto_domain_skill", "proto_knn_affinity",
    "recent_activity_30d", "recent_activity_90d", "recency_days",
]

ALKHAZI_FEATURE_NAMES_15 = [
    "tfidf_sim_max", "tfidf_sim_mean", "tfidf_sim_top5_mean",
    "tfidf_topk_freq", "tfidf_topk_sim_sum",
    "component_match", "component_fix_count", "component_fix_ratio",
    "product_match", "product_fix_count",
    "experience", "recent_activity_30d", "recent_activity_90d",
    "recency_days", "mean_fix_time",
]

IMPORTED_SOURCE_DEPS = [
    "src/evaluation/dataset_utils.py",
    "src/loaders/base.py",
    "src/loaders/csv_loader.py",
    "src/models/bug.py",
    "src/models/developer.py",
    "src/models/assigner.py",
    "src/models/ltr_data_builder.py",
    "src/models/ltr_trainer.py",
    "src/models/alkhazi_ltr.py",
    "src/models/transformer_classifier.py",
    "experiments/temporal_eligibility_counterfactual/independent_discrepancy_reproduction.py",
    "experiments/temporal_eligibility_counterfactual/temporal_eligibility.py",
    "experiments/temporal_eligibility_counterfactual/assignment_history_audit.py",
    "experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py",
    "experiments/temporal_eligibility_counterfactual/statistical_validation.py",
    "experiments/temporal_eligibility_counterfactual/run_config_c_counterfactual.py",
]


def _seed_all(seed: int = GLOBAL_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _train_xgb_ranker(X: np.ndarray, y: np.ndarray, groups: list[int], params: dict[str, Any]) -> tuple[xgb.XGBRanker, str]:
    model = xgb.XGBRanker(**params)
    model.fit(X, y, group=groups, verbose=False)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "model.json"
        model.save_model(str(p))
        h = sha256_file(p)
    return model, h


def _compute_wsm_weights(raw_proto_scores: np.ndarray, severity: str, smoothing: float = 0.05) -> np.ndarray:
    sev_s = 1.0 if severity == "critical" else (0.0 if severity == "minor" else 0.5)
    m_sev = np.array([1.0, 1.0 + 0.5 * sev_s, 1.0 + 0.3 * sev_s, 1.0 + 0.4 * (1.0 - sev_s), 1.0, 1.0], dtype=np.float64)
    w = (raw_proto_scores * m_sev) + smoothing
    return w / float(w.sum())


def _canonical_encode_split(sbert_model, train_bugs: list, test_bugs: list) -> tuple[np.ndarray, np.ndarray]:
    """
    Canonical `BugAssigner` encoding path (Req #6):
      - encodes `train_bugs` ALONE at `batch_size=32`
      - encodes `test_bugs` ALONE at `batch_size=32`
    Guarantees bit-exact parity with `scripts/run_all_experiments.py` and `results/canonical_results.json`.
    """
    tr_dn = sbert_model.encode(
        [b.description for b in train_bugs], batch_size=32, show_progress_bar=False
    ).astype(np.float32)
    te_dn = sbert_model.encode(
        [b.description for b in test_bugs], batch_size=32, show_progress_bar=False
    ).astype(np.float32)
    return tr_dn, te_dn


# ---------------------------------------------------------------------------
# Full Temporal-Aware Corpus Engine (Supports Config A, Config B, and Config C)
# ---------------------------------------------------------------------------

class FullTemporalCorpusIndex:
    """
    Vectorized, leak-free corpus index supporting arbitrary combinations of:
      - TemporalEligibilitySchedule (Config A opening-time vs Config B/C strict completion-time),
      - Optional AssignedToSchedule (None -> CSV Assignee; non-None -> strict as-of-query `assigned_to.json`),
      - FixTimeSchedule (Variant A CSV Changed, Variant B exact as-of-query FIXED, Variant C conservative),
      - Metadata-reconstructed Bug list (CSV vs C-2 opening-time Component/Product/Severity/Summary).
    """

    def __init__(
        self,
        train_bugs: list,
        train_devs: list[Developer],
        resolutions: dict,
        dense_embs: np.ndarray,
        sparse_mat,
        tfidf_vec: TfidfVectorizer,
        proto_vecs: np.ndarray,
        *,
        asgn_schedule: AssignedToSchedule | None = None,
        ft_schedule: FixTimeSchedule | None = None,
    ) -> None:
        self.train_bugs = train_bugs
        self.resolutions = resolutions
        self.n_train = len(train_bugs)
        self.asgn_schedule = asgn_schedule
        self.ft_schedule = ft_schedule if ft_schedule is not None else build_csv_fix_time_schedule("default", train_bugs)
        self.default_fix_time = self.ft_schedule.default_fix_time_hours

        self.dev_by_id: dict[int, Developer] = {int(d.id): d for d in train_devs}
        # Register any auxiliary historical human devs observed in `assigned_to.json`
        if asgn_schedule is not None:
            for aux_id in asgn_schedule.auxiliary_dev_ids:
                if aux_id not in self.dev_by_id:
                    self.dev_by_id[aux_id] = Developer(
                        id=aux_id,
                        name=asgn_schedule.dev_id_to_email.get(aux_id, f"aux_dev_{aux_id}"),
                        experience=0,
                        fix_time=self.default_fix_time,
                        success_rate=100.0,
                        workload=0.0,
                        domain_skill=50.0,
                    )
        self.dev_id_set = set(self.dev_by_id.keys())
        self.all_devs_sorted = [self.dev_by_id[did] for did in sorted(self.dev_id_set)]

        self.dense = dense_embs.astype(np.float32, copy=False)
        self.dense_norm = self.dense / np.maximum(np.linalg.norm(self.dense, axis=1, keepdims=True), 1e-9)
        self.sparse = sparse_mat
        self.tfidf = tfidf_vec
        self.proto_vecs = proto_vecs
        self.proto_scores_all = ((cosine_similarity(self.dense, proto_vecs) + 1.0) / 2.0).astype(np.float64)

        # Integer-encode components & products (empty "" gets ID -1 so "" never matches ""!)
        comp_to_id: dict[str, int] = {}
        prod_to_id: dict[str, int] = {}
        self.bug_comp_id = np.full(self.n_train, -1, dtype=np.int32)
        self.bug_prod_id = np.full(self.n_train, -1, dtype=np.int32)
        self.bug_csv_dev = np.full(self.n_train, -1, dtype=np.int64)
        self.bug_created = np.empty(self.n_train, dtype=np.float64)

        dev_possible_idxs: dict[int, set[int]] = {}
        for i, b in enumerate(train_bugs):
            c = (b.module or "").strip()
            if c:
                if c not in comp_to_id:
                    comp_to_id[c] = len(comp_to_id)
                self.bug_comp_id[i] = comp_to_id[c]

            p = (getattr(b, "product", "") or "").strip()
            if p:
                if p not in prod_to_id:
                    prod_to_id[p] = len(prod_to_id)
                self.bug_prod_id[i] = prod_to_id[p]

            did = resolutions.get(b.id)
            if did is not None:
                self.bug_csv_dev[i] = int(did)
                if asgn_schedule is None:
                    dev_possible_idxs.setdefault(int(did), set()).add(i)
            self.bug_created[i] = float(getattr(b, "created_at", 0.0))

        # Populate exact possible bug indices per dev when `asgn_schedule` is active
        if asgn_schedule is not None:
            for i in range(self.n_train):
                sd = int(asgn_schedule.static_dev_ids[i])
                if sd > 0:
                    dev_possible_idxs.setdefault(sd, set()).add(i)
                elif sd == 0:
                    _, dids = asgn_schedule.dynamic_timelines[i]
                    for d in dids:
                        if d > 0:
                            dev_possible_idxs.setdefault(int(d), set()).add(i)

        self.comp_to_id = comp_to_id
        self.prod_to_id = prod_to_id
        self.dev_idx_arr: dict[int, np.ndarray] = {}
        self.dev_created_arr: dict[int, np.ndarray] = {}
        self.dev_comp_arr: dict[int, np.ndarray] = {}
        self.dev_prod_arr: dict[int, np.ndarray] = {}
        for did, idx_set in dev_possible_idxs.items():
            arr = np.array(sorted(idx_set), dtype=np.int32)
            self.dev_idx_arr[did] = arr
            self.dev_created_arr[did] = self.bug_created[arr]
            self.dev_comp_arr[did] = self.bug_comp_id[arr]
            self.dev_prod_arr[did] = self.bug_prod_id[arr]

    def resolve_obs_state_at(
        self,
        query_ts: float,
        elig_schedule: TemporalEligibilitySchedule,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return `(obs_dev_ids, effective_elig_mask, ft_valid_mask, ft_hours)` strictly at `query_ts`.
          - When `asgn_schedule is None` (Config A & B):
              * `effective_elig_mask = elig_schedule.eligible_mask(query_ts)`
              * `obs_dev_ids = where(effective_elig_mask, bug_csv_dev, -1)`
              * `ft_base_mask = elig_schedule.fix_time_eligible_mask(query_ts)`
          - When `asgn_schedule is not None` (Config C):
              * `base_elig = elig_schedule.eligible_mask(query_ts)`
              * `obs_dev_ids = asgn_schedule.dev_ids_at(query_ts, base_elig)`
              * `effective_elig_mask = obs_dev_ids > 0`
              * `ft_base_mask = effective_elig_mask`
        """
        base_elig = elig_schedule.eligible_mask(query_ts)
        if self.asgn_schedule is None:
            obs_dev_ids = np.where(base_elig, self.bug_csv_dev, -1)
            eff_elig = base_elig & (self.bug_csv_dev > 0)
            ft_base = elig_schedule.fix_time_eligible_mask(query_ts) & (self.bug_csv_dev > 0)
        else:
            obs_dev_ids = self.asgn_schedule.dev_ids_at(query_ts, base_elig)
            eff_elig = obs_dev_ids > 0
            ft_base = eff_elig

        ft_valid, ft_hours = self.ft_schedule.fix_time_values_at(query_ts, ft_base)
        return obs_dev_ids, eff_elig, ft_valid, ft_hours

    def get_dev_stats(
        self,
        did: int,
        query_comp_id: int,
        query_prod_id: int,
        query_ts: float,
        obs_dev_ids: np.ndarray,
        ft_valid_mask: np.ndarray,
        ft_hours: np.ndarray,
        *,
        ft_csv_mode_for_config_a: bool = False,
        ft_base_mask_config_a: np.ndarray | None = None,
    ) -> tuple[np.ndarray, float, float, float, bool, float, float, float, float, float]:
        """
        Compute exact developer temporal attributes strictly over bugs whose
        observable developer at `query_ts` is `did`.
        """
        idx_arr = self.dev_idx_arr.get(did)
        if idx_arr is None or len(idx_arr) == 0:
            return (np.empty(0, dtype=np.int32), 0.0, self.default_fix_time, 50.0, False, 0.0, 0.0, 0.0, 0.0, 3650.0)

        v_sub = (obs_dev_ids[idx_arr] == did)
        valid_indices = idx_arr[v_sub]
        exp = float(len(valid_indices))

        if ft_csv_mode_for_config_a and ft_base_mask_config_a is not None:
            # Config A exact parity: fix_time uses closed_at < query_ts over dev's CSV bugs
            f_sub = ft_base_mask_config_a[idx_arr]
        else:
            f_sub = v_sub & ft_valid_mask[idx_arr]

        if f_sub.any():
            ft = float(ft_hours[idx_arr[f_sub]].mean())
        else:
            ft = self.default_fix_time

        if len(valid_indices) > 0:
            v_comps = self.dev_comp_arr[did][v_sub]
            non_empty_comps = v_comps[v_comps >= 0]
            n_comps = int(len(np.unique(non_empty_comps))) if len(non_empty_comps) > 0 else 0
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
        elig_schedule: TemporalEligibilitySchedule,
        *,
        k: int = 20,
        alpha: float = 0.5,
        batch_size: int = 512,
    ) -> dict[str, Any]:
        """Replay Stage-1 + 22-dim LTR feature construction across `train_bugs`."""
        all_features: list[list[float]] = []
        all_labels: list[float] = []
        groups: list[int] = []
        group_bug_ids: list[str] = []
        row_keys: list[tuple[str, int]] = []
        unique_devs_seen: set[int] = set()
        skipped_ambig_target = 0

        is_config_a_ft = (elig_schedule.mode == "opening_time_baseline" and self.asgn_schedule is None)
        w_dense = float(alpha)
        w_sparse = 1.0 - w_dense

        for start in range(0, self.n_train, batch_size):
            end = min(self.n_train, start + batch_size)
            sim_d = self.dense_norm[start:end] @ self.dense_norm.T
            sim_s = (self.sparse[start:end] @ self.sparse.T).toarray().astype(np.float32)
            sims_batch = (sim_d * w_dense) + (sim_s * w_sparse)

            for offset, bi in enumerate(range(start, end)):
                bug = self.train_bugs[bi]
                actual_dev_id = self.resolutions.get(bug.id)
                if actual_dev_id is None:
                    continue
                actual_dev_id = int(actual_dev_id)

                # Under strict assigned_to mode (Config C), never train on an ambiguous-resolver query!
                if self.asgn_schedule is not None and int(self.asgn_schedule.static_dev_ids[bi]) == -1:
                    skipped_ambig_target += 1
                    continue

                qts = self.bug_created[bi]
                obs_dev_ids, eff_elig, ft_valid, ft_hours = self.resolve_obs_state_at(qts, elig_schedule)
                ft_base_a = (elig_schedule.fix_time_eligible_mask(qts) & ft_valid) if is_config_a_ft else None

                sims = sims_batch[offset].copy()
                sims[~eff_elig] = -1.0
                sims[bi] = -1.0

                if len(sims) <= k:
                    top_k_indices = np.argsort(sims)[::-1]
                else:
                    part = np.argpartition(sims, -k)[-k:]
                    top_k_indices = part[np.argsort(sims[part])[::-1]]

                cand_ids: set[int] = set()
                for idx in top_k_indices:
                    if sims[idx] < 0:
                        continue
                    did = int(obs_dev_ids[idx])
                    if did > 0 and did in self.dev_id_set:
                        cand_ids.add(did)

                if actual_dev_id not in cand_ids or actual_dev_id not in self.dev_id_set:
                    continue

                avail_ids = sorted(cand_ids)
                proto_scores = self.proto_scores_all[bi]
                sev_crit = 1.0 if bug.severity == "critical" else 0.0
                sev_norm = 1.0 if bug.severity == "normal" else 0.0
                sev_min = 1.0 if bug.severity == "minor" else 0.0
                q_cid = int(self.bug_comp_id[bi])
                q_pid = int(self.bug_prod_id[bi])

                bug_feats: list[list[float]] = []
                bug_lbls: list[float] = []
                for did in avail_ids:
                    dev = self.dev_by_id[did]
                    valid_idx, exp, ft, ds, comp_match, _, _, c30, c90, rec_d = self.get_dev_stats(
                        did, q_cid, q_pid, qts, obs_dev_ids, ft_valid, ft_hours,
                        ft_csv_mode_for_config_a=is_config_a_ft,
                        ft_base_mask_config_a=ft_base_a,
                    )
                    if len(valid_idx) > 0:
                        sd = sims[valid_idx]
                        knn_aff = float(sd.mean())
                        sim_max = float(sd.max())
                    else:
                        knn_aff = 0.0
                        sim_max = 0.0

                    bug_feats.append([
                        exp, ft, dev.success_rate, dev.workload, ds, knn_aff,
                        1.0 if comp_match else 0.0, float(len(valid_idx)), sim_max, knn_aff,
                        sev_crit, sev_norm, sev_min,
                        float(proto_scores[0]), float(proto_scores[1]), float(proto_scores[2]),
                        float(proto_scores[3]), float(proto_scores[4]), float(proto_scores[5]),
                        c30, c90, rec_d,
                    ])
                    bug_lbls.append(1.0 if did == actual_dev_id else 0.0)
                    row_keys.append((str(bug.id), did))
                    unique_devs_seen.add(did)

                all_features.extend(bug_feats)
                all_labels.extend(bug_lbls)
                groups.append(len(avail_ids))
                group_bug_ids.append(str(bug.id))

        X = np.array(all_features, dtype=np.float64) if all_features else np.empty((0, 22), dtype=np.float64)
        y = np.array(all_labels, dtype=np.float64) if all_labels else np.empty((0,), dtype=np.float64)
        return {
            "X_22": X,
            "y": y,
            "groups": groups,
            "group_bug_ids": group_bug_ids,
            "row_keys": row_keys,
            "n_unique_devs": len(unique_devs_seen),
            "skipped_ambig_target": skipped_ambig_target,
        }

    def build_alkhazi_training_data(
        self,
        elig_schedule: TemporalEligibilitySchedule,
        *,
        k: int = 20,
        batch_size: int = 512,
    ) -> dict[str, Any]:
        """Replay Alkhazi et al. (2020) 15-dim TF-IDF LTR training construction."""
        all_features: list[list[float]] = []
        all_labels: list[float] = []
        groups: list[int] = []
        group_bug_ids: list[str] = []
        row_keys: list[tuple[str, int]] = []
        unique_devs_seen: set[int] = set()

        is_config_a_ft = (elig_schedule.mode == "opening_time_baseline" and self.asgn_schedule is None)

        for start in range(0, self.n_train, batch_size):
            end = min(self.n_train, start + batch_size)
            sims_batch = (self.sparse[start:end] @ self.sparse.T).toarray().astype(np.float32)

            for offset, bi in enumerate(range(start, end)):
                bug = self.train_bugs[bi]
                actual_dev_id = self.resolutions.get(bug.id)
                if actual_dev_id is None:
                    continue
                actual_dev_id = int(actual_dev_id)
                if self.asgn_schedule is not None and int(self.asgn_schedule.static_dev_ids[bi]) == -1:
                    continue

                qts = self.bug_created[bi]
                obs_dev_ids, eff_elig, ft_valid, ft_hours = self.resolve_obs_state_at(qts, elig_schedule)
                ft_base_a = (elig_schedule.fix_time_eligible_mask(qts) & ft_valid) if is_config_a_ft else None

                sims = sims_batch[offset].copy()
                sims[~eff_elig] = -1.0
                sims[bi] = -1.0

                if len(sims) <= k:
                    top_k_indices = np.argsort(sims)[::-1]
                else:
                    part = np.argpartition(sims, -k)[-k:]
                    top_k_indices = part[np.argsort(sims[part])[::-1]]

                topk_dev_sims: dict[int, list[float]] = {}
                avail_ids: list[int] = []
                for idx in top_k_indices:
                    if sims[idx] < 0:
                        continue
                    did = int(obs_dev_ids[idx])
                    if did > 0:
                        if did not in topk_dev_sims:
                            topk_dev_sims[did] = []
                            avail_ids.append(did)
                        topk_dev_sims[did].append(float(sims[idx]))

                if actual_dev_id not in topk_dev_sims or not avail_ids:
                    continue
                q_cid = int(self.bug_comp_id[bi])
                q_pid = int(self.bug_prod_id[bi])

                for did in avail_ids:
                    valid_idx, exp, ft, _, comp_match, comp_cnt, prod_cnt, c30, c90, rec_d = self.get_dev_stats(
                        did, q_cid, q_pid, qts, obs_dev_ids, ft_valid, ft_hours,
                        ft_csv_mode_for_config_a=is_config_a_ft,
                        ft_base_mask_config_a=ft_base_a,
                    )
                    if len(valid_idx) > 0:
                        sd = sims[valid_idx]
                        s_max = float(sd.max())
                        s_mean = float(sd.mean())
                        s_top5 = float(np.sort(sd)[-5:].mean()) if len(sd) >= 5 else s_mean
                    else:
                        s_max = s_mean = s_top5 = 0.0

                    tk = topk_dev_sims.get(did, [])
                    comp_ratio = (comp_cnt / exp) if exp > 0.0 else 0.0
                    all_features.append([
                        s_max, s_mean, s_top5,
                        float(len(tk)), float(sum(tk)),
                        1.0 if comp_match else 0.0, comp_cnt, comp_ratio,
                        1.0 if prod_cnt > 0.0 else 0.0, prod_cnt,
                        exp, c30, c90, rec_d, ft,
                    ])
                    all_labels.append(1.0 if did == actual_dev_id else 0.0)
                    row_keys.append((str(bug.id), did))
                    unique_devs_seen.add(did)

                groups.append(len(avail_ids))
                group_bug_ids.append(str(bug.id))

        X = np.array(all_features, dtype=np.float64) if all_features else np.empty((0, 15), dtype=np.float64)
        y = np.array(all_labels, dtype=np.float64) if all_labels else np.empty((0,), dtype=np.float64)
        return {
            "X_15": X,
            "y": y,
            "groups": groups,
            "group_bug_ids": group_bug_ids,
            "row_keys": row_keys,
            "n_unique_devs": len(unique_devs_seen),
        }


# ---------------------------------------------------------------------------
# Feature-Diff Helper
# ---------------------------------------------------------------------------

def diff_training_datasets(
    data_a: dict[str, Any],
    data_b: dict[str, Any],
    x_key: str,
    feature_names: list[str],
    *,
    atol: float = 1e-7,
) -> dict[str, Any]:
    g_a = set(data_a["group_bug_ids"])
    g_b = set(data_b["group_bug_ids"])
    idx_a = {rk: i for i, rk in enumerate(data_a["row_keys"])}
    idx_b = {rk: i for i, rk in enumerate(data_b["row_keys"])}
    shared_keys = sorted(set(idx_a.keys()) & set(idx_b.keys()))

    Xa = data_a[x_key]
    Xb = data_b[x_key]
    n_shared = len(shared_keys)
    per_feat: dict[str, dict[str, Any]] = {}
    any_changed = 0

    if n_shared > 0:
        ia = np.array([idx_a[k] for k in shared_keys], dtype=np.int64)
        ib = np.array([idx_b[k] for k in shared_keys], dtype=np.int64)
        sub_a = Xa[ia]
        sub_b = Xb[ib]
        diff_mat = np.abs(sub_a - sub_b) > atol
        any_changed = int(np.any(diff_mat, axis=1).sum())
        for fi, fn in enumerate(feature_names):
            ch = int(diff_mat[:, fi].sum())
            per_feat[fn] = {
                "changed_rows": ch,
                "pct_of_shared_rows": round(100.0 * ch / n_shared, 2),
            }
    else:
        for fn in feature_names:
            per_feat[fn] = {"changed_rows": 0, "pct_of_shared_rows": 0.0}

    return {
        "groups_ref": len(g_a),
        "groups_new": len(g_b),
        "groups_shared": len(g_a & g_b),
        "groups_dropped": len(g_a - g_b),
        "groups_added": len(g_b - g_a),
        "candidate_rows_ref": len(idx_a),
        "candidate_rows_new": len(idx_b),
        "candidate_rows_shared": n_shared,
        "candidate_rows_dropped": len(idx_a) - n_shared,
        "candidate_rows_added": len(idx_b) - n_shared,
        "shared_rows_with_any_feature_change": any_changed,
        "shared_rows_with_any_feature_change_pct": round(100.0 * any_changed / max(1, n_shared), 2),
        "unique_devs_ref": data_a["n_unique_devs"],
        "unique_devs_new": data_b["n_unique_devs"],
        "per_feature_changes_on_shared_rows": per_feat,
    }


# ---------------------------------------------------------------------------
# Single-Split Evaluator for Any Configuration (A, B, Intermediate, or C)
# ---------------------------------------------------------------------------

def evaluate_configuration(
    corpus: FullTemporalCorpusIndex,
    elig_schedule: TemporalEligibilitySchedule,
    test_bugs: list,
    te_dense: np.ndarray,
    te_sparse,
    resolutions: dict,
    *,
    k: int = 20,
    alpha: float = 0.5,
    include_ir_baselines: bool = True,
    train_transformer: bool = False,
    transformer_epochs: int = 3,
    transformer_bs: int = 32,
) -> dict[str, Any]:
    """Train all models from scratch under `(corpus, elig_schedule)` and evaluate on `test_bugs`."""
    t0 = time.time()
    _seed_all(GLOBAL_SEED)

    # 1. Build training replay matrices (LTR 22-dim & Alkhazi 15-dim)
    ltr_data = corpus.build_ltr_training_data(elig_schedule, k=k, alpha=alpha)
    alk_data = corpus.build_alkhazi_training_data(elig_schedule, k=k)

    # 2. Train fresh XGBRanker models from scratch (zero checkpoint reuse)
    model_hashes: dict[str, str] = {}
    ltr_19, model_hashes["hybrid_spw_ltr_19_sha256"] = _train_xgb_ranker(
        ltr_data["X_22"][:, :19], ltr_data["y"], ltr_data["groups"], LTR_HYPERPARAMS
    )
    ltr_22, model_hashes["hybrid_spw_ltr_recency_22_sha256"] = _train_xgb_ranker(
        ltr_data["X_22"], ltr_data["y"], ltr_data["groups"], LTR_HYPERPARAMS
    )
    ltr_nospw_13, model_hashes["ltr_no_spw_13_sha256"] = _train_xgb_ranker(
        ltr_data["X_22"][:, :13], ltr_data["y"], ltr_data["groups"], LTR_HYPERPARAMS
    )
    alk_15, model_hashes["alkhazi_ltr_15_sha256"] = _train_xgb_ranker(
        alk_data["X_15"], alk_data["y"], alk_data["groups"], ALKHAZI_HYPERPARAMS
    )

    # 3. Batch classifiers trained strictly on bugs eligible (with valid human dev) at T_split
    t_split = float(test_bugs[0].created_at)
    obs_tsplit, elig_tsplit, _, _ = corpus.resolve_obs_state_at(t_split, elig_schedule)
    batch_indices = np.where(elig_tsplit)[0]
    batch_train_bugs = [corpus.train_bugs[int(i)] for i in batch_indices]
    batch_train_y = [int(obs_tsplit[int(i)]) for i in batch_indices]
    batch_res_map = {batch_train_bugs[m].id: batch_train_y[m] for m in range(len(batch_train_bugs))}

    # Popularity ranking strictly from eligible batch_train_y
    pop_counts = Counter(batch_train_y)
    pop_order = [did for did, _ in sorted(pop_counts.items(), key=lambda x: (-x[1], x[0]))]

    # SVM trained strictly on batch_indices with batch_train_y (exact canonical LinearSVC config)
    svm_vec = TfidfVectorizer(stop_words="english", max_df=0.8, max_features=20000)
    X_svm_tr = svm_vec.fit_transform([b.description for b in batch_train_bugs])
    X_svm_te = svm_vec.transform([b.description for b in test_bugs])
    le_svm = LabelEncoder()
    y_svm_enc = le_svm.fit_transform([str(d) for d in batch_train_y])
    svm_clf = LinearSVC(C=1.0, max_iter=2000, dual=True, random_state=GLOBAL_SEED)
    svm_clf.fit(X_svm_tr, y_svm_enc)
    svm_classes = [int(c) for c in le_svm.classes_]
    svm_cmap = {cid: idx for idx, cid in enumerate(svm_classes)}
    svm_scores = svm_clf.decision_function(X_svm_te)
    if svm_scores.ndim == 1:
        svm_scores = np.column_stack([-svm_scores, svm_scores])

    # Optional fresh zero-cache DistilRoBERTa trained strictly on batch_train_bugs & batch_res_map
    tr_full_rankings: list[list[int]] | None = None
    tr_cand_rankings: list[list[int]] | None = None
    transformer_meta: dict[str, Any] | None = None
    clf_tr = None
    if train_transformer:
        t_tr0 = time.time()
        with tempfile.TemporaryDirectory() as td:
            clf_tr = TransformerBugClassifier(model_name="distilroberta-base", max_length=48)
            clf_tr.fit(
                batch_train_bugs, batch_res_map,
                epochs=transformer_epochs, batch_size=transformer_bs, lr=5e-5, seed=GLOBAL_SEED,
                save_dir=td, data_hash=f"{elig_schedule.dataset_key}_{elig_schedule.mode}_{len(batch_train_bugs)}",
            )
            tr_full_rankings = clf_tr.predict_rankings(test_bugs, cand_pools=None)
            w_p = Path(td) / "model.safetensors"
            if not w_p.exists():
                w_p = Path(td) / "pytorch_model.bin"
            m_p = Path(td) / "meta.json"
            transformer_meta = {
                "trained_from_scratch": True,
                "reused_stale_checkpoint": False,
                "model_name": "distilroberta-base",
                "pinned_revision": PINNED_TRANSFORMER_REVISIONS["distilroberta-base"],
                "max_length": 48,
                "n_train_bugs": len(batch_train_bugs),
                "n_excluded_at_tsplit": corpus.n_train - len(batch_train_bugs),
                "n_classes": len(set(batch_train_y)),
                "epochs": transformer_epochs,
                "batch_size": transformer_bs,
                "lr": 5e-5,
                "seed": GLOBAL_SEED,
                "elapsed_seconds": round(time.time() - t_tr0, 2),
                "meta_sha256": sha256_file(m_p) if m_p.exists() else None,
                "weights_sha256": sha256_file(w_p) if w_p.exists() else None,
            }

    # 4. Precompute test-vs-train similarities (exact canonical `cosine_similarity` path!)
    sims_dense = cosine_similarity(te_dense, corpus.dense)
    sims_sparse = cosine_similarity(te_sparse, corpus.sparse)
    hybrid_sims = (sims_dense * alpha) + (sims_sparse * (1.0 - alpha))
    te_proto_scores = ((cosine_similarity(te_dense, corpus.proto_vecs) + 1.0) / 2.0).astype(np.float64)

    is_config_a_ft = (elig_schedule.mode == "opening_time_baseline" and corpus.asgn_schedule is None)

    # Accumulators
    rankings: dict[str, list[list[int]]] = {
        "Most-Frequent-Developer": [],
        "kNN Majority Voting": [],
        "SVM (Candidate Space)": [],
        "SVM (Full Pool)": [],
        "Alkhazi et al. (2020) [TF-IDF Pool]": [],
        "Alkhazi et al. (2020) [Hybrid Pool]": [],
        "WSM-Uniform": [],
        "WSM-SPW": [],
        "Hybrid SPW + LTR (Proposed)": [],
        "Hybrid SPW + LTR + Recency": [],
        "LTR w/o SPW / Cat. D (13-dim)": [],
    }
    if include_ir_baselines:
        rankings["TF-IDF + Cosine (Top-5 Profile)"] = []
        rankings["SBERT + Cosine (Top-5 Profile)"] = []

    cand_pools_hybrid: list[list[int]] = []
    top20_bug_slots: list[list[int]] = []
    test_cand_feature_map: dict[tuple[str, int], np.ndarray] = {}
    recall_hits = 0
    pool_sizes: list[int] = []

    for i, tb in enumerate(test_bugs):
        qts = float(tb.created_at)
        actual = int(resolutions[tb.id])
        obs_dev_ids, eff_elig, ft_valid, ft_hours = corpus.resolve_obs_state_at(qts, elig_schedule)
        ft_base_a = (elig_schedule.fix_time_eligible_mask(qts) & ft_valid) if is_config_a_ft else None

        # Stage-1 Hybrid Top-20
        s_h = hybrid_sims[i].copy()
        s_h[~eff_elig] = -1.0
        if len(s_h) <= k:
            top_h = np.argsort(s_h)[::-1]
        else:
            part = np.argpartition(s_h, -k)[-k:]
            top_h = part[np.argsort(s_h[part])[::-1]]

        top_h_valid = [int(idx) for idx in top_h if s_h[idx] >= 0]
        top20_bug_slots.append(top_h_valid)

        cands_h_set: set[int] = set()
        knn_counts: dict[int, int] = {}
        knn_votes: dict[int, float] = {}
        for idx in top_h_valid:
            did = int(obs_dev_ids[idx])
            if did > 0 and did in corpus.dev_id_set:
                cands_h_set.add(did)
                knn_counts[did] = knn_counts.get(did, 0) + 1
                knn_votes[did] = knn_votes.get(did, 0.0) + float(s_h[idx])

        if actual in cands_h_set:
            recall_hits += 1
        avail_ids = sorted(cands_h_set) if cands_h_set else sorted(corpus.dev_id_set)
        cand_pools_hybrid.append(avail_ids)
        pool_sizes.append(len(avail_ids))

        # Popularity (strictly over bugs eligible at qts!)
        elig_devs_q = obs_dev_ids[eff_elig]
        elig_devs_q = elig_devs_q[elig_devs_q > 0]
        if len(elig_devs_q) > 0:
            uniq_d, cnts_d = np.unique(elig_devs_q, return_counts=True)
            ord_pop = np.lexsort((uniq_d, -cnts_d))
            rankings["Most-Frequent-Developer"].append([int(uniq_d[p]) for p in ord_pop])
        else:
            rankings["Most-Frequent-Developer"].append(pop_order)

        # kNN Majority Voting (vote count desc, similarity sum desc)
        rk_knn = sorted(knn_counts.keys(), key=lambda d: (knn_counts[d], knn_votes[d]), reverse=True)
        for d in avail_ids:
            if d not in knn_counts:
                rk_knn.append(d)
        rankings["kNN Majority Voting"].append(rk_knn)

        # SVM Full & Candidate Space
        sc_row = svm_scores[i]
        full_ord = [svm_classes[j] for j in np.argsort(sc_row)[::-1]]
        rankings["SVM (Full Pool)"].append(full_ord)
        cand_svm = sorted(
            avail_ids,
            key=lambda cid: float(sc_row[svm_cmap[cid]]) if cid in svm_cmap else -1e9,
            reverse=True,
        )
        rankings["SVM (Candidate Space)"].append(cand_svm)

        # Build 22-dim features & WSM matrix for hybrid candidates
        proto_sc = te_proto_scores[i]
        sev_crit = 1.0 if tb.severity == "critical" else 0.0
        sev_norm = 1.0 if tb.severity == "normal" else 0.0
        sev_min = 1.0 if tb.severity == "minor" else 0.0
        q_cid = corpus.comp_to_id.get((tb.module or "").strip(), -1)
        q_pid = corpus.prod_to_id.get((getattr(tb, "product", "") or "").strip(), -1)

        feats_22 = []
        wsm_rows = []
        comp_matches = []
        for did in avail_ids:
            dev = corpus.dev_by_id[did]
            valid_idx, exp, ft, ds, cm, _, _, c30, c90, rec_d = corpus.get_dev_stats(
                did, q_cid, q_pid, qts, obs_dev_ids, ft_valid, ft_hours,
                ft_csv_mode_for_config_a=is_config_a_ft,
                ft_base_mask_config_a=ft_base_a,
            )
            if len(valid_idx) > 0:
                sd = s_h[valid_idx]
                aff = float(sd.mean())
                s_max = float(sd.max())
            else:
                aff = 0.0
                s_max = 0.0
            f22 = [
                exp, ft, dev.success_rate, dev.workload, ds, aff,
                1.0 if cm else 0.0, float(len(valid_idx)), s_max, aff,
                sev_crit, sev_norm, sev_min,
                float(proto_sc[0]), float(proto_sc[1]), float(proto_sc[2]),
                float(proto_sc[3]), float(proto_sc[4]), float(proto_sc[5]),
                c30, c90, rec_d,
            ]
            feats_22.append(f22)
            wsm_rows.append([exp, ft, dev.success_rate, dev.workload, ds, aff])
            comp_matches.append(cm)
            test_cand_feature_map[(str(tb.id), did)] = np.array(f22, dtype=np.float64)

        X_te_22 = np.array(feats_22, dtype=np.float64)

        # WSM-Uniform & WSM-SPW (exact canonical min-max normalization + 1.10 exact match multiplier)
        mat = np.array(wsm_rows, dtype=np.float64)
        norm_mat = np.zeros_like(mat)
        for col in range(6):
            c_min, c_max = mat[:, col].min(), mat[:, col].max()
            if c_max > c_min:
                vals = (mat[:, col] - c_min) / (c_max - c_min)
                if col in (1, 3):  # fix_time, workload inverted (lower is better)
                    vals = 1.0 - vals
                norm_mat[:, col] = vals
            else:
                norm_mat[:, col] = 1.0
        cm_mult = np.array([1.10 if m else 1.0 for m in comp_matches], dtype=np.float64)
        w_unif = np.full(6, 1.0 / 6.0, dtype=np.float64)
        w_spw = _compute_wsm_weights(proto_sc, tb.severity, smoothing=0.05)
        sc_u = (norm_mat @ w_unif) * cm_mult
        sc_s = (norm_mat @ w_spw) * cm_mult
        rankings["WSM-Uniform"].append([avail_ids[j] for j in np.argsort(sc_u)[::-1]])
        rankings["WSM-SPW"].append([avail_ids[j] for j in np.argsort(sc_s)[::-1]])

        # LTR 19-dim, LTR+Recency 22-dim, LTR w/o SPW 13-dim
        rankings["Hybrid SPW + LTR (Proposed)"].append([avail_ids[j] for j in np.argsort(ltr_19.predict(X_te_22[:, :19]))[::-1]])
        rankings["Hybrid SPW + LTR + Recency"].append([avail_ids[j] for j in np.argsort(ltr_22.predict(X_te_22))[::-1]])
        rankings["LTR w/o SPW / Cat. D (13-dim)"].append([avail_ids[j] for j in np.argsort(ltr_nospw_13.predict(X_te_22[:, :13]))[::-1]])

        # Alkhazi (2020) [TF-IDF Pool] and [Hybrid Pool]
        s_sp = sims_sparse[i].copy()
        s_sp[~eff_elig] = -1.0
        if len(s_sp) <= k:
            top_sp = np.argsort(s_sp)[::-1]
        else:
            part = np.argpartition(s_sp, -k)[-k:]
            top_sp = part[np.argsort(s_sp[part])[::-1]]

        tk_sp_sims: dict[int, list[float]] = {}
        tf_pool_order: list[int] = []
        for idx in top_sp:
            if s_sp[idx] < 0:
                continue
            did = int(obs_dev_ids[idx])
            if did > 0:
                if did not in tk_sp_sims:
                    tk_sp_sims[did] = []
                    tf_pool_order.append(did)
                tk_sp_sims[did].append(float(s_sp[idx]))

        def _rank_alkhazi(pool_ids: list[int]) -> list[int]:
            if not pool_ids:
                return []
            rows_a = []
            for did in pool_ids:
                valid_idx, exp, ft, _, cm, comp_cnt, prod_cnt, c30, c90, rec_d = corpus.get_dev_stats(
                    did, q_cid, q_pid, qts, obs_dev_ids, ft_valid, ft_hours,
                    ft_csv_mode_for_config_a=is_config_a_ft,
                    ft_base_mask_config_a=ft_base_a,
                )
                if len(valid_idx) > 0:
                    sd = s_sp[valid_idx]
                    s_max = float(sd.max())
                    s_mean = float(sd.mean())
                    s_top5 = float(np.sort(sd)[-5:].mean()) if len(sd) >= 5 else s_mean
                else:
                    s_max = s_mean = s_top5 = 0.0
                tk = tk_sp_sims.get(did, [])
                comp_ratio = (comp_cnt / exp) if exp > 0.0 else 0.0
                rows_a.append([
                    s_max, s_mean, s_top5,
                    float(len(tk)), float(sum(tk)),
                    1.0 if cm else 0.0, comp_cnt, comp_ratio,
                    1.0 if prod_cnt > 0.0 else 0.0, prod_cnt,
                    exp, c30, c90, rec_d, ft,
                ])
            sc_a = alk_15.predict(np.array(rows_a, dtype=np.float64))
            return [pool_ids[j] for j in np.argsort(sc_a)[::-1]]

        tf_pool = tf_pool_order if tf_pool_order else avail_ids
        rankings["Alkhazi et al. (2020) [TF-IDF Pool]"].append(_rank_alkhazi(tf_pool))
        rankings["Alkhazi et al. (2020) [Hybrid Pool]"].append(_rank_alkhazi(avail_ids))

        # Top-5 Profile IR Baselines (strictly over eligible bugs at qts)
        if include_ir_baselines:
            s_dn = sims_dense[i].copy()
            s_dn[~eff_elig] = -1.0
            dev_tf_scores = []
            dev_dn_scores = []
            for did in sorted(corpus.dev_idx_arr.keys()):
                idx_arr = corpus.dev_idx_arr[did]
                v_idx = idx_arr[obs_dev_ids[idx_arr] == did]
                if len(v_idx) == 0:
                    continue
                sv = s_sp[v_idx]
                dv = s_dn[v_idx]
                tf_top5 = float(np.sort(sv)[-5:].mean()) if len(sv) >= 5 else float(sv.mean())
                dn_top5 = float(np.sort(dv)[-5:].mean()) if len(dv) >= 5 else float(dv.mean())
                dev_tf_scores.append((tf_top5, did))
                dev_dn_scores.append((dn_top5, did))
            dev_tf_scores.sort(key=lambda x: (-x[0], x[1]))
            dev_dn_scores.sort(key=lambda x: (-x[0], x[1]))
            rankings["TF-IDF + Cosine (Top-5 Profile)"].append([d for _, d in dev_tf_scores])
            rankings["SBERT + Cosine (Top-5 Profile)"].append([d for _, d in dev_dn_scores])

    # Add Candidate-Space DistilRoBERTa rankings using exact hybrid candidate pools
    if clf_tr is not None and tr_full_rankings is not None:
        tr_cand_rankings = clf_tr.predict_rankings(test_bugs, cand_pools=cand_pools_hybrid)
        rankings["DistilRoBERTa (Full Pool)"] = tr_full_rankings
        rankings["DistilRoBERTa (Cand Space)"] = tr_cand_rankings

    # 5. Evaluate all models
    models_summary: dict[str, dict[str, Any]] = {}
    raw_models: dict[str, dict[str, Any]] = {}
    cond_stage2: dict[str, dict[str, Any]] = {}

    for mname, rlist in rankings.items():
        ev = compute_ranking_metrics(rlist, test_bugs, resolutions)
        models_summary[mname] = {
            "n": ev["evaluated"],
            "top1": ev["top1"],
            "top3": ev["top3"],
            "top5": ev["top5"],
            "mrr": ev["mrr"],
        }
        raw_models[mname] = {
            "top1_hits": [1 if rr == 1.0 else 0 for rr in ev["rr_list"]],
            "rr_list": ev["rr_list"],
        }
        cond_stage2[mname] = compute_conditional_ranking_metrics(rlist, cand_pools_hybrid, test_bugs, resolutions)

    return {
        "schedule_summary": elig_schedule.summary_dict(),
        "asgn_schedule_summary": corpus.asgn_schedule.summary() if corpus.asgn_schedule is not None else None,
        "fix_time_summary": corpus.ft_schedule.diagnostics,
        "batch_train_eligible_at_tsplit": len(batch_train_bugs),
        "batch_train_excluded_at_tsplit": corpus.n_train - len(batch_train_bugs),
        "batch_train_unique_devs_at_tsplit": len(set(batch_train_y)),
        "stage1_recall": {
            "recall_pct": round(100.0 * recall_hits / len(test_bugs), 2),
            "hits": recall_hits,
            "total": len(test_bugs),
            "avg_unique_candidates": round(float(np.mean(pool_sizes)), 2),
        },
        "models_summary": models_summary,
        "raw_models": raw_models,
        "conditional_stage2": cond_stage2,
        "cand_pools_hybrid": cand_pools_hybrid,
        "top20_bug_slots": top20_bug_slots,
        "test_cand_feature_map": test_cand_feature_map,
        "ltr_data": ltr_data,
        "alk_data": alk_data,
        "model_hashes": model_hashes,
        "transformer_meta": transformer_meta,
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def compute_within_config_single_split_sig(
    raw_models: dict[str, dict[str, Any]],
    family_prefix: str,
) -> dict[str, Any]:
    """Holm-Bonferroni + Temporal Block-Bootstrap within-config significance vs Proposed LTR."""
    prop = raw_models["Hybrid SPW + LTR (Proposed)"]
    entries = {}
    for mname, mraw in raw_models.items():
        if mname == "Hybrid SPW + LTR (Proposed)":
            continue
        entries[mname] = build_single_split_paired_entry(
            mraw["top1_hits"], prop["top1_hits"], mraw["rr_list"], prop["rr_list"]
        )
    fam_ltr = apply_holm_to_family_entries(f"{family_prefix}__within_config_proposed_ltr_vs_baselines", entries, is_cv=False)

    rec = raw_models["Hybrid SPW + LTR + Recency"]
    rec_entries = {}
    for ref in ("Hybrid SPW + LTR (Proposed)", "Alkhazi et al. (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [Hybrid Pool]"):
        if ref in raw_models:
            rraw = raw_models[ref]
            rec_entries[ref] = build_single_split_paired_entry(
                rraw["top1_hits"], rec["top1_hits"], rraw["rr_list"], rec["rr_list"]
            )
    fam_rec = apply_holm_to_family_entries(f"{family_prefix}__within_config_recency_vs_refs", rec_entries, is_cv=False)
    return {"ltr_vs_baselines": fam_ltr, "recency_vs_refs": fam_rec}


def compare_two_single_split_configs(
    res_ref: dict[str, Any],
    res_new: dict[str, Any],
    family_name: str,
) -> dict[str, Any]:
    """Compare two single-split configurations (`res_new - res_ref`) with Holm + Block-Bootstrap + diffs."""
    # Test pool & feature diffs
    n_test = len(res_ref["cand_pools_hybrid"])
    q_slot_chg = sum(1 for i in range(n_test) if res_ref["top20_bug_slots"][i] != res_new["top20_bug_slots"][i])
    q_pool_chg = sum(1 for i in range(n_test) if res_ref["cand_pools_hybrid"][i] != res_new["cand_pools_hybrid"][i])

    fm_a = res_ref["test_cand_feature_map"]
    fm_b = res_new["test_cand_feature_map"]
    sh_test = sorted(set(fm_a.keys()) & set(fm_b.keys()))
    sh_test_chg = sum(1 for rk in sh_test if not np.allclose(fm_a[rk], fm_b[rk], atol=1e-7))

    # Per-model deltas with Holm-Bonferroni & temporal block-bootstrap across ALL shared models
    shared_models = [m for m in res_ref["models_summary"] if m in res_new["models_summary"]]
    entries: dict[str, dict[str, Any]] = {}
    for mname in shared_models:
        ma = res_ref["models_summary"][mname]
        mb = res_new["models_summary"][mname]
        ra = res_ref["raw_models"][mname]
        rb = res_new["raw_models"][mname]
        entry = build_single_split_paired_entry(ra["top1_hits"], rb["top1_hits"], ra["rr_list"], rb["rr_list"])
        entry["ref"] = ma
        entry["new"] = mb
        entry["delta_top1_pp"] = round(mb["top1"] - ma["top1"], 2)
        entry["delta_top3_pp"] = round(mb["top3"] - ma["top3"], 2)
        entry["delta_top5_pp"] = round(mb["top5"] - ma["top5"], 2)
        entry["delta_mrr"] = round(mb["mrr"] - ma["mrr"], 4)
        entries[mname] = entry

    fam = apply_holm_to_family_entries(family_name, entries, is_cv=False)

    return {
        "stage1_recall_ref": res_ref["stage1_recall"],
        "stage1_recall_new": res_new["stage1_recall"],
        "delta_stage1_recall_pp": round(
            res_new["stage1_recall"]["recall_pct"] - res_ref["stage1_recall"]["recall_pct"], 2
        ),
        "test_queries_with_changed_top20_bug_slots": q_slot_chg,
        "test_queries_with_changed_candidate_dev_pool": q_pool_chg,
        "test_shared_cand_rows": len(sh_test),
        "test_shared_cand_rows_with_feature_change": sh_test_chg,
        "test_shared_cand_rows_with_feature_change_pct": round(100.0 * sh_test_chg / max(1, len(sh_test)), 2),
        "ltr_training_data_diff": diff_training_datasets(res_ref["ltr_data"], res_new["ltr_data"], "X_22", LTR_FEATURE_NAMES_22),
        "alkhazi_training_data_diff": diff_training_datasets(res_ref["alk_data"], res_new["alk_data"], "X_15", ALKHAZI_FEATURE_NAMES_15),
        "statistical_family": fam,
    }


def _strip_heavy_fields(res: dict[str, Any], within_sig: dict[str, Any]) -> dict[str, Any]:
    return {
        "schedule": res["schedule_summary"],
        "asgn_schedule": res["asgn_schedule_summary"],
        "fix_time": res["fix_time_summary"],
        "batch_train_eligible_at_tsplit": res["batch_train_eligible_at_tsplit"],
        "batch_train_excluded_at_tsplit": res["batch_train_excluded_at_tsplit"],
        "batch_train_unique_devs_at_tsplit": res["batch_train_unique_devs_at_tsplit"],
        "stage1_recall": res["stage1_recall"],
        "models": res["models_summary"],
        "conditional_stage2": res["conditional_stage2"],
        "within_config_significance": within_sig,
        "model_hashes": res["model_hashes"],
        "transformer_meta": res["transformer_meta"],
        "elapsed_seconds": res["elapsed_seconds"],
    }


# ---------------------------------------------------------------------------
# 5-Fold Expanding-Window Temporal CV Driver (Config A, B, and C)
# ---------------------------------------------------------------------------

def run_5fold_cv_for_dataset(
    key: str,
    ds_name: str,
    all_bugs_csv: list,
    all_bugs_c2: list | None,
    resolutions: dict,
    id_to_name: dict[int, str],
    sbert_model,
    proto_vecs: np.ndarray,
    msr_cache: ExtendedMSRCache,
    canon_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run 5-fold expanding-window temporal CV matching the exact canonical fold layout
    (`scripts/run_all_experiments.py`):
      - Eclipse IDE: Config A vs Config B (conservative CSV Changed proxy).
      - Mozilla Firefox, Mozilla Core, Thunderbird: Config A vs Config B vs Config C.
    Uses canonical per-fold `batch_size=32` encoding so Config A matches canonical CV!
    """
    from src.loaders.base import build_developers_for_subset

    n_all = len(all_bugs_csv)
    n_folds = 5
    # Exact canonical expanding-window fold layout from `scripts/run_all_experiments.py`
    fold_size = n_all // n_folds
    test_per_fold = min(500, max(100, fold_size // 4))

    configs_to_run = ["config_a", "config_b"] if key == "eclipse" else ["config_a", "config_b", "config_c"]
    cv_model_names = [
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

    fold_hits: dict[str, dict[str, list[list[int]]]] = {c: {m: [] for m in cv_model_names} for c in configs_to_run}
    fold_rr: dict[str, dict[str, list[list[float]]]] = {c: {m: [] for m in cv_model_names} for c in configs_to_run}
    fold_metrics: dict[str, dict[str, list[dict[str, Any]]]] = {c: {m: [] for m in cv_model_names} for c in configs_to_run}
    fold_recalls: dict[str, list[dict[str, Any]]] = {c: [] for c in configs_to_run}
    fold_cond_hits: dict[str, dict[str, list[int]]] = {c: {m: [] for m in cv_model_names} for c in configs_to_run}
    fold_cond_rr: dict[str, dict[str, list[float]]] = {c: {m: [] for m in cv_model_names} for c in configs_to_run}
    per_fold_accounting: list[dict[str, Any]] = []

    for f_idx in range(n_folds):
        te_end = (f_idx + 1) * fold_size
        tr_end = te_end - test_per_fold
        f_tr_csv = all_bugs_csv[:tr_end]
        f_te_csv = all_bugs_csv[tr_end:te_end]
        f_devs_csv = build_developers_for_subset(f_tr_csv, resolutions, id_to_name)

        # Canonical per-fold batch_size=32 encoding for CSV text (shared by Config A & Config B!)
        tr_dn_csv, te_dn_csv = _canonical_encode_split(sbert_model, f_tr_csv, f_te_csv)
        vec_csv = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
        tr_sp_csv = vec_csv.fit_transform([b.description for b in f_tr_csv])
        te_sp_csv = vec_csv.transform([b.description for b in f_te_csv])

        ft_a = build_csv_fix_time_schedule(key, f_tr_csv)
        corpus_csv = FullTemporalCorpusIndex(
            f_tr_csv, f_devs_csv, resolutions, tr_dn_csv, tr_sp_csv, vec_csv, proto_vecs,
            asgn_schedule=None, ft_schedule=ft_a,
        )
        sched_a = build_opening_time_schedule(key, f_tr_csv)
        sched_b = (
            build_eclipse_conservative_schedule(f_tr_csv)
            if key == "eclipse"
            else build_mozilla_strict_completion_schedule(key, f_tr_csv, msr_cache)
        )

        res_fa = evaluate_configuration(
            corpus_csv, sched_a, f_te_csv, te_dn_csv, te_sp_csv, resolutions,
            include_ir_baselines=False, train_transformer=False,
        )
        res_fb = evaluate_configuration(
            corpus_csv, sched_b, f_te_csv, te_dn_csv, te_sp_csv, resolutions,
            include_ir_baselines=False, train_transformer=False,
        )

        fold_res_map = {"config_a": res_fa, "config_b": res_fb}

        if "config_c" in configs_to_run and all_bugs_c2 is not None:
            f_tr_c2 = all_bugs_c2[:tr_end]
            f_te_c2 = all_bugs_c2[tr_end:te_end]
            f_devs_c2 = build_developers_for_subset(f_tr_c2, resolutions, id_to_name)
            tr_dn_c2, te_dn_c2 = _canonical_encode_split(sbert_model, f_tr_c2, f_te_c2)
            vec_c2 = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
            tr_sp_c2 = vec_c2.fit_transform([b.description for b in f_tr_c2])
            te_sp_c2 = vec_c2.transform([b.description for b in f_te_c2])

            asgn_fc = build_mozilla_assigned_to_schedule(
                key, f_tr_c2, resolutions, id_to_name, msr_cache, exclude_ambiguous_post_fixed_human=True
            )
            ft_fc = build_mozilla_fix_time_schedule(key, f_tr_c2, msr_cache, variant="B_exact_fixed")
            corpus_c2 = FullTemporalCorpusIndex(
                f_tr_c2, f_devs_c2, resolutions, tr_dn_c2, tr_sp_c2, vec_c2, proto_vecs,
                asgn_schedule=asgn_fc, ft_schedule=ft_fc,
            )
            res_fc = evaluate_configuration(
                corpus_c2, sched_b, f_te_c2, te_dn_c2, te_sp_c2, resolutions,
                include_ir_baselines=False, train_transformer=False,
            )
            fold_res_map["config_c"] = res_fc

        # Record per-fold metrics
        for ck in configs_to_run:
            fr = fold_res_map[ck]
            fold_recalls[ck].append({"fold": f_idx + 1, **fr["stage1_recall"]})
            for m in cv_model_names:
                fold_hits[ck][m].append(fr["raw_models"][m]["top1_hits"])
                fold_rr[ck][m].append(fr["raw_models"][m]["rr_list"])
                fold_metrics[ck][m].append(fr["models_summary"][m])
                # Record captured queries for exact pooled conditional Stage-2
                for qi, tb in enumerate(f_te_csv):
                    if int(resolutions[tb.id]) in fr["cand_pools_hybrid"][qi]:
                        fold_cond_hits[ck][m].append(fr["raw_models"][m]["top1_hits"][qi])
                        fold_cond_rr[ck][m].append(fr["raw_models"][m]["rr_list"][qi])

        # Fold change accounting
        diff_ba_ltr = diff_training_datasets(res_fa["ltr_data"], res_fb["ltr_data"], "X_22", LTR_FEATURE_NAMES_22)
        acc_entry: dict[str, Any] = {
            "fold": f_idx + 1,
            "train_size": len(f_tr_csv),
            "test_size": len(f_te_csv),
            "batch_train_excluded_b": res_fb["batch_train_excluded_at_tsplit"],
            "stage1_recall_a": res_fa["stage1_recall"]["recall_pct"],
            "stage1_recall_b": res_fb["stage1_recall"]["recall_pct"],
            "delta_stage1_b_minus_a_pp": round(res_fb["stage1_recall"]["recall_pct"] - res_fa["stage1_recall"]["recall_pct"], 2),
            "ltr_groups_a": diff_ba_ltr["groups_ref"],
            "ltr_groups_b": diff_ba_ltr["groups_new"],
            "ltr_shared_rows_changed_b_vs_a_pct": diff_ba_ltr["shared_rows_with_any_feature_change_pct"],
        }
        if "config_c" in fold_res_map:
            res_fc = fold_res_map["config_c"]
            diff_ca_ltr = diff_training_datasets(res_fa["ltr_data"], res_fc["ltr_data"], "X_22", LTR_FEATURE_NAMES_22)
            diff_cb_ltr = diff_training_datasets(res_fb["ltr_data"], res_fc["ltr_data"], "X_22", LTR_FEATURE_NAMES_22)
            acc_entry.update({
                "batch_train_excluded_c": res_fc["batch_train_excluded_at_tsplit"],
                "stage1_recall_c": res_fc["stage1_recall"]["recall_pct"],
                "delta_stage1_c_minus_a_pp": round(res_fc["stage1_recall"]["recall_pct"] - res_fa["stage1_recall"]["recall_pct"], 2),
                "delta_stage1_c_minus_b_pp": round(res_fc["stage1_recall"]["recall_pct"] - res_fb["stage1_recall"]["recall_pct"], 2),
                "ltr_groups_c": diff_ca_ltr["groups_new"],
                "ltr_shared_rows_changed_c_vs_a_pct": diff_ca_ltr["shared_rows_with_any_feature_change_pct"],
                "ltr_shared_rows_changed_c_vs_b_pct": diff_cb_ltr["shared_rows_with_any_feature_change_pct"],
            })
        per_fold_accounting.append(acc_entry)
        c_str = f" | C R@20={fold_res_map['config_c']['stage1_recall']['recall_pct']:.2f}% LTR={fold_res_map['config_c']['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%" if "config_c" in fold_res_map else ""
        print(
            f"    [CV F{f_idx+1}/5] A R@20={res_fa['stage1_recall']['recall_pct']:.2f}% LTR={res_fa['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}% | "
            f"B R@20={res_fb['stage1_recall']['recall_pct']:.2f}% LTR={res_fb['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%{c_str}",
            flush=True,
        )

    # Summarize per config + within-config Holm + Block-Bootstrap
    per_config_out: dict[str, Any] = {}
    for ck in configs_to_run:
        summ: dict[str, Any] = {
            "Stage-1 Recall@20": {
                "recall_mean": round(float(np.mean([r["recall_pct"] for r in fold_recalls[ck]])), 2),
                "recall_std": round(float(np.std([r["recall_pct"] for r in fold_recalls[ck]], ddof=0)), 2),
                "per_fold": fold_recalls[ck],
            }
        }
        cond_pooled: dict[str, Any] = {}
        n_total_pooled = n_folds * test_per_fold
        for m in cv_model_names:
            fm = fold_metrics[ck][m]
            summ[m] = {
                "top1_mean": round(float(np.mean([x["top1"] for x in fm])), 2),
                "top1_std": round(float(np.std([x["top1"] for x in fm], ddof=0)), 2),
                "top3_mean": round(float(np.mean([x["top3"] for x in fm])), 2),
                "top3_std": round(float(np.std([x["top3"] for x in fm], ddof=0)), 2),
                "top5_mean": round(float(np.mean([x["top5"] for x in fm])), 2),
                "top5_std": round(float(np.std([x["top5"] for x in fm], ddof=0)), 2),
                "mrr_mean": round(float(np.mean([x["mrr"] for x in fm])), 4),
                "mrr_std": round(float(np.std([x["mrr"] for x in fm], ddof=0)), 4),
                "per_fold": fm,
            }
            ch = fold_cond_hits[ck][m]
            cr = fold_cond_rr[ck][m]
            n_cap = len(ch)
            c_t1 = round(100.0 * float(np.mean(ch)), 2) if n_cap > 0 else 0.0
            cond_pooled[m] = {
                "n_captured": n_cap,
                "n_total": n_total_pooled,
                "stage1_recall_pct": round(100.0 * n_cap / n_total_pooled, 2),
                "cond_top1": c_t1,
                "cond_top1_miss_rate": round(100.0 - c_t1, 2),
                "cond_mrr": round(float(np.mean(cr)), 4) if n_cap > 0 else 0.0,
            }

        # Within-config CV significance (Proposed LTR vs all baselines, +Recency vs refs)
        w_entries = {}
        for m in cv_model_names:
            if m == "Hybrid SPW + LTR (Proposed)":
                continue
            w_entries[m] = build_cv_paired_entry(
                fold_hits[ck][m], fold_hits[ck]["Hybrid SPW + LTR (Proposed)"],
                fold_rr[ck][m], fold_rr[ck]["Hybrid SPW + LTR (Proposed)"],
            )
        w_fam_ltr = apply_holm_to_family_entries(f"{key}_cv_{ck}__within_proposed_ltr_vs_baselines", w_entries, is_cv=True)

        r_entries = {}
        for ref in ("Hybrid SPW + LTR (Proposed)", "Alkhazi et al. (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [Hybrid Pool]"):
            r_entries[ref] = build_cv_paired_entry(
                fold_hits[ck][ref], fold_hits[ck]["Hybrid SPW + LTR + Recency"],
                fold_rr[ck][ref], fold_rr[ck]["Hybrid SPW + LTR + Recency"],
            )
        w_fam_rec = apply_holm_to_family_entries(f"{key}_cv_{ck}__within_recency_vs_refs", r_entries, is_cv=True)

        per_config_out[ck] = {
            "summary": summ,
            "conditional_stage2_pooled": cond_pooled,
            "within_config_significance": {"ltr_vs_baselines": w_fam_ltr, "recency_vs_refs": w_fam_rec},
        }

    # Cross-config paired CV families (B - A, and on Mozilla: C - A and C - B)
    def _build_cv_cross(ck_ref: str, ck_new: str, fam_name: str) -> dict[str, Any]:
        entries = {}
        for m in cv_model_names:
            sa = per_config_out[ck_ref]["summary"][m]
            sb = per_config_out[ck_new]["summary"][m]
            e = build_cv_paired_entry(fold_hits[ck_ref][m], fold_hits[ck_new][m], fold_rr[ck_ref][m], fold_rr[ck_new][m])
            e["ref_top1_mean"] = sa["top1_mean"]
            e["new_top1_mean"] = sb["top1_mean"]
            e["delta_top1_pp"] = round(sb["top1_mean"] - sa["top1_mean"], 2)
            e["ref_top3_mean"] = sa["top3_mean"]
            e["new_top3_mean"] = sb["top3_mean"]
            e["delta_top3_pp"] = round(sb["top3_mean"] - sa["top3_mean"], 2)
            e["ref_top5_mean"] = sa["top5_mean"]
            e["new_top5_mean"] = sb["top5_mean"]
            e["delta_top5_pp"] = round(sb["top5_mean"] - sa["top5_mean"], 2)
            e["ref_mrr_mean"] = sa["mrr_mean"]
            e["new_mrr_mean"] = sb["mrr_mean"]
            e["delta_mrr"] = round(sb["mrr_mean"] - sa["mrr_mean"], 4)
            entries[m] = e
        return {
            "delta_stage1_recall_mean_pp": round(
                per_config_out[ck_new]["summary"]["Stage-1 Recall@20"]["recall_mean"]
                - per_config_out[ck_ref]["summary"]["Stage-1 Recall@20"]["recall_mean"],
                2,
            ),
            "statistical_family": apply_holm_to_family_entries(fam_name, entries, is_cv=True),
        }

    cross_comparisons: dict[str, Any] = {
        "config_b_minus_config_a": _build_cv_cross("config_a", "config_b", f"{key}_cv__config_b_minus_config_a"),
    }
    if "config_c" in configs_to_run:
        cross_comparisons["config_c_minus_config_a"] = _build_cv_cross("config_a", "config_c", f"{key}_cv__config_c_minus_config_a")
        cross_comparisons["config_c_minus_config_b"] = _build_cv_cross("config_b", "config_c", f"{key}_cv__config_c_minus_config_b")

    # Check 5-fold CV Config A parity against results/canonical_results.json
    cv_parity: dict[str, Any] = {}
    if canon_ref is not None and ds_name in canon_ref.get("datasets", {}):
        c_cv = canon_ref["datasets"][ds_name].get("temporal_cv_5fold", {}).get("summary", {})
        a_cv = per_config_out["config_a"]["summary"]
        if "Stage-1 Recall@20" in c_cv:
            cv_parity["Stage-1 Recall@20"] = {
                "config_a_recall_mean": a_cv["Stage-1 Recall@20"]["recall_mean"],
                "canonical_recall_mean": c_cv["Stage-1 Recall@20"]["recall_mean"],
                "exact_match": a_cv["Stage-1 Recall@20"]["recall_mean"] == c_cv["Stage-1 Recall@20"]["recall_mean"],
            }
        for m in cv_model_names:
            if m in c_cv:
                cv_parity[m] = {
                    "config_a": {"top1_mean": a_cv[m]["top1_mean"], "mrr_mean": a_cv[m]["mrr_mean"]},
                    "canonical": {"top1_mean": c_cv[m]["top1_mean"], "mrr_mean": c_cv[m]["mrr_mean"]},
                    "exact_match": (
                        a_cv[m]["top1_mean"] == c_cv[m]["top1_mean"]
                        and a_cv[m]["mrr_mean"] == c_cv[m]["mrr_mean"]
                    ),
                }
        n_cv_ex = sum(1 for v in cv_parity.values() if v["exact_match"])
        print(f"    [CV Parity] Config A vs Canonical: {n_cv_ex}/{len(cv_parity)} EXACT", flush=True)

    return {
        "status": "completed",
        "n_folds": n_folds,
        "test_per_fold": test_per_fold,
        "total_pooled_queries": n_folds * test_per_fold,
        "configs": per_config_out,
        "config_a_cv_parity_vs_canonical_results": cv_parity,
        "cross_config_comparisons": cross_comparisons,
        "per_fold_change_accounting": per_fold_accounting,
    }


# ---------------------------------------------------------------------------
# Per-Dataset Orchestrator
# ---------------------------------------------------------------------------

def run_dataset_suite(
    key: str,
    sbert_model,
    proto_vecs: np.ndarray,
    msr_cache: ExtendedMSRCache,
    *,
    run_cv: bool,
    train_transformer: bool,
    canon_ref: dict[str, Any] | None,
) -> dict[str, Any]:
    sp = load_canonical_split(key)
    all_bugs_csv = sp["all_bugs"]
    train_bugs_csv = sp["train_bugs"]
    test_bugs_csv = sp["test_bugs"]
    resolutions = sp["resolutions"]
    id_to_name = sp["id_to_name"]
    train_devs_csv = sp["train_devs"]
    ds_name = sp["name"]

    print(f"\n{'='*84}\n  CONFIG A / B / C SUITE: {ds_name} (n_all={len(all_bugs_csv):,}, n_train={len(train_bugs_csv):,}, n_test={len(test_bugs_csv)})\n{'='*84}", flush=True)

    # Canonical encoding (train_bugs ALONE @ bs=32, test_bugs ALONE @ bs=32) -> 11/11 Config A parity!
    t_enc = time.time()
    tr_dn_csv, te_dn_csv = _canonical_encode_split(sbert_model, train_bugs_csv, test_bugs_csv)
    vec_csv = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
    tr_sp_csv = vec_csv.fit_transform([b.description for b in train_bugs_csv])
    te_sp_csv = vec_csv.transform([b.description for b in test_bugs_csv])
    print(f"  Encoded CSV train ({len(train_bugs_csv):,}) & test ({len(test_bugs_csv)}) fresh at canonical bs=32 in {time.time() - t_enc:.1f}s.", flush=True)

    ft_a = build_csv_fix_time_schedule(key, train_bugs_csv)
    corpus_csv = FullTemporalCorpusIndex(
        train_bugs_csv, train_devs_csv, resolutions, tr_dn_csv, tr_sp_csv, vec_csv, proto_vecs,
        asgn_schedule=None, ft_schedule=ft_a,
    )
    sched_a = build_opening_time_schedule(key, train_bugs_csv)
    sched_b = (
        build_eclipse_conservative_schedule(train_bugs_csv)
        if key == "eclipse"
        else build_mozilla_strict_completion_schedule(key, train_bugs_csv, msr_cache)
    )

    tr_ep = 5 if key == "eclipse" else (2 if key == "core" else 3)
    tr_bs = 32 if key == "thunderbird" else 64

    # --- 1. Config A (Exact Canonical Opening-Time Baseline) ---
    print(f"  [1] Single-Split Config A (Exact Canonical Opening-Time, transformer={train_transformer})...", flush=True)
    res_a = evaluate_configuration(
        corpus_csv, sched_a, test_bugs_csv, te_dn_csv, te_sp_csv, resolutions,
        include_ir_baselines=True, train_transformer=train_transformer,
        transformer_epochs=tr_ep, transformer_bs=tr_bs,
    )
    print(f"      Config A: R@20={res_a['stage1_recall']['recall_pct']:.2f}% | LTR={res_a['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%/{res_a['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f} | +Rec={res_a['models_summary']['Hybrid SPW + LTR + Recency']['top1']:.2f}%/{res_a['models_summary']['Hybrid SPW + LTR + Recency']['mrr']:.4f} ({res_a['elapsed_seconds']}s)", flush=True)

    # Check exact Config A parity vs results/canonical_results.json (Req #6!)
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
                    "config_a": {"top1": ca["top1"], "top3": ca["top3"], "top5": ca["top5"], "mrr": ca["mrr"]},
                    "canonical": {"top1": cc["top1"], "top3": cc["top3"], "top5": cc["top5"], "mrr": cc["mrr"]},
                    "exact_match": (
                        ca["top1"] == cc["top1"] and ca["top3"] == cc["top3"]
                        and ca["top5"] == cc["top5"] and ca["mrr"] == cc["mrr"]
                    ),
                }
        parity_checks["Stage-1 Recall@20"] = {
            "config_a_recall": res_a["stage1_recall"]["recall_pct"],
            "canonical_recall": c_ss["Stage-1 Recall@20 (Upper Bound)"]["recall_pct"],
            "exact_match": res_a["stage1_recall"]["recall_pct"] == c_ss["Stage-1 Recall@20 (Upper Bound)"]["recall_pct"],
        }
        # Also record Transformer parity if trained
        for tk_cf, tk_can in [
            ("DistilRoBERTa (Full Pool)", "DistilRoBERTa (Dipongkor 2023, Full Pool)"),
            ("DistilRoBERTa (Cand Space)", "DistilRoBERTa (Dipongkor 2023, Cand Space)"),
        ]:
            if tk_cf in res_a["models_summary"] and tk_can in c_ss:
                ca = res_a["models_summary"][tk_cf]
                cc = c_ss[tk_can]
                parity_checks[tk_cf] = {
                    "config_a": {"top1": ca["top1"], "top3": ca["top3"], "top5": ca["top5"], "mrr": ca["mrr"]},
                    "canonical": {"top1": cc["top1"], "top3": cc["top3"], "top5": cc["top5"], "mrr": cc["mrr"]},
                    "exact_match": (
                        ca["top1"] == cc["top1"] and ca["top3"] == cc["top3"]
                        and ca["top5"] == cc["top5"] and ca["mrr"] == cc["mrr"]
                    ),
                }
        n_core_exact = sum(1 for k_p, v_p in parity_checks.items() if not k_p.startswith("DistilRoBERTa") and v_p["exact_match"])
        print(f"      Config A Parity vs Canonical (non-Transformer core 11): {n_core_exact}/11 EXACT", flush=True)

    # --- 2. Config B (Strict Completion-Time, EXACT same CSV embeddings as Config A) ---
    print(f"  [2] Single-Split Config B (Strict Completion-Time / Eclipse Proxy, transformer={train_transformer})...", flush=True)
    res_b = evaluate_configuration(
        corpus_csv, sched_b, test_bugs_csv, te_dn_csv, te_sp_csv, resolutions,
        include_ir_baselines=True, train_transformer=train_transformer,
        transformer_epochs=tr_ep, transformer_bs=tr_bs,
    )
    print(f"      Config B: R@20={res_b['stage1_recall']['recall_pct']:.2f}% | LTR={res_b['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%/{res_b['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f} | +Rec={res_b['models_summary']['Hybrid SPW + LTR + Recency']['top1']:.2f}%/{res_b['models_summary']['Hybrid SPW + LTR + Recency']['mrr']:.4f} ({res_b['elapsed_seconds']}s)", flush=True)

    sig_a = compute_within_config_single_split_sig(res_a["raw_models"], f"{key}_ss_config_a")
    sig_b = compute_within_config_single_split_sig(res_b["raw_models"], f"{key}_ss_config_b")

    single_split_out: dict[str, Any] = {
        "config_a_opening_time": _strip_heavy_fields(res_a, sig_a),
        "config_b_strict_completion": _strip_heavy_fields(res_b, sig_b),
        "config_a_parity_vs_canonical_results": parity_checks,
        "comparisons": {
            "config_b_minus_config_a": compare_two_single_split_configs(res_a, res_b, f"{key}_ss__config_b_minus_config_a"),
        },
    }

    all_bugs_c2: list | None = None
    if key != "eclipse":
        # --- 3. Incremental Matched-Embedding Ablations + Full Config C (Mozilla Only) ---
        asgn_sched = build_mozilla_assigned_to_schedule(
            key, train_bugs_csv, resolutions, id_to_name, msr_cache, exclude_ambiguous_post_fixed_human=True
        )
        ft_b = build_mozilla_fix_time_schedule(key, train_bugs_csv, msr_cache, variant="B_exact_fixed")
        ft_c = build_mozilla_fix_time_schedule(key, train_bugs_csv, msr_cache, variant="C_conservative_clean_fixed_only")

        print("  [3a] Incremental Ablation: Config B + Strict Assigned-To (matched CSV embeddings)...", flush=True)
        corpus_ba = FullTemporalCorpusIndex(
            train_bugs_csv, train_devs_csv, resolutions, tr_dn_csv, tr_sp_csv, vec_csv, proto_vecs,
            asgn_schedule=asgn_sched, ft_schedule=ft_a,
        )
        res_ba = evaluate_configuration(
            corpus_ba, sched_b, test_bugs_csv, te_dn_csv, te_sp_csv, resolutions,
            include_ir_baselines=False, train_transformer=False,
        )

        print("  [3b] Incremental Ablation: Config B + Assigned-To + Exact Fix-Time B (matched CSV embeddings)...", flush=True)
        corpus_ba_ftb = FullTemporalCorpusIndex(
            train_bugs_csv, train_devs_csv, resolutions, tr_dn_csv, tr_sp_csv, vec_csv, proto_vecs,
            asgn_schedule=asgn_sched, ft_schedule=ft_b,
        )
        res_ba_ftb = evaluate_configuration(
            corpus_ba_ftb, sched_b, test_bugs_csv, te_dn_csv, te_sp_csv, resolutions,
            include_ir_baselines=False, train_transformer=False,
        )

        print("  [3c] Incremental Ablation: Config B + Assigned-To + Conservative Fix-Time C (matched CSV embeddings)...", flush=True)
        corpus_ba_ftc = FullTemporalCorpusIndex(
            train_bugs_csv, train_devs_csv, resolutions, tr_dn_csv, tr_sp_csv, vec_csv, proto_vecs,
            asgn_schedule=asgn_sched, ft_schedule=ft_c,
        )
        res_ba_ftc = evaluate_configuration(
            corpus_ba_ftc, sched_b, test_bugs_csv, te_dn_csv, te_sp_csv, resolutions,
            include_ir_baselines=False, train_transformer=False,
        )

        # Reconstruct C-2 opening-time metadata over ALL bugs (preserving exact split membership!)
        all_bugs_c2, c2_all_sum = reconstruct_opening_metadata_bugs(key, all_bugs_csv, msr_cache)
        n_tr = len(train_bugs_csv)
        tr_bugs_c2 = all_bugs_c2[:n_tr]
        te_bugs_c2 = all_bugs_c2[n_tr:]

        # Config C_matched_text: opening-time Component/Product/Severity, CSV Summary (IDENTICAL embeddings!)
        tr_bugs_c2_mt = []
        for b_csv, b_c2 in zip(train_bugs_csv, tr_bugs_c2):
            import copy as _copy
            nb = _copy.copy(b_c2)
            nb.description = b_csv.description
            tr_bugs_c2_mt.append(nb)
        te_bugs_c2_mt = []
        for b_csv, b_c2 in zip(test_bugs_csv, te_bugs_c2):
            import copy as _copy
            nb = _copy.copy(b_c2)
            nb.description = b_csv.description
            te_bugs_c2_mt.append(nb)

        print("  [3d] Incremental Ablation: Config C_matched_text (opening Comp/Prod/Sev, matched CSV Summary)...", flush=True)
        corpus_c_mt = FullTemporalCorpusIndex(
            tr_bugs_c2_mt, train_devs_csv, resolutions, tr_dn_csv, tr_sp_csv, vec_csv, proto_vecs,
            asgn_schedule=asgn_sched, ft_schedule=ft_b,
        )
        res_c_mt = evaluate_configuration(
            corpus_c_mt, sched_b, te_bugs_c2_mt, te_dn_csv, te_sp_csv, resolutions,
            include_ir_baselines=False, train_transformer=False,
        )

        # Full Config C: encode C-2 opening-time Summary fresh at canonical bs=32
        print(f"  [4] Single-Split Config C (Full Strict Temporal + C-2 Opening Summary, transformer={train_transformer})...", flush=True)
        tr_dn_c2, te_dn_c2 = _canonical_encode_split(sbert_model, tr_bugs_c2, te_bugs_c2)
        vec_c2 = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
        tr_sp_c2 = vec_c2.fit_transform([b.description for b in tr_bugs_c2])
        te_sp_c2 = vec_c2.transform([b.description for b in te_bugs_c2])

        corpus_c = FullTemporalCorpusIndex(
            tr_bugs_c2, train_devs_csv, resolutions, tr_dn_c2, tr_sp_c2, vec_c2, proto_vecs,
            asgn_schedule=asgn_sched, ft_schedule=ft_b,
        )
        res_c = evaluate_configuration(
            corpus_c, sched_b, te_bugs_c2, te_dn_c2, te_sp_c2, resolutions,
            include_ir_baselines=True, train_transformer=train_transformer,
            transformer_epochs=tr_ep, transformer_bs=tr_bs,
        )
        print(f"      Config C: R@20={res_c['stage1_recall']['recall_pct']:.2f}% | LTR={res_c['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%/{res_c['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f} | +Rec={res_c['models_summary']['Hybrid SPW + LTR + Recency']['top1']:.2f}%/{res_c['models_summary']['Hybrid SPW + LTR + Recency']['mrr']:.4f} ({res_c['elapsed_seconds']}s)", flush=True)

        # Sensitivity: Full Config C with Conservative Fix-Time C
        print("  [4b] Sensitivity: Full Config C w/ Conservative Fix-Time C...", flush=True)
        corpus_c_ftc = FullTemporalCorpusIndex(
            tr_bugs_c2, train_devs_csv, resolutions, tr_dn_c2, tr_sp_c2, vec_c2, proto_vecs,
            asgn_schedule=asgn_sched, ft_schedule=ft_c,
        )
        res_c_ftc = evaluate_configuration(
            corpus_c_ftc, sched_b, te_bugs_c2, te_dn_c2, te_sp_c2, resolutions,
            include_ir_baselines=False, train_transformer=False,
        )

        sig_c = compute_within_config_single_split_sig(res_c["raw_models"], f"{key}_ss_config_c")
        single_split_out["config_c_full_strict_temporal"] = _strip_heavy_fields(res_c, sig_c)
        single_split_out["c2_opening_metadata_summary_all_bugs"] = c2_all_sum
        single_split_out["incremental_ablations_single_split"] = {
            "b_plus_assigned_to": {
                "stage1_recall": res_ba["stage1_recall"],
                "models": res_ba["models_summary"],
                "delta_vs_config_b": compare_two_single_split_configs(res_b, res_ba, f"{key}_ss__b_plus_asgn_minus_b"),
            },
            "b_plus_assigned_to_plus_fixtime_b": {
                "stage1_recall": res_ba_ftb["stage1_recall"],
                "models": res_ba_ftb["models_summary"],
                "delta_vs_b_plus_asgn": compare_two_single_split_configs(res_ba, res_ba_ftb, f"{key}_ss__fixtime_b_minus_ba"),
            },
            "b_plus_assigned_to_plus_fixtime_c_conservative": {
                "stage1_recall": res_ba_ftc["stage1_recall"],
                "models": res_ba_ftc["models_summary"],
                "delta_vs_fixtime_b": compare_two_single_split_configs(res_ba_ftb, res_ba_ftc, f"{key}_ss__fixtime_c_minus_b"),
            },
            "c_matched_text_opening_comp_prod_sev_only": {
                "stage1_recall": res_c_mt["stage1_recall"],
                "models": res_c_mt["models_summary"],
                "delta_vs_b_plus_asgn_ftb": compare_two_single_split_configs(res_ba_ftb, res_c_mt, f"{key}_ss__c_mt_minus_baftb"),
            },
            "c_full_with_fixtime_c_conservative": {
                "stage1_recall": res_c_ftc["stage1_recall"],
                "models": res_c_ftc["models_summary"],
                "delta_vs_c_full": compare_two_single_split_configs(res_c, res_c_ftc, f"{key}_ss__c_ftc_minus_c"),
            },
        }
        single_split_out["comparisons"]["config_c_minus_config_a"] = compare_two_single_split_configs(
            res_a, res_c, f"{key}_ss__config_c_minus_config_a"
        )
        single_split_out["comparisons"]["config_c_minus_config_b"] = compare_two_single_split_configs(
            res_b, res_c, f"{key}_ss__config_c_minus_config_b"
        )
    else:
        single_split_out["config_c_full_strict_temporal"] = {
            "status": "not_applicable_no_raw_msr_history",
            "note": (
                "Eclipse IDE is a static CSV snapshot lacking raw Bugzilla event logs for "
                "`assigned_to`, `resolution`, `bug_status`, `component`, `product`, `severity`, "
                "and `short_desc`. Config B (`conservative_csv_changed_proxy`) is the strictest "
                "honest temporal filter supported by the tracked Eclipse data."
            ),
        }

    # --- 5. 5-Fold Expanding-Window Temporal CV ---
    cv_out: dict[str, Any] = {"status": "skipped_by_flag"}
    if run_cv:
        print(f"  [5] Running 5-Fold Expanding-Window Temporal CV for {ds_name}...", flush=True)
        cv_out = run_5fold_cv_for_dataset(
            key, ds_name, all_bugs_csv, all_bugs_c2, resolutions, id_to_name,
            sbert_model, proto_vecs, msr_cache, canon_ref=canon_ref,
        )

    return {
        "dataset_key": key,
        "dataset_name": ds_name,
        "config_b_basis": sched_b.eligibility_basis,
        "config_c_basis": (
            "not_applicable_conservative_csv_changed_proxy_only"
            if key == "eclipse"
            else "strict_completion_joint_msr + strict_as_of_query_assigned_to + exact_fixed_fixtime_B + c2_opening_metadata"
        ),
        "single_split_test": single_split_out,
        "temporal_cv_5fold": cv_out,
    }


# ---------------------------------------------------------------------------
# Main Entry Point with Full Provenance (Requirement #7)
# ---------------------------------------------------------------------------

def collect_full_provenance(msr_cache: ExtendedMSRCache) -> dict[str, Any]:
    git_prov = get_git_provenance(REPO_ROOT)
    dep_hashes: dict[str, Any] = {}
    for rel in IMPORTED_SOURCE_DEPS:
        p = REPO_ROOT / rel
        dep_hashes[rel] = {
            "size_bytes": p.stat().st_size if p.exists() else None,
            "sha256": sha256_file(p) if p.exists() else None,
        }
    for key in ("eclipse", "firefox", "core", "thunderbird"):
        rel = DATASETS[key]["csv"]
        p = REPO_ROOT / rel
        dep_hashes[f"csv_{key}"] = {"path": rel, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
    canon_p = REPO_ROOT / "results/canonical_results.json"
    if canon_p.exists():
        dep_hashes["results/canonical_results.json"] = {
            "size_bytes": canon_p.stat().st_size,
            "sha256": sha256_file(canon_p),
        }
    for fn, info in msr_cache.input_hashes.items():
        dep_hashes[f"msr_raw_{fn}"] = info

    versions = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "xgboost": xgb.__version__,
        "scikit_learn": sklearn.__version__,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
    }

    model_configs = {
        "ltr_xgb_ranker": LTR_HYPERPARAMS,
        "alkhazi_xgb_ranker": ALKHAZI_HYPERPARAMS,
        "linear_svc": {"C": 1.0, "max_iter": 2000, "random_state": GLOBAL_SEED},
        "sentence_transformer": {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "pinned_revision": PINNED_SENTENCE_TRANSFORMER_REVISIONS["sentence-transformers/all-MiniLM-L6-v2"],
            "encode_batch_size": 32,
            "local_files_only": True,
        },
        "distilroberta": {
            "model_name": "distilroberta-base",
            "pinned_revision": PINNED_TRANSFORMER_REVISIONS["distilroberta-base"],
            "max_length": 48,
            "lr": 5e-5,
            "seed": GLOBAL_SEED,
            "epochs_by_dataset": {"eclipse": 5, "firefox": 3, "core": 2, "thunderbird": 3},
            "batch_size_by_dataset": {"eclipse": 64, "firefox": 64, "core": 64, "thunderbird": 32},
        },
    }
    config_sha = hashlib.sha256(json.dumps(model_configs, sort_keys=True).encode("utf-8")).hexdigest()

    return {
        "git": git_prov,
        "environment_versions": versions,
        "model_configs": model_configs,
        "model_configs_sha256": config_sha,
        "input_and_dependency_hashes": dep_hashes,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Full Config A/B/C Temporal Counterfactual Suite (Access-2026-58588)")
    ap.add_argument("--msr-dir", type=Path, required=True, help="Local raw MSR 2013 Mozilla directory (required; fails closed).")
    ap.add_argument(
        "--datasets",
        type=str,
        default="thunderbird,eclipse,firefox,core",
        help="Comma-separated dataset keys to run (default: thunderbird,eclipse,firefox,core).",
    )
    ap.add_argument(
        "--transformer-mode",
        choices=["all", "non_core", "thunderbird", "none"],
        default="all",
        help="Which datasets receive fresh zero-cache DistilRoBERTa training across configs.",
    )
    ap.add_argument("--skip-cv", action="store_true", help="Skip 5-fold expanding-window temporal CV (smoke mode).")
    ap.add_argument(
        "--require-clean-git",
        action="store_true",
        help="Fail closed if working tree is dirty before launching the canonical Config C run.",
    )
    ap.add_argument(
        "--also-run-audits",
        action="store_true",
        help="Also run and emit assignment_history_audit.json, fix_time_reconstruction_audit.json, and c2_metadata_reconstruction_audit.json from the same verified clean HEAD snapshot.",
    )
    ap.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "experiments/temporal_eligibility_counterfactual/config_c_counterfactual_results.json",
    )
    args = ap.parse_args()

    t_start = time.time()
    msr_cache = ExtendedMSRCache(args.msr_dir)
    prov = collect_full_provenance(msr_cache)
    if args.require_clean_git and prov["git"]["working_tree_dirty"]:
        raise RuntimeError(
            f"--require-clean-git set, but working tree is dirty ({prov['git']['dirty_file_count']} modified/untracked files). "
            "Commit implementation cleanly before executing the full experiment (Requirement #7)."
        )

    sbert_model = load_offline_sentence_transformer("all-MiniLM-L6-v2")
    proto_vecs = sbert_model.encode(PROTOTYPE_SENTENCES, show_progress_bar=False)

    out_dir = args.output_json.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_output_hashes: dict[str, Any] = {}

    if args.also_run_audits:
        print("\n" + "="*84 + "\n  RUNNING STANDALONE AUDITS (ASSIGNMENT-HISTORY, EXACT FIX-TIME, C-2 METADATA)\n" + "="*84, flush=True)
        # 1. Assignment-History Audit
        t_a = time.time()
        asgn_res = run_full_assignment_history_audit(
            args.msr_dir, with_hybrid_sbert=True, msr_cache=msr_cache, sbert_model=sbert_model
        )
        asgn_res["metadata"].update(prov["git"])  # Guarantee clean pre-write git provenance
        asgn_txt = json.dumps(asgn_res, indent=2)
        if check_privacy_clean(asgn_txt):
            raise RuntimeError("Privacy leak in assignment_history_audit.json")
        asgn_path = out_dir / "assignment_history_audit.json"
        asgn_path.write_text(asgn_txt, encoding="utf-8")
        audit_output_hashes["assignment_history_audit.json"] = {
            "size_bytes": asgn_path.stat().st_size, "sha256": sha256_file(asgn_path)
        }
        print(f"  [OK] Wrote {asgn_path.name} (sha256={sha256_file(asgn_path)[:16]}, {time.time()-t_a:.1f}s)", flush=True)

        # 2. Exact Fix-Time Audit
        t_f = time.time()
        ft_data = audit_fix_time_reconstruction(msr_cache)
        ft_obj = {
            "metadata": {
                "script": "experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py",
                "version": "1.0.0-fixtime-c2-audit",
                "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "python_version": platform.python_version(),
                "msr_archive_label": REDACTED_MSR_LABEL,
                "elapsed_seconds": round(time.time() - t_f, 2),
                **prov["git"],
            },
            "input_hashes": prov["input_and_dependency_hashes"],
            "datasets": ft_data,
        }
        ft_txt = json.dumps(ft_obj, indent=2)
        if check_privacy_clean(ft_txt):
            raise RuntimeError("Privacy leak in fix_time_reconstruction_audit.json")
        ft_path = out_dir / "fix_time_reconstruction_audit.json"
        ft_path.write_text(ft_txt, encoding="utf-8")
        audit_output_hashes["fix_time_reconstruction_audit.json"] = {
            "size_bytes": ft_path.stat().st_size, "sha256": sha256_file(ft_path)
        }
        print(f"  [OK] Wrote {ft_path.name} (sha256={sha256_file(ft_path)[:16]}, {time.time()-t_f:.1f}s)", flush=True)

        # 3. C-2 Opening-Time Metadata Audit
        t_c2 = time.time()
        c2_data = audit_c2_opening_metadata(msr_cache, with_hybrid_sbert=True, sbert_model=sbert_model)
        c2_obj = {
            "metadata": {
                "script": "experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py",
                "version": "1.0.0-fixtime-c2-audit",
                "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "python_version": platform.python_version(),
                "msr_archive_label": REDACTED_MSR_LABEL,
                "elapsed_seconds": round(time.time() - t_c2, 2),
                **prov["git"],
            },
            "input_hashes": prov["input_and_dependency_hashes"],
            "datasets": c2_data,
        }
        c2_txt = json.dumps(c2_obj, indent=2)
        if check_privacy_clean(c2_txt):
            raise RuntimeError("Privacy leak in c2_metadata_reconstruction_audit.json")
        c2_path = out_dir / "c2_metadata_reconstruction_audit.json"
        c2_path.write_text(c2_txt, encoding="utf-8")
        audit_output_hashes["c2_metadata_reconstruction_audit.json"] = {
            "size_bytes": c2_path.stat().st_size, "sha256": sha256_file(c2_path)
        }
        print(f"  [OK] Wrote {c2_path.name} (sha256={sha256_file(c2_path)[:16]}, {time.time()-t_c2:.1f}s)", flush=True)

    canon_path = REPO_ROOT / "results/canonical_results.json"
    canon_ref = json.loads(canon_path.read_text(encoding="utf-8")) if canon_path.exists() else None

    ds_keys = [k.strip() for k in args.datasets.split(",") if k.strip()]
    datasets_out: dict[str, Any] = {}

    for key in ds_keys:
        if args.transformer_mode == "all":
            run_tr = True
        elif args.transformer_mode == "non_core":
            run_tr = (key != "core")
        elif args.transformer_mode == "thunderbird":
            run_tr = (key == "thunderbird")
        else:
            run_tr = False

        res_ds = run_dataset_suite(
            key, sbert_model, proto_vecs, msr_cache,
            run_cv=not args.skip_cv,
            train_transformer=run_tr,
            canon_ref=canon_ref,
        )
        datasets_out[res_ds["dataset_name"]] = res_ds

    final_obj = {
        "metadata": {
            "script": "experiments/temporal_eligibility_counterfactual/run_config_c_counterfactual.py",
            "script_version": RUNNER_VERSION,
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": GLOBAL_SEED,
            "msr_archive_label": REDACTED_MSR_LABEL,
            "reused_stale_checkpoints": False,
            "transformer_mode": args.transformer_mode,
            "run_5fold_cv": not args.skip_cv,
            "total_elapsed_seconds": round(time.time() - t_start, 2),
            **prov["git"],
        },
        "environment_versions": prov["environment_versions"],
        "model_configs": prov["model_configs"],
        "model_configs_sha256": prov["model_configs_sha256"],
        "input_and_dependency_hashes": prov["input_and_dependency_hashes"],
        "companion_audit_output_hashes": audit_output_hashes,
        "datasets": datasets_out,
    }

    payload = json.dumps(final_obj, indent=2)
    leaks = check_privacy_clean(payload)
    if leaks:
        raise RuntimeError(f"Privacy leak detected in config_c_counterfactual_results.json: {leaks}")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(payload, encoding="utf-8")
    print(f"\n[OK] Wrote {args.output_json} (sha256={sha256_file(args.output_json)}, elapsed={time.time()-t_start:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
