"""
experiments/temporal_eligibility_counterfactual/run_config_d_counterfactual.py

Isolated Scientific-Integrity Counterfactual Runner for Config D Phase
(IEEE Access Manuscript Access-2026-58588).

Strictly READ-ONLY toward all official repository artifacts (`results/canonical_results.json`,
`tables/`, `figures/`, `final_revised_submission/`, `data/`, `src/`, `scripts/`, `models/`)
AND preserves all existing Config A / B / C code, JSON outputs, and reports untouched.

Implements four cleanly separated experimental tracks from ONE verified clean Git HEAD:
  - Track 1 (Paired Final-Product Cohort — Same-Second Exclusion Sensitivity):
      Compares reproduced Config C (`config_c_reproduced`, verified for bit-exact parity
      against committed `config_c_counterfactual_results.json`) against `config_c_no_samesec`
      (strictly excluding cross-stream same-timestamp `assigned_to == FIXED` ambiguity) across
      Mozilla Firefox, Mozilla Core, and Thunderbird on both single-split (`N=200`) and
      5-fold expanding-window temporal CV (`N=725 / 2,395 / 2,500`).
  - Track 2 (Paired Canonical Test-200 — Test-Label Attribution Sensitivity):
      Compares Policy A (all 200 final CSV labels), Policy B (excluding the 2 post-FIXED
      placeholder bugs: Core `#821283` and Thunderbird `#799504`), and Policy C (strictly
      valid pre-FIXED unambiguous human labels only: `N=194 / 187 / 174`), with 95% bootstrap
      CIs, Holm-Bonferroni correction, McNemar's test, and `L=10 / L=20` block-bootstrap.
  - Track 3 (Clean-Slate Opening-Time Product Cohort & Combined Config D):
      Rebuilds Mozilla Firefox, Mozilla Core, and Thunderbird cohorts strictly by opening-time
      `Product` (`when == reports.opening`), non-empty opening-time `Summary`, joint `FIXED`+closed
      history, and strictly valid pre-`FIXED` human resolver attribution (zero same-second ties,
      zero post-`FIXED` placeholder/human attribution, zero final-Product bias). Evaluates
      `config_d_full_strict` alongside an internal same-cohort opening-time reference
      (`config_d_cohort_opening_time_ref`) on single-split (`N=200`) and 5-fold expanding-window
      temporal CV, including fresh zero-cache DistilRoBERTa (`seed=42` on all 3 Mozilla repos,
      3-seed sensitivity `[42, 43, 44]` on Thunderbird & Firefox, and 5-fold CV DistilRoBERTa on
      Thunderbird). Explicitly tags cross-cohort comparisons against Config C as UNPAIRED.
  - Track 4 (Eclipse IDE Separate Proxy-Only Track):
      Empirically documents MSR 2013 v02 Eclipse overlap (`8,551 / 9,362` train, `0 / 200` test)
      and runs fresh `Config B (conservative_csv_changed_proxy)` single-split + 5-fold CV from
      the same clean HEAD snapshot, strictly segregated from Mozilla Config D.

Generates and populates exact SHA-256 hashes of all three companion audit JSONs
(`same_second_assignment_fixed_inventory.json`, `opening_product_cohort_audit.json`,
`test_label_attribution_sensitivity.json`) inside `config_d_counterfactual_results.json`.

Usage:
    python experiments/temporal_eligibility_counterfactual/run_config_d_counterfactual.py \
        --msr-dir <PATH_TO_MSR2013_MOZILLA_DIR> \
        --require-clean-git \
        --also-run-audits \
        --output-json experiments/temporal_eligibility_counterfactual/config_d_counterfactual_results.json
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import random
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import huggingface_hub
import numpy as np
import pandas as pd
import psutil
import scipy
import sentence_transformers
import sklearn
import torch
import transformers
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.dataset_utils import (
    DATASETS,
    compute_conditional_ranking_metrics,
    compute_ranking_metrics,
    load_canonical_split,
)
from src.loaders.base import build_developers_for_subset
from src.models.assigner import (
    PINNED_SENTENCE_TRANSFORMER_REVISIONS,
    PROTOTYPE_SENTENCES,
    load_offline_sentence_transformer,
)
from src.models.transformer_classifier import (
    PINNED_TRANSFORMER_REVISIONS,
    TransformerBugClassifier,
)
from experiments.temporal_eligibility_counterfactual.assignment_history_audit import (
    build_mozilla_assigned_to_schedule,
    detect_utc_offset_seconds,
    get_git_provenance,
)
from experiments.temporal_eligibility_counterfactual.config_d_assignment_audit import (
    build_mozilla_assigned_to_schedule_strict,
    classify_bug_assignment_history_strict,
    run_same_second_inventory_audit,
    verify_eclipse_msr_coverage,
)
from experiments.temporal_eligibility_counterfactual.config_d_cohort_builder import (
    run_opening_product_cohort_audit,
)
from experiments.temporal_eligibility_counterfactual.fix_time_and_c2_audit import (
    ExtendedMSRCache,
    build_csv_fix_time_schedule,
    build_mozilla_fix_time_schedule,
    reconstruct_opening_metadata_bugs,
)
from experiments.temporal_eligibility_counterfactual.independent_discrepancy_reproduction import (
    REDACTED_MSR_LABEL,
    check_privacy_clean,
    sha256_file,
)
from experiments.temporal_eligibility_counterfactual.run_config_c_counterfactual import (
    ALKHAZI_FEATURE_NAMES_15,
    ALKHAZI_HYPERPARAMS,
    GLOBAL_SEED,
    LTR_FEATURE_NAMES_22,
    LTR_HYPERPARAMS,
    FullTemporalCorpusIndex,
    _canonical_encode_split,
    _strip_heavy_fields,
    compare_two_single_split_configs,
    compute_within_config_single_split_sig,
    diff_training_datasets,
    evaluate_configuration,
)
from experiments.temporal_eligibility_counterfactual.statistical_validation import (
    apply_holm_to_family_entries,
    build_cv_paired_entry,
    build_single_split_paired_entry,
)
from experiments.temporal_eligibility_counterfactual.temporal_eligibility import (
    build_eclipse_conservative_schedule,
    build_mozilla_strict_completion_schedule,
    build_opening_time_schedule,
)

RUNNER_VERSION = "1.0.0-config-d-full-scientific-validation"

CORE_SINGLE_SPLIT_MODELS = [
    "Most-Frequent-Developer",
    "kNN Majority Voting",
    "SVM (Candidate Space)",
    "SVM (Full Pool)",
    "TF-IDF + Cosine (Top-5 Profile)",
    "SBERT + Cosine (Top-5 Profile)",
    "Alkhazi et al. (2020) [TF-IDF Pool]",
    "Alkhazi et al. (2020) [Hybrid Pool]",
    "WSM-Uniform",
    "WSM-SPW",
    "Hybrid SPW + LTR (Proposed)",
    "Hybrid SPW + LTR + Recency",
    "LTR w/o SPW / Cat. D (13-dim)",
]

CORE_CV_MODELS = [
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

NEURAL_MODELS = [
    "DistilRoBERTa (Full Pool)",
    "DistilRoBERTa (Cand Space)",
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
    "experiments/temporal_eligibility_counterfactual/config_d_assignment_audit.py",
    "experiments/temporal_eligibility_counterfactual/config_d_cohort_builder.py",
    "experiments/temporal_eligibility_counterfactual/run_config_d_counterfactual.py",
]


# ---------------------------------------------------------------------------
# Statistical Helpers: Explicit Significance Labels & Absolute Bootstrap CIs
# ---------------------------------------------------------------------------

def annotate_significance_labels(fam: dict[str, Any]) -> dict[str, Any]:
    """
    Recursively attach explicit human-readable `significance_label`
    (`"significant_after_holm"` vs `"NOT_significant_after_holm"`) to every
    Holm-adjusted comparison block so non-significant results are unmistakably labelled.
    """
    comps = fam.get("comparisons", {})
    for entry in comps.values():
        if not isinstance(entry, dict):
            continue
        for test_k in ("paired_bootstrap", "block_bootstrap_L10", "block_bootstrap_L20"):
            blk = entry.get(test_k)
            if not isinstance(blk, dict):
                continue
            for mk in ("delta_top1_pp", "delta_mrr"):
                mb = blk.get(mk)
                if isinstance(mb, dict) and "significant_holm_at_0.05" in mb:
                    mb["significance_label"] = (
                        "significant_after_holm" if mb["significant_holm_at_0.05"] else "NOT_significant_after_holm"
                    )
        mc = entry.get("mcnemar")
        if isinstance(mc, dict) and "significant_holm_at_0.05" in mc:
            mc["significance_label"] = (
                "significant_after_holm" if mc["significant_holm_at_0.05"] else "NOT_significant_after_holm"
            )
    return fam


def annotate_nested_significance(obj: Any) -> Any:
    """Walk a nested dict and annotate every statistical family in place."""
    if isinstance(obj, dict):
        if "family_name" in obj and "comparisons" in obj:
            annotate_significance_labels(obj)
        else:
            for v in obj.values():
                annotate_nested_significance(v)
    elif isinstance(obj, list):
        for item in obj:
            annotate_nested_significance(item)
    return obj


def bootstrap_absolute_top1_and_mrr_ci(
    rr_list: list[float],
    *,
    n_resamples: int = 10_000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Compute exact point metrics + 95% bootstrap CIs for Top-1 (%) and MRR on any subset of queries."""
    n = len(rr_list)
    if n == 0:
        return {
            "n": 0,
            "top1": 0.0, "top1_ci_95": [0.0, 0.0],
            "top3": 0.0, "top5": 0.0,
            "mrr": 0.0, "mrr_ci_95": [0.0, 0.0],
        }
    arr_rr = np.asarray(rr_list, dtype=np.float64)
    arr_t1 = (arr_rr >= 1.0 - 1e-12).astype(np.float64) * 100.0
    arr_t3 = (arr_rr >= (1.0 / 3.0) - 1e-12).astype(np.float64) * 100.0
    arr_t5 = (arr_rr >= 0.2 - 1e-12).astype(np.float64) * 100.0

    rng = np.random.default_rng(seed)
    boot_t1 = np.empty(n_resamples, dtype=np.float64)
    boot_mrr = np.empty(n_resamples, dtype=np.float64)
    chunk = 2000
    for s in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - s)
        idx = rng.integers(0, n, size=(m, n))
        boot_t1[s:s + m] = arr_t1[idx].mean(axis=1)
        boot_mrr[s:s + m] = arr_rr[idx].mean(axis=1)

    t1_lo, t1_hi = np.percentile(boot_t1, [2.5, 97.5])
    mrr_lo, mrr_hi = np.percentile(boot_mrr, [2.5, 97.5])
    return {
        "n": n,
        "top1": round(float(arr_t1.mean()), 2),
        "top1_ci_95": [round(float(t1_lo), 2), round(float(t1_hi), 2)],
        "top3": round(float(arr_t3.mean()), 2),
        "top5": round(float(arr_t5.mean()), 2),
        "mrr": round(float(arr_rr.mean()), 4),
        "mrr_ci_95": [round(float(mrr_lo), 4), round(float(mrr_hi), 4)],
    }


def compare_two_single_split_configs_fixed_families(
    res_ref: dict[str, Any],
    res_new: dict[str, Any],
    family_prefix: str,
) -> dict[str, Any]:
    """
    Compare two single-split configurations (`res_new - res_ref`) using PRE-REGISTERED
    fixed families:
      - `core_13_statistical_family`: exact 13 non-Transformer models (fixed family_size=13
        across every repository, never expanded post-hoc!).
      - `neural_2_statistical_family`: dedicated 2-model DistilRoBERTa family if both configs
        include DistilRoBERTa (else None).
    """
    n_test = len(res_ref["cand_pools_hybrid"])
    q_slot_chg = sum(1 for i in range(n_test) if res_ref["top20_bug_slots"][i] != res_new["top20_bug_slots"][i])
    q_pool_chg = sum(1 for i in range(n_test) if res_ref["cand_pools_hybrid"][i] != res_new["cand_pools_hybrid"][i])

    fm_a = res_ref["test_cand_feature_map"]
    fm_b = res_new["test_cand_feature_map"]
    sh_test = sorted(set(fm_a.keys()) & set(fm_b.keys()))
    sh_test_chg = sum(1 for rk in sh_test if not np.allclose(fm_a[rk], fm_b[rk], atol=1e-7))

    def _build_fam(mnames: list[str], fname: str) -> dict[str, Any] | None:
        present = [m for m in mnames if m in res_ref["models_summary"] and m in res_new["models_summary"]]
        if len(present) != len(mnames):
            return None
        entries: dict[str, dict[str, Any]] = {}
        for m in present:
            ma = res_ref["models_summary"][m]
            mb = res_new["models_summary"][m]
            ra = res_ref["raw_models"][m]
            rb = res_new["raw_models"][m]
            e = build_single_split_paired_entry(ra["top1_hits"], rb["top1_hits"], ra["rr_list"], rb["rr_list"])
            e["ref"] = ma
            e["new"] = mb
            e["delta_top1_pp"] = round(mb["top1"] - ma["top1"], 2)
            e["delta_top3_pp"] = round(mb["top3"] - ma["top3"], 2)
            e["delta_top5_pp"] = round(mb["top5"] - ma["top5"], 2)
            e["delta_mrr"] = round(mb["mrr"] - ma["mrr"], 4)
            entries[m] = e
        return annotate_significance_labels(apply_holm_to_family_entries(fname, entries, is_cv=False))

    core_fam = _build_fam(CORE_SINGLE_SPLIT_MODELS, f"{family_prefix}__core13")
    neural_fam = _build_fam(NEURAL_MODELS, f"{family_prefix}__neural2")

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
        "core_13_statistical_family": core_fam,
        "neural_2_statistical_family": neural_fam,
    }


# ---------------------------------------------------------------------------
# Requirement #3: Test-Label Attribution Sensitivity (Policies A / B / C)
# ---------------------------------------------------------------------------

def evaluate_test_label_attribution_sensitivity(
    dataset_key: str,
    ds_name: str,
    test_bugs: list,
    resolutions: dict,
    id_to_name: dict[int, str],
    msr_cache: ExtendedMSRCache,
    utc_offset: float,
    res_c: dict[str, Any],
    res_c_nosame: dict[str, Any],
) -> dict[str, Any]:
    """
    Evaluate all models from BOTH `Config C` and `Config C_no_samesec` under three
    explicit ground-truth test-label attribution policies on the canonical Test-200 split:
      - Policy A: All 200 final CSV ground-truth labels (`all_200_final_csv`).
      - Policy B: Exclude post-FIXED placeholder labels (`exclude_post_fixed_placeholder`,
                  removing Core `#821283` and Thunderbird `#799504`).
      - Policy C: Strictly valid pre-FIXED unambiguous human labels ONLY
                  (`strict_pre_fixed_human_only`, excluding both post-FIXED placeholder
                  and cross-stream same-timestamp `assigned_to == FIXED` test bugs!).
    """
    n_test = len(test_bugs)
    policy_a_idxs = list(range(n_test))
    policy_b_idxs: list[int] = []
    policy_c_idxs: list[int] = []
    excluded_policy_b_details: list[dict[str, Any]] = []
    excluded_policy_c_only_details: list[dict[str, Any]] = []

    for i, tb in enumerate(test_bugs):
        bid = str(tb.id)
        csv_did = int(resolutions[tb.id])
        csv_email = id_to_name[csv_did]
        rep = msr_cache.reports.get(bid)
        open_ts = (
            float(rep["opening"]) + utc_offset
            if isinstance(rep, dict) and isinstance(rep.get("opening"), (int, float))
            else None
        )
        cls = classify_bug_assignment_history_strict(
            msr_cache.assigned_to.get(bid),
            msr_cache.resolution.get(bid),
            csv_email,
            raw_status_events=msr_cache.bug_status.get(bid),
            opening_ts=open_ts,
            utc_offset=utc_offset,
        )
        cat = cls["category"]
        if cat != "3_post_fixed_placeholder_to_human":
            policy_b_idxs.append(i)
        else:
            excluded_policy_b_details.append({
                "test_index": i,
                "bug_id": bid,
                "category": cat,
                "config_c_stage1_captured_csv_dev": csv_did in set(res_c["cand_pools_hybrid"][i]),
                "config_c_ltr_top1_hit": res_c["raw_models"]["Hybrid SPW + LTR (Proposed)"]["top1_hits"][i] == 1,
                "config_c_ltr_rr": round(res_c["raw_models"]["Hybrid SPW + LTR (Proposed)"]["rr_list"][i], 4),
                "config_c_nosame_stage1_captured_csv_dev": csv_did in set(res_c_nosame["cand_pools_hybrid"][i]),
                "config_c_nosame_ltr_top1_hit": res_c_nosame["raw_models"]["Hybrid SPW + LTR (Proposed)"]["top1_hits"][i] == 1,
                "config_c_nosame_ltr_rr": round(res_c_nosame["raw_models"]["Hybrid SPW + LTR (Proposed)"]["rr_list"][i], 4),
                "config_c_nosame_alk_hyb_top1_hit": res_c_nosame["raw_models"]["Alkhazi et al. (2020) [Hybrid Pool]"]["top1_hits"][i] == 1,
            })

        if cls["is_strict_pre_fixed_resolver_valid"]:
            policy_c_idxs.append(i)
        elif cat != "3_post_fixed_placeholder_to_human":
            excluded_policy_c_only_details.append({
                "test_index": i,
                "bug_id": bid,
                "category": cat,
                "sub_type": cls["same_ts_sub_type"],
                "config_c_stage1_captured_csv_dev": csv_did in set(res_c["cand_pools_hybrid"][i]),
                "config_c_ltr_top1_hit": res_c["raw_models"]["Hybrid SPW + LTR (Proposed)"]["top1_hits"][i] == 1,
                "config_c_nosame_stage1_captured_csv_dev": csv_did in set(res_c_nosame["cand_pools_hybrid"][i]),
                "config_c_nosame_ltr_top1_hit": res_c_nosame["raw_models"]["Hybrid SPW + LTR (Proposed)"]["top1_hits"][i] == 1,
                "config_c_nosame_alk_hyb_top1_hit": res_c_nosame["raw_models"]["Alkhazi et al. (2020) [Hybrid Pool]"]["top1_hits"][i] == 1,
            })

    def _eval_subset(res_obj: dict[str, Any], idxs: list[int]) -> dict[str, Any]:
        n_sub = len(idxs)
        cap_idxs = [
            i for i in idxs if int(resolutions[test_bugs[i].id]) in set(res_obj["cand_pools_hybrid"][i])
        ]
        n_cap = len(cap_idxs)
        s1_rec = round(100.0 * n_cap / max(1, n_sub), 2)
        models_out: dict[str, Any] = {}
        cond_out: dict[str, Any] = {}
        for mname, mraw in res_obj["raw_models"].items():
            sub_rr = [mraw["rr_list"][i] for i in idxs]
            models_out[mname] = bootstrap_absolute_top1_and_mrr_ci(sub_rr)
            cap_rr = [mraw["rr_list"][i] for i in cap_idxs]
            c_t1 = round(100.0 * float(np.mean([1.0 if r >= 1.0 - 1e-12 else 0.0 for r in cap_rr])), 2) if cap_rr else 0.0
            cond_out[mname] = {
                "n_captured": n_cap,
                "n_total": n_sub,
                "stage1_recall_pct": s1_rec,
                "cond_top1": c_t1,
                "cond_top1_miss_rate": round(100.0 - c_t1, 2),
                "cond_mrr": round(float(np.mean(cap_rr)), 4) if cap_rr else 0.0,
            }
        return {
            "n_evaluated": n_sub,
            "stage1_recall": {"hits": n_cap, "total": n_sub, "recall_pct": s1_rec},
            "models": models_out,
            "conditional_stage2": cond_out,
        }

    def _policy_deltas(ev_ref: dict[str, Any], ev_sub: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {
            "delta_stage1_recall_pp": round(
                ev_sub["stage1_recall"]["recall_pct"] - ev_ref["stage1_recall"]["recall_pct"], 2
            ),
            "per_model_delta": {},
        }
        for mname in ev_ref["models"]:
            if mname not in ev_sub["models"]:
                continue
            mr = ev_ref["models"][mname]
            ms = ev_sub["models"][mname]
            out["per_model_delta"][mname] = {
                "delta_top1_pp": round(ms["top1"] - mr["top1"], 2),
                "delta_top3_pp": round(ms["top3"] - mr["top3"], 2),
                "delta_top5_pp": round(ms["top5"] - mr["top5"], 2),
                "delta_mrr": round(ms["mrr"] - mr["mrr"], 4),
            }
        return out

    policies = {
        "policy_a_all_200_final_csv": policy_a_idxs,
        "policy_b_exclude_post_fixed_placeholder": policy_b_idxs,
        "policy_c_strict_pre_fixed_human_only": policy_c_idxs,
    }

    eval_by_cfg: dict[str, Any] = {}
    for cname, robj in (("config_c_reproduced", res_c), ("config_c_no_samesec", res_c_nosame)):
        ev_map = {pk: _eval_subset(robj, idxs) for pk, idxs in policies.items()}
        eval_by_cfg[cname] = {
            "policies": ev_map,
            "policy_b_minus_policy_a": _policy_deltas(
                ev_map["policy_a_all_200_final_csv"], ev_map["policy_b_exclude_post_fixed_placeholder"]
            ),
            "policy_c_minus_policy_a": _policy_deltas(
                ev_map["policy_a_all_200_final_csv"], ev_map["policy_c_strict_pre_fixed_human_only"]
            ),
        }

    # Exact paired statistical comparisons restricted to Policy C strict subset
    paired_c_nosame_vs_c_entries: dict[str, Any] = {}
    for m in CORE_SINGLE_SPLIT_MODELS:
        ha = [res_c["raw_models"][m]["top1_hits"][i] for i in policy_c_idxs]
        hb = [res_c_nosame["raw_models"][m]["top1_hits"][i] for i in policy_c_idxs]
        ra = [res_c["raw_models"][m]["rr_list"][i] for i in policy_c_idxs]
        rb = [res_c_nosame["raw_models"][m]["rr_list"][i] for i in policy_c_idxs]
        e = build_single_split_paired_entry(ha, hb, ra, rb)
        e["ref_policy_c"] = eval_by_cfg["config_c_reproduced"]["policies"]["policy_c_strict_pre_fixed_human_only"]["models"][m]
        e["new_policy_c"] = eval_by_cfg["config_c_no_samesec"]["policies"]["policy_c_strict_pre_fixed_human_only"]["models"][m]
        e["delta_top1_pp"] = round(e["new_policy_c"]["top1"] - e["ref_policy_c"]["top1"], 2)
        e["delta_mrr"] = round(e["new_policy_c"]["mrr"] - e["ref_policy_c"]["mrr"], 4)
        paired_c_nosame_vs_c_entries[m] = e
    fam_paired_policy_c = annotate_significance_labels(
        apply_holm_to_family_entries(
            f"{dataset_key}_policy_c_strict__config_c_nosame_minus_config_c__core13",
            paired_c_nosame_vs_c_entries,
            is_cv=False,
        )
    )

    within_policy_c_entries: dict[str, Any] = {}
    prop_h = [res_c_nosame["raw_models"]["Hybrid SPW + LTR (Proposed)"]["top1_hits"][i] for i in policy_c_idxs]
    prop_r = [res_c_nosame["raw_models"]["Hybrid SPW + LTR (Proposed)"]["rr_list"][i] for i in policy_c_idxs]
    for m in CORE_SINGLE_SPLIT_MODELS:
        if m == "Hybrid SPW + LTR (Proposed)":
            continue
        bh = [res_c_nosame["raw_models"][m]["top1_hits"][i] for i in policy_c_idxs]
        br = [res_c_nosame["raw_models"][m]["rr_list"][i] for i in policy_c_idxs]
        within_policy_c_entries[m] = build_single_split_paired_entry(bh, prop_h, br, prop_r)
    fam_within_policy_c = annotate_significance_labels(
        apply_holm_to_family_entries(
            f"{dataset_key}_policy_c_strict__within_c_nosame_ltr_vs_baselines__core12",
            within_policy_c_entries,
            is_cv=False,
        )
    )

    return {
        "dataset_key": dataset_key,
        "dataset_name": ds_name,
        "policy_counts": {
            "policy_a_all_200_final_csv": len(policy_a_idxs),
            "policy_b_exclude_post_fixed_placeholder": len(policy_b_idxs),
            "policy_c_strict_pre_fixed_human_only": len(policy_c_idxs),
            "n_excluded_policy_b": n_test - len(policy_b_idxs),
            "n_excluded_policy_c_total": n_test - len(policy_c_idxs),
            "n_excluded_policy_c_same_second_only": len(excluded_policy_c_only_details),
        },
        "excluded_policy_b_post_fixed_placeholder_bugs": excluded_policy_b_details,
        "excluded_policy_c_same_second_test_bugs": excluded_policy_c_only_details,
        "evaluations_by_training_config": eval_by_cfg,
        "policy_c_strict_paired_config_c_nosame_minus_config_c": fam_paired_policy_c,
        "policy_c_strict_within_config_c_nosame_ltr_vs_baselines": fam_within_policy_c,
    }


# ---------------------------------------------------------------------------
# Multi-Seed Fresh DistilRoBERTa Sensitivity Helper (Requirement #4)
# ---------------------------------------------------------------------------

def run_multiseed_transformer_sensitivity(
    dataset_key: str,
    config_tag: str,
    batch_train_bugs: list,
    batch_res_map: dict,
    test_bugs: list,
    cand_pools_hybrid: list[list[int]],
    resolutions: dict,
    *,
    seeds: list[int],
    epochs: int,
    batch_size: int,
    primary_seed_res: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Train fresh zero-cache DistilRoBERTa checkpoints across multiple random seeds
    (e.g., `[42, 43, 44]`) on the exact same strict eligible training bugs, reusing the
    already-computed `seed=42` result from `primary_seed_res` to avoid duplicate training
    while training every additional seed completely from scratch.
    """
    per_seed: dict[str, Any] = {}
    for s in seeds:
        s_key = f"seed_{s}"
        if primary_seed_res is not None and s == GLOBAL_SEED and primary_seed_res.get("transformer_meta") is not None:
            per_seed[s_key] = {
                "seed": s,
                "source": "primary_single_split_fresh_run",
                "transformer_meta": primary_seed_res["transformer_meta"],
                "full_pool": primary_seed_res["models_summary"]["DistilRoBERTa (Full Pool)"],
                "cand_space": primary_seed_res["models_summary"]["DistilRoBERTa (Cand Space)"],
                "cond_stage2_full_pool": primary_seed_res["conditional_stage2"]["DistilRoBERTa (Full Pool)"],
                "cond_stage2_cand_space": primary_seed_res["conditional_stage2"]["DistilRoBERTa (Cand Space)"],
            }
            continue

        t0 = time.time()
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        with tempfile.TemporaryDirectory() as td:
            tr_save = Path(td) / f"fresh_transformer_seed_{s}"
            clf = TransformerBugClassifier(model_name="distilroberta-base", max_length=48)
            clf.fit(
                batch_train_bugs,
                batch_res_map,
                epochs=epochs,
                batch_size=batch_size,
                lr=5e-5,
                seed=s,
                save_dir=tr_save,
                data_hash=f"{dataset_key}_{config_tag}_s{s}_{len(batch_train_bugs)}",
            )
            rk_full, rk_cand = clf.rank_test_bugs(test_bugs, cand_pools=cand_pools_hybrid)
            ev_full = compute_ranking_metrics(rk_full, test_bugs, resolutions)
            ev_cand = compute_ranking_metrics(rk_cand, test_bugs, resolutions)
            cond_full = compute_conditional_ranking_metrics(rk_full, cand_pools_hybrid, test_bugs, resolutions)
            cond_cand = compute_conditional_ranking_metrics(rk_cand, cand_pools_hybrid, test_bugs, resolutions)
            w_p = tr_save / "model.safetensors"
            if not w_p.exists():
                w_p = tr_save / "pytorch_model.bin"
            m_p = tr_save / "meta.json"
            per_seed[s_key] = {
                "seed": s,
                "source": "fresh_multiseed_run",
                "transformer_meta": {
                    "trained_from_scratch": True,
                    "reused_stale_checkpoint": False,
                    "model_name": "distilroberta-base",
                    "pinned_revision": PINNED_TRANSFORMER_REVISIONS["distilroberta-base"],
                    "max_length": 48,
                    "n_train_bugs": len(batch_train_bugs),
                    "n_classes": len(set(batch_res_map.values())),
                    "epochs": epochs,
                    "batch_size": batch_size,
                    "lr": 5e-5,
                    "seed": s,
                    "elapsed_seconds": round(time.time() - t0, 2),
                    "meta_sha256": sha256_file(m_p) if m_p.exists() else None,
                    "weights_sha256": sha256_file(w_p) if w_p.exists() else None,
                },
                "full_pool": {
                    "n": ev_full["evaluated"],
                    "top1": ev_full["top1"], "top3": ev_full["top3"],
                    "top5": ev_full["top5"], "mrr": ev_full["mrr"],
                },
                "cand_space": {
                    "n": ev_cand["evaluated"],
                    "top1": ev_cand["top1"], "top3": ev_cand["top3"],
                    "top5": ev_cand["top5"], "mrr": ev_cand["mrr"],
                },
                "cond_stage2_full_pool": cond_full,
                "cond_stage2_cand_space": cond_cand,
            }
            print(
                f"      [3-Seed Neural {dataset_key} seed={s}] Full={ev_full['top1']:.2f}%/{ev_full['mrr']:.4f} "
                f"| Cand={ev_cand['top1']:.2f}%/{ev_cand['mrr']:.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    def _agg(mode_k: str) -> dict[str, Any]:
        vals = [per_seed[f"seed_{s}"][mode_k] for s in seeds]
        return {
            "n_seeds": len(seeds),
            "seeds": list(seeds),
            "top1_mean": round(float(np.mean([v["top1"] for v in vals])), 2),
            "top1_std": round(float(np.std([v["top1"] for v in vals], ddof=0)), 2),
            "top1_min": round(float(np.min([v["top1"] for v in vals])), 2),
            "top1_max": round(float(np.max([v["top1"] for v in vals])), 2),
            "top3_mean": round(float(np.mean([v["top3"] for v in vals])), 2),
            "top3_std": round(float(np.std([v["top3"] for v in vals], ddof=0)), 2),
            "top5_mean": round(float(np.mean([v["top5"] for v in vals])), 2),
            "top5_std": round(float(np.std([v["top5"] for v in vals], ddof=0)), 2),
            "mrr_mean": round(float(np.mean([v["mrr"] for v in vals])), 4),
            "mrr_std": round(float(np.std([v["mrr"] for v in vals], ddof=0)), 4),
            "mrr_min": round(float(np.min([v["mrr"] for v in vals])), 4),
            "mrr_max": round(float(np.max([v["mrr"] for v in vals])), 4),
        }

    return {
        "status": "completed",
        "seeds": list(seeds),
        "per_seed": per_seed,
        "summary": {
            "DistilRoBERTa (Full Pool)": _agg("full_pool"),
            "DistilRoBERTa (Cand Space)": _agg("cand_space"),
        },
    }


# ---------------------------------------------------------------------------
# Track 1: Paired Final-Product Cohort — Config C vs Config C_no_samesec
# ---------------------------------------------------------------------------

def run_track1_paired_samesec_sensitivity(
    key: str,
    sbert_model,
    proto_vecs: np.ndarray,
    msr_cache: ExtendedMSRCache,
    *,
    run_cv: bool,
    train_transformer_paired: bool,
    config_c_ref: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Run paired same-cohort sensitivity comparing reproduced Config C vs Config C_no_samesec
    on canonical final-Product split (both single-split N=200 and 5-fold CV) PLUS
    Requirement #3 Test-Label Attribution Sensitivity (Policies A / B / C).
    """
    sp = load_canonical_split(key)
    ds_name = sp["name"]
    all_bugs_csv = sp["all_bugs"]
    train_bugs_csv = sp["train_bugs"]
    test_bugs_csv = sp["test_bugs"]
    resolutions = sp["resolutions"]
    id_to_name = sp["id_to_name"]
    train_devs_csv = sp["train_devs"]
    utc_off = detect_utc_offset_seconds(all_bugs_csv, msr_cache)

    print(f"\n{'='*86}\n  TRACK 1 & 2 (PAIRED FINAL-PRODUCT): {ds_name} (train={len(train_bugs_csv):,}, test={len(test_bugs_csv)})\n{'='*86}", flush=True)

    # Reconstruct C-2 opening-time metadata over ALL canonical bugs (shared by Config C & C_no_samesec)
    all_bugs_c2, _ = reconstruct_opening_metadata_bugs(key, all_bugs_csv, msr_cache)
    n_tr = len(train_bugs_csv)
    tr_bugs_c2 = all_bugs_c2[:n_tr]
    te_bugs_c2 = all_bugs_c2[n_tr:]

    tr_dn_c2, te_dn_c2 = _canonical_encode_split(sbert_model, tr_bugs_c2, te_bugs_c2)
    vec_c2 = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
    tr_sp_c2 = vec_c2.fit_transform([b.description for b in tr_bugs_c2])
    te_sp_c2 = vec_c2.transform([b.description for b in te_bugs_c2])

    sched_b = build_mozilla_strict_completion_schedule(key, train_bugs_csv, msr_cache)
    ft_b = build_mozilla_fix_time_schedule(key, train_bugs_csv, msr_cache, variant="B_exact_fixed")

    asgn_c = build_mozilla_assigned_to_schedule(
        key, tr_bugs_c2, resolutions, id_to_name, msr_cache, exclude_ambiguous_post_fixed_human=True
    )
    asgn_c_nosame = build_mozilla_assigned_to_schedule_strict(
        key, tr_bugs_c2, resolutions, id_to_name, msr_cache,
        policy="config_c_no_samesec",
        exclude_earlier_fixed_same_ts_segments=False,
    )

    tr_ep = 2 if key == "core" else 3
    tr_bs = 32 if key == "thunderbird" else 64

    corpus_c = FullTemporalCorpusIndex(
        tr_bugs_c2, train_devs_csv, resolutions, tr_dn_c2, tr_sp_c2, vec_c2, proto_vecs,
        asgn_schedule=asgn_c, ft_schedule=ft_b,
    )
    corpus_c_nosame = FullTemporalCorpusIndex(
        tr_bugs_c2, train_devs_csv, resolutions, tr_dn_c2, tr_sp_c2, vec_c2, proto_vecs,
        asgn_schedule=asgn_c_nosame, ft_schedule=ft_b,
    )

    print(f"  [T1-1] Single-Split Config C (reproduced, transformer={train_transformer_paired})...", flush=True)
    res_c = evaluate_configuration(
        corpus_c, sched_b, te_bugs_c2, te_dn_c2, te_sp_c2, resolutions,
        include_ir_baselines=True, train_transformer=train_transformer_paired,
        transformer_epochs=tr_ep, transformer_bs=tr_bs,
    )

    print(f"  [T1-2] Single-Split Config C_no_samesec (same-second excluded, transformer={train_transformer_paired})...", flush=True)
    res_c_nosame = evaluate_configuration(
        corpus_c_nosame, sched_b, te_bugs_c2, te_dn_c2, te_sp_c2, resolutions,
        include_ir_baselines=True, train_transformer=train_transformer_paired,
        transformer_epochs=tr_ep, transformer_bs=tr_bs,
    )

    print(
        f"      Config C        : R@20={res_c['stage1_recall']['recall_pct']:.2f}% | LTR={res_c['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%/{res_c['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f}\n"
        f"      Config C_noSame : R@20={res_c_nosame['stage1_recall']['recall_pct']:.2f}% | LTR={res_c_nosame['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%/{res_c_nosame['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f}",
        flush=True,
    )

    # Verify bit-exact parity of reproduced Config C vs committed config_c_counterfactual_results.json!
    c_parity: dict[str, Any] = {}
    if config_c_ref is not None and ds_name in config_c_ref.get("datasets", {}):
        ref_ss = config_c_ref["datasets"][ds_name]["single_split_test"].get("config_c_full_strict_temporal", {})
        ref_models = ref_ss.get("models", {})
        c_parity["Stage-1 Recall@20"] = {
            "reproduced": res_c["stage1_recall"]["recall_pct"],
            "committed_config_c": ref_ss.get("stage1_recall", {}).get("recall_pct"),
            "exact_match": res_c["stage1_recall"]["recall_pct"] == ref_ss.get("stage1_recall", {}).get("recall_pct"),
        }
        for m in CORE_SINGLE_SPLIT_MODELS:
            if m in ref_models and m in res_c["models_summary"]:
                r_m = res_c["models_summary"][m]
                c_m = ref_models[m]
                c_parity[m] = {
                    "reproduced": {"top1": r_m["top1"], "top3": r_m["top3"], "top5": r_m["top5"], "mrr": r_m["mrr"]},
                    "committed_config_c": {"top1": c_m["top1"], "top3": c_m["top3"], "top5": c_m["top5"], "mrr": c_m["mrr"]},
                    "exact_match": (
                        r_m["top1"] == c_m["top1"] and r_m["top3"] == c_m["top3"]
                        and r_m["top5"] == c_m["top5"] and r_m["mrr"] == c_m["mrr"]
                    ),
                }
        n_ex = sum(1 for v in c_parity.values() if v["exact_match"])
        print(f"      Config C Reproduction Parity vs Committed JSON: {n_ex}/{len(c_parity)} EXACT", flush=True)

    # Track 2: Test-label attribution sensitivity (Policies A / B / C)
    test_label_sens = evaluate_test_label_attribution_sensitivity(
        key, ds_name, test_bugs_csv, resolutions, id_to_name, msr_cache, utc_off, res_c, res_c_nosame
    )

    sig_c = annotate_nested_significance(compute_within_config_single_split_sig(res_c["raw_models"], f"{key}_paired_c"))
    sig_c_ns = annotate_nested_significance(compute_within_config_single_split_sig(res_c_nosame["raw_models"], f"{key}_paired_c_nosamesec"))
    paired_diff_ss = compare_two_single_split_configs_fixed_families(
        res_c, res_c_nosame, f"{key}_paired_ss__config_c_nosamesec_minus_config_c"
    )

    # 5-Fold Expanding-Window CV paired comparison (Config C vs Config C_no_samesec)
    cv_out: dict[str, Any] = {"status": "skipped_by_flag"}
    if run_cv:
        print(f"  [T1-3] Running Paired 5-Fold CV (Config C vs Config C_no_samesec) for {ds_name}...", flush=True)
        n_all = len(all_bugs_csv)
        n_folds = 5
        fold_size = n_all // n_folds
        test_per_fold = min(500, max(100, fold_size // 4))

        cfgs = ("config_c_reproduced", "config_c_no_samesec")
        fold_hits = {c: {m: [] for m in CORE_CV_MODELS} for c in cfgs}
        fold_rr = {c: {m: [] for m in CORE_CV_MODELS} for c in cfgs}
        fold_metrics = {c: {m: [] for m in CORE_CV_MODELS} for c in cfgs}
        fold_recalls = {c: [] for c in cfgs}
        fold_cond_hits = {c: {m: [] for m in CORE_CV_MODELS} for c in cfgs}
        fold_cond_rr = {c: {m: [] for m in CORE_CV_MODELS} for c in cfgs}
        per_fold_acc: list[dict[str, Any]] = []

        for f_idx in range(n_folds):
            te_end = (f_idx + 1) * fold_size
            tr_end = te_end - test_per_fold
            f_tr_csv = all_bugs_csv[:tr_end]
            f_tr_c2 = all_bugs_c2[:tr_end]
            f_te_c2 = all_bugs_c2[tr_end:te_end]
            f_devs = build_developers_for_subset(f_tr_c2, resolutions, id_to_name)

            tr_dn_f, te_dn_f = _canonical_encode_split(sbert_model, f_tr_c2, f_te_c2)
            vec_f = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
            tr_sp_f = vec_f.fit_transform([b.description for b in f_tr_c2])
            te_sp_f = vec_f.transform([b.description for b in f_te_c2])

            sb_f = build_mozilla_strict_completion_schedule(key, f_tr_csv, msr_cache)
            ft_f = build_mozilla_fix_time_schedule(key, f_tr_csv, msr_cache, variant="B_exact_fixed")
            as_c_f = build_mozilla_assigned_to_schedule(
                key, f_tr_c2, resolutions, id_to_name, msr_cache, exclude_ambiguous_post_fixed_human=True
            )
            as_ns_f = build_mozilla_assigned_to_schedule_strict(
                key, f_tr_c2, resolutions, id_to_name, msr_cache,
                policy="config_c_no_samesec", exclude_earlier_fixed_same_ts_segments=False,
            )

            corp_c_f = FullTemporalCorpusIndex(f_tr_c2, f_devs, resolutions, tr_dn_f, tr_sp_f, vec_f, proto_vecs, asgn_schedule=as_c_f, ft_schedule=ft_f)
            corp_ns_f = FullTemporalCorpusIndex(f_tr_c2, f_devs, resolutions, tr_dn_f, tr_sp_f, vec_f, proto_vecs, asgn_schedule=as_ns_f, ft_schedule=ft_f)

            rf_c = evaluate_configuration(corp_c_f, sb_f, f_te_c2, te_dn_f, te_sp_f, resolutions, include_ir_baselines=False, train_transformer=False)
            rf_ns = evaluate_configuration(corp_ns_f, sb_f, f_te_c2, te_dn_f, te_sp_f, resolutions, include_ir_baselines=False, train_transformer=False)

            fmap = {"config_c_reproduced": rf_c, "config_c_no_samesec": rf_ns}
            for ck, fr in fmap.items():
                fold_recalls[ck].append({"fold": f_idx + 1, **fr["stage1_recall"]})
                for m in CORE_CV_MODELS:
                    fold_hits[ck][m].append(fr["raw_models"][m]["top1_hits"])
                    fold_rr[ck][m].append(fr["raw_models"][m]["rr_list"])
                    fold_metrics[ck][m].append(fr["models_summary"][m])
                    for qi, tb in enumerate(f_te_c2):
                        if int(resolutions[tb.id]) in fr["cand_pools_hybrid"][qi]:
                            fold_cond_hits[ck][m].append(fr["raw_models"][m]["top1_hits"][qi])
                            fold_cond_rr[ck][m].append(fr["raw_models"][m]["rr_list"][qi])

            dltr = diff_training_datasets(rf_c["ltr_data"], rf_ns["ltr_data"], "X_22", LTR_FEATURE_NAMES_22)
            per_fold_acc.append({
                "fold": f_idx + 1,
                "train_size": len(f_tr_c2),
                "test_size": len(f_te_c2),
                "n_same_ts_excluded_in_fold_train": len(as_ns_f.excluded_same_ts_bug_ids),
                "stage1_recall_c": rf_c["stage1_recall"]["recall_pct"],
                "stage1_recall_c_nosame": rf_ns["stage1_recall"]["recall_pct"],
                "delta_stage1_pp": round(rf_ns["stage1_recall"]["recall_pct"] - rf_c["stage1_recall"]["recall_pct"], 2),
                "ltr_groups_c": dltr["groups_ref"],
                "ltr_groups_c_nosame": dltr["groups_new"],
                "ltr_shared_rows_changed_pct": dltr["shared_rows_with_any_feature_change_pct"],
            })
            print(
                f"      [Paired CV F{f_idx+1}/5] C R@20={rf_c['stage1_recall']['recall_pct']:.2f}% LTR={rf_c['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}% | "
                f"C_noSame R@20={rf_ns['stage1_recall']['recall_pct']:.2f}% LTR={rf_ns['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%",
                flush=True,
            )

        per_cfg_cv: dict[str, Any] = {}
        n_pool = n_folds * test_per_fold
        for ck in cfgs:
            summ: dict[str, Any] = {
                "Stage-1 Recall@20": {
                    "recall_mean": round(float(np.mean([r["recall_pct"] for r in fold_recalls[ck]])), 2),
                    "recall_std": round(float(np.std([r["recall_pct"] for r in fold_recalls[ck]], ddof=0)), 2),
                    "per_fold": fold_recalls[ck],
                }
            }
            cond_p: dict[str, Any] = {}
            for m in CORE_CV_MODELS:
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
                ch, cr = fold_cond_hits[ck][m], fold_cond_rr[ck][m]
                nc = len(ch)
                ct1 = round(100.0 * float(np.mean(ch)), 2) if nc else 0.0
                cond_p[m] = {
                    "n_captured": nc, "n_total": n_pool,
                    "stage1_recall_pct": round(100.0 * nc / n_pool, 2),
                    "cond_top1": ct1, "cond_top1_miss_rate": round(100.0 - ct1, 2),
                    "cond_mrr": round(float(np.mean(cr)), 4) if nc else 0.0,
                }
            per_cfg_cv[ck] = {"summary": summ, "conditional_stage2_pooled": cond_p}

        cross_entries = {}
        for m in CORE_CV_MODELS:
            sa = per_cfg_cv["config_c_reproduced"]["summary"][m]
            sb = per_cfg_cv["config_c_no_samesec"]["summary"][m]
            e = build_cv_paired_entry(
                fold_hits["config_c_reproduced"][m], fold_hits["config_c_no_samesec"][m],
                fold_rr["config_c_reproduced"][m], fold_rr["config_c_no_samesec"][m],
            )
            e["ref_top1_mean"] = sa["top1_mean"]
            e["new_top1_mean"] = sb["top1_mean"]
            e["delta_top1_pp"] = round(sb["top1_mean"] - sa["top1_mean"], 2)
            e["ref_mrr_mean"] = sa["mrr_mean"]
            e["new_mrr_mean"] = sb["mrr_mean"]
            e["delta_mrr"] = round(sb["mrr_mean"] - sa["mrr_mean"], 4)
            cross_entries[m] = e
        cv_cross_fam = annotate_significance_labels(
            apply_holm_to_family_entries(
                f"{key}_paired_cv__config_c_nosamesec_minus_config_c__core11", cross_entries, is_cv=True
            )
        )

        # Verify CV Config C reproduction parity against committed config_c_counterfactual_results.json
        cv_c_parity: dict[str, Any] = {}
        if config_c_ref is not None and ds_name in config_c_ref.get("datasets", {}):
            ref_cv = config_c_ref["datasets"][ds_name].get("temporal_cv_5fold", {}).get("configs", {}).get("config_c", {}).get("summary", {})
            rep_cv = per_cfg_cv["config_c_reproduced"]["summary"]
            if "Stage-1 Recall@20" in ref_cv:
                cv_c_parity["Stage-1 Recall@20"] = {
                    "reproduced": rep_cv["Stage-1 Recall@20"]["recall_mean"],
                    "committed_config_c": ref_cv["Stage-1 Recall@20"]["recall_mean"],
                    "exact_match": rep_cv["Stage-1 Recall@20"]["recall_mean"] == ref_cv["Stage-1 Recall@20"]["recall_mean"],
                }
            for m in CORE_CV_MODELS:
                if m in ref_cv:
                    cv_c_parity[m] = {
                        "reproduced": {"top1_mean": rep_cv[m]["top1_mean"], "mrr_mean": rep_cv[m]["mrr_mean"]},
                        "committed_config_c": {"top1_mean": ref_cv[m]["top1_mean"], "mrr_mean": ref_cv[m]["mrr_mean"]},
                        "exact_match": (
                            rep_cv[m]["top1_mean"] == ref_cv[m]["top1_mean"]
                            and rep_cv[m]["mrr_mean"] == ref_cv[m]["mrr_mean"]
                        ),
                    }

        cv_out = {
            "status": "completed",
            "n_folds": n_folds,
            "test_per_fold": test_per_fold,
            "total_pooled_queries": n_pool,
            "configs": per_cfg_cv,
            "config_c_cv_reproduction_parity": cv_c_parity,
            "config_c_nosamesec_minus_config_c": {
                "delta_stage1_recall_mean_pp": round(
                    per_cfg_cv["config_c_no_samesec"]["summary"]["Stage-1 Recall@20"]["recall_mean"]
                    - per_cfg_cv["config_c_reproduced"]["summary"]["Stage-1 Recall@20"]["recall_mean"],
                    2,
                ),
                "statistical_family": cv_cross_fam,
            },
            "per_fold_change_accounting": per_fold_acc,
        }

    track1_out = {
        "dataset_key": key,
        "dataset_name": ds_name,
        "comparison_type": "paired_same_cohort_canonical_final_product",
        "single_split_test": {
            "config_c_reproduced": _strip_heavy_fields(res_c, sig_c),
            "config_c_no_samesec": _strip_heavy_fields(res_c_nosame, sig_c_ns),
            "config_c_reproduction_parity_vs_committed_json": c_parity,
            "config_c_nosamesec_minus_config_c": paired_diff_ss,
        },
        "temporal_cv_5fold": cv_out,
    }
    return track1_out, test_label_sens


# ---------------------------------------------------------------------------
# Track 3: Clean-Slate Opening-Time Product Cohort & Combined Config D
# ---------------------------------------------------------------------------

def run_track3_config_d_clean_slate(
    key: str,
    strict_sp: dict[str, Any],
    sbert_model,
    proto_vecs: np.ndarray,
    msr_cache: ExtendedMSRCache,
    *,
    run_cv: bool,
    train_transformer_ss: bool,
    multiseed_list: list[int] | None,
    train_transformer_cv: bool,
) -> dict[str, Any]:
    """
    Execute Combined Config D on the clean-slate opening-time Product strictly-valid
    pre-FIXED cohort, alongside an internal same-cohort opening-time reference
    (`config_d_cohort_opening_time_ref`) so leakage impact can ALSO be measured in a
    strictly paired design inside the clean-slate cohort.
    """
    ds_name = strict_sp["name"]
    all_open = strict_sp["all_bugs"]
    tr_open = strict_sp["train_bugs"]
    te_open = strict_sp["test_bugs"]
    all_fin = strict_sp["all_bugs_final_meta"]
    tr_fin = strict_sp["train_bugs_final_meta"]
    te_fin = strict_sp["test_bugs_final_meta"]
    resolutions = strict_sp["resolutions"]
    id_to_name = strict_sp["id_to_name"]
    tr_devs = strict_sp["train_devs"]

    print(
        f"\n{'='*86}\n  TRACK 3 (CLEAN-SLATE CONFIG D): {ds_name} "
        f"(n_all={len(all_open):,}, n_train={len(tr_open):,}, n_test={len(te_open)}, devs={len(tr_devs):,})\n{'='*86}",
        flush=True,
    )

    tr_ep = 2 if key == "core" else 3
    tr_bs = 32 if key == "thunderbird" else 64

    # 1. Encode Opening-Time Summary fresh at canonical batch_size=32
    t_enc = time.time()
    tr_dn_open, te_dn_open = _canonical_encode_split(sbert_model, tr_open, te_open)
    vec_open = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
    tr_sp_open = vec_open.fit_transform([b.description for b in tr_open])
    te_sp_open = vec_open.transform([b.description for b in te_open])

    # Internal same-cohort Opening-Time Reference (final metadata + opening-time eligibility, non-Transformer)
    tr_dn_fin, te_dn_fin = _canonical_encode_split(sbert_model, tr_fin, te_fin)
    vec_fin = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
    tr_sp_fin = vec_fin.fit_transform([b.description for b in tr_fin])
    te_sp_fin = vec_fin.transform([b.description for b in te_fin])
    print(f"  Encoded clean-slate opening & reference splits in {time.time()-t_enc:.1f}s.", flush=True)

    sched_open_ref = build_opening_time_schedule(key, tr_fin)
    ft_csv_ref = build_csv_fix_time_schedule(key, tr_fin)
    corpus_open_ref = FullTemporalCorpusIndex(
        tr_fin, tr_devs, resolutions, tr_dn_fin, tr_sp_fin, vec_fin, proto_vecs,
        asgn_schedule=None, ft_schedule=ft_csv_ref,
    )

    sched_d = build_mozilla_strict_completion_schedule(key, tr_open, msr_cache)
    asgn_d = build_mozilla_assigned_to_schedule_strict(
        key, tr_open, resolutions, id_to_name, msr_cache,
        policy="config_d_strict_pre_fixed",
        exclude_earlier_fixed_same_ts_segments=True,
        utc_offset_override=0.0,
    )
    ft_d = build_mozilla_fix_time_schedule(key, tr_open, msr_cache, variant="B_exact_fixed")
    corpus_d = FullTemporalCorpusIndex(
        tr_open, tr_devs, resolutions, tr_dn_open, tr_sp_open, vec_open, proto_vecs,
        asgn_schedule=asgn_d, ft_schedule=ft_d,
    )

    print("  [T3-1] Single-Split Same-Cohort Opening-Time Reference (non-Transformer)...", flush=True)
    res_ref = evaluate_configuration(
        corpus_open_ref, sched_open_ref, te_fin, te_dn_fin, te_sp_fin, resolutions,
        include_ir_baselines=True, train_transformer=False,
    )

    print(f"  [T3-2] Single-Split Combined Config D (transformer={train_transformer_ss}, seed=42)...", flush=True)
    res_d = evaluate_configuration(
        corpus_d, sched_d, te_open, te_dn_open, te_sp_open, resolutions,
        include_ir_baselines=True, train_transformer=train_transformer_ss,
        transformer_epochs=tr_ep, transformer_bs=tr_bs,
    )
    print(
        f"      Open-Ref: R@20={res_ref['stage1_recall']['recall_pct']:.2f}% | LTR={res_ref['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%/{res_ref['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f}\n"
        f"      Config D: R@20={res_d['stage1_recall']['recall_pct']:.2f}% | LTR={res_d['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%/{res_d['models_summary']['Hybrid SPW + LTR (Proposed)']['mrr']:.4f} | +Rec={res_d['models_summary']['Hybrid SPW + LTR + Recency']['top1']:.2f}%/{res_d['models_summary']['Hybrid SPW + LTR + Recency']['mrr']:.4f}",
        flush=True,
    )

    # Multi-seed DistilRoBERTa sensitivity if enabled for this repository
    multiseed_out: dict[str, Any]
    if train_transformer_ss and multiseed_list and len(multiseed_list) >= 3:
        print(f"  [T3-3] Multi-Seed DistilRoBERTa Sensitivity on Config D ({multiseed_list})...", flush=True)
        t_split = float(te_open[0].created_at)
        obs_ts, elig_ts, _, _ = corpus_d.resolve_obs_state_at(t_split, sched_d)
        b_idx = np.where(elig_ts)[0]
        b_tr_bugs = [corpus_d.train_bugs[int(i)] for i in b_idx]
        b_res_map = {b_tr_bugs[m].id: int(obs_ts[int(b_idx[m])]) for m in range(len(b_tr_bugs))}
        multiseed_out = run_multiseed_transformer_sensitivity(
            key, "config_d", b_tr_bugs, b_res_map, te_open,
            res_d["cand_pools_hybrid"], resolutions,
            seeds=multiseed_list, epochs=tr_ep, batch_size=tr_bs,
            primary_seed_res=res_d,
        )
    else:
        tr_sec = (res_d.get("transformer_meta") or {}).get("elapsed_seconds")
        multiseed_out = {
            "status": "single_seed_42_only_cpu_budget",
            "seeds_run": [GLOBAL_SEED] if train_transformer_ss else [],
            "estimated_extra_2_seeds_hours_cpu": round(2.0 * float(tr_sec) / 3600.0, 2) if tr_sec else None,
        }

    # Add absolute 95% CIs for every model in Config D single-split
    abs_ci_d = {
        m: bootstrap_absolute_top1_and_mrr_ci(res_d["raw_models"][m]["rr_list"])
        for m in res_d["raw_models"]
    }

    sig_ref = annotate_nested_significance(compute_within_config_single_split_sig(res_ref["raw_models"], f"{key}_d_openref"))
    sig_d = annotate_nested_significance(compute_within_config_single_split_sig(res_d["raw_models"], f"{key}_config_d"))
    paired_d_minus_ref = compare_two_single_split_configs_fixed_families(
        res_ref, res_d, f"{key}_clean_slate_ss__config_d_minus_openref"
    )

    # 5-Fold Expanding-Window Temporal CV on the Clean-Slate Config D Cohort
    cv_out: dict[str, Any] = {"status": "skipped_by_flag"}
    if run_cv:
        print(f"  [T3-4] Running Clean-Slate 5-Fold CV for {ds_name} (transformer_cv={train_transformer_cv})...", flush=True)
        n_all = len(all_open)
        n_folds = 5
        fold_size = n_all // n_folds
        test_per_fold = min(500, max(100, fold_size // 4))
        n_pool = n_folds * test_per_fold

        cv_models_d = list(CORE_CV_MODELS) + (list(NEURAL_MODELS) if train_transformer_cv else [])
        cfgs = ("opening_time_ref", "config_d_full_strict")
        fold_hits = {
            "opening_time_ref": {m: [] for m in CORE_CV_MODELS},
            "config_d_full_strict": {m: [] for m in cv_models_d},
        }
        fold_rr = {
            "opening_time_ref": {m: [] for m in CORE_CV_MODELS},
            "config_d_full_strict": {m: [] for m in cv_models_d},
        }
        fold_metrics = {
            "opening_time_ref": {m: [] for m in CORE_CV_MODELS},
            "config_d_full_strict": {m: [] for m in cv_models_d},
        }
        fold_recalls: dict[str, list[dict[str, Any]]] = {c: [] for c in cfgs}
        fold_cond_hits = {
            "opening_time_ref": {m: [] for m in CORE_CV_MODELS},
            "config_d_full_strict": {m: [] for m in cv_models_d},
        }
        fold_cond_rr = {
            "opening_time_ref": {m: [] for m in CORE_CV_MODELS},
            "config_d_full_strict": {m: [] for m in cv_models_d},
        }
        fold_tr_metas: list[dict[str, Any]] = []
        per_fold_acc: list[dict[str, Any]] = []

        for f_idx in range(n_folds):
            te_end = (f_idx + 1) * fold_size
            tr_end = te_end - test_per_fold

            f_tr_open = all_open[:tr_end]
            f_te_open = all_open[tr_end:te_end]
            f_tr_fin = all_fin[:tr_end]
            f_te_fin = all_fin[tr_end:te_end]
            f_devs = build_developers_for_subset(f_tr_open, resolutions, id_to_name)

            # Reference
            tr_dn_fr, te_dn_fr = _canonical_encode_split(sbert_model, f_tr_fin, f_te_fin)
            vec_fr = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
            tr_sp_fr = vec_fr.fit_transform([b.description for b in f_tr_fin])
            te_sp_fr = vec_fr.transform([b.description for b in f_te_fin])
            corp_fr = FullTemporalCorpusIndex(
                f_tr_fin, f_devs, resolutions, tr_dn_fr, tr_sp_fr, vec_fr, proto_vecs,
                asgn_schedule=None, ft_schedule=build_csv_fix_time_schedule(key, f_tr_fin),
            )
            rf_ref = evaluate_configuration(
                corp_fr, build_opening_time_schedule(key, f_tr_fin),
                f_te_fin, te_dn_fr, te_sp_fr, resolutions,
                include_ir_baselines=False, train_transformer=False,
            )

            # Config D
            tr_dn_fd, te_dn_fd = _canonical_encode_split(sbert_model, f_tr_open, f_te_open)
            vec_fd = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
            tr_sp_fd = vec_fd.fit_transform([b.description for b in f_tr_open])
            te_sp_fd = vec_fd.transform([b.description for b in f_te_open])
            sched_fd = build_mozilla_strict_completion_schedule(key, f_tr_open, msr_cache)
            asgn_fd = build_mozilla_assigned_to_schedule_strict(
                key, f_tr_open, resolutions, id_to_name, msr_cache,
                policy="config_d_strict_pre_fixed",
                exclude_earlier_fixed_same_ts_segments=True,
                utc_offset_override=0.0,
            )
            ft_fd = build_mozilla_fix_time_schedule(key, f_tr_open, msr_cache, variant="B_exact_fixed")
            corp_fd = FullTemporalCorpusIndex(
                f_tr_open, f_devs, resolutions, tr_dn_fd, tr_sp_fd, vec_fd, proto_vecs,
                asgn_schedule=asgn_fd, ft_schedule=ft_fd,
            )
            rf_d = evaluate_configuration(
                corp_fd, sched_fd, f_te_open, te_dn_fd, te_sp_fd, resolutions,
                include_ir_baselines=False, train_transformer=train_transformer_cv,
                transformer_epochs=tr_ep, transformer_bs=tr_bs,
            )
            if train_transformer_cv and rf_d.get("transformer_meta") is not None:
                fold_tr_metas.append({"fold": f_idx + 1, **rf_d["transformer_meta"]})

            for ck, fr, mlist in (
                ("opening_time_ref", rf_ref, CORE_CV_MODELS),
                ("config_d_full_strict", rf_d, cv_models_d),
            ):
                fold_recalls[ck].append({"fold": f_idx + 1, **fr["stage1_recall"]})
                for m in mlist:
                    fold_hits[ck][m].append(fr["raw_models"][m]["top1_hits"])
                    fold_rr[ck][m].append(fr["raw_models"][m]["rr_list"])
                    fold_metrics[ck][m].append(fr["models_summary"][m])
                    for qi, tb in enumerate(f_te_open):
                        if int(resolutions[tb.id]) in fr["cand_pools_hybrid"][qi]:
                            fold_cond_hits[ck][m].append(fr["raw_models"][m]["top1_hits"][qi])
                            fold_cond_rr[ck][m].append(fr["raw_models"][m]["rr_list"][qi])

            dltr = diff_training_datasets(rf_ref["ltr_data"], rf_d["ltr_data"], "X_22", LTR_FEATURE_NAMES_22)
            per_fold_acc.append({
                "fold": f_idx + 1,
                "train_size": len(f_tr_open),
                "test_size": len(f_te_open),
                "batch_train_excluded_config_d": rf_d["batch_train_excluded_at_tsplit"],
                "stage1_recall_ref": rf_ref["stage1_recall"]["recall_pct"],
                "stage1_recall_config_d": rf_d["stage1_recall"]["recall_pct"],
                "delta_stage1_pp": round(rf_d["stage1_recall"]["recall_pct"] - rf_ref["stage1_recall"]["recall_pct"], 2),
                "ltr_groups_ref": dltr["groups_ref"],
                "ltr_groups_config_d": dltr["groups_new"],
                "ltr_shared_rows_changed_pct": dltr["shared_rows_with_any_feature_change_pct"],
            })
            tr_info = f" | DistilRoBERTa(Cand)={rf_d['models_summary']['DistilRoBERTa (Cand Space)']['top1']:.2f}%" if train_transformer_cv else ""
            print(
                f"      [Config D CV F{f_idx+1}/5] Ref R@20={rf_ref['stage1_recall']['recall_pct']:.2f}% LTR={rf_ref['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}% | "
                f"D R@20={rf_d['stage1_recall']['recall_pct']:.2f}% LTR={rf_d['models_summary']['Hybrid SPW + LTR (Proposed)']['top1']:.2f}%{tr_info}",
                flush=True,
            )

        per_cfg_cv: dict[str, Any] = {}
        for ck, mlist in (("opening_time_ref", CORE_CV_MODELS), ("config_d_full_strict", cv_models_d)):
            summ: dict[str, Any] = {
                "Stage-1 Recall@20": {
                    "recall_mean": round(float(np.mean([r["recall_pct"] for r in fold_recalls[ck]])), 2),
                    "recall_std": round(float(np.std([r["recall_pct"] for r in fold_recalls[ck]], ddof=0)), 2),
                    "per_fold": fold_recalls[ck],
                }
            }
            cond_p: dict[str, Any] = {}
            for m in mlist:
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
                ch, cr = fold_cond_hits[ck][m], fold_cond_rr[ck][m]
                nc = len(ch)
                ct1 = round(100.0 * float(np.mean(ch)), 2) if nc else 0.0
                cond_p[m] = {
                    "n_captured": nc, "n_total": n_pool,
                    "stage1_recall_pct": round(100.0 * nc / n_pool, 2),
                    "cond_top1": ct1, "cond_top1_miss_rate": round(100.0 - ct1, 2),
                    "cond_mrr": round(float(np.mean(cr)), 4) if nc else 0.0,
                }

            # Fixed pre-registered within-config CV families (10 core baselines; separate 2 neural if present)
            w_core_entries = {
                m: build_cv_paired_entry(
                    fold_hits[ck][m], fold_hits[ck]["Hybrid SPW + LTR (Proposed)"],
                    fold_rr[ck][m], fold_rr[ck]["Hybrid SPW + LTR (Proposed)"],
                )
                for m in CORE_CV_MODELS if m != "Hybrid SPW + LTR (Proposed)"
            }
            w_fam_core = annotate_significance_labels(
                apply_holm_to_family_entries(f"{key}_cv_{ck}__within_ltr_vs_core10", w_core_entries, is_cv=True)
            )
            w_fam_neural = None
            if ck == "config_d_full_strict" and train_transformer_cv:
                w_n_entries = {
                    m: build_cv_paired_entry(
                        fold_hits[ck][m], fold_hits[ck]["Hybrid SPW + LTR (Proposed)"],
                        fold_rr[ck][m], fold_rr[ck]["Hybrid SPW + LTR (Proposed)"],
                    )
                    for m in NEURAL_MODELS
                }
                w_fam_neural = annotate_significance_labels(
                    apply_holm_to_family_entries(f"{key}_cv_{ck}__within_ltr_vs_neural2", w_n_entries, is_cv=True)
                )

            r_entries = {
                ref: build_cv_paired_entry(
                    fold_hits[ck][ref], fold_hits[ck]["Hybrid SPW + LTR + Recency"],
                    fold_rr[ck][ref], fold_rr[ck]["Hybrid SPW + LTR + Recency"],
                )
                for ref in ("Hybrid SPW + LTR (Proposed)", "Alkhazi et al. (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [Hybrid Pool]")
            }
            w_fam_rec = annotate_significance_labels(
                apply_holm_to_family_entries(f"{key}_cv_{ck}__within_recency_vs_refs3", r_entries, is_cv=True)
            )
            per_cfg_cv[ck] = {
                "summary": summ,
                "conditional_stage2_pooled": cond_p,
                "within_config_significance": {
                    "ltr_vs_core10_baselines": w_fam_core,
                    "ltr_vs_neural2_baselines": w_fam_neural,
                    "recency_vs_refs3": w_fam_rec,
                },
            }

        # Paired CV comparison: Config D - Opening-Time Ref (fixed 11-model core family)
        cv_cross_entries = {}
        for m in CORE_CV_MODELS:
            sa = per_cfg_cv["opening_time_ref"]["summary"][m]
            sb = per_cfg_cv["config_d_full_strict"]["summary"][m]
            e = build_cv_paired_entry(
                fold_hits["opening_time_ref"][m], fold_hits["config_d_full_strict"][m],
                fold_rr["opening_time_ref"][m], fold_rr["config_d_full_strict"][m],
            )
            e["ref_top1_mean"] = sa["top1_mean"]
            e["new_top1_mean"] = sb["top1_mean"]
            e["delta_top1_pp"] = round(sb["top1_mean"] - sa["top1_mean"], 2)
            e["ref_mrr_mean"] = sa["mrr_mean"]
            e["new_mrr_mean"] = sb["mrr_mean"]
            e["delta_mrr"] = round(sb["mrr_mean"] - sa["mrr_mean"], 4)
            cv_cross_entries[m] = e
        cv_cross_fam = annotate_significance_labels(
            apply_holm_to_family_entries(f"{key}_clean_slate_cv__config_d_minus_openref__core11", cv_cross_entries, is_cv=True)
        )

        tr_ss_sec = (res_d.get("transformer_meta") or {}).get("elapsed_seconds")
        cv_out = {
            "status": "completed",
            "n_folds": n_folds,
            "test_per_fold": test_per_fold,
            "total_pooled_queries": n_pool,
            "transformer_5fold_cv_status": (
                "completed_all_5_folds_fresh_zero_cache"
                if train_transformer_cv
                else "deferred_cpu_only_budget"
            ),
            "transformer_5fold_cv_estimated_hours_cpu": (
                round(sum(m["elapsed_seconds"] for m in fold_tr_metas) / 3600.0, 2)
                if fold_tr_metas
                else (round(2.85 * float(tr_ss_sec) / 3600.0, 2) if tr_ss_sec else None)
            ),
            "transformer_5fold_cv_fold_checkpoints": fold_tr_metas,
            "configs": per_cfg_cv,
            "config_d_minus_opening_time_ref": {
                "delta_stage1_recall_mean_pp": round(
                    per_cfg_cv["config_d_full_strict"]["summary"]["Stage-1 Recall@20"]["recall_mean"]
                    - per_cfg_cv["opening_time_ref"]["summary"]["Stage-1 Recall@20"]["recall_mean"],
                    2,
                ),
                "statistical_family": cv_cross_fam,
            },
            "per_fold_change_accounting": per_fold_acc,
        }

    return {
        "dataset_key": key,
        "dataset_name": ds_name,
        "comparison_type": "clean_slate_opening_product_cohort_unpaired_vs_final_product_config_c",
        "config_d_basis": (
            "strict_joint_res_status + strict_as_of_query_assigned_to + same_ts_asgn_fixed_excluded "
            "+ earlier_fixed_same_ts_blocked + exact_fixed_fixtime_B + opening_comp_prod_sev_summary "
            "+ clean_slate_opening_product_cohort + strictly_valid_pre_fixed_resolver_labels"
        ),
        "cohort_split_metadata": {
            "n_all_bugs": len(all_open),
            "n_train_bugs": len(tr_open),
            "n_test_bugs": len(te_open),
            "n_unique_train_devs": len(tr_devs),
            "all_hash": strict_sp["all_hash"],
            "train_hash": strict_sp["data_hash"],
            "test_hash": strict_sp["test_hash"],
            "pct_test_bugs_strict_pre_fixed_valid": 100.0,
        },
        "single_split_test": {
            "opening_time_ref": _strip_heavy_fields(res_ref, sig_ref),
            "config_d_full_strict": {
                **_strip_heavy_fields(res_d, sig_d),
                "absolute_bootstrap_95_cis": abs_ci_d,
            },
            "config_d_minus_opening_time_ref_paired": paired_d_minus_ref,
            "multiseed_distilroberta_sensitivity": multiseed_out,
        },
        "temporal_cv_5fold": cv_out,
    }


# ---------------------------------------------------------------------------
# Track 4: Eclipse IDE Separate Proxy-Only Track
# ---------------------------------------------------------------------------

def run_track4_eclipse_proxy(
    sbert_model,
    proto_vecs: np.ndarray,
    msr_dir: Path,
    *,
    run_cv: bool,
    train_transformer_ss: bool,
) -> dict[str, Any]:
    """Fresh clean-HEAD evaluation of Eclipse IDE strictly as a proxy-only track."""
    sp = load_canonical_split("eclipse")
    ds_name = sp["name"]
    all_bugs = sp["all_bugs"]
    tr_bugs = sp["train_bugs"]
    te_bugs = sp["test_bugs"]
    resolutions = sp["resolutions"]
    id_to_name = sp["id_to_name"]
    tr_devs = sp["train_devs"]

    print(f"\n{'='*86}\n  TRACK 4 (ECLIPSE IDE PROXY-ONLY): {ds_name} (n_all={len(all_bugs):,}, n_train={len(tr_bugs):,}, n_test={len(te_bugs)})\n{'='*86}", flush=True)

    tr_dn, te_dn = _canonical_encode_split(sbert_model, tr_bugs, te_bugs)
    vec = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
    tr_sp = vec.fit_transform([b.description for b in tr_bugs])
    te_sp = vec.transform([b.description for b in te_bugs])

    corpus = FullTemporalCorpusIndex(
        tr_bugs, tr_devs, resolutions, tr_dn, tr_sp, vec, proto_vecs,
        asgn_schedule=None, ft_schedule=build_csv_fix_time_schedule("eclipse", tr_bugs),
    )
    sched_b = build_eclipse_conservative_schedule(tr_bugs)
    res_b = evaluate_configuration(
        corpus, sched_b, te_bugs, te_dn, te_sp, resolutions,
        include_ir_baselines=True, train_transformer=train_transformer_ss,
        transformer_epochs=5, transformer_bs=64,
    )
    sig_b = annotate_nested_significance(compute_within_config_single_split_sig(res_b["raw_models"], "eclipse_proxy_b"))
    abs_ci_b = {
        m: bootstrap_absolute_top1_and_mrr_ci(res_b["raw_models"][m]["rr_list"])
        for m in res_b["raw_models"]
    }

    cv_out: dict[str, Any] = {"status": "skipped_by_flag"}
    if run_cv:
        n_all = len(all_bugs)
        n_folds = 5
        fold_size = n_all // n_folds
        test_per_fold = min(500, max(100, fold_size // 4))
        n_pool = n_folds * test_per_fold
        fh = {m: [] for m in CORE_CV_MODELS}
        frr = {m: [] for m in CORE_CV_MODELS}
        fmet = {m: [] for m in CORE_CV_MODELS}
        frec = []
        fch = {m: [] for m in CORE_CV_MODELS}
        fcr = {m: [] for m in CORE_CV_MODELS}
        for f_idx in range(n_folds):
            te_end = (f_idx + 1) * fold_size
            tr_end = te_end - test_per_fold
            ftr = all_bugs[:tr_end]
            fte = all_bugs[tr_end:te_end]
            fdevs = build_developers_for_subset(ftr, resolutions, id_to_name)
            tdn, edn = _canonical_encode_split(sbert_model, ftr, fte)
            vf = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
            tsp = vf.fit_transform([b.description for b in ftr])
            esp = vf.transform([b.description for b in fte])
            cf = FullTemporalCorpusIndex(ftr, fdevs, resolutions, tdn, tsp, vf, proto_vecs, asgn_schedule=None, ft_schedule=build_csv_fix_time_schedule("eclipse", ftr))
            rf = evaluate_configuration(cf, build_eclipse_conservative_schedule(ftr), fte, edn, esp, resolutions, include_ir_baselines=False, train_transformer=False)
            frec.append({"fold": f_idx + 1, **rf["stage1_recall"]})
            for m in CORE_CV_MODELS:
                fh[m].append(rf["raw_models"][m]["top1_hits"])
                frr[m].append(rf["raw_models"][m]["rr_list"])
                fmet[m].append(rf["models_summary"][m])
                for qi, tb in enumerate(fte):
                    if int(resolutions[tb.id]) in rf["cand_pools_hybrid"][qi]:
                        fch[m].append(rf["raw_models"][m]["top1_hits"][qi])
                        fcr[m].append(rf["raw_models"][m]["rr_list"][qi])

        summ = {
            "Stage-1 Recall@20": {
                "recall_mean": round(float(np.mean([r["recall_pct"] for r in frec])), 2),
                "recall_std": round(float(np.std([r["recall_pct"] for r in frec], ddof=0)), 2),
                "per_fold": frec,
            }
        }
        cond_p = {}
        for m in CORE_CV_MODELS:
            fm = fmet[m]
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
            nc = len(fch[m])
            ct1 = round(100.0 * float(np.mean(fch[m])), 2) if nc else 0.0
            cond_p[m] = {
                "n_captured": nc, "n_total": n_pool,
                "stage1_recall_pct": round(100.0 * nc / n_pool, 2),
                "cond_top1": ct1, "cond_top1_miss_rate": round(100.0 - ct1, 2),
                "cond_mrr": round(float(np.mean(fcr[m])), 4) if nc else 0.0,
            }
        w_entries = {
            m: build_cv_paired_entry(fh[m], fh["Hybrid SPW + LTR (Proposed)"], frr[m], frr["Hybrid SPW + LTR (Proposed)"])
            for m in CORE_CV_MODELS if m != "Hybrid SPW + LTR (Proposed)"
        }
        r_entries = {
            ref: build_cv_paired_entry(fh[ref], fh["Hybrid SPW + LTR + Recency"], frr[ref], frr["Hybrid SPW + LTR + Recency"])
            for ref in ("Hybrid SPW + LTR (Proposed)", "Alkhazi et al. (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [Hybrid Pool]")
        }
        cv_out = {
            "status": "completed",
            "n_folds": n_folds,
            "test_per_fold": test_per_fold,
            "total_pooled_queries": n_pool,
            "summary": summ,
            "conditional_stage2_pooled": cond_p,
            "within_config_significance": {
                "ltr_vs_core10_baselines": annotate_significance_labels(
                    apply_holm_to_family_entries("eclipse_proxy_cv__within_ltr_vs_core10", w_entries, is_cv=True)
                ),
                "recency_vs_refs3": annotate_significance_labels(
                    apply_holm_to_family_entries("eclipse_proxy_cv__within_recency_vs_refs3", r_entries, is_cv=True)
                ),
            },
        }

    return {
        "dataset_key": "eclipse",
        "dataset_name": ds_name,
        "track_classification": "conservative_csv_changed_proxy_only",
        "config_d_status": "not_applicable_proxy_only_msr_eclipse_missing_test_split",
        "eclipse_msr_coverage_verification": verify_eclipse_msr_coverage(msr_dir),
        "single_split_test": {
            "config_b_conservative_csv_changed_proxy": {
                **_strip_heavy_fields(res_b, sig_b),
                "absolute_bootstrap_95_cis": abs_ci_b,
            }
        },
        "temporal_cv_5fold": cv_out,
    }


# ---------------------------------------------------------------------------
# Full Provenance & Main CLI Entry Point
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
    for rel_extra in (
        "results/canonical_results.json",
        "experiments/temporal_eligibility_counterfactual/config_c_counterfactual_results.json",
    ):
        p = REPO_ROOT / rel_extra
        if p.exists():
            dep_hashes[rel_extra] = {"size_bytes": p.stat().st_size, "sha256": sha256_file(p)}
    for fn, info in msr_cache.input_hashes.items():
        dep_hashes[f"msr_raw_{fn}"] = info

    versions = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / 1e9, 2),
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
            "primary_seed": GLOBAL_SEED,
            "multiseed_sensitivity_seeds": [42, 43, 44],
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


def _write_privacy_checked_json(path: Path, obj: dict[str, Any]) -> dict[str, Any]:
    txt = json.dumps(obj, indent=2)
    leaks = check_privacy_clean(txt)
    if leaks:
        raise RuntimeError(f"Privacy leak detected in {path.name}: {leaks}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(txt, encoding="utf-8")
    return {"size_bytes": path.stat().st_size, "sha256": sha256_file(path)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Full Config D Scientific Validation Suite (Access-2026-58588)")
    ap.add_argument("--msr-dir", type=Path, required=True, help="Local raw MSR 2013 Mozilla directory (required; fails closed).")
    ap.add_argument("--datasets", type=str, default="thunderbird,firefox,core,eclipse", help="Datasets to run.")
    ap.add_argument("--transformer-mode", choices=["full", "thunderbird_only", "none"], default="full")
    ap.add_argument("--multiseed-datasets", type=str, default="thunderbird,firefox", help="Datasets for 3-seed DistilRoBERTa sensitivity.")
    ap.add_argument("--transformer-cv-datasets", type=str, default="thunderbird", help="Datasets for 5-fold CV DistilRoBERTa.")
    ap.add_argument("--paired-transformer-datasets", type=str, default="thunderbird", help="Datasets for paired Config C vs C_no_samesec DistilRoBERTa.")
    ap.add_argument("--skip-cv", action="store_true", help="Skip 5-fold CV (smoke mode).")
    ap.add_argument("--require-clean-git", action="store_true", help="Fail closed if git working tree is dirty.")
    ap.add_argument("--also-run-audits", action="store_true", help="Generate all 3 companion audit JSONs and embed their SHA-256 hashes.")
    ap.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "experiments/temporal_eligibility_counterfactual/config_d_counterfactual_results.json",
    )
    args = ap.parse_args()

    t_start = time.time()
    msr_cache = ExtendedMSRCache(args.msr_dir)
    prov = collect_full_provenance(msr_cache)
    if args.require_clean_git and prov["git"]["working_tree_dirty"]:
        raise RuntimeError(
            f"--require-clean-git set, but working tree is dirty ({prov['git']['dirty_file_count']} files). "
            "Commit implementation cleanly before executing Config D experiments."
        )

    sbert_model = load_offline_sentence_transformer("all-MiniLM-L6-v2")
    proto_vecs = sbert_model.encode(PROTOTYPE_SENTENCES, show_progress_bar=False)

    out_dir = args.output_json.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    companion_hashes: dict[str, Any] = {}

    # 1. Companion Audit 1: Same-Second Assignment/FIXED Inventory
    same_sec_inv = run_same_second_inventory_audit(args.msr_dir, msr_cache=msr_cache)
    same_sec_inv["metadata"].update(prov["git"])
    if args.also_run_audits:
        p1 = out_dir / "same_second_assignment_fixed_inventory.json"
        companion_hashes[p1.name] = _write_privacy_checked_json(p1, same_sec_inv)
        print(f"[OK] Wrote {p1.name} (sha256={companion_hashes[p1.name]['sha256'][:16]})", flush=True)

    # 2. Companion Audit 2: Opening-Time Product Cohort Reconstruction & Audit
    opening_splits, cohort_audit = run_opening_product_cohort_audit(args.msr_dir, msr_cache=msr_cache)
    cohort_audit["metadata"].update(prov["git"])
    if args.also_run_audits:
        p2 = out_dir / "opening_product_cohort_audit.json"
        companion_hashes[p2.name] = _write_privacy_checked_json(p2, cohort_audit)
        print(f"[OK] Wrote {p2.name} (sha256={companion_hashes[p2.name]['sha256'][:16]})", flush=True)

    # Load committed Config C JSON solely for read-only reproduction parity verification
    cc_path = REPO_ROOT / "experiments/temporal_eligibility_counterfactual/config_c_counterfactual_results.json"
    config_c_ref = json.loads(cc_path.read_text(encoding="utf-8")) if cc_path.exists() else None

    ds_keys = [k.strip() for k in args.datasets.split(",") if k.strip()]
    ms_set = {k.strip() for k in args.multiseed_datasets.split(",") if k.strip()}
    tr_cv_set = {k.strip() for k in args.transformer_cv_datasets.split(",") if k.strip()}
    paired_tr_set = {k.strip() for k in args.paired_transformer_datasets.split(",") if k.strip()}

    track1_paired: dict[str, Any] = {}
    track2_test_labels: dict[str, Any] = {}
    track3_config_d: dict[str, Any] = {}
    track4_eclipse: dict[str, Any] | None = None

    for key in ds_keys:
        if key == "eclipse":
            tr_ss = (args.transformer_mode == "full")
            track4_eclipse = run_track4_eclipse_proxy(
                sbert_model, proto_vecs, args.msr_dir,
                run_cv=not args.skip_cv, train_transformer_ss=tr_ss,
            )
            continue

        # Track 1 & Track 2 (Paired Final-Product Cohort)
        tr_paired = (args.transformer_mode == "full" and key in paired_tr_set) or (
            args.transformer_mode == "thunderbird_only" and key == "thunderbird" and key in paired_tr_set
        )
        t1_res, t2_res = run_track1_paired_samesec_sensitivity(
            key, sbert_model, proto_vecs, msr_cache,
            run_cv=not args.skip_cv,
            train_transformer_paired=tr_paired,
            config_c_ref=config_c_ref,
        )
        track1_paired[t1_res["dataset_name"]] = t1_res
        track2_test_labels[t2_res["dataset_name"]] = t2_res

        # Track 3 (Clean-Slate Opening-Product Cohort & Combined Config D)
        if args.transformer_mode == "full":
            tr_ss_d = True
            ms_seeds = [42, 43, 44] if key in ms_set else None
            tr_cv_d = (key in tr_cv_set)
        elif args.transformer_mode == "thunderbird_only":
            tr_ss_d = (key == "thunderbird")
            ms_seeds = [42, 43, 44] if (key == "thunderbird" and key in ms_set) else None
            tr_cv_d = (key == "thunderbird" and key in tr_cv_set)
        else:
            tr_ss_d = False
            ms_seeds = None
            tr_cv_d = False

        t3_res = run_track3_config_d_clean_slate(
            key, opening_splits[key]["config_d_strict_split"],
            sbert_model, proto_vecs, msr_cache,
            run_cv=not args.skip_cv,
            train_transformer_ss=tr_ss_d,
            multiseed_list=ms_seeds,
            train_transformer_cv=tr_cv_d,
        )
        track3_config_d[t3_res["dataset_name"]] = t3_res

    # 3. Companion Audit 3: Test-Label Attribution Sensitivity JSON
    if args.also_run_audits:
        t2_obj = {
            "metadata": {
                "script": "experiments/temporal_eligibility_counterfactual/run_config_d_counterfactual.py",
                "version": RUNNER_VERSION,
                "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "msr_archive_label": REDACTED_MSR_LABEL,
                "seed": GLOBAL_SEED,
                **prov["git"],
            },
            "policy_definitions": {
                "policy_a_all_200_final_csv": "Existing final CSV ground-truth attribution on all 200 canonical test bugs.",
                "policy_b_exclude_post_fixed_placeholder": "Exclude test bugs assigned to placeholder at FIXED (Core #821283, Thunderbird #799504).",
                "policy_c_strict_pre_fixed_human_only": "Strictly valid test-label policy evaluating ONLY bugs with unambiguous human assignment established strictly < t_last_fixed.",
            },
            "datasets": track2_test_labels,
        }
        p3 = out_dir / "test_label_attribution_sensitivity.json"
        companion_hashes[p3.name] = _write_privacy_checked_json(p3, t2_obj)
        print(f"[OK] Wrote {p3.name} (sha256={companion_hashes[p3.name]['sha256'][:16]})", flush=True)

    final_obj = {
        "metadata": {
            "script": "experiments/temporal_eligibility_counterfactual/run_config_d_counterfactual.py",
            "script_version": RUNNER_VERSION,
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "seed": GLOBAL_SEED,
            "msr_archive_label": REDACTED_MSR_LABEL,
            "reused_stale_checkpoints": False,
            "transformer_mode": args.transformer_mode,
            "multiseed_datasets": sorted(ms_set),
            "transformer_cv_datasets": sorted(tr_cv_set),
            "paired_transformer_datasets": sorted(paired_tr_set),
            "run_5fold_cv": not args.skip_cv,
            "total_elapsed_seconds": round(time.time() - t_start, 2),
            **prov["git"],
        },
        "environment_versions": prov["environment_versions"],
        "model_configs": prov["model_configs"],
        "model_configs_sha256": prov["model_configs_sha256"],
        "input_and_dependency_hashes": prov["input_and_dependency_hashes"],
        "companion_audit_output_hashes": companion_hashes,
        "pre_registered_statistical_families": {
            "track1_paired_samesec_single_split_core": "13 non-Transformer models (Holm-Bonferroni + McNemar + L=10/L=20 block-bootstrap)",
            "track1_paired_samesec_single_split_neural": "2 DistilRoBERTa models (Full/Cand) where run",
            "track1_paired_samesec_5fold_cv_core": "11 core CV models (Holm-Bonferroni + L=10/L=20 block-bootstrap)",
            "track2_policy_c_paired_core": "13 non-Transformer models on strict Policy C subset",
            "track2_policy_c_within_ltr_vs_baselines": "12 core baselines vs Proposed LTR on strict Policy C subset",
            "track3_config_d_single_split_within_ltr": "14 baselines (12 core + 2 DistilRoBERTa) vs Proposed LTR",
            "track3_config_d_single_split_within_recency": "3 reference models (Proposed LTR, Alkhazi TF-IDF, Alkhazi Hybrid) vs +Recency",
            "track3_config_d_single_split_vs_openref": "13 non-Transformer models (paired same clean-slate cohort)",
            "track3_config_d_5fold_cv_within_ltr_core": "10 core CV baselines vs Proposed LTR",
            "track3_config_d_5fold_cv_within_ltr_neural": "2 DistilRoBERTa CV models (Thunderbird)",
            "track3_config_d_5fold_cv_within_recency": "3 reference models vs +Recency",
            "track3_config_d_5fold_cv_vs_openref": "11 core CV models (paired same clean-slate cohort)",
            "track4_eclipse_proxy": "Separated proxy-only track (Config B conservative_csv_changed_proxy)",
        },
        "track1_paired_final_product_samesec_sensitivity": track1_paired,
        "track2_test_label_attribution_sensitivity": track2_test_labels,
        "track3_clean_slate_opening_product_config_d": track3_config_d,
        "track4_eclipse_proxy_only": track4_eclipse,
    }

    main_info = _write_privacy_checked_json(args.output_json, final_obj)
    print(
        f"\n[OK] Wrote {args.output_json} (size={main_info['size_bytes']:,} B, "
        f"sha256={main_info['sha256']}, elapsed={time.time()-t_start:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
