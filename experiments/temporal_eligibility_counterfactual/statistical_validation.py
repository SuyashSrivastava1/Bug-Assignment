"""
experiments/temporal_eligibility_counterfactual/statistical_validation.py

Rigorous statistical validation utilities for Access-2026-58588 counterfactual
comparisons (Requirement #5):
  - Explicit test families with Holm-Bonferroni step-down family-wise correction.
  - Clear separation between raw (`p_raw`) and Holm-adjusted (`p_holm`) p-values
    and corresponding boolean significance flags.
  - Standard paired bootstrap (`n_resamples=10,000`, `seed=42`) & exact McNemar's test.
  - Temporal block-bootstrap sensitivity analysis (contiguous chronological blocks of
    size `L=10` and `L=20`) for both single-split (`N=200`) and 5-fold expanding-window
    temporal CV (fold-internal contiguous blocks preserving chronological dependence).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.dataset_utils import (
    apply_holm_bonferroni,
    fold_stratified_paired_bootstrap_top1_and_mrr,
    mcnemar_test,
    paired_bootstrap_top1_and_mrr,
)

GLOBAL_SEED = 42


def _compute_two_tailed_bootstrap_p(diffs: np.ndarray, obs: float) -> float:
    """Exact two-tailed bootstrap p-value consistent with dataset_utils.py."""
    if obs > 0:
        p_one = float(np.mean(diffs <= 0.0))
    elif obs < 0:
        p_one = float(np.mean(diffs >= 0.0))
    else:
        p_one = 1.0
    return float(min(1.0, 2.0 * p_one))


def temporal_block_bootstrap_single_split(
    hits_a: list[int],
    hits_b: list[int],
    rr_a: list[float],
    rr_b: list[float],
    *,
    block_size: int = 10,
    n_resamples: int = 10_000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """
    Contiguous non-overlapping temporal block bootstrap for chronologically ordered
    single-split queries (computes `B - A`). Accounts for serial autocorrelation
    and release-cycle developer bursts across adjacent bugs.
    """
    n = len(hits_a)
    if n == 0 or block_size <= 0:
        raise ValueError("Empty series or non-positive block_size")

    d_t1 = (np.asarray(hits_b, dtype=np.float64) - np.asarray(hits_a, dtype=np.float64)) * 100.0
    d_mrr = np.asarray(rr_b, dtype=np.float64) - np.asarray(rr_a, dtype=np.float64)

    obs_t1 = float(np.mean(d_t1))
    obs_mrr = float(np.mean(d_mrr))

    # Partition chronologically into contiguous non-overlapping blocks
    blocks_t1: list[np.ndarray] = []
    blocks_mrr: list[np.ndarray] = []
    block_lens: list[int] = []
    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        blocks_t1.append(d_t1[start:end])
        blocks_mrr.append(d_mrr[start:end])
        block_lens.append(end - start)

    n_blocks = len(blocks_t1)
    # Fast exact vectorized resampling using pre-summed block totals and lengths
    blk_sum_t1 = np.array([float(b.sum()) for b in blocks_t1], dtype=np.float64)
    blk_sum_mrr = np.array([float(b.sum()) for b in blocks_mrr], dtype=np.float64)
    blk_len = np.array(block_lens, dtype=np.float64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blocks, size=(n_resamples, n_blocks))
    denom = blk_len[idx].sum(axis=1)
    boot_t1 = blk_sum_t1[idx].sum(axis=1) / denom
    boot_mrr = blk_sum_mrr[idx].sum(axis=1) / denom

    p_t1 = _compute_two_tailed_bootstrap_p(boot_t1, obs_t1)
    p_mrr = _compute_two_tailed_bootstrap_p(boot_mrr, obs_mrr)

    return {
        "method": "contiguous_temporal_block_bootstrap",
        "n_bugs": n,
        "block_size": int(block_size),
        "n_blocks": n_blocks,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "delta_top1_pp": {
            "observed_diff": round(obs_t1, 2),
            "ci_95_low": round(float(np.percentile(boot_t1, 2.5)), 2),
            "ci_95_high": round(float(np.percentile(boot_t1, 97.5)), 2),
            "p_raw_two_tailed": round(p_t1, 4),
            "significant_raw_at_0.05": bool(p_t1 < 0.05),
        },
        "delta_mrr": {
            "observed_diff": round(obs_mrr, 4),
            "ci_95_low": round(float(np.percentile(boot_mrr, 2.5)), 4),
            "ci_95_high": round(float(np.percentile(boot_mrr, 97.5)), 4),
            "p_raw_two_tailed": round(p_mrr, 4),
            "significant_raw_at_0.05": bool(p_mrr < 0.05),
        },
    }


def temporal_block_bootstrap_cv(
    fold_hits_a: list[list[int]],
    fold_hits_b: list[list[int]],
    fold_rr_a: list[list[float]],
    fold_rr_b: list[list[float]],
    *,
    block_size: int = 10,
    n_resamples: int = 10_000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """
    Fold-stratified contiguous temporal block bootstrap for 5-fold expanding-window
    temporal CV (computes `B - A`). Within each chronological fold independently,
    queries are grouped into contiguous blocks of size `block_size` and resampled
    with replacement, then pooled across all folds.
    """
    n_folds = len(fold_hits_a)
    if n_folds == 0 or block_size <= 0:
        raise ValueError("Empty fold lists or non-positive block_size")

    rng = np.random.default_rng(seed)
    all_dt1 = []
    all_dmrr = []
    total_boot_num_t1 = np.zeros(n_resamples, dtype=np.float64)
    total_boot_num_mrr = np.zeros(n_resamples, dtype=np.float64)
    total_boot_denom = np.zeros(n_resamples, dtype=np.float64)
    blocks_per_fold: list[int] = []

    for f in range(n_folds):
        ha = np.asarray(fold_hits_a[f], dtype=np.float64)
        hb = np.asarray(fold_hits_b[f], dtype=np.float64)
        ra = np.asarray(fold_rr_a[f], dtype=np.float64)
        rb = np.asarray(fold_rr_b[f], dtype=np.float64)
        dt1 = (hb - ha) * 100.0
        dmrr = rb - ra
        all_dt1.append(dt1)
        all_dmrr.append(dmrr)

        nf = len(dt1)
        b_t1, b_mrr, b_len = [], [], []
        for start in range(0, nf, block_size):
            end = min(nf, start + block_size)
            b_t1.append(float(dt1[start:end].sum()))
            b_mrr.append(float(dmrr[start:end].sum()))
            b_len.append(float(end - start))
        nb = len(b_t1)
        blocks_per_fold.append(nb)

        arr_t1 = np.array(b_t1, dtype=np.float64)
        arr_mrr = np.array(b_mrr, dtype=np.float64)
        arr_len = np.array(b_len, dtype=np.float64)
        idx = rng.integers(0, nb, size=(n_resamples, nb))
        total_boot_num_t1 += arr_t1[idx].sum(axis=1)
        total_boot_num_mrr += arr_mrr[idx].sum(axis=1)
        total_boot_denom += arr_len[idx].sum(axis=1)

    pooled_dt1 = np.concatenate(all_dt1)
    pooled_dmrr = np.concatenate(all_dmrr)
    obs_t1 = float(np.mean(pooled_dt1))
    obs_mrr = float(np.mean(pooled_dmrr))

    boot_t1 = total_boot_num_t1 / total_boot_denom
    boot_mrr = total_boot_num_mrr / total_boot_denom
    p_t1 = _compute_two_tailed_bootstrap_p(boot_t1, obs_t1)
    p_mrr = _compute_two_tailed_bootstrap_p(boot_mrr, obs_mrr)

    return {
        "method": "fold_stratified_contiguous_temporal_block_bootstrap",
        "n_bugs": int(len(pooled_dt1)),
        "n_folds": n_folds,
        "block_size": int(block_size),
        "blocks_per_fold": blocks_per_fold,
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "delta_top1_pp": {
            "observed_diff": round(obs_t1, 2),
            "ci_95_low": round(float(np.percentile(boot_t1, 2.5)), 2),
            "ci_95_high": round(float(np.percentile(boot_t1, 97.5)), 2),
            "p_raw_two_tailed": round(p_t1, 4),
            "significant_raw_at_0.05": bool(p_t1 < 0.05),
        },
        "delta_mrr": {
            "observed_diff": round(obs_mrr, 4),
            "ci_95_low": round(float(np.percentile(boot_mrr, 2.5)), 4),
            "ci_95_high": round(float(np.percentile(boot_mrr, 97.5)), 4),
            "p_raw_two_tailed": round(p_mrr, 4),
            "significant_raw_at_0.05": bool(p_mrr < 0.05),
        },
    }


def apply_holm_to_family_entries(
    family_name: str,
    entries: dict[str, dict[str, Any]],
    *,
    is_cv: bool = False,
) -> dict[str, Any]:
    """
    Apply Holm-Bonferroni step-down correction across all members of an explicitly
    defined statistical test family, preserving BOTH raw (`p_raw_two_tailed`) and
    adjusted (`p_holm_two_tailed`) p-values for:
      - Standard iid / fold-stratified paired bootstrap (Top-1 and MRR),
      - Temporal block-bootstrap L=10 (Top-1 and MRR),
      - Temporal block-bootstrap L=20 (Top-1 and MRR),
      - Exact McNemar's test (single-split only).
    """
    keys = sorted(entries.keys())
    if not keys:
        return {"family_name": family_name, "family_size": 0, "member_keys": [], "comparisons": {}}

    def _holm_annotate(sub_getter, metric_key: str) -> None:
        raw_p = {}
        for k in keys:
            blk = sub_getter(entries[k])[metric_key]
            p_raw = float(blk.get("p_raw_two_tailed", blk.get("p_value_two_tailed", 1.0)))
            blk["p_raw_two_tailed"] = round(p_raw, 4)
            blk["significant_raw_at_0.05"] = bool(p_raw < 0.05)
            raw_p[k] = p_raw
        adj = apply_holm_bonferroni(raw_p)
        for k in keys:
            blk = sub_getter(entries[k])[metric_key]
            blk["p_holm_two_tailed"] = round(float(adj[k]), 4)
            blk["significant_holm_at_0.05"] = bool(adj[k] < 0.05)

    # 1. Primary paired bootstrap (iid single-split or fold-stratified CV)
    _holm_annotate(lambda e: e["paired_bootstrap"], "delta_top1_pp")
    _holm_annotate(lambda e: e["paired_bootstrap"], "delta_mrr")

    # 2. Temporal block bootstrap L=10 and L=20
    for blk_key in ("block_bootstrap_L10", "block_bootstrap_L20"):
        if all(blk_key in entries[k] for k in keys):
            _holm_annotate(lambda e, bk=blk_key: e[bk], "delta_top1_pp")
            _holm_annotate(lambda e, bk=blk_key: e[bk], "delta_mrr")

    # 3. Exact McNemar's test (single-split)
    if not is_cv and all("mcnemar" in entries[k] for k in keys):
        raw_mc = {k: float(entries[k]["mcnemar"]["p_value_exact"]) for k in keys}
        adj_mc = apply_holm_bonferroni(raw_mc)
        for k in keys:
            mc = entries[k]["mcnemar"]
            mc["p_raw_exact"] = round(raw_mc[k], 4)
            mc["significant_raw_at_0.05"] = bool(raw_mc[k] < 0.05)
            mc["p_holm_exact"] = round(float(adj_mc[k]), 4)
            mc["significant_holm_at_0.05"] = bool(adj_mc[k] < 0.05)

    return {
        "family_name": family_name,
        "correction_method": "Holm-Bonferroni step-down (FWER alpha=0.05)",
        "family_size": len(keys),
        "member_keys": keys,
        "comparisons": entries,
    }


def build_single_split_paired_entry(
    hits_a: list[int],
    hits_b: list[int],
    rr_a: list[float],
    rr_b: list[float],
    *,
    n_resamples: int = 10_000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Compute iid paired bootstrap + exact McNemar + temporal block-bootstraps (L=10, L=20) for B - A."""
    pb = paired_bootstrap_top1_and_mrr(hits_a, hits_b, rr_a, rr_b, n_resamples=n_resamples, seed=seed)
    mc = mcnemar_test(hits_a, hits_b)
    bb10 = temporal_block_bootstrap_single_split(hits_a, hits_b, rr_a, rr_b, block_size=10, n_resamples=n_resamples, seed=seed)
    bb20 = temporal_block_bootstrap_single_split(hits_a, hits_b, rr_a, rr_b, block_size=20, n_resamples=n_resamples, seed=seed)
    return {
        "paired_bootstrap": pb,
        "mcnemar": mc,
        "block_bootstrap_L10": bb10,
        "block_bootstrap_L20": bb20,
    }


def build_cv_paired_entry(
    fold_hits_a: list[list[int]],
    fold_hits_b: list[list[int]],
    fold_rr_a: list[list[float]],
    fold_rr_b: list[list[float]],
    *,
    n_resamples: int = 10_000,
    seed: int = GLOBAL_SEED,
) -> dict[str, Any]:
    """Compute fold-stratified iid bootstrap + fold-internal temporal block-bootstraps (L=10, L=20) for B - A."""
    pb = fold_stratified_paired_bootstrap_top1_and_mrr(
        fold_hits_a, fold_hits_b, fold_rr_a, fold_rr_b, n_resamples=n_resamples, seed=seed
    )
    bb10 = temporal_block_bootstrap_cv(
        fold_hits_a, fold_hits_b, fold_rr_a, fold_rr_b, block_size=10, n_resamples=n_resamples, seed=seed
    )
    bb20 = temporal_block_bootstrap_cv(
        fold_hits_a, fold_hits_b, fold_rr_a, fold_rr_b, block_size=20, n_resamples=n_resamples, seed=seed
    )
    return {
        "paired_bootstrap": pb,
        "block_bootstrap_L10": bb10,
        "block_bootstrap_L20": bb20,
    }
