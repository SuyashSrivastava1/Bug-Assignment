"""
src/evaluation/dataset_utils.py

Canonical dataset loading, chronological splitting, zero-leakage developer pool
construction, ranking metrics, and paired bootstrap significance testing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import numpy as np

from src.loaders.csv_loader import load as csv_load
from src.loaders.base import build_developers, build_developers_for_subset
from src.evaluation.temporal_eligibility import (
    TRACK_CONSERVATIVE_CSV_PROXY,
    TRACK_STRICT_EVENT_HISTORY,
    TemporalEligibilityContext,
    load_temporal_sidecar,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent

DATASETS = {
    "eclipse": {
        "name": "Eclipse IDE",
        "csv": "data/eclipse/final dataset for work ecllipse.csv",
        "temporal_sidecar": None,
        "track": TRACK_CONSERVATIVE_CSV_PROXY,
        "opening_time_fields_reconstructed": False,
        "test_size": 200,
        "val_size": 200,
    },
    "firefox": {
        "name": "Mozilla Firefox",
        "csv": "data/mozilla_firefox/mozilla_firefox.csv",
        "temporal_sidecar": "data/mozilla_firefox/temporal_events.json.gz",
        "track": TRACK_STRICT_EVENT_HISTORY,
        "opening_time_fields_reconstructed": True,
        "test_size": 200,
        "val_size": 200,
    },
    "core": {
        "name": "Mozilla Core",
        "csv": "data/mozilla_core/mozilla_core.csv",
        "temporal_sidecar": "data/mozilla_core/temporal_events.json.gz",
        "track": TRACK_STRICT_EVENT_HISTORY,
        "opening_time_fields_reconstructed": True,
        "test_size": 200,
        "val_size": 200,
    },
    "thunderbird": {
        "name": "Thunderbird",
        "csv": "data/thunderbird/thunderbird.csv",
        "temporal_sidecar": "data/thunderbird/temporal_events.json.gz",
        "track": TRACK_STRICT_EVENT_HISTORY,
        "opening_time_fields_reconstructed": True,
        "test_size": 200,
        "val_size": 200,
    },
}


def _hash_bug_ids(bugs: list) -> str:
    h = hashlib.sha256("\n".join(str(b.id) for b in bugs).encode("utf-8"))
    return h.hexdigest()[:12]


def _hash_split_content(bugs: list, resolutions: dict, track: str) -> str:
    """
    Content-and-policy hash over (bug_id, description, module, severity, product,
    created_at, label, track) so C-1/C-2 changes automatically invalidate any stale
    pre-correction checkpoints.
    """
    h = hashlib.sha256()
    h.update(f"c1_c2_v1|{track}|{len(bugs)}\n".encode("utf-8"))
    for b in bugs:
        lbl = resolutions.get(b.id, "")
        line = f"{b.id}\t{b.description}\t{b.module}\t{b.severity}\t{getattr(b, 'product', '')}\t{int(round(b.created_at))}\t{lbl}\n"
        h.update(line.encode("utf-8"))
    return h.hexdigest()[:12]


def load_canonical_split(
    key: str,
    test_size: int | None = None,
    val_size: int | None = None,
) -> dict:
    """
    Load a cleaned repository dataset and return strictly chronological splits,
    zero-leakage developer pools, and centralized C-1 TemporalEligibilityContext
    objects cleanly separated into Track 1 (Mozilla strict event-history) vs.
    Track 2 (Eclipse conservative CSV Changed proxy-only).
    """
    cfg = DATASETS[key]
    n_test = cfg["test_size"] if test_size is None else test_size
    n_val = cfg["val_size"] if val_size is None else val_size
    track = cfg["track"]

    csv_path = Path(cfg["csv"])
    if not csv_path.exists():
        csv_path = REPO_ROOT / cfg["csv"]
    bugs, dev_stats = csv_load(csv_path)
    all_devs, resolutions = build_developers(dev_stats)
    id_to_name = {d.id: d.name for d in all_devs}

    resolvable = [b for b in bugs if b.id in resolutions]
    resolvable.sort(key=lambda b: (getattr(b, "created_at", 0.0), str(b.id)))

    if len(resolvable) <= n_test + n_val:
        raise ValueError(f"Dataset {key} too small ({len(resolvable)}) for test={n_test}, val={n_val}")

    test_bugs = resolvable[-n_test:]
    train_bugs = resolvable[:-n_test]
    val_bugs = resolvable[-(n_test + n_val):-n_test]
    train_sub_bugs = resolvable[:-(n_test + n_val)]

    train_devs = build_developers_for_subset(train_bugs, resolutions, id_to_name)
    train_sub_devs = build_developers_for_subset(train_sub_bugs, resolutions, id_to_name)

    sidecar_meta: dict = {}
    if track == TRACK_STRICT_EVENT_HISTORY:
        sc_rel = cfg["temporal_sidecar"]
        sc_path = Path(sc_rel)
        if not sc_path.exists():
            sc_path = REPO_ROOT / sc_rel
        records, sidecar_meta = load_temporal_sidecar(sc_path)
        tctx_all = TemporalEligibilityContext.from_records(
            key, resolvable, resolutions, id_to_name, records
        )
        tctx_train = tctx_all.slice_for_bugs(train_bugs, resolutions, id_to_name)
        tctx_train_sub = tctx_all.slice_for_bugs(train_sub_bugs, resolutions, id_to_name)
    else:
        tctx_all = TemporalEligibilityContext.from_conservative_closure_proxy(
            key, resolvable, resolutions, id_to_name
        )
        tctx_train = tctx_all.slice_for_bugs(train_bugs, resolutions, id_to_name)
        tctx_train_sub = tctx_all.slice_for_bugs(train_sub_bugs, resolutions, id_to_name)

    return {
        "key": key,
        "name": cfg["name"],
        "csv": cfg["csv"],
        "track": track,
        "opening_time_fields_reconstructed": bool(cfg["opening_time_fields_reconstructed"]),
        "temporal_sidecar": cfg["temporal_sidecar"],
        "temporal_sidecar_meta": sidecar_meta,
        "all_bugs": resolvable,
        "train_bugs": train_bugs,
        "test_bugs": test_bugs,
        "val_bugs": val_bugs,
        "train_sub_bugs": train_sub_bugs,
        "resolutions": resolutions,
        "id_to_name": id_to_name,
        "train_devs": train_devs,
        "train_sub_devs": train_sub_devs,
        "all_devs": all_devs,
        "temporal_context_all": tctx_all,
        "temporal_context_train": tctx_train,
        "temporal_context_train_sub": tctx_train_sub,
        "data_hash": _hash_split_content(train_bugs, resolutions, track),
        "val_data_hash": _hash_split_content(train_sub_bugs, resolutions, track),
        "train_bug_ids_hash": _hash_bug_ids(train_bugs),
    }


def compute_ranking_metrics(
    rankings_per_bug: list[list[int]],
    test_bugs: list,
    resolutions: dict,
) -> dict:
    """Compute Top-1, Top-3, Top-5 (%), MRR, and per-bug reciprocal ranks."""
    top1 = top3 = top5 = 0
    rr_list: list[float] = []
    evaluated = len(test_bugs)

    for i, bug in enumerate(test_bugs):
        actual = resolutions[bug.id]
        ranked_ids = rankings_per_bug[i]
        pos = next((r for r, did in enumerate(ranked_ids, 1) if did == actual), None)
        if pos is not None:
            rr_list.append(1.0 / pos)
            if pos == 1:
                top1 += 1
            if pos <= 3:
                top3 += 1
            if pos <= 5:
                top5 += 1
        else:
            rr_list.append(0.0)

    mrr = float(np.mean(rr_list)) if rr_list else 0.0
    return {
        "top1": round(top1 / evaluated * 100, 2) if evaluated else 0.0,
        "top3": round(top3 / evaluated * 100, 2) if evaluated else 0.0,
        "top5": round(top5 / evaluated * 100, 2) if evaluated else 0.0,
        "mrr": round(mrr, 4),
        "evaluated": evaluated,
        "rr_list": rr_list,
    }


def finite_resampling_p(exceed: np.ndarray) -> float:
    """
    Monte Carlo p-value (b + 1) / (n + 1), where b of the n null resamples are at least
    as extreme as the observed statistic. Unlike b / n it can never be zero, so the
    smallest reportable raw p-value for n = 10,000 is 1/10,001 (about 0.0001).
    """
    return round((int(np.count_nonzero(exceed)) + 1) / (len(exceed) + 1), 6)


def paired_bootstrap_test(
    rr_a: list[float],
    rr_b: list[float],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """
    Paired bootstrap test comparing method B against baseline A on per-bug
    reciprocal ranks (diff = B - A).
    """
    rng = np.random.RandomState(seed)
    n = min(len(rr_a), len(rr_b))
    a = np.asarray(rr_a[:n], dtype=float)
    b = np.asarray(rr_b[:n], dtype=float)
    diffs = b - a
    obs_diff = float(diffs.mean())

    centred = diffs - obs_diff
    boot_means = np.empty(n_resamples, dtype=float)
    for idx in range(n_resamples):
        sample = rng.choice(centred, size=n, replace=True)
        boot_means[idx] = sample.mean()

    p_one_tailed = finite_resampling_p(boot_means >= obs_diff if obs_diff >= 0 else boot_means <= obs_diff)
    p_two_tailed = finite_resampling_p(np.abs(boot_means) >= abs(obs_diff))

    # 95% CI on observed difference
    obs_boot = np.empty(n_resamples, dtype=float)
    for idx in range(n_resamples):
        obs_boot[idx] = rng.choice(diffs, size=n, replace=True).mean()
    ci_low, ci_high = np.percentile(obs_boot, [2.5, 97.5])

    return {
        "observed_mrr_diff": round(obs_diff, 4),
        "ci_95_low": round(float(ci_low), 4),
        "ci_95_high": round(float(ci_high), 4),
        "p_value_one_tailed": p_one_tailed,
        "p_value_two_tailed": p_two_tailed,
        "significant_at_0.05": bool(p_two_tailed < 0.05),
        "n_bugs": n,
        "n_resamples": n_resamples,
    }


def paired_bootstrap_top1_and_mrr(
    top1_a: list[int],
    top1_b: list[int],
    rr_a: list[float],
    rr_b: list[float],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """
    Vectorized paired bootstrap test comparing method B against baseline A
    on both Top-1 accuracy (percentage points) and MRR (diff = B - A).
    """
    rng = np.random.RandomState(seed)
    n = min(len(top1_a), len(top1_b), len(rr_a), len(rr_b))
    t1_diff = (np.asarray(top1_b[:n], dtype=float) - np.asarray(top1_a[:n], dtype=float)) * 100.0
    rr_diff = np.asarray(rr_b[:n], dtype=float) - np.asarray(rr_a[:n], dtype=float)

    obs_t1 = float(t1_diff.mean())
    obs_rr = float(rr_diff.mean())

    t1_centred = t1_diff - obs_t1
    rr_centred = rr_diff - obs_rr

    boot_t1 = np.empty(n_resamples, dtype=float)
    boot_rr = np.empty(n_resamples, dtype=float)
    null_t1 = np.empty(n_resamples, dtype=float)
    null_rr = np.empty(n_resamples, dtype=float)

    chunk = 1000
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        idx = rng.randint(0, n, size=(m, n))
        boot_t1[start:start + m] = t1_diff[idx].mean(axis=1)
        boot_rr[start:start + m] = rr_diff[idx].mean(axis=1)
        null_t1[start:start + m] = t1_centred[idx].mean(axis=1)
        null_rr[start:start + m] = rr_centred[idx].mean(axis=1)

    def _summarize(obs: float, boot: np.ndarray, null: np.ndarray, decimals: int) -> dict:
        ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
        p_one = finite_resampling_p(null >= obs if obs >= 0 else null <= obs)
        p_two = finite_resampling_p(np.abs(null) >= abs(obs))
        return {
            "observed_diff": round(obs, decimals),
            "ci_95_low": round(float(ci_low), decimals),
            "ci_95_high": round(float(ci_high), decimals),
            "p_value_one_tailed": p_one,
            "p_value_two_tailed": p_two,
            "significant_at_0.05": bool(p_two < 0.05),
        }

    return {
        "n_bugs": n,
        "n_resamples": n_resamples,
        "delta_top1_pp": _summarize(obs_t1, boot_t1, null_t1, 2),
        "delta_mrr": _summarize(obs_rr, boot_rr, null_rr, 4),
    }


def mcnemar_test(top1_a: list[int], top1_b: list[int]) -> dict:
    """
    Exact McNemar's test comparing binary Top-1 correctness of method B vs baseline A.
    """
    from scipy.stats import binomtest

    n = min(len(top1_a), len(top1_b))
    a = np.asarray(top1_a[:n], dtype=int)
    b = np.asarray(top1_b[:n], dtype=int)

    n11 = int(np.sum((a == 1) & (b == 1)))
    n10 = int(np.sum((a == 0) & (b == 1)))  # B right, A wrong
    n01 = int(np.sum((a == 1) & (b == 0)))  # A right, B wrong
    n00 = int(np.sum((a == 0) & (b == 0)))

    discordant = n10 + n01
    if discordant == 0:
        p_exact = 1.0
        chi2_cc = 0.0
    else:
        p_exact = float(binomtest(min(n10, n01), discordant, 0.5, alternative="two-sided").pvalue)
        chi2_cc = float(((abs(n10 - n01) - 1.0) ** 2) / discordant) if abs(n10 - n01) >= 1 else 0.0

    return {
        "n_bugs": n,
        "n11_both_correct": n11,
        "n10_proposed_only": n10,
        "n01_baseline_only": n01,
        "n00_both_wrong": n00,
        "p_value_exact": round(p_exact, 4),
        "chi2_continuity_corrected": round(chi2_cc, 4),
        "significant_at_0.05": bool(p_exact < 0.05),
    }


def compute_conditional_ranking_metrics(
    rankings_per_bug: list[list[int]],
    cand_pools: list[list[int]],
    eval_bugs: list,
    resolutions: dict,
) -> dict:
    """
    Compute Stage-2 Conditional Ranking Metrics restricted strictly to queries
    where the true resolver is captured in the Stage-1 candidate pool (d* in C_i).
    """
    n_total = len(eval_bugs)
    captured_rankings: list[list[int]] = []
    captured_bugs: list = []

    for i, bug in enumerate(eval_bugs):
        actual = resolutions[bug.id]
        if actual in set(cand_pools[i]):
            captured_rankings.append(rankings_per_bug[i])
            captured_bugs.append(bug)

    n_captured = len(captured_bugs)
    stage1_recall_pct = round(n_captured / n_total * 100.0, 2) if n_total else 0.0
    if n_captured == 0:
        return {
            "n_captured": 0,
            "n_total": n_total,
            "stage1_recall_pct": stage1_recall_pct,
            "cond_top1": 0.0,
            "cond_top3": 0.0,
            "cond_top5": 0.0,
            "cond_mrr": 0.0,
            "cond_top1_miss_rate": 100.0,
        }

    m = compute_ranking_metrics(captured_rankings, captured_bugs, resolutions)
    return {
        "n_captured": n_captured,
        "n_total": n_total,
        "stage1_recall_pct": stage1_recall_pct,
        "cond_top1": m["top1"],
        "cond_top3": m["top3"],
        "cond_top5": m["top5"],
        "cond_mrr": m["mrr"],
        "cond_top1_miss_rate": round(100.0 - m["top1"], 2),
    }


def fold_stratified_paired_bootstrap_top1_and_mrr(
    fold_top1_a: list[list[int]],
    fold_top1_b: list[list[int]],
    fold_rr_a: list[list[float]],
    fold_rr_b: list[list[float]],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """
    Fold-stratified paired bootstrap test comparing method B against baseline A
    (diff = B - A). Resamples n_f queries with replacement strictly within each
    fold f before aggregating across all N = sum(n_f) queries.
    """
    rng = np.random.RandomState(seed)
    n_folds = len(fold_rr_a)
    fold_t1_diffs = []
    fold_rr_diffs = []
    total_n = 0

    for f in range(n_folds):
        nf = min(len(fold_top1_a[f]), len(fold_top1_b[f]), len(fold_rr_a[f]), len(fold_rr_b[f]))
        t1_d = (np.asarray(fold_top1_b[f][:nf], dtype=float) - np.asarray(fold_top1_a[f][:nf], dtype=float)) * 100.0
        rr_d = np.asarray(fold_rr_b[f][:nf], dtype=float) - np.asarray(fold_rr_a[f][:nf], dtype=float)
        fold_t1_diffs.append(t1_d)
        fold_rr_diffs.append(rr_d)
        total_n += nf

    all_t1 = np.concatenate(fold_t1_diffs)
    all_rr = np.concatenate(fold_rr_diffs)
    obs_t1 = float(all_t1.mean())
    obs_rr = float(all_rr.mean())

    t1_centred = [d - obs_t1 for d in fold_t1_diffs]
    rr_centred = [d - obs_rr for d in fold_rr_diffs]

    boot_t1 = np.empty(n_resamples, dtype=float)
    boot_rr = np.empty(n_resamples, dtype=float)
    null_t1 = np.empty(n_resamples, dtype=float)
    null_rr = np.empty(n_resamples, dtype=float)

    chunk = 1000
    for start in range(0, n_resamples, chunk):
        m = min(chunk, n_resamples - start)
        sum_bt1 = np.zeros(m, dtype=float)
        sum_brr = np.zeros(m, dtype=float)
        sum_nt1 = np.zeros(m, dtype=float)
        sum_nrr = np.zeros(m, dtype=float)
        for f in range(n_folds):
            nf = len(fold_t1_diffs[f])
            idx = rng.randint(0, nf, size=(m, nf))
            sum_bt1 += fold_t1_diffs[f][idx].sum(axis=1)
            sum_brr += fold_rr_diffs[f][idx].sum(axis=1)
            sum_nt1 += t1_centred[f][idx].sum(axis=1)
            sum_nrr += rr_centred[f][idx].sum(axis=1)
        boot_t1[start:start + m] = sum_bt1 / total_n
        boot_rr[start:start + m] = sum_brr / total_n
        null_t1[start:start + m] = sum_nt1 / total_n
        null_rr[start:start + m] = sum_nrr / total_n

    def _summarize(obs: float, boot: np.ndarray, null: np.ndarray, decimals: int) -> dict:
        ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
        p_one = finite_resampling_p(null >= obs if obs >= 0 else null <= obs)
        p_two = finite_resampling_p(np.abs(null) >= abs(obs))
        return {
            "observed_diff": round(obs, decimals),
            "ci_95_low": round(float(ci_low), decimals),
            "ci_95_high": round(float(ci_high), decimals),
            "p_value_one_tailed": p_one,
            "p_value_two_tailed": p_two,
            "significant_at_0.05": bool(p_two < 0.05),
        }

    return {
        "n_bugs": total_n,
        "n_folds": n_folds,
        "n_resamples": n_resamples,
        "delta_top1_pp": _summarize(obs_t1, boot_t1, null_t1, 2),
        "delta_mrr": _summarize(obs_rr, boot_rr, null_rr, 4),
    }


def apply_holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    """
    Step-down Holm-Bonferroni multiple-comparison adjustment.
    Returns {key: p_adj} rounded to 4 decimal places.
    """
    m = len(p_map)
    if m == 0:
        return {}
    ordered = sorted(p_map.items(), key=lambda kv: kv[1])
    adj: dict[str, float] = {}
    running_max = 0.0
    for k, (key, p_val) in enumerate(ordered):
        raw_adj = min(1.0, (m - k) * float(p_val))
        running_max = max(running_max, raw_adj)
        adj[key] = round(running_max, 4)
    return adj
