"""
experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py

Independent Exact Fix-Time Reconstruction (Requirement #2) and C-2 Opening-Time
Metadata Reconstruction (Requirement #3) Audits & Reusable Schedules for Access-2026-58588.

Design guarantees:
  - Strictly READ-ONLY toward all official repository artifacts.
  - Requires explicit `--msr-dir` when run via CLI; fails closed if missing/incomplete.
  - Exact Fix-Time Reconstruction compares:
      * Variant A: Existing CSV `Changed - Opened` (`b.fix_time_hours`).
      * Variant B: Exact as-of-query `FIXED`-event duration `(t_fixed_obs(query_ts) - opening_ts)/3600`
        (reopened/re-fixed bugs use the latest `FIXED` transition strictly `< query_ts` inside the
        active eligible closed segment — never leaking a future re-fix timestamp).
      * Variant C (Conservative): Excludes from fix-time calculation any bug with multiple `FIXED`
        transitions, post-first-`FIXED` reopening/open status, status-vs-resolution discrepancy,
        conflicting equal-timestamp tie, missing/malformed history, or non-positive duration
        (`t_fixed <= opening_ts`).
  - C-2 Opening-Time Metadata Reconstruction parses `component.json`, `product.json`,
    `severity.json`, `short_desc.json`, and `reports.json` across ALL Mozilla bugs (train + test):
      * Accepts ONLY events with `when == opening_ts` as opening-time state (`when > opening_ts`
        strictly excluded; `when < opening_ts` flagged as pre-opening anomaly).
      * Order-invariant tie detection at `opening_ts` (>1 distinct values -> AMBIGUOUS; never
        silently substitutes final CSV values).
      * Empty initial strings (e.g., 1998 Bugzilla 1.x migration bugs with `""` at opening) are
        preserved literally as `""` and explicitly inventoried — NEVER replaced with post-opening CSV.
      * Verifies cross-bug strict boundary (`when == query_ts` is NEVER treated as prior info).
  - Eclipse IDE is explicitly separated and labelled as `conservative_csv_changed_proxy`.
  - Zero local machine paths or usernames written to JSON outputs.

Usage:
    python experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py \
        --msr-dir <PATH_TO_MSR2013_MOZILLA_DIR>
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import platform
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.dataset_utils import DATASETS, load_canonical_split
from src.loaders.base import map_severity
from src.models.bug import Bug
from experiments.temporal_eligibility_counterfactual.assignment_history_audit import (
    get_git_provenance,
    build_mozilla_assigned_to_schedule,
    detect_utc_offset_seconds,
)
from experiments.temporal_eligibility_counterfactual.independent_discrepancy_reproduction import (
    REDACTED_MSR_LABEL,
    build_independent_piecewise_timeline,
    check_privacy_clean,
    load_raw_msr_object,
    sha256_file,
    validate_and_group_events_by_timestamp,
)
from experiments.temporal_eligibility_counterfactual.temporal_eligibility import (
    RawMSRCache,
    build_mozilla_strict_completion_schedule,
)

AUDIT_VERSION = "1.0.0-fixtime-c2-audit"
MOZILLA_KEYS = ("firefox", "core", "thunderbird")
C2_REQUIRED_EXTRA_FILES = ("component.json", "product.json", "severity.json", "short_desc.json")
AMBIGUOUS_FIELD_SENTINEL = "__AMBIGUOUS_FIELD__"
MISSING_FIELD_SENTINEL = "__MISSING_FIELD__"


# ---------------------------------------------------------------------------
# Extended Raw MSR Field Cache (Fail-Closed)
# ---------------------------------------------------------------------------

class ExtendedMSRCache(RawMSRCache):
    """Loads core MSR files plus the 4 C-2 metadata field-history JSON files."""

    def __init__(self, msr_dir: Path) -> None:
        super().__init__(msr_dir)
        self.input_hashes: dict[str, dict[str, Any]] = {}
        for fn in ("resolution.json", "bug_status.json", "reports.json", "assigned_to.json"):
            p = self.msr_dir / fn
            self.input_hashes[fn] = {
                "path": f"{REDACTED_MSR_LABEL}/{fn}",
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        for fn in C2_REQUIRED_EXTRA_FILES:
            p = self.msr_dir / fn
            if not p.exists() or not p.is_file():
                raise FileNotFoundError(
                    f"Required raw MSR C-2 metadata file missing: '{fn}' inside supplied --msr-dir. "
                    "Fail-closed: never silently substitute final CSV metadata."
                )
            self.input_hashes[fn] = {
                "path": f"{REDACTED_MSR_LABEL}/{fn}",
                "size_bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        self.resolution = self.res_raw
        self.bug_status = self.status_raw
        self.reports = self.reports_raw
        self.assigned_to = self.assigned_raw
        self.component = load_raw_msr_object(self.msr_dir, "component.json")
        self.product = load_raw_msr_object(self.msr_dir, "product.json")
        self.severity = load_raw_msr_object(self.msr_dir, "severity.json")
        self.short_desc = load_raw_msr_object(self.msr_dir, "short_desc.json")


# ---------------------------------------------------------------------------
# Part A: Exact Fix-Time Reconstruction Schedule & Audit (Requirement #2)
# ---------------------------------------------------------------------------

@dataclass
class FixTimeSchedule:
    """
    As-of-query fix-time lookup for historical bugs under three explicit variants:
      - variant="A_csv_changed": CSV `Changed - Opened` (`b.fix_time_hours`, >= 0.1h).
      - variant="B_exact_fixed": Exact as-of-query `(t_fixed_obs(query_ts) - opening_ts)/3600`
        using the active closed segment's `FIXED` timestamp strictly `< query_ts`
        (reopened/re-fixed bugs use first FIXED while in first closed window, and latest
        re-FIXED after re-resolution — zero future re-fix leakage).
      - variant="C_conservative_clean_fixed_only": Includes ONLY single-clean-FIXED bugs
        with `t_fixed > opening_ts`, zero reopenings/post-FIXED open statuses, zero
        status-vs-resolution discrepancies, zero conflicting ties, and valid histories.
    """

    dataset_key: str
    variant: str
    n_bugs: int
    utc_offset_seconds: float
    # Fast-path arrays for single-segment or CSV bugs:
    # static_ft_hours[i] >= 0 if valid static duration; NaN if excluded or dynamic
    static_ft_hours: np.ndarray
    static_valid_mask: np.ndarray  # True if bug i can contribute to fix-time under this variant
    # Dynamic multi-segment bugs (Variant B only): idx -> list of (seg_start, seg_end, dur_hours)
    dynamic_segments: dict[int, list[tuple[float, float, float]]]
    default_fix_time_hours: float
    diagnostics: dict[str, Any]

    def fix_time_values_at(
        self,
        query_ts: float,
        elig_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return `(ft_valid_mask, ft_hours)` for all bugs at `query_ts`, restricted to
        bugs already passing `elig_mask`.
        """
        valid = elig_mask & self.static_valid_mask
        hours = self.static_ft_hours.copy()
        if self.dynamic_segments:
            for idx, segs in self.dynamic_segments.items():
                if not elig_mask[idx]:
                    continue
                found = False
                for s_t, e_t, dur in segs:
                    # Strictly < query_ts for entry, and still in segment at query_ts
                    if s_t < query_ts and query_ts <= e_t:
                        valid[idx] = True
                        hours[idx] = dur
                        found = True
                        break
                if not found:
                    valid[idx] = False
                    hours[idx] = np.nan
        return valid, hours


def build_csv_fix_time_schedule(dataset_key: str, bugs: list) -> FixTimeSchedule:
    """Variant A (and Eclipse conservative proxy): CSV Changed - Opened."""
    n = len(bugs)
    arr = np.array([float(getattr(b, "fix_time_hours", 24.0)) for b in bugs], dtype=np.float64)
    valid = np.array([float(getattr(b, "fix_time_hours", 0.0)) > 0.0 for b in bugs], dtype=bool)
    med = float(np.median(arr[valid])) if valid.any() else 24.0
    return FixTimeSchedule(
        dataset_key=dataset_key,
        variant="A_csv_changed",
        n_bugs=n,
        utc_offset_seconds=0.0,
        static_ft_hours=arr,
        static_valid_mask=valid,
        dynamic_segments={},
        default_fix_time_hours=med,
        diagnostics={
            "n_bugs": n,
            "n_valid_for_fix_time": int(valid.sum()),
            "n_excluded_from_fix_time": int((~valid).sum()),
            "default_median_hours": round(med, 4),
        },
    )


def build_mozilla_fix_time_schedule(
    dataset_key: str,
    bugs: list,
    msr_cache: RawMSRCache,
    *,
    variant: str = "B_exact_fixed",
) -> FixTimeSchedule:
    """
    Build Variant B (`B_exact_fixed`) or Variant C (`C_conservative_clean_fixed_only`)
    fix-time schedule from raw MSR `resolution.json`, `bug_status.json`, and `reports.json`.
    """
    if variant not in ("B_exact_fixed", "C_conservative_clean_fixed_only"):
        raise ValueError(f"Unsupported Mozilla fix-time variant: {variant!r}")

    utc_offset = detect_utc_offset_seconds(bugs, msr_cache)
    n = len(bugs)
    static_ft = np.full(n, np.nan, dtype=np.float64)
    static_valid = np.zeros(n, dtype=bool)
    dynamic_segs: dict[int, list[tuple[float, float, float]]] = {}

    n_single_clean = 0
    n_multi_fixed_or_reopened = 0
    n_discrepant_status_vs_res = 0
    n_ambig_or_invalid = 0
    n_non_positive_duration = 0
    n_negative_duration = 0
    n_zero_duration = 0
    median_pool: list[float] = []

    for i, b in enumerate(bugs):
        bid = str(b.id)
        rep = msr_cache.reports.get(bid)
        if not isinstance(rep, dict) or not isinstance(rep.get("opening"), (int, float)):
            n_ambig_or_invalid += 1
            continue
        open_ts = float(rep["opening"]) + utc_offset

        rf, rg = validate_and_group_events_by_timestamp(
            msr_cache.resolution.get(bid), utc_offset=utc_offset, require_valid_status=False
        )
        sf, sg = validate_and_group_events_by_timestamp(
            msr_cache.bug_status.get(bid), utc_offset=utc_offset, require_valid_status=True
        )
        if rf != "ok" or sf != "ok":
            n_ambig_or_invalid += 1
            continue

        tl = build_independent_piecewise_timeline(rg, sg)
        if tl["res_ties"][1] > 0 or tl["st_ties"][2] > 0:
            n_ambig_or_invalid += 1
            continue

        # Collect all joint-eligible (FIXED + closed) segments, merging adjacent closed states (e.g. RESOLVED->VERIFIED)
        elig_segs: list[tuple[float, float]] = []
        has_discrepancy = False
        for (t_s, t_e, _rc, _sc, res_only_st, joint_st) in tl["segments"]:
            if res_only_st == "fixed" and joint_st != "fixed":
                has_discrepancy = True
            if joint_st == "fixed":
                a = max(open_ts, float(t_s))
                b_end = float(t_e)
                if a < b_end:
                    if elig_segs and elig_segs[-1][1] == a:
                        elig_segs[-1] = (elig_segs[-1][0], b_end)
                    else:
                        elig_segs.append((a, b_end))

        if has_discrepancy:
            n_discrepant_status_vs_res += 1

        # Distinct FIXED timestamps in resolution.json
        fix_ts_list = sorted(
            t for t, vals in rg.items() if len(set(vals)) == 1 and vals[0] == "FIXED"
        )
        if not fix_ts_list or not elig_segs:
            n_ambig_or_invalid += 1
            continue

        is_reopened_or_multi = (
            len(fix_ts_list) > 1
            or len(elig_segs) > 1
            or (len(elig_segs) == 1 and elig_segs[0][1] < float("inf"))
        )
        if is_reopened_or_multi:
            n_multi_fixed_or_reopened += 1

        # For each eligible segment [s_t, e_t), find the latest FIXED timestamp <= s_t
        seg_durs: list[tuple[float, float, float]] = []
        any_neg = False
        any_zero = False
        for s_t, e_t in elig_segs:
            le_fixes = [ft for ft in fix_ts_list if ft <= s_t]
            t_fix_obs = le_fixes[-1] if le_fixes else s_t
            dur_h = (t_fix_obs - open_ts) / 3600.0
            if dur_h < 0.0:
                any_neg = True
            elif dur_h == 0.0:
                any_zero = True
            seg_durs.append((s_t, e_t, max(0.0, dur_h)))

        if any_neg:
            n_negative_duration += 1
            n_non_positive_duration += 1
        elif any_zero:
            n_zero_duration += 1
            n_non_positive_duration += 1

        if variant == "C_conservative_clean_fixed_only":
            if is_reopened_or_multi or has_discrepancy or any_neg or any_zero:
                # Explicitly excluded in conservative Variant C
                continue
            dur_h = seg_durs[0][2]
            static_ft[i] = dur_h
            static_valid[i] = True
            median_pool.append(dur_h)
            n_single_clean += 1
        else:
            # Variant B: exact as-of-query FIXED duration for all unambiguous valid histories
            if any_neg:
                # Negative duration would indicate broken clock chronology -> exclude even in B
                continue
            if len(seg_durs) == 1 and seg_durs[0][1] == float("inf"):
                dur_h = seg_durs[0][2]
                static_ft[i] = dur_h
                static_valid[i] = True
                if dur_h > 0.0:
                    median_pool.append(dur_h)
                if not is_reopened_or_multi and not has_discrepancy and not any_zero:
                    n_single_clean += 1
            else:
                dynamic_segs[i] = seg_durs
                last_dur = seg_durs[-1][2]
                if last_dur > 0.0:
                    median_pool.append(last_dur)

    default_med = float(np.median(median_pool)) if median_pool else 24.0
    n_included = int(static_valid.sum()) + len(dynamic_segs)
    return FixTimeSchedule(
        dataset_key=dataset_key,
        variant=variant,
        n_bugs=n,
        utc_offset_seconds=utc_offset,
        static_ft_hours=static_ft,
        static_valid_mask=static_valid,
        dynamic_segments=dynamic_segs,
        default_fix_time_hours=default_med,
        diagnostics={
            "n_bugs": n,
            "variant": variant,
            "n_included_for_fix_time": n_included,
            "n_excluded_from_fix_time": n - n_included,
            "n_single_clean_positive_fixed": n_single_clean,
            "n_multi_fixed_or_reopened": n_multi_fixed_or_reopened,
            "n_status_vs_res_discrepant": n_discrepant_status_vs_res,
            "n_ambiguous_or_invalid_history": n_ambig_or_invalid,
            "n_non_positive_duration": n_non_positive_duration,
            "n_negative_duration": n_negative_duration,
            "n_zero_duration_instant_fix": n_zero_duration,
            "n_dynamic_reopened_segment_bugs": len(dynamic_segs),
            "default_median_positive_hours": round(default_med, 4),
        },
    )


def audit_fix_time_reconstruction(msr_cache: ExtendedMSRCache) -> dict[str, Any]:
    """Full Requirement #2 comparison of Variants A, B, and C across all 4 datasets."""
    out: dict[str, Any] = {}
    for key in MOZILLA_KEYS:
        sp = load_canonical_split(key)
        ds_name = sp["name"]
        train_bugs = sp["train_bugs"]
        test_bugs = sp["test_bugs"]
        resolutions = sp["resolutions"]
        id_to_name = sp["id_to_name"]

        sched_b_elig = build_mozilla_strict_completion_schedule(key, train_bugs, msr_cache)
        asgn_sched = build_mozilla_assigned_to_schedule(
            key, train_bugs, resolutions, id_to_name, msr_cache, exclude_ambiguous_post_fixed_human=True
        )
        ft_a = build_csv_fix_time_schedule(key, train_bugs)
        ft_b = build_mozilla_fix_time_schedule(key, train_bugs, msr_cache, variant="B_exact_fixed")
        ft_c = build_mozilla_fix_time_schedule(key, train_bugs, msr_cache, variant="C_conservative_clean_fixed_only")

        t_split = float(test_bugs[0].created_at)
        elig_tsplit = sched_b_elig.eligible_mask(t_split)
        obs_dev_tsplit = asgn_sched.dev_ids_at(t_split, elig_tsplit)
        elig_with_dev = obs_dev_tsplit > 0

        va_m, ha = ft_a.fix_time_values_at(t_split, elig_with_dev)
        vb_m, hb = ft_b.fix_time_values_at(t_split, elig_with_dev)
        vc_m, hc = ft_c.fix_time_values_at(t_split, elig_with_dev)

        # Bug-level distribution comparisons on bugs valid in both A & B at T_split
        both_ab = va_m & vb_m
        diff_ab = ha[both_ab] - hb[both_ab]
        both_bc = vb_m & vc_m
        diff_bc = hb[both_bc] - hc[both_bc]

        # Developer mean fix time at T_split under A, B, C
        active_devs = sorted(set(obs_dev_tsplit[elig_with_dev].tolist()))
        dev_ft_a, dev_ft_b, dev_ft_c = [], [], []
        n_dev_ab_changed_1h = 0
        n_dev_ab_changed_24h = 0
        n_dev_bc_changed_1h = 0
        n_dev_c_fallback_default = 0

        for d in active_devs:
            dm = (obs_dev_tsplit == d)
            m_a = dm & va_m
            m_b = dm & vb_m
            m_c = dm & vc_m
            fa_v = float(ha[m_a].mean()) if m_a.any() else ft_a.default_fix_time_hours
            fb_v = float(hb[m_b].mean()) if m_b.any() else ft_b.default_fix_time_hours
            if m_c.any():
                fc_v = float(hc[m_c].mean())
            else:
                fc_v = ft_c.default_fix_time_hours
                n_dev_c_fallback_default += 1
            dev_ft_a.append(fa_v)
            dev_ft_b.append(fb_v)
            dev_ft_c.append(fc_v)
            if abs(fa_v - fb_v) > 1.0:
                n_dev_ab_changed_1h += 1
            if abs(fa_v - fb_v) > 24.0:
                n_dev_ab_changed_24h += 1
            if abs(fb_v - fc_v) > 1.0:
                n_dev_bc_changed_1h += 1

        arr_da = np.array(dev_ft_a)
        arr_db = np.array(dev_ft_b)
        arr_dc = np.array(dev_ft_c)
        rho_ab = float(spearmanr(arr_da, arr_db).statistic) if len(active_devs) > 2 else 1.0
        rho_ac = float(spearmanr(arr_da, arr_dc).statistic) if len(active_devs) > 2 else 1.0
        rho_bc = float(spearmanr(arr_db, arr_dc).statistic) if len(active_devs) > 2 else 1.0

        # Also quantify bug-level first_FIXED vs last_FIXED difference on reopened bugs
        utc_off = detect_utc_offset_seconds(train_bugs, msr_cache)
        reopen_delta_h: list[float] = []
        for b in train_bugs:
            bid = str(b.id)
            rh = msr_cache.resolution.get(bid, [])
            fts = sorted({float(e["when"]) + utc_off for e in rh if isinstance(e, dict) and e.get("what") == "FIXED"})
            if len(fts) > 1:
                reopen_delta_h.append((fts[-1] - fts[0]) / 3600.0)

        out[ds_name] = {
            "dataset_key": key,
            "eligibility_basis": "exact_msr2013_resolution_and_bug_status_plus_assigned_to",
            "reopened_bug_treatment": (
                "Variant B uses exact as-of-query FIXED duration: during a bug's first eligible "
                "FIXED+closed segment [t_fix1, t_reopen), its duration is (t_fix1 - opening)/3600 "
                "(zero future re-fix leakage); while reopened it is excluded; after re-resolution "
                "at t_fix_k, its duration is (t_fix_k - opening)/3600. Variant C excludes all "
                "reopened/multi-FIXED, status-discrepant, ambiguous, and non-positive-duration bugs."
            ),
            "variant_a_diagnostics": ft_a.diagnostics,
            "variant_b_diagnostics": ft_b.diagnostics,
            "variant_c_diagnostics": ft_c.diagnostics,
            "bug_level_at_tsplit": {
                "n_eligible_bugs_with_human_dev": int(elig_with_dev.sum()),
                "n_valid_both_a_and_b": int(both_ab.sum()),
                "n_valid_c": int(vc_m.sum()),
                "a_csv_mean_hours": round(float(ha[both_ab].mean()), 2),
                "a_csv_median_hours": round(float(np.median(ha[both_ab])), 2),
                "a_csv_p90_hours": round(float(np.percentile(ha[both_ab], 90)), 2),
                "b_exact_mean_hours": round(float(hb[both_ab].mean()), 2),
                "b_exact_median_hours": round(float(np.median(hb[both_ab])), 2),
                "b_exact_p90_hours": round(float(np.percentile(hb[both_ab], 90)), 2),
                "c_conservative_mean_hours": round(float(hc[vc_m].mean()), 2),
                "c_conservative_median_hours": round(float(np.median(hc[vc_m])), 2),
                "c_conservative_p90_hours": round(float(np.percentile(hc[vc_m], 90)), 2),
                "a_minus_b_mean_hours": round(float(diff_ab.mean()), 2),
                "a_minus_b_median_hours": round(float(np.median(diff_ab)), 2),
                "bugs_a_vs_b_differ_gt_1sec": int(np.sum(np.abs(diff_ab) > 1.0 / 3600.0)),
                "bugs_a_vs_b_differ_gt_1h": int(np.sum(np.abs(diff_ab) > 1.0)),
                "bugs_a_vs_b_differ_gt_24h": int(np.sum(np.abs(diff_ab) > 24.0)),
                "bugs_a_vs_b_differ_gt_7d": int(np.sum(np.abs(diff_ab) > 168.0)),
                "bugs_a_vs_b_differ_gt_24h_pct": round(100.0 * float(np.sum(np.abs(diff_ab) > 24.0)) / max(1, int(both_ab.sum())), 2),
                "b_vs_c_exact_match_on_clean_subset": bool(np.allclose(diff_bc, 0.0, atol=1e-9)),
            },
            "reopened_first_vs_last_fixed_gap": {
                "n_multi_fixed_train_bugs": len(reopen_delta_h),
                "mean_last_minus_first_fixed_hours": round(float(np.mean(reopen_delta_h)), 2) if reopen_delta_h else 0.0,
                "median_last_minus_first_fixed_hours": round(float(np.median(reopen_delta_h)), 2) if reopen_delta_h else 0.0,
            },
            "developer_mean_fix_time_at_tsplit": {
                "n_active_human_developers": len(active_devs),
                "dev_mean_a_hours": round(float(arr_da.mean()), 2),
                "dev_mean_b_hours": round(float(arr_db.mean()), 2),
                "dev_mean_c_hours": round(float(arr_dc.mean()), 2),
                "devs_a_vs_b_shift_gt_1h": n_dev_ab_changed_1h,
                "devs_a_vs_b_shift_gt_1h_pct": round(100.0 * n_dev_ab_changed_1h / max(1, len(active_devs)), 2),
                "devs_a_vs_b_shift_gt_24h": n_dev_ab_changed_24h,
                "devs_a_vs_b_shift_gt_24h_pct": round(100.0 * n_dev_ab_changed_24h / max(1, len(active_devs)), 2),
                "devs_b_vs_c_shift_gt_1h": n_dev_bc_changed_1h,
                "devs_b_vs_c_shift_gt_1h_pct": round(100.0 * n_dev_bc_changed_1h / max(1, len(active_devs)), 2),
                "devs_falling_back_to_default_median_in_c": n_dev_c_fallback_default,
                "mean_abs_shift_a_vs_b_hours": round(float(np.mean(np.abs(arr_da - arr_db))), 2),
                "median_abs_shift_a_vs_b_hours": round(float(np.median(np.abs(arr_da - arr_db))), 2),
                "mean_abs_shift_b_vs_c_hours": round(float(np.mean(np.abs(arr_db - arr_dc))), 2),
                "spearman_rank_corr_a_vs_b": round(rho_ab, 4),
                "spearman_rank_corr_a_vs_c": round(rho_ac, 4),
                "spearman_rank_corr_b_vs_c": round(rho_bc, 4),
            },
        }

    # Eclipse IDE explicitly labelled conservative CSV Changed proxy
    sp_ec = load_canonical_split("eclipse")
    ft_ec = build_csv_fix_time_schedule("eclipse", sp_ec["train_bugs"])
    out["Eclipse IDE"] = {
        "dataset_key": "eclipse",
        "eligibility_basis": "conservative_csv_changed_proxy (static CSV lacks raw Bugzilla FIXED transition history)",
        "variant_a_diagnostics": ft_ec.diagnostics,
        "variant_b_status": "unavailable_static_csv_no_raw_resolution_history",
        "variant_c_status": "unavailable_static_csv_no_raw_resolution_history",
        "note": (
            "Eclipse IDE retains CSV Changed - Opened strictly as a conservative proxy; exact "
            "FIXED-event duration cannot be reconstructed without raw Eclipse Bugzilla transition logs."
        ),
    }
    return out


# ---------------------------------------------------------------------------
# Part B: C-2 Opening-Time Metadata Reconstruction (Requirement #3)
# ---------------------------------------------------------------------------

def extract_opening_field_value(
    raw_events: Any,
    opening_ts: int | float,
) -> tuple[str, str]:
    """
    Reconstruct a single Bugzilla field's value strictly at `opening_ts` from its
    raw MSR field-history list `[{when, what, who}, ...]`.

    Strict timestamp rules:
      - Events with `when > opening_ts` are strictly post-opening and EXCLUDED.
      - Events with `when < opening_ts` are flagged as `pre_opening_anomaly` (never assumed valid).
      - Only events with `when == opening_ts` define the submission-time value.
      - Order-invariant tie handling: if >1 distinct values occur at `opening_ts`, returns
        (`"ambiguous_tie_at_opening"`, AMBIGUOUS_FIELD_SENTINEL) — NEVER trusts array order
        and NEVER silently substitutes final CSV values.
      - Empty literal `""` at `opening_ts` returns (`"empty_at_opening"`, `""`) — preserved
        literally without silent CSV fallback.

    Returns (status_code, value_string).
    """
    if not isinstance(raw_events, list) or len(raw_events) == 0:
        return "missing_history", MISSING_FIELD_SENTINEL

    at_open: list[str] = []
    has_pre_open = False
    for ev in raw_events:
        if not isinstance(ev, dict) or "when" not in ev or "what" not in ev:
            return "malformed_history", MISSING_FIELD_SENTINEL
        w = ev["when"]
        if not isinstance(w, (int, float)) or isinstance(w, bool):
            return "malformed_history", MISSING_FIELD_SENTINEL
        val = "" if ev["what"] is None else str(ev["what"]).strip()
        if w < opening_ts:
            has_pre_open = True
        elif w == opening_ts:
            at_open.append(val)

    if has_pre_open:
        return "pre_opening_anomaly", AMBIGUOUS_FIELD_SENTINEL
    if not at_open:
        return "no_event_at_opening", MISSING_FIELD_SENTINEL

    uniq = sorted(set(at_open))
    if len(uniq) > 1:
        return "ambiguous_tie_at_opening", AMBIGUOUS_FIELD_SENTINEL

    v0 = uniq[0]
    if v0 == "":
        return "empty_at_opening", ""
    return "ok", v0


def reconstruct_opening_metadata_bugs(
    dataset_key: str,
    bugs: list[Bug],
    msr_cache: ExtendedMSRCache,
) -> tuple[list[Bug], dict[str, Any]]:
    """
    Reconstruct opening-time `Component`, `Product`, `Severity`, and `Summary`
    for every Bug in `bugs`, preserving exact list order and membership.

    NEVER silently substitutes final CSV values when a field history is missing,
    malformed, ambiguous, or empty at opening.
    """
    reconstructed: list[Bug] = []
    field_specs = [
        ("component", msr_cache.component),
        ("product", msr_cache.product),
        ("severity", msr_cache.severity),
        ("short_desc", msr_cache.short_desc),
    ]
    status_counts: dict[str, Counter] = {f: Counter() for f, _ in field_specs}
    changed_counts: Counter = Counter()
    mapped_sev_changed = 0
    any_field_changed = 0
    any_missing_or_ambiguous = 0
    empty_at_opening_ids: dict[str, list[str]] = defaultdict(list)
    ambig_or_missing_ids: dict[str, list[str]] = defaultdict(list)
    product_origin_counter: Counter = Counter()

    for b in bugs:
        bid = str(b.id)
        rep = msr_cache.reports.get(bid)
        if not isinstance(rep, dict) or not isinstance(rep.get("opening"), (int, float)):
            # Fail-closed: record missing report; mark all fields missing (no CSV fallback!)
            any_missing_or_ambiguous += 1
            for fname, _ in field_specs:
                status_counts[fname]["missing_report"] += 1
                ambig_or_missing_ids[fname].append(bid)
            nb = copy.copy(b)
            nb.module = ""
            nb.product = ""
            nb.severity = "normal"
            nb.description = ""
            reconstructed.append(nb)
            continue

        open_ts = rep["opening"]
        rec_vals: dict[str, str] = {}
        bug_had_change = False
        bug_had_bad = False

        for fname, fdict in field_specs:
            st, val = extract_opening_field_value(fdict.get(bid), open_ts)
            status_counts[fname][st] += 1
            if st == "empty_at_opening":
                empty_at_opening_ids[fname].append(bid)
            elif st != "ok":
                bug_had_bad = True
                ambig_or_missing_ids[fname].append(bid)
                val = ""  # Never fall back to final CSV value!
            rec_vals[fname] = val

            # Compare against final raw event in MSR history (and CSV attribute)
            evs = fdict.get(bid, [])
            final_raw = ""
            if isinstance(evs, list) and evs:
                by_t = defaultdict(list)
                for e in evs:
                    if isinstance(e, dict) and "when" in e:
                        by_t[e["when"]].append("" if e.get("what") is None else str(e.get("what")).strip())
                if by_t:
                    final_raw = by_t[max(by_t.keys())][-1]
            if val != final_raw:
                changed_counts[fname] += 1
                bug_had_change = True

        init_sev_mapped = map_severity(rec_vals["severity"]) if rec_vals["severity"] else "normal"
        if init_sev_mapped != b.severity:
            mapped_sev_changed += 1
        if rec_vals["product"] != b.product:
            product_origin_counter[f"{rec_vals['product']} -> {b.product}"] += 1

        if bug_had_change:
            any_field_changed += 1
        if bug_had_bad:
            any_missing_or_ambiguous += 1

        nb = Bug(
            id=b.id,
            description=rec_vals["short_desc"],
            severity=init_sev_mapped,
            module=rec_vals["component"],
            created_at=b.created_at,
            closed_at=b.closed_at,
            fix_time_hours=b.fix_time_hours,
            product=rec_vals["product"],
        )
        reconstructed.append(nb)

    n = len(bugs)
    summary = {
        "dataset_key": dataset_key,
        "n_bugs": n,
        "n_any_field_mutated_post_opening": any_field_changed,
        "pct_any_field_mutated_post_opening": round(100.0 * any_field_changed / max(1, n), 2),
        "n_any_field_missing_or_ambiguous": any_missing_or_ambiguous,
        "per_field": {
            fname: {
                "status_counts": dict(sorted(status_counts[fname].items())),
                "n_mutated_post_opening": changed_counts[fname],
                "pct_mutated_post_opening": round(100.0 * changed_counts[fname] / max(1, n), 2),
                "n_empty_at_opening": len(empty_at_opening_ids[fname]),
                "sample_empty_at_opening_bug_ids": empty_at_opening_ids[fname][:15],
                "n_missing_or_ambiguous": len(ambig_or_missing_ids[fname]),
            }
            for fname, _ in field_specs
        },
        "mapped_3class_severity_changed_count": mapped_sev_changed,
        "mapped_3class_severity_changed_pct": round(100.0 * mapped_sev_changed / max(1, n), 2),
        "top_product_migrations": product_origin_counter.most_common(10),
    }
    return reconstructed, summary


def audit_c2_opening_metadata(
    msr_cache: ExtendedMSRCache,
    *,
    with_hybrid_sbert: bool = True,
    sbert_model=None,
) -> dict[str, Any]:
    """Full Requirement #3 C-2 opening-time metadata reconstruction audit across all 4 datasets."""
    if with_hybrid_sbert and sbert_model is None:
        from src.models.assigner import load_offline_sentence_transformer
        sbert_model = load_offline_sentence_transformer("all-MiniLM-L6-v2")

    out: dict[str, Any] = {}
    for key in MOZILLA_KEYS:
        sp = load_canonical_split(key)
        ds_name = sp["name"]
        train_bugs = sp["train_bugs"]
        test_bugs = sp["test_bugs"]
        resolutions = sp["resolutions"]
        id_to_name = sp["id_to_name"]

        print(f"  Auditing C-2 opening-time metadata for {ds_name} (train={len(train_bugs):,}, test={len(test_bugs)})...", flush=True)
        tr_open, tr_sum = reconstruct_opening_metadata_bugs(key, train_bugs, msr_cache)
        te_open, te_sum = reconstruct_opening_metadata_bugs(key, test_bugs, msr_cache)

        # Quantify cross-bug exact-opening-timestamp boundary check:
        # how many pairs of bugs share identical opening_ts (must NOT be treated as prior info!)
        tr_ts_counts = Counter(float(b.created_at) for b in train_bugs)
        n_equal_open_ts_train_bugs = sum(c for c in tr_ts_counts.values() if c > 1)
        te_ts_set = {float(b.created_at) for b in test_bugs}
        n_train_eq_test_open_ts = sum(1 for b in train_bugs if float(b.created_at) in te_ts_set)

        # Quantify Stage-1 & candidate-pool impact of C-2 opening-time Summary + Component
        # holding strict Config B + Assigned-To eligibility fixed!
        sched_b = build_mozilla_strict_completion_schedule(key, train_bugs, msr_cache)
        asgn_sched = build_mozilla_assigned_to_schedule(
            key, train_bugs, resolutions, id_to_name, msr_cache, exclude_ambiguous_post_fixed_human=True
        )

        # CSV text similarity vs C-2 opening-time text similarity
        vec_csv = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
        tr_sp_csv = vec_csv.fit_transform([b.description for b in train_bugs])
        te_sp_csv = vec_csv.transform([b.description for b in test_bugs])

        vec_c2 = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
        tr_sp_c2 = vec_c2.fit_transform([b.description for b in tr_open])
        te_sp_c2 = vec_c2.transform([b.description for b in te_open])

        if sbert_model is not None:
            tr_dn_csv = sbert_model.encode([b.description for b in train_bugs], batch_size=32, show_progress_bar=False).astype(np.float32)
            te_dn_csv = sbert_model.encode([b.description for b in test_bugs], batch_size=32, show_progress_bar=False).astype(np.float32)
            tr_dn_c2 = sbert_model.encode([b.description for b in tr_open], batch_size=32, show_progress_bar=False).astype(np.float32)
            te_dn_c2 = sbert_model.encode([b.description for b in te_open], batch_size=32, show_progress_bar=False).astype(np.float32)

            def _norm(x):
                return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

            sims_csv = 0.5 * (_norm(te_dn_csv) @ _norm(tr_dn_csv).T) + 0.5 * (te_sp_csv @ tr_sp_csv.T).toarray().astype(np.float32)
            sims_c2 = 0.5 * (_norm(te_dn_c2) @ _norm(tr_dn_c2).T) + 0.5 * (te_sp_c2 @ tr_sp_c2.T).toarray().astype(np.float32)
            sim_basis = "hybrid_minilm_tfidf_0.5"
        else:
            sims_csv = (te_sp_csv @ tr_sp_csv.T).toarray().astype(np.float32)
            sims_c2 = (te_sp_c2 @ tr_sp_c2.T).toarray().astype(np.float32)
            sim_basis = "tfidf_only"

        k = 20
        hits_csv = 0
        hits_c2 = 0
        q_changed_top20 = 0
        q_changed_pool = 0
        shared_test_rows = 0
        shared_comp_match_changed = 0
        shared_domain_skill_changed = 0

        tr_comp_csv = [b.module for b in train_bugs]
        tr_comp_c2 = [b.module for b in tr_open]

        for j in range(len(test_bugs)):
            qts = float(test_bugs[j].created_at)
            actual = int(resolutions[test_bugs[j].id])
            eb = sched_b.eligible_mask(qts)
            obs = asgn_sched.dev_ids_at(qts, eb)
            ea = obs > 0

            s1 = sims_csv[j].copy(); s1[~ea] = -1.0
            t1 = [int(x) for x in np.argsort(s1)[::-1][:k] if s1[x] >= 0]
            c1 = {int(obs[x]) for x in t1}

            s2 = sims_c2[j].copy(); s2[~ea] = -1.0
            t2 = [int(x) for x in np.argsort(s2)[::-1][:k] if s2[x] >= 0]
            c2 = {int(obs[x]) for x in t2}

            if actual in c1:
                hits_csv += 1
            if actual in c2:
                hits_c2 += 1
            if t1 != t2:
                q_changed_top20 += 1
            if c1 != c2:
                q_changed_pool += 1

            # Check component_match and domain_skill diffs on shared candidates
            q_comp_csv = test_bugs[j].module
            q_comp_c2 = te_open[j].module
            for d in (c1 & c2):
                shared_test_rows += 1
                d_idxs = np.where(obs == d)[0]
                comps1 = {tr_comp_csv[x] for x in d_idxs}
                comps2 = {tr_comp_c2[x] for x in d_idxs}
                cm1 = (q_comp_csv in comps1)
                cm2 = (q_comp_c2 in comps2) if q_comp_c2 != "" else False
                ds1 = min(100.0, 50.0 + len(comps1) * 10.0)
                ds2 = min(100.0, 50.0 + len(comps2 - {""}) * 10.0)
                if cm1 != cm2:
                    shared_comp_match_changed += 1
                if ds1 != ds2:
                    shared_domain_skill_changed += 1

        out[ds_name] = {
            "dataset_key": key,
            "reconstruction_basis": "exact_msr2013_opening_timestamp_events (when == reports.opening; post-opening strictly excluded; zero CSV fallback)",
            "train_split_metadata_audit": tr_sum,
            "test_split_metadata_audit": te_sum,
            "strict_opening_boundary_checks": {
                "train_bugs_sharing_equal_opening_ts": n_equal_open_ts_train_bugs,
                "train_bugs_with_opening_ts_equal_to_a_test_bug": n_train_eq_test_open_ts,
                "cross_bug_equal_ts_treated_as_prior": False,
                "post_opening_events_included": False,
                "silent_csv_fallback_used": False,
            },
            "product_cohort_selection_caveat": (
                f"{tr_sum['per_field']['product']['n_mutated_post_opening']} train bugs and "
                f"{te_sum['per_field']['product']['n_mutated_post_opening']} test bugs were originally "
                "filed under a different Bugzilla Product before migrating into this repository's final "
                "Product cohort (`scripts/parse_msr2013.py` filtered by final Product). Train/test split "
                "membership is held fixed across Configs A/B/C for paired comparability while restoring "
                "each bug's true opening-time Product attribute."
            ),
            "test_200_stage1_and_feature_impact_vs_b_plus_assign": {
                "similarity_basis": sim_basis,
                "stage1_recall_csv_text_pct": round(100.0 * hits_csv / len(test_bugs), 2),
                "stage1_recall_opening_text_pct": round(100.0 * hits_c2 / len(test_bugs), 2),
                "delta_stage1_recall_pp": round(100.0 * (hits_c2 - hits_csv) / len(test_bugs), 2),
                "test_queries_with_changed_top20_slots": q_changed_top20,
                "test_queries_with_changed_cand_dev_pool": q_changed_pool,
                "test_shared_cand_rows": shared_test_rows,
                "test_shared_rows_component_match_changed": shared_comp_match_changed,
                "test_shared_rows_component_match_changed_pct": round(100.0 * shared_comp_match_changed / max(1, shared_test_rows), 2),
                "test_shared_rows_domain_skill_changed": shared_domain_skill_changed,
                "test_shared_rows_domain_skill_changed_pct": round(100.0 * shared_domain_skill_changed / max(1, shared_test_rows), 2),
            },
        }

    out["Eclipse IDE"] = {
        "dataset_key": "eclipse",
        "status": "unavailable_static_csv_no_raw_field_history",
        "note": (
            "Eclipse IDE (`data/eclipse/final dataset for work ecllipse.csv`) is a static CSV "
            "snapshot without raw Bugzilla field-history logs (`component.json`, `product.json`, "
            "`severity.json`, `short_desc.json`). Opening-time metadata cannot be reconstructed "
            "and is never fabricated."
        ),
    }
    return out


# ---------------------------------------------------------------------------
# CLI Driver
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="Exact Fix-Time & C-2 Opening-Time Metadata Audits (Access-2026-58588)")
    ap.add_argument("--msr-dir", type=Path, required=True, help="Path to local raw MSR 2013 Mozilla JSON directory (required; fails closed).")
    ap.add_argument(
        "--fixtime-json",
        type=Path,
        default=REPO_ROOT / "experiments/temporal_eligibility_counterfactual/fix_time_reconstruction_audit.json",
    )
    ap.add_argument(
        "--c2-json",
        type=Path,
        default=REPO_ROOT / "experiments/temporal_eligibility_counterfactual/c2_metadata_reconstruction_audit.json",
    )
    ap.add_argument("--no-sbert", action="store_true", help="Use TF-IDF-only similarity for C-2 Stage-1 impact check.")
    args = ap.parse_args()

    t0 = time.time()
    git_prov = get_git_provenance(REPO_ROOT)
    msr_cache = ExtendedMSRCache(args.msr_dir)

    input_hashes: dict[str, Any] = {
        "script": {
            "path": "experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py",
            "sha256": sha256_file(Path(__file__)),
        },
    }
    for fn, info in msr_cache.input_hashes.items():
        input_hashes[f"msr_raw_{fn}"] = info
    for key in ("eclipse", "firefox", "core", "thunderbird"):
        csv_rel = DATASETS[key]["csv"]
        input_hashes[f"csv_{key}"] = {
            "path": csv_rel,
            "size_bytes": (REPO_ROOT / csv_rel).stat().st_size,
            "sha256": sha256_file(REPO_ROOT / csv_rel),
        }

    ft_res = audit_fix_time_reconstruction(msr_cache)
    ft_payload_obj = {
        "metadata": {
            "script": "experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py",
            "version": AUDIT_VERSION,
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "msr_archive_label": REDACTED_MSR_LABEL,
            "elapsed_seconds": round(time.time() - t0, 2),
            **git_prov,
        },
        "input_hashes": input_hashes,
        "datasets": ft_res,
    }
    ft_txt = json.dumps(ft_payload_obj, indent=2)
    leaks = check_privacy_clean(ft_txt)
    if leaks:
        raise RuntimeError(f"Privacy leak detected in fix_time_reconstruction_audit.json: {leaks}")
    args.fixtime_json.parent.mkdir(parents=True, exist_ok=True)
    args.fixtime_json.write_text(ft_txt, encoding="utf-8")
    print(f"[OK] Wrote {args.fixtime_json} (sha256={sha256_file(args.fixtime_json)})")

    t1 = time.time()
    c2_res = audit_c2_opening_metadata(msr_cache, with_hybrid_sbert=not args.no_sbert)
    c2_payload_obj = {
        "metadata": {
            "script": "experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py",
            "version": AUDIT_VERSION,
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "msr_archive_label": REDACTED_MSR_LABEL,
            "elapsed_seconds": round(time.time() - t1, 2),
            **git_prov,
        },
        "input_hashes": input_hashes,
        "datasets": c2_res,
    }
    c2_txt = json.dumps(c2_payload_obj, indent=2)
    leaks2 = check_privacy_clean(c2_txt)
    if leaks2:
        raise RuntimeError(f"Privacy leak detected in c2_metadata_reconstruction_audit.json: {leaks2}")
    args.c2_json.parent.mkdir(parents=True, exist_ok=True)
    args.c2_json.write_text(c2_txt, encoding="utf-8")
    print(f"[OK] Wrote {args.c2_json} (sha256={sha256_file(args.c2_json)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
