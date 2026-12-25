"""
experiments/temporal_eligibility_counterfactual/temporal_eligibility.py

Phase 2 — Isolated Temporal Eligibility Engine for Counterfactual Evaluation.

Provides strictly separated, fail-closed eligibility schedules for:
  - Config A (`opening_time_baseline`):
      Existing published logic — historical bug `h` is eligible at `query_ts` iff
      `created_at(h) < query_ts` (with `closed_at(h) < query_ts` applied solely to fix_time).
  - Config B (`strict_completion_time`):
      * Mozilla Firefox, Mozilla Core, Thunderbird (exact raw MSR 2013 joint replay):
        Historical bug `h` is eligible at `query_ts` iff:
          1. `created_at(h) < query_ts`
          2. `resolution.json` history is valid AND unambiguous state strictly before `query_ts`
             (`when < query_ts`) is `"FIXED"`
          3. `bug_status.json` history is valid AND unambiguous state strictly before `query_ts`
             (`when < query_ts`) is in `{"RESOLVED", "VERIFIED", "CLOSED"}`
          4. Missing, malformed, incomplete, or equal-timestamp `"ambiguous"` histories are
             strictly excluded (never silently included).
      * Eclipse IDE (static CSV without raw Bugzilla transition log):
        Clearly labelled `conservative_csv_changed_proxy` — eligible iff
        `created_at(h) < query_ts AND closed_at(h) < query_ts` (CSV Changed timestamp;
        explicitly NOT presented as an exact resolution event).
  - Config B-8184-Control (`strict_completion_time_core_8184_control`):
      Identical to Config B on all 50,639 other Mozilla Core bugs, while isolating the single
      anomalous-tail Bug #8184 (whose `bug_status.json` ends in `NEW` on 1999-08-19 despite
      `reports.current_status == 'RESOLVED'`) by treating #8184 as remaining resolved after its
      1999-06-15 `RESOLVED`/`FIXED` event so we can empirically test whether Bug #8184 materially
      affects final Mozilla Core test results.

All eligibility masks are mathematically exact (disjoint half-open intervals `(a, b]` per bug)
and vectorized for fast 50,640-bug replay without any approximation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from experiments.temporal_eligibility_counterfactual.independent_discrepancy_reproduction import (
    CLOSED_STATES,
    OPEN_STATES,
    build_independent_piecewise_timeline,
    load_raw_msr_object,
    validate_and_group_events_by_timestamp,
)


@dataclass
class TemporalEligibilitySchedule:
    """
    Precomputed exact eligibility schedule for a sequence of historical bugs `bugs`.

    For every bug `i`:
      - Under `mode == "opening_time_baseline"`:
          eligible at `query_ts` iff `created_at[i] < query_ts` (and `i != exclude_idx`).
          `fix_time` eligible iff `closed_at[i] < query_ts` (and `i != exclude_idx`).
      - Under `mode == "strict_completion_time"` (or `"strict_completion_time_8184_control"`):
          eligible at `query_ts` iff `query_ts` falls in one of `eligible_intervals[i]`
          (disjoint half-open `(a, b]` with `a >= created_at[i]`, so `a < query_ts <= b`
          enforces BOTH `created_at[i] < query_ts` AND strict completion before `query_ts`),
          and `i != exclude_idx`.
          `fix_time` eligible iff `eligible(i, query_ts) AND closed_at[i] < query_ts`.
    """

    dataset_key: str
    mode: str
    eligibility_basis: str
    n_bugs: int
    created_at: np.ndarray
    closed_at: np.ndarray
    # Fast vectorized representation for strict completion-time mode:
    # simple_enter_ts[i] is finite iff bug i has a single infinite interval (a, +inf)
    simple_enter_ts: np.ndarray
    # complex_intervals maps idx -> list of (a, b) disjoint half-open intervals (a < tq <= b)
    complex_intervals: dict[int, list[tuple[float, float]]] = field(default_factory=dict)
    # Provenance & anomaly accounting
    invalid_or_missing_idxs: list[int] = field(default_factory=list)
    ambiguous_any_ts_idxs: list[int] = field(default_factory=list)
    never_eligible_idxs: list[int] = field(default_factory=list)
    override_bug_ids: list[str] = field(default_factory=list)
    utc_offset_seconds: float = 0.0

    def eligible_mask(self, query_ts: float, exclude_idx: int | None = None) -> np.ndarray:
        """Return exact boolean eligibility vector of length `n_bugs` at `query_ts`."""
        if self.mode == "opening_time_baseline":
            mask = self.created_at < query_ts
        else:
            mask = self.simple_enter_ts < query_ts
            for idx, ivs in self.complex_intervals.items():
                is_elig = False
                for a, b in ivs:
                    if a < query_ts <= b:
                        is_elig = True
                        break
                mask[idx] = is_elig
        if exclude_idx is not None and 0 <= exclude_idx < self.n_bugs:
            mask[exclude_idx] = False
        return mask

    def fix_time_eligible_mask(self, query_ts: float, exclude_idx: int | None = None) -> np.ndarray:
        """
        Return exact boolean vector of bugs eligible to contribute `fix_time_hours` at `query_ts`.
        - Config A (`opening_time_baseline`): `closed_at < query_ts` (exact existing code behavior).
        - Config B (`strict_completion_time`): `eligible_mask(query_ts) & (closed_at < query_ts)`.
        """
        if self.mode == "opening_time_baseline":
            mask = self.closed_at < query_ts
            if exclude_idx is not None and 0 <= exclude_idx < self.n_bugs:
                mask[exclude_idx] = False
            return mask
        return self.eligible_mask(query_ts, exclude_idx=exclude_idx) & (self.closed_at < query_ts)

    def is_bug_eligible(self, idx: int, query_ts: float) -> bool:
        """Scalar exact eligibility check for single historical bug index `idx` at `query_ts`."""
        if self.mode == "opening_time_baseline":
            return bool(self.created_at[idx] < query_ts)
        if idx in self.complex_intervals:
            return any(a < query_ts <= b for a, b in self.complex_intervals[idx])
        return bool(self.simple_enter_ts[idx] < query_ts)

    def summary_dict(self) -> dict[str, Any]:
        return {
            "dataset_key": self.dataset_key,
            "mode": self.mode,
            "eligibility_basis": self.eligibility_basis,
            "n_bugs": self.n_bugs,
            "n_simple_single_interval_bugs": int(np.sum(np.isfinite(self.simple_enter_ts))),
            "n_complex_multi_or_finite_interval_bugs": len(self.complex_intervals),
            "n_invalid_or_missing_history_bugs": len(self.invalid_or_missing_idxs),
            "n_ambiguous_equal_ts_bugs": len(self.ambiguous_any_ts_idxs),
            "n_never_eligible_bugs": len(self.never_eligible_idxs),
            "override_bug_ids": list(self.override_bug_ids),
            "utc_offset_seconds": self.utc_offset_seconds,
        }


def _extract_eligible_intervals_from_segments(
    created_ts: float,
    segments: list[tuple[float, float, str, str, str, str]],
) -> list[tuple[float, float]]:
    """
    Collapse adjacent `"fixed"` joint segments into merged disjoint half-open
    intervals `(a, b]` clipped from below by `created_ts` (so `a < query_ts <= b`
    enforces `created_at < query_ts` AND joint state strictly before `query_ts` is `"fixed"`).
    """
    raw_ivs: list[tuple[float, float]] = []
    for (t_s, t_e, _, _, _, joint_elig) in segments:
        if joint_elig != "fixed":
            continue
        a = max(created_ts, t_s)
        if a < t_e:
            if raw_ivs and raw_ivs[-1][1] == a:
                raw_ivs[-1] = (raw_ivs[-1][0], t_e)
            else:
                raw_ivs.append((a, t_e))
    return raw_ivs


def build_opening_time_schedule(dataset_key: str, bugs: list) -> TemporalEligibilitySchedule:
    """Build Config A (existing opening-time-only baseline schedule)."""
    cr = np.array([float(getattr(b, "created_at", 0.0)) for b in bugs], dtype=np.float64)
    cl = np.array([float(getattr(b, "closed_at", 0.0)) for b in bugs], dtype=np.float64)
    return TemporalEligibilitySchedule(
        dataset_key=dataset_key,
        mode="opening_time_baseline",
        eligibility_basis="existing_opening_time_only (created_at < query_ts; closed_at < query_ts for fix_time only)",
        n_bugs=len(bugs),
        created_at=cr,
        closed_at=cl,
        simple_enter_ts=cr.copy(),
    )


def build_eclipse_conservative_schedule(bugs: list) -> TemporalEligibilitySchedule:
    """
    Build Config B for Eclipse IDE using CSV `Changed` (`closed_at`) strictly as a
    clearly labelled conservative closure proxy (NOT an exact resolution event).
    Missing/non-positive timestamps are strictly excluded (`+inf`).
    """
    n = len(bugs)
    cr = np.array([float(getattr(b, "created_at", 0.0)) for b in bugs], dtype=np.float64)
    cl = np.array([float(getattr(b, "closed_at", 0.0)) for b in bugs], dtype=np.float64)
    enter_ts = np.full(n, np.inf, dtype=np.float64)
    invalid_idxs: list[int] = []
    for i in range(n):
        if math.isfinite(cr[i]) and math.isfinite(cl[i]) and cr[i] > 0.0 and cl[i] > 0.0:
            enter_ts[i] = max(cr[i], cl[i])
        else:
            invalid_idxs.append(i)
    return TemporalEligibilitySchedule(
        dataset_key="eclipse",
        mode="strict_completion_time",
        eligibility_basis=(
            "conservative_csv_changed_proxy (created_at < query_ts AND closed_at < query_ts; "
            "Eclipse static CSV lacks raw Bugzilla transition history — NOT an exact FIXED resolution event)"
        ),
        n_bugs=n,
        created_at=cr,
        closed_at=cl,
        simple_enter_ts=enter_ts,
        invalid_or_missing_idxs=invalid_idxs,
        never_eligible_idxs=list(invalid_idxs),
    )


class RawMSRCache:
    """Read-only loader for raw MSR 2013 Mozilla JSON files (loaded once, fail-closed)."""

    def __init__(self, msr_dir: Path) -> None:
        self.msr_dir = msr_dir
        req = ["resolution.json", "bug_status.json", "reports.json", "assigned_to.json"]
        missing = [fn for fn in req if not (msr_dir / fn).exists()]
        if missing:
            raise FileNotFoundError(
                f"Fail-closed: required raw MSR 2013 files missing in --msr-dir: {missing}"
            )
        self.res_raw = load_raw_msr_object(msr_dir, "resolution.json")
        self.status_raw = load_raw_msr_object(msr_dir, "bug_status.json")
        self.reports_raw = load_raw_msr_object(msr_dir, "reports.json")
        self.assigned_raw = load_raw_msr_object(msr_dir, "assigned_to.json")


def build_mozilla_strict_completion_schedule(
    dataset_key: str,
    bugs: list,
    msr_cache: RawMSRCache,
    *,
    treat_bug_8184_as_closed_after_fix: bool = False,
) -> TemporalEligibilitySchedule:
    """
    Build Config B strict joint completion-time schedule from raw MSR 2013
    `resolution.json` AND `bug_status.json` (zero silent proxy fallback).

    If `treat_bug_8184_as_closed_after_fix=True` (Mozilla Core sensitivity control ONLY),
    the single incomplete 1999 bulk-reassignment tail on Bug #8184 (last status `NEW` at
    1999-08-19 despite `reports.current_status == 'RESOLVED'`) is neutralized by ignoring
    only that unclosed final `NEW` entry so we can isolate Bug #8184's downstream test impact.
    """
    n = len(bugs)
    cr = np.array([float(getattr(b, "created_at", 0.0)) for b in bugs], dtype=np.float64)
    cl = np.array([float(getattr(b, "closed_at", 0.0)) for b in bugs], dtype=np.float64)
    if n == 0:
        return TemporalEligibilitySchedule(
            dataset_key=dataset_key,
            mode="strict_completion_time",
            eligibility_basis="exact_msr2013_joint_resolution_and_bug_status",
            n_bugs=0,
            created_at=cr,
            closed_at=cl,
            simple_enter_ts=np.empty(0, dtype=np.float64),
        )

    first_rep = msr_cache.reports_raw.get(str(bugs[0].id))
    if not isinstance(first_rep, dict) or first_rep.get("opening") is None:
        raise ValueError(f"Missing opening timestamp in reports.json for {dataset_key} bug {bugs[0].id}")
    utc_offset = float(cr[0]) - float(first_rep["opening"])

    simple_enter = np.full(n, np.inf, dtype=np.float64)
    complex_ivs: dict[int, list[tuple[float, float]]] = {}
    invalid_idxs: list[int] = []
    ambig_idxs: list[int] = []
    never_elig_idxs: list[int] = []
    override_ids: list[str] = []

    for i, b in enumerate(bugs):
        bid = str(b.id)
        rf, rg = validate_and_group_events_by_timestamp(
            msr_cache.res_raw.get(bid), utc_offset=utc_offset, require_valid_status=False
        )
        raw_st_entries = msr_cache.status_raw.get(bid)
        if treat_bug_8184_as_closed_after_fix and dataset_key == "core" and bid == "8184":
            if isinstance(raw_st_entries, list) and len(raw_st_entries) >= 2:
                # Drop solely the final unclosed 1999-08-19 NEW entry (when=935067033)
                raw_st_entries = [
                    e for e in raw_st_entries
                    if not (isinstance(e, dict) and e.get("when") == 935067033 and str(e.get("what", "")).strip().upper() == "NEW")
                ]
                override_ids.append("8184")
        sf, sg = validate_and_group_events_by_timestamp(
            raw_st_entries, utc_offset=utc_offset, require_valid_status=True
        )

        if rf != "ok" or sf != "ok" or not math.isfinite(cr[i]) or cr[i] <= 0.0:
            invalid_idxs.append(i)
            never_elig_idxs.append(i)
            continue

        tl = build_independent_piecewise_timeline(rg, sg)
        if tl["res_ties"][1] > 0 or tl["st_ties"][2] > 0:
            ambig_idxs.append(i)

        ivs = _extract_eligible_intervals_from_segments(cr[i], tl["segments"])
        if not ivs:
            never_elig_idxs.append(i)
        elif len(ivs) == 1 and not math.isfinite(ivs[0][1]):
            simple_enter[i] = ivs[0][0]
        else:
            complex_ivs[i] = ivs

    mode_name = (
        "strict_completion_time_8184_control"
        if treat_bug_8184_as_closed_after_fix
        else "strict_completion_time"
    )
    basis_desc = (
        "exact_msr2013_joint_resolution_and_bug_status_core_8184_sensitivity_control "
        "(strict joint completion-time on all bugs; Bug #8184 unclosed 1999-08-19 NEW entry neutralized)"
        if treat_bug_8184_as_closed_after_fix
        else (
            "exact_msr2013_joint_resolution_and_bug_status "
            "(created_at < query_ts AND latest_res(when < query_ts) == FIXED AND "
            "latest_status(when < query_ts) in {RESOLVED, VERIFIED, CLOSED}; "
            "missing/incomplete/malformed/ambiguous excluded)"
        )
    )
    return TemporalEligibilitySchedule(
        dataset_key=dataset_key,
        mode=mode_name,
        eligibility_basis=basis_desc,
        n_bugs=n,
        created_at=cr,
        closed_at=cl,
        simple_enter_ts=simple_enter,
        complex_intervals=complex_ivs,
        invalid_or_missing_idxs=invalid_idxs,
        ambiguous_any_ts_idxs=ambig_idxs,
        never_eligible_idxs=never_elig_idxs,
        override_bug_ids=override_ids,
        utc_offset_seconds=utc_offset,
    )
