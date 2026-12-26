"""
experiments/temporal_eligibility_counterfactual/config_d_assignment_audit.py

Strict Cross-Stream Same-Timestamp Assignment/FIXED Ambiguity Audit, Corrected
Assignment-History Parser, Reusable Strict AssignedToSchedule, and Test-Label
Attribution Policy Helpers for Access-2026-58588 (Config D Phase).

Design guarantees:
  - Strictly READ-ONLY toward all official repository data, scripts, canonical results,
    tables, figures, submission PDFs, AND existing Config A/B/C modules and JSON outputs.
  - NEVER uses `eval_assigned_to_at(..., inclusive=True)` to claim a developer was
    established at FIXED: timestamp equality between `assigned_to.json` and
    `resolution.json` does NOT determine event ordering across independent event streams.
  - NEVER uses JSON array order or arbitrary tie-breakers to resolve equal-timestamp
    conflicts within `assigned_to.json` OR cross-stream ties with `resolution.json`.
  - Distinguishes:
      * Assignment strictly before FIXED (`when < t_last_fixed`)
      * Assignment at the exact same timestamp as FIXED (`when == t_last_fixed`) -> AMBIGUOUS
      * Multiple / conflicting assignment events sharing `t_last_fixed` -> AMBIGUOUS
      * Assignment strictly after FIXED (`when > t_last_fixed`)
  - Supports both:
      1. `policy="config_c_no_samesec"`: isolates excluding cross-stream same-timestamp
         assignment/FIXED ambiguity relative to Config C (paired sensitivity analysis).
      2. `policy="config_d_strict_pre_fixed"`: strict ground-truth & historical resolver
         policy accepting ONLY bugs with an unambiguous human developer established
         strictly before `t_last_fixed` (also excluding post-FIXED placeholder-to-human
         and earlier-FIXED same-second ambiguous segments).
  - Preserves strict `< query_ts` temporal eligibility for all historical features.
  - Empirically verifies Eclipse MSR 2013 v02 coverage (proving 0/200 test overlap).
  - Zero local machine paths or usernames written into JSON outputs.
"""

from __future__ import annotations

import argparse
import bisect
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

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.dataset_utils import DATASETS, load_canonical_split
from src.loaders.base import is_placeholder_assignee
from experiments.temporal_eligibility_counterfactual.assignment_history_audit import (
    AMBIGUOUS_SENTINEL,
    MISSING_SENTINEL,
    PLACEHOLDER_SENTINEL,
    detect_utc_offset_seconds,
    eval_assigned_to_at,
    get_git_provenance,
    parse_assigned_to_timeline,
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
)

AUDIT_VERSION = "1.0.0-config-d-strict-assignment-audit"
MOZILLA_KEYS = ("firefox", "core", "thunderbird")


# ---------------------------------------------------------------------------
# Strict Cross-Stream Assignment-History Classifier (Zero `inclusive=True` Bias)
# ---------------------------------------------------------------------------

def classify_bug_assignment_history_strict(
    raw_assigned_events: Any,
    raw_resolution_events: Any,
    csv_assignee: str | None = None,
    *,
    raw_status_events: Any = None,
    opening_ts: float | None = None,
    utc_offset: float = 0.0,
) -> dict[str, Any]:
    """
    Order-invariant, cross-stream-strict classification of a single bug's assignment
    history against its FIXED resolution chronology.

    Never assumes event ordering between `assigned_to.json` and `resolution.json` when
    timestamps are identical (`when == t_last_fixed`). Never relies on JSON array order.

    Exhaustive, mutually exclusive 7-category taxonomy:
      1. `1_strict_unambiguous_pre_fixed`
         Unambiguous human assigned strictly `< t_last_fixed`, zero events at `t_last_fixed`,
         zero post-FIXED assignment changes. (STRICTLY VALID PRE-FIXED RESOLVER)
      2. `2_strict_pre_fixed_reverted_same_human`
         Unambiguous human `d*` assigned strictly `< t_last_fixed`, zero events at `t_last_fixed`,
         temporary post-FIXED change(s) that reverted back to `d*`. (STRICTLY VALID PRE-FIXED RESOLVER)
      3. `3_post_fixed_placeholder_to_human`
         Placeholder or missing strictly `< t_last_fixed`, zero events at `t_last_fixed`,
         human assigned strictly `> t_last_fixed`. (INVALID PRE-FIXED RESOLVER; later human is NOT proven fixer)
      4. `4_post_fixed_human_to_other_human`
         Human A strictly `< t_last_fixed`, zero events at `t_last_fixed`, reassigned to
         different final human B strictly `> t_last_fixed`. (AMBIGUOUS RESOLVER)
      5. `4b_same_timestamp_assignment_fixed_ambiguous`
         One or more non-conflicting `assigned_to` event(s) occur at exact `t == t_last_fixed`
         (cross-stream ordering between `assigned_to.json` and `resolution.json` is unresolved).
         (AMBIGUOUS RESOLVER — excluded from training targets & strict evaluation!)
      6. `5_conflicting_tie_at_or_after_fixed`
         Conflicting equal-timestamp tie (`>1` distinct assignee values at the same timestamp)
         at `t >= t_last_fixed` (including conflicting multiple events at `t == t_last_fixed`),
         OR unresolved conflicting tie strictly before `t_last_fixed`. (AMBIGUOUS RESOLVER)
      7. `6_missing_or_malformed_history`
         Missing/malformed `assigned_to.json` or `resolution.json`, no `FIXED` event,
         conflicting `resolution`/`bug_status` tie, unclosed final joint status (when
         `raw_status_events` is provided), or mismatch against `csv_assignee` (when supplied).
    """
    tl = parse_assigned_to_timeline(raw_assigned_events, utc_offset=utc_offset)
    base_fail = {
        "category": "6_missing_or_malformed_history",
        "timeline": tl,
        "t_first_fixed": None,
        "t_last_fixed": None,
        "fix_timestamps": [],
        "at_last_fixed_lt": MISSING_SENTINEL,
        "at_last_fixed_le": MISSING_SENTINEL,
        "has_assignment_event_at_last_fixed": False,
        "has_assignment_event_at_any_fixed": False,
        "earlier_fixed_same_ts_timestamps": [],
        "n_assignment_events_at_last_fixed": 0,
        "distinct_raw_values_at_last_fixed": [],
        "has_conflicting_events_at_last_fixed": False,
        "same_ts_sub_type": None,
        "was_accepted_as_established_in_config_c": False,
        "has_post_fixed_change": False,
        "final_value": tl["final_value"],
        "final_matches_csv": (tl["final_value"] == csv_assignee) if csv_assignee is not None else None,
        "is_ambiguous_cross_stream_same_ts": False,
        "is_resolver_valid_under_config_c_no_samesec": False,
        "is_strict_pre_fixed_resolver_valid": False,
        "strict_resolver_email": None,
        "failure_reason": None,
    }

    if tl["status"] != "ok":
        base_fail["failure_reason"] = f"assigned_to_{tl['status']}"
        return base_fail

    # Independently validate resolution.json (order-invariant grouping!)
    rf, rg = validate_and_group_events_by_timestamp(
        raw_resolution_events, utc_offset=utc_offset, require_valid_status=False
    )
    if rf != "ok":
        base_fail["failure_reason"] = f"resolution_{rf}"
        return base_fail

    # Reject conflicting equal-timestamp ties in resolution.json
    res_conflict_ts = [t for t, vals in rg.items() if len(set(vals)) > 1]
    if res_conflict_ts:
        base_fail["failure_reason"] = "conflicting_resolution_tie"
        return base_fail

    # If bug_status_events supplied, enforce joint resolution + bug_status validity
    if raw_status_events is not None:
        sf, sg = validate_and_group_events_by_timestamp(
            raw_status_events, utc_offset=utc_offset, require_valid_status=True
        )
        if sf != "ok":
            base_fail["failure_reason"] = f"bug_status_{sf}"
            return base_fail
        tl_rs = build_independent_piecewise_timeline(rg, sg)
        if tl_rs["res_ties"][1] > 0 or tl_rs["st_ties"][2] > 0:
            base_fail["failure_reason"] = "conflicting_status_or_resolution_tie"
            return base_fail
        if not tl_rs["segments"] or tl_rs["segments"][-1][5] != "fixed":
            base_fail["failure_reason"] = "not_joint_fixed_closed_finally"
            return base_fail

    fix_times = sorted(
        t for t, vals in rg.items() if len(set(vals)) == 1 and vals[0] == "FIXED"
    )
    if not fix_times:
        base_fail["failure_reason"] = "no_fixed_event"
        return base_fail

    t_first_fix = fix_times[0]
    t_last_fix = fix_times[-1]

    # Collect raw events occurring at exact t_last_fix (order-invariant)
    raw_at_last_fix = [
        "" if e.get("what") is None else str(e.get("what")).strip()
        for e in raw_assigned_events
        if isinstance(e, dict)
        and isinstance(e.get("when"), (int, float))
        and not isinstance(e.get("when"), bool)
        and (float(e["when"]) + float(utc_offset)) == t_last_fix
    ]
    n_at_last_fix = len(raw_at_last_fix)
    uniq_at_last_fix = sorted(set(raw_at_last_fix))
    has_asgn_at_last_fix = n_at_last_fix > 0
    has_conflict_at_last_fix = len(uniq_at_last_fix) > 1

    times_set = set(tl["times"])
    earlier_fix_same_ts = [ft for ft in fix_times[:-1] if ft in times_set]
    has_asgn_at_any_fix = has_asgn_at_last_fix or bool(earlier_fix_same_ts)

    at_fix_lt = eval_assigned_to_at(tl, t_last_fix, inclusive=False)
    at_fix_le = eval_assigned_to_at(tl, t_last_fix, inclusive=True)
    has_post_fixed = any(t > t_last_fix for t in tl["times"])
    has_conflict_at_or_after_fix = any(t >= t_last_fix for t in tl["conflicting_tie_timestamps"])
    final_val = tl["final_value"]

    final_matches_csv = (final_val == csv_assignee) if csv_assignee is not None else True
    ref_human = csv_assignee if csv_assignee is not None else final_val
    ref_is_human = ref_human not in (None, AMBIGUOUS_SENTINEL, PLACEHOLDER_SENTINEL, MISSING_SENTINEL, "")

    # Diagnostic flag: would Config C's `inclusive=True` have treated this bug as established at FIXED?
    was_accepted_config_c = bool(
        has_asgn_at_last_fix
        and not has_conflict_at_or_after_fix
        and final_matches_csv
        and ref_is_human
        and at_fix_le == ref_human
        and at_fix_lt != ref_human
    )

    same_ts_sub_type: str | None = None
    failure_reason: str | None = None

    # Priority-ordered exhaustive partition (never silently trusts inclusive=True or array order!)
    if (
        has_conflict_at_last_fix
        or has_conflict_at_or_after_fix
        or at_fix_lt == AMBIGUOUS_SENTINEL
        or at_fix_le == AMBIGUOUS_SENTINEL
        or final_val == AMBIGUOUS_SENTINEL
    ):
        cat = "5_conflicting_tie_at_or_after_fixed"
    elif not final_matches_csv or not ref_is_human:
        cat = "6_missing_or_malformed_history"
        failure_reason = "final_mismatch_or_non_human_final"
    elif has_asgn_at_last_fix:
        cat = "4b_same_timestamp_assignment_fixed_ambiguous"
        tfix_eq_open = (opening_ts is not None and abs(t_last_fix - float(opening_ts)) < 1e-6)
        if was_accepted_config_c:
            if tfix_eq_open or at_fix_lt == MISSING_SENTINEL:
                same_ts_sub_type = "config_c_established_missing_prior_tfix_eq_opening"
            elif at_fix_lt == PLACEHOLDER_SENTINEL:
                same_ts_sub_type = "config_c_established_placeholder_to_human_at_fixed"
            else:
                same_ts_sub_type = "config_c_established_other_human_to_human_at_fixed"
        else:
            if tfix_eq_open or at_fix_lt == MISSING_SENTINEL:
                same_ts_sub_type = "other_same_ts_tfix_eq_opening_with_post_fixed_change"
            elif at_fix_lt == ref_human:
                same_ts_sub_type = "other_same_ts_human_changed_away_at_fixed_then_reverted"
            else:
                same_ts_sub_type = "other_same_ts_transition_with_post_fixed_change"
    elif at_fix_lt in (PLACEHOLDER_SENTINEL, MISSING_SENTINEL):
        # Strictly < t_last_fixed was placeholder/missing, no event at t_last_fixed, human assigned strictly > t_last_fixed
        cat = "3_post_fixed_placeholder_to_human"
    elif not has_post_fixed and at_fix_lt == ref_human:
        cat = "1_strict_unambiguous_pre_fixed"
    elif has_post_fixed and at_fix_lt == ref_human:
        cat = "2_strict_pre_fixed_reverted_same_human"
    else:
        # Different human strictly < t_last_fixed, reassigned strictly > t_last_fixed to final human
        cat = "4_post_fixed_human_to_other_human"

    is_strict_valid = cat in ("1_strict_unambiguous_pre_fixed", "2_strict_pre_fixed_reverted_same_human")
    is_valid_c_no_samesec = cat in (
        "1_strict_unambiguous_pre_fixed",
        "2_strict_pre_fixed_reverted_same_human",
        "3_post_fixed_placeholder_to_human",
    )

    return {
        "category": cat,
        "timeline": tl,
        "t_first_fixed": t_first_fix,
        "t_last_fixed": t_last_fix,
        "fix_timestamps": fix_times,
        "at_last_fixed_lt": at_fix_lt,
        "at_last_fixed_le": at_fix_le,
        "has_assignment_event_at_last_fixed": has_asgn_at_last_fix,
        "has_assignment_event_at_any_fixed": has_asgn_at_any_fix,
        "earlier_fixed_same_ts_timestamps": earlier_fix_same_ts,
        "n_assignment_events_at_last_fixed": n_at_last_fix,
        "distinct_raw_values_at_last_fixed": uniq_at_last_fix,
        "has_conflicting_events_at_last_fixed": has_conflict_at_last_fix,
        "same_ts_sub_type": same_ts_sub_type,
        "was_accepted_as_established_in_config_c": was_accepted_config_c,
        "has_post_fixed_change": has_post_fixed,
        "final_value": final_val,
        "final_matches_csv": final_matches_csv,
        "is_ambiguous_cross_stream_same_ts": (cat == "4b_same_timestamp_assignment_fixed_ambiguous") or (
            cat == "5_conflicting_tie_at_or_after_fixed" and has_asgn_at_last_fix
        ),
        "is_resolver_valid_under_config_c_no_samesec": is_valid_c_no_samesec,
        "is_strict_pre_fixed_resolver_valid": is_strict_valid,
        "strict_resolver_email": at_fix_lt if is_strict_valid else None,
        "failure_reason": failure_reason,
    }


# ---------------------------------------------------------------------------
# Strict AssignedToSchedule (Supports `config_c_no_samesec` & `config_d_strict_pre_fixed`)
# ---------------------------------------------------------------------------

@dataclass
class StrictAssignedToSchedule:
    """
    Order-invariant, cross-stream-strict as-of-query developer-identity schedule
    derived strictly from `assigned_to.json` (zero CSV fallback).

    Compatible drop-in with `FullTemporalCorpusIndex` (`static_dev_ids`, `static_valid_from`,
    `dynamic_timelines`, `dev_ids_at`, `observable_dev_id`, `auxiliary_dev_ids`,
    `dev_id_to_email`, `summary`).

    Additionally supports blocking earlier-FIXED same-second historical intervals when
    `exclude_earlier_fixed_same_ts_segments=True` (used in Config D so no cross-stream
    same-second tie at an earlier pre-reopening FIXED event can contribute historical features).
    """

    dataset_key: str
    policy: str
    n_bugs: int
    utc_offset_seconds: float
    static_dev_ids: np.ndarray
    static_valid_from: np.ndarray
    dynamic_timelines: dict[int, tuple[list[float], list[int]]]
    # Optional blocked intervals for earlier-FIXED same-second ties: idx -> list[(t_start, t_end)]
    blocked_intervals: dict[int, list[tuple[float, float]]]
    category_counts: dict[str, int]
    permanently_excluded_idxs: list[int]
    excluded_same_ts_bug_ids: list[str]
    excluded_other_ambig_bug_ids: list[str]
    email_to_dev_id: dict[str, int]
    dev_id_to_email: dict[int, str]
    auxiliary_dev_ids: list[int]

    def dev_ids_at(self, query_ts: float, base_elig_mask: np.ndarray) -> np.ndarray:
        """
        Return int64 array of shape (n_bugs,) giving the observable human developer ID
        strictly before `query_ts` (`when < query_ts`) for every bug where `base_elig_mask[i]`
        is True, and -1 wherever bug i is ineligible, excluded, placeholder, missing,
        conflicting-tie, or inside a blocked earlier-FIXED same-second interval.
        """
        out = np.full(self.n_bugs, -1, dtype=np.int64)
        static_ok = base_elig_mask & (self.static_dev_ids > 0) & (self.static_valid_from < query_ts)
        out[static_ok] = self.static_dev_ids[static_ok]

        for idx, (times, dids) in self.dynamic_timelines.items():
            if not base_elig_mask[idx]:
                continue
            pos = bisect.bisect_left(times, query_ts) - 1
            if pos >= 0:
                out[idx] = dids[pos]

        if self.blocked_intervals:
            for idx, intervals in self.blocked_intervals.items():
                if out[idx] <= 0:
                    continue
                for t_s, t_e in intervals:
                    if t_s < query_ts <= t_e:
                        out[idx] = -1
                        break
        return out

    def observable_dev_id(self, idx: int, query_ts: float) -> int:
        sd = int(self.static_dev_ids[idx])
        if sd == -1:
            return -1
        if sd > 0:
            did = sd if self.static_valid_from[idx] < query_ts else -1
        else:
            times, dids = self.dynamic_timelines[idx]
            pos = bisect.bisect_left(times, query_ts) - 1
            did = dids[pos] if pos >= 0 else -1
        if did > 0 and idx in self.blocked_intervals:
            for t_s, t_e in self.blocked_intervals[idx]:
                if t_s < query_ts <= t_e:
                    return -1
        return did

    def summary(self) -> dict[str, Any]:
        return {
            "dataset_key": self.dataset_key,
            "policy": self.policy,
            "n_bugs": self.n_bugs,
            "utc_offset_seconds": self.utc_offset_seconds,
            "category_counts": dict(self.category_counts),
            "n_permanently_excluded": len(self.permanently_excluded_idxs),
            "n_excluded_same_timestamp_at_last_fixed": len(self.excluded_same_ts_bug_ids),
            "n_excluded_other_ambiguous_or_invalid": len(self.excluded_other_ambig_bug_ids),
            "n_bugs_with_blocked_earlier_fixed_same_ts_intervals": len(self.blocked_intervals),
            "n_dynamic_timeline_bugs": len(self.dynamic_timelines),
            "n_auxiliary_historical_devs": len(self.auxiliary_dev_ids),
        }


def build_mozilla_assigned_to_schedule_strict(
    dataset_key: str,
    bugs: list,
    resolutions: dict,
    id_to_name: dict[int, str],
    msr_cache: RawMSRCache,
    *,
    policy: str = "config_d_strict_pre_fixed",
    exclude_earlier_fixed_same_ts_segments: bool = True,
    utc_offset_override: float | None = None,
) -> StrictAssignedToSchedule:
    """
    Build a cross-stream-strict as-of-query AssignedToSchedule over `bugs`.

    Policies:
      - `config_c_no_samesec`: excludes Categories `4`, `4b`, `5`, `6` (keeps `1`, `2`, `3`
        so the ONLY difference vs Config C is excluding cross-stream same-timestamp
        assignment/FIXED ties!).
      - `config_d_strict_pre_fixed`: accepts ONLY Categories `1` and `2` (unambiguous human
        established strictly `< t_last_fixed`; also excludes `3_post_fixed_placeholder_to_human`
        and blocks any earlier-FIXED same-second intervals!).
    """
    if policy not in ("config_c_no_samesec", "config_d_strict_pre_fixed"):
        raise ValueError(f"Unsupported strict assignment policy: {policy!r}")

    utc_offset = (
        float(utc_offset_override)
        if utc_offset_override is not None
        else detect_utc_offset_seconds(bugs, msr_cache)
    )
    n = len(bugs)

    email_to_id: dict[str, int] = {name: int(did) for did, name in id_to_name.items()}
    dev_id_to_email: dict[int, str] = {int(did): name for did, name in id_to_name.items()}
    next_aux_id = (max(dev_id_to_email.keys()) + 1) if dev_id_to_email else 1
    aux_ids: list[int] = []

    def _map_state_to_id(st: str) -> int:
        nonlocal next_aux_id
        if st in (AMBIGUOUS_SENTINEL, PLACEHOLDER_SENTINEL, MISSING_SENTINEL):
            return -1
        if st in email_to_id:
            return email_to_id[st]
        did = next_aux_id
        next_aux_id += 1
        email_to_id[st] = did
        dev_id_to_email[did] = st
        aux_ids.append(did)
        return did

    static_dev_ids = np.zeros(n, dtype=np.int64)
    static_valid_from = np.full(n, float("inf"), dtype=np.float64)
    dynamic_timelines: dict[int, tuple[list[float], list[int]]] = {}
    blocked_intervals: dict[int, list[tuple[float, float]]] = {}
    cat_counts: Counter = Counter()
    perm_excluded: list[int] = []
    excl_same_ts_ids: list[str] = []
    excl_other_ids: list[str] = []

    for i, b in enumerate(bugs):
        bid = str(b.id)
        csv_did = resolutions.get(b.id)
        csv_email = id_to_name.get(csv_did, "") if csv_did is not None else ""
        rep = msr_cache.reports_raw.get(bid)
        open_ts = (
            float(rep["opening"]) + utc_offset
            if isinstance(rep, dict) and isinstance(rep.get("opening"), (int, float))
            else None
        )

        cls = classify_bug_assignment_history_strict(
            msr_cache.assigned_raw.get(bid),
            msr_cache.res_raw.get(bid),
            csv_email,
            raw_status_events=msr_cache.status_raw.get(bid) if policy == "config_d_strict_pre_fixed" else None,
            opening_ts=open_ts,
            utc_offset=utc_offset,
        )
        cat = cls["category"]
        cat_counts[cat] += 1
        tl = cls["timeline"]

        allowed = (
            cls["is_strict_pre_fixed_resolver_valid"]
            if policy == "config_d_strict_pre_fixed"
            else cls["is_resolver_valid_under_config_c_no_samesec"]
        )
        if not allowed:
            static_dev_ids[i] = -1
            perm_excluded.append(i)
            if cls["is_ambiguous_cross_stream_same_ts"]:
                excl_same_ts_ids.append(bid)
            else:
                excl_other_ids.append(bid)
            continue

        # Block earlier-FIXED same-second intervals on reopened bugs if requested
        if exclude_earlier_fixed_same_ts_segments and cls["earlier_fixed_same_ts_timestamps"]:
            fix_ts_list = cls["fix_timestamps"]
            ivs: list[tuple[float, float]] = []
            for ft in cls["earlier_fixed_same_ts_timestamps"]:
                pos_f = fix_ts_list.index(ft)
                next_ft = fix_ts_list[pos_f + 1] if (pos_f + 1) < len(fix_ts_list) else float("inf")
                ivs.append((ft, next_ft))
            if ivs:
                blocked_intervals[i] = ivs

        times = tl["times"]
        mapped_ids = [_map_state_to_id(s) for s in tl["states"]]

        first_pos_idx = next((k for k, d in enumerate(mapped_ids) if d > 0), None)
        if first_pos_idx is None:
            static_dev_ids[i] = -1
            perm_excluded.append(i)
            excl_other_ids.append(bid)
            continue

        target_id = mapped_ids[first_pos_idx]
        if all(d == target_id for d in mapped_ids[first_pos_idx:]):
            static_dev_ids[i] = target_id
            static_valid_from[i] = times[first_pos_idx]
        else:
            static_dev_ids[i] = 0
            dynamic_timelines[i] = (times, mapped_ids)

    return StrictAssignedToSchedule(
        dataset_key=dataset_key,
        policy=policy,
        n_bugs=n,
        utc_offset_seconds=utc_offset,
        static_dev_ids=static_dev_ids,
        static_valid_from=static_valid_from,
        dynamic_timelines=dynamic_timelines,
        blocked_intervals=blocked_intervals,
        category_counts=dict(sorted(cat_counts.items())),
        permanently_excluded_idxs=perm_excluded,
        excluded_same_ts_bug_ids=excl_same_ts_ids,
        excluded_other_ambig_bug_ids=excl_other_ids,
        email_to_dev_id=email_to_id,
        dev_id_to_email=dev_id_to_email,
        auxiliary_dev_ids=aux_ids,
    )


# ---------------------------------------------------------------------------
# Same-Second Assignment/FIXED Inventory Audit (Deliverable 1)
# ---------------------------------------------------------------------------

def _audit_split_same_second(
    bugs: list,
    resolutions: dict,
    id_to_name: dict[int, str],
    msr_cache: RawMSRCache,
    utc_offset: float,
) -> dict[str, Any]:
    tax: Counter = Counter()
    sub_types: Counter = Counter()
    all_same_ts_ids: list[str] = []
    config_c_established_same_ts_ids: list[str] = []
    other_same_ts_ids: list[str] = []
    earlier_fixed_same_ts_ids: list[str] = []
    post_fixed_placeholder_ids: list[str] = []
    post_fixed_human_to_other_ids: list[str] = []
    multi_event_at_last_fixed_ids: list[str] = []
    conflict_at_last_fixed_ids: list[str] = []
    affected_devs_config_c_same_ts: set[str] = set()
    affected_devs_all_same_ts: set[str] = set()
    same_ts_records: list[dict[str, Any]] = []

    for b in bugs:
        bid = str(b.id)
        csv_email = id_to_name[resolutions[b.id]]
        rep = msr_cache.reports_raw.get(bid)
        open_ts = (
            float(rep["opening"]) + utc_offset
            if isinstance(rep, dict) and isinstance(rep.get("opening"), (int, float))
            else None
        )
        cls = classify_bug_assignment_history_strict(
            msr_cache.assigned_raw.get(bid),
            msr_cache.res_raw.get(bid),
            csv_email,
            raw_status_events=msr_cache.status_raw.get(bid),
            opening_ts=open_ts,
            utc_offset=utc_offset,
        )
        cat = cls["category"]
        tax[cat] += 1

        if cls["earlier_fixed_same_ts_timestamps"]:
            earlier_fixed_same_ts_ids.append(bid)
        if cat == "3_post_fixed_placeholder_to_human":
            post_fixed_placeholder_ids.append(bid)
        if cat == "4_post_fixed_human_to_other_human":
            post_fixed_human_to_other_ids.append(bid)

        if cls["has_assignment_event_at_last_fixed"]:
            all_same_ts_ids.append(bid)
            affected_devs_all_same_ts.add(csv_email)
            if cls["same_ts_sub_type"]:
                sub_types[cls["same_ts_sub_type"]] += 1
            if cls["was_accepted_as_established_in_config_c"]:
                config_c_established_same_ts_ids.append(bid)
                affected_devs_config_c_same_ts.add(csv_email)
            else:
                other_same_ts_ids.append(bid)
            if cls["n_assignment_events_at_last_fixed"] > 1:
                multi_event_at_last_fixed_ids.append(bid)
            if cls["has_conflicting_events_at_last_fixed"]:
                conflict_at_last_fixed_ids.append(bid)
            same_ts_records.append({
                "bug_id": bid,
                "category": cat,
                "sub_type": cls["same_ts_sub_type"],
                "was_accepted_in_config_c": cls["was_accepted_as_established_in_config_c"],
                "prior_state_strictly_before_fixed": (
                    "PLACEHOLDER" if cls["at_last_fixed_lt"] == PLACEHOLDER_SENTINEL
                    else ("MISSING" if cls["at_last_fixed_lt"] == MISSING_SENTINEL
                          else ("AMBIGUOUS" if cls["at_last_fixed_lt"] == AMBIGUOUS_SENTINEL
                                else ("SAME_AS_FINAL_HUMAN" if cls["at_last_fixed_lt"] == csv_email else "OTHER_HUMAN")))
                ),
                "n_events_at_last_fixed": cls["n_assignment_events_at_last_fixed"],
                "has_post_fixed_change": cls["has_post_fixed_change"],
            })

    n = len(bugs)
    strict_valid_n = tax["1_strict_unambiguous_pre_fixed"] + tax["2_strict_pre_fixed_reverted_same_human"]
    return {
        "n_bugs": n,
        "exhaustive_strict_taxonomy": {
            "1_strict_unambiguous_pre_fixed": tax["1_strict_unambiguous_pre_fixed"],
            "2_strict_pre_fixed_reverted_same_human": tax["2_strict_pre_fixed_reverted_same_human"],
            "3_post_fixed_placeholder_to_human": tax["3_post_fixed_placeholder_to_human"],
            "4_post_fixed_human_to_other_human": tax["4_post_fixed_human_to_other_human"],
            "4b_same_timestamp_assignment_fixed_ambiguous": tax["4b_same_timestamp_assignment_fixed_ambiguous"],
            "5_conflicting_tie_at_or_after_fixed": tax["5_conflicting_tie_at_or_after_fixed"],
            "6_missing_or_malformed_history": tax["6_missing_or_malformed_history"],
            "sum_equals_n_bugs": sum(tax.values()) == n,
        },
        "n_strict_pre_fixed_valid_human": strict_valid_n,
        "pct_strict_pre_fixed_valid_human": round(100.0 * strict_valid_n / max(1, n), 2),
        "n_any_assignment_at_last_fixed": len(all_same_ts_ids),
        "pct_any_assignment_at_last_fixed": round(100.0 * len(all_same_ts_ids) / max(1, n), 2),
        "n_previously_accepted_in_config_c_same_ts": len(config_c_established_same_ts_ids),
        "n_other_same_ts_with_post_fixed_changes": len(other_same_ts_ids),
        "n_earlier_fixed_same_ts_reopened_bugs": len(earlier_fixed_same_ts_ids),
        "n_multi_event_at_last_fixed": len(multi_event_at_last_fixed_ids),
        "n_conflicting_event_at_last_fixed": len(conflict_at_last_fixed_ids),
        "same_ts_sub_type_breakdown": dict(sorted(sub_types.items())),
        "unique_final_developers_affected_by_config_c_same_ts": len(affected_devs_config_c_same_ts),
        "unique_final_developers_affected_by_any_same_ts": len(affected_devs_all_same_ts),
        "all_same_ts_at_last_fixed_bug_ids": sorted(all_same_ts_ids, key=lambda x: int(x) if x.isdigit() else 0),
        "config_c_established_same_ts_bug_ids": sorted(config_c_established_same_ts_ids, key=lambda x: int(x) if x.isdigit() else 0),
        "other_same_ts_bug_ids": sorted(other_same_ts_ids, key=lambda x: int(x) if x.isdigit() else 0),
        "earlier_fixed_same_ts_bug_ids": sorted(earlier_fixed_same_ts_ids, key=lambda x: int(x) if x.isdigit() else 0),
        "post_fixed_placeholder_to_human_bug_ids": sorted(post_fixed_placeholder_ids, key=lambda x: int(x) if x.isdigit() else 0),
        "post_fixed_human_to_other_human_bug_ids": sorted(post_fixed_human_to_other_ids, key=lambda x: int(x) if x.isdigit() else 0),
        "sample_same_ts_records": same_ts_records[:25],
    }


def verify_eclipse_msr_coverage(msr_dir: Path) -> dict[str, Any]:
    """
    Empirically check whether the sibling MSR 2013 v02 Eclipse archive (if present)
    covers `data/eclipse/final dataset for work ecllipse.csv`.
    """
    sp = load_canonical_split("eclipse")
    tr_ids = {str(b.id) for b in sp["train_bugs"]}
    te_ids = {str(b.id) for b in sp["test_bugs"]}
    eclipse_msr_dir = msr_dir.parent / "eclipse"
    rep_path = eclipse_msr_dir / "reports.json"
    if not rep_path.exists():
        return {
            "eclipse_msr_v02_present": False,
            "status": "proxy_only_no_eclipse_msr_directory",
            "n_csv_train": len(tr_ids),
            "n_csv_test": len(te_ids),
        }
    reps = load_raw_msr_object(eclipse_msr_dir, "reports.json")
    msr_ids = set(reps.keys())
    tr_ov = len(tr_ids & msr_ids)
    te_ov = len(te_ids & msr_ids)
    csv_all_int = [int(x) for x in (tr_ids | te_ids) if x.isdigit()]
    msr_all_int = [int(x) for x in msr_ids if x.isdigit()]
    return {
        "eclipse_msr_v02_present": True,
        "eclipse_msr_reports_sha256": sha256_file(rep_path),
        "eclipse_msr_reports_count": len(msr_ids),
        "eclipse_msr_bug_id_range": [min(msr_all_int), max(msr_all_int)],
        "eclipse_csv_bug_id_range": [min(csv_all_int), max(csv_all_int)],
        "n_csv_train": len(tr_ids),
        "n_csv_train_covered_by_msr": tr_ov,
        "n_csv_train_missing_from_msr": len(tr_ids) - tr_ov,
        "n_csv_test": len(te_ids),
        "n_csv_test_covered_by_msr": te_ov,
        "n_csv_test_missing_from_msr": len(te_ids) - te_ov,
        "status": (
            "proxy_only_incomplete_msr_coverage_zero_test_overlap"
            if te_ov == 0
            else "partial_or_full_msr_coverage"
        ),
        "verdict": (
            f"Eclipse CSV spans Bug IDs {min(csv_all_int)}..{max(csv_all_int)}, whereas MSR 2013 v02 "
            f"Eclipse stops at Bug ID {max(msr_all_int)}. Exactly {len(tr_ids) - tr_ov:,} late training "
            f"bugs and {len(te_ids) - te_ov}/{len(te_ids)} held-out test bugs are absent from MSR 2013 v02. "
            "Eclipse IDE therefore MUST remain a separately labelled `conservative_csv_changed_proxy_only` track."
        ),
    }


def run_same_second_inventory_audit(
    msr_dir: Path,
    *,
    msr_cache: RawMSRCache | None = None,
) -> dict[str, Any]:
    """Generate complete Deliverable 1 JSON inventory across canonical splits + Eclipse coverage check."""
    t0 = time.time()
    git_prov = get_git_provenance(REPO_ROOT)
    cache = msr_cache if msr_cache is not None else RawMSRCache(msr_dir)

    input_hashes: dict[str, Any] = {
        "script": {
            "path": "experiments/temporal_eligibility_counterfactual/config_d_assignment_audit.py",
            "sha256": sha256_file(Path(__file__)),
        },
    }
    for fn in ("resolution.json", "bug_status.json", "reports.json", "assigned_to.json"):
        p = cache.msr_dir / fn
        input_hashes[f"msr_raw_{fn}"] = {
            "path": f"{REDACTED_MSR_LABEL}/{fn}",
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }
    for key in ("eclipse", "firefox", "core", "thunderbird"):
        rel = DATASETS[key]["csv"]
        p = REPO_ROOT / rel
        input_hashes[f"csv_{key}"] = {"path": rel, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)}

    datasets_out: dict[str, Any] = {}
    tot_train_c_same_ts = 0
    tot_train_all_same_ts = 0
    tot_test_all_same_ts = 0
    tot_test_strict_valid = 0

    for key in MOZILLA_KEYS:
        sp = load_canonical_split(key)
        ds_name = sp["name"]
        utc_off = detect_utc_offset_seconds(sp["all_bugs"], cache)
        tr_aud = _audit_split_same_second(sp["train_bugs"], sp["resolutions"], sp["id_to_name"], cache, utc_off)
        te_aud = _audit_split_same_second(sp["test_bugs"], sp["resolutions"], sp["id_to_name"], cache, utc_off)

        # Count developers that lose ALL training bugs if same-second bugs are excluded
        tr_same_set = set(tr_aud["all_same_ts_at_last_fixed_bug_ids"])
        dev_tot = Counter(sp["resolutions"][b.id] for b in sp["train_bugs"])
        dev_rem = Counter(sp["resolutions"][b.id] for b in sp["train_bugs"] if str(b.id) not in tr_same_set)
        devs_losing_all_train_bugs = sum(1 for d, c in dev_tot.items() if dev_rem[d] == 0)

        tot_train_c_same_ts += tr_aud["n_previously_accepted_in_config_c_same_ts"]
        tot_train_all_same_ts += tr_aud["n_any_assignment_at_last_fixed"]
        tot_test_all_same_ts += te_aud["n_any_assignment_at_last_fixed"]
        tot_test_strict_valid += te_aud["n_strict_pre_fixed_valid_human"]

        datasets_out[ds_name] = {
            "dataset_key": key,
            "utc_offset_seconds": utc_off,
            "train_split": tr_aud,
            "test_split": te_aud,
            "developer_population_impact_on_train_split": {
                "train_unique_devs_before": len(dev_tot),
                "train_unique_devs_after_excluding_same_ts": len(dev_rem),
                "train_devs_losing_all_training_bugs": devs_losing_all_train_bugs,
            },
        }

    eclipse_cov = verify_eclipse_msr_coverage(cache.msr_dir)

    return {
        "metadata": {
            "script": "experiments/temporal_eligibility_counterfactual/config_d_assignment_audit.py",
            "version": AUDIT_VERSION,
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "msr_archive_label": REDACTED_MSR_LABEL,
            "elapsed_seconds": round(time.time() - t0, 2),
            **git_prov,
        },
        "input_hashes": input_hashes,
        "mozilla_totals_canonical_splits": {
            "train_previously_accepted_in_config_c_same_ts": tot_train_c_same_ts,
            "train_any_assignment_at_last_fixed": tot_train_all_same_ts,
            "test_any_assignment_at_last_fixed": tot_test_all_same_ts,
            "test_strict_pre_fixed_valid_human": tot_test_strict_valid,
            "test_total_canonical": 600,
        },
        "datasets": datasets_out,
        "eclipse_msr_coverage_verification": eclipse_cov,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict Same-Second Assignment/FIXED Inventory Audit (Access-2026-58588)")
    ap.add_argument("--msr-dir", type=Path, required=True, help="Local raw MSR 2013 Mozilla directory (required; fails closed).")
    ap.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "experiments/temporal_eligibility_counterfactual/same_second_assignment_fixed_inventory.json",
    )
    args = ap.parse_args()

    res = run_same_second_inventory_audit(args.msr_dir)
    txt = json.dumps(res, indent=2)
    leaks = check_privacy_clean(txt)
    if leaks:
        raise RuntimeError(f"Privacy leak detected in same_second_assignment_fixed_inventory.json: {leaks}")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(txt, encoding="utf-8")
    print(f"[OK] Wrote {args.output_json} (sha256={sha256_file(args.output_json)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
