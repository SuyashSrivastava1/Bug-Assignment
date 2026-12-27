"""
src/evaluation/temporal_eligibility.py

Centralized Strict Temporal Eligibility & Opening-Time Field Reconstruction Engine
for Automated Bug Assignment (C-1 & C-2 Scientific Integrity Corrections).

Single source of truth used consistently across:
  - `src/models/assigner.py` (Stage-1 retrieval, WSM-Uniform/WSM-SPW, LTR inference, temporal stats, recency)
  - `src/models/ltr_data_builder.py` (LTR 19-dim / 22-dim training replay)
  - `src/models/alkhazi_ltr.py` (Alkhazi et al. 2020 TF-IDF / Hybrid LTR baseline)
  - `src/evaluation/dataset_utils.py` (canonical split loading & Track 1 vs. Track 2 tagging)
  - `scripts/parse_msr2013.py` (opening-time C-2 metadata reconstruction & sidecar export)
  - `scripts/run_baselines.py` (Popularity, TF-IDF, BM25, SBERT, kNN, SVM, DistilRoBERTa)
  - `scripts/run_stage1_diagnostics.py` (Stage-1 Recall@K and alpha sweeps)
  - `scripts/run_latency_benchmark.py` (end-to-end CPU latency measurement)
  - `scripts/run_all_experiments.py` (canonical single-split, validation, 5-fold CV, ablations, TreeSHAP)

Two strictly segregated dataset tracks:
  - Track 1 (`strict_event_history`, Mozilla Firefox / Mozilla Core / Thunderbird):
      Historical bug `h` is eligible at query timestamp `t_q = created_at(B_new)` iff:
        1. `created_at(h) < t_q`
        2. `resolution.json` history is valid, tie-free, and its latest state strictly `< t_q` is `"FIXED"`
        3. `bug_status.json` history is valid, tie-free, and its latest state strictly `< t_q` is in
           `{"RESOLVED", "VERIFIED", "CLOSED"}`
        4. `assigned_to.json` history establishes an unambiguous non-placeholder human developer
           strictly `< t_q` (and strictly `< t_last_fixed` for training targets; cross-stream
           same-timestamp `assigned_to == FIXED` ties and conflicting ties are excluded fail-closed)
        5. Fix-time duration uses exact as-of-query `(t_fixed_obs(t_q) - opening_ts) / 3600.0`
           (Variant B), never leaking future re-fix or post-resolution edit timestamps.
  - Track 2 (`conservative_csv_changed_proxy_only`, Eclipse IDE static CSV):
      Static CSV lacks raw Bugzilla transition logs (MSR 2013 v02 Eclipse misses 0/200 held-out
      test bugs and 811 late training bugs). Eligibility enforces the clearly labelled conservative
      closure proxy `created_at(h) < t_q AND closed_at(h) < t_q` (CSV `Changed` timestamp),
      explicitly segregated from Track 1 and NEVER claimed to provide equivalent event-history isolation.
"""

from __future__ import annotations

import bisect
import gzip
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants & Sentinels
# ---------------------------------------------------------------------------

CLOSED_STATES = frozenset({"RESOLVED", "VERIFIED", "CLOSED"})
OPEN_STATES = frozenset({"UNCONFIRMED", "NEW", "ASSIGNED", "REOPENED"})
ALL_VALID_STATUSES = CLOSED_STATES | OPEN_STATES

AMBIGUOUS_ASSIGNEE = "__AMBIGUOUS_ASSIGNEE__"
PLACEHOLDER_ASSIGNEE = "__PLACEHOLDER_ASSIGNEE__"
MISSING_ASSIGNEE = "__MISSING_ASSIGNEE__"

AMBIGUOUS_FIELD = "__AMBIGUOUS_FIELD__"
MISSING_FIELD = "__MISSING_FIELD__"

SIDECAR_SCHEMA_VERSION = 1

TRACK_STRICT_EVENT_HISTORY = "strict_event_history"
TRACK_CONSERVATIVE_CSV_PROXY = "conservative_csv_changed_proxy_only"


# ---------------------------------------------------------------------------
# Order-Invariant Event Validation & Joint Piecewise State Machine (C-1)
# ---------------------------------------------------------------------------

def validate_and_group_events_by_timestamp(
    raw_entries: Any,
    *,
    utc_offset: float = 0.0,
    require_valid_status: bool = False,
) -> tuple[str, dict[float, list[str]]]:
    """
    Validate a raw Bugzilla event list (`[{when, what, ...}, ...]`) and group values
    by timestamp WITHOUT relying on JSON array order.

    Returns `(flag, ts_to_values)` where `flag` is one of:
      - `"ok"`: valid non-empty timeline
      - `"missing"`: None or empty list
      - `"incomplete"`: missing keys, None/non-finite timestamp, or empty status string
      - `"malformed"`: wrong types (including bool timestamp) or unrecognized status string
    """
    if raw_entries is None:
        return ("missing", {})
    if not isinstance(raw_entries, list):
        return ("malformed", {})
    if len(raw_entries) == 0:
        return ("missing", {})

    grouped: dict[float, list[str]] = defaultdict(list)
    for item in raw_entries:
        if not isinstance(item, dict):
            return ("malformed", {})
        if "when" not in item or "what" not in item:
            return ("incomplete", {})
        w = item["when"]
        val = item["what"]
        if w is None or val is None:
            return ("incomplete", {})
        if isinstance(w, bool) or not isinstance(w, (int, float)):
            return ("malformed", {})
        ts = float(w)
        if not math.isfinite(ts):
            return ("incomplete", {})
        if not isinstance(val, str):
            return ("malformed", {})
        v_norm = val.strip().upper()
        if require_valid_status:
            if v_norm == "":
                return ("incomplete", {})
            if v_norm not in ALL_VALID_STATUSES:
                return ("malformed", {})
        grouped[ts + float(utc_offset)].append(v_norm)
    return ("ok", dict(grouped))


def build_joint_piecewise_timeline(
    res_grouped: dict[float, list[str]],
    st_grouped: dict[float, list[str]],
) -> dict[str, Any]:
    """
    Reconstruct the order-invariant joint `(resolution, bug_status)` state machine
    across every distinct event timestamp `T_0 < T_1 < ... < T_{m-1}`.

    Under strict `when < query_ts`, the state established at `T_k` governs the
    half-open query interval `(T_k, T_{k+1}]` (with `T_m = +inf`).

    Conflicting equal-timestamp ties inside `resolution` (`>1` distinct values) or
    inside `bug_status` (mixing open and closed states at the same timestamp) mark
    the segment `"ambiguous"` rather than trusting JSON array order.
    """
    res_ident_ties = res_conf_ties = 0
    for vals in res_grouped.values():
        if len(vals) > 1:
            if len(set(vals)) == 1:
                res_ident_ties += 1
            else:
                res_conf_ties += 1

    st_ident_ties = st_same_class_ties = st_conf_ties = 0
    for vals in st_grouped.values():
        if len(vals) > 1:
            u = set(vals)
            if len(u) == 1:
                st_ident_ties += 1
            elif u <= CLOSED_STATES or u <= OPEN_STATES:
                st_same_class_ties += 1
            else:
                st_conf_ties += 1

    all_ts = sorted(set(res_grouped.keys()) | set(st_grouped.keys()))
    cur_res = "NONE"
    cur_st = "OPEN"
    cur_st_raw: set[str] = set()

    segments: list[tuple[float, float, str, str, str, str]] = []
    for idx_t, t in enumerate(all_ts):
        if t in res_grouped:
            u_r = set(res_grouped[t])
            if len(u_r) > 1:
                cur_res = "AMBIGUOUS"
            elif next(iter(u_r)) == "FIXED":
                cur_res = "FIXED"
            else:
                cur_res = "NON_FIXED"

        if t in st_grouped:
            u_s = set(st_grouped[t])
            cur_st_raw = u_s
            if u_s <= CLOSED_STATES:
                cur_st = "CLOSED"
            elif u_s <= OPEN_STATES:
                cur_st = "OPEN"
            else:
                cur_st = "AMBIGUOUS"

        t_next = all_ts[idx_t + 1] if idx_t + 1 < len(all_ts) else float("inf")
        res_only_elig = (
            "ambiguous" if cur_res == "AMBIGUOUS"
            else ("fixed" if cur_res == "FIXED" else "not_fixed")
        )
        if cur_res == "AMBIGUOUS" or cur_st == "AMBIGUOUS":
            joint_elig = "ambiguous"
        elif cur_res == "FIXED" and cur_st == "CLOSED":
            joint_elig = "fixed"
        else:
            joint_elig = "not_fixed"

        segments.append((t, t_next, cur_res, cur_st, res_only_elig, joint_elig))

    return {
        "segments": segments,
        "res_ties": (res_ident_ties, res_conf_ties),
        "st_ties": (st_ident_ties, st_same_class_ties, st_conf_ties),
        "final_res_state": cur_res,
        "final_st_state": cur_st,
        "final_st_raw": sorted(cur_st_raw),
    }


def extract_merged_eligible_intervals(
    created_ts: float,
    segments: list[tuple[float, float, str, str, str, str]],
) -> list[tuple[float, float]]:
    """
    Merge adjacent joint `"fixed"` segments into disjoint half-open intervals `(a, b]`
    clipped below by `created_ts` so `a < query_ts <= b` enforces BOTH
    `created_at < query_ts` AND strictly prior joint completion.
    """
    raw_ivs: list[tuple[float, float]] = []
    for (t_s, t_e, _, _, _, joint_elig) in segments:
        if joint_elig != "fixed":
            continue
        a = max(float(created_ts), float(t_s))
        b = float(t_e)
        if a < b:
            if raw_ivs and raw_ivs[-1][1] == a:
                raw_ivs[-1] = (raw_ivs[-1][0], b)
            else:
                raw_ivs.append((a, b))
    return raw_ivs


# ---------------------------------------------------------------------------
# Order-Invariant `assigned_to` Timeline & Cross-Stream Strict Classifier
# ---------------------------------------------------------------------------

def parse_assigned_to_timeline(
    raw_events: Any,
    *,
    utc_offset: float = 0.0,
) -> dict[str, Any]:
    """
    Parse a single bug's `assigned_to.json` history into an order-invariant
    piecewise timeline. Conflicting equal-timestamp values produce `AMBIGUOUS_ASSIGNEE`;
    empty or placeholder/bot values produce `PLACEHOLDER_ASSIGNEE`.
    """
    if not isinstance(raw_events, list) or len(raw_events) == 0:
        return {
            "status": "missing",
            "times": [],
            "states": [],
            "raw_distinct_at_time": [],
            "conflicting_tie_timestamps": [],
            "identical_tie_timestamps": [],
            "final_value": None,
        }

    by_t: dict[float, list[str]] = defaultdict(list)
    for ev in raw_events:
        if not isinstance(ev, dict) or "when" not in ev or "what" not in ev:
            return {
                "status": "malformed",
                "times": [],
                "states": [],
                "raw_distinct_at_time": [],
                "conflicting_tie_timestamps": [],
                "identical_tie_timestamps": [],
                "final_value": None,
            }
        w_raw = ev["when"]
        if not isinstance(w_raw, (int, float)) or isinstance(w_raw, bool) or not math.isfinite(float(w_raw)):
            return {
                "status": "malformed",
                "times": [],
                "states": [],
                "raw_distinct_at_time": [],
                "conflicting_tie_timestamps": [],
                "identical_tie_timestamps": [],
                "final_value": None,
            }
        t_adj = float(w_raw) + float(utc_offset)
        val_raw = ev["what"]
        val_str = "" if val_raw is None else str(val_raw).strip()
        by_t[t_adj].append(val_str)

    times = sorted(by_t.keys())
    states: list[str] = []
    raw_distinct: list[list[str]] = []
    conflicting_ties: list[float] = []
    identical_ties: list[float] = []

    from src.loaders.base import is_placeholder_assignee

    for t in times:
        vals = by_t[t]
        uniq = sorted(set(vals))
        raw_distinct.append(uniq)
        if len(vals) > 1:
            if len(uniq) > 1:
                conflicting_ties.append(t)
                states.append(AMBIGUOUS_ASSIGNEE)
                continue
            identical_ties.append(t)
        v = uniq[0]
        if is_placeholder_assignee(v, v) or v in ("", "{}"):
            states.append(PLACEHOLDER_ASSIGNEE)
        else:
            states.append(v)

    return {
        "status": "ok",
        "times": times,
        "states": states,
        "raw_distinct_at_time": raw_distinct,
        "conflicting_tie_timestamps": conflicting_ties,
        "identical_tie_timestamps": identical_ties,
        "final_value": states[-1] if states else None,
    }


def eval_assigned_to_at(
    timeline: dict[str, Any],
    query_ts: float,
    *,
    inclusive: bool = False,
) -> str:
    """
    Evaluate observable assignee state at `query_ts`:
      - `inclusive=False` (default): strictly prior (`when < query_ts`).
      - `inclusive=True` (diagnostic audit only): `when <= query_ts`.
    """
    if timeline["status"] != "ok" or not timeline["times"]:
        return MISSING_ASSIGNEE
    times = timeline["times"]
    idx = (bisect.bisect_right(times, query_ts) - 1) if inclusive else (bisect.bisect_left(times, query_ts) - 1)
    if idx < 0:
        return MISSING_ASSIGNEE
    return timeline["states"][idx]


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

    NEVER assumes ordering between `assigned_to.json` and `resolution.json` when
    timestamps are equal (`when == t_last_fixed`). Accepts ONLY:
      - `1_strict_unambiguous_pre_fixed`
      - `2_strict_pre_fixed_reverted_same_human`
    as strictly valid pre-FIXED human resolvers (`is_strict_pre_fixed_resolver_valid=True`).
    """
    tl = parse_assigned_to_timeline(raw_assigned_events, utc_offset=utc_offset)
    base_fail = {
        "category": "6_missing_or_malformed_history",
        "timeline": tl,
        "t_first_fixed": None,
        "t_last_fixed": None,
        "fix_timestamps": [],
        "at_last_fixed_lt": MISSING_ASSIGNEE,
        "has_assignment_event_at_last_fixed": False,
        "earlier_fixed_same_ts_timestamps": [],
        "has_conflicting_events_at_last_fixed": False,
        "has_post_fixed_change": False,
        "final_value": tl["final_value"],
        "is_ambiguous_cross_stream_same_ts": False,
        "is_strict_pre_fixed_resolver_valid": False,
        "strict_resolver_email": None,
        "failure_reason": None,
    }

    if tl["status"] != "ok":
        base_fail["failure_reason"] = f"assigned_to_{tl['status']}"
        return base_fail

    rf, rg = validate_and_group_events_by_timestamp(
        raw_resolution_events, utc_offset=utc_offset, require_valid_status=False
    )
    if rf != "ok":
        base_fail["failure_reason"] = f"resolution_{rf}"
        return base_fail

    if any(len(set(vals)) > 1 for vals in rg.values()):
        base_fail["failure_reason"] = "conflicting_resolution_tie"
        return base_fail

    if raw_status_events is not None:
        sf, sg = validate_and_group_events_by_timestamp(
            raw_status_events, utc_offset=utc_offset, require_valid_status=True
        )
        if sf != "ok":
            base_fail["failure_reason"] = f"bug_status_{sf}"
            return base_fail
        tl_rs = build_joint_piecewise_timeline(rg, sg)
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

    raw_at_last_fix = [
        "" if e.get("what") is None else str(e.get("what")).strip()
        for e in raw_assigned_events
        if isinstance(e, dict)
        and isinstance(e.get("when"), (int, float))
        and not isinstance(e.get("when"), bool)
        and (float(e["when"]) + float(utc_offset)) == t_last_fix
    ]
    uniq_at_last_fix = sorted(set(raw_at_last_fix))
    has_asgn_at_last_fix = len(raw_at_last_fix) > 0
    has_conflict_at_last_fix = len(uniq_at_last_fix) > 1

    times_set = set(tl["times"])
    earlier_fix_same_ts = [ft for ft in fix_times[:-1] if ft in times_set]

    at_fix_lt = eval_assigned_to_at(tl, t_last_fix, inclusive=False)
    at_fix_le = eval_assigned_to_at(tl, t_last_fix, inclusive=True)
    has_post_fixed = any(t > t_last_fix for t in tl["times"])
    has_conflict_at_or_after_fix = any(t >= t_last_fix for t in tl["conflicting_tie_timestamps"])
    final_val = tl["final_value"]

    final_matches_csv = (final_val == csv_assignee) if csv_assignee is not None else True
    ref_human = csv_assignee if csv_assignee is not None else final_val
    ref_is_human = ref_human not in (None, AMBIGUOUS_ASSIGNEE, PLACEHOLDER_ASSIGNEE, MISSING_ASSIGNEE, "")

    failure_reason: str | None = None
    if (
        has_conflict_at_last_fix
        or has_conflict_at_or_after_fix
        or at_fix_lt == AMBIGUOUS_ASSIGNEE
        or at_fix_le == AMBIGUOUS_ASSIGNEE
        or final_val == AMBIGUOUS_ASSIGNEE
    ):
        cat = "5_conflicting_tie_at_or_after_fixed"
    elif not final_matches_csv or not ref_is_human:
        cat = "6_missing_or_malformed_history"
        failure_reason = "final_mismatch_or_non_human_final"
    elif has_asgn_at_last_fix:
        cat = "4b_same_timestamp_assignment_fixed_ambiguous"
    elif at_fix_lt in (PLACEHOLDER_ASSIGNEE, MISSING_ASSIGNEE):
        cat = "3_post_fixed_placeholder_to_human"
    elif not has_post_fixed and at_fix_lt == ref_human:
        cat = "1_strict_unambiguous_pre_fixed"
    elif has_post_fixed and at_fix_lt == ref_human:
        cat = "2_strict_pre_fixed_reverted_same_human"
    else:
        cat = "4_post_fixed_human_to_other_human"

    is_strict_valid = cat in ("1_strict_unambiguous_pre_fixed", "2_strict_pre_fixed_reverted_same_human")

    return {
        "category": cat,
        "timeline": tl,
        "t_first_fixed": t_first_fix,
        "t_last_fixed": t_last_fix,
        "fix_timestamps": fix_times,
        "at_last_fixed_lt": at_fix_lt,
        "has_assignment_event_at_last_fixed": has_asgn_at_last_fix,
        "earlier_fixed_same_ts_timestamps": earlier_fix_same_ts,
        "has_conflicting_events_at_last_fixed": has_conflict_at_last_fix,
        "has_post_fixed_change": has_post_fixed,
        "final_value": final_val,
        "is_ambiguous_cross_stream_same_ts": (cat == "4b_same_timestamp_assignment_fixed_ambiguous") or (
            cat == "5_conflicting_tie_at_or_after_fixed" and has_asgn_at_last_fix
        ),
        "is_strict_pre_fixed_resolver_valid": is_strict_valid,
        "strict_resolver_email": at_fix_lt if is_strict_valid else None,
        "failure_reason": failure_reason,
    }


# ---------------------------------------------------------------------------
# Strict C-2 Opening-Time Field Reconstruction
# ---------------------------------------------------------------------------

def extract_opening_field_value(
    raw_events: Any,
    opening_ts: int | float,
) -> tuple[str, str]:
    """
    Reconstruct a Bugzilla field's value strictly at `opening_ts` from its raw
    field-history list `[{when, what, ...}, ...]`.

    - `when > opening_ts` is post-opening and strictly excluded.
    - `when < opening_ts` is flagged `"pre_opening_anomaly"`.
    - `>1` distinct values at `opening_ts` returns `("ambiguous_tie_at_opening", AMBIGUOUS_FIELD)`.
    - Empty literal `""` at `opening_ts` returns `("empty_at_opening", "")`.
    """
    if not isinstance(raw_events, list) or len(raw_events) == 0:
        return "missing_history", MISSING_FIELD

    at_open: list[str] = []
    has_pre_open = False
    for ev in raw_events:
        if not isinstance(ev, dict) or "when" not in ev or "what" not in ev:
            return "malformed_history", MISSING_FIELD
        w = ev["when"]
        if not isinstance(w, (int, float)) or isinstance(w, bool) or not math.isfinite(float(w)):
            return "malformed_history", MISSING_FIELD
        val = "" if ev["what"] is None else str(ev["what"]).strip()
        if float(w) < float(opening_ts):
            has_pre_open = True
        elif float(w) == float(opening_ts):
            at_open.append(val)

    if has_pre_open:
        return "pre_opening_anomaly", AMBIGUOUS_FIELD
    if not at_open:
        return "no_event_at_opening", MISSING_FIELD

    uniq = sorted(set(at_open))
    if len(uniq) > 1:
        return "ambiguous_tie_at_opening", AMBIGUOUS_FIELD

    v0 = uniq[0]
    if v0 == "":
        return "empty_at_opening", ""
    return "ok", v0


# ---------------------------------------------------------------------------
# Per-Bug Serializable Temporal Record Builder & Sidecar I/O
# ---------------------------------------------------------------------------

def _inf_to_none(v: float) -> float | None:
    return None if not math.isfinite(v) else float(v)


def _none_to_inf(v: float | None) -> float:
    return float("inf") if v is None else float(v)


def build_bug_temporal_record(
    opening_ts: float,
    raw_resolution_events: Any,
    raw_status_events: Any,
    raw_assigned_events: Any,
    *,
    csv_assignee: str | None = None,
    utc_offset: float = 0.0,
    require_final_joint_fixed: bool = False,
) -> dict[str, Any]:
    """
    Build the exact, compact, JSON-serializable C-1 temporal record for a single bug
    from its raw `resolution`, `bug_status`, and `assigned_to` event histories.

    Note: `require_final_joint_fixed=False` allows historical bugs that were FIXED
    for a finite window and later reopened to remain eligible strictly inside their
    prior closed window(s) and ineligible once reopened (while never being admitted
    if their history is missing, malformed, or tie-ambiguous).
    """
    if not math.isfinite(float(opening_ts)) or float(opening_ts) <= 0.0:
        return {
            "eligible_intervals": [],
            "assigned_times": [],
            "assigned_emails": [],
            "blocked_intervals": [],
            "fix_time_segments": [],
            "strict_resolver_valid": False,
            "strict_resolver_email": None,
            "assignment_category": "6_missing_or_malformed_history",
            "has_invalid_or_missing_history": True,
            "has_ambiguous_tie": False,
        }

    open_adj = float(opening_ts) + float(utc_offset)
    rf, rg = validate_and_group_events_by_timestamp(
        raw_resolution_events, utc_offset=utc_offset, require_valid_status=False
    )
    sf, sg = validate_and_group_events_by_timestamp(
        raw_status_events, utc_offset=utc_offset, require_valid_status=True
    )
    if rf != "ok" or sf != "ok":
        return {
            "eligible_intervals": [],
            "assigned_times": [],
            "assigned_emails": [],
            "blocked_intervals": [],
            "fix_time_segments": [],
            "strict_resolver_valid": False,
            "strict_resolver_email": None,
            "assignment_category": "6_missing_or_malformed_history",
            "has_invalid_or_missing_history": True,
            "has_ambiguous_tie": False,
        }

    tl_rs = build_joint_piecewise_timeline(rg, sg)
    has_rs_tie = (tl_rs["res_ties"][1] > 0) or (tl_rs["st_ties"][2] > 0)

    # Joint eligible intervals (a, b] where a >= open_adj
    elig_ivs = extract_merged_eligible_intervals(open_adj, tl_rs["segments"])

    # Exact Variant B fix-time segments: latest FIXED <= s_t per eligible segment
    fix_ts_list = sorted(
        t for t, vals in rg.items() if len(set(vals)) == 1 and vals[0] == "FIXED"
    )
    ft_segments: list[list[float | None]] = []
    if not has_rs_tie and fix_ts_list and elig_ivs:
        any_neg = False
        tmp_segs: list[list[float | None]] = []
        for s_t, e_t in elig_ivs:
            le_fixes = [ft for ft in fix_ts_list if ft <= s_t]
            t_fix_obs = le_fixes[-1] if le_fixes else s_t
            dur_h = (t_fix_obs - open_adj) / 3600.0
            if dur_h < 0.0:
                any_neg = True
                break
            tmp_segs.append([float(s_t), _inf_to_none(e_t), round(float(max(0.0, dur_h)), 6)])
        if not any_neg:
            ft_segments = tmp_segs

    # Strict assignment history classification (order-invariant, zero inclusive=True bias)
    cls = classify_bug_assignment_history_strict(
        raw_assigned_events,
        raw_resolution_events,
        csv_assignee,
        raw_status_events=raw_status_events if require_final_joint_fixed else None,
        opening_ts=open_adj,
        utc_offset=utc_offset,
    )
    asgn_tl = cls["timeline"]
    has_asgn_tie = bool(asgn_tl.get("conflicting_tie_timestamps"))

    # If bug has a conflicting resolution/status tie OR missing/malformed assigned_to, fail closed
    if has_rs_tie or asgn_tl["status"] != "ok":
        return {
            "eligible_intervals": [],
            "assigned_times": [],
            "assigned_emails": [],
            "blocked_intervals": [],
            "fix_time_segments": [],
            "strict_resolver_valid": False,
            "strict_resolver_email": None,
            "assignment_category": cls["category"],
            "has_invalid_or_missing_history": asgn_tl["status"] != "ok",
            "has_ambiguous_tie": has_rs_tie or has_asgn_tie,
        }

    # Build blocked intervals for cross-stream same-second (assigned_to == FIXED) ties
    # AND post-FIXED placeholder-to-human attributions (Category 3):
    # - A bug whose assignment occurred at the exact same second as FIXED cannot establish
    #   cross-stream ordering and must not leak a developer identity during that closed window.
    # - A bug still assigned to a placeholder strictly before FIXED and only given a human
    #   assignee strictly after FIXED must not falsely credit that post-FIXED caretaker.
    times_set = set(asgn_tl["times"])
    blocked_ivs: list[list[float | None]] = []
    for idx_f, ft in enumerate(fix_ts_list):
        if ft in times_set:
            next_ft = fix_ts_list[idx_f + 1] if (idx_f + 1) < len(fix_ts_list) else float("inf")
            blocked_ivs.append([float(ft), _inf_to_none(next_ft)])
    if cls["category"] == "3_post_fixed_placeholder_to_human" and cls["t_last_fixed"] is not None:
        blocked_ivs.append([float(cls["t_last_fixed"]), None])

    # Encode human emails vs None (placeholder / ambiguous)
    assigned_emails: list[str | None] = [
        None if st in (AMBIGUOUS_ASSIGNEE, PLACEHOLDER_ASSIGNEE, MISSING_ASSIGNEE, "") else st
        for st in asgn_tl["states"]
    ]

    return {
        "eligible_intervals": [[float(a), _inf_to_none(b)] for a, b in elig_ivs],
        "assigned_times": [float(t) for t in asgn_tl["times"]],
        "assigned_emails": assigned_emails,
        "blocked_intervals": blocked_ivs,
        "fix_time_segments": ft_segments,
        "strict_resolver_valid": bool(cls["is_strict_pre_fixed_resolver_valid"]),
        "strict_resolver_email": cls["strict_resolver_email"],
        "assignment_category": cls["category"],
        "has_invalid_or_missing_history": False,
        "has_ambiguous_tie": has_rs_tie or has_asgn_tie or bool(cls["is_ambiguous_cross_stream_same_ts"]),
    }


def save_temporal_sidecar(
    path: str | Path,
    dataset_key: str,
    records_by_bug_id: dict[str, dict[str, Any]],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """
    Save compact deterministic gzipped per-bug temporal event sidecar (`temporal_events.json.gz`).
    Deduplicates developer emails into an indexed `email_table` for small repository footprint.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    email_set: set[str] = set()
    for rec in records_by_bug_id.values():
        for em in rec.get("assigned_emails", []):
            if em is not None:
                email_set.add(em)
        sre = rec.get("strict_resolver_email")
        if sre is not None:
            email_set.add(sre)

    email_table = sorted(email_set)
    em_to_idx = {em: i for i, em in enumerate(email_table)}

    compact_bugs: dict[str, list[Any]] = {}
    for bid in sorted(records_by_bug_id.keys(), key=lambda x: (int(x) if x.isdigit() else 0, x)):
        rec = records_by_bug_id[bid]
        em_idxs = [em_to_idx[em] if em is not None else -1 for em in rec["assigned_emails"]]
        sre = rec.get("strict_resolver_email")
        sre_idx = em_to_idx[sre] if sre is not None else -1
        # Compact positional encoding per bug:
        # [elig_ivs, asgn_times, asgn_em_idxs, blocked_ivs, ft_segs, strict_valid_int, sre_idx]
        compact_bugs[str(bid)] = [
            rec["eligible_intervals"],
            rec["assigned_times"],
            em_idxs,
            rec["blocked_intervals"],
            rec["fix_time_segments"],
            1 if rec["strict_resolver_valid"] else 0,
            sre_idx,
        ]

    payload = {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "dataset_key": dataset_key,
        "track": TRACK_STRICT_EVENT_HISTORY,
        "metadata": metadata or {},
        "email_table": email_table,
        "bugs": compact_bugs,
    }
    raw_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=False).encode("utf-8")
    with open(path, "wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=9, mtime=0) as gz:
            gz.write(raw_bytes)
    return path


def load_temporal_sidecar(path: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load compact gzipped per-bug temporal event sidecar into full `records_by_bug_id` dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Fail-closed: required temporal event sidecar missing at '{path}'. "
            "Regenerate with `python scripts/parse_msr2013.py --msr-dir <MSR2013_MOZILLA_DIR>`."
        )
    with gzip.open(path, "rb") as gz:
        payload = json.loads(gz.read().decode("utf-8"))

    if payload.get("schema_version") != SIDECAR_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported temporal sidecar schema_version={payload.get('schema_version')!r} in '{path}'"
        )
    email_table: list[str] = payload["email_table"]
    records: dict[str, dict[str, Any]] = {}
    for bid, row in payload["bugs"].items():
        elig_ivs, asgn_times, em_idxs, blocked_ivs, ft_segs, strict_valid_int, sre_idx = row
        records[str(bid)] = {
            "eligible_intervals": elig_ivs,
            "assigned_times": asgn_times,
            "assigned_emails": [email_table[i] if i >= 0 else None for i in em_idxs],
            "blocked_intervals": blocked_ivs,
            "fix_time_segments": ft_segs,
            "strict_resolver_valid": bool(strict_valid_int),
            "strict_resolver_email": email_table[sre_idx] if sre_idx >= 0 else None,
            "has_invalid_or_missing_history": False,
            "has_ambiguous_tie": False,
        }
    meta = {
        "schema_version": payload["schema_version"],
        "dataset_key": payload.get("dataset_key"),
        "track": payload.get("track", TRACK_STRICT_EVENT_HISTORY),
        "n_records": len(records),
        **payload.get("metadata", {}),
    }
    return records, meta


# ---------------------------------------------------------------------------
# Centralized Runtime Temporal Eligibility Context (Used Everywhere!)
# ---------------------------------------------------------------------------

@dataclass
class TemporalEligibilityContext:
    """
    Vectorized, single-source-of-truth temporal eligibility, developer-identity,
    and fix-time context for a specific ordered list of historical bugs `bugs`.

    Used identically across `BugAssigner`, `LTRDataBuilder`, `AlkhaziLTRBaseline`,
    retrieval baselines, batch classifiers, Stage-1 Recall@K, and latency benchmarks.
    """

    dataset_key: str
    track: str
    eligibility_basis: str
    n_bugs: int
    bug_ids: list[str]
    created_at: np.ndarray
    closed_at: np.ndarray

    # Completion-time eligibility intervals
    simple_enter_ts: np.ndarray
    complex_intervals: dict[int, list[tuple[float, float]]]

    # As-of-query developer identity
    static_dev_ids: np.ndarray
    static_valid_from: np.ndarray
    dynamic_timelines: dict[int, tuple[list[float], list[int]]]
    blocked_intervals: dict[int, list[tuple[float, float]]]
    target_valid_mask: np.ndarray

    # As-of-query fix-time duration (hours)
    static_ft_hours: np.ndarray
    static_ft_valid: np.ndarray
    dynamic_ft_segments: dict[int, list[tuple[float, float, float]]]
    default_fix_time_hours: float

    # Per-developer candidate bug index maps (covering ALL bugs ever attributed to dev)
    bug_comp_id: np.ndarray
    bug_prod_id: np.ndarray
    comp_to_id: dict[str, int]
    prod_to_id: dict[str, int]
    dev_idx_arr: dict[int, np.ndarray]
    dev_created_arr: dict[int, np.ndarray]
    dev_comp_arr: dict[int, np.ndarray]
    dev_prod_arr: dict[int, np.ndarray]

    # Provenance & slicing backing store
    email_to_dev_id: dict[str, int] = field(default_factory=dict)
    dev_id_to_email: dict[int, str] = field(default_factory=dict)
    auxiliary_dev_ids: list[int] = field(default_factory=list)
    _source_records: dict[str, dict[str, Any]] | None = field(default=None, repr=False)
    n_excluded_or_invalid: int = 0
    n_complex_interval_bugs: int = 0
    n_dynamic_assignee_bugs: int = 0
    n_blocked_same_ts_bugs: int = 0

    # --- Core Query-Time Resolution ---

    def base_eligible_mask(self, query_ts: float, exclude_idx: int | None = None) -> np.ndarray:
        """Return exact boolean mask of bugs satisfying completion-time eligibility strictly `< query_ts`."""
        mask = self.simple_enter_ts < query_ts
        if self.complex_intervals:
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

    def resolve_at(
        self,
        query_ts: float,
        exclude_idx: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Return `(obs_dev_ids, effective_elig_mask, ft_valid_mask, ft_hours)` strictly at `query_ts`:
          - `obs_dev_ids[i]`: observable human developer ID strictly `< query_ts` (`-1` if ineligible/blocked/placeholder/ambiguous)
          - `effective_elig_mask[i]`: `obs_dev_ids[i] > 0`
          - `ft_valid_mask[i]`, `ft_hours[i]`: exact as-of-query fix-time duration (hours)
        """
        base_elig = self.base_eligible_mask(query_ts, exclude_idx=exclude_idx)
        obs_dev_ids = np.full(self.n_bugs, -1, dtype=np.int64)

        static_ok = base_elig & (self.static_dev_ids > 0) & (self.static_valid_from < query_ts)
        obs_dev_ids[static_ok] = self.static_dev_ids[static_ok]

        if self.dynamic_timelines:
            for idx, (times, dids) in self.dynamic_timelines.items():
                if not base_elig[idx]:
                    continue
                pos = bisect.bisect_left(times, query_ts) - 1
                if pos >= 0:
                    obs_dev_ids[idx] = dids[pos]

        if self.blocked_intervals:
            for idx, ivs in self.blocked_intervals.items():
                if obs_dev_ids[idx] <= 0:
                    continue
                for t_s, t_e in ivs:
                    if t_s < query_ts <= t_e:
                        obs_dev_ids[idx] = -1
                        break

        eff_elig = obs_dev_ids > 0

        ft_valid = eff_elig & self.static_ft_valid
        ft_hours = self.static_ft_hours.copy()
        if self.dynamic_ft_segments:
            for idx, segs in self.dynamic_ft_segments.items():
                if not eff_elig[idx]:
                    continue
                found = False
                for s_t, e_t, dur in segs:
                    if s_t < query_ts <= e_t:
                        ft_valid[idx] = True
                        ft_hours[idx] = dur
                        found = True
                        break
                if not found:
                    ft_valid[idx] = False
                    ft_hours[idx] = np.nan

        return obs_dev_ids, eff_elig, ft_valid, ft_hours

    def eligible_mask(self, query_ts: float, exclude_idx: int | None = None) -> np.ndarray:
        """Return effective boolean eligibility mask (completion-time + valid observable developer)."""
        _, eff_elig, _, _ = self.resolve_at(query_ts, exclude_idx=exclude_idx)
        return eff_elig

    def is_target_valid(self, idx: int) -> bool:
        """Whether historical bug `idx` has a valid non-ambiguous training target."""
        return bool(0 <= idx < self.n_bugs and self.target_valid_mask[idx])

    def get_dev_stats(
        self,
        did: int,
        query_comp: str,
        query_prod: str,
        query_ts: float,
        obs_dev_ids: np.ndarray,
        ft_valid_mask: np.ndarray,
        ft_hours: np.ndarray,
    ) -> tuple[np.ndarray, float, float, float, bool, float, float, float, float, float]:
        """
        Compute exact developer temporal attributes strictly over historical bugs
        whose observable developer strictly before `query_ts` is `did`.

        Returns:
          (valid_indices, experience, mean_fix_time, domain_skill, comp_match,
           comp_cnt, prod_cnt, recent_30d, recent_90d, recency_days)
        """
        idx_arr = self.dev_idx_arr.get(did)
        if idx_arr is None or len(idx_arr) == 0:
            return (
                np.empty(0, dtype=np.int32),
                0.0,
                self.default_fix_time_hours,
                50.0,
                False,
                0.0,
                0.0,
                0.0,
                0.0,
                3650.0,
            )

        v_sub = (obs_dev_ids[idx_arr] == did)
        valid_indices = idx_arr[v_sub]
        exp = float(len(valid_indices))

        f_sub = v_sub & ft_valid_mask[idx_arr]
        if f_sub.any():
            ft = float(ft_hours[idx_arr[f_sub]].mean())
        else:
            ft = self.default_fix_time_hours

        q_comp_clean = (query_comp or "").strip()
        q_prod_clean = (query_prod or "").strip()
        q_cid = self.comp_to_id.get(q_comp_clean, -1) if q_comp_clean else -1
        q_pid = self.prod_to_id.get(q_prod_clean, -1) if q_prod_clean else -1

        if len(valid_indices) > 0:
            v_comps = self.dev_comp_arr[did][v_sub]
            non_empty_comps = v_comps[v_comps >= 0]
            n_comps = int(len(np.unique(non_empty_comps))) if len(non_empty_comps) > 0 else 0
            ds = min(100.0, 50.0 + n_comps * 10.0)
            comp_cnt = float(np.sum(v_comps == q_cid)) if q_cid >= 0 else 0.0
            comp_match = comp_cnt > 0.0

            v_prods = self.dev_prod_arr[did][v_sub]
            prod_cnt = float(np.sum(v_prods == q_pid)) if q_pid >= 0 else 0.0

            v_cr = self.dev_created_arr[did][v_sub]
            if math.isfinite(query_ts):
                c30 = float(np.sum(v_cr >= query_ts - 30.0 * 86400.0))
                c90 = float(np.sum(v_cr >= query_ts - 90.0 * 86400.0))
                recency_days = max(0.0, (query_ts - float(v_cr.max())) / 86400.0)
            else:
                c30 = exp
                c90 = exp
                recency_days = 0.0
        else:
            ds = 50.0
            comp_cnt = 0.0
            comp_match = False
            prod_cnt = 0.0
            c30 = 0.0
            c90 = 0.0
            recency_days = 3650.0

        return (valid_indices, exp, ft, ds, comp_match, comp_cnt, prod_cnt, c30, c90, recency_days)

    def filter_batch_training_at(
        self,
        train_bugs: list,
        t_split: float,
    ) -> tuple[list, dict, np.ndarray]:
        """
        Return strictly eligible `(batch_bugs, batch_resolutions, batch_indices)` at
        split boundary `t_split = min(eval_bugs.created_at)` for batch classifiers
        (SVM, DistilRoBERTa) and static developer profiles.
        """
        obs_tsplit, elig_tsplit, _, _ = self.resolve_at(float(t_split))
        batch_indices = np.where(elig_tsplit)[0]
        batch_bugs = [train_bugs[int(i)] for i in batch_indices]
        batch_res = {train_bugs[int(i)].id: int(obs_tsplit[int(i)]) for i in batch_indices}
        return batch_bugs, batch_res, batch_indices

    def slice_for_bugs(
        self,
        sub_bugs: list,
        resolutions: dict,
        id_to_name: dict[int, str],
    ) -> "TemporalEligibilityContext":
        """Build an identical-policy TemporalEligibilityContext for any chronological subset `sub_bugs`."""
        if self._source_records is not None and self.track == TRACK_STRICT_EVENT_HISTORY:
            return TemporalEligibilityContext.from_records(
                self.dataset_key,
                sub_bugs,
                resolutions,
                id_to_name,
                self._source_records,
                eligibility_basis=self.eligibility_basis,
            )
        return TemporalEligibilityContext.from_conservative_closure_proxy(
            self.dataset_key,
            sub_bugs,
            resolutions,
            id_to_name,
            track=self.track,
            eligibility_basis=self.eligibility_basis,
        )

    def summary_dict(self) -> dict[str, Any]:
        return {
            "dataset_key": self.dataset_key,
            "track": self.track,
            "eligibility_basis": self.eligibility_basis,
            "n_bugs": self.n_bugs,
            "n_target_valid_bugs": int(self.target_valid_mask.sum()),
            "n_excluded_or_invalid_bugs": self.n_excluded_or_invalid,
            "n_complex_interval_bugs": self.n_complex_interval_bugs,
            "n_dynamic_assignee_bugs": self.n_dynamic_assignee_bugs,
            "n_blocked_same_ts_bugs": self.n_blocked_same_ts_bugs,
            "n_auxiliary_historical_devs": len(self.auxiliary_dev_ids),
            "default_fix_time_hours": round(float(self.default_fix_time_hours), 4),
        }

    # --- Builders ---

    @classmethod
    def _build_comp_prod_and_dev_maps(
        cls,
        bugs: list,
        dev_possible_idxs: dict[int, set[int]],
        created_at: np.ndarray,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        dict[str, int],
        dict[str, int],
        dict[int, np.ndarray],
        dict[int, np.ndarray],
        dict[int, np.ndarray],
        dict[int, np.ndarray],
    ]:
        n = len(bugs)
        comp_to_id: dict[str, int] = {}
        prod_to_id: dict[str, int] = {}
        bug_comp_id = np.full(n, -1, dtype=np.int32)
        bug_prod_id = np.full(n, -1, dtype=np.int32)

        for i, b in enumerate(bugs):
            c = (getattr(b, "module", "") or "").strip()
            if c:
                cid = comp_to_id.get(c)
                if cid is None:
                    cid = len(comp_to_id)
                    comp_to_id[c] = cid
                bug_comp_id[i] = cid
            p = (getattr(b, "product", "") or "").strip()
            if p:
                pid = prod_to_id.get(p)
                if pid is None:
                    pid = len(prod_to_id)
                    prod_to_id[p] = pid
                bug_prod_id[i] = pid

        dev_idx_arr: dict[int, np.ndarray] = {}
        dev_created_arr: dict[int, np.ndarray] = {}
        dev_comp_arr: dict[int, np.ndarray] = {}
        dev_prod_arr: dict[int, np.ndarray] = {}
        for did, idx_set in dev_possible_idxs.items():
            arr = np.array(sorted(idx_set), dtype=np.int32)
            dev_idx_arr[did] = arr
            dev_created_arr[did] = created_at[arr]
            dev_comp_arr[did] = bug_comp_id[arr]
            dev_prod_arr[did] = bug_prod_id[arr]

        return (
            bug_comp_id,
            bug_prod_id,
            comp_to_id,
            prod_to_id,
            dev_idx_arr,
            dev_created_arr,
            dev_comp_arr,
            dev_prod_arr,
        )

    @classmethod
    def from_records(
        cls,
        dataset_key: str,
        bugs: list,
        resolutions: dict,
        id_to_name: dict[int, str],
        records_by_bug_id: dict[str, dict[str, Any]],
        *,
        eligibility_basis: str | None = None,
    ) -> "TemporalEligibilityContext":
        """Build a Track 1 (`strict_event_history`) context from pre-parsed per-bug temporal records."""
        n = len(bugs)
        bug_ids = [str(b.id) for b in bugs]
        cr = np.array([float(getattr(b, "created_at", 0.0)) for b in bugs], dtype=np.float64)
        cl = np.array([float(getattr(b, "closed_at", 0.0)) for b in bugs], dtype=np.float64)

        email_to_id: dict[str, int] = {name: int(did) for did, name in id_to_name.items()}
        dev_id_to_email: dict[int, str] = {int(did): name for did, name in id_to_name.items()}
        next_aux_id = (max(dev_id_to_email.keys()) + 1) if dev_id_to_email else 1
        aux_ids: list[int] = []

        def _map_email(em: str | None) -> int:
            nonlocal next_aux_id
            if em is None or em == "":
                return -1
            if em in email_to_id:
                return email_to_id[em]
            did = next_aux_id
            next_aux_id += 1
            email_to_id[em] = did
            dev_id_to_email[did] = em
            aux_ids.append(did)
            return did

        simple_enter = np.full(n, np.inf, dtype=np.float64)
        complex_ivs: dict[int, list[tuple[float, float]]] = {}
        static_dev_ids = np.full(n, -1, dtype=np.int64)
        static_valid_from = np.full(n, np.inf, dtype=np.float64)
        dynamic_timelines: dict[int, tuple[list[float], list[int]]] = {}
        blocked_ivs: dict[int, list[tuple[float, float]]] = {}
        target_valid = np.zeros(n, dtype=bool)

        static_ft = np.full(n, np.nan, dtype=np.float64)
        static_ft_valid = np.zeros(n, dtype=bool)
        dynamic_ft_segs: dict[int, list[tuple[float, float, float]]] = {}
        median_pool: list[float] = []
        dev_possible_idxs: dict[int, set[int]] = defaultdict(set)

        n_excluded = 0

        for i, b in enumerate(bugs):
            bid = str(b.id)
            rec = records_by_bug_id.get(bid)
            if rec is None or rec.get("has_invalid_or_missing_history", False):
                n_excluded += 1
                continue

            # Target validity for LTR/Alkhazi training replay
            target_valid[i] = bool(rec.get("strict_resolver_valid", False)) and (b.id in resolutions)

            # Completion intervals
            raw_ivs = rec.get("eligible_intervals", [])
            if not raw_ivs or not math.isfinite(cr[i]) or cr[i] <= 0.0:
                n_excluded += 1
                continue

            ivs: list[tuple[float, float]] = [(float(a), _none_to_inf(b_end)) for a, b_end in raw_ivs]
            if len(ivs) == 1 and not math.isfinite(ivs[0][1]):
                simple_enter[i] = ivs[0][0]
            else:
                complex_ivs[i] = ivs

            # As-of-query developer timeline
            asgn_times = [float(t) for t in rec.get("assigned_times", [])]
            mapped_ids = [_map_email(em) for em in rec.get("assigned_emails", [])]
            pos_ids = [d for d in mapped_ids if d > 0]
            if not asgn_times or not pos_ids:
                # No human developer ever assigned -> ineligible for developer attribution
                simple_enter[i] = np.inf
                complex_ivs.pop(i, None)
                n_excluded += 1
                continue

            first_pos = next(k for k, d in enumerate(mapped_ids) if d > 0)
            first_did = mapped_ids[first_pos]
            if all(d == first_did for d in mapped_ids[first_pos:]):
                static_dev_ids[i] = first_did
                static_valid_from[i] = asgn_times[first_pos]
                dev_possible_idxs[first_did].add(i)
            else:
                static_dev_ids[i] = 0
                dynamic_timelines[i] = (asgn_times, mapped_ids)
                for d in pos_ids:
                    dev_possible_idxs[d].add(i)

            # Cross-stream same-second blocked intervals
            raw_blk = rec.get("blocked_intervals", [])
            if raw_blk:
                blocked_ivs[i] = [(float(s), _none_to_inf(e)) for s, e in raw_blk]

            # Variant B exact as-of-query fix-time segments
            raw_ft = rec.get("fix_time_segments", [])
            if raw_ft:
                ft_segs = [(float(s), _none_to_inf(e), float(d)) for s, e, d in raw_ft]
                if len(ft_segs) == 1 and not math.isfinite(ft_segs[0][1]):
                    static_ft[i] = ft_segs[0][2]
                    static_ft_valid[i] = True
                    if ft_segs[0][2] > 0.0:
                        median_pool.append(ft_segs[0][2])
                else:
                    dynamic_ft_segs[i] = ft_segs
                    if ft_segs[-1][2] > 0.0:
                        median_pool.append(ft_segs[-1][2])

        default_ft = float(np.median(median_pool)) if median_pool else 24.0
        (
            bug_comp_id,
            bug_prod_id,
            comp_to_id,
            prod_to_id,
            dev_idx_arr,
            dev_created_arr,
            dev_comp_arr,
            dev_prod_arr,
        ) = cls._build_comp_prod_and_dev_maps(bugs, dev_possible_idxs, cr)

        basis = eligibility_basis or (
            "strict_event_history (created_at < query_ts AND latest_resolution(when < query_ts) == FIXED "
            "AND latest_bug_status(when < query_ts) in {RESOLVED, VERIFIED, CLOSED} AND "
            "assigned_to(when < query_ts) is unambiguous human excluding cross-stream same-second "
            "assigned_to==FIXED ties; Variant B exact as-of-query FIXED - opening fix_time)"
        )
        return cls(
            dataset_key=dataset_key,
            track=TRACK_STRICT_EVENT_HISTORY,
            eligibility_basis=basis,
            n_bugs=n,
            bug_ids=bug_ids,
            created_at=cr,
            closed_at=cl,
            simple_enter_ts=simple_enter,
            complex_intervals=complex_ivs,
            static_dev_ids=static_dev_ids,
            static_valid_from=static_valid_from,
            dynamic_timelines=dynamic_timelines,
            blocked_intervals=blocked_ivs,
            target_valid_mask=target_valid,
            static_ft_hours=static_ft,
            static_ft_valid=static_ft_valid,
            dynamic_ft_segments=dynamic_ft_segs,
            default_fix_time_hours=default_ft,
            bug_comp_id=bug_comp_id,
            bug_prod_id=bug_prod_id,
            comp_to_id=comp_to_id,
            prod_to_id=prod_to_id,
            dev_idx_arr=dev_idx_arr,
            dev_created_arr=dev_created_arr,
            dev_comp_arr=dev_comp_arr,
            dev_prod_arr=dev_prod_arr,
            email_to_dev_id=email_to_id,
            dev_id_to_email=dev_id_to_email,
            auxiliary_dev_ids=aux_ids,
            _source_records=records_by_bug_id,
            n_excluded_or_invalid=n_excluded,
            n_complex_interval_bugs=len(complex_ivs),
            n_dynamic_assignee_bugs=len(dynamic_timelines),
            n_blocked_same_ts_bugs=len(blocked_ivs),
        )

    @classmethod
    def from_raw_event_dicts(
        cls,
        dataset_key: str,
        bugs: list,
        resolutions: dict,
        id_to_name: dict[int, str],
        *,
        resolution_events: dict[str, Any],
        status_events: dict[str, Any],
        assigned_events: dict[str, Any],
        opening_timestamps: dict[str, float] | None = None,
        utc_offset: float = 0.0,
        require_final_joint_fixed: bool = False,
    ) -> "TemporalEligibilityContext":
        """Build a Track 1 context directly from in-memory raw event dicts (e.g., raw MSR or unit tests)."""
        records: dict[str, dict[str, Any]] = {}
        for b in bugs:
            bid = str(b.id)
            open_ts = (
                float(opening_timestamps[bid])
                if (opening_timestamps is not None and bid in opening_timestamps)
                else float(getattr(b, "created_at", 0.0)) - float(utc_offset)
            )
            did = resolutions.get(b.id)
            csv_em = id_to_name.get(did) if did is not None else None
            records[bid] = build_bug_temporal_record(
                opening_ts=open_ts,
                raw_resolution_events=resolution_events.get(bid),
                raw_status_events=status_events.get(bid),
                raw_assigned_events=assigned_events.get(bid),
                csv_assignee=csv_em,
                utc_offset=utc_offset,
                require_final_joint_fixed=require_final_joint_fixed,
            )
        return cls.from_records(dataset_key, bugs, resolutions, id_to_name, records)

    @classmethod
    def from_conservative_closure_proxy(
        cls,
        dataset_key: str,
        bugs: list,
        resolutions: dict,
        id_to_name: dict[int, str] | None = None,
        *,
        track: str = TRACK_CONSERVATIVE_CSV_PROXY,
        eligibility_basis: str | None = None,
    ) -> "TemporalEligibilityContext":
        """
        Build a Track 2 (`conservative_csv_changed_proxy_only`) context for static CSV
        datasets (Eclipse IDE) or timestamped synthetic tests without raw event histories:
          eligible iff `created_at > 0 AND closed_at > 0 AND max(created_at, closed_at) < query_ts`.
        """
        n = len(bugs)
        bug_ids = [str(b.id) for b in bugs]
        cr = np.array([float(getattr(b, "created_at", 0.0)) for b in bugs], dtype=np.float64)
        cl = np.array([float(getattr(b, "closed_at", 0.0)) for b in bugs], dtype=np.float64)
        ft = np.array([float(getattr(b, "fix_time_hours", 24.0)) for b in bugs], dtype=np.float64)

        simple_enter = np.full(n, np.inf, dtype=np.float64)
        static_dev_ids = np.full(n, -1, dtype=np.int64)
        static_valid_from = np.full(n, -np.inf, dtype=np.float64)
        target_valid = np.zeros(n, dtype=bool)
        static_ft_valid = np.zeros(n, dtype=bool)
        dev_possible_idxs: dict[int, set[int]] = defaultdict(set)
        n_excluded = 0

        for i, b in enumerate(bugs):
            did = resolutions.get(b.id)
            if (
                did is not None
                and int(did) > 0
                and math.isfinite(cr[i])
                and math.isfinite(cl[i])
                and cr[i] > 0.0
                and cl[i] > 0.0
            ):
                simple_enter[i] = max(cr[i], cl[i])
                static_dev_ids[i] = int(did)
                target_valid[i] = True
                static_ft_valid[i] = bool(math.isfinite(ft[i]) and ft[i] > 0.0)
                dev_possible_idxs[int(did)].add(i)
            else:
                n_excluded += 1

        default_ft = float(np.median(ft[static_ft_valid])) if static_ft_valid.any() else 24.0
        (
            bug_comp_id,
            bug_prod_id,
            comp_to_id,
            prod_to_id,
            dev_idx_arr,
            dev_created_arr,
            dev_comp_arr,
            dev_prod_arr,
        ) = cls._build_comp_prod_and_dev_maps(bugs, dev_possible_idxs, cr)

        dev_id_to_email = {int(k): v for k, v in (id_to_name or {}).items()}
        email_to_dev_id = {v: k for k, v in dev_id_to_email.items()}

        basis = eligibility_basis or (
            "conservative_csv_changed_proxy_only (created_at < query_ts AND closed_at < query_ts "
            "using CSV Changed timestamp; static CSV lacks raw Bugzilla transition history and "
            "opening-time field snapshots — NOT equivalent to Track 1 strict event-history isolation)"
        )
        return cls(
            dataset_key=dataset_key,
            track=track,
            eligibility_basis=basis,
            n_bugs=n,
            bug_ids=bug_ids,
            created_at=cr,
            closed_at=cl,
            simple_enter_ts=simple_enter,
            complex_intervals={},
            static_dev_ids=static_dev_ids,
            static_valid_from=static_valid_from,
            dynamic_timelines={},
            blocked_intervals={},
            target_valid_mask=target_valid,
            static_ft_hours=ft,
            static_ft_valid=static_ft_valid,
            dynamic_ft_segments={},
            default_fix_time_hours=default_ft,
            bug_comp_id=bug_comp_id,
            bug_prod_id=bug_prod_id,
            comp_to_id=comp_to_id,
            prod_to_id=prod_to_id,
            dev_idx_arr=dev_idx_arr,
            dev_created_arr=dev_created_arr,
            dev_comp_arr=dev_comp_arr,
            dev_prod_arr=dev_prod_arr,
            email_to_dev_id=email_to_dev_id,
            dev_id_to_email=dev_id_to_email,
            auxiliary_dev_ids=[],
            _source_records=None,
            n_excluded_or_invalid=n_excluded,
        )
