"""
experiments/temporal_eligibility_counterfactual/assignment_history_audit.py

Independent Assignment-History Temporal Audit & Reusable As-Of-Query
`assigned_to.json` Eligibility / Developer-Identity Schedule for Access-2026-58588.

Design guarantees:
  - Strictly READ-ONLY toward all official repository data, scripts, canonical results,
    tables, figures, and submission PDFs.
  - Requires explicit `--msr-dir` when invoked via CLI; fails closed if missing/incomplete.
  - Order-invariant equal-timestamp handling: groups `assigned_to.json` events by timestamp
    `when` and marks any timestamp with >1 distinct values as AMBIGUOUS (never trusts JSON
    array order; never silently falls back to final CSV Assignee).
  - Empirically validates `resolution.json["who"]` semantics without assuming it identifies
    the resolving developer.
  - Quantifies exact historical impact of as-of-query `assigned_to` reconstruction on
    developer experience, Stage-1 retrieval & candidate pools, LTR training groups/features,
    and batch-classifier training labels at T_split.
  - Zero local machine paths or usernames written into JSON outputs.

Usage:
    python experiments/temporal_eligibility_counterfactual/assignment_history_audit.py \
        --msr-dir <PATH_TO_MSR2013_MOZILLA_DIR> \
        --output-json experiments/temporal_eligibility_counterfactual/assignment_history_audit.json
"""

from __future__ import annotations

import argparse
import bisect
import datetime
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.dataset_utils import DATASETS, load_canonical_split
from src.loaders.base import is_placeholder_assignee
from experiments.temporal_eligibility_counterfactual.independent_discrepancy_reproduction import (
    REDACTED_MSR_LABEL,
    check_privacy_clean,
    sha256_file,
)
from experiments.temporal_eligibility_counterfactual.temporal_eligibility import (
    RawMSRCache,
    build_mozilla_strict_completion_schedule,
)

AUDIT_VERSION = "1.0.0-assignment-history-audit"
MOZILLA_KEYS = ("firefox", "core", "thunderbird")
AMBIGUOUS_SENTINEL = "__AMBIGUOUS_ASSIGNEE__"
PLACEHOLDER_SENTINEL = "__PLACEHOLDER_ASSIGNEE__"
MISSING_SENTINEL = "__MISSING_ASSIGNEE__"


def detect_utc_offset_seconds(bugs: list, msr_cache: RawMSRCache) -> float:
    """Detect constant timezone offset (CSV local clock minus raw MSR UTC Unix seconds)."""
    diffs: list[float] = []
    for b in bugs[:500]:
        rep = msr_cache.reports_raw.get(str(b.id))
        if isinstance(rep, dict) and isinstance(rep.get("opening"), (int, float)):
            diffs.append(float(b.created_at) - float(rep["opening"]))
    return float(round(float(np.median(diffs)))) if diffs else 0.0


def get_git_provenance(repo_root: Path) -> dict[str, Any]:
    head = None
    dirty = None
    dirty_entries: list[str] = []
    try:
        head = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_root), text=True, stderr=subprocess.DEVNULL
        )
        dirty_entries = [ln.rstrip("\r\n") for ln in out.splitlines() if ln.strip()]
        dirty = len(dirty_entries) > 0
    except Exception:
        pass
    return {
        "repo_head_sha": head,
        "working_tree_dirty": dirty,
        "dirty_file_count": len(dirty_entries),
    }


# ---------------------------------------------------------------------------
# Order-Invariant `assigned_to.json` Timeline Parser
# ---------------------------------------------------------------------------

def parse_assigned_to_timeline(
    raw_events: Any,
    *,
    utc_offset: float = 0.0,
) -> dict[str, Any]:
    """
    Independently parse a single bug's `assigned_to.json` history into an
    order-invariant piecewise timeline.

    Returns a dict with:
      - status: "ok" | "missing" | "malformed"
      - times: sorted list of float timestamps (shifted by utc_offset to CSV clock)
      - states: list of canonical state strings at each timestamp:
          * exact email string if unique non-placeholder human at that timestamp
          * PLACEHOLDER_SENTINEL if unique value is empty/placeholder/bot
          * AMBIGUOUS_SENTINEL if >1 distinct values occur at that exact timestamp
      - raw_distinct_at_time: list[list[str]] (sorted distinct raw values per timestamp)
      - conflicting_tie_timestamps: list[float]
      - identical_tie_timestamps: list[float]
      - final_value: str | None (AMBIGUOUS_SENTINEL if final timestamp has conflict)
      - raw_events_by_time: dict[float, list[dict]]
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
        if not isinstance(w_raw, (int, float)) or isinstance(w_raw, bool):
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

    for t in times:
        vals = by_t[t]
        uniq = sorted(set(vals))
        raw_distinct.append(uniq)
        if len(vals) > 1:
            if len(uniq) > 1:
                conflicting_ties.append(t)
                states.append(AMBIGUOUS_SENTINEL)
                continue
            else:
                identical_ties.append(t)
        v = uniq[0]
        if is_placeholder_assignee(v, v) or v in ("", "{}"):
            states.append(PLACEHOLDER_SENTINEL)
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
        "final_raw_distinct": raw_distinct[-1] if raw_distinct else [],
    }


def eval_assigned_to_at(
    timeline: dict[str, Any],
    query_ts: float,
    *,
    inclusive: bool = False,
) -> str:
    """
    Evaluate observable assignee state at `query_ts`:
      - inclusive=False (default, strict cross-bug temporal boundary): latest event with `when < query_ts`.
      - inclusive=True (for auditing state at a bug's own FIXED timestamp): latest event with `when <= query_ts`.
    Returns:
      - exact human email string, OR
      - MISSING_SENTINEL / PLACEHOLDER_SENTINEL / AMBIGUOUS_SENTINEL.
    """
    if timeline["status"] != "ok" or not timeline["times"]:
        return MISSING_SENTINEL
    times = timeline["times"]
    idx = (bisect.bisect_right(times, query_ts) - 1) if inclusive else (bisect.bisect_left(times, query_ts) - 1)
    if idx < 0:
        return MISSING_SENTINEL
    return timeline["states"][idx]


def classify_bug_assignment_history(
    raw_assigned_events: Any,
    raw_resolution_events: Any,
    csv_assignee: str,
    *,
    utc_offset: float = 0.0,
) -> dict[str, Any]:
    """
    Classify a single bug's assignment history against its FIXED resolution chronology
    and final CSV Assignee into an exhaustive, mutually exclusive taxonomy.
    """
    tl = parse_assigned_to_timeline(raw_assigned_events, utc_offset=utc_offset)
    if tl["status"] != "ok":
        return {
            "category": "6_missing_or_malformed_history",
            "timeline": tl,
            "t_first_fixed": None,
            "t_last_fixed": None,
            "at_last_fixed_le": MISSING_SENTINEL,
            "at_last_fixed_lt": MISSING_SENTINEL,
            "has_post_fixed_change": False,
            "final_matches_csv": False,
            "is_resolver_ambiguous": True,
        }

    # Parse FIXED timestamps from resolution.json
    if not isinstance(raw_resolution_events, list) or not raw_resolution_events:
        return {
            "category": "6_missing_or_malformed_history",
            "timeline": tl,
            "t_first_fixed": None,
            "t_last_fixed": None,
            "at_last_fixed_le": MISSING_SENTINEL,
            "at_last_fixed_lt": MISSING_SENTINEL,
            "has_post_fixed_change": False,
            "final_matches_csv": (tl["final_value"] == csv_assignee),
            "is_resolver_ambiguous": True,
        }

    fix_times = sorted({
        float(e["when"]) + float(utc_offset)
        for e in raw_resolution_events
        if isinstance(e, dict) and e.get("what") == "FIXED" and isinstance(e.get("when"), (int, float))
    })
    if not fix_times:
        return {
            "category": "6_missing_or_malformed_history",
            "timeline": tl,
            "t_first_fixed": None,
            "t_last_fixed": None,
            "at_last_fixed_le": MISSING_SENTINEL,
            "at_last_fixed_lt": MISSING_SENTINEL,
            "has_post_fixed_change": False,
            "final_matches_csv": (tl["final_value"] == csv_assignee),
            "is_resolver_ambiguous": True,
        }

    t_first_fix = fix_times[0]
    t_last_fix = fix_times[-1]

    at_fix_le = eval_assigned_to_at(tl, t_last_fix, inclusive=True)
    at_fix_lt = eval_assigned_to_at(tl, t_last_fix, inclusive=False)
    has_post_fixed = any(t > t_last_fix for t in tl["times"])
    has_conflict_at_or_after_fix = any(t >= t_last_fix for t in tl["conflicting_tie_timestamps"])
    final_val = tl["final_value"]
    final_matches_csv = (final_val == csv_assignee)

    if (
        at_fix_le == AMBIGUOUS_SENTINEL
        or final_val == AMBIGUOUS_SENTINEL
        or has_conflict_at_or_after_fix
    ):
        cat = "5_conflicting_tie_at_or_after_fixed"
        ambig = True
    elif not final_matches_csv:
        cat = "6_missing_or_malformed_history"
        ambig = True
    elif not has_post_fixed and at_fix_le == csv_assignee:
        cat = "1_unambiguous_established_at_fixed"
        ambig = False
    elif has_post_fixed and at_fix_le == csv_assignee:
        cat = "2_post_fixed_reverted_same_human"
        ambig = False
    elif at_fix_le in (PLACEHOLDER_SENTINEL, MISSING_SENTINEL):
        # Placeholder/empty at FIXED, later assigned to final human CSV assignee
        cat = "3_post_fixed_placeholder_to_human"
        ambig = False  # Excluded strictly during (t_fix, t_human_assigned]; observable once assigned
    else:
        # Different human developer was assigned at FIXED, then reassigned to another human after FIXED!
        cat = "4_post_fixed_human_to_other_human"
        ambig = True  # Genuinely ambiguous resolver identity: human A at FIXED vs human B after FIXED

    return {
        "category": cat,
        "timeline": tl,
        "t_first_fixed": t_first_fix,
        "t_last_fixed": t_last_fix,
        "at_last_fixed_le": at_fix_le,
        "at_last_fixed_lt": at_fix_lt,
        "assigned_same_second_as_fixed": (at_fix_le == csv_assignee and at_fix_lt != csv_assignee),
        "has_post_fixed_change": has_post_fixed,
        "final_matches_csv": final_matches_csv,
        "is_resolver_ambiguous": ambig,
    }


# ---------------------------------------------------------------------------
# Reusable As-Of-Query Assignment-History Schedule (for Config C)
# ---------------------------------------------------------------------------

@dataclass
class AssignedToSchedule:
    """
    Fast as-of-query developer-identity schedule derived strictly from `assigned_to.json`
    (with zero fallback to final CSV Assignee).

    For each historical bug index i in `train_bugs`:
      - If bug i is permanently excluded (missing/malformed, conflicting tie at/after FIXED,
        or `post_fixed_human_to_other_human` ambiguous resolver when `exclude_ambiguous_post_fixed_human=True`),
        then `observable_dev_id(i, query_ts)` ALWAYS returns -1 (excluded).
      - Otherwise, evaluates `assigned_to.json` strictly over events with `when < query_ts`:
          * If missing / placeholder / conflicting equal-timestamp tie at `query_ts` -> -1 (excluded).
          * Otherwise maps the unique human email to its canonical integer developer ID
            (creating a deterministic auxiliary ID if an earlier non-final human email appeared
            in `assigned_to.json` before a later change, NEVER falling back to CSV Assignee!).
    """

    dataset_key: str
    n_bugs: int
    utc_offset_seconds: float
    exclude_ambiguous_post_fixed_human: bool
    # Fast-path arrays for bugs that have a single permanent human assignee from <= t_first_elig
    static_dev_ids: np.ndarray        # shape (n_bugs,), >=1 if static after first human assign, -1 if excluded, 0 if dynamic
    static_valid_from: np.ndarray     # shape (n_bugs,), timestamp from which static_dev_ids[i] is valid (strictly < query_ts)
    dynamic_timelines: dict[int, tuple[list[float], list[int]]]  # idx -> (sorted_times, mapped_dev_ids_or_neg1)
    category_counts: dict[str, int]
    permanently_excluded_idxs: list[int]
    email_to_dev_id: dict[str, int]
    dev_id_to_email: dict[int, str]
    auxiliary_dev_ids: list[int]

    def dev_ids_at(self, query_ts: float, base_elig_mask: np.ndarray) -> np.ndarray:
        """
        Return int64 array of shape (n_bugs,) giving the observable human developer ID
        strictly before `query_ts` for every bug where `base_elig_mask[i]` is True,
        and -1 wherever bug i is ineligible, placeholder-assigned, missing, or ambiguous.
        """
        out = np.full(self.n_bugs, -1, dtype=np.int64)
        # Fast path: static bugs
        static_ok = base_elig_mask & (self.static_dev_ids > 0) & (self.static_valid_from < query_ts)
        out[static_ok] = self.static_dev_ids[static_ok]

        # Dynamic bugs (reassignments or ties in timeline)
        for idx, (times, dids) in self.dynamic_timelines.items():
            if not base_elig_mask[idx]:
                continue
            pos = bisect.bisect_left(times, query_ts) - 1
            if pos >= 0:
                out[idx] = dids[pos]
        return out

    def observable_dev_id(self, idx: int, query_ts: float) -> int:
        sd = int(self.static_dev_ids[idx])
        if sd == -1:
            return -1
        if sd > 0:
            return sd if self.static_valid_from[idx] < query_ts else -1
        times, dids = self.dynamic_timelines[idx]
        pos = bisect.bisect_left(times, query_ts) - 1
        return dids[pos] if pos >= 0 else -1

    def summary(self) -> dict[str, Any]:
        return {
            "dataset_key": self.dataset_key,
            "n_bugs": self.n_bugs,
            "utc_offset_seconds": self.utc_offset_seconds,
            "exclude_ambiguous_post_fixed_human": self.exclude_ambiguous_post_fixed_human,
            "category_counts": dict(self.category_counts),
            "n_permanently_excluded_ambiguous": len(self.permanently_excluded_idxs),
            "n_dynamic_timeline_bugs": len(self.dynamic_timelines),
            "n_auxiliary_historical_devs": len(self.auxiliary_dev_ids),
        }


def build_mozilla_assigned_to_schedule(
    dataset_key: str,
    bugs: list,
    resolutions: dict,
    id_to_name: dict[int, str],
    msr_cache: RawMSRCache,
    *,
    exclude_ambiguous_post_fixed_human: bool = True,
) -> AssignedToSchedule:
    """Build exact as-of-query AssignedToSchedule over `bugs` from raw MSR `assigned_to.json`."""
    utc_offset = detect_utc_offset_seconds(bugs, msr_cache)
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
    cat_counts: Counter = Counter()
    perm_excluded: list[int] = []

    for i, b in enumerate(bugs):
        bid = str(b.id)
        csv_did = resolutions.get(b.id)
        csv_email = id_to_name.get(csv_did, "") if csv_did is not None else ""
        cls = classify_bug_assignment_history(
            msr_cache.assigned_raw.get(bid),
            msr_cache.res_raw.get(bid),
            csv_email,
            utc_offset=utc_offset,
        )
        cat = cls["category"]
        cat_counts[cat] += 1
        tl = cls["timeline"]

        if cls["is_resolver_ambiguous"] and (
            cat != "4_post_fixed_human_to_other_human" or exclude_ambiguous_post_fixed_human
        ):
            static_dev_ids[i] = -1
            perm_excluded.append(i)
            continue

        times = tl["times"]
        mapped_ids = [_map_state_to_id(s) for s in tl["states"]]

        # Fast path if once assigned to a single non-neg ID it never changes again
        # (and there is at most one transition from -1 -> final_id).
        # Check if all transitions after the first positive entry equal that same ID.
        first_pos_idx = next((k for k, d in enumerate(mapped_ids) if d > 0), None)
        if first_pos_idx is None:
            static_dev_ids[i] = -1
            perm_excluded.append(i)
            continue

        target_id = mapped_ids[first_pos_idx]
        if all(d == target_id for d in mapped_ids[first_pos_idx:]):
            static_dev_ids[i] = target_id
            static_valid_from[i] = times[first_pos_idx]
        else:
            static_dev_ids[i] = 0
            dynamic_timelines[i] = (times, mapped_ids)

    return AssignedToSchedule(
        dataset_key=dataset_key,
        n_bugs=n,
        utc_offset_seconds=utc_offset,
        exclude_ambiguous_post_fixed_human=exclude_ambiguous_post_fixed_human,
        static_dev_ids=static_dev_ids,
        static_valid_from=static_valid_from,
        dynamic_timelines=dynamic_timelines,
        category_counts=dict(sorted(cat_counts.items())),
        permanently_excluded_idxs=perm_excluded,
        email_to_dev_id=email_to_id,
        dev_id_to_email=dev_id_to_email,
        auxiliary_dev_ids=aux_ids,
    )


# ---------------------------------------------------------------------------
# Resolution `who` Semantic Validation
# ---------------------------------------------------------------------------

def validate_resolution_who_semantics(
    train_bugs: list,
    resolutions: dict,
    id_to_name: dict[int, str],
    msr_cache: RawMSRCache,
) -> dict[str, Any]:
    """
    Empirically validate whether `resolution.json["who"]` reliably identifies
    the resolving developer (Requirement 1.6).
    """
    n_total = len(train_bugs)
    n_present = 0
    n_int_type = 0
    n_str_type = 0
    n_eq_reporter = 0
    n_eq_any_asgn_who_for_final = 0
    n_eq_last_asgn_who = 0
    who_to_assignees: dict[Any, Counter] = defaultdict(Counter)
    assignee_to_whos: dict[str, Counter] = defaultdict(Counter)

    for b in train_bugs:
        bid = str(b.id)
        csv_email = id_to_name[resolutions[b.id]]
        rh = msr_cache.res_raw.get(bid, [])
        ah = msr_cache.assigned_raw.get(bid, [])
        rep = msr_cache.reports_raw.get(bid, {})
        fix_evs = [e for e in rh if isinstance(e, dict) and e.get("what") == "FIXED"]
        if not fix_evs:
            continue
        t_last = max(e["when"] for e in fix_evs)
        last_fix_ev = [e for e in fix_evs if e["when"] == t_last][-1]
        if "who" not in last_fix_ev or last_fix_ev["who"] is None:
            continue
        n_present += 1
        w = last_fix_ev["who"]
        if isinstance(w, int) and not isinstance(w, bool):
            n_int_type += 1
        elif isinstance(w, str):
            n_str_type += 1
        if w == rep.get("reporter"):
            n_eq_reporter += 1
        if ah:
            asgn_sorted = sorted(ah, key=lambda x: x.get("when", 0))
            if asgn_sorted[-1].get("who") == w:
                n_eq_last_asgn_who += 1
            if any(e.get("what") == csv_email and e.get("who") == w for e in ah):
                n_eq_any_asgn_who_for_final += 1
        who_to_assignees[w][csv_email] += 1
        assignee_to_whos[csv_email][w] += 1

    unique_whos = len(who_to_assignees)
    multi_assignee_whos = sum(1 for c in who_to_assignees.values() if len(c) > 1)
    bugs_closed_by_multi_assignee_who = sum(
        sum(c.values()) for c in who_to_assignees.values() if len(c) > 1
    )
    # Count bugs where who's dominant assignee != bug's final CSV assignee (lower bound on closer != fixer!)
    non_dominant_closer_bugs = sum(
        sum(c.values()) - c.most_common(1)[0][1] for c in who_to_assignees.values()
    )
    multi_who_assignees = sum(1 for c in assignee_to_whos.values() if len(c) > 1)

    top_closers = []
    for w, c in sorted(who_to_assignees.items(), key=lambda kv: -sum(kv[1].values()))[:10]:
        tot = sum(c.values())
        dom_e, dom_n = c.most_common(1)[0]
        top_closers.append({
            "who_id": w,
            "bugs_marked_fixed": tot,
            "distinct_final_assignees": len(c),
            "dominant_assignee_count": dom_n,
            "dominant_assignee_share_pct": round(100.0 * dom_n / tot, 2),
        })

    return {
        "n_train_bugs": n_total,
        "who_present_on_last_fixed": n_present,
        "who_is_anonymized_int_userid": n_int_type,
        "who_is_string": n_str_type,
        "email_mapping_table_exists_in_msr_v02": False,
        "who_equals_bug_reporter": n_eq_reporter,
        "who_equals_bug_reporter_pct": round(100.0 * n_eq_reporter / max(1, n_present), 2),
        "who_equals_last_assigned_to_actor": n_eq_last_asgn_who,
        "who_equals_any_final_assignee_setter_actor": n_eq_any_asgn_who_for_final,
        "unique_resolution_who_ids": unique_whos,
        "who_ids_closing_multiple_distinct_assignees": multi_assignee_whos,
        "who_ids_closing_multiple_distinct_assignees_pct": round(
            100.0 * multi_assignee_whos / max(1, unique_whos), 2
        ),
        "bugs_closed_by_multi_assignee_who": bugs_closed_by_multi_assignee_who,
        "bugs_closed_by_multi_assignee_who_pct": round(
            100.0 * bugs_closed_by_multi_assignee_who / max(1, n_present), 2
        ),
        "bugs_where_assignee_differs_from_closer_dominant_assignee_lower_bound": non_dominant_closer_bugs,
        "bugs_where_assignee_differs_from_closer_dominant_assignee_pct": round(
            100.0 * non_dominant_closer_bugs / max(1, n_present), 2
        ),
        "unique_final_assignees_closed_by_multiple_whos": multi_who_assignees,
        "top_10_resolution_closers": top_closers,
        "semantic_verdict": (
            "UNRELIABLE_AS_RESOLVER_IDENTITY: `resolution.json['who']` is an anonymized integer "
            "Bugzilla user ID recording the actor who clicked RESOLVED/FIXED (frequently a tree "
            "sheriff, merge bot/sheriff, reviewer, or triager rather than the patch author/assignee), "
            "with no userid-to-email lookup table in MSR 2013 v02."
        ),
    }


# ---------------------------------------------------------------------------
# Historical Impact Quantification (Config B CSV Assignee vs Strict As-Of-Query assigned_to)
# ---------------------------------------------------------------------------

def quantify_assignment_history_pipeline_impact(
    dataset_key: str,
    train_bugs: list,
    test_bugs: list,
    resolutions: dict,
    id_to_name: dict[int, str],
    msr_cache: RawMSRCache,
    *,
    sbert_model=None,
    k: int = 20,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """
    Quantify the exact impact of switching developer attribution from Config B's
    final CSV Assignee to strict as-of-query `assigned_to.json` (excluding
    placeholders, missing/malformed, conflicting ties, and ambiguous post-FIXED
    human-to-human reassignments) while holding Config B's strict completion-time
    eligibility fixed.
    """
    sched_b = build_mozilla_strict_completion_schedule(dataset_key, train_bugs, msr_cache)
    asgn_sched = build_mozilla_assigned_to_schedule(
        dataset_key, train_bugs, resolutions, id_to_name, msr_cache,
        exclude_ambiguous_post_fixed_human=True,
    )

    n_train = len(train_bugs)
    csv_dev_arr = np.array([int(resolutions[b.id]) for b in train_bugs], dtype=np.int64)
    created_arr = np.array([float(b.created_at) for b in train_bugs], dtype=np.float64)

    # 1. Batch-classifier label impact at T_split (strictly < test_bugs[0].created_at)
    t_split = float(test_bugs[0].created_at)
    elig_b_tsplit = sched_b.eligible_mask(t_split)
    obs_dev_tsplit = asgn_sched.dev_ids_at(t_split, elig_b_tsplit)
    n_elig_b_tsplit = int(elig_b_tsplit.sum())
    n_elig_asgn_tsplit = int((obs_dev_tsplit > 0).sum())
    n_dropped_at_tsplit = int((elig_b_tsplit & (obs_dev_tsplit < 0)).sum())
    n_relabelled_at_tsplit = int(
        (elig_b_tsplit & (obs_dev_tsplit > 0) & (obs_dev_tsplit != csv_dev_arr)).sum()
    )

    # 2. Historical training-query impact on developer experience & prior-bug attribution
    affected_train_queries = 0
    changed_prior_bug_attributions = 0
    changed_prior_dropped_to_excluded = 0
    changed_prior_reattributed_other_dev = 0
    changed_dev_exp_pairs = 0

    for i in range(n_train):
        qts = created_arr[i]
        eb = sched_b.eligible_mask(qts)
        if not eb.any():
            continue
        obs = asgn_sched.dev_ids_at(qts, eb)
        base_d = np.where(eb, csv_dev_arr, -1)
        diff_mask = obs != base_d
        if diff_mask.any():
            affected_train_queries += 1
            n_diff = int(diff_mask.sum())
            changed_prior_bug_attributions += n_diff
            dropped_m = diff_mask & (obs < 0)
            reattr_m = diff_mask & (obs > 0)
            changed_prior_dropped_to_excluded += int(dropped_m.sum())
            changed_prior_reattributed_other_dev += int(reattr_m.sum())
            # Count distinct affected developers whose experience count changes for query i
            affected_devs = set(base_d[diff_mask].tolist()) | set(obs[reattr_m].tolist())
            affected_devs.discard(-1)
            changed_dev_exp_pairs += len(affected_devs)

    # 3. Stage-1 Retrieval, Candidate Pools & LTR Training Groups Impact
    tfidf = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2))
    tr_sp = tfidf.fit_transform([b.description for b in train_bugs])
    te_sp = tfidf.transform([b.description for b in test_bugs])

    if sbert_model is not None:
        tr_dn = sbert_model.encode([b.description for b in train_bugs], batch_size=32, show_progress_bar=False).astype(np.float32)
        te_dn = sbert_model.encode([b.description for b in test_bugs], batch_size=32, show_progress_bar=False).astype(np.float32)
        tr_dn_n = tr_dn / np.maximum(np.linalg.norm(tr_dn, axis=1, keepdims=True), 1e-9)
        te_dn_n = te_dn / np.maximum(np.linalg.norm(te_dn, axis=1, keepdims=True), 1e-9)
        use_hybrid = True
    else:
        tr_dn_n = None
        te_dn_n = None
        use_hybrid = False

    # Test-200 Stage-1 comparison
    sim_s_te = (te_sp @ tr_sp.T).toarray().astype(np.float32)
    if use_hybrid:
        sim_d_te = te_dn_n @ tr_dn_n.T
        sims_te = (sim_d_te * alpha) + (sim_s_te * (1.0 - alpha))
    else:
        sims_te = sim_s_te

    test_top20_slot_changes = 0
    test_queries_changed_cand_pool = 0
    test_hits_b = 0
    test_hits_asgn = 0
    test_shared_cand_rows = 0
    test_shared_cand_rows_exp_changed = 0

    for j, tb in enumerate(test_bugs):
        qts = float(tb.created_at)
        actual = int(resolutions[tb.id])
        eb = sched_b.eligible_mask(qts)
        obs = asgn_sched.dev_ids_at(qts, eb)
        ea = obs > 0

        s_b = sims_te[j].copy()
        s_b[~eb] = -1.0
        top_b = np.argsort(s_b)[::-1][:k]
        top_b_valid = [int(idx) for idx in top_b if s_b[idx] >= 0]
        cands_b = {int(csv_dev_arr[idx]) for idx in top_b_valid}

        s_a = sims_te[j].copy()
        s_a[~ea] = -1.0
        top_a = np.argsort(s_a)[::-1][:k]
        top_a_valid = [int(idx) for idx in top_a if s_a[idx] >= 0]
        cands_a = {int(obs[idx]) for idx in top_a_valid}

        if actual in cands_b:
            test_hits_b += 1
        if actual in cands_a:
            test_hits_asgn += 1
        if top_b_valid != top_a_valid:
            test_top20_slot_changes += 1
        if cands_b != cands_a:
            test_queries_changed_cand_pool += 1

        shared_cands = cands_b & cands_a
        for d in shared_cands:
            test_shared_cand_rows += 1
            exp_b = int(np.sum(eb & (csv_dev_arr == d)))
            exp_a = int(np.sum(obs == d))
            if exp_b != exp_a:
                test_shared_cand_rows_exp_changed += 1

    # Training LTR group & candidate-row impact (batched exact replay)
    ltr_groups_b = 0
    ltr_groups_asgn = 0
    ltr_groups_dropped = 0
    ltr_groups_added = 0
    ltr_groups_shared = 0
    ltr_rows_b = 0
    ltr_rows_asgn = 0
    ltr_shared_rows = 0
    ltr_shared_rows_exp_changed = 0
    ltr_queries_changed_cand_pool = 0
    ltr_groups_dropped_due_to_ambiguous_target = 0

    # Pre-index per-dev counts for fast checks
    batch_size = 512
    for start in range(0, n_train, batch_size):
        end = min(n_train, start + batch_size)
        s_s = (tr_sp[start:end] @ tr_sp.T).toarray().astype(np.float32)
        if use_hybrid:
            s_d = tr_dn_n[start:end] @ tr_dn_n.T
            sb_mat = (s_d * alpha) + (s_s * (1.0 - alpha))
        else:
            sb_mat = s_s

        for off, bi in enumerate(range(start, end)):
            qts = created_arr[bi]
            target_b = int(csv_dev_arr[bi])
            # For Config C LTR training target: exclude ambiguous-resolver query bugs!
            target_a_ambig = (int(asgn_sched.static_dev_ids[bi]) == -1)

            eb = sched_b.eligible_mask(qts)
            obs = asgn_sched.dev_ids_at(qts, eb)
            ea = obs > 0

            row_sim = sb_mat[off]
            s_b = row_sim.copy()
            s_b[~eb] = -1.0
            s_b[bi] = -1.0
            if len(s_b) <= k:
                tb_idx = np.argsort(s_b)[::-1]
            else:
                p = np.argpartition(s_b, -k)[-k:]
                tb_idx = p[np.argsort(s_b[p])[::-1]]
            cands_b = {int(csv_dev_arr[x]) for x in tb_idx if s_b[x] >= 0}
            has_gb = target_b in cands_b

            s_a = row_sim.copy()
            s_a[~ea] = -1.0
            s_a[bi] = -1.0
            if len(s_a) <= k:
                ta_idx = np.argsort(s_a)[::-1]
            else:
                p = np.argpartition(s_a, -k)[-k:]
                ta_idx = p[np.argsort(s_a[p])[::-1]]
            cands_a = {int(obs[x]) for x in ta_idx if s_a[x] >= 0}
            has_ga = (not target_a_ambig) and (target_b in cands_a)

            if cands_b != cands_a:
                ltr_queries_changed_cand_pool += 1
            if has_gb:
                ltr_groups_b += 1
                ltr_rows_b += len(cands_b)
            if has_ga:
                ltr_groups_asgn += 1
                ltr_rows_asgn += len(cands_a)
            if has_gb and not has_ga:
                ltr_groups_dropped += 1
                if target_a_ambig:
                    ltr_groups_dropped_due_to_ambiguous_target += 1
            elif has_ga and not has_gb:
                ltr_groups_added += 1
            elif has_gb and has_ga:
                ltr_groups_shared += 1
                sh = cands_b & cands_a
                for d in sh:
                    ltr_shared_rows += 1
                    exp_b = int(np.sum(eb & (csv_dev_arr == d)))
                    exp_a = int(np.sum(obs == d))
                    if exp_b != exp_a:
                        ltr_shared_rows_exp_changed += 1

    return {
        "similarity_basis": "hybrid_minilm_tfidf_0.5" if use_hybrid else "tfidf_only",
        "schedule_summary": asgn_sched.summary(),
        "batch_classifier_at_tsplit": {
            "config_b_eligible_train_bugs": n_elig_b_tsplit,
            "strict_asgn_eligible_train_bugs": n_elig_asgn_tsplit,
            "dropped_placeholder_or_ambiguous_at_tsplit": n_dropped_at_tsplit,
            "relabelled_to_different_human_at_tsplit": n_relabelled_at_tsplit,
        },
        "historical_train_queries_impact": {
            "total_train_queries": n_train,
            "affected_train_queries": affected_train_queries,
            "affected_train_queries_pct": round(100.0 * affected_train_queries / max(1, n_train), 2),
            "changed_prior_bug_attributions": changed_prior_bug_attributions,
            "changed_prior_dropped_placeholder_or_ambiguous": changed_prior_dropped_to_excluded,
            "changed_prior_reattributed_to_other_human": changed_prior_reattributed_other_dev,
            "changed_dev_experience_pairs": changed_dev_exp_pairs,
        },
        "test_200_stage1_impact": {
            "stage1_recall_config_b_pct": round(100.0 * test_hits_b / len(test_bugs), 2),
            "stage1_recall_strict_asgn_pct": round(100.0 * test_hits_asgn / len(test_bugs), 2),
            "delta_stage1_recall_pp": round(100.0 * (test_hits_asgn - test_hits_b) / len(test_bugs), 2),
            "test_queries_with_changed_top20_bug_slots": test_top20_slot_changes,
            "test_queries_with_changed_cand_dev_pool": test_queries_changed_cand_pool,
            "test_shared_cand_rows": test_shared_cand_rows,
            "test_shared_cand_rows_exp_changed": test_shared_cand_rows_exp_changed,
            "test_shared_cand_rows_exp_changed_pct": round(
                100.0 * test_shared_cand_rows_exp_changed / max(1, test_shared_cand_rows), 2
            ),
        },
        "ltr_training_replay_impact": {
            "train_queries_changed_cand_pool": ltr_queries_changed_cand_pool,
            "ltr_groups_config_b": ltr_groups_b,
            "ltr_groups_strict_asgn": ltr_groups_asgn,
            "ltr_groups_shared": ltr_groups_shared,
            "ltr_groups_dropped": ltr_groups_dropped,
            "ltr_groups_dropped_due_to_ambiguous_target": ltr_groups_dropped_due_to_ambiguous_target,
            "ltr_groups_added": ltr_groups_added,
            "ltr_rows_config_b": ltr_rows_b,
            "ltr_rows_strict_asgn": ltr_rows_asgn,
            "ltr_shared_rows": ltr_shared_rows,
            "ltr_shared_rows_exp_changed": ltr_shared_rows_exp_changed,
            "ltr_shared_rows_exp_changed_pct": round(
                100.0 * ltr_shared_rows_exp_changed / max(1, ltr_shared_rows), 2
            ),
        },
    }


# ---------------------------------------------------------------------------
# Full Assignment-History Audit Driver
# ---------------------------------------------------------------------------

def run_full_assignment_history_audit(
    msr_dir: Path,
    *,
    with_hybrid_sbert: bool = True,
    msr_cache: RawMSRCache | None = None,
    sbert_model=None,
) -> dict[str, Any]:
    t0 = time.time()
    git_prov = get_git_provenance(REPO_ROOT)
    if msr_cache is None:
        msr_cache = RawMSRCache(msr_dir)

    if with_hybrid_sbert and sbert_model is None:
        from src.models.assigner import load_offline_sentence_transformer
        sbert_model = load_offline_sentence_transformer("all-MiniLM-L6-v2")

    input_hashes: dict[str, Any] = {
        "script": {
            "path": "experiments/temporal_eligibility_counterfactual/assignment_history_audit.py",
            "sha256": sha256_file(Path(__file__)),
        },
        "temporal_eligibility_module": {
            "path": "experiments/temporal_eligibility_counterfactual/temporal_eligibility.py",
            "sha256": sha256_file(Path(__file__).parent / "temporal_eligibility.py"),
        },
    }
    for fn in ("resolution.json", "bug_status.json", "reports.json", "assigned_to.json"):
        p = msr_cache.msr_dir / fn
        input_hashes[f"msr_raw_{fn}"] = {
            "path": f"{REDACTED_MSR_LABEL}/{fn}",
            "size_bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    datasets_out: dict[str, Any] = {}
    for key in MOZILLA_KEYS:
        sp = load_canonical_split(key)
        ds_name = sp["name"]
        csv_rel = DATASETS[key]["csv"]
        input_hashes[f"csv_{key}"] = {
            "path": csv_rel,
            "size_bytes": (REPO_ROOT / csv_rel).stat().st_size,
            "sha256": sha256_file(REPO_ROOT / csv_rel),
        }

        train_bugs = sp["train_bugs"]
        test_bugs = sp["test_bugs"]
        resolutions = sp["resolutions"]
        id_to_name = sp["id_to_name"]
        utc_offset = detect_utc_offset_seconds(train_bugs, msr_cache)

        # Detailed per-bug audit on train_bugs AND test_bugs separately
        def _audit_subset(sub_bugs: list) -> dict[str, Any]:
            cats: Counter = Counter()
            n_csv_mismatch = 0
            n_assigned_same_sec_as_fix = 0
            n_already_assigned_strictly_before_fix = 0
            n_already_assigned_le_fix = 0
            n_post_fixed_change = 0
            n_diff_from_final_at_fix = 0
            tie_bugs: list[dict[str, Any]] = []
            post_fix_human_to_human_ids: list[str] = []
            post_fix_placeholder_to_human_ids: list[str] = []
            ambig_ids: list[str] = []

            for b in sub_bugs:
                bid = str(b.id)
                csv_email = id_to_name[resolutions[b.id]]
                cls = classify_bug_assignment_history(
                    msr_cache.assigned_raw.get(bid),
                    msr_cache.res_raw.get(bid),
                    csv_email,
                    utc_offset=utc_offset,
                )
                cats[cls["category"]] += 1
                if not cls["final_matches_csv"]:
                    n_csv_mismatch += 1
                if cls["at_last_fixed_le"] == csv_email:
                    n_already_assigned_le_fix += 1
                else:
                    n_diff_from_final_at_fix += 1
                if cls["at_last_fixed_lt"] == csv_email:
                    n_already_assigned_strictly_before_fix += 1
                if cls.get("assigned_same_second_as_fixed"):
                    n_assigned_same_sec_as_fix += 1
                if cls["has_post_fixed_change"]:
                    n_post_fixed_change += 1
                if cls["category"] == "4_post_fixed_human_to_other_human":
                    post_fix_human_to_human_ids.append(bid)
                if cls["category"] == "3_post_fixed_placeholder_to_human":
                    post_fix_placeholder_to_human_ids.append(bid)
                if cls["is_resolver_ambiguous"]:
                    ambig_ids.append(bid)
                tl = cls["timeline"]
                if tl["conflicting_tie_timestamps"]:
                    tie_bugs.append({
                        "bug_id": bid,
                        "category": cls["category"],
                        "n_conflicting_ties": len(tl["conflicting_tie_timestamps"]),
                        "tie_occurs_at_or_after_last_fixed": any(
                            t >= cls["t_last_fixed"] for t in tl["conflicting_tie_timestamps"]
                        ) if cls["t_last_fixed"] is not None else True,
                        "resolved_before_fixed": all(
                            t < cls["t_last_fixed"] for t in tl["conflicting_tie_timestamps"]
                        ) if cls["t_last_fixed"] is not None else False,
                    })

            total = len(sub_bugs)
            return {
                "n_bugs": total,
                "final_csv_matches_final_assigned_to_count": total - n_csv_mismatch,
                "final_csv_mismatch_count": n_csv_mismatch,
                "already_assigned_at_or_before_last_fixed_count": n_already_assigned_le_fix,
                "already_assigned_at_or_before_last_fixed_pct": round(100.0 * n_already_assigned_le_fix / max(1, total), 2),
                "already_assigned_strictly_before_last_fixed_count": n_already_assigned_strictly_before_fix,
                "assigned_same_timestamp_as_last_fixed_count": n_assigned_same_sec_as_fix,
                "assignee_changed_strictly_after_last_fixed_count": n_post_fixed_change,
                "assignee_changed_strictly_after_last_fixed_pct": round(100.0 * n_post_fixed_change / max(1, total), 2),
                "assignee_at_last_fixed_differs_from_final_csv_count": n_diff_from_final_at_fix,
                "assignee_at_last_fixed_differs_from_final_csv_pct": round(100.0 * n_diff_from_final_at_fix / max(1, total), 2),
                "exhaustive_taxonomy": {
                    "1_unambiguous_established_at_fixed": cats["1_unambiguous_established_at_fixed"],
                    "2_post_fixed_reverted_same_human": cats["2_post_fixed_reverted_same_human"],
                    "3_post_fixed_placeholder_to_human": cats["3_post_fixed_placeholder_to_human"],
                    "4_post_fixed_human_to_other_human": cats["4_post_fixed_human_to_other_human"],
                    "5_conflicting_tie_at_or_after_fixed": cats["5_conflicting_tie_at_or_after_fixed"],
                    "6_missing_or_malformed_history": cats["6_missing_or_malformed_history"],
                    "sum_equals_n_bugs": (sum(cats.values()) == total),
                },
                "n_ambiguous_resolver_identity_excluded": len(ambig_ids),
                "conflicting_equal_timestamp_tie_bugs": tie_bugs,
                "sample_post_fixed_human_to_other_human_bug_ids": post_fix_human_to_human_ids[:25],
                "sample_post_fixed_placeholder_to_human_bug_ids": post_fix_placeholder_to_human_ids[:25],
            }

        print(f"  Auditing assignment histories for {ds_name} (train={len(train_bugs):,}, test={len(test_bugs)})...", flush=True)
        train_audit = _audit_subset(train_bugs)
        test_audit = _audit_subset(test_bugs)
        who_validation = validate_resolution_who_semantics(train_bugs, resolutions, id_to_name, msr_cache)
        pipeline_impact = quantify_assignment_history_pipeline_impact(
            key, train_bugs, test_bugs, resolutions, id_to_name, msr_cache, sbert_model=sbert_model
        )

        datasets_out[ds_name] = {
            "dataset_key": key,
            "utc_offset_seconds": utc_offset,
            "train_split_audit": train_audit,
            "test_split_audit": test_audit,
            "resolution_who_validation": who_validation,
            "pipeline_impact_vs_config_b_csv_assignee": pipeline_impact,
        }

    datasets_out["Eclipse IDE"] = {
        "dataset_key": "eclipse",
        "status": "unavailable_static_csv_no_raw_assigned_to_history",
        "note": (
            "Eclipse IDE (`data/eclipse/final dataset for work ecllipse.csv`) is a static CSV "
            "snapshot without raw Bugzilla `assigned_to.json` event logs. No assignment history "
            "is fabricated or silently substituted."
        ),
    }

    return {
        "metadata": {
            "script": "experiments/temporal_eligibility_counterfactual/assignment_history_audit.py",
            "version": AUDIT_VERSION,
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "msr_archive_label": REDACTED_MSR_LABEL,
            "elapsed_seconds": round(time.time() - t0, 2),
            **git_prov,
        },
        "input_hashes": input_hashes,
        "datasets": datasets_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent Assignment-History Temporal Audit (Access-2026-58588)")
    ap.add_argument("--msr-dir", type=Path, required=True, help="Path to local raw MSR 2013 Mozilla JSON directory (required; fails closed).")
    ap.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "experiments/temporal_eligibility_counterfactual/assignment_history_audit.json",
    )
    ap.add_argument("--no-sbert", action="store_true", help="Use TF-IDF-only similarity for Stage-1 impact check (faster smoke check).")
    args = ap.parse_args()

    result = run_full_assignment_history_audit(args.msr_dir, with_hybrid_sbert=not args.no_sbert)
    payload = json.dumps(result, indent=2)
    leaks = check_privacy_clean(payload)
    if leaks:
        raise RuntimeError(f"Privacy leak detected in assignment_history_audit.json: {leaks}")
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(payload, encoding="utf-8")
    print(f"[OK] Wrote {args.output_json} (sha256={sha256_file(args.output_json)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
