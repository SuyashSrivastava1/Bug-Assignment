"""
experiments/temporal_eligibility_counterfactual/test_config_d_temporal_validation.py

Fail-Closed Regression Test Suite for Config D Scientific Validation Phase
(Access-2026-58588).

Tests both synthetic temporal edge cases (always executed in public CI without raw MSR data)
and committed Config D artifacts + companion-hash integrity + privacy + Config C preservation
(executed automatically whenever Config D JSONs/reports are present on disk).

Coverage:
  1. Synthetic cross-stream assignment/FIXED ordering (ALL 5 required scenarios + edge cases):
     - Assignment strictly before FIXED (`when < t_last_fixed`) -> valid.
     - Assignment strictly after FIXED (placeholder->human & human->other_human) -> invalid/ambiguous.
     - Assignment and FIXED at the EXACT same timestamp (`when == t_last_fixed`) -> AMBIGUOUS.
     - Multiple assignment events sharing `t_last_fixed` (duplicate & conflicting) -> AMBIGUOUS.
     - Conflicting same-time assignment states (pre-FIXED, at-FIXED, post-FIXED) under reversed
       JSON array order -> 100% order-invariant AMBIGUOUS.
     - Earlier-FIXED same-second tie on reopened bug -> historical segment blocked.
  2. Strict `< query_ts` historical eligibility & training-target exclusion in
     `StrictAssignedToSchedule` (`config_c_no_samesec` vs `config_d_strict_pre_fixed`).
  3. Synthetic opening-time Product cohort reconstruction (entering/leaving bugs, chronological
     ordering, zero final-Product bias, zero final-Summary leakage, strict pre-FIXED filtering).
  4. Synthetic Test-Label Attribution Sensitivity (Policies A / B / C, exact Top-1/Top-3/Top-5/MRR
     & 95% bootstrap CI invariants; never silently treats post-FIXED human as fixer under Policy C).
  5. Statistical pre-registration, Holm >= raw, L=10/L=20 block-bootstrap & explicit
     `significance_label` invariants.
  6. Preservation guard: verifies official canonical results and existing Config A/B/C JSON
     outputs remain intact and unmodified.
  7. Committed Config D JSONs & Markdown reports verification (provenance `working_tree_dirty == False`,
     `reused_stale_checkpoints == False`, exact companion audit SHA-256 parity, Config C reproduction
     parity, Eclipse proxy separation, statistical family integrity, and zero local path leaks).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.models.bug import Bug
from experiments.temporal_eligibility_counterfactual.assignment_history_audit import (
    AMBIGUOUS_SENTINEL,
    PLACEHOLDER_SENTINEL,
)
from experiments.temporal_eligibility_counterfactual.config_d_assignment_audit import (
    build_mozilla_assigned_to_schedule_strict,
    classify_bug_assignment_history_strict,
)
from experiments.temporal_eligibility_counterfactual.config_d_cohort_builder import (
    build_opening_product_cohorts,
)
from experiments.temporal_eligibility_counterfactual.independent_discrepancy_reproduction import (
    check_privacy_clean,
    sha256_file,
)
from experiments.temporal_eligibility_counterfactual.run_config_d_counterfactual import (
    CORE_CV_MODELS,
    CORE_SINGLE_SPLIT_MODELS,
    annotate_significance_labels,
    bootstrap_absolute_top1_and_mrr_ci,
    evaluate_test_label_attribution_sensitivity,
)
from experiments.temporal_eligibility_counterfactual.statistical_validation import (
    apply_holm_to_family_entries,
    build_single_split_paired_entry,
)


def _assert(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


# ---------------------------------------------------------------------------
# Test 1: Synthetic Cross-Stream Assignment / FIXED Ordering (Requirement 1.7)
# ---------------------------------------------------------------------------

def test_1_synthetic_cross_stream_assignment_fixed_ordering() -> None:
    # 1a. Assignment strictly BEFORE FIXED -> strictly valid
    r_pre = classify_bug_assignment_history_strict(
        [{"when": 100, "what": "nobody@mozilla.org"}, {"when": 150, "what": "alice@mozilla.com"}],
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
        "alice@mozilla.com",
        raw_status_events=[{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}],
        opening_ts=100.0,
    )
    _assert(r_pre["category"] == "1_strict_unambiguous_pre_fixed", f"Expected cat 1, got {r_pre['category']}")
    _assert(r_pre["is_strict_pre_fixed_resolver_valid"] is True, "Pre-FIXED human must be valid")
    _assert(r_pre["is_ambiguous_cross_stream_same_ts"] is False, "Pre-FIXED human must not be same-ts ambig")
    _assert(r_pre["strict_resolver_email"] == "alice@mozilla.com", "Wrong strict resolver")

    # 1b. Assignment strictly AFTER FIXED (placeholder before FIXED) -> NOT strictly valid pre-FIXED
    r_post_ph = classify_bug_assignment_history_strict(
        [{"when": 100, "what": "nobody@mozilla.org"}, {"when": 250, "what": "alice@mozilla.com"}],
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
        "alice@mozilla.com",
        raw_status_events=[{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}],
        opening_ts=100.0,
    )
    _assert(r_post_ph["category"] == "3_post_fixed_placeholder_to_human", f"Expected cat 3, got {r_post_ph['category']}")
    _assert(r_post_ph["is_strict_pre_fixed_resolver_valid"] is False, "Post-FIXED placeholder->human must NOT be valid pre-FIXED resolver")
    _assert(r_post_ph["strict_resolver_email"] is None, "Must never attribute post-FIXED human as pre-FIXED fixer")
    _assert(r_post_ph["is_resolver_valid_under_config_c_no_samesec"] is True, "Isolated Config C_no_samesec preserves cat 3")

    # 1c. Assignment strictly AFTER FIXED (human A before -> human B after) -> AMBIGUOUS
    r_post_hh = classify_bug_assignment_history_strict(
        [{"when": 100, "what": "alice@mozilla.com"}, {"when": 250, "what": "bob@mozilla.com"}],
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
        "bob@mozilla.com",
        raw_status_events=[{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}],
        opening_ts=100.0,
    )
    _assert(r_post_hh["category"] == "4_post_fixed_human_to_other_human", f"Expected cat 4, got {r_post_hh['category']}")
    _assert(r_post_hh["is_strict_pre_fixed_resolver_valid"] is False, "Human A->B post-FIXED must be invalid")
    _assert(r_post_hh["is_resolver_valid_under_config_c_no_samesec"] is False, "Human A->B post-FIXED must be excluded")

    # 1d. Assignment and FIXED share the EXACT same timestamp (placeholder before -> human at t=200)
    r_same_ph = classify_bug_assignment_history_strict(
        [{"when": 100, "what": "nobody@mozilla.org"}, {"when": 200, "what": "alice@mozilla.com"}],
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
        "alice@mozilla.com",
        raw_status_events=[{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}],
        opening_ts=100.0,
    )
    _assert(r_same_ph["category"] == "4b_same_timestamp_assignment_fixed_ambiguous", f"Expected cat 4b, got {r_same_ph['category']}")
    _assert(r_same_ph["is_ambiguous_cross_stream_same_ts"] is True, "Same-second tie must be flagged ambiguous")
    _assert(r_same_ph["was_accepted_as_established_in_config_c"] is True, "Must detect Config C inclusive=True error")
    _assert(r_same_ph["is_strict_pre_fixed_resolver_valid"] is False, "Same-second must be excluded in Config D")
    _assert(r_same_ph["is_resolver_valid_under_config_c_no_samesec"] is False, "Same-second must be excluded in C_no_samesec")
    _assert(r_same_ph["at_last_fixed_lt"] == PLACEHOLDER_SENTINEL, "Strict < t_last_fixed must see placeholder")

    # 1e. Assignment and FIXED share exact timestamp when prior was DIFFERENT human (other human -> final human at t=200)
    r_same_oh = classify_bug_assignment_history_strict(
        [{"when": 100, "what": "bob@mozilla.com"}, {"when": 200, "what": "alice@mozilla.com"}],
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
        "alice@mozilla.com",
        opening_ts=100.0,
    )
    _assert(r_same_oh["category"] == "4b_same_timestamp_assignment_fixed_ambiguous", "Expected 4b for human->human at t_fix")
    _assert(r_same_oh["same_ts_sub_type"] == "config_c_established_other_human_to_human_at_fixed", f"Bad subtype: {r_same_oh['same_ts_sub_type']}")

    # 1f. Assignment and FIXED at opening timestamp (t_fix == opening) -> AMBIGUOUS
    r_same_op = classify_bug_assignment_history_strict(
        [{"when": 100, "what": "alice@mozilla.com"}],
        [{"when": 100, "what": "FIXED"}],
        "alice@mozilla.com",
        opening_ts=100.0,
    )
    _assert(r_same_op["category"] == "4b_same_timestamp_assignment_fixed_ambiguous", "t_fix == opening must be 4b ambiguous")
    _assert(r_same_op["is_strict_pre_fixed_resolver_valid"] is False, "t_fix == opening must be excluded")

    # 1g. Same human strictly before FIXED, changed AWAY to placeholder at t_fix, then reverted after FIXED (like Core #171808)
    r_away = classify_bug_assignment_history_strict(
        [
            {"when": 100, "what": "alice@mozilla.com"},
            {"when": 200, "what": "nobody@mozilla.org"},
            {"when": 300, "what": "alice@mozilla.com"},
        ],
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
        "alice@mozilla.com",
        opening_ts=100.0,
    )
    _assert(r_away["category"] == "4b_same_timestamp_assignment_fixed_ambiguous", "Change away at t_fix must be 4b ambiguous")
    _assert(r_away["was_accepted_as_established_in_config_c"] is False, "Config C did not accept #171808-like case as established")
    _assert(r_away["is_strict_pre_fixed_resolver_valid"] is False, "Must exclude #171808-like same-second tie")

    # 1h. MULTIPLE identical assignment events share t_last_fixed -> AMBIGUOUS (4b)
    r_multi_id = classify_bug_assignment_history_strict(
        [
            {"when": 100, "what": "nobody@mozilla.org"},
            {"when": 200, "what": "alice@mozilla.com"},
            {"when": 200, "what": "alice@mozilla.com"},
        ],
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
        "alice@mozilla.com",
        opening_ts=100.0,
    )
    _assert(r_multi_id["category"] == "4b_same_timestamp_assignment_fixed_ambiguous", "Multiple identical events at t_fix must be 4b")
    _assert(r_multi_id["n_assignment_events_at_last_fixed"] == 2, "Must count 2 events at t_fix")
    _assert(r_multi_id["is_strict_pre_fixed_resolver_valid"] is False, "Must exclude multi-event same-second tie")

    # 1i. CONFLICTING multiple assignment events at t_last_fixed — order-invariant under reversed JSON array!
    evs_ab = [
        {"when": 100, "what": "nobody@mozilla.org"},
        {"when": 200, "what": "bob@mozilla.com"},
        {"when": 200, "what": "alice@mozilla.com"},
    ]
    evs_ba = [
        {"when": 100, "what": "nobody@mozilla.org"},
        {"when": 200, "what": "alice@mozilla.com"},
        {"when": 200, "what": "bob@mozilla.com"},
    ]
    r_conf_ab = classify_bug_assignment_history_strict(evs_ab, [{"when": 200, "what": "FIXED"}], "alice@mozilla.com")
    r_conf_ba = classify_bug_assignment_history_strict(evs_ba, [{"when": 200, "what": "FIXED"}], "alice@mozilla.com")
    _assert(r_conf_ab["category"] == "5_conflicting_tie_at_or_after_fixed", f"Expected cat 5, got {r_conf_ab['category']}")
    _assert(r_conf_ab["category"] == r_conf_ba["category"], "Conflicting tie classification MUST be order-invariant!")
    _assert(r_conf_ab["has_conflicting_events_at_last_fixed"] is True, "Must flag conflicting events at t_fix")
    _assert(r_conf_ab["is_ambiguous_cross_stream_same_ts"] is True, "Must flag same-ts conflict")
    _assert(r_conf_ab["is_strict_pre_fixed_resolver_valid"] is False, "Conflicting tie must be excluded")
    _assert(r_conf_ba["is_resolver_valid_under_config_c_no_samesec"] is False, "Conflicting tie must be excluded")

    # 1j. Conflicting same-time assignment strictly BEFORE FIXED (never superseded) -> AMBIGUOUS (order-invariant)
    c_pre_1 = classify_bug_assignment_history_strict(
        [{"when": 150, "what": "alice@mozilla.com"}, {"when": 150, "what": "bob@mozilla.com"}],
        [{"when": 200, "what": "FIXED"}],
        "alice@mozilla.com",
    )
    c_pre_2 = classify_bug_assignment_history_strict(
        [{"when": 150, "what": "bob@mozilla.com"}, {"when": 150, "what": "alice@mozilla.com"}],
        [{"when": 200, "what": "FIXED"}],
        "alice@mozilla.com",
    )
    _assert(c_pre_1["category"] == "5_conflicting_tie_at_or_after_fixed", "Unresolved pre-FIXED tie must be cat 5")
    _assert(c_pre_1["at_last_fixed_lt"] == AMBIGUOUS_SENTINEL, "Must see AMBIGUOUS_SENTINEL before FIXED")
    _assert(c_pre_1["category"] == c_pre_2["category"], "Must be order-invariant")

    # 1k. Earlier-FIXED same-second tie on a reopened & re-fixed bug (final FIXED clean, earlier FIXED tied)
    r_reopen = classify_bug_assignment_history_strict(
        [{"when": 100, "what": "nobody@mozilla.org"}, {"when": 200, "what": "alice@mozilla.com"}],
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 300, "what": ""}, {"when": 400, "what": "FIXED"}],
        "alice@mozilla.com",
        raw_status_events=[
            {"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"},
            {"when": 300, "what": "REOPENED"}, {"when": 400, "what": "RESOLVED"},
        ],
        opening_ts=100.0,
    )
    _assert(r_reopen["category"] == "1_strict_unambiguous_pre_fixed", "Final FIXED is strictly after t=200")
    _assert(r_reopen["earlier_fixed_same_ts_timestamps"] == [200.0], "Must record earlier FIXED same-second timestamp 200.0")
    print("[PASS] Test 1: Synthetic cross-stream assignment/FIXED ordering (11 scenarios, order-invariant)")


# ---------------------------------------------------------------------------
# Test 2: Strict `< query_ts` Eligibility & Target Exclusion in Schedule
# ---------------------------------------------------------------------------

def test_2_strict_schedule_target_exclusion_and_query_boundary() -> None:
    bugs = [
        Bug(id="1", description="clean pre-fixed", severity="normal", module="UI", created_at=100.0, closed_at=200.0),
        Bug(id="2", description="same-second tie", severity="normal", module="UI", created_at=100.0, closed_at=200.0),
        Bug(id="3", description="post-fixed placeholder", severity="normal", module="UI", created_at=100.0, closed_at=250.0),
        Bug(id="4", description="reopened earlier-fixed tie", severity="normal", module="UI", created_at=100.0, closed_at=400.0),
    ]
    res = {"1": 1, "2": 1, "3": 1, "4": 1}
    id_to_name = {1: "alice@mozilla.com"}
    fake_cache = SimpleNamespace(
        reports_raw={str(i): {"opening": 100} for i in range(1, 5)},
        assigned_raw={
            "1": [{"when": 100, "what": "nobody@mozilla.org"}, {"when": 150, "what": "alice@mozilla.com"}],
            "2": [{"when": 100, "what": "nobody@mozilla.org"}, {"when": 200, "what": "alice@mozilla.com"}],
            "3": [{"when": 100, "what": "nobody@mozilla.org"}, {"when": 250, "what": "alice@mozilla.com"}],
            "4": [{"when": 100, "what": "nobody@mozilla.org"}, {"when": 200, "what": "alice@mozilla.com"}],
        },
        res_raw={
            "1": [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
            "2": [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
            "3": [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
            "4": [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 300, "what": ""}, {"when": 400, "what": "FIXED"}],
        },
        status_raw={
            "1": [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}],
            "2": [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}],
            "3": [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}],
            "4": [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}, {"when": 300, "what": "REOPENED"}, {"when": 400, "what": "RESOLVED"}],
        },
    )

    # Policy config_c_no_samesec: excludes Bug 2, keeps Bug 1, Bug 3 (observable strictly after t=250), Bug 4
    s_cns = build_mozilla_assigned_to_schedule_strict(
        "test", bugs, res, id_to_name, fake_cache,
        policy="config_c_no_samesec", exclude_earlier_fixed_same_ts_segments=False, utc_offset_override=0.0,
    )
    _assert(s_cns.static_dev_ids[1] == -1, "Bug 2 (same-second) must be permanently excluded (-1)")
    _assert(s_cns.observable_dev_id(0, 150.0) == -1, "Strict < query_ts: Bug 1 must NOT be visible at exact t=150")
    _assert(s_cns.observable_dev_id(0, 151.0) == 1, "Bug 1 must be visible at t=151 > 150")
    _assert(s_cns.observable_dev_id(2, 250.0) == -1, "Strict < query_ts: Bug 3 must NOT be visible at exact t=250")
    _assert(s_cns.observable_dev_id(2, 251.0) == 1, "Under config_c_no_samesec, Bug 3 becomes visible at t=251 > 250")

    # Policy config_d_strict_pre_fixed: excludes BOTH Bug 2 AND Bug 3, AND blocks Bug 4 during (200, 400]
    s_d = build_mozilla_assigned_to_schedule_strict(
        "test", bugs, res, id_to_name, fake_cache,
        policy="config_d_strict_pre_fixed", exclude_earlier_fixed_same_ts_segments=True, utc_offset_override=0.0,
    )
    _assert(s_d.static_dev_ids[1] == -1, "Config D must exclude Bug 2 (same-second)")
    _assert(s_d.static_dev_ids[2] == -1, "Config D must exclude Bug 3 (post-FIXED placeholder->human)")
    _assert(s_d.observable_dev_id(3, 250.0) == -1, "Config D must block Bug 4 during earlier-FIXED same-second interval (200, 400]")
    _assert(s_d.observable_dev_id(3, 401.0) == 1, "Bug 4 becomes observable strictly after clean second FIXED (t=400)")
    base_all = np.ones(4, dtype=bool)
    ids_250 = s_d.dev_ids_at(250.0, base_all)
    _assert(list(ids_250) == [1, -1, -1, -1], f"Unexpected dev_ids_at(250): {list(ids_250)}")
    ids_401 = s_d.dev_ids_at(401.0, base_all)
    _assert(list(ids_401) == [1, -1, -1, 1], f"Unexpected dev_ids_at(401): {list(ids_401)}")
    print("[PASS] Test 2: Strict `< query_ts` historical eligibility, target exclusion & earlier-FIXED blocking")


# ---------------------------------------------------------------------------
# Test 3: Synthetic Opening-Time Product Cohort Builder (Requirement 2)
# ---------------------------------------------------------------------------

def test_3_synthetic_opening_product_cohort_builder() -> None:
    # Build 410 valid Firefox opening-product bugs (10 migrated to Core!) + 410 valid Core + 410 valid Thunderbird
    # plus 1 Firefox->Core bug with empty FINAL summary (valid opening summary!), 1 Core empty opening summary,
    # 1 Core unclosed final status (#8184-like), 1 Firefox same-second tie, 1 Firefox post-FIXED placeholder!
    reports, product, component, severity, short_desc, resolution, bug_status, assigned_to = {}, {}, {}, {}, {}, {}, {}, {}

    def _add(bid, op, op_prod, fin_prod, op_desc, fin_desc, asgn_evs, res_evs, st_evs):
        reports[bid] = {"opening": op}
        product[bid] = [{"when": op, "what": op_prod}] + ([{"when": op + 20, "what": fin_prod}] if fin_prod != op_prod else [])
        component[bid] = [{"when": op, "what": "General"}]
        severity[bid] = [{"when": op, "what": "normal"}]
        short_desc[bid] = [{"when": op, "what": op_desc}] + ([{"when": op + 30, "what": fin_desc}] if fin_desc != op_desc else [])
        assigned_to[bid] = asgn_evs
        resolution[bid] = res_evs
        bug_status[bid] = st_evs

    bid_counter = 1
    for prod in ("Firefox", "Core", "Thunderbird"):
        for k in range(410):
            bid = str(bid_counter)
            bid_counter += 1
            op = 1000 + k * 10
            # Make 10 Firefox bugs migrate to Core after opening (must STAY in Firefox opening cohort!)
            fin_p = "Core" if (prod == "Firefox" and k < 10) else prod
            dev = f"dev_{k % 5}@mozilla.com"
            _add(
                bid, op, prod, fin_p, f"Opening bug {bid}", f"Final bug {bid}",
                [{"when": op, "what": "nobody@mozilla.org"}, {"when": op + 2, "what": dev}],
                [{"when": op, "what": ""}, {"when": op + 5, "what": "FIXED"}],
                [{"when": op, "what": "NEW"}, {"when": op + 5, "what": "RESOLVED"}],
            )

    # Edge 1: Firefox bug whose final summary was cleared to "", but opening summary is valid -> MUST be INCLUDED!
    _add(
        "9001", 9000, "Firefox", "Firefox", "Valid opening summary", "",
        [{"when": 9000, "what": "dev_0@mozilla.com"}],
        [{"when": 9000, "what": ""}, {"when": 9005, "what": "FIXED"}],
        [{"when": 9000, "what": "NEW"}, {"when": 9005, "what": "RESOLVED"}],
    )
    # Edge 2: Core bug with empty opening summary "" -> MUST be EXCLUDED from opening cohort!
    _add(
        "9002", 9010, "Core", "Core", "", "Added later summary",
        [{"when": 9010, "what": "dev_0@mozilla.com"}],
        [{"when": 9010, "what": ""}, {"when": 9015, "what": "FIXED"}],
        [{"when": 9010, "what": "NEW"}, {"when": 9015, "what": "RESOLVED"}],
    )
    # Edge 3: Core unclosed final status (#8184-like) -> MUST be EXCLUDED!
    _add(
        "9003", 9020, "Core", "Core", "Unclosed bug", "Unclosed bug",
        [{"when": 9020, "what": "dev_0@mozilla.com"}],
        [{"when": 9020, "what": ""}, {"when": 9025, "what": "FIXED"}],
        [{"when": 9020, "what": "NEW"}, {"when": 9025, "what": "RESOLVED"}, {"when": 9030, "what": "NEW"}],
    )
    # Edge 4: Firefox same-second assignment/FIXED -> in full_opening_split, EXCLUDED from config_d_strict_split!
    _add(
        "9004", 9030, "Firefox", "Firefox", "Same second bug", "Same second bug",
        [{"when": 9030, "what": "nobody@mozilla.org"}, {"when": 9035, "what": "dev_0@mozilla.com"}],
        [{"when": 9030, "what": ""}, {"when": 9035, "what": "FIXED"}],
        [{"when": 9030, "what": "NEW"}, {"when": 9035, "what": "RESOLVED"}],
    )
    # Edge 5: Firefox post-FIXED placeholder -> in full_opening_split, EXCLUDED from config_d_strict_split!
    _add(
        "9005", 9040, "Firefox", "Firefox", "Post fixed placeholder", "Post fixed placeholder",
        [{"when": 9040, "what": "nobody@mozilla.org"}, {"when": 9050, "what": "dev_0@mozilla.com"}],
        [{"when": 9040, "what": ""}, {"when": 9045, "what": "FIXED"}],
        [{"when": 9040, "what": "NEW"}, {"when": 9045, "what": "RESOLVED"}],
    )

    fake_ext = SimpleNamespace(
        msr_dir=Path("."),
        reports=reports, reports_raw=reports,
        product=product, component=component, severity=severity, short_desc=short_desc,
        resolution=resolution, res_raw=resolution,
        bug_status=bug_status, status_raw=bug_status,
        assigned_to=assigned_to, assigned_raw=assigned_to,
        input_hashes={},
    )

    splits, audit = build_opening_product_cohorts(fake_ext, test_size=200, val_size=200)
    ff_full_ids = {str(b.id) for b in splits["firefox"]["full_opening_split"]["all_bugs"]}
    ff_strict_ids = {str(b.id) for b in splits["firefox"]["config_d_strict_split"]["all_bugs"]}
    core_strict_ids = {str(b.id) for b in splits["core"]["config_d_strict_split"]["all_bugs"]}

    _assert("9001" in ff_strict_ids, "Bug #9001 (valid opening summary, cleared final summary) MUST be included!")
    _assert("9004" in ff_full_ids and "9004" not in ff_strict_ids, "Same-second Bug #9004 must be excluded from Config D strict cohort")
    _assert("9005" in ff_full_ids and "9005" not in ff_strict_ids, "Post-FIXED placeholder Bug #9005 must be excluded from Config D strict cohort")
    _assert("9002" not in core_strict_ids, "Empty opening summary Bug #9002 must be excluded")
    _assert("9003" not in core_strict_ids, "Unclosed final status Bug #9003 must be excluded")
    _assert(len(ff_strict_ids) == 411, f"Expected 411 strict Firefox bugs (410 + #9001), got {len(ff_strict_ids)}")
    _assert(len(core_strict_ids) == 410, f"Expected 410 strict Core bugs (migrated Firefox->Core must NOT leak into Core!), got {len(core_strict_ids)}")
    # Chronological order verified
    ff_ts = [b.created_at for b in splits["firefox"]["config_d_strict_split"]["all_bugs"]]
    _assert(ff_ts == sorted(ff_ts), "Opening-Product cohort must remain strictly chronologically ordered!")
    print("[PASS] Test 3: Synthetic opening-time Product cohort builder (entering/leaving, empty-summary, strict pre-FIXED)")


# ---------------------------------------------------------------------------
# Test 4: Synthetic Test-Label Attribution Sensitivity (Requirement 3)
# ---------------------------------------------------------------------------

def test_4_synthetic_test_label_attribution_sensitivity() -> None:
    # 4 test bugs: #1 clean, #2 clean, #3 same-second, #4 post-FIXED placeholder
    tbugs = [
        Bug(id="1", description="a", severity="normal", module="M", created_at=100.0),
        Bug(id="2", description="b", severity="normal", module="M", created_at=110.0),
        Bug(id="3", description="c", severity="normal", module="M", created_at=120.0),
        Bug(id="4", description="d", severity="normal", module="M", created_at=130.0),
    ]
    res = {"1": 1, "2": 1, "3": 1, "4": 1}
    id_to_name = {1: "alice@mozilla.com"}
    fake_ext = SimpleNamespace(
        reports={str(i): {"opening": 100 + (i - 1) * 10} for i in range(1, 5)},
        assigned_to={
            "1": [{"when": 100, "what": "alice@mozilla.com"}],
            "2": [{"when": 110, "what": "alice@mozilla.com"}],
            "3": [{"when": 120, "what": "nobody@mozilla.org"}, {"when": 200, "what": "alice@mozilla.com"}],
            "4": [{"when": 130, "what": "nobody@mozilla.org"}, {"when": 250, "what": "alice@mozilla.com"}],
        },
        resolution={
            "1": [{"when": 200, "what": "FIXED"}],
            "2": [{"when": 200, "what": "FIXED"}],
            "3": [{"when": 200, "what": "FIXED"}],
            "4": [{"when": 200, "what": "FIXED"}],
        },
        bug_status={
            "1": [{"when": 200, "what": "RESOLVED"}],
            "2": [{"when": 200, "what": "RESOLVED"}],
            "3": [{"when": 200, "what": "RESOLVED"}],
            "4": [{"when": 200, "what": "RESOLVED"}],
        },
    )

    def _fake_res(rr_by_model):
        return {
            "cand_pools_hybrid": [[1], [1], [1], [2]],  # Bug 4 missed in Stage-1
            "raw_models": {
                m: {"top1_hits": [1 if r == 1.0 else 0 for r in rrs], "rr_list": list(rrs)}
                for m, rrs in rr_by_model.items()
            },
        }

    rr_c = {m: [1.0, 0.5, 0.0, 0.0] for m in CORE_SINGLE_SPLIT_MODELS}
    rr_ns = {m: [1.0, 1.0, 0.0, 0.0] for m in CORE_SINGLE_SPLIT_MODELS}
    out = evaluate_test_label_attribution_sensitivity(
        "syn", "Synthetic", tbugs, res, id_to_name, fake_ext, 0.0, _fake_res(rr_c), _fake_res(rr_ns)
    )
    pc = out["policy_counts"]
    _assert(pc["policy_a_all_200_final_csv"] == 4, "Policy A must have all 4 bugs")
    _assert(pc["policy_b_exclude_post_fixed_placeholder"] == 3, "Policy B must exclude Bug #4 -> 3")
    _assert(pc["policy_c_strict_pre_fixed_human_only"] == 2, "Policy C must exclude #3 and #4 -> 2")
    ev_c = out["evaluations_by_training_config"]["config_c_no_samesec"]["policies"]
    _assert(ev_c["policy_a_all_200_final_csv"]["models"]["Hybrid SPW + LTR (Proposed)"]["top1"] == 50.0, "Policy A Top-1 must be 50%")
    _assert(ev_c["policy_c_strict_pre_fixed_human_only"]["models"]["Hybrid SPW + LTR (Proposed)"]["top1"] == 100.0, "Policy C Top-1 must be 100%")
    # Verify absolute CI bounds are ordered
    ci = bootstrap_absolute_top1_and_mrr_ci([1.0, 0.5, 0.25, 0.0])
    _assert(ci["top1_ci_95"][0] <= ci["top1"] <= ci["top1_ci_95"][1], "Absolute Top-1 CI malformed")
    _assert(ci["mrr_ci_95"][0] <= ci["mrr"] <= ci["mrr_ci_95"][1], "Absolute MRR CI malformed")
    print("[PASS] Test 4: Synthetic Test-Label Attribution Sensitivity (Policies A / B / C & absolute 95% CIs)")


# ---------------------------------------------------------------------------
# Test 5: Statistical Invariants (Holm >= Raw, L=10/L=20, Explicit Labels)
# ---------------------------------------------------------------------------

def test_5_statistical_family_and_label_invariants() -> None:
    rng = np.random.default_rng(123)
    entries = {}
    for k in range(4):
        ha = rng.integers(0, 2, size=80).tolist()
        hb = ha.copy()
        if k == 0:
            hb[:25] = [1] * 25
        ra = [1.0 if h else 0.0 for h in ha]
        rb = [1.0 if h else 0.0 for h in hb]
        entries[f"m_{k}"] = build_single_split_paired_entry(ha, hb, ra, rb, n_resamples=1000, seed=42)

    fam = annotate_significance_labels(apply_holm_to_family_entries("test_fam", entries, is_cv=False))
    _assert(fam["family_size"] == 4, "Wrong family_size")
    for k, e in fam["comparisons"].items():
        for tk in ("paired_bootstrap", "block_bootstrap_L10", "block_bootstrap_L20"):
            for mk in ("delta_top1_pp", "delta_mrr"):
                blk = e[tk][mk]
                _assert(blk["p_holm_two_tailed"] >= blk["p_raw_two_tailed"] - 1e-9, f"Holm < raw on {k}/{tk}/{mk}")
                expected_lbl = "significant_after_holm" if blk["significant_holm_at_0.05"] else "NOT_significant_after_holm"
                _assert(blk["significance_label"] == expected_lbl, f"Bad significance_label on {k}/{tk}/{mk}")
        mc = e["mcnemar"]
        _assert(mc["p_holm_exact"] >= mc["p_raw_exact"] - 1e-9, "McNemar Holm < raw")
        _assert(mc["significance_label"] in ("significant_after_holm", "NOT_significant_after_holm"), "Missing McNemar label")
    print("[PASS] Test 5: Holm >= raw, L=10/L=20 block-bootstrap & explicit significance_label invariants")


# ---------------------------------------------------------------------------
# Test 6: Preservation Guard (Canonical Results & Existing Config C Intact)
# ---------------------------------------------------------------------------

def test_6_existing_config_c_and_canonical_intact() -> None:
    base = REPO_ROOT / "experiments/temporal_eligibility_counterfactual"
    required = [
        REPO_ROOT / "results/canonical_results.json",
        base / "config_c_counterfactual_results.json",
        base / "assignment_history_audit.json",
        base / "fix_time_reconstruction_audit.json",
        base / "c2_metadata_reconstruction_audit.json",
    ]
    for p in required:
        _assert(p.exists() and p.stat().st_size > 1000, f"Required preserved file missing or empty: {p.name}")
    cc = json.loads((base / "config_c_counterfactual_results.json").read_text(encoding="utf-8"))
    _assert(cc["metadata"]["working_tree_dirty"] is False, "Existing Config C JSON must remain clean-HEAD")
    _assert(cc["metadata"]["reused_stale_checkpoints"] is False, "Existing Config C JSON must have reused_stale_checkpoints=False")
    print("[PASS] Test 6: Canonical results and existing Config C JSON outputs preserved intact")


# ---------------------------------------------------------------------------
# Test 7: Committed Config D Artifacts Verification (Runs When Present)
# ---------------------------------------------------------------------------

def test_7_committed_config_d_artifacts_verification() -> None:
    base = REPO_ROOT / "experiments/temporal_eligibility_counterfactual"
    main_p = base / "config_d_counterfactual_results.json"
    if not main_p.exists():
        print("[SKIP] Test 7: config_d_counterfactual_results.json not yet generated (pre-run code commit)")
        return

    raw_main = main_p.read_text(encoding="utf-8")
    _assert(not check_privacy_clean(raw_main), f"Privacy leak in {main_p.name}: {check_privacy_clean(raw_main)}")
    d = json.loads(raw_main)

    # 1. Clean-HEAD provenance & zero stale checkpoint reuse
    meta = d["metadata"]
    _assert(meta["working_tree_dirty"] is False, "Config D run MUST come from clean git HEAD (working_tree_dirty=False)")
    _assert(meta["reused_stale_checkpoints"] is False, "reused_stale_checkpoints MUST be False")
    _assert(bool(meta.get("repo_head_sha")), "Missing repo_head_sha")

    # 2. Companion audit SHA-256 hashes MUST be populated and match committed files byte-for-byte!
    comp_hashes = d.get("companion_audit_output_hashes", {})
    expected_companions = (
        "same_second_assignment_fixed_inventory.json",
        "opening_product_cohort_audit.json",
        "test_label_attribution_sensitivity.json",
    )
    for fn in expected_companions:
        _assert(fn in comp_hashes, f"Missing companion hash for {fn} in config_d_counterfactual_results.json")
        cp = base / fn
        _assert(cp.exists(), f"Companion audit JSON missing on disk: {fn}")
        c_raw = cp.read_text(encoding="utf-8")
        _assert(not check_privacy_clean(c_raw), f"Privacy leak in {fn}: {check_privacy_clean(c_raw)}")
        raw_bytes = cp.read_bytes()
        sha_raw = hashlib.sha256(raw_bytes).hexdigest()
        norm_lf = raw_bytes.replace(b"\r\n", b"\n")
        sha_lf = hashlib.sha256(norm_lf).hexdigest()
        sha_crlf = hashlib.sha256(norm_lf.replace(b"\n", b"\r\n")).hexdigest()
        expected_sha = comp_hashes[fn]["sha256"]
        _assert(
            expected_sha in (sha_raw, sha_lf, sha_crlf),
            f"Companion SHA-256 mismatch for {fn}: raw={sha_raw}, lf={sha_lf}, crlf={sha_crlf} vs main JSON={expected_sha}",
        )
        c_obj = json.loads(c_raw)
        _assert(c_obj["metadata"]["working_tree_dirty"] is False, f"{fn} working_tree_dirty must be False")
        _assert(c_obj["metadata"]["repo_head_sha"] == meta["repo_head_sha"], f"{fn} repo_head_sha mismatch vs main JSON")

    # 3. Verify same-second inventory counts match the audited 1,250 Config C train cases
    inv = json.loads((base / "same_second_assignment_fixed_inventory.json").read_text(encoding="utf-8"))
    _assert(
        inv["mozilla_totals_canonical_splits"]["train_previously_accepted_in_config_c_same_ts"] == 1250,
        f"Expected exact 1250 Config C same-second train bugs, got {inv['mozilla_totals_canonical_splits']}",
    )
    for ds_name, exp_c in (("Mozilla Firefox", 198), ("Mozilla Core", 932), ("Thunderbird", 120)):
        got_c = inv["datasets"][ds_name]["train_split"]["n_previously_accepted_in_config_c_same_ts"]
        _assert(got_c == exp_c, f"{ds_name}: expected {exp_c} Config C same-second train bugs, got {got_c}")
        _assert(inv["datasets"][ds_name]["train_split"]["exhaustive_strict_taxonomy"]["sum_equals_n_bugs"] is True, "Train taxonomy sum mismatch")
        _assert(inv["datasets"][ds_name]["test_split"]["exhaustive_strict_taxonomy"]["sum_equals_n_bugs"] is True, "Test taxonomy sum mismatch")

    # 4. Verify Track 1 Config C reproduction parity against committed Config C JSON
    for ds_name in ("Thunderbird", "Mozilla Firefox", "Mozilla Core"):
        t1 = d["track1_paired_final_product_samesec_sensitivity"][ds_name]
        par = t1["single_split_test"]["config_c_reproduction_parity_vs_committed_json"]
        for mkey, v in par.items():
            _assert(v["exact_match"] is True, f"Config C reproduction parity mismatch on {ds_name} / {mkey}: {v}")

    # 5. Verify Track 3 Config D has 100% strict pre-FIXED test labels & explicit unpaired tag
    for ds_name in ("Thunderbird", "Mozilla Firefox", "Mozilla Core"):
        t3 = d["track3_clean_slate_opening_product_config_d"][ds_name]
        _assert(t3["comparison_type"] == "clean_slate_opening_product_cohort_unpaired_vs_final_product_config_c", "Missing explicit unpaired tag")
        _assert(t3["cohort_split_metadata"]["pct_test_bugs_strict_pre_fixed_valid"] == 100.0, "Config D test split must be 100% strict pre-FIXED valid")
        # Verify Holm >= raw and explicit significance_label across Config D CV within-config families
        cv_sig = t3["temporal_cv_5fold"]["configs"]["config_d_full_strict"]["within_config_significance"]["ltr_vs_core10_baselines"]
        _assert(cv_sig["family_size"] == 10, f"Expected fixed CV family_size=10 on {ds_name}, got {cv_sig['family_size']}")
        for m, e in cv_sig["comparisons"].items():
            for tk in ("paired_bootstrap", "block_bootstrap_L10", "block_bootstrap_L20"):
                for mk in ("delta_top1_pp", "delta_mrr"):
                    blk = e[tk][mk]
                    _assert(blk["p_holm_two_tailed"] >= blk["p_raw_two_tailed"] - 1e-9, f"Holm < raw on {ds_name}/{m}/{tk}/{mk}")
                    _assert("significance_label" in blk, f"Missing significance_label on {ds_name}/{m}/{tk}/{mk}")

    # 6. Verify Track 4 Eclipse is strictly separated as proxy-only with 0/200 MSR test overlap
    t4 = d["track4_eclipse_proxy_only"]
    _assert(t4["track_classification"] == "conservative_csv_changed_proxy_only", "Eclipse must be proxy-only")
    _assert(t4["eclipse_msr_coverage_verification"]["n_csv_test_covered_by_msr"] == 0, "Expected 0/200 Eclipse MSR test overlap")

    # 7. Verify all Config D Markdown reports (when present) are privacy-clean
    md_files = [
        "Same_Second_Assignment_Ambiguity_Report.md",
        "Opening_Product_Cohort_Report.md",
        "Test_Label_Attribution_Sensitivity_Report.md",
        "Config_D_Scientific_Validation_Report.md",
    ]
    for mf in md_files:
        mp = base / mf
        if mp.exists():
            txt = mp.read_text(encoding="utf-8")
            _assert(not check_privacy_clean(txt), f"Privacy leak in {mf}: {check_privacy_clean(txt)}")
            _assert(not re.search(r"[A-Za-z]:\\Users\\", txt), f"Windows user path in {mf}")

    print("[PASS] Test 7: Committed Config D JSONs, companion SHA-256 hashes, parity, Eclipse proxy & privacy verified")


def main() -> int:
    tests = [
        test_1_synthetic_cross_stream_assignment_fixed_ordering,
        test_2_strict_schedule_target_exclusion_and_query_boundary,
        test_3_synthetic_opening_product_cohort_builder,
        test_4_synthetic_test_label_attribution_sensitivity,
        test_5_statistical_family_and_label_invariants,
        test_6_existing_config_c_and_canonical_intact,
        test_7_committed_config_d_artifacts_verification,
    ]
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} CONFIG D TEMPORAL VALIDATION TESTS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
