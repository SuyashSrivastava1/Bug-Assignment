"""
scripts/test_c1_c2_temporal_integrity.py

Comprehensive Adversarial & Regression Test Suite for C-1 (Strict Completion-Time
Temporal Isolation) and C-2 (Opening-Time Input Field & Cohort Reconstruction).

Exercises ALL 15 mandatory adversarial scenarios directly against production modules:
  - `src.evaluation.temporal_eligibility`
  - `src.models.assigner.BugAssigner`
  - `src.models.ltr_data_builder.LTRDataBuilder`
  - `src.models.alkhazi_ltr.AlkhaziLTRBaseline`
  - `scripts.parse_msr2013.parse_and_export`
  - `scripts.run_baselines` (`extract_candidates_and_recall`, `evaluate_popularity`,
    `evaluate_tfidf_variants`, `evaluate_svm`)
  - `scripts.run_stage1_diagnostics.compute_recall_at_k`

Run from project root:
    python scripts/test_c1_c2_temporal_integrity.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.temporal_eligibility import (
    AMBIGUOUS_FIELD,
    MISSING_FIELD,
    TemporalEligibilityContext,
    build_bug_temporal_record,
    classify_bug_assignment_history_strict,
    extract_opening_field_value,
    load_temporal_sidecar,
    save_temporal_sidecar,
)
from src.loaders.csv_loader import load as csv_load
from src.loaders.base import build_developers
from src.models.alkhazi_ltr import AlkhaziLTRBaseline
from src.models.assigner import BugAssigner
from src.models.bug import Bug
from src.models.developer import Developer
from src.models.ltr_data_builder import LTRDataBuilder
from scripts.parse_msr2013 import parse_and_export
from scripts.run_baselines import (
    evaluate_popularity,
    evaluate_svm,
    evaluate_tfidf_variants,
    extract_candidates_and_recall,
)
from scripts.run_stage1_diagnostics import compute_recall_at_k


PASS_COUNT = 0
FAIL_COUNT = 0
RESULTS: list[dict] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    global PASS_COUNT, FAIL_COUNT
    if condition:
        PASS_COUNT += 1
        RESULTS.append({"test": name, "status": "PASS", "detail": detail})
        print(f"  [PASS] {name}")
    else:
        FAIL_COUNT += 1
        RESULTS.append({"test": name, "status": "FAIL", "detail": detail})
        print(f"  [FAIL] {name}" + (f" :: {detail}" if detail else ""))


def _make_dev_pool() -> tuple[list[Developer], dict[int, str]]:
    devs = [
        Developer(1, "alice@dev.org", experience=1, fix_time=5.0, success_rate=100.0, workload=0.0, domain_skill=60.0),
        Developer(2, "bob@dev.org", experience=1, fix_time=5.0, success_rate=100.0, workload=0.0, domain_skill=60.0),
        Developer(3, "carol@dev.org", experience=1, fix_time=5.0, success_rate=100.0, workload=0.0, domain_skill=60.0),
    ]
    id_to_name = {d.id: d.name for d in devs}
    return devs, id_to_name


def _write_mini_msr_archive(msr_dir: Path, payload_by_file: dict[str, dict]) -> None:
    msr_dir.mkdir(parents=True, exist_ok=True)
    for fn, inner in payload_by_file.items():
        top_key = fn.replace(".json", "")
        (msr_dir / fn).write_text(json.dumps({top_key: inner}), encoding="utf-8")


def _make_ctrl_bug() -> tuple[Bug, dict, dict, dict]:
    """Unrelated earlier completed control bug (dev=3, component='Printing') so TF-IDF max_df=0.8 has >=2 docs."""
    b = Bug("9000", "unrelated printer spooler margin configuration", "minor", "Printing",
            created_at=100.0, closed_at=200.0, fix_time_hours=2.0, product="Other")
    return (
        b,
        {"9000": [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}]},
        {"9000": [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}]},
        {"9000": [{"when": 100, "what": "carol@dev.org"}]},
    )


# ---------------------------------------------------------------------------
# SCENARIO 1: Opened before query, resolved AFTER query
# ---------------------------------------------------------------------------
def test_scenario_1_future_resolution() -> None:
    print("\n--- Scenario 1: Opened before query, resolved AFTER query ---")
    devs, id_to_name = _make_dev_pool()
    h_ctrl, rc, sc, ac = _make_ctrl_bug()
    h1 = Bug("101", "segmentation fault in layout parser module", "critical", "Layout",
             created_at=1000.0, closed_at=3000.0, fix_time_hours=10.0, product="Firefox")
    q1 = Bug("201", "segmentation fault in layout parser module crash", "critical", "Layout",
             created_at=2000.0, closed_at=4000.0, fix_time_hours=5.0, product="Firefox")
    res = {"9000": 3, "101": 1, "201": 1}

    ctx = TemporalEligibilityContext.from_raw_event_dicts(
        "synth", [h_ctrl, h1], res, id_to_name,
        resolution_events={**rc, "101": [{"when": 1000, "what": ""}, {"when": 3000, "what": "FIXED"}]},
        status_events={**sc, "101": [{"when": 1000, "what": "NEW"}, {"when": 3000, "what": "RESOLVED"}]},
        assigned_events={**ac, "101": [{"when": 1000, "what": "alice@dev.org"}]},
    )

    obs, elig, _, _ = ctx.resolve_at(2000.0)
    check("S1.1: Future-resolved bug is ineligible at t_q=2000 (while prior control bug is eligible)",
          bool(elig[1]) is False and int(obs[1]) == -1 and bool(elig[0]) is True and int(obs[0]) == 3)

    assigner = BugAssigner(alpha=0.5)
    assigner.fit([h_ctrl, h1], devs, res, temporal_context=ctx)
    v_idx, exp, ft, ds, cm = assigner._get_temporal_stats(devs[0], q1, bug_idx=None)
    check("S1.2: Future resolution cannot increase developer experience or comp_match",
          len(v_idx) == 0 and exp == 0.0 and ds == 50.0 and cm is False,
          f"got exp={exp}, ds={ds}, cm={cm}")

    c30, c90, rec_d = assigner._get_recency_features(1, q1, bug_idx=None)
    check("S1.3: Future resolution cannot affect recency features",
          (c30, c90, rec_d) == (0.0, 0.0, 3650.0), f"got {(c30, c90, rec_d)}")

    cfeats, _ = assigner._get_candidate_features_with_embedding(q1, k=5)
    cand_ids = [d.id for d, _ in (cfeats or [])]
    check("S1.4: Future resolution excluded from BugAssigner Stage-1 candidates (dev 1 absent)",
          1 not in cand_ids and cand_ids == [3], f"got {cand_ids}")

    r_diag = compute_recall_at_k(assigner, [q1], res, [5], alpha=0.5)
    check("S1.5: Future resolution excluded from Stage-1 Recall@K diagnostics",
          r_diag["by_k"]["5"]["hits"] == 0, f"got {r_diag}")

    pools, ret, rec_pct, hits, _, sims_d, sims_s = extract_candidates_and_recall(assigner, [q1], res, devs, k=5)
    check("S1.6: Future resolution excluded from run_baselines Stage-1 recall",
          hits == 0 and 1 not in pools[0], f"hits={hits}, pools={pools}")

    pop = evaluate_popularity([h_ctrl, h1], [q1], res, temporal_context=ctx)
    check("S1.7: Future resolution excluded from Popularity baseline (dev 1 not ranked)",
          pop["top1"] == 0.0 and pop["mrr"] == 0.0)

    # LTRDataBuilder with [h_ctrl, h1 (fixed@3000), q1 (opened@2000, fixed@4000)]
    ctx2 = TemporalEligibilityContext.from_raw_event_dicts(
        "synth", [h_ctrl, h1, q1], res, id_to_name,
        resolution_events={
            **rc,
            "101": [{"when": 1000, "what": ""}, {"when": 3000, "what": "FIXED"}],
            "201": [{"when": 2000, "what": ""}, {"when": 4000, "what": "FIXED"}],
        },
        status_events={
            **sc,
            "101": [{"when": 1000, "what": "NEW"}, {"when": 3000, "what": "RESOLVED"}],
            "201": [{"when": 2000, "what": "NEW"}, {"when": 4000, "what": "RESOLVED"}],
        },
        assigned_events={
            **ac,
            "101": [{"when": 1000, "what": "alice@dev.org"}],
            "201": [{"when": 2000, "what": "alice@dev.org"}],
        },
    )
    a2 = BugAssigner(alpha=0.5)
    a2.fit([h_ctrl, h1, q1], devs, res, temporal_context=ctx2)
    X_l, y_l, g_l, _ = LTRDataBuilder(a2).build_training_data([h_ctrl, h1, q1], res, k=5)
    check("S1.8: LTRDataBuilder emits 0 training rows when prior dev-1 bug is unresolved at query time",
          len(g_l) == 0 and X_l.shape[0] == 0, f"groups={g_l}")

    alk = AlkhaziLTRBaseline(k=5)
    alk.fit([h_ctrl, h1], res, temporal_context=ctx, id_to_name=id_to_name)
    X_alk = alk._extract_features_for_bug(q1, None, np.array([0.05, 0.99]), np.array([1, 0]), [1])
    check("S1.9: Alkhazi features return 0 exp, 0 comp_match, 0 sim_max for future-resolved bug",
          X_alk[0, 10] == 0.0 and X_alk[0, 5] == 0.0 and X_alk[0, 0] == 0.0 and X_alk[0, 13] == 3650.0,
          f"row={X_alk[0].tolist()}")

    b_bugs, b_res, _ = ctx.filter_batch_training_at([h_ctrl, h1], 2000.0)
    check("S1.10: Batch classifier filter at T_split=2000 excludes future-resolved bug (retains only control)",
          [b.id for b in b_bugs] == ["9000"], f"got {[b.id for b in b_bugs]}")


# ---------------------------------------------------------------------------
# SCENARIO 2: Opened before query, still UNRESOLVED at query time
# ---------------------------------------------------------------------------
def test_scenario_2_unresolved_bug() -> None:
    print("\n--- Scenario 2: Opened before query, still UNRESOLVED ---")
    devs, id_to_name = _make_dev_pool()
    h_ctrl, rc, sc, ac = _make_ctrl_bug()
    h1 = Bug("102", "memory leak in javascript garbage collector", "critical", "JS",
             created_at=1000.0, closed_at=1200.0, fix_time_hours=1.0, product="Core")
    q1 = Bug("202", "memory leak in javascript garbage collector", "critical", "JS",
             created_at=5000.0, closed_at=6000.0, fix_time_hours=2.0, product="Core")
    res = {"9000": 3, "102": 1, "202": 1}

    ctx = TemporalEligibilityContext.from_raw_event_dicts(
        "synth", [h_ctrl, h1], res, id_to_name,
        resolution_events={**rc, "102": [{"when": 1000, "what": ""}]},
        status_events={**sc, "102": [{"when": 1000, "what": "NEW"}]},
        assigned_events={**ac, "102": [{"when": 1000, "what": "alice@dev.org"}]},
    )
    obs, elig, _, _ = ctx.resolve_at(5000.0)
    check("S2.1: Unresolved bug is permanently ineligible", bool(elig[1]) is False and int(obs[1]) == -1)

    assigner = BugAssigner(alpha=0.5)
    assigner.fit([h_ctrl, h1], devs, res, temporal_context=ctx)
    v_idx, exp, _, ds, cm = assigner._get_temporal_stats(devs[0], q1, bug_idx=None)
    cfeats, _ = assigner._get_candidate_features_with_embedding(q1, k=5)
    cand_ids = [d.id for d, _ in (cfeats or [])]
    check("S2.2: Unresolved bug yields exp=0, ds=50, cm=False, dev 1 excluded from Stage-1",
          len(v_idx) == 0 and exp == 0.0 and ds == 50.0 and cm is False and 1 not in cand_ids,
          f"cand_ids={cand_ids}")


# ---------------------------------------------------------------------------
# SCENARIO 3: Fixed strictly before query (and exact boundary t_q == t_fix)
# ---------------------------------------------------------------------------
def test_scenario_3_fixed_before_query() -> None:
    print("\n--- Scenario 3: Fixed before query & exact timestamp boundary ---")
    devs, id_to_name = _make_dev_pool()
    h_ctrl, rc, sc, ac = _make_ctrl_bug()
    # Notice CSV closed_at=9000 (later edit) gives misleading CSV fix_time=999h;
    # exact Variant B FIXED duration is (4600 - 1000)/3600 = 1.0 hour!
    h1 = Bug("103", "null pointer dereference in sqlite storage", "critical", "Storage",
             created_at=1000.0, closed_at=9000.0, fix_time_hours=999.0, product="Firefox")
    q_eq = Bug("203a", "null pointer dereference in sqlite storage", "critical", "Storage",
               created_at=4600.0, product="Firefox")
    q_after = Bug("203b", "null pointer dereference in sqlite storage", "critical", "Storage",
                  created_at=5000.0, product="Firefox")
    res = {"9000": 3, "103": 1, "203a": 1, "203b": 1}

    ctx = TemporalEligibilityContext.from_raw_event_dicts(
        "synth", [h_ctrl, h1], res, id_to_name,
        resolution_events={**rc, "103": [{"when": 1000, "what": ""}, {"when": 4600, "what": "FIXED"}]},
        status_events={**sc, "103": [{"when": 1000, "what": "NEW"}, {"when": 4600, "what": "RESOLVED"}]},
        assigned_events={**ac, "103": [{"when": 1000, "what": "alice@dev.org"}]},
    )

    _, elig_eq, _, _ = ctx.resolve_at(4600.0)
    check("S3.1: Event at exact query_ts (t_fix == t_q) is excluded (strict <)", bool(elig_eq[1]) is False)

    assigner = BugAssigner(alpha=0.5)
    assigner.fit([h_ctrl, h1], devs, res, temporal_context=ctx)
    _, exp_eq, _, _, cm_eq = assigner._get_temporal_stats(devs[0], q_eq, bug_idx=None)
    check("S3.2: At exact boundary t_q==t_fix, exp=0 and comp_match=False", exp_eq == 0.0 and cm_eq is False)

    v_idx, exp, ft, ds, cm = assigner._get_temporal_stats(devs[0], q_after, bug_idx=None)
    check("S3.3: Strictly after t_fix, exp=1, exact Variant B ft=1.0h (not CSV 999h), ds=60, cm=True",
          len(v_idx) == 1 and exp == 1.0 and abs(ft - 1.0) < 1e-6 and ds == 60.0 and cm is True,
          f"got exp={exp}, ft={ft}, ds={ds}, cm={cm}")

    cfeats, _ = assigner._get_candidate_features_with_embedding(q_after, k=5)
    cand_ids = [d.id for d, _ in (cfeats or [])]
    check("S3.4: Strictly after t_fix, alice (dev 1) is retrieved as Stage-1 candidate",
          1 in cand_ids, f"got {cand_ids}")


# ---------------------------------------------------------------------------
# SCENARIO 4: Fixed before query, then REOPENED (both standard & Bugzilla 1.x)
# ---------------------------------------------------------------------------
def test_scenario_4_reopened_bugs() -> None:
    print("\n--- Scenario 4: Fixed then reopened (standard clear & Bugzilla 1.x status-only) ---")
    devs, id_to_name = _make_dev_pool()
    h_ctrl, rc, sc, ac = _make_ctrl_bug()
    # Bug A: standard reopen (clears resolution to "" at t=5000), then re-fixed at t=11800 (3h from 1000)
    h_std = Bug("104a", "tls handshake failure in network socket", "critical", "Net",
                created_at=1000.0, closed_at=11800.0, fix_time_hours=99.0, product="Core")
    # Bug B: legacy Bugzilla 1.x reopen (status=REOPENED at t=5000 WITHOUT clearing resolution=FIXED!)
    h_leg = Bug("104b", "tls handshake certificate failure in network socket", "critical", "Net",
                created_at=1000.0, closed_at=11800.0, fix_time_hours=99.0, product="Core")
    res = {"9000": 3, "104a": 1, "104b": 2}

    ctx = TemporalEligibilityContext.from_raw_event_dicts(
        "synth", [h_ctrl, h_std, h_leg], res, id_to_name,
        resolution_events={
            **rc,
            "104a": [{"when": 1000, "what": ""}, {"when": 4600, "what": "FIXED"},
                     {"when": 5000, "what": ""}, {"when": 11800, "what": "FIXED"}],
            "104b": [{"when": 1000, "what": ""}, {"when": 4600, "what": "FIXED"}],  # NOT cleared on reopen!
        },
        status_events={
            **sc,
            "104a": [{"when": 1000, "what": "NEW"}, {"when": 4600, "what": "RESOLVED"},
                     {"when": 5000, "what": "REOPENED"}, {"when": 11800, "what": "RESOLVED"}],
            "104b": [{"when": 1000, "what": "NEW"}, {"when": 4600, "what": "RESOLVED"},
                     {"when": 5000, "what": "REOPENED"}, {"when": 11800, "what": "RESOLVED"}],
        },
        assigned_events={
            **ac,
            "104a": [{"when": 1000, "what": "alice@dev.org"}],
            "104b": [{"when": 1000, "what": "bob@dev.org"}],
        },
    )

    assigner = BugAssigner(alpha=0.5)
    assigner.fit([h_ctrl, h_std, h_leg], devs, res, temporal_context=ctx)

    # t_q=4800 (during first closed window): BOTH eligible with Variant B ft = 1.0h (zero future re-fix leak!)
    q_win1 = Bug("q4_1", "tls handshake failure", "critical", "Net", created_at=4800.0, product="Core")
    _, e1a, ft1a, _, _ = assigner._get_temporal_stats(devs[0], q_win1, None)
    _, e1b, ft1b, _, _ = assigner._get_temporal_stats(devs[1], q_win1, None)
    check("S4.1: Inside first closed window (t=4800), both eligible with first-FIX duration 1.0h (no re-fix leak)",
          e1a == 1.0 and abs(ft1a - 1.0) < 1e-6 and e1b == 1.0 and abs(ft1b - 1.0) < 1e-6,
          f"a=({e1a},{ft1a}), b=({e1b},{ft1b})")

    # t_q=6000 (while reopened): BOTH INELIGIBLE (including legacy Bugzilla 1.x status-only REOPENED!)
    q_reop = Bug("q4_2", "tls handshake failure", "critical", "Net", created_at=6000.0, product="Core")
    _, e2a, _, _, cm2a = assigner._get_temporal_stats(devs[0], q_reop, None)
    _, e2b, _, _, cm2b = assigner._get_temporal_stats(devs[1], q_reop, None)
    cf_reop, _ = assigner._get_candidate_features_with_embedding(q_reop, k=5)
    reop_cands = [d.id for d, _ in (cf_reop or [])]
    check("S4.2: While reopened (t=6000), both standard & legacy Bugzilla 1.x bugs excluded from exp & Stage-1",
          e2a == 0.0 and e2b == 0.0 and cm2a is False and cm2b is False and (1 not in reop_cands) and (2 not in reop_cands),
          f"e2a={e2a}, e2b={e2b}, reop_cands={reop_cands}")

    # t_q=15000 (after re-resolution at 11800): both eligible again; standard bug has updated duration 3.0h!
    q_refix = Bug("q4_3", "tls handshake failure", "critical", "Net", created_at=15000.0, product="Core")
    _, e3a, ft3a, _, _ = assigner._get_temporal_stats(devs[0], q_refix, None)
    _, e3b, ft3b, _, _ = assigner._get_temporal_stats(devs[1], q_refix, None)
    check("S4.3: After re-resolution (t=15000), both re-enter eligibility with exact re-fix duration",
          e3a == 1.0 and abs(ft3a - 3.0) < 1e-6 and e3b == 1.0,
          f"a=({e3a},{ft3a}), b=({e3b},{ft3b})")


# ---------------------------------------------------------------------------
# SCENARIO 5: Status transition AFTER query
# ---------------------------------------------------------------------------
def test_scenario_5_post_query_status_transition() -> None:
    print("\n--- Scenario 5: Status transition AFTER query ---")
    devs, id_to_name = _make_dev_pool()
    # Bug A: FIXED+RESOLVED at 1500, reopened later at 3000 -> MUST be eligible at t_q=2000!
    h_a = Bug("105a", "font rendering crash on linux", "normal", "GFX", created_at=1000.0, closed_at=3000.0)
    # Bug B: resolution=FIXED at 1500, but status still NEW until RESOLVED at 3000 -> MUST be INELIGIBLE at t_q=2000!
    h_b = Bug("105b", "font rendering crash on linux", "normal", "GFX", created_at=1000.0, closed_at=3000.0)
    res = {"105a": 1, "105b": 2}

    ctx = TemporalEligibilityContext.from_raw_event_dicts(
        "synth", [h_a, h_b], res, id_to_name,
        resolution_events={
            "105a": [{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}, {"when": 3000, "what": ""}],
            "105b": [{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}],
        },
        status_events={
            "105a": [{"when": 1000, "what": "NEW"}, {"when": 1500, "what": "RESOLVED"}, {"when": 3000, "what": "REOPENED"}],
            "105b": [{"when": 1000, "what": "NEW"}, {"when": 3000, "what": "RESOLVED"}],
        },
        assigned_events={
            "105a": [{"when": 1000, "what": "alice@dev.org"}],
            "105b": [{"when": 1000, "what": "bob@dev.org"}],
        },
    )
    obs2000, elig2000, _, _ = ctx.resolve_at(2000.0)
    obs3500, elig3500, _, _ = ctx.resolve_at(3500.0)
    check("S5.1: Post-query REOPENED@3000 does not retroactively drop eligibility at t_q=2000",
          bool(elig2000[0]) is True and int(obs2000[0]) == 1 and bool(elig3500[0]) is False)
    check("S5.2: Post-query RESOLVED@3000 cannot make open-status bug eligible early at t_q=2000",
          bool(elig2000[1]) is False and bool(elig3500[1]) is True and int(obs3500[1]) == 2)


# ---------------------------------------------------------------------------
# SCENARIOS 6, 7, 8, 9: C-2 Opening-Time Component, Severity, Product, Summary
# ---------------------------------------------------------------------------
def test_scenarios_6_to_9_c2_opening_fields_and_cohort() -> None:
    print("\n--- Scenarios 6-9: C-2 Opening-Time Component, Severity, Product, Summary ---")
    # Direct parser checks
    st_c, val_c = extract_opening_field_value(
        [{"when": 1500, "what": "Networking"}, {"when": 1000, "what": "Layout"}], opening_ts=1000
    )
    check("S6.1: Opening Component ignores later post-triage edit regardless of array order",
          st_c == "ok" and val_c == "Layout", f"got {(st_c, val_c)}")

    st_s, val_s = extract_opening_field_value(
        [{"when": 1000, "what": "minor"}, {"when": 1500, "what": "critical"}], opening_ts=1000
    )
    check("S7.1: Opening Severity ignores later escalation", st_s == "ok" and val_s == "minor")

    st_p, val_p = extract_opening_field_value(
        [{"when": 1000, "what": "Firefox"}, {"when": 1500, "what": "Core"}], opening_ts=1000
    )
    check("S8.1: Opening Product ignores later product migration", st_p == "ok" and val_p == "Firefox")

    st_p_tie, val_p_tie = extract_opening_field_value(
        [{"when": 1000, "what": "Firefox"}, {"when": 1000, "what": "Core"}], opening_ts=1000
    )
    check("S8.2: Conflicting opening-Product tie rejected fail-closed",
          st_p_tie == "ambiguous_tie_at_opening" and val_p_tie == AMBIGUOUS_FIELD)

    st_d, val_d = extract_opening_field_value(
        [{"when": 1000, "what": "button color glitch in toolbar"},
         {"when": 1500, "what": "null pointer crash in sqlite database"}], opening_ts=1000
    )
    check("S9.1: Opening Summary ignores later post-triage rewrite",
          st_d == "ok" and val_d == "button color glitch in toolbar")

    # End-to-end verification through scripts/parse_msr2013.py -> csv_load -> BugAssigner & Alkhazi!
    with tempfile.TemporaryDirectory(prefix="c2_mini_msr_") as td:
        td_path = Path(td)
        msr_dir = td_path / "msr"
        out_dir = td_path / "data"

        # Bug 1001: opened in Firefox/Layout/minor with "button color glitch in toolbar",
        #           LATER mutated to Core/Networking/critical with "null pointer crash in sqlite database"
        # Bug 1002: opened in Firefox/Networking/normal, valid control bug
        # Bug 1003: opened in Firefox with same-second assigned_to==FIXED -> MUST be excluded by parse_msr2013!
        _write_mini_msr_archive(msr_dir, {
            "reports.json": {
                "1001": {"opening": 1000000000},
                "1002": {"opening": 1000010000},
                "1003": {"opening": 1000020000},
            },
            "product.json": {
                "1001": [{"when": 1000000000, "what": "Firefox"}, {"when": 1000005000, "what": "Core"}],
                "1002": [{"when": 1000010000, "what": "Firefox"}],
                "1003": [{"when": 1000020000, "what": "Firefox"}],
            },
            "component.json": {
                "1001": [{"when": 1000000000, "what": "Layout"}, {"when": 1000005000, "what": "Networking"}],
                "1002": [{"when": 1000010000, "what": "Networking"}],
                "1003": [{"when": 1000020000, "what": "Layout"}],
            },
            "severity.json": {
                "1001": [{"when": 1000000000, "what": "minor"}, {"when": 1000005000, "what": "critical"}],
                "1002": [{"when": 1000010000, "what": "normal"}],
                "1003": [{"when": 1000020000, "what": "normal"}],
            },
            "short_desc.json": {
                "1001": [{"when": 1000000000, "what": "button color glitch in toolbar"},
                         {"when": 1000005000, "what": "null pointer crash in sqlite database"}],
                "1002": [{"when": 1000010000, "what": "http proxy timeout error"}],
                "1003": [{"when": 1000020000, "what": "menu shortcut broken"}],
            },
            "resolution.json": {
                "1001": [{"when": 1000000000, "what": ""}, {"when": 1000003600, "what": "FIXED"}],
                "1002": [{"when": 1000010000, "what": ""}, {"when": 1000013600, "what": "FIXED"}],
                "1003": [{"when": 1000020000, "what": ""}, {"when": 1000023600, "what": "FIXED"}],
            },
            "bug_status.json": {
                "1001": [{"when": 1000000000, "what": "NEW"}, {"when": 1000003600, "what": "RESOLVED"}],
                "1002": [{"when": 1000010000, "what": "NEW"}, {"when": 1000013600, "what": "RESOLVED"}],
                "1003": [{"when": 1000020000, "what": "NEW"}, {"when": 1000023600, "what": "RESOLVED"}],
            },
            "assigned_to.json": {
                "1001": [{"when": 1000000000, "what": "alice@dev.org"}],
                "1002": [{"when": 1000010000, "what": "bob@dev.org"}],
                "1003": [{"when": 1000020000, "what": "nobody@mozilla.org"},
                         {"when": 1000023600, "what": "carol@dev.org"}],  # Same-second tie!
            },
        })

        parse_and_export(msr_dir=msr_dir, output_dir=out_dir, write_manifest=True)
        ff_bugs, ff_stats = csv_load(out_dir / "mozilla_firefox" / "mozilla_firefox.csv")
        core_bugs, _ = csv_load(out_dir / "mozilla_core" / "mozilla_core.csv")
        ff_recs, _ = load_temporal_sidecar(out_dir / "mozilla_firefox" / "temporal_events.json.gz")

        ff_ids = [b.id for b in ff_bugs]
        check("S8.3: Future Product change (Firefox->Core) keeps Bug 1001 in Firefox and out of Core",
              "1001" in ff_ids and len(core_bugs) == 0, f"ff={ff_ids}, core={[b.id for b in core_bugs]}")
        check("S11.4: parse_msr2013 excludes same-second assigned_to==FIXED Bug 1003",
              "1003" not in ff_ids and ff_ids == ["1001", "1002"], f"ff={ff_ids}")

        b1001 = next(b for b in ff_bugs if b.id == "1001")
        check("S6.2: Exported Bug 1001 retains opening Component 'Layout' (not post-triage 'Networking')",
              b1001.module == "Layout", f"got {b1001.module!r}")
        check("S7.2: Exported Bug 1001 retains opening Severity 'minor' (not post-triage 'critical')",
              b1001.severity == "minor", f"got {b1001.severity!r}")
        check("S9.2: Exported Bug 1001 retains opening Summary (not post-triage rewrite)",
              b1001.description == "button color glitch in toolbar", f"got {b1001.description!r}")

        # Verify downstream BugAssigner & Alkhazi use opening Component, Severity & Summary
        ff_devs, ff_res = build_developers(ff_stats)
        ff_id_to_name = {d.id: d.name for d in ff_devs}
        alice_id = next(d.id for d in ff_devs if d.name == "alice@dev.org")
        alice_dev = next(d for d in ff_devs if d.id == alice_id)
        ff_ctx = TemporalEligibilityContext.from_records("firefox", ff_bugs, ff_res, ff_id_to_name, ff_recs)

        a = BugAssigner(alpha=0.5)
        a.fit(ff_bugs, ff_devs, ff_res, temporal_context=ff_ctx)

        # Query in post-triage component 'Networking' -> alice MUST NOT get comp_match!
        q_net = Bug("9991", "button color glitch in toolbar", "normal", "Networking",
                    created_at=1000009000.0, product="Firefox")
        q_lay = Bug("9992", "button color glitch in toolbar", "normal", "Layout",
                    created_at=1000009000.0, product="Firefox")
        _, _, _, _, cm_net = a._get_temporal_stats(alice_dev, q_net, None)
        _, _, _, _, cm_lay = a._get_temporal_stats(alice_dev, q_lay, None)
        check("S6.3: Future Component edit ('Networking') cannot trigger component_match; opening 'Layout' does",
              cm_net is False and cm_lay is True, f"cm_net={cm_net}, cm_lay={cm_lay}")

        # Verify Bug 1001's embedding matches opening Summary, NOT post-triage Summary
        emb_open = a._dense_model.encode(["button color glitch in toolbar"], show_progress_bar=False)
        emb_mut = a._dense_model.encode(["null pointer crash in sqlite database"], show_progress_bar=False)
        sim_open = float(cosine_similarity(a._historical_dense[0:1], emb_open)[0, 0])
        sim_mut = float(cosine_similarity(a._historical_dense[0:1], emb_mut)[0, 0])
        check("S9.3: BugAssigner dense embedding computed strictly from opening Summary (sim_open=1.0 >> sim_mut)",
              sim_open > 0.9999 and sim_mut < 0.5, f"sim_open={sim_open:.4f}, sim_mut={sim_mut:.4f}")

        # Verify Severity flags in LTR features reflect opening severity ('minor' -> [0, 0, 1])
        cfeats_1001, _ = a._build_candidate_features_from_retrieval(
            b1001, 0, a._historical_dense[0:1], np.array([1.0, 0.0]), [alice_dev]
        )
        sev_flags = cfeats_1001[0][1][10:13]
        check("S7.3: LTR Category C severity flags match opening 'minor' ([0, 0, 1])",
              sev_flags == [0.0, 0.0, 1.0], f"got {sev_flags}")


# ---------------------------------------------------------------------------
# SCENARIO 10: Historical bug with assignment changed after opening
# ---------------------------------------------------------------------------
def test_scenario_10_assignment_changes() -> None:
    print("\n--- Scenario 10: Assignment changed after opening (pre-FIXED, post-FIXED human, post-FIXED placeholder) ---")
    devs, id_to_name = _make_dev_pool()
    # 10a: alice@1000 -> bob@1200 -> FIXED@1500 (valid pre-FIXED resolver = bob)
    h_pre = Bug("110a", "svg canvas path memory corruption", "critical", "SVG", created_at=1000.0, closed_at=1500.0)
    # 10b: alice@1000 -> FIXED@1500 -> carol@2500 (post-FIXED human-to-other-human)
    h_post_h = Bug("110b", "svg canvas gradient memory leak", "critical", "SVG", created_at=1000.0, closed_at=2500.0)
    # 10c: nobody@1000 -> FIXED@1500 -> carol@2500 (post-FIXED placeholder-to-human)
    h_post_p = Bug("110c", "svg canvas filter buffer crash", "critical", "SVG", created_at=1000.0, closed_at=2500.0)
    res = {"110a": 2, "110b": 3, "110c": 3}

    ctx = TemporalEligibilityContext.from_raw_event_dicts(
        "synth", [h_pre, h_post_h, h_post_p], res, id_to_name,
        resolution_events={
            "110a": [{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}],
            "110b": [{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}],
            "110c": [{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}],
        },
        status_events={
            "110a": [{"when": 1000, "what": "NEW"}, {"when": 1500, "what": "RESOLVED"}],
            "110b": [{"when": 1000, "what": "NEW"}, {"when": 1500, "what": "RESOLVED"}],
            "110c": [{"when": 1000, "what": "NEW"}, {"when": 1500, "what": "RESOLVED"}],
        },
        assigned_events={
            "110a": [{"when": 1000, "what": "alice@dev.org"}, {"when": 1200, "what": "bob@dev.org"}],
            "110b": [{"when": 1000, "what": "alice@dev.org"}, {"when": 2500, "what": "carol@dev.org"}],
            "110c": [{"when": 1000, "what": "nobody@mozilla.org"}, {"when": 2500, "what": "carol@dev.org"}],
        },
    )

    obs2000, elig2000, _, _ = ctx.resolve_at(2000.0)
    obs3000, elig3000, _, _ = ctx.resolve_at(3000.0)

    check("S10.1: Pre-FIXED reassignment (alice->bob<FIXED) credits bob at t_q=2000, not alice",
          int(obs2000[0]) == 2 and ctx.is_target_valid(0) is True, f"obs={obs2000[0]}")
    check("S10.2: Future post-FIXED reassignment (carol@2500) cannot leak to t_q=2000 (credits alice, invalid target)",
          int(obs2000[1]) == 1 and ctx.is_target_valid(1) is False, f"obs={obs2000[1]}")
    check("S10.3: Post-FIXED placeholder-to-human (nobody<FIXED, carol@2500) blocked at BOTH t_q=2000 and t_q=3000",
          int(obs2000[2]) == -1 and int(obs3000[2]) == -1 and ctx.is_target_valid(2) is False,
          f"obs2000={obs2000[2]}, obs3000={obs3000[2]}")

    assigner = BugAssigner(alpha=0.5)
    assigner.fit([h_pre, h_post_h, h_post_p], devs, res, temporal_context=ctx)
    q_mid = Bug("q10", "svg canvas memory corruption", "critical", "SVG", created_at=2000.0)
    _, exp_alice, _, _, _ = assigner._get_temporal_stats(devs[0], q_mid, None)
    _, exp_bob, _, _, _ = assigner._get_temporal_stats(devs[1], q_mid, None)
    _, exp_carol, _, _, _ = assigner._get_temporal_stats(devs[2], q_mid, None)
    check("S10.4: At t_q=2000, Carol (future assignee@2500) has 0 exp; Alice=1 (110b), Bob=1 (110a)",
          exp_alice == 1.0 and exp_bob == 1.0 and exp_carol == 0.0,
          f"alice={exp_alice}, bob={exp_bob}, carol={exp_carol}")


# ---------------------------------------------------------------------------
# SCENARIO 11: Resolution and assignment events with identical timestamps
# ---------------------------------------------------------------------------
def test_scenario_11_same_timestamp_assignment_and_resolution() -> None:
    print("\n--- Scenario 11: Resolution and assignment with identical timestamps ---")
    devs, id_to_name = _make_dev_pool()
    h_ctrl, rc, sc, ac = _make_ctrl_bug()
    h1 = Bug("111", "video codec buffer overflow", "critical", "Media", created_at=1000.0, closed_at=1500.0)
    res = {"9000": 3, "111": 2}

    cls1 = classify_bug_assignment_history_strict(
        [{"when": 1000, "what": "nobody@mozilla.org"}, {"when": 1500, "what": "bob@dev.org"}],
        [{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}],
        "bob@dev.org",
        raw_status_events=[{"when": 1000, "what": "NEW"}, {"when": 1500, "what": "RESOLVED"}],
        opening_ts=1000.0,
    )
    check("S11.1: Cross-stream same-timestamp assigned_to==FIXED classified as 4b ambiguous & invalid",
          cls1["category"] == "4b_same_timestamp_assignment_fixed_ambiguous"
          and cls1["is_strict_pre_fixed_resolver_valid"] is False,
          f"got {cls1['category']}")

    ctx = TemporalEligibilityContext.from_raw_event_dicts(
        "synth", [h_ctrl, h1], res, id_to_name,
        resolution_events={**rc, "111": [{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}]},
        status_events={**sc, "111": [{"when": 1000, "what": "NEW"}, {"when": 1500, "what": "RESOLVED"}]},
        assigned_events={**ac, "111": [{"when": 1000, "what": "nobody@mozilla.org"}, {"when": 1500, "what": "bob@dev.org"}]},
    )
    obs, elig, _, _ = ctx.resolve_at(2000.0)
    check("S11.2: Same-second assigned_to==FIXED bug is blocked at t_q=2000 and excluded as target",
          bool(elig[1]) is False and int(obs[1]) == -1 and ctx.is_target_valid(1) is False)

    assigner = BugAssigner(alpha=0.5)
    assigner.fit([h_ctrl, h1], devs, res, temporal_context=ctx)
    q = Bug("q11", "video codec buffer overflow", "critical", "Media", created_at=2000.0)
    _, exp_bob, _, _, cm_bob = assigner._get_temporal_stats(devs[1], q, None)
    cfeats, _ = assigner._get_candidate_features_with_embedding(q, k=5)
    cand_ids = [d.id for d, _ in (cfeats or [])]
    check("S11.3: Same-second assigned_to==FIXED cannot credit bob or enter Stage-1",
          exp_bob == 0.0 and cm_bob is False and 2 not in cand_ids, f"cand_ids={cand_ids}")


# ---------------------------------------------------------------------------
# SCENARIO 12: Status and resolution events with identical timestamps
# ---------------------------------------------------------------------------
def test_scenario_12_same_timestamp_status_and_resolution() -> None:
    print("\n--- Scenario 12: Status and resolution events with identical timestamps ---")
    devs, id_to_name = _make_dev_pool()
    h_ok = Bug("112a", "audio playback stutter", "normal", "Audio", created_at=1000.0, closed_at=1500.0)
    h_tie1 = Bug("112b", "audio playback stutter", "normal", "Audio", created_at=1000.0, closed_at=1500.0)
    h_tie2 = Bug("112c", "audio playback stutter", "normal", "Audio", created_at=1000.0, closed_at=1500.0)
    res = {"112a": 1, "112b": 2, "112c": 3}

    # h_ok: simultaneous RESOLVED & FIXED at 1500 (unambiguous); h_tie1: {RESOLVED, REOPENED}@1500;
    # h_tie2: reversed order {REOPENED, RESOLVED}@1500 -> BOTH must be fail-closed ineligible!
    ctx = TemporalEligibilityContext.from_raw_event_dicts(
        "synth", [h_ok, h_tie1, h_tie2], res, id_to_name,
        resolution_events={
            "112a": [{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}],
            "112b": [{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}],
            "112c": [{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}],
        },
        status_events={
            "112a": [{"when": 1000, "what": "NEW"}, {"when": 1500, "what": "RESOLVED"}],
            "112b": [{"when": 1000, "what": "NEW"}, {"when": 1500, "what": "RESOLVED"}, {"when": 1500, "what": "REOPENED"}],
            "112c": [{"when": 1000, "what": "NEW"}, {"when": 1500, "what": "REOPENED"}, {"when": 1500, "what": "RESOLVED"}],
        },
        assigned_events={
            "112a": [{"when": 1000, "what": "alice@dev.org"}],
            "112b": [{"when": 1000, "what": "bob@dev.org"}],
            "112c": [{"when": 1000, "what": "carol@dev.org"}],
        },
    )
    _, elig_at, _, _ = ctx.resolve_at(1500.0)
    obs_after, elig_after, _, _ = ctx.resolve_at(1501.0)
    check("S12.1: Non-conflicting simultaneous RESOLVED+FIXED@1500 is ineligible at 1500, eligible at 1501",
          bool(elig_at[0]) is False and bool(elig_after[0]) is True and int(obs_after[0]) == 1)
    check("S12.2: Conflicting equal-timestamp status tie {RESOLVED, REOPENED} excluded fail-closed regardless of array order",
          bool(elig_after[1]) is False and bool(elig_after[2]) is False
          and ctx.is_target_valid(1) is False and ctx.is_target_valid(2) is False)


# ---------------------------------------------------------------------------
# SCENARIO 13: Missing history
# ---------------------------------------------------------------------------
def test_scenario_13_missing_history() -> None:
    print("\n--- Scenario 13: Missing history ---")
    devs, id_to_name = _make_dev_pool()
    h1 = Bug("113a", "missing res history bug", "normal", "Core", created_at=1000.0, closed_at=1200.0)
    h2 = Bug("113b", "missing status history bug", "normal", "Core", created_at=1000.0, closed_at=1200.0)
    h3 = Bug("113c", "missing assigned history bug", "normal", "Core", created_at=1000.0, closed_at=1200.0)
    res = {"113a": 1, "113b": 2, "113c": 3}

    ctx = TemporalEligibilityContext.from_raw_event_dicts(
        "synth", [h1, h2, h3], res, id_to_name,
        resolution_events={"113a": None, "113b": [{"when": 1200, "what": "FIXED"}], "113c": [{"when": 1200, "what": "FIXED"}]},
        status_events={"113a": [{"when": 1200, "what": "RESOLVED"}], "113b": [], "113c": [{"when": 1200, "what": "RESOLVED"}]},
        assigned_events={"113a": [{"when": 1000, "what": "alice@dev.org"}], "113b": [{"when": 1000, "what": "bob@dev.org"}], "113c": None},
    )
    obs, elig, _, _ = ctx.resolve_at(5000.0)
    check("S13.1: Missing resolution/status/assigned histories all fail closed (never fall back to CSV)",
          not any(elig) and all(int(x) == -1 for x in obs)
          and not any(ctx.is_target_valid(i) for i in range(3)))

    st_m, val_m = extract_opening_field_value([], opening_ts=1000)
    check("S13.2: Missing C-2 field history returns missing_history sentinel",
          st_m == "missing_history" and val_m == MISSING_FIELD)


# ---------------------------------------------------------------------------
# SCENARIO 14: Malformed history
# ---------------------------------------------------------------------------
def test_scenario_14_malformed_history() -> None:
    print("\n--- Scenario 14: Malformed history ---")
    devs, id_to_name = _make_dev_pool()
    h1 = Bug("114a", "malformed bool timestamp", "normal", "Core", created_at=1000.0, closed_at=1200.0)
    h2 = Bug("114b", "malformed invalid status string", "normal", "Core", created_at=1000.0, closed_at=1200.0)
    h3 = Bug("114c", "malformed nan timestamp", "normal", "Core", created_at=1000.0, closed_at=1200.0)
    h4 = Bug("114d", "malformed non-list payload", "normal", "Core", created_at=1000.0, closed_at=1200.0)
    res = {"114a": 1, "114b": 1, "114c": 2, "114d": 3}

    ctx = TemporalEligibilityContext.from_raw_event_dicts(
        "synth", [h1, h2, h3, h4], res, id_to_name,
        resolution_events={
            "114a": [{"when": True, "what": "FIXED"}],
            "114b": [{"when": 1200, "what": "FIXED"}],
            "114c": [{"when": float("nan"), "what": "FIXED"}],
            "114d": "CORRUPT_STRING",
        },
        status_events={
            "114a": [{"when": 1200, "what": "RESOLVED"}],
            "114b": [{"when": 1200, "what": "UNKNOWN_BAD_STATUS"}],
            "114c": [{"when": 1200, "what": "RESOLVED"}],
            "114d": [{"when": 1200, "what": "RESOLVED"}],
        },
        assigned_events={
            "114a": [{"when": 1000, "what": "alice@dev.org"}],
            "114b": [{"when": 1000, "what": "alice@dev.org"}],
            "114c": [{"when": 1000, "what": "bob@dev.org"}],
            "114d": [{"when": 1000, "what": "carol@dev.org"}],
        },
    )
    obs, elig, _, _ = ctx.resolve_at(5000.0)
    check("S14.1: Malformed histories (bool/NaN timestamps, unknown status, non-list) fail closed",
          not any(elig) and all(int(x) == -1 for x in obs)
          and not any(ctx.is_target_valid(i) for i in range(4)))

    st_bad, _ = extract_opening_field_value([{"when": "not_a_number", "what": "Core"}], opening_ts=1000)
    check("S14.2: Malformed C-2 field history returns malformed_history", st_bad == "malformed_history")


# ---------------------------------------------------------------------------
# SCENARIO 15: Equal opening timestamps across different bug IDs (permutation invariance)
# ---------------------------------------------------------------------------
def test_scenario_15_equal_opening_timestamps_bug_id_invariance() -> None:
    print("\n--- Scenario 15: Equal opening timestamps across swapped bug IDs ---")
    devs, id_to_name = _make_dev_pool()

    def _run_perm(swap_ids: bool) -> dict:
        id_a, id_b = ("201", "200") if swap_ids else ("200", "201")
        b_prior = Bug("100", "layout engine deadlock crash", "critical", "Layout",
                      created_at=1000.0, closed_at=1500.0, fix_time_hours=10.0, product="Firefox")
        b_eq_a = Bug(id_a, "layout engine deadlock crash socket", "critical", "Net",
                     created_at=2000.0, closed_at=2000.0, fix_time_hours=5.0, product="Firefox")
        b_eq_b = Bug(id_b, "layout engine deadlock crash socket", "critical", "UI",
                     created_at=2000.0, closed_at=2500.0, fix_time_hours=8.0, product="Firefox")
        hist = [b_prior] + ([b_eq_b, b_eq_a] if swap_ids else [b_eq_a, b_eq_b])
        res = {"100": 1, id_a: 2, id_b: 1}

        ctx = TemporalEligibilityContext.from_raw_event_dicts(
            "synth", hist, res, id_to_name,
            resolution_events={
                "100": [{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}],
                id_a: [{"when": 2000, "what": "FIXED"}],
                id_b: [{"when": 2000, "what": ""}, {"when": 2500, "what": "FIXED"}],
            },
            status_events={
                "100": [{"when": 1000, "what": "NEW"}, {"when": 1500, "what": "RESOLVED"}],
                id_a: [{"when": 2000, "what": "RESOLVED"}],
                id_b: [{"when": 2000, "what": "NEW"}, {"when": 2500, "what": "RESOLVED"}],
            },
            assigned_events={
                "100": [{"when": 1000, "what": "alice@dev.org"}],
                id_a: [{"when": 2000, "what": "bob@dev.org"}],
                id_b: [{"when": 2000, "what": "alice@dev.org"}],
            },
        )
        assigner = BugAssigner(alpha=0.5)
        assigner.fit(hist, devs, res, temporal_context=ctx)

        cf_a, _ = assigner._get_candidate_features_with_embedding(b_eq_a, k=5)
        cf_b, _ = assigner._get_candidate_features_with_embedding(b_eq_b, k=5)
        X_l, y_l, g_l, _ = LTRDataBuilder(assigner).build_training_data(hist, res, k=5, include_recency=True)

        alk = AlkhaziLTRBaseline(k=5)
        alk.fit(hist, res, temporal_context=ctx, id_to_name=id_to_name)
        alk.train()
        q_2000 = Bug("999", "layout engine deadlock crash socket", "critical", "Net", created_at=2000.0, product="Firefox")
        alk_rk = alk.rank_test_bugs([q_2000])
        _, exp_bob, _, _, cm_bob = assigner._get_temporal_stats(devs[1], b_eq_b, bug_idx=assigner._bug_id_to_idx[id_b])

        return {
            "cands_a": [d.id for d, _ in (cf_a or [])],
            "cands_b": [d.id for d, _ in (cf_b or [])],
            "ltr_groups": list(g_l),
            "ltr_X": np.round(X_l, 6).tolist(),
            "alk_rk": alk_rk,
            "exp_bob_at_2000": exp_bob,
            "cm_bob_at_2000": cm_bob,
        }

    p1 = _run_perm(swap_ids=False)
    p2 = _run_perm(swap_ids=True)
    check("S15.1: Equal-opening-timestamp bugs exclude each other (only earlier dev1 eligible)",
          p1["cands_a"] == [1] and p1["cands_b"] == [1] and p1["alk_rk"] == [[1]]
          and p1["exp_bob_at_2000"] == 0.0 and p1["cm_bob_at_2000"] is False,
          f"got {p1}")
    check("S15.2: All retrieval, LTR, and Alkhazi outputs are 100% invariant to swapping equal-time bug IDs & order",
          p1 == p2, f"p1={p1} vs p2={p2}")


# ---------------------------------------------------------------------------
# BONUS: Sidecar Round-Trip & Eclipse Conservative Proxy Isolation
# ---------------------------------------------------------------------------
def test_sidecar_roundtrip_and_eclipse_proxy() -> None:
    print("\n--- Bonus: Sidecar Round-Trip Determinism & Eclipse Conservative Proxy ---")
    devs, id_to_name = _make_dev_pool()
    h1 = Bug("501", "eclipse jdt compiler error", "normal", "JDT",
             created_at=1000.0, closed_at=3000.0, fix_time_hours=12.0, product="Eclipse")
    h2 = Bug("502", "eclipse jdt compiler error", "normal", "JDT",
             created_at=1100.0, closed_at=1500.0, fix_time_hours=4.0, product="Eclipse")
    res = {"501": 1, "502": 2}
    ctx_ec = TemporalEligibilityContext.from_conservative_closure_proxy("eclipse", [h1, h2], res, id_to_name)
    obs, elig, _, _ = ctx_ec.resolve_at(2000.0)
    check("B1: Eclipse conservative proxy excludes bug opened<2000 but closed>2000 (h1) and admits h2 (closed<2000)",
          bool(elig[0]) is False and bool(elig[1]) is True and int(obs[1]) == 2)

    rec = build_bug_temporal_record(
        opening_ts=1000.0,
        raw_resolution_events=[{"when": 1000, "what": ""}, {"when": 1500, "what": "FIXED"}],
        raw_status_events=[{"when": 1000, "what": "NEW"}, {"when": 1500, "what": "RESOLVED"}],
        raw_assigned_events=[{"when": 1000, "what": "alice@dev.org"}],
        csv_assignee="alice@dev.org",
    )
    with tempfile.TemporaryDirectory(prefix="sidecar_rt_") as td:
        sp = Path(td) / "temporal_events.json.gz"
        save_temporal_sidecar(sp, "synth", {"502": rec})
        loaded, meta = load_temporal_sidecar(sp)
        check("B2: Compact gzipped sidecar round-trips intervals, timelines, and fix-time exactly",
              loaded["502"]["eligible_intervals"] == rec["eligible_intervals"]
              and loaded["502"]["assigned_emails"] == rec["assigned_emails"]
              and loaded["502"]["fix_time_segments"] == rec["fix_time_segments"]
              and loaded["502"]["strict_resolver_valid"] is True
              and meta["n_records"] == 1)


def main() -> int:
    print("=" * 72)
    print("  C-1 & C-2 ADVERSARIAL & REGRESSION TEST SUITE (15 MANDATORY SCENARIOS)")
    print("=" * 72)

    test_scenario_1_future_resolution()
    test_scenario_2_unresolved_bug()
    test_scenario_3_fixed_before_query()
    test_scenario_4_reopened_bugs()
    test_scenario_5_post_query_status_transition()
    test_scenarios_6_to_9_c2_opening_fields_and_cohort()
    test_scenario_10_assignment_changes()
    test_scenario_11_same_timestamp_assignment_and_resolution()
    test_scenario_12_same_timestamp_status_and_resolution()
    test_scenario_13_missing_history()
    test_scenario_14_malformed_history()
    test_scenario_15_equal_opening_timestamps_bug_id_invariance()
    test_sidecar_roundtrip_and_eclipse_proxy()

    total = PASS_COUNT + FAIL_COUNT
    print("\n" + "=" * 72)
    print(f"  TOTAL: {PASS_COUNT}/{total} PASSED | {FAIL_COUNT} FAILED")
    print("=" * 72)
    return 0 if FAIL_COUNT == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
