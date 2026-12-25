"""
experiments/temporal_eligibility_counterfactual/test_config_c_temporal_validation.py

Self-contained, fail-closed regression test suite for the Phase-Next temporal
validation modules:
  - `assignment_history_audit.py` (Req #1)
  - `fix_time_and_c2_audit.py` (Req #2 & #3)
  - `statistical_validation.py` (Req #5)
  - `run_config_c_counterfactual.py` (Req #4, #6, #7)

Runs in public GitHub Actions CI without requiring private raw MSR 2013 archives.

Usage:
    python experiments/temporal_eligibility_counterfactual/test_config_c_temporal_validation.py
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.models.bug import Bug
from src.models.developer import Developer

from experiments.temporal_eligibility_counterfactual import (
    assignment_history_audit as aha,
    fix_time_and_c2_audit as fc2,
    independent_discrepancy_reproduction as p1,
    run_config_c_counterfactual as rcc,
    statistical_validation as sv,
    temporal_eligibility as te,
)


def _make_synthetic_ext_msr(
    td: Path,
    res_map: dict,
    st_map: dict,
    rep_map: dict,
    asgn_map: dict,
    comp_map: dict,
    prod_map: dict,
    sev_map: dict,
    desc_map: dict,
) -> fc2.ExtendedMSRCache:
    msr = td / "ext_msr"
    msr.mkdir(parents=True, exist_ok=True)
    files = {
        "resolution.json": {"resolution": res_map},
        "bug_status.json": {"bug_status": st_map},
        "reports.json": {"reports": rep_map},
        "assigned_to.json": {"assigned_to": asgn_map},
        "component.json": {"component": comp_map},
        "product.json": {"product": prod_map},
        "severity.json": {"severity": sev_map},
        "short_desc.json": {"short_desc": desc_map},
    }
    for fn, obj in files.items():
        (msr / fn).write_text(json.dumps(obj), encoding="utf-8")
    return fc2.ExtendedMSRCache(msr)


def test_1_fail_closed_missing_or_partial_msr_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        missing = Path(td) / "no_msr_here"
        for script_rel in (
            "experiments/temporal_eligibility_counterfactual/assignment_history_audit.py",
            "experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py",
            "experiments/temporal_eligibility_counterfactual/run_config_c_counterfactual.py",
        ):
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / script_rel), "--msr-dir", str(missing)],
                capture_output=True, text=True, check=False,
            )
            assert proc.returncode != 0, f"{script_rel} must exit nonzero on missing --msr-dir"

        # ExtendedMSRCache must fail closed when C-2 metadata files are missing
        partial = Path(td) / "partial"
        partial.mkdir()
        for fn in ("resolution.json", "bug_status.json", "reports.json", "assigned_to.json"):
            (partial / fn).write_text('{"x": {}}', encoding="utf-8")
        try:
            fc2.ExtendedMSRCache(partial)
            raise AssertionError("ExtendedMSRCache must reject directory missing component/product/severity/short_desc")
        except FileNotFoundError:
            pass
    print("[PASS] Test 1: Missing or partial --msr-dir fails closed across ExtendedMSRCache and all 3 CLIs")


def test_2_assignment_history_taxonomy_ties_and_no_csv_fallback() -> None:
    # A. Unambiguous human assigned before FIXED
    c1 = aha.classify_bug_assignment_history(
        [{"when": 100, "what": "alice@m.org", "who": 1}],
        [{"when": 100, "what": "", "who": 1}, {"when": 200, "what": "FIXED", "who": 1}],
        "alice@m.org",
    )
    assert c1["category"] == "1_unambiguous_established_at_fixed" and not c1["is_resolver_ambiguous"]

    # B. Post-FIXED placeholder -> human (MUST NOT leak alice before t=300!)
    c3 = aha.classify_bug_assignment_history(
        [{"when": 100, "what": "nobody@mozilla.org", "who": 1}, {"when": 300, "what": "alice@m.org", "who": 2}],
        [{"when": 100, "what": "", "who": 1}, {"when": 200, "what": "FIXED", "who": 2}],
        "alice@m.org",
    )
    assert c3["category"] == "3_post_fixed_placeholder_to_human"
    assert aha.eval_assigned_to_at(c3["timeline"], 250.0, inclusive=False) == aha.PLACEHOLDER_SENTINEL
    assert aha.eval_assigned_to_at(c3["timeline"], 300.0, inclusive=False) == aha.PLACEHOLDER_SENTINEL  # strict < query_ts!
    assert aha.eval_assigned_to_at(c3["timeline"], 301.0, inclusive=False) == "alice@m.org"

    # C. Post-FIXED human A -> human B => AMBIGUOUS resolver identity (excluded, never silently falls back to CSV!)
    c4 = aha.classify_bug_assignment_history(
        [{"when": 100, "what": "bob@m.org", "who": 1}, {"when": 300, "what": "alice@m.org", "who": 2}],
        [{"when": 100, "what": "", "who": 1}, {"when": 200, "what": "FIXED", "who": 2}],
        "alice@m.org",
    )
    assert c4["category"] == "4_post_fixed_human_to_other_human" and c4["is_resolver_ambiguous"] is True

    # D. Order-invariant conflicting equal-timestamp tie at FIXED => AMBIGUOUS in BOTH JSON orderings!
    for ev_order in (
        [{"when": 200, "what": "alice@m.org", "who": 1}, {"when": 200, "what": "nobody@mozilla.org", "who": 2}],
        [{"when": 200, "what": "nobody@mozilla.org", "who": 2}, {"when": 200, "what": "alice@m.org", "who": 1}],
    ):
        c5 = aha.classify_bug_assignment_history(
            ev_order,
            [{"when": 100, "what": "", "who": 1}, {"when": 200, "what": "FIXED", "who": 1}],
            "alice@m.org",
        )
        assert c5["category"] == "5_conflicting_tie_at_or_after_fixed" and c5["is_resolver_ambiguous"] is True
        assert aha.eval_assigned_to_at(c5["timeline"], 250.0, inclusive=False) == aha.AMBIGUOUS_SENTINEL

    # E. Pre-FIXED tie resolved before FIXED => unambiguous at/after FIXED, ambiguous ONLY during tie window
    tl_pre = aha.parse_assigned_to_timeline([
        {"when": 100, "what": "nobody@mozilla.org", "who": 1},
        {"when": 120, "what": "alice@m.org", "who": 1},
        {"when": 120, "what": "nobody@mozilla.org", "who": 2},
        {"when": 150, "what": "alice@m.org", "who": 1},
    ])
    assert aha.eval_assigned_to_at(tl_pre, 130.0, inclusive=False) == aha.AMBIGUOUS_SENTINEL
    assert aha.eval_assigned_to_at(tl_pre, 200.0, inclusive=False) == "alice@m.org"

    # F. Missing history => NEVER falls back to CSV Assignee
    c6 = aha.classify_bug_assignment_history(
        [], [{"when": 100, "what": "", "who": 1}, {"when": 200, "what": "FIXED", "who": 1}], "alice@m.org"
    )
    assert c6["category"] == "6_missing_or_malformed_history" and c6["is_resolver_ambiguous"] is True
    print("[PASS] Test 2: Assignment-history taxonomy, order-invariant ties & zero CSV fallback verified")


def test_3_exact_fix_time_variants_a_b_c_and_reopened_no_future_leak() -> None:
    with tempfile.TemporaryDirectory() as td:
        hr = 3600.0
        t0 = 1_700_000_000.0
        # b0: clean single FIXED at t0 + 10h, CSV Changed at t0 + 100h (post-fix verification inflated CSV!)
        # b1: reopened! FIXED #1 at t0 + 5h, REOPENED at t0 + 20h, FIXED #2 at t0 + 50h, CSV Changed at t0 + 80h
        # b2: instant 0.0h fix (t_fix == t_open) -> included in B (0.0h), excluded in Conservative C!
        bugs = [
            Bug(id="b0", description="a", severity="normal", module="M", created_at=t0, closed_at=t0 + 100*hr, fix_time_hours=100.0),
            Bug(id="b1", description="b", severity="normal", module="M", created_at=t0, closed_at=t0 + 80*hr, fix_time_hours=80.0),
            Bug(id="b2", description="c", severity="normal", module="M", created_at=t0, closed_at=t0 + 1*hr, fix_time_hours=1.0),
        ]
        res_d = {
            "b0": [{"when": int(t0), "what": ""}, {"when": int(t0 + 10*hr), "what": "FIXED"}],
            "b1": [{"when": int(t0), "what": ""}, {"when": int(t0 + 5*hr), "what": "FIXED"},
                   {"when": int(t0 + 20*hr), "what": ""}, {"when": int(t0 + 50*hr), "what": "FIXED"}],
            "b2": [{"when": int(t0), "what": "FIXED"}],
        }
        st_d = {
            "b0": [{"when": int(t0), "what": "NEW"}, {"when": int(t0 + 10*hr), "what": "RESOLVED"}, {"when": int(t0 + 100*hr), "what": "VERIFIED"}],
            "b1": [{"when": int(t0), "what": "NEW"}, {"when": int(t0 + 5*hr), "what": "RESOLVED"},
                   {"when": int(t0 + 20*hr), "what": "REOPENED"}, {"when": int(t0 + 50*hr), "what": "RESOLVED"}],
            "b2": [{"when": int(t0), "what": "RESOLVED"}],
        }
        rep_d = {f"b{i}": {"opening": int(t0)} for i in range(3)}
        asgn_d = {f"b{i}": [{"when": int(t0), "what": "dev1@m.org"}] for i in range(3)}
        empty_f = {f"b{i}": [{"when": int(t0), "what": "X"}] for i in range(3)}
        cache = _make_synthetic_ext_msr(Path(td), res_d, st_d, rep_d, asgn_d, empty_f, empty_f, empty_f, empty_f)

        ft_a = fc2.build_csv_fix_time_schedule("core", bugs)
        ft_b = fc2.build_mozilla_fix_time_schedule("core", bugs, cache, variant="B_exact_fixed")
        ft_c = fc2.build_mozilla_fix_time_schedule("core", bugs, cache, variant="C_conservative_clean_fixed_only")

        elig_all = np.array([True, True, True])
        # At t0 + 15h: b1 is in its FIRST closed window -> Variant B MUST give 5.0h (NOT future 50.0h!)
        vb15, hb15 = ft_b.fix_time_values_at(t0 + 15*hr, elig_all)
        assert vb15.tolist() == [True, True, True]
        assert math.isclose(hb15[0], 10.0) and math.isclose(hb15[1], 5.0) and math.isclose(hb15[2], 0.0)

        # At t0 + 30h: b1 is REOPENED -> Variant B excludes b1!
        vb30, hb30 = ft_b.fix_time_values_at(t0 + 30*hr, elig_all)
        assert vb30.tolist() == [True, False, True]

        # At t0 + 60h: b1 is re-FIXED -> Variant B now gives 50.0h!
        vb60, hb60 = ft_b.fix_time_values_at(t0 + 60*hr, elig_all)
        assert vb60.tolist() == [True, True, True]
        assert math.isclose(hb60[1], 50.0)

        # Variant C (Conservative): includes ONLY clean single-positive-FIXED b0 (excludes reopened b1 & 0h b2!)
        vc60, hc60 = ft_c.fix_time_values_at(t0 + 60*hr, elig_all)
        assert vc60.tolist() == [True, False, False]
        assert math.isclose(hc60[0], 10.0)

        # Variant A (CSV): retains 100.0h, 80.0h, 1.0h
        va60, ha60 = ft_a.fix_time_values_at(t0 + 60*hr, elig_all)
        assert va60.tolist() == [True, True, True] and math.isclose(ha60[0], 100.0)
    print("[PASS] Test 3: Fix-time Variants A/B/C and zero-future-leak reopened durations verified")


def test_4_c2_opening_metadata_strict_boundaries_and_no_csv_fallback() -> None:
    # 1. Exact opening event taken; post-opening events strictly excluded
    st, val = fc2.extract_opening_field_value(
        [{"when": 1000, "what": "Initial Comp"}, {"when": 1001, "what": "Post-Triage Comp"}], 1000
    )
    assert st == "ok" and val == "Initial Comp"

    # 2. Order-invariant conflicting tie at opening_ts => AMBIGUOUS (zero CSV fallback!)
    for evs in (
        [{"when": 1000, "what": "CompA"}, {"when": 1000, "what": "CompB"}],
        [{"when": 1000, "what": "CompB"}, {"when": 1000, "what": "CompA"}],
    ):
        st_t, val_t = fc2.extract_opening_field_value(evs, 1000)
        assert st_t == "ambiguous_tie_at_opening" and val_t == fc2.AMBIGUOUS_FIELD_SENTINEL

    # 3. Literal empty "" at opening preserved as "" (not overwritten by later post-opening edit!)
    st_e, val_e = fc2.extract_opening_field_value(
        [{"when": 1000, "what": ""}, {"when": 2000, "what": "Later Added Summary"}], 1000
    )
    assert st_e == "empty_at_opening" and val_e == ""

    # 4. Pre-opening event flagged as anomaly; missing history flagged as missing
    assert fc2.extract_opening_field_value([{"when": 999, "what": "Early"}], 1000)[0] == "pre_opening_anomaly"
    assert fc2.extract_opening_field_value([{"when": 1005, "what": "LateOnly"}], 1000)[0] == "no_event_at_opening"
    assert fc2.extract_opening_field_value([], 1000)[0] == "missing_history"
    print("[PASS] Test 4: C-2 opening-time metadata strict boundaries, empty preservation & zero CSV fallback verified")


def test_5_statistical_holm_bonferroni_and_temporal_block_bootstrap() -> None:
    rng = np.random.default_rng(42)
    ha = [0] * 100 + [1] * 100
    hb = [1] * 130 + [1] * 70
    ra = [0.2 if x == 0 else 1.0 for x in ha]
    rb = [0.5 if x == 0 else 1.0 for x in hb]

    e1 = sv.build_single_split_paired_entry(ha, hb, ra, rb, n_resamples=1000, seed=42)
    # Identical series -> delta=0, p=1.0
    e2 = sv.build_single_split_paired_entry(ha, ha, ra, ra, n_resamples=1000, seed=42)
    fam = sv.apply_holm_to_family_entries("test_family", {"m_diff": e1, "m_same": e2}, is_cv=False)

    assert fam["family_size"] == 2
    for mk, comp in fam["comparisons"].items():
        for blk_name in ("paired_bootstrap", "block_bootstrap_L10", "block_bootstrap_L20"):
            for m_key in ("delta_top1_pp", "delta_mrr"):
                b = comp[blk_name][m_key]
                assert "p_raw_two_tailed" in b and "p_holm_two_tailed" in b
                assert b["p_holm_two_tailed"] >= b["p_raw_two_tailed"] - 1e-9
                assert b["ci_95_low"] <= b["ci_95_high"]

    # Determinism check on CV temporal block bootstrap
    fha = [[0, 1] * 25 for _ in range(5)]
    fhb = [[1, 1] * 25 for _ in range(5)]
    fra = [[0.2, 1.0] * 25 for _ in range(5)]
    frb = [[1.0, 1.0] * 25 for _ in range(5)]
    c1 = sv.temporal_block_bootstrap_cv(fha, fhb, fra, frb, block_size=10, n_resamples=500, seed=42)
    c2 = sv.temporal_block_bootstrap_cv(fha, fhb, fra, frb, block_size=10, n_resamples=500, seed=42)
    assert c1 == c2 and c1["delta_top1_pp"]["observed_diff"] == 50.0
    print("[PASS] Test 5: Holm-Bonferroni monotonicity & deterministic single/CV temporal block-bootstrap verified")


def test_6_end_to_end_config_c_simultaneous_isolation() -> None:
    """
    Synthetic end-to-end test confirming Config C simultaneously enforces:
      1. Completion-time joint resolution+status (`when < query_ts`),
      2. As-of-query `assigned_to.json` (blocks post-FIXED placeholder & ambiguous human->human; strict `< query_ts`),
      3. Exact `FIXED`-event fix-time (replaces inflated CSV Changed),
      4. Opening-time C-2 metadata (blocks post-opening Component/Summary leakage),
      5. Strict cross-bug `when == query_ts` exclusion (NOT treated as prior info!).
    """
    with tempfile.TemporaryDirectory() as td:
        hr = 3600.0
        t0 = 1_700_000_000.0
        # b0: clean dev1, opened t0, FIXED t0+10h, CSV Changed t0+200h; Component mutated "InitComp" -> "FinalComp"
        # b1: post-FIXED placeholder->human dev2 (nobody at FIXED t0+10h; assigned dev2 at t0+30h)
        # b2: ambiguous post-FIXED human1->human2 (dev1 at FIXED t0+10h; reassigned dev2 at t0+30h) -> EXCLUDED in C!
        # b3: opened & FIXED EXACTLY at query_ts = t0 + 20h -> MUST NOT be prior info at query_ts!
        bugs_csv = [
            Bug(id="b0", description="final summary zero", severity="critical", module="FinalComp", product="Core", created_at=t0, closed_at=t0 + 200*hr, fix_time_hours=200.0),
            Bug(id="b1", description="final summary one", severity="normal", module="FinalComp", product="Core", created_at=t0, closed_at=t0 + 30*hr, fix_time_hours=30.0),
            Bug(id="b2", description="final summary two", severity="normal", module="FinalComp", product="Core", created_at=t0, closed_at=t0 + 30*hr, fix_time_hours=30.0),
            Bug(id="b3", description="same ts bug", severity="normal", module="InitComp", product="Core", created_at=t0 + 20*hr, closed_at=t0 + 20*hr, fix_time_hours=0.1),
        ]
        resolutions = {"b0": 1, "b1": 2, "b2": 2, "b3": 1}
        id_to_name = {1: "dev1@m.org", 2: "dev2@m.org"}
        devs = [
            Developer(id=1, name="dev1@m.org", experience=2, fix_time=100.0, success_rate=100.0, workload=0.0, domain_skill=60.0),
            Developer(id=2, name="dev2@m.org", experience=2, fix_time=30.0, success_rate=100.0, workload=0.0, domain_skill=60.0),
        ]

        res_d = {
            "b0": [{"when": int(t0), "what": ""}, {"when": int(t0 + 10*hr), "what": "FIXED"}],
            "b1": [{"when": int(t0), "what": ""}, {"when": int(t0 + 10*hr), "what": "FIXED"}],
            "b2": [{"when": int(t0), "what": ""}, {"when": int(t0 + 10*hr), "what": "FIXED"}],
            "b3": [{"when": int(t0 + 20*hr), "what": "FIXED"}],
        }
        st_d = {
            "b0": [{"when": int(t0), "what": "NEW"}, {"when": int(t0 + 10*hr), "what": "RESOLVED"}],
            "b1": [{"when": int(t0), "what": "NEW"}, {"when": int(t0 + 10*hr), "what": "RESOLVED"}],
            "b2": [{"when": int(t0), "what": "NEW"}, {"when": int(t0 + 10*hr), "what": "RESOLVED"}],
            "b3": [{"when": int(t0 + 20*hr), "what": "RESOLVED"}],
        }
        rep_d = {
            "b0": {"opening": int(t0)}, "b1": {"opening": int(t0)},
            "b2": {"opening": int(t0)}, "b3": {"opening": int(t0 + 20*hr)},
        }
        asgn_d = {
            "b0": [{"when": int(t0), "what": "dev1@m.org"}],
            "b1": [{"when": int(t0), "what": "nobody@mozilla.org"}, {"when": int(t0 + 30*hr), "what": "dev2@m.org"}],
            "b2": [{"when": int(t0), "what": "dev1@m.org"}, {"when": int(t0 + 30*hr), "what": "dev2@m.org"}],
            "b3": [{"when": int(t0 + 20*hr), "what": "dev1@m.org"}],
        }
        comp_d = {
            "b0": [{"when": int(t0), "what": "InitComp"}, {"when": int(t0 + 5*hr), "what": "FinalComp"}],
            "b1": [{"when": int(t0), "what": "InitComp"}],
            "b2": [{"when": int(t0), "what": "InitComp"}],
            "b3": [{"when": int(t0 + 20*hr), "what": "InitComp"}],
        }
        prod_d = {k: [{"when": rep_d[k]["opening"], "what": "Core"}] for k in rep_d}
        sev_d = {
            "b0": [{"when": int(t0), "what": "normal"}, {"when": int(t0 + 5*hr), "what": "critical"}],
            "b1": [{"when": int(t0), "what": "normal"}],
            "b2": [{"when": int(t0), "what": "normal"}],
            "b3": [{"when": int(t0 + 20*hr), "what": "normal"}],
        }
        desc_d = {
            "b0": [{"when": int(t0), "what": "initial summary zero"}, {"when": int(t0 + 5*hr), "what": "final summary zero"}],
            "b1": [{"when": int(t0), "what": "initial summary one"}],
            "b2": [{"when": int(t0), "what": "initial summary two"}],
            "b3": [{"when": int(t0 + 20*hr), "what": "same ts bug"}],
        }

        cache = _make_synthetic_ext_msr(Path(td), res_d, st_d, rep_d, asgn_d, comp_d, prod_d, sev_d, desc_d)
        bugs_c2, _ = fc2.reconstruct_opening_metadata_bugs("core", bugs_csv, cache)
        assert bugs_c2[0].module == "InitComp" and bugs_c2[0].severity == "normal" and bugs_c2[0].description == "initial summary zero"

        sched_b = te.build_mozilla_strict_completion_schedule("core", bugs_c2, cache)
        asgn_c = aha.build_mozilla_assigned_to_schedule("core", bugs_c2, resolutions, id_to_name, cache, exclude_ambiguous_post_fixed_human=True)
        ft_c = fc2.build_mozilla_fix_time_schedule("core", bugs_c2, cache, variant="B_exact_fixed")

        vec = TfidfVectorizer(stop_words="english", min_df=1)
        sp_mat = vec.fit_transform([b.description for b in bugs_c2])
        dn = np.eye(4, 8, dtype=np.float32)
        proto = np.ones((6, 8), dtype=np.float32) / np.sqrt(8.0)

        corpus_c = rcc.FullTemporalCorpusIndex(
            bugs_c2, devs, resolutions, dn, sp_mat, vec, proto, asgn_schedule=asgn_c, ft_schedule=ft_c
        )

        # Query at t0 + 20h:
        #   - b0: ELIGIBLE (dev1, exact fix_time=10.0h, opening comp="InitComp")
        #   - b1: EXCLUDED (still nobody@mozilla.org until t0+30h!)
        #   - b2: EXCLUDED (ambiguous post-FIXED human1->human2!)
        #   - b3: EXCLUDED (created_at == query_ts, NOT strictly prior!)
        qts = t0 + 20*hr
        obs_d, eff_elig, ft_v, ft_h = corpus_c.resolve_obs_state_at(qts, sched_b)
        assert eff_elig.tolist() == [True, False, False, False]
        assert obs_d.tolist() == [1, -1, -1, -1]

        init_cid = corpus_c.comp_to_id["InitComp"]
        pid = corpus_c.prod_to_id["Core"]
        _, exp1, ft1, ds1, cm1, _, _, _, _, _ = corpus_c.get_dev_stats(1, init_cid, pid, qts, obs_d, ft_v, ft_h)
        _, exp2, _, _, cm2, _, _, _, _, _ = corpus_c.get_dev_stats(2, init_cid, pid, qts, obs_d, ft_v, ft_h)
        assert exp1 == 1.0 and math.isclose(ft1, 10.0) and cm1 is True and ds1 == 60.0
        assert exp2 == 0.0 and cm2 is False
        assert "FinalComp" not in corpus_c.comp_to_id  # Post-opening component completely absent!

        # Query at t0 + 40h: b1 is now observably assigned to dev2 (since t0+30h < t0+40h), b2 STILL excluded!
        obs_d40, eff_elig40, _, _ = corpus_c.resolve_obs_state_at(t0 + 40*hr, sched_b)
        assert eff_elig40.tolist() == [True, True, False, True]
        assert obs_d40.tolist() == [1, 2, -1, 1]
    print("[PASS] Test 6: End-to-end Config C simultaneously enforces completion, assigned_to, fix-time, C-2 & strict `< query_ts`")


def test_7_committed_config_c_artifact_provenance_and_privacy() -> None:
    cf_dir = REPO_ROOT / "experiments/temporal_eligibility_counterfactual"

    for json_name in (
        "assignment_history_audit.json",
        "fix_time_reconstruction_audit.json",
        "c2_metadata_reconstruction_audit.json",
        "config_c_counterfactual_results.json",
    ):
        p = cf_dir / json_name
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8")
        assert not p1.check_privacy_clean(txt), f"Privacy path leak in {json_name}"
        obj = json.loads(txt)
        assert obj["metadata"].get("repo_head_sha"), f"Missing repo_head_sha in {json_name}"
        if json_name == "config_c_counterfactual_results.json":
            assert obj["metadata"]["reused_stale_checkpoints"] is False
            assert obj["metadata"]["working_tree_dirty"] is False, "Config C canonical run must come from a clean committed snapshot"
            assert set(obj["datasets"].keys()) == {"Eclipse IDE", "Mozilla Firefox", "Mozilla Core", "Thunderbird"}
            assert "conservative_csv_changed_proxy" in obj["datasets"]["Eclipse IDE"]["config_b_basis"]
            assert obj["datasets"]["Eclipse IDE"]["single_split_test"]["config_c_full_strict_temporal"]["status"] == "not_applicable_no_raw_msr_history"
            # Verify 11/11 Config A non-Transformer parity on all 4 datasets
            for ds_name, ds_val in obj["datasets"].items():
                parity = ds_val["single_split_test"]["config_a_parity_vs_canonical_results"]
                core_keys = [k for k in parity if not k.startswith("DistilRoBERTa")]
                assert len(core_keys) == 11, f"{ds_name} expected 11 core parity entries, got {len(core_keys)}"
                assert all(parity[k]["exact_match"] for k in core_keys), f"Config A parity mismatch on {ds_name}"
                assert ds_val["temporal_cv_5fold"]["status"] == "completed", f"Incomplete CV on {ds_name}"

    for md_name in (
        "Assignment_History_Audit_Report.md",
        "Fix_Time_Reconstruction_Report.md",
        "C2_Opening_Metadata_Reconstruction_Report.md",
        "Config_C_Scientific_Validation_Report.md",
    ):
        p = cf_dir / md_name
        if p.exists():
            assert not p1.check_privacy_clean(p.read_text(encoding="utf-8")), f"Privacy path leak in {md_name}"

    print("[PASS] Test 7: Committed Config C JSON/Markdown provenance, clean-HEAD, parity & privacy checks verified")


def test_8_transformer_api_contract() -> None:
    from src.models.transformer_classifier import TransformerBugClassifier
    import inspect
    assert hasattr(TransformerBugClassifier, "rank_test_bugs")
    sig = inspect.signature(TransformerBugClassifier.rank_test_bugs)
    assert "test_bugs" in sig.parameters and "cand_pools" in sig.parameters
    src_txt = (REPO_ROOT / "experiments/temporal_eligibility_counterfactual/run_config_c_counterfactual.py").read_text(encoding="utf-8")
    assert "rank_test_bugs(" in src_txt and "predict_rankings(" not in src_txt
    print("[PASS] Test 8: TransformerBugClassifier.rank_test_bugs API contract verified")


def main() -> int:
    tests = [
        test_1_fail_closed_missing_or_partial_msr_dir,
        test_2_assignment_history_taxonomy_ties_and_no_csv_fallback,
        test_3_exact_fix_time_variants_a_b_c_and_reopened_no_future_leak,
        test_4_c2_opening_metadata_strict_boundaries_and_no_csv_fallback,
        test_5_statistical_holm_bonferroni_and_temporal_block_bootstrap,
        test_6_end_to_end_config_c_simultaneous_isolation,
        test_7_committed_config_c_artifact_provenance_and_privacy,
        test_8_transformer_api_contract,
    ]
    print("=== CONFIG C TEMPORAL VALIDATION REGRESSION SUITE ===")
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} CONFIG C TEMPORAL VALIDATION TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
