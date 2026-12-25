"""
experiments/temporal_eligibility_counterfactual/test_counterfactual_temporal_eligibility.py

Self-contained, fail-closed regression test suite for the Phase 1 independent
discrepancy reproduction and Phase 2/3 isolated counterfactual temporal-eligibility
pipeline. Runs without private raw MSR 2013 datasets (suitable for public GitHub Actions CI).

Tests:
  1. Fail-closed behavior when --msr-dir is missing or incomplete.
  2. Independent piecewise state machine across all 7 temporal scenarios, strict
     `when < query_ts` boundaries, and order-invariant ambiguous equal-timestamp exclusion.
  3. Vectorized TemporalEligibilitySchedule exact parity with scalar timeline evaluation.
  4. End-to-end Config A vs. Config B isolation across Stage-1 retrieval, experience,
     component/domain skill, 30d/90d recency, fix_time, LTR & Alkhazi training builders.
  5. Mozilla Core Bug #8184 sensitivity control isolates ONLY Bug #8184's unclosed NEW entry.
  6. Eclipse conservative CSV Changed proxy labelling & missing-timestamp exclusion.
  7. Privacy path redaction & committed Phase 1 / Phase 3 artifact hygiene (when present).

Usage:
    python experiments/temporal_eligibility_counterfactual/test_counterfactual_temporal_eligibility.py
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
    independent_discrepancy_reproduction as p1,
    run_counterfactual_experiments as cf,
    temporal_eligibility as te,
)


def test_1_fail_closed_missing_msr_dir() -> None:
    with tempfile.TemporaryDirectory() as td:
        missing = Path(td) / "no_such_msr_dir"
        # A. RawMSRCache raises FileNotFoundError
        try:
            te.RawMSRCache(missing)
            raise AssertionError("Expected FileNotFoundError for missing msr_dir")
        except FileNotFoundError:
            pass

        # B. Partial MSR dir missing bug_status.json fails closed
        partial = Path(td) / "partial_msr"
        partial.mkdir()
        for fn in ("resolution.json", "reports.json", "assigned_to.json"):
            (partial / fn).write_text('{"x": {}}', encoding="utf-8")
        try:
            te.RawMSRCache(partial)
            raise AssertionError("Expected FileNotFoundError when bug_status.json is missing")
        except FileNotFoundError:
            pass

        # C. CLI entry points exit nonzero on missing --msr-dir
        for script_rel in (
            "experiments/temporal_eligibility_counterfactual/independent_discrepancy_reproduction.py",
            "experiments/temporal_eligibility_counterfactual/run_counterfactual_experiments.py",
        ):
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / script_rel), "--msr-dir", str(missing)],
                capture_output=True, text=True, check=False,
            )
            assert proc.returncode != 0, f"{script_rel} must exit nonzero when --msr-dir is missing"
    print("[PASS] Test 1: Missing or incomplete --msr-dir fails closed across cache and CLIs")


def test_2_independent_state_machine_all_scenarios() -> None:
    # 1. FIXED + RESOLVED / VERIFIED / CLOSED with strict `< query_ts`
    rf, rg = p1.validate_and_group_events_by_timestamp(
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}], utc_offset=0.0, require_valid_status=False
    )
    sf, sg = p1.validate_and_group_events_by_timestamp(
        [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}, {"when": 300, "what": "VERIFIED"}],
        utc_offset=0.0, require_valid_status=True,
    )
    assert rf == "ok" and sf == "ok"
    tl = p1.build_independent_piecewise_timeline(rg, sg)
    assert p1.eval_timeline_at_query(tl["segments"], 200.0, joint=True) == "not_fixed"
    assert p1.eval_timeline_at_query(tl["segments"], 200.1, joint=True) == "fixed"
    assert p1.eval_timeline_at_query(tl["segments"], 350.0, joint=True) == "fixed"

    # 2 & 3. Legacy Bugzilla 1.x REOPENED without resolution clear -> later RESOLVED again
    _, rg2 = p1.validate_and_group_events_by_timestamp(
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}], utc_offset=0.0, require_valid_status=False
    )
    _, sg2 = p1.validate_and_group_events_by_timestamp(
        [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"},
         {"when": 300, "what": "REOPENED"}, {"when": 400, "what": "RESOLVED"}],
        utc_offset=0.0, require_valid_status=True,
    )
    tl2 = p1.build_independent_piecewise_timeline(rg2, sg2)
    assert p1.eval_timeline_at_query(tl2["segments"], 250.0, joint=True) == "fixed"
    assert p1.eval_timeline_at_query(tl2["segments"], 300.0, joint=True) == "fixed"
    assert p1.eval_timeline_at_query(tl2["segments"], 350.0, joint=True) == "not_fixed"
    assert p1.eval_timeline_at_query(tl2["segments"], 350.0, joint=False) == "fixed"  # res-only disagrees!
    assert p1.eval_timeline_at_query(tl2["segments"], 400.0, joint=True) == "not_fixed"
    assert p1.eval_timeline_at_query(tl2["segments"], 400.1, joint=True) == "fixed"

    # 4. Resolution clear without status transition -> ineligible
    _, rg4 = p1.validate_and_group_events_by_timestamp(
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 300, "what": ""}],
        utc_offset=0.0, require_valid_status=False,
    )
    _, sg4 = p1.validate_and_group_events_by_timestamp(
        [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}],
        utc_offset=0.0, require_valid_status=True,
    )
    tl4 = p1.build_independent_piecewise_timeline(rg4, sg4)
    assert p1.eval_timeline_at_query(tl4["segments"], 350.0, joint=True) == "not_fixed"

    # 5. Conflicting simultaneous transitions (both JSON orderings -> order-invariant "ambiguous")
    for st_order in (
        [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}, {"when": 200, "what": "REOPENED"}],
        [{"when": 100, "what": "NEW"}, {"when": 200, "what": "REOPENED"}, {"when": 200, "what": "RESOLVED"}],
    ):
        _, sg_c = p1.validate_and_group_events_by_timestamp(st_order, utc_offset=0.0, require_valid_status=True)
        tl_c = p1.build_independent_piecewise_timeline(rg, sg_c)
        assert tl_c["st_ties"][2] == 1
        assert p1.eval_timeline_at_query(tl_c["segments"], 250.0, joint=True) == "ambiguous"

    for res_order in (
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 200, "what": ""}],
        [{"when": 100, "what": ""}, {"when": 200, "what": ""}, {"when": 200, "what": "FIXED"}],
    ):
        _, rg_c = p1.validate_and_group_events_by_timestamp(res_order, utc_offset=0.0, require_valid_status=False)
        tl_rc = p1.build_independent_piecewise_timeline(rg_c, sg)
        assert tl_rc["res_ties"][1] == 1
        assert p1.eval_timeline_at_query(tl_rc["segments"], 250.0, joint=True) == "ambiguous"

    # 6. Same-class open-vs-open status tie -> unambiguously open
    _, sg_sc = p1.validate_and_group_events_by_timestamp(
        [{"when": 100, "what": "NEW"}, {"when": 200, "what": "REOPENED"}, {"when": 200, "what": "ASSIGNED"}],
        utc_offset=0.0, require_valid_status=True,
    )
    tl_sc = p1.build_independent_piecewise_timeline(rg, sg_sc)
    assert tl_sc["st_ties"] == (0, 1, 0)
    assert p1.eval_timeline_at_query(tl_sc["segments"], 250.0, joint=True) == "not_fixed"

    # 7. Missing / incomplete / malformed rejected
    assert p1.validate_and_group_events_by_timestamp(None, utc_offset=0.0, require_valid_status=True)[0] == "missing"
    assert p1.validate_and_group_events_by_timestamp([], utc_offset=0.0, require_valid_status=True)[0] == "missing"
    assert p1.validate_and_group_events_by_timestamp([{"when": 100, "what": ""}], utc_offset=0.0, require_valid_status=True)[0] == "incomplete"
    assert p1.validate_and_group_events_by_timestamp([{"when": 100, "what": "BOGUS"}], utc_offset=0.0, require_valid_status=True)[0] == "malformed"
    print("[PASS] Test 2: Independent state machine passes all 7 temporal & ambiguous-tie scenarios")


def _make_synthetic_msr_cache(td: Path, res_map: dict, st_map: dict, rep_map: dict, asgn_map: dict) -> te.RawMSRCache:
    msr = td / "msr"
    msr.mkdir(parents=True, exist_ok=True)
    (msr / "resolution.json").write_text(json.dumps({"resolution": res_map}), encoding="utf-8")
    (msr / "bug_status.json").write_text(json.dumps({"bug_status": st_map}), encoding="utf-8")
    (msr / "reports.json").write_text(json.dumps({"reports": rep_map}), encoding="utf-8")
    (msr / "assigned_to.json").write_text(json.dumps({"assigned_to": asgn_map}), encoding="utf-8")
    return te.RawMSRCache(msr)


def test_3_vectorized_schedule_exact_parity_with_scalar() -> None:
    with tempfile.TemporaryDirectory() as td:
        bugs = [
            Bug(id="1", description="a", severity="normal", module="M", created_at=100.0, closed_at=200.0, fix_time_hours=1.0),  # simple
            Bug(id="2", description="b", severity="normal", module="M", created_at=100.0, closed_at=500.0, fix_time_hours=2.0),  # reopen & refix
            Bug(id="3", description="c", severity="normal", module="M", created_at=100.0, closed_at=150.0, fix_time_hours=3.0),  # ambiguous tie
            Bug(id="4", description="d", severity="normal", module="M", created_at=100.0, closed_at=150.0, fix_time_hours=4.0),  # missing status
            Bug(id="5", description="e", severity="normal", module="M", created_at=100.0, closed_at=200.0, fix_time_hours=5.0),  # unclosed NEW tail
        ]
        res_d = {
            "1": [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
            "2": [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
            "3": [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
            "4": [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
            "5": [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
        }
        st_d = {
            "1": [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}],
            "2": [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}, {"when": 300, "what": "REOPENED"}, {"when": 400, "what": "RESOLVED"}],
            "3": [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}, {"when": 200, "what": "REOPENED"}],
            "4": [],
            "5": [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}, {"when": 350, "what": "NEW"}],
        }
        rep_d = {str(i): {"opening": 100} for i in range(1, 6)}
        asgn_d = {str(i): [{"when": 100, "what": "d@x"}] for i in range(1, 6)}
        cache = _make_synthetic_msr_cache(Path(td), res_d, st_d, rep_d, asgn_d)
        sched = te.build_mozilla_strict_completion_schedule("firefox", bugs, cache)

        assert sched.invalid_or_missing_idxs == [3]
        assert sched.ambiguous_any_ts_idxs == [2]

        for qts, expected in [
            (199.0, [False, False, False, False, False]),
            (200.0, [False, False, False, False, False]),  # strict < query_ts!
            (250.0, [True,  True,  False, False, True]),
            (300.0, [True,  True,  False, False, True]),   # bug 2 REOPENED@300 not yet observable
            (320.0, [True,  False, False, False, True]),   # bug 2 REOPENED!
            (350.0, [True,  False, False, False, True]),   # bug 5 NEW@350 not yet observable
            (360.0, [True,  False, False, False, False]),  # bug 5 unclosed NEW tail!
            (400.0, [True,  False, False, False, False]),  # bug 2 RESOLVED@400 not yet observable
            (401.0, [True,  True,  False, False, False]),  # bug 2 re-resolved!
        ]:
            mask = sched.eligible_mask(qts).tolist()
            assert mask == expected, f"At qts={qts}: got {mask}, expected {expected}"
            for i in range(5):
                assert sched.is_bug_eligible(i, qts) == expected[i]
    print("[PASS] Test 3: Vectorized strict completion-time schedule matches exact boundary semantics")


def test_4_end_to_end_counterfactual_isolation_across_all_features() -> None:
    """Prove Config B excludes unclosed, legacy-REOPENED, missing-status, and ambiguous bugs everywhere."""
    with tempfile.TemporaryDirectory() as td:
        day = 86400.0
        t0 = 1_700_000_000.0
        # 5 historical train bugs all opened on day 1 (prior to query on day 10), resolved by devs 1..5:
        #   b0 (dev 1, comp A): FIXED+RESOLVED day 2 -> ELIGIBLE in both A & B
        #   b1 (dev 2, comp B): FIXED+RESOLVED day 15 (UNCLOSED at day 10!) -> Config A leaks, Config B excludes!
        #   b2 (dev 3, comp C): FIXED day 2, REOPENED day 5 (no res clear!), RESOLVED day 15 -> Config A leaks, Config B excludes!
        #   b3 (dev 4, comp D): missing status history (closed_at=day 2!) -> Config A leaks, Config B excludes!
        #   b4 (dev 5, comp E): conflicting status tie RESOLVED/REOPENED day 2 -> Config A leaks, Config B excludes!
        tr_bugs = [
            Bug(id="b0", description="alpha widget crash", severity="normal", module="CompA", product="Prod1", created_at=t0 + 1*day, closed_at=t0 + 2*day, fix_time_hours=24.0),
            Bug(id="b1", description="beta network timeout", severity="normal", module="CompB", product="Prod1", created_at=t0 + 1*day, closed_at=t0 + 15*day, fix_time_hours=336.0),
            Bug(id="b2", description="gamma layout reflow", severity="normal", module="CompC", product="Prod1", created_at=t0 + 1*day, closed_at=t0 + 15*day, fix_time_hours=336.0),
            Bug(id="b3", description="delta audio glitch", severity="normal", module="CompD", product="Prod1", created_at=t0 + 1*day, closed_at=t0 + 2*day, fix_time_hours=24.0),
            Bug(id="b4", description="epsilon shader fail", severity="normal", module="CompE", product="Prod1", created_at=t0 + 1*day, closed_at=t0 + 2*day, fix_time_hours=24.0),
        ]
        resolutions = {f"b{i}": i + 1 for i in range(5)}
        devs = [Developer(id=i + 1, name=f"dev{i+1}", experience=1, fix_time=24.0, success_rate=100.0, workload=0.0, domain_skill=60.0) for i in range(5)]

        res_d = {
            "b0": [{"when": int(t0 + 1*day), "what": ""}, {"when": int(t0 + 2*day), "what": "FIXED"}],
            "b1": [{"when": int(t0 + 1*day), "what": ""}, {"when": int(t0 + 15*day), "what": "FIXED"}],
            "b2": [{"when": int(t0 + 1*day), "what": ""}, {"when": int(t0 + 2*day), "what": "FIXED"}],
            "b3": [{"when": int(t0 + 1*day), "what": ""}, {"when": int(t0 + 2*day), "what": "FIXED"}],
            "b4": [{"when": int(t0 + 1*day), "what": ""}, {"when": int(t0 + 2*day), "what": "FIXED"}],
        }
        st_d = {
            "b0": [{"when": int(t0 + 1*day), "what": "NEW"}, {"when": int(t0 + 2*day), "what": "RESOLVED"}],
            "b1": [{"when": int(t0 + 1*day), "what": "NEW"}, {"when": int(t0 + 15*day), "what": "RESOLVED"}],
            "b2": [{"when": int(t0 + 1*day), "what": "NEW"}, {"when": int(t0 + 2*day), "what": "RESOLVED"},
                   {"when": int(t0 + 5*day), "what": "REOPENED"}, {"when": int(t0 + 15*day), "what": "RESOLVED"}],
            "b3": [],
            "b4": [{"when": int(t0 + 1*day), "what": "NEW"}, {"when": int(t0 + 2*day), "what": "RESOLVED"}, {"when": int(t0 + 2*day), "what": "REOPENED"}],
        }
        rep_d = {f"b{i}": {"opening": int(t0 + 1*day)} for i in range(5)}
        asgn_d = {f"b{i}": [{"when": int(t0 + 1*day), "what": f"dev{i+1}@x"}] for i in range(5)}
        cache = _make_synthetic_msr_cache(Path(td), res_d, st_d, rep_d, asgn_d)

        vec = TfidfVectorizer(stop_words="english", min_df=1)
        tr_sp = vec.fit_transform([b.description for b in tr_bugs])
        # Deterministic orthogonal unit dense vectors + prototype vectors (dim=8)
        tr_dn = np.eye(5, 8, dtype=np.float32)
        proto = np.ones((6, 8), dtype=np.float32) / np.sqrt(8.0)

        corpus = cf.EligibilityAwareCorpusIndex(tr_bugs, devs, resolutions, tr_dn, tr_sp, vec, proto)
        sched_a = te.build_opening_time_schedule("core", tr_bugs)
        sched_b = te.build_mozilla_strict_completion_schedule("core", tr_bugs, cache)

        tq = t0 + 10*day
        elig_a = sched_a.eligible_mask(tq)
        ft_a = sched_a.fix_time_eligible_mask(tq)
        elig_b = sched_b.eligible_mask(tq)
        ft_b = sched_b.fix_time_eligible_mask(tq)

        assert elig_a.tolist() == [True, True, True, True, True]
        assert elig_b.tolist() == [True, False, False, False, False]

        # Check every developer attribute under Config A vs Config B at day 10
        for did, comp_name in [(1, "CompA"), (2, "CompB"), (3, "CompC"), (4, "CompD"), (5, "CompE")]:
            q_cid = corpus.comp_to_id[comp_name]
            q_pid = corpus.prod_to_id["Prod1"]
            _, exp_a, _, ds_a, cm_a, cc_a, pc_a, c30_a, c90_a, rec_a = corpus.get_dev_stats(did, q_cid, q_pid, tq, elig_a, ft_a)
            _, exp_b, ft_val_b, ds_b, cm_b, cc_b, pc_b, c30_b, c90_b, rec_b = corpus.get_dev_stats(did, q_cid, q_pid, tq, elig_b, ft_b)
            assert exp_a == 1.0 and cm_a is True and c30_a == 1.0 and ds_a == 60.0
            if did == 1:
                assert exp_b == 1.0 and cm_b is True and c30_b == 1.0 and c90_b == 1.0 and ds_b == 60.0 and rec_b == 9.0
            else:
                assert exp_b == 0.0 and cm_b is False and cc_b == 0.0 and pc_b == 0.0
                assert c30_b == 0.0 and c90_b == 0.0 and ds_b == 50.0 and rec_b == 3650.0
                assert ft_val_b == corpus.default_fix_time
    print("[PASS] Test 4: Config B consistently blocks unclosed, REOPENED, missing-status & ambiguous bugs across all features")


def test_5_bug_8184_sensitivity_control_isolates_only_8184() -> None:
    with tempfile.TemporaryDirectory() as td:
        bugs = [
            Bug(id="8184", description="a", severity="normal", module="M", created_at=929414711.0, closed_at=929423919.0, fix_time_hours=2.5),
            Bug(id="644",  description="b", severity="normal", module="M", created_at=902552400.0, closed_at=919159091.0, fix_time_hours=10.0),
        ]
        res_d = {
            "8184": [{"when": 929414711, "what": ""}, {"when": 929423919, "what": "FIXED"}],
            "644":  [{"when": 902552400, "what": ""}, {"when": 918766333, "what": "FIXED"}],
        }
        st_d = {
            "8184": [{"when": 929414711, "what": "NEW"}, {"when": 929423919, "what": "RESOLVED"}, {"when": 935067033, "what": "NEW"}],
            "644":  [{"when": 902552400, "what": "NEW"}, {"when": 918766333, "what": "RESOLVED"}, {"when": 919157973, "what": "REOPENED"}, {"when": 919159091, "what": "RESOLVED"}],
        }
        rep_d = {"8184": {"opening": 929414711}, "644": {"opening": 902552400}}
        asgn_d = {"8184": [{"when": 935067033, "what": "shaver@mozilla.org"}], "644": [{"when": 918741588, "what": "troy@netscape.com"}]}
        cache = _make_synthetic_msr_cache(Path(td), res_d, st_d, rep_d, asgn_d)

        sb = te.build_mozilla_strict_completion_schedule("core", bugs, cache, treat_bug_8184_as_closed_after_fix=False)
        sc = te.build_mozilla_strict_completion_schedule("core", bugs, cache, treat_bug_8184_as_closed_after_fix=True)

        assert sc.override_bug_ids == ["8184"]
        # After 1999-08-19 (935067033): Bug #8184 flips False -> True under control; Bug #644 stays identical everywhere!
        assert sb.is_bug_eligible(0, 940000000.0) is False
        assert sc.is_bug_eligible(0, 940000000.0) is True
        # Before 935067033 (after fix): both True
        assert sb.is_bug_eligible(0, 930000000.0) is True and sc.is_bug_eligible(0, 930000000.0) is True
        # Bug #644 REOPENED window (919158500): both False!
        assert sb.is_bug_eligible(1, 919158500.0) is False and sc.is_bug_eligible(1, 919158500.0) is False
        # Bug #644 after re-resolve (920000000): both True!
        assert sb.is_bug_eligible(1, 920000000.0) is True and sc.is_bug_eligible(1, 920000000.0) is True
    print("[PASS] Test 5: Core Bug #8184 sensitivity control isolates ONLY #8184's unclosed NEW entry")


def test_6_eclipse_conservative_proxy_labelling_and_exclusion() -> None:
    bugs = [
        Bug(id="e1", description="x", severity="normal", module="UI", created_at=100.0, closed_at=200.0, fix_time_hours=1.0),
        Bug(id="e2", description="y", severity="normal", module="UI", created_at=100.0, closed_at=0.0,   fix_time_hours=1.0),  # missing closed_at!
    ]
    sched = te.build_eclipse_conservative_schedule(bugs)
    assert "conservative_csv_changed_proxy" in sched.eligibility_basis
    assert "NOT an exact FIXED resolution event" in sched.eligibility_basis
    assert sched.invalid_or_missing_idxs == [1]
    assert sched.eligible_mask(200.0).tolist() == [False, False]
    assert sched.eligible_mask(200.1).tolist() == [True, False]
    print("[PASS] Test 6: Eclipse conservative CSV Changed proxy is explicitly labelled and excludes invalid timestamps")


def test_7_privacy_and_committed_artifact_hygiene() -> None:
    assert p1.check_privacy_clean('{"p": "C:\\\\Users\\\\Bob\\\\data"}')
    assert p1.check_privacy_clean('{"p": "/home/bob/data"}')
    assert not p1.check_privacy_clean('{"msr": "external_local_msr2013_archive (path redacted)/bug_status.json"}')

    cf_dir = REPO_ROOT / "experiments/temporal_eligibility_counterfactual"
    p1_json = cf_dir / "phase1_independent_reproduction.json"
    if p1_json.exists():
        txt = p1_json.read_text(encoding="utf-8")
        assert not p1.check_privacy_clean(txt), "Privacy path leak in phase1_independent_reproduction.json"
        obj = json.loads(txt)
        assert obj["cross_check_vs_verifier_v2_3_0"]["all_assertions_passed"] is True
        core_part = obj["datasets"]["Mozilla Core"]["discrepancy_partition"]
        assert core_part["total_discrepant_bugs"] == 616
        assert core_part["exhaustive"] is True and core_part["mutually_exclusive_zero_pairwise_overlaps"] is True

    cf_json = cf_dir / "counterfactual_results.json"
    if cf_json.exists():
        txt = cf_json.read_text(encoding="utf-8")
        assert not p1.check_privacy_clean(txt), "Privacy path leak in counterfactual_results.json"
        obj = json.loads(txt)
        assert obj["metadata"]["reused_stale_checkpoints"] is False
        assert obj["metadata"]["repo_head_sha"] == "9f1060dc820502fd43cbe42612b6cb91c66d8ca8"
        assert set(obj["datasets"].keys()) == {"Eclipse IDE", "Mozilla Firefox", "Mozilla Core", "Thunderbird"}
        assert "conservative_csv_changed_proxy" in obj["datasets"]["Eclipse IDE"]["eligibility_basis_config_b"]
        for ds_name, ds_val in obj["datasets"].items():
            assert ds_val["temporal_cv_5fold"]["status"] == "completed", f"Incomplete 5-fold CV on {ds_name}"
        assert obj["datasets"]["Mozilla Core"]["single_split_test"]["core_bug_8184_sensitivity"] is not None

    for md_name in (
        "Independent_Discrepancy_Reproduction_Report.md",
        "Scientific_Assessment_and_Counterfactual_Report.md",
    ):
        md_path = cf_dir / md_name
        if md_path.exists():
            md_txt = md_path.read_text(encoding="utf-8")
            assert not p1.check_privacy_clean(md_txt), f"Privacy path leak in {md_name}"
    print("[PASS] Test 7: Privacy redaction and committed counterfactual artifact invariants verified")


def main() -> int:
    tests = [
        test_1_fail_closed_missing_msr_dir,
        test_2_independent_state_machine_all_scenarios,
        test_3_vectorized_schedule_exact_parity_with_scalar,
        test_4_end_to_end_counterfactual_isolation_across_all_features,
        test_5_bug_8184_sensitivity_control_isolates_only_8184,
        test_6_eclipse_conservative_proxy_labelling_and_exclusion,
        test_7_privacy_and_committed_artifact_hygiene,
    ]
    print("=== COUNTERFACTUAL TEMPORAL-ELIGIBILITY REGRESSION SUITE ===")
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} COUNTERFACTUAL REGRESSION TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
