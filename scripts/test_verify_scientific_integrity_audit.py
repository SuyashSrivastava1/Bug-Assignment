"""
scripts/test_verify_scientific_integrity_audit.py

Fail-closed regression test suite for scripts/verify_scientific_integrity_audit.py.

Using isolated temporary fixtures (never touching official repository artifacts or
private MSR 2013 files), proves that:
  1. Missing required repository file -> nonzero exit status (Gate 0 fail-closed).
  2. Modified/removed source line match -> nonzero exit status (C-2 & M-2 fail-closed).
  3. Tampered dataset fingerprint hash -> nonzero exit status (dataset_fingerprint_integrity fail-closed).
  4. Tampered LaTeX table parity -> nonzero exit status (tables_and_pdf_parity_baseline fail-closed).
  5. Tampered quantitative condition (52 vs. 53 Eclipse diffs) -> nonzero exit status (M-4 fail-closed).
  6. Explicitly supplied missing --msr-dir -> nonzero exit status (fail-closed, never silently skipped).
  7. M-6 causes_data_leakage is strictly derived from boundary checks (flips True & fails on boundary crossing).
  8. C-1 exact as-of-query resolution handling never silently substitutes CSV Changed for missing/incomplete/malformed
     histories and rejects missing FIXED events or mismatched CSV assignees.
  9. C-2 separates first-to-final value differences from verified post-opening mutations (last_when > opening),
     reports missing/incomplete histories, and gates at/after-assignment counts strictly on CSV-verified Assignee matches.
 10. Privacy path redaction detects local Windows/POSIX paths and public-mode output contains zero local paths.
 11. As-of-query resolution state replay (unit + C-1 integration + Stage-1 Recall@K diagnostics) across all 6 synthetic
     reopening, exact-boundary, and missing/incomplete/malformed history scenarios.
 12. Equal-timestamp resolution ties (identical vs. conflicting in both JSON orderings), explicit reopening clear vs.
     direct non-FIXED relabeling classification, and exclusion of ambiguous equal-timestamp pairs in C-1 & Stage-1.
 13. Joint (resolution.json + bug_status.json) as-of-query state reconstruction across all 7 required scenarios:
     FIXED+RESOLVED, FIXED->REOPENED without clear, REOPENED->RESOLVED, resolution clear without status transition,
     equal-timestamp status+resolution transitions, conflicting simultaneous transitions (order-invariant ambiguous),
     and missing/incomplete/malformed status histories.
 14. End-to-end C-1 (30d/90d + historical training/feature impact + mutually exclusive discrepancy partition + fail-closed
     status provenance gates) and Stage-1 Top-K diagnostics enforcing identical joint status+resolution eligibility logic.

Usage:
    python scripts/test_verify_scientific_integrity_audit.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts import verify_scientific_integrity_audit as vsia
from src.models.bug import Bug

REQUIRED_FIXTURE_DIRS_AND_FILES = [
    "data/eclipse/final dataset for work ecllipse.csv",
    "data/mozilla_firefox/mozilla_firefox.csv",
    "data/mozilla_core/mozilla_core.csv",
    "data/thunderbird/thunderbird.csv",
    "results/canonical_results.json",
    "final_revised_submission/repro_evidence_0af7aba/reproduced_canonical_results.json",
    "final_revised_submission/repro_evidence_0af7aba/json_comparison_report.json",
    "final_revised_submission/repro_evidence_0af7aba/dataset_fingerprint_manifest.json",
    "final_revised_submission/repro_evidence_0af7aba/historical_eclipse_meta.json",
    "final_revised_submission/repro_evidence_0af7aba/reproduced_eclipse_meta.json",
    "final_revised_submission/repro_evidence_0af7aba/full_repro_0af7aba.log.gz",
    "final_revised_submission/Main_Manuscript.pdf",
    "final_revised_submission/Highlighted_Manuscript.pdf",
    "final_revised_submission/Scientific_Integrity_Audit_Report.md",
    "final_revised_submission/Full_Computational_Reproduction_Report.md",
    "final_revised_submission/Temporal_Isolation_Audit.md",
    "final_revised_submission/Technical_Audit_Report.md",
    "final_revised_submission/Claim_to_Manuscript_Evidence_Map.md",
    "src/loaders/base.py",
    "src/loaders/csv_loader.py",
    "src/evaluation/dataset_utils.py",
    "src/models/assigner.py",
    "src/models/ltr_data_builder.py",
    "src/models/ltr_trainer.py",
    "src/models/alkhazi_ltr.py",
    "src/models/transformer_classifier.py",
    "scripts/parse_msr2013.py",
    "scripts/run_all_experiments.py",
    "scripts/run_latency_benchmark.py",
    "scripts/generate_latex_artifacts.py",
    "test_model.py",
]


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _create_repo_fixture(tmp_dir: Path, mutate_copies: set[str] | None = None) -> Path:
    """Create a lightweight isolated repo copy (hardlinking untouched files, copying mutated targets)."""
    mutate_copies = mutate_copies or set()
    for rel in REQUIRED_FIXTURE_DIRS_AND_FILES:
        src = REPO_ROOT / rel
        dst = tmp_dir / rel
        if rel in mutate_copies:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        else:
            _link_or_copy(src, dst)
    for sub in ("tables", "figures"):
        for src in (REPO_ROOT / sub).iterdir():
            if not src.is_file():
                continue
            rel = f"{sub}/{src.name}"
            dst = tmp_dir / rel
            if rel in mutate_copies:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
            else:
                _link_or_copy(src, dst)
    return tmp_dir


def _run_verifier_subprocess(repo_root: Path, out_json: Path, extra_args: list[str] | None = None) -> tuple[int, dict, str, str]:
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts/verify_scientific_integrity_audit.py"),
        "--repo-root", str(repo_root),
        "--no-msr",
        "--no-stage1-recall",
        "--output-json", str(out_json),
    ]
    if extra_args:
        cmd.extend(extra_args)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    data = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    return proc.returncode, data, proc.stdout, proc.stderr


def test_1_missing_required_file_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = _create_repo_fixture(Path(td) / "repo")
        (root / "tables/tab_main_results.tex").unlink()
        out_json = Path(td) / "out.json"
        rc, data, _, _ = _run_verifier_subprocess(root, out_json)
        assert rc != 0, f"Expected nonzero exit on missing table file, got {rc}"
        assert data["verification_summary"]["overall_required_checks_passed"] is False
        failed = {g["gate"]: g for g in data["verification_summary"]["failed_required_gates"]}
        assert "required_tracked_inputs_integrity" in failed
        assert failed["required_tracked_inputs_integrity"]["status"] == "unverified_missing_evidence"
    print("[PASS] Test 1: Missing required file fails closed with nonzero exit status")


def test_2_modified_source_lines_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = _create_repo_fixture(
            Path(td) / "repo",
            mutate_copies={"scripts/parse_msr2013.py", "src/models/assigner.py"},
        )
        # Break C-2 code line match
        p_msr = root / "scripts/parse_msr2013.py"
        p_msr.write_text(p_msr.read_text(encoding="utf-8").replace("def get_latest_value(", "def get_initial_value("), encoding="utf-8")
        # Break M-2 code line match
        p_asg = root / "src/models/assigner.py"
        p_asg.write_text(p_asg.read_text(encoding="utf-8").replace("ds = min(100.0, 50.0 + n_comps * 10.0)", "ds = 0.0"), encoding="utf-8")

        out_json = Path(td) / "out.json"
        rc, data, _, _ = _run_verifier_subprocess(root, out_json)
        assert rc != 0, f"Expected nonzero exit on modified source lines, got {rc}"
        failed = {g["gate"]: g for g in data["verification_summary"]["failed_required_gates"]}
        assert "C-2" in failed and "parse_msr2013_defines_get_latest_value" in failed["C-2"]["failed_checks"]
        assert "M-2" in failed and "assigner_domain_skill_formula_found" in failed["M-2"]["failed_checks"]
        assert data["findings"]["C-2"]["status"] == "failed_inconsistent"
        assert data["findings"]["M-2"]["status"] == "failed_inconsistent"
    print("[PASS] Test 2: Missing/modified source lines fail closed on C-2 and M-2")


def test_3_tampered_hash_table_and_quantitative_condition_fail_closed() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = _create_repo_fixture(
            Path(td) / "repo",
            mutate_copies={
                "final_revised_submission/repro_evidence_0af7aba/dataset_fingerprint_manifest.json",
                "tables/tab_main_results.tex",
                "final_revised_submission/repro_evidence_0af7aba/json_comparison_report.json",
            },
        )
        # 1) Tamper dataset fingerprint hash
        fp_p = root / "final_revised_submission/repro_evidence_0af7aba/dataset_fingerprint_manifest.json"
        fp_obj = json.loads(fp_p.read_text(encoding="utf-8"))
        fp_obj["eclipse"]["data_hash"] = "000000000000"
        fp_p.write_text(json.dumps(fp_obj, indent=2), encoding="utf-8")

        # 2) Tamper a tracked LaTeX table
        t_p = root / "tables/tab_main_results.tex"
        orig_tex = t_p.read_text(encoding="utf-8")
        mutated_tex = orig_tex.replace("22.00", "99.99", 1)
        assert mutated_tex != orig_tex, "Table tamper mutation was a no-op"
        t_p.write_text(mutated_tex, encoding="utf-8")

        # 3) Tamper M-4 quantitative condition (drop 1 deterministic_numeric_diff -> 52 instead of 53)
        c_p = root / "final_revised_submission/repro_evidence_0af7aba/json_comparison_report.json"
        c_obj = json.loads(c_p.read_text(encoding="utf-8"))
        for idx, item in enumerate(c_obj["all_comparisons"]):
            if item.get("classification") == "deterministic_numeric_diff":
                c_obj["all_comparisons"].pop(idx)
                break
        c_p.write_text(json.dumps(c_obj), encoding="utf-8")

        out_json = Path(td) / "out.json"
        rc, data, _, _ = _run_verifier_subprocess(root, out_json)
        assert rc != 0, f"Expected nonzero exit on tampered hash/table/quant, got {rc}"
        failed = {g["gate"]: g for g in data["verification_summary"]["failed_required_gates"]}
        assert "dataset_fingerprint_integrity" in failed
        assert "eclipse_data_hash_match" in failed["dataset_fingerprint_integrity"]["failed_checks"]
        assert "tables_and_pdf_parity_baseline" in failed
        assert "all_11_tables_exact_match" in failed["tables_and_pdf_parity_baseline"]["failed_checks"]
        assert "M-4" in failed
        assert "exactly_53_deterministic_numeric_diffs" in failed["M-4"]["failed_checks"]
    print("[PASS] Test 3: Tampered fingerprint hash, LaTeX table, and M-4 quantitative count all fail closed")


def test_4_explicit_missing_msr_dir_fails_closed() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = _create_repo_fixture(Path(td) / "repo")
        out_json = Path(td) / "out.json"
        missing_msr = Path(td) / "does_not_exist_msr"
        cmd = [
            sys.executable,
            str(REPO_ROOT / "scripts/verify_scientific_integrity_audit.py"),
            "--repo-root", str(root),
            "--msr-dir", str(missing_msr),
            "--no-stage1-recall",
            "--output-json", str(out_json),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode != 0, f"Expected nonzero exit when explicit --msr-dir is missing, got {proc.returncode}"
        data = json.loads(out_json.read_text(encoding="utf-8"))
        failed = {g["gate"]: g for g in data["verification_summary"]["failed_required_gates"]}
        assert "C-1" in failed and "C-2" in failed
        assert data["findings"]["C-1"]["optional_msr_exact_fixed_status"] == "failed_msr_files_missing"
        assert data["findings"]["C-2"]["optional_msr_empirical_mutation_status"] == "failed_msr_files_missing"
    print("[PASS] Test 4: Explicitly supplied missing --msr-dir fails closed on C-1 and C-2")


def test_5_m6_causes_data_leakage_is_derived_not_hardcoded() -> None:
    # Build synthetic splits for all 4 keys; inject a created_at boundary crossing in Eclipse fold 1
    def _make_bugs(n: int, inject_crossing: bool = False) -> list[Bug]:
        bugs = [
            Bug(id=str(i), description="bug", severity="normal", module="UI",
                created_at=float(1000 + i * 10), closed_at=float(1050 + i * 10), fix_time_hours=1.0)
            for i in range(n)
        ]
        if inject_crossing:
            fs = n // 5
            tpf = min(500, max(100, fs // 4))
            fst = fs - tpf
            # Make last training bug of fold 1 equal to first test bug of fold 1 -> boundary crossing!
            bugs[fst - 1].created_at = bugs[fst].created_at
        return bugs

    splits = {}
    for key, name, n, cross in [
        ("eclipse", "Eclipse IDE", 1000, True),
        ("firefox", "Mozilla Firefox", 1000, False),
        ("core", "Mozilla Core", 10000, False),
        ("thunderbird", "Thunderbird", 1000, False),
    ]:
        all_b = _make_bugs(n, inject_crossing=cross)
        splits[key] = {
            "name": name,
            "all_bugs": all_b,
            "val_bugs": all_b[-400:-200],
            "test_bugs": all_b[-200:],
        }

    res = vsia.verify_m6_cv_ranges_and_overlaps(REPO_ROOT, splits)
    assert res["datasets"]["Eclipse IDE"]["train_test_created_at_boundary_crossings"] == 1
    assert res["datasets"]["Eclipse IDE"]["causes_data_leakage"] is True
    assert res["datasets"]["Mozilla Firefox"]["causes_data_leakage"] is False
    assert res["required_checks_passed"] is False
    assert res["status"] == "failed_inconsistent"
    assert "zero_train_test_created_at_boundary_crossings_all_20_folds" in res["failed_checks"]
    print("[PASS] Test 5: M-6 causes_data_leakage is derived from actual boundary checks and fails closed")


def test_6_c1_no_silent_fixed_fallback_and_csv_assignee_check() -> None:
    with tempfile.TemporaryDirectory() as td:
        troot = Path(td)
        msr = troot / "msr"
        msr.mkdir()
        # Write tiny synthetic CSVs for all 4 datasets (Firefox has missing FIXED + mismatched assignee)
        splits = {}
        reports_data = {}
        res_data = {}
        status_data = {}
        assign_data = {}
        for key, name in [("eclipse", "Eclipse IDE"), ("firefox", "Mozilla Firefox"), ("core", "Mozilla Core"), ("thunderbird", "Thunderbird")]:
            rel_csv = f"{key}.csv"
            p_csv = troot / rel_csv
            tr_bugs = []
            te_bugs = []
            rows = []
            # 12 train bugs (ids 1..12) + 2 test bugs (ids 101..102)
            base_ts = 1_700_000_000.0
            for i in range(1, 13):
                bid = f"{key}_{i}"
                cr = base_ts + i * 86400.0
                cl = base_ts + 20 * 86400.0  # unclosed at test query time
                tr_bugs.append(Bug(id=bid, description="crash", severity="normal", module="UI", created_at=cr, closed_at=cl, fix_time_hours=10.0))
                rows.append({"Bug ID": bid, "Assignee": f"dev{i}@example.org"})
                if key != "eclipse":
                    reports_data[bid] = {"opening": int(cr)}
                    # On Firefox:
                    #   bug 9 : missing resolution history ([])
                    #   bug 10: incomplete resolution history (when=None)
                    #   bug 11: valid history lacking FIXED (DUPLICATE)
                    #   bug 12: mismatched CSV Assignee
                    if key == "firefox" and i == 9:
                        res_data[bid] = []
                    elif key == "firefox" and i == 10:
                        res_data[bid] = [{"when": None, "what": "FIXED"}]
                    elif key == "firefox" and i == 11:
                        res_data[bid] = [{"when": int(cr + 100), "what": "DUPLICATE"}]
                    else:
                        res_data[bid] = [{"when": int(cl), "what": "FIXED"}]
                    status_data[bid] = [{"when": int(cr), "what": "NEW"}, {"when": int(cl), "what": "RESOLVED"}]
                    if key == "firefox" and i == 12:
                        assign_data[bid] = [{"when": int(cl), "what": "wrong_person@example.org"}]
                    else:
                        assign_data[bid] = [{"when": int(cl), "what": f"dev{i}@example.org"}]

            for j in range(1, 3):
                bid = f"{key}_t{j}"
                cr = base_ts + (13 + j) * 86400.0
                te_bugs.append(Bug(id=bid, description="crash", severity="normal", module="UI", created_at=cr, closed_at=cr + 86400.0, fix_time_hours=10.0))
                rows.append({"Bug ID": bid, "Assignee": "dev1@example.org"})

            with open(p_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["Bug ID", "Assignee"])
                w.writeheader()
                w.writerows(rows)

            splits[key] = {
                "name": name,
                "csv": rel_csv,
                "all_bugs": tr_bugs + te_bugs,
                "train_bugs": tr_bugs,
                "test_bugs": te_bugs,
                "resolutions": {},
                "train_devs": [],
            }

        (msr / "reports.json").write_text(json.dumps({"reports": reports_data}), encoding="utf-8")
        (msr / "resolution.json").write_text(json.dumps({"resolution": res_data}), encoding="utf-8")
        (msr / "bug_status.json").write_text(json.dumps({"bug_status": status_data}), encoding="utf-8")
        (msr / "assigned_to.json").write_text(json.dumps({"assigned_to": assign_data}), encoding="utf-8")

        inv: dict = {}
        out = vsia.verify_c1_unclosed_temporal_leakage(
            troot, splits, {"required_checks_passed": True}, msr, True, False, inv, set()
        )
        ff = out["msr2013_exact_fixed_and_assignee_leakage"]["datasets"]["Mozilla Firefox"]
        acct = ff["train_bugs_provenance_accounting"]
        assert acct["valid_resolution_history_count"] == 10
        assert acct["resolution_history_missing_count"] == 1
        assert acct["resolution_history_incomplete_count"] == 1
        assert acct["resolution_history_malformed_count"] == 0
        assert acct["exact_fixed_found_count"] == 9
        assert acct["exact_fixed_missing_count"] == 3  # bugs 9 (missing), 10 (incomplete), 11 (DUPLICATE)
        assert acct["silent_csv_changed_fallback_count"] == 0
        assert acct["assignee_matched_csv_count"] == 11
        assert acct["assignee_mismatched_csv_count"] == 1
        assert acct["assignee_fallback_count"] == 0
        # Missing/incomplete bugs (9, 10) must be excluded from exact denominator (2 queries x 2 bugs = 4 excluded pairs)
        assert ff["test_prior_30d_not_fixed_as_of_query"]["excluded_invalid_resolution_pairs"] == 4
        assert ff["test_prior_30d_not_fixed_as_of_query"]["denominator"] == 20
        # Mismatched assignee bug (12) must be excluded from exact assignee denominator (2 excluded pairs)
        assert ff["test_prior_30d_final_assignee_in_future"]["excluded_unmatched_assignee_pairs"] == 2
        assert ff["test_prior_30d_final_assignee_in_future"]["denominator"] == 22
        # And the MSR gate must fail closed on missing/incomplete histories, missing FIXED, and mismatched assignee!
        assert out["msr2013_exact_fixed_and_assignee_leakage"]["verified"] is False
        assert out["required_checks_passed"] is False
        assert "firefox_all_train_have_valid_resolution_history" in out["msr2013_exact_fixed_and_assignee_leakage"]["failed_checks"]
        assert "firefox_all_train_have_exact_fixed" in out["msr2013_exact_fixed_and_assignee_leakage"]["failed_checks"]
        assert "firefox_all_train_assignees_match_csv" in out["msr2013_exact_fixed_and_assignee_leakage"]["failed_checks"]
    print("[PASS] Test 6: C-1 excludes missing/incomplete histories with zero CSV Changed fallback and flags assignee mismatches")


def test_7_c2_separates_first_to_final_vs_post_opening_and_gates_assignee() -> None:
    with tempfile.TemporaryDirectory() as td:
        troot = Path(td)
        msr = troot / "msr"
        msr.mkdir()
        (troot / "scripts").mkdir()
        shutil.copy2(REPO_ROOT / "scripts/parse_msr2013.py", troot / "scripts/parse_msr2013.py")

        splits = {}
        reports_data: dict = {}
        comp_data: dict = {}
        prod_data: dict = {}
        sev_data: dict = {}
        desc_data: dict = {}
        assign_data: dict = {}

        for key, name in [("firefox", "Mozilla Firefox"), ("core", "Mozilla Core"), ("thunderbird", "Thunderbird")]:
            rel_csv = f"{key}.csv"
            rows = []
            bugs = []
            if key == "firefox":
                # Bug 1: component first!=final BUT last_when == opening (NOT post-opening!)
                # Bug 2: component first!=final, last_when > opening, last_when >= assign_ts, BUT assignee mismatches CSV!
                # Bug 3: component first!=final, last_when > opening, last_when >= assign_ts, CSV assignee matches!
                # Bug 4: missing component history completely!
                spec = [
                    ("ff1", "alice@x", "alice@x", 1000, [{"when": 900, "what": "A"}, {"when": 1000, "what": "B"}], 1200),
                    ("ff2", "bob@x", "WRONG@x", 1000, [{"when": 1000, "what": "A"}, {"when": 1500, "what": "B"}], 1400),
                    ("ff3", "carol@x", "carol@x", 1000, [{"when": 1000, "what": "A"}, {"when": 1600, "what": "B"}], 1500),
                    ("ff4", "dave@x", "dave@x", 1000, [], 1500),
                ]
                for bid, csv_a, hist_a, op_ts, ch, as_ts in spec:
                    bugs.append(Bug(id=bid, description="s", severity="normal", module="B", created_at=float(op_ts), closed_at=float(op_ts + 1000), fix_time_hours=1.0))
                    rows.append({"Bug ID": bid, "Assignee": csv_a})
                    reports_data[bid] = {"opening": op_ts}
                    comp_data[bid] = ch
                    prod_data[bid] = [{"when": op_ts, "what": "P1"}, {"when": op_ts + 100, "what": "P2"}]
                    sev_data[bid] = [{"when": op_ts, "what": "normal"}, {"when": op_ts + 100, "what": "major"}]
                    desc_data[bid] = [{"when": op_ts, "what": "old"}, {"when": op_ts + 100, "what": "new"}]
                    assign_data[bid] = [{"when": as_ts, "what": hist_a}]
            else:
                bid = f"{key}_1"
                bugs.append(Bug(id=bid, description="s", severity="normal", module="B", created_at=1000.0, closed_at=2000.0, fix_time_hours=1.0))
                rows.append({"Bug ID": bid, "Assignee": "dev@x"})
                reports_data[bid] = {"opening": 1000}
                comp_data[bid] = [{"when": 1000, "what": "A"}, {"when": 1200, "what": "B"}]
                prod_data[bid] = [{"when": 1000, "what": "P1"}, {"when": 1200, "what": "P2"}]
                sev_data[bid] = [{"when": 1000, "what": "normal"}, {"when": 1200, "what": "major"}]
                desc_data[bid] = [{"when": 1000, "what": "old"}, {"when": 1200, "what": "new"}]
                assign_data[bid] = [{"when": 1100, "what": "dev@x"}]

            with open(troot / rel_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["Bug ID", "Assignee"])
                w.writeheader()
                w.writerows(rows)
            splits[key] = {"name": name, "csv": rel_csv, "all_bugs": bugs, "test_bugs": bugs}

        (msr / "reports.json").write_text(json.dumps({"reports": reports_data}), encoding="utf-8")
        (msr / "component.json").write_text(json.dumps({"component": comp_data}), encoding="utf-8")
        (msr / "product.json").write_text(json.dumps({"product": prod_data}), encoding="utf-8")
        (msr / "severity.json").write_text(json.dumps({"severity": sev_data}), encoding="utf-8")
        (msr / "short_desc.json").write_text(json.dumps({"short_desc": desc_data}), encoding="utf-8")
        (msr / "assigned_to.json").write_text(json.dumps({"assigned_to": assign_data}), encoding="utf-8")

        inv: dict = {}
        out = vsia.verify_c2_post_triage_field_leakage(troot, splits, msr, True, inv, set())
        ff_all = out["empirical_mutation_rates"]["datasets"]["Mozilla Firefox"]["all_clean"]
        av = ff_all["assignee_vs_csv_verification"]
        assert av["matched_csv_assignee"] == 3 and av["mismatched_csv_assignee"] == 1
        comp = ff_all["fields"]["component"]
        assert comp["missing_history_count"] == 1
        # Valid history bugs = 3 (ff1, ff2, ff3); all 3 differ first->final
        assert comp["first_to_final_diff"]["numerator"] == 3 and comp["first_to_final_diff"]["denominator"] == 3
        # Strictly post-opening (last_when > 1000) = only 2 (ff2, ff3); ff1 has last_when == 1000!
        assert comp["verified_post_opening_mutation"]["numerator"] == 2 and comp["verified_post_opening_mutation"]["denominator"] == 3
        assert comp["first_to_final_not_post_opening_count"] == 1
        # At/after VERIFIED CSV final assignment: ff3 only (ff2 excluded due to mismatched assignee; ff1 had 1000 < 1200)
        assert comp["at_or_after_verified_final_assignment"]["numerator"] == 1
        assert comp["at_or_after_verified_final_assignment"]["denominator"] == 3
        assert comp["at_or_after_verified_final_assignment"]["excluded_unverified_assignee_mutations"] == 1
        # Must fail closed on missing history & mismatched assignee!
        assert out["empirical_mutation_rates"]["verified"] is False
        assert out["required_checks_passed"] is False
    print("[PASS] Test 7: C-2 cleanly separates first-to-final vs. post-opening and gates on CSV-verified Assignee")


def test_8_privacy_path_detection() -> None:
    assert vsia.check_no_local_paths_in_text('{"path": "C:\\\\Users\\\\Alice\\\\repo"}')
    assert vsia.check_no_local_paths_in_text('{"path": "C:/Users/Alice/repo"}')
    assert vsia.check_no_local_paths_in_text('{"path": "/home/alice/repo"}')
    assert vsia.check_no_local_paths_in_text('{"path": "/Users/alice/repo"}')
    assert not vsia.check_no_local_paths_in_text('{"msr_archive_label": "external_local_msr2013_archive (path redacted)"}')
    print("[PASS] Test 8: Privacy detector catches local Windows/POSIX paths and permits redacted labels")


def test_9_as_of_query_resolution_state_all_six_scenarios() -> None:
    # 1. FIXED before query, no reopening (intentionally unsorted input to verify chronological sorting)
    st, w, s = vsia.parse_resolution_history([
        {"when": 200, "what": "FIXED"},
        {"when": 100, "what": ""},
    ])
    assert st == "ok" and w == [100.0, 200.0] and s == ["", "FIXED"]
    assert vsia.is_fixed_as_of_query(w, s, 300.0) is True
    assert vsia.has_post_fixed_non_fixed_transition(s) is False
    assert vsia.has_explicit_reopening_clear_after_fixed(s) is False
    assert vsia.has_direct_non_fixed_relabeling_only_after_fixed(s) is False

    # 2. FIXED followed by explicit reopening clear ('') before query -> ineligible
    st, w, s = vsia.parse_resolution_history([
        {"when": 100, "what": ""},
        {"when": 200, "what": "FIXED"},
        {"when": 250, "what": ""},
    ])
    assert st == "ok" and vsia.has_post_fixed_non_fixed_transition(s) is True
    assert vsia.has_explicit_reopening_clear_after_fixed(s) is True
    assert vsia.has_direct_non_fixed_relabeling_only_after_fixed(s) is False
    assert vsia.is_fixed_as_of_query(w, s, 300.0) is False

    # 2b. Direct non-FIXED relabeling (FIXED -> WONTFIX -> FIXED without '') distinguished from reopening clear
    st_rel, w_rel, s_rel = vsia.parse_resolution_history([
        {"when": 100, "what": ""},
        {"when": 200, "what": "FIXED"},
        {"when": 250, "what": "WONTFIX"},
        {"when": 350, "what": "FIXED"},
    ])
    assert st_rel == "ok"
    assert vsia.has_post_fixed_non_fixed_transition(s_rel) is True
    assert vsia.has_explicit_reopening_clear_after_fixed(s_rel) is False
    assert vsia.has_direct_non_fixed_relabeling_only_after_fixed(s_rel) is True
    assert vsia.is_fixed_as_of_query(w_rel, s_rel, 300.0) is False  # state at 300 is WONTFIX -> not FIXED!
    assert vsia.is_fixed_as_of_query(w_rel, s_rel, 400.0) is True   # re-fixed at 350 -> FIXED!

    # 3. FIXED followed by reopening AFTER query -> eligible at earlier query (250)
    st, w, s = vsia.parse_resolution_history([
        {"when": 100, "what": ""},
        {"when": 200, "what": "FIXED"},
        {"when": 350, "what": ""},
        {"when": 450, "what": "FIXED"},
    ])
    assert st == "ok" and vsia.has_explicit_reopening_clear_after_fixed(s) is True
    assert vsia.is_fixed_as_of_query(w, s, 250.0) is True

    # 4. FIXED -> reopening -> FIXED again: eligibility toggles strictly by query timestamp
    assert vsia.is_fixed_as_of_query(w, s, 150.0) is False  # before 1st FIXED
    assert vsia.is_fixed_as_of_query(w, s, 200.0) is False  # exact 1st FIXED boundary -> unavailable
    assert vsia.is_fixed_as_of_query(w, s, 250.0) is True   # strictly after 1st FIXED, before reopen
    assert vsia.is_fixed_as_of_query(w, s, 350.0) is True   # exact reopen boundary -> reopen not yet observable
    assert vsia.is_fixed_as_of_query(w, s, 400.0) is False  # reopened -> ineligible
    assert vsia.is_fixed_as_of_query(w, s, 450.0) is False  # exact 2nd FIXED boundary -> unavailable
    assert vsia.is_fixed_as_of_query(w, s, 451.0) is True   # strictly after 2nd FIXED -> eligible again

    # 5. Resolution event exactly at query timestamp -> not yet eligible
    st5, w5, s5 = vsia.parse_resolution_history([{"when": 300, "what": "FIXED"}])
    assert st5 == "ok"
    assert vsia.is_fixed_as_of_query(w5, s5, 300.0) is False
    assert vsia.is_fixed_as_of_query(w5, s5, 300.001) is True

    # 6. Missing, incomplete, and malformed histories explicitly distinguished
    assert vsia.parse_resolution_history(None)[0] == "missing"
    assert vsia.parse_resolution_history([])[0] == "missing"
    assert vsia.parse_resolution_history([{"when": None, "what": "FIXED"}])[0] == "incomplete"
    assert vsia.parse_resolution_history([{"when": 100}])[0] == "incomplete"
    assert vsia.parse_resolution_history([{"when": math.nan, "what": "FIXED"}])[0] == "incomplete"
    assert vsia.parse_resolution_history("not_a_list")[0] == "malformed"
    assert vsia.parse_resolution_history([{"when": True, "what": "FIXED"}])[0] == "malformed"
    assert vsia.parse_resolution_history([{"when": "200", "what": "FIXED"}])[0] == "malformed"
    print("[PASS] Test 9: As-of-query resolution state replay passes all 6 required scenarios")


def test_10_c1_reopening_and_malformed_integration() -> None:
    """Prove C-1 accounts for both old_elig->new_inelig and old_inelig->new_elig transitions + malformed histories."""
    with tempfile.TemporaryDirectory() as td:
        troot = Path(td)
        msr = troot / "msr"
        msr.mkdir()
        base_ts = 1_700_000_000.0
        q_ts = base_ts + 10 * 86400.0  # single query at day 10

        splits = {}
        reports_data = {}
        res_data = {}
        status_data = {}
        assign_data = {}

        for key, name in [("eclipse", "Eclipse IDE"), ("firefox", "Mozilla Firefox"), ("core", "Mozilla Core"), ("thunderbird", "Thunderbird")]:
            rel_csv = f"{key}.csv"
            rows = []
            tr_bugs = []
            # 6 synthetic training bugs created before q_ts (within 30d)
            #   b1: FIXED before query (day 3), no reopening -> eligible (old=elig, new=elig)
            #   b2: FIXED (day 3) then reopened (day 5) before query, NEVER re-fixed -> old=elig, new=inelig!
            #   b3: FIXED (day 3), reopened AFTER query (day 12), re-fixed (day 15) -> old=inelig, new=elig!
            #   b4: FIXED (day 3), reopened (day 5), re-fixed (day 8) -> eligible at day 10 (old=elig, new=elig)
            #   b5: FIXED exactly AT query (day 10) -> not yet eligible (old=inelig, new=inelig)
            #   b6: malformed history on Firefox (closed_at set to day 2 to prove NO proxy fallback!)
            specs = [
                (1, base_ts + 1 * 86400.0, base_ts + 3 * 86400.0, [{"when": int(base_ts + 1 * 86400), "what": ""}, {"when": int(base_ts + 3 * 86400), "what": "FIXED"}], [{"when": int(base_ts + 1 * 86400), "what": "NEW"}, {"when": int(base_ts + 3 * 86400), "what": "RESOLVED"}]),
                (2, base_ts + 1 * 86400.0, base_ts + 3 * 86400.0, [{"when": int(base_ts + 1 * 86400), "what": ""}, {"when": int(base_ts + 3 * 86400), "what": "FIXED"}, {"when": int(base_ts + 5 * 86400), "what": ""}], [{"when": int(base_ts + 1 * 86400), "what": "NEW"}, {"when": int(base_ts + 3 * 86400), "what": "RESOLVED"}, {"when": int(base_ts + 5 * 86400), "what": "REOPENED"}]),
                (3, base_ts + 1 * 86400.0, base_ts + 15 * 86400.0, [{"when": int(base_ts + 1 * 86400), "what": ""}, {"when": int(base_ts + 3 * 86400), "what": "FIXED"}, {"when": int(base_ts + 12 * 86400), "what": ""}, {"when": int(base_ts + 15 * 86400), "what": "FIXED"}], [{"when": int(base_ts + 1 * 86400), "what": "NEW"}, {"when": int(base_ts + 3 * 86400), "what": "RESOLVED"}, {"when": int(base_ts + 12 * 86400), "what": "REOPENED"}, {"when": int(base_ts + 15 * 86400), "what": "RESOLVED"}]),
                (4, base_ts + 1 * 86400.0, base_ts + 8 * 86400.0, [{"when": int(base_ts + 1 * 86400), "what": ""}, {"when": int(base_ts + 3 * 86400), "what": "FIXED"}, {"when": int(base_ts + 5 * 86400), "what": ""}, {"when": int(base_ts + 8 * 86400), "what": "FIXED"}], [{"when": int(base_ts + 1 * 86400), "what": "NEW"}, {"when": int(base_ts + 3 * 86400), "what": "RESOLVED"}, {"when": int(base_ts + 5 * 86400), "what": "REOPENED"}, {"when": int(base_ts + 8 * 86400), "what": "RESOLVED"}]),
                (5, base_ts + 1 * 86400.0, q_ts, [{"when": int(base_ts + 1 * 86400), "what": ""}, {"when": int(q_ts), "what": "FIXED"}], [{"when": int(base_ts + 1 * 86400), "what": "NEW"}, {"when": int(q_ts), "what": "RESOLVED"}]),
                (6, base_ts + 1 * 86400.0, base_ts + 2 * 86400.0, "MALFORMED" if key == "firefox" else [{"when": int(base_ts + 1 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}], [{"when": int(base_ts + 1 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"}]),
            ]
            for i, cr, cl, rh, sh in specs:
                bid = f"{key}_{i}"
                tr_bugs.append(Bug(id=bid, description="crash", severity="normal", module="UI", created_at=cr, closed_at=cl, fix_time_hours=10.0))
                rows.append({"Bug ID": bid, "Assignee": f"dev{i}@x"})
                if key != "eclipse":
                    reports_data[bid] = {"opening": int(cr)}
                    res_data[bid] = rh
                    status_data[bid] = sh
                    assign_data[bid] = [{"when": int(cr + 60), "what": f"dev{i}@x"}]

            te_bugs = [Bug(id=f"{key}_q", description="crash", severity="normal", module="UI", created_at=q_ts, closed_at=q_ts + 86400.0, fix_time_hours=10.0)]
            rows.append({"Bug ID": f"{key}_q", "Assignee": "dev1@x"})
            with open(troot / rel_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["Bug ID", "Assignee"])
                w.writeheader()
                w.writerows(rows)
            splits[key] = {"name": name, "csv": rel_csv, "all_bugs": tr_bugs + te_bugs, "train_bugs": tr_bugs, "test_bugs": te_bugs, "resolutions": {}, "train_devs": []}

        (msr / "reports.json").write_text(json.dumps({"reports": reports_data}), encoding="utf-8")
        (msr / "resolution.json").write_text(json.dumps({"resolution": res_data}), encoding="utf-8")
        (msr / "bug_status.json").write_text(json.dumps({"bug_status": status_data}), encoding="utf-8")
        (msr / "assigned_to.json").write_text(json.dumps({"assigned_to": assign_data}), encoding="utf-8")

        inv: dict = {}
        out = vsia.verify_c1_unclosed_temporal_leakage(troot, splits, {"required_checks_passed": True}, msr, True, False, inv, set())
        ff = out["msr2013_exact_fixed_and_assignee_leakage"]["datasets"]["Mozilla Firefox"]
        acct = ff["train_bugs_provenance_accounting"]
        assert acct["valid_resolution_history_count"] == 5
        assert acct["resolution_history_malformed_count"] == 1
        assert acct["bugs_with_post_fixed_non_fixed_transition_count"] == 3  # b2, b3, b4
        assert acct["bugs_with_explicit_reopening_clear_after_fixed_count"] == 3
        assert acct["bugs_with_direct_non_fixed_relabeling_only_count"] == 0
        assert acct["silent_csv_changed_fallback_count"] == 0

        p30 = ff["test_prior_30d_not_fixed_as_of_query"]
        # Valid bugs = b1 (elig), b2 (inelig), b3 (elig), b4 (elig), b5 (inelig at exact boundary) -> 2 not fixed / 5 denom
        assert p30["denominator"] == 5 and p30["numerator"] == 2
        assert p30["excluded_invalid_resolution_pairs"] == 1  # b6 malformed excluded, NOT substituted with closed_at=day2!
        cmp = p30["comparison_vs_prior_last_fixed_scalar"]
        assert cmp["pairs_old_eligible_to_new_ineligible"] == 1  # b2
        assert cmp["pairs_old_ineligible_to_new_eligible"] == 1  # b3
        assert cmp["pairs_eligibility_changed_total"] == 2
    print("[PASS] Test 10: C-1 integration catches both reopening change directions and excludes malformed histories")


def test_11_stage1_retrieval_uses_same_as_of_query_resolution_logic() -> None:
    """Verify evaluate_stage1_as_of_query_recall() applies exact as-of-query state & never uses closed_at proxy."""
    # 7 synthetic train bugs (each resolved by a distinct dev id 1..7)
    #   0 (dev 1): FIXED at 200 (no reopen) -> eligible at q1=300 and q2=500
    #   1 (dev 2): FIXED at 200, reopened at 250 (not re-fixed) -> INELIGIBLE at q1=300 and q2=500
    #   2 (dev 3): FIXED at 200, reopened at 350, re-fixed at 450 -> ELIGIBLE at q1=300, INELIGIBLE at q_mid=400, ELIGIBLE at q2=500
    #   3 (dev 4): FIXED at 300 (exact q1 boundary) -> INELIGIBLE at q1=300, ELIGIBLE at q_mid=400
    #   4 (dev 5): missing history ([]) with closed_at=150 -> MUST BE EXCLUDED at all queries (no closed_at fallback!)
    #   5 (dev 6): incomplete history (when=None) with closed_at=150 -> MUST BE EXCLUDED at all queries
    #   6 (dev 7): malformed history ("bad") with closed_at=150 -> MUST BE EXCLUDED at all queries
    tr_bugs = [
        Bug(id=f"tr{i}", description="x", severity="normal", module="M", created_at=100.0, closed_at=150.0, fix_time_hours=1.0)
        for i in range(7)
    ]
    raw_histories = [
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}],
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 250, "what": ""}],
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 350, "what": ""}, {"when": 450, "what": "FIXED"}],
        [{"when": 100, "what": ""}, {"when": 300, "what": "FIXED"}],
        [],
        [{"when": None, "what": "FIXED"}],
        "bad",
    ]
    res_parsed = [vsia.parse_resolution_history(h) for h in raw_histories]
    last_fx_scalar = np.array([200.0, 200.0, 450.0, 300.0, np.nan, np.nan, np.nan], dtype=np.float64)
    assign_loc = np.array([120.0] * 7, dtype=np.float64)

    # 6 single-query checks with k=1 targeting each specific historical bug (highest similarity = 0.99)
    # Query 0 (t=300, actual=dev 1, targets bug 0): FIXED before query -> HIT
    # Query 1 (t=300, actual=dev 2, targets bug 1): reopened before query -> MISS
    # Query 2 (t=300, actual=dev 3, targets bug 2): reopened AFTER query -> HIT
    # Query 3 (t=400, actual=dev 3, targets bug 2): reopened before query (at 350), re-fixed after (450) -> MISS
    # Query 4 (t=500, actual=dev 3, targets bug 2): re-fixed before query (at 450) -> HIT
    # Query 5 (t=300, actual=dev 4, targets bug 3): FIXED at exact query ts (300) -> MISS
    # Query 6 (t=300, actual=dev 5, targets bug 4): missing history (closed_at=150) -> MISS (no fallback!)
    # Query 7 (t=300, actual=dev 6, targets bug 5): incomplete history (closed_at=150) -> MISS (no fallback!)
    # Query 8 (t=300, actual=dev 7, targets bug 6): malformed history (closed_at=150) -> MISS (no fallback!)
    query_specs = [
        ("q0", 300.0, 1, 0),
        ("q1", 300.0, 2, 1),
        ("q2", 300.0, 3, 2),
        ("q3", 400.0, 3, 2),
        ("q4", 500.0, 3, 2),
        ("q5", 300.0, 4, 3),
        ("q6", 300.0, 5, 4),
        ("q7", 300.0, 6, 5),
        ("q8", 300.0, 7, 6),
    ]
    te_bugs = [
        Bug(id=qid, description="x", severity="normal", module="M", created_at=qts, closed_at=qts + 10.0, fix_time_hours=1.0)
        for qid, qts, _, _ in query_specs
    ]
    resolutions = {f"tr{i}": i + 1 for i in range(7)}
    for qid, _, actual_dev, _ in query_specs:
        resolutions[qid] = actual_dev
    dev_set = set(range(1, 8))

    sims = np.full((len(query_specs), 7), 0.1, dtype=np.float64)
    for row_i, (_, _, _, target_idx) in enumerate(query_specs):
        sims[row_i, target_idx] = 0.99

    out = vsia.evaluate_stage1_as_of_query_recall(
        sims=sims,
        tr_bugs=tr_bugs,
        te_bugs=te_bugs,
        resolutions=resolutions,
        dev_set=dev_set,
        res_parsed=res_parsed,
        last_fixed_scalar=last_fx_scalar,
        assign_local=assign_loc,
        k=1,
    )
    # Under published (created_at < t) and conservative CSV (closed_at=150 < t), all 9/9 hit!
    assert out["conservative_csv_changed_basis"]["recall_at_20_published_created_lt_t"]["numerator"] == 9
    assert out["conservative_csv_changed_basis"]["recall_at_20_strict_closed_lt_t"]["numerator"] == 9

    asof = out["exact_msr_as_of_query_fixed_basis"]
    assert asof["excluded_invalid_resolution_train_bugs"] == 3  # bugs 4, 5, 6
    # Only q0 (bug 0), q2 (bug 2 @300), and q4 (bug 2 @500) are eligible -> exactly 3/9 hits!
    assert asof["recall_at_20_strict_as_of_query_fixed"]["numerator"] == 3
    # 6 top-1 slots were NOT fixed as-of-query (q1, q3, q5, q6, q7, q8)
    assert asof["topk_slots_not_fixed_as_of_query"]["numerator"] == 6
    # Scalar vs as-of-query changed on q1 (bug 1: old elig -> new inelig) and q2 (bug 2 @300: old inelig -> new elig) = 2 slots!
    assert asof["topk_slots_eligibility_changed_vs_last_fixed_scalar"] == 2
    print("[PASS] Test 11: Stage-1 retrieval diagnostics use exact as-of-query resolution replay with zero proxy fallback")


def test_12_conflicting_equal_timestamp_resolution_events_ambiguous_and_excluded() -> None:
    """
    Verify identical equal-timestamp ties (like Core bug 711095) are unambiguous, whereas
    conflicting equal-timestamp ties are marked 'ambiguous' regardless of JSON array order
    and excluded from exact claims in both C-1 30d/90d stats and Stage-1 Recall@K.
    """
    # A. Identical tied events (Core bug 711095 pattern) -> unambiguous FIXED after t=200
    st_id, w_id, s_id = vsia.parse_resolution_history([
        {"when": 100, "what": ""},
        {"when": 200, "what": "FIXED"},
        {"when": 200, "what": "FIXED"},
    ])
    assert st_id == "ok"
    assert vsia.classify_same_ts_resolution_events(w_id, s_id) == (True, False)
    assert vsia.evaluate_resolution_as_of_query(w_id, s_id, 200.0) == "not_fixed"
    assert vsia.evaluate_resolution_as_of_query(w_id, s_id, 250.0) == "fixed"

    # B. Conflicting tied events in BOTH JSON orderings -> order-invariant "ambiguous"
    for order in (
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 200, "what": ""}],
        [{"when": 100, "what": ""}, {"when": 200, "what": ""}, {"when": 200, "what": "FIXED"}],
    ):
        st_c, w_c, s_c = vsia.parse_resolution_history(order)
        assert st_c == "ok"
        assert vsia.classify_same_ts_resolution_events(w_c, s_c) == (False, True)
        assert vsia.evaluate_resolution_as_of_query(w_c, s_c, 150.0) == "not_fixed"
        assert vsia.evaluate_resolution_as_of_query(w_c, s_c, 200.0) == "not_fixed"
        assert vsia.evaluate_resolution_as_of_query(w_c, s_c, 250.0) == "ambiguous"
        assert vsia.is_fixed_as_of_query(w_c, s_c, 250.0) is False

    # C. Conflicting tie at t=200 superseded by a later unambiguous event at t=300
    st_sup, w_sup, s_sup = vsia.parse_resolution_history([
        {"when": 100, "what": ""},
        {"when": 200, "what": "FIXED"},
        {"when": 200, "what": ""},
        {"when": 300, "what": "FIXED"},
    ])
    assert st_sup == "ok"
    assert vsia.evaluate_resolution_as_of_query(w_sup, s_sup, 250.0) == "ambiguous"
    assert vsia.evaluate_resolution_as_of_query(w_sup, s_sup, 300.0) == "ambiguous"
    assert vsia.evaluate_resolution_as_of_query(w_sup, s_sup, 350.0) == "fixed"

    # D. End-to-end C-1 30d accounting excludes ambiguous pair and fails closed on conflicting tie
    with tempfile.TemporaryDirectory() as td:
        troot = Path(td)
        msr = troot / "msr"
        msr.mkdir()
        base_ts = 1_700_000_000.0
        q_ts = base_ts + 10 * 86400.0
        splits, reports_data, res_data, status_data, assign_data = {}, {}, {}, {}, {}

        for key, name in [("eclipse", "Eclipse IDE"), ("firefox", "Mozilla Firefox"), ("core", "Mozilla Core"), ("thunderbird", "Thunderbird")]:
            rel_csv = f"{key}.csv"
            rows, tr_bugs = [], []
            # b1: unambiguous FIXED (day 2)
            # b2: identical tie FIXED/FIXED (day 2) -> unambiguous FIXED
            # b3: conflicting tie FIXED/'' (day 2) on Firefox -> ambiguous at day 10 -> MUST be excluded!
            # b4: direct relabeling FIXED (day 2) -> WONTFIX (day 3) -> FIXED (day 12) -> unambiguously not_fixed at day 10!
            specs = [
                (1, base_ts + 1 * 86400.0, base_ts + 2 * 86400.0, [{"when": int(base_ts + 1 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}], [{"when": int(base_ts + 1 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"}]),
                (2, base_ts + 1.1 * 86400.0, base_ts + 2 * 86400.0, [{"when": int(base_ts + 1.1 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}], [{"when": int(base_ts + 1.1 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"}]),
                (3, base_ts + 1.2 * 86400.0, base_ts + 2 * 86400.0, [{"when": int(base_ts + 1.2 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}, {"when": int(base_ts + 2 * 86400), "what": ""}] if key == "firefox" else [{"when": int(base_ts + 1.2 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}], [{"when": int(base_ts + 1.2 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"}]),
                (4, base_ts + 1.3 * 86400.0, base_ts + 12 * 86400.0, [{"when": int(base_ts + 1.3 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}, {"when": int(base_ts + 3 * 86400), "what": "WONTFIX"}, {"when": int(base_ts + 12 * 86400), "what": "FIXED"}], [{"when": int(base_ts + 1.3 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"}]),
            ]
            for i, cr, cl, rh, sh in specs:
                bid = f"{key}_{i}"
                tr_bugs.append(Bug(id=bid, description="crash", severity="normal", module="UI", created_at=cr, closed_at=cl, fix_time_hours=10.0))
                rows.append({"Bug ID": bid, "Assignee": f"dev{i}@x"})
                if key != "eclipse":
                    reports_data[bid] = {"opening": int(cr)}
                    res_data[bid] = rh
                    status_data[bid] = sh
                    assign_data[bid] = [{"when": int(cr + 60), "what": f"dev{i}@x"}]
            te_bugs = [Bug(id=f"{key}_q", description="crash", severity="normal", module="UI", created_at=q_ts, closed_at=q_ts + 86400.0, fix_time_hours=10.0)]
            rows.append({"Bug ID": f"{key}_q", "Assignee": "dev1@x"})
            with open(troot / rel_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["Bug ID", "Assignee"])
                w.writeheader()
                w.writerows(rows)
            splits[key] = {"name": name, "csv": rel_csv, "all_bugs": tr_bugs + te_bugs, "train_bugs": tr_bugs, "test_bugs": te_bugs, "resolutions": {}, "train_devs": []}

        (msr / "reports.json").write_text(json.dumps({"reports": reports_data}), encoding="utf-8")
        (msr / "resolution.json").write_text(json.dumps({"resolution": res_data}), encoding="utf-8")
        (msr / "bug_status.json").write_text(json.dumps({"bug_status": status_data}), encoding="utf-8")
        (msr / "assigned_to.json").write_text(json.dumps({"assigned_to": assign_data}), encoding="utf-8")

        inv: dict = {}
        out = vsia.verify_c1_unclosed_temporal_leakage(troot, splits, {"required_checks_passed": True}, msr, True, False, inv, set())
        ff = out["msr2013_exact_fixed_and_assignee_leakage"]["datasets"]["Mozilla Firefox"]
        acct = ff["train_bugs_provenance_accounting"]
        assert acct["bugs_with_same_ts_identical_resolution_events_count"] == 1  # b2
        assert acct["bugs_with_same_ts_conflicting_resolution_events_count"] == 1  # b3
        assert acct["bugs_with_direct_non_fixed_relabeling_only_count"] == 1  # b4
        assert acct["bugs_with_explicit_reopening_clear_after_fixed_count"] == 1  # b3 (FIXED -> '')
        p30 = ff["test_prior_30d_not_fixed_as_of_query"]
        # b3 excluded as ambiguous; remaining 3 unambiguous: b1(fixed), b2(fixed), b4(not_fixed) -> 1/3
        assert p30["excluded_ambiguous_equal_ts_pairs"] == 1
        assert p30["denominator"] == 3 and p30["numerator"] == 1
        assert out["msr2013_exact_fixed_and_assignee_leakage"]["verified"] is False
        assert "firefox_zero_conflicting_same_ts_resolution_events" in out["msr2013_exact_fixed_and_assignee_leakage"]["failed_checks"]

    # E. Stage-1 retrieval excludes conflicting equal-timestamp bug and accounts for it as ambiguous
    tr_s1 = [
        Bug(id="t0", description="x", severity="normal", module="M", created_at=100.0, closed_at=150.0, fix_time_hours=1.0),
        Bug(id="t1", description="x", severity="normal", module="M", created_at=100.0, closed_at=150.0, fix_time_hours=1.0),
    ]
    te_s1 = [
        Bug(id="q0", description="x", severity="normal", module="M", created_at=300.0, closed_at=310.0, fix_time_hours=1.0),
        Bug(id="q1", description="x", severity="normal", module="M", created_at=300.0, closed_at=310.0, fix_time_hours=1.0),
    ]
    res_s1 = [
        vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 200, "what": "FIXED"}]),
        vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 200, "what": ""}]),
    ]
    sims_s1 = np.array([[0.99, 0.10], [0.10, 0.99]], dtype=np.float64)
    s1_out = vsia.evaluate_stage1_as_of_query_recall(
        sims=sims_s1, tr_bugs=tr_s1, te_bugs=te_s1,
        resolutions={"t0": 1, "t1": 2, "q0": 1, "q1": 2}, dev_set={1, 2},
        res_parsed=res_s1, last_fixed_scalar=np.array([200.0, 200.0]), assign_local=np.array([120.0, 120.0]), k=1,
    )
    asof_s1 = s1_out["exact_msr_as_of_query_fixed_basis"]
    assert asof_s1["recall_at_20_strict_as_of_query_fixed"]["numerator"] == 1  # q0 hits (identical tie), q1 excluded (conflicting tie)
    assert asof_s1["topk_slots_ambiguous_equal_ts"]["numerator"] == 1
    assert asof_s1["queries_with_ge1_ambiguous_equal_ts"]["numerator"] == 1
    assert asof_s1["topk_slots_not_fixed_as_of_query"]["numerator"] == 0
    print("[PASS] Test 12: Identical ties stay unambiguous; conflicting equal-ts ties are marked ambiguous and excluded")


def test_13_joint_status_and_resolution_all_seven_scenarios() -> None:
    """
    Verify joint (resolution.json + bug_status.json) as-of-query state reconstruction across all 7 required cases:
      1. FIXED + RESOLVED (and VERIFIED / CLOSED).
      2. FIXED followed by REOPENED without resolution clear (legacy Bugzilla 1.x pattern).
      3. REOPENED followed by RESOLVED (re-becomes eligible strictly after re-resolution).
      4. Resolution clear ('') without a status transition (bug_status stays RESOLVED -> ineligible).
      5. Status and resolution events with equal timestamps (atomic fix, atomic reopen, cross-stream open+FIXED, ''+RESOLVED).
      6. Conflicting simultaneous state transitions (within status OR within resolution, order-invariant 'ambiguous';
         plus same-class open-vs-open status ties unambiguously classified as 'open').
      7. Missing, incomplete, or malformed bug_status history explicitly rejected with zero proxy fallback.
    """
    # 1. FIXED + RESOLVED / VERIFIED / CLOSED
    _, rw1, rs1 = vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}])
    _, sw1, ss1 = vsia.parse_status_history([
        {"when": 100, "what": "NEW"},
        {"when": 200, "what": "RESOLVED"},
        {"when": 300, "what": "VERIFIED"},
        {"when": 400, "what": "CLOSED"},
    ])
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw1, rs1, sw1, ss1, 150.0) == "not_fixed"
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw1, rs1, sw1, ss1, 200.0) == "not_fixed"  # exact boundary!
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw1, rs1, sw1, ss1, 250.0) == "fixed"      # RESOLVED
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw1, rs1, sw1, ss1, 350.0) == "fixed"      # VERIFIED
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw1, rs1, sw1, ss1, 450.0) == "fixed"      # CLOSED

    # 2 & 3. Legacy Bugzilla 1.x: FIXED + RESOLVED -> REOPENED (NO resolution clear!) -> RESOLVED again
    _, rw2, rs2 = vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}])
    _, sw2, ss2 = vsia.parse_status_history([
        {"when": 100, "what": "NEW"},
        {"when": 200, "what": "RESOLVED"},
        {"when": 300, "what": "REOPENED"},
        {"when": 400, "what": "RESOLVED"},
    ])
    # Resolution-only wrongly treats [300, 400] as fixed; joint marks it ineligible during (300, 400] and eligible again > 400!
    assert vsia.evaluate_resolution_as_of_query(rw2, rs2, 350.0) == "fixed"
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw2, rs2, sw2, ss2, 250.0) == "fixed"
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw2, rs2, sw2, ss2, 300.0) == "fixed"      # REOPENED at 300 not yet observable
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw2, rs2, sw2, ss2, 350.0) == "not_fixed"  # REOPENED without clear!
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw2, rs2, sw2, ss2, 400.0) == "not_fixed"  # RESOLVED at 400 not yet observable
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw2, rs2, sw2, ss2, 401.0) == "fixed"      # Re-resolved -> eligible again!
    ivs2 = vsia.find_joint_vs_res_only_discrepant_intervals(rw2, rs2, sw2, ss2)
    assert len(ivs2) == 1 and ivs2[0] == (300.0, 400.0, "fixed", "not_fixed")

    # 4. Resolution clear ('') without a status transition (status stays RESOLVED -> must be ineligible!)
    _, rw4, rs4 = vsia.parse_resolution_history([
        {"when": 100, "what": ""},
        {"when": 200, "what": "FIXED"},
        {"when": 300, "what": ""},
    ])
    _, sw4, ss4 = vsia.parse_status_history([{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}])
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw4, rs4, sw4, ss4, 250.0) == "fixed"
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw4, rs4, sw4, ss4, 300.0) == "fixed"
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw4, rs4, sw4, ss4, 350.0) == "not_fixed"

    # 5. Status and resolution events with equal timestamps:
    # 5a. Normal atomic resolution (T=200: FIXED + RESOLVED) & atomic reopen (T=300: '' + REOPENED)
    _, rw5a, rs5a = vsia.parse_resolution_history([
        {"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 300, "what": ""},
    ])
    _, sw5a, ss5a = vsia.parse_status_history([
        {"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}, {"when": 300, "what": "REOPENED"},
    ])
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw5a, rs5a, sw5a, ss5a, 200.0) == "not_fixed"
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw5a, rs5a, sw5a, ss5a, 201.0) == "fixed"
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw5a, rs5a, sw5a, ss5a, 300.0) == "fixed"
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw5a, rs5a, sw5a, ss5a, 301.0) == "not_fixed"

    # 5b. Cross-stream same-timestamp open+FIXED (legacy Bugsplat migration, e.g., Core 1590/22596) -> not_fixed until closed!
    _, rw5b, rs5b = vsia.parse_resolution_history([{"when": 100, "what": "FIXED"}])
    _, sw5b, ss5b = vsia.parse_status_history([{"when": 100, "what": "ASSIGNED"}, {"when": 300, "what": "VERIFIED"}])
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw5b, rs5b, sw5b, ss5b, 200.0) == "not_fixed"
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw5b, rs5b, sw5b, ss5b, 350.0) == "fixed"

    # 5c. Cross-stream same-timestamp '' + RESOLVED (legacy migration, e.g., Core 5714) -> not_fixed!
    _, rw5c, rs5c = vsia.parse_resolution_history([{"when": 100, "what": ""}])
    _, sw5c, ss5c = vsia.parse_status_history([{"when": 100, "what": "RESOLVED"}])
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw5c, rs5c, sw5c, ss5c, 200.0) == "not_fixed"

    # 6. Conflicting simultaneous state transitions (NEVER infer order from JSON array order!)
    # 6a. Conflicting closed vs. open in bug_status.json (both orderings -> 'ambiguous')
    _, rw6, rs6 = vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}])
    for st_order in (
        [{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}, {"when": 200, "what": "REOPENED"}],
        [{"when": 100, "what": "NEW"}, {"when": 200, "what": "REOPENED"}, {"when": 200, "what": "RESOLVED"}],
    ):
        s_flag, sw6, ss6 = vsia.parse_status_history(st_order)
        assert s_flag == "ok"
        assert vsia.classify_same_ts_status_events(sw6, ss6) == (False, False, True)
        assert vsia.evaluate_status_as_of_query(sw6, ss6, 250.0) == "ambiguous"
        assert vsia.evaluate_joint_resolution_status_as_of_query(rw6, rs6, sw6, ss6, 250.0) == "ambiguous"
        assert vsia.is_joint_fixed_as_of_query(rw6, rs6, sw6, ss6, 250.0) is False

    # 6b. Conflicting resolution tie while bug_status is unambiguously RESOLVED (both orderings -> 'ambiguous')
    _, sw6b, ss6b = vsia.parse_status_history([{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}])
    for res_order in (
        [{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 200, "what": ""}],
        [{"when": 100, "what": ""}, {"when": 200, "what": ""}, {"when": 200, "what": "FIXED"}],
    ):
        _, rw6b, rs6b = vsia.parse_resolution_history(res_order)
        assert vsia.evaluate_joint_resolution_status_as_of_query(rw6b, rs6b, sw6b, ss6b, 250.0) == "ambiguous"

    # 6c. Same-class open-vs-open status tie (Firefox 607518 REOPENED/ASSIGNED & Core 589529 ASSIGNED/NEW pattern)
    s_flag_sc, sw_sc, ss_sc = vsia.parse_status_history([
        {"when": 100, "what": "NEW"},
        {"when": 200, "what": "REOPENED"},
        {"when": 200, "what": "ASSIGNED"},
        {"when": 300, "what": "RESOLVED"},
    ])
    assert s_flag_sc == "ok"
    assert vsia.classify_same_ts_status_events(sw_sc, ss_sc) == (False, True, False)
    assert vsia.evaluate_status_as_of_query(sw_sc, ss_sc, 250.0) == "open"
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw6, rs6, sw_sc, ss_sc, 250.0) == "not_fixed"
    assert vsia.evaluate_joint_resolution_status_as_of_query(rw6, rs6, sw_sc, ss_sc, 350.0) == "fixed"

    # 7. Missing, incomplete, or malformed bug_status history explicitly rejected
    assert vsia.parse_status_history(None)[0] == "missing"
    assert vsia.parse_status_history([])[0] == "missing"
    assert vsia.parse_status_history([{"when": None, "what": "RESOLVED"}])[0] == "incomplete"
    assert vsia.parse_status_history([{"when": 100}])[0] == "incomplete"
    assert vsia.parse_status_history([{"when": 100, "what": ""}])[0] == "incomplete"
    assert vsia.parse_status_history("not_a_list")[0] == "malformed"
    assert vsia.parse_status_history([{"when": 100, "what": "UNKNOWN_STATUS"}])[0] == "malformed"
    print("[PASS] Test 13: Joint (resolution + bug_status) replay passes all 7 required temporal scenarios")


def test_14_c1_and_stage1_joint_status_resolution_consistency() -> None:
    """
    End-to-end integration test confirming C-1 (30d/90d, historical training/feature impact,
    discrepancy inventory, and fail-closed gates) and Stage-1 Top-K diagnostics apply the
    exact same joint (resolution + bug_status) eligibility logic across all 7 scenarios.
    """
    with tempfile.TemporaryDirectory() as td:
        troot = Path(td)
        msr = troot / "msr"
        msr.mkdir()
        base_ts = 1_700_000_000.0
        q_ts = base_ts + 10 * 86400.0  # test query at day 10

        splits, reports_data, res_data, status_data, assign_data = {}, {}, {}, {}, {}

        for key, name in [("eclipse", "Eclipse IDE"), ("firefox", "Mozilla Firefox"), ("core", "Mozilla Core"), ("thunderbird", "Thunderbird")]:
            rel_csv = f"{key}.csv"
            rows, tr_bugs = [], []
            res_map = {}
            specs = [
                (1, 1.0, 2.0,
                 [{"when": int(base_ts + 1 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}],
                 [{"when": int(base_ts + 1 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"}]),
                (2, 1.1, 12.0,
                 [{"when": int(base_ts + 1.1 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}],
                 [{"when": int(base_ts + 1.1 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"},
                  {"when": int(base_ts + 4 * 86400), "what": "REOPENED"}, {"when": int(base_ts + 12 * 86400), "what": "RESOLVED"}]),
                (3, 1.2, 8.0,
                 [{"when": int(base_ts + 1.2 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}],
                 [{"when": int(base_ts + 1.2 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"},
                  {"when": int(base_ts + 4 * 86400), "what": "REOPENED"}, {"when": int(base_ts + 8 * 86400), "what": "RESOLVED"}]),
                (4, 1.3, 12.0,
                 [{"when": int(base_ts + 1.3 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"},
                  {"when": int(base_ts + 4 * 86400), "what": ""}, {"when": int(base_ts + 12 * 86400), "what": "FIXED"}],
                 [{"when": int(base_ts + 1.3 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"}]),
                (5, 1.4, 2.0,
                 [{"when": int(base_ts + 1.4 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}],
                 [{"when": int(base_ts + 1.4 * 86400), "what": "NEW"}, {"when": int(base_ts + 4 * 86400), "what": "RESOLVED"}, {"when": int(base_ts + 4 * 86400), "what": "REOPENED"}]
                 if key == "firefox" else [{"when": int(base_ts + 1.4 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"}]),
                (6, 1.5, 2.0,
                 [{"when": int(base_ts + 1.5 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}],
                 [] if key == "firefox" else [{"when": int(base_ts + 1.5 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"}]),
                (7, 1.6, 5.0,
                 [{"when": int(base_ts + 1.6 * 86400), "what": ""}, {"when": int(base_ts + 2 * 86400), "what": "FIXED"}],
                 [{"when": int(base_ts + 1.6 * 86400), "what": "NEW"}, {"when": int(base_ts + 2 * 86400), "what": "RESOLVED"},
                  {"when": int(base_ts + 5 * 86400), "what": "NEW"}]),
                (8, 6.0, 7.0,
                 [{"when": int(base_ts + 6 * 86400), "what": ""}, {"when": int(base_ts + 7 * 86400), "what": "FIXED"}],
                 [{"when": int(base_ts + 6 * 86400), "what": "NEW"}, {"when": int(base_ts + 7 * 86400), "what": "RESOLVED"}]),
            ]
            for i, d_cr, d_cl, rh, sh in specs:
                bid = f"{key}_{i}"
                cr = base_ts + d_cr * 86400.0
                cl = base_ts + d_cl * 86400.0
                tr_bugs.append(Bug(id=bid, description="crash", severity="normal", module="UI", created_at=cr, closed_at=cl, fix_time_hours=10.0))
                rows.append({"Bug ID": bid, "Assignee": f"dev{i}@x"})
                res_map[bid] = i
                if key != "eclipse":
                    reports_data[bid] = {"opening": int(cr)}
                    res_data[bid] = rh
                    status_data[bid] = sh
                    assign_data[bid] = [{"when": int(cr + 60), "what": f"dev{i}@x"}]
            te_bugs = [Bug(id=f"{key}_q", description="crash", severity="normal", module="UI", created_at=q_ts, closed_at=q_ts + 86400.0, fix_time_hours=10.0)]
            rows.append({"Bug ID": f"{key}_q", "Assignee": "dev1@x"})
            res_map[f"{key}_q"] = 1
            with open(troot / rel_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["Bug ID", "Assignee"])
                w.writeheader()
                w.writerows(rows)
            splits[key] = {"name": name, "csv": rel_csv, "all_bugs": tr_bugs + te_bugs, "train_bugs": tr_bugs, "test_bugs": te_bugs, "resolutions": res_map, "train_devs": []}

        (msr / "reports.json").write_text(json.dumps({"reports": reports_data}), encoding="utf-8")
        (msr / "resolution.json").write_text(json.dumps({"resolution": res_data}), encoding="utf-8")
        (msr / "bug_status.json").write_text(json.dumps({"bug_status": status_data}), encoding="utf-8")
        (msr / "assigned_to.json").write_text(json.dumps({"assigned_to": assign_data}), encoding="utf-8")

        inv: dict = {}
        out = vsia.verify_c1_unclosed_temporal_leakage(troot, splits, {"required_checks_passed": True}, msr, True, False, inv, set())
        ff = out["msr2013_exact_fixed_and_assignee_leakage"]["datasets"]["Mozilla Firefox"]
        acct = ff["train_bugs_provenance_accounting"]
        assert acct["valid_status_history_count"] == 7
        assert acct["status_history_missing_count"] == 1  # b6
        assert acct["bugs_with_same_ts_conflicting_status_events_count"] == 1  # b5
        assert acct["bugs_with_unclosed_final_status_count"] == 1  # b7

        disc = ff["joint_status_resolution_discrepancy_inventory"]
        assert disc["mutually_exclusive_partition"]["legacy_reopened_without_res_clear"] == 2  # b2, b3
        assert disc["mutually_exclusive_partition"]["unclosed_final_bug_status_log"] == 1  # b7
        assert disc["mutually_exclusive_partition"]["conflicting_equal_ts_ambiguous"] == 1  # b5

        hist_imp = ff["historical_training_and_feature_impact_joint_vs_res_only"]
        assert hist_imp["legacy_reopened_without_res_clear_only"]["affected_train_queries_count"] == 1  # b8
        assert hist_imp["legacy_reopened_without_res_clear_only"]["affected_train_query_prior_bug_pairs"] == 2  # (b8, b2), (b8, b3)
        assert hist_imp["unclosed_final_status_bugs_only"]["affected_train_queries_count"] == 1  # b8
        assert hist_imp["unclosed_final_status_bugs_only"]["test_200_all_prior_changed_pairs"] == 1  # (q, b7)

        p30 = ff["test_prior_30d_not_fixed_as_of_query"]
        assert p30["excluded_invalid_status_pairs"] == 1
        assert p30["excluded_ambiguous_equal_ts_pairs"] == 1
        assert p30["denominator"] == 6 and p30["numerator"] == 3
        cmp_ro = p30["comparison_vs_resolution_only"]
        assert cmp_ro["resolution_only_not_fixed_numerator"] == 1
        assert cmp_ro["pairs_res_only_eligible_to_joint_ineligible"] == 2  # b2, b7
        assert cmp_ro["pairs_res_only_ineligible_to_joint_eligible"] == 0

        assert out["msr2013_exact_fixed_and_assignee_leakage"]["verified"] is False
        assert "firefox_all_train_have_valid_status_history" in out["msr2013_exact_fixed_and_assignee_leakage"]["failed_checks"]
        assert "firefox_zero_conflicting_same_ts_status_events" in out["msr2013_exact_fixed_and_assignee_leakage"]["failed_checks"]

    # Stage-1 Top-1 retrieval using the EXACT SAME 7-scenario joint status+resolution logic:
    tr_s1 = [
        Bug(id=f"tr{i}", description="x", severity="normal", module="M", created_at=100.0, closed_at=150.0, fix_time_hours=1.0)
        for i in range(7)
    ]
    res_s1 = [
        vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}]),
        vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}]),
        vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}]),
        vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}, {"when": 250, "what": ""}]),
        vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}]),
        vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}]),
        vsia.parse_resolution_history([{"when": 100, "what": ""}, {"when": 200, "what": "FIXED"}]),
    ]
    st_s1 = [
        vsia.parse_status_history([{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}]),
        vsia.parse_status_history([{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}, {"when": 250, "what": "REOPENED"}]),
        vsia.parse_status_history([{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}, {"when": 250, "what": "REOPENED"}, {"when": 350, "what": "RESOLVED"}]),
        vsia.parse_status_history([{"when": 100, "what": "NEW"}, {"when": 200, "what": "RESOLVED"}]),
        vsia.parse_status_history([{"when": 100, "what": "NEW"}, {"when": 250, "what": "RESOLVED"}, {"when": 250, "what": "REOPENED"}]),
        vsia.parse_status_history([]),
        vsia.parse_status_history([{"when": None, "what": "RESOLVED"}]),
    ]
    q_specs = [
        ("q0", 300.0, 1, 0),
        ("q1", 300.0, 2, 1),
        ("q2", 300.0, 3, 2),
        ("q3", 400.0, 3, 2),
        ("q4", 300.0, 4, 3),
        ("q5", 300.0, 5, 4),
        ("q6", 300.0, 6, 5),
        ("q7", 300.0, 7, 6),
    ]
    te_s1 = [Bug(id=qid, description="x", severity="normal", module="M", created_at=qts, closed_at=qts + 10.0, fix_time_hours=1.0) for qid, qts, _, _ in q_specs]
    res_s1_map = {f"tr{i}": i + 1 for i in range(7)}
    for qid, _, actual_dev, _ in q_specs:
        res_s1_map[qid] = actual_dev
    sims_s1 = np.full((len(q_specs), 7), 0.1, dtype=np.float64)
    for r_i, (_, _, _, t_idx) in enumerate(q_specs):
        sims_s1[r_i, t_idx] = 0.99

    s1_out = vsia.evaluate_stage1_as_of_query_recall(
        sims=sims_s1, tr_bugs=tr_s1, te_bugs=te_s1,
        resolutions=res_s1_map, dev_set=set(range(1, 8)),
        res_parsed=res_s1, status_parsed=st_s1,
        last_fixed_scalar=np.array([200.0] * 7), assign_local=np.array([120.0] * 7), k=1,
    )
    asof = s1_out["exact_msr_as_of_query_fixed_basis"]
    assert asof["eligibility_mode"] == "joint_resolution_and_bug_status"
    assert asof["excluded_invalid_status_train_bugs"] == 2
    assert asof["excluded_invalid_joint_train_bugs"] == 2
    assert asof["recall_at_20_strict_as_of_query_fixed"]["numerator"] == 2
    assert asof["recall_at_20_resolution_only_as_of_query"]["numerator"] == 7
    assert asof["topk_slots_ambiguous_equal_ts"]["numerator"] == 1
    assert asof["topk_slots_not_fixed_as_of_query"]["numerator"] == 5
    assert asof["topk_slots_eligibility_changed_vs_resolution_only"] == 5
    print("[PASS] Test 14: C-1 and Stage-1 diagnostics enforce identical joint status+resolution eligibility across all 7 cases")


def main() -> int:
    tests = [
        test_1_missing_required_file_fails_closed,
        test_2_modified_source_lines_fail_closed,
        test_3_tampered_hash_table_and_quantitative_condition_fail_closed,
        test_4_explicit_missing_msr_dir_fails_closed,
        test_5_m6_causes_data_leakage_is_derived_not_hardcoded,
        test_6_c1_no_silent_fixed_fallback_and_csv_assignee_check,
        test_7_c2_separates_first_to_final_vs_post_opening_and_gates_assignee,
        test_8_privacy_path_detection,
        test_9_as_of_query_resolution_state_all_six_scenarios,
        test_10_c1_reopening_and_malformed_integration,
        test_11_stage1_retrieval_uses_same_as_of_query_resolution_logic,
        test_12_conflicting_equal_timestamp_resolution_events_ambiguous_and_excluded,
        test_13_joint_status_and_resolution_all_seven_scenarios,
        test_14_c1_and_stage1_joint_status_resolution_consistency,
    ]
    print("=== FAIL-CLOSED SCIENTIFIC INTEGRITY VERIFIER REGRESSION SUITE ===")
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} FAIL-CLOSED REGRESSION TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
