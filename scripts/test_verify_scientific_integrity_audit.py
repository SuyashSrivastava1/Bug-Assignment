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
  8. C-1 exact FIXED handling never silently substitutes CSV Changed for missing FIXED events and rejects mismatched CSV assignees.
  9. C-2 separates first-to-final value differences from verified post-opening mutations (last_when > opening),
     reports missing/incomplete histories, and gates at/after-assignment counts strictly on CSV-verified Assignee matches.
 10. Privacy path redaction detects local Windows/POSIX paths and public-mode output contains zero local paths.

Usage:
    python scripts/test_verify_scientific_integrity_audit.py
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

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
        t_p.write_text(t_p.read_text(encoding="utf-8").replace("23.50", "99.99", 1), encoding="utf-8")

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
                    # On Firefox bug 11: omit FIXED event completely! On bug 12: mismatch Assignee!
                    if key == "firefox" and i == 11:
                        res_data[bid] = [{"when": int(cr + 100), "what": "DUPLICATE"}]
                    else:
                        res_data[bid] = [{"when": int(cl), "what": "FIXED"}]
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
        (msr / "assigned_to.json").write_text(json.dumps({"assigned_to": assign_data}), encoding="utf-8")

        inv: dict = {}
        out = vsia.verify_c1_unclosed_temporal_leakage(
            troot, splits, {"required_checks_passed": True}, msr, True, False, inv, set()
        )
        ff = out["msr2013_exact_fixed_and_assignee_leakage"]["datasets"]["Mozilla Firefox"]
        acct = ff["train_bugs_provenance_accounting"]
        assert acct["exact_fixed_found_count"] == 11
        assert acct["exact_fixed_missing_count"] == 1
        assert acct["silent_csv_changed_fallback_count"] == 0
        assert acct["assignee_matched_csv_count"] == 11
        assert acct["assignee_mismatched_csv_count"] == 1
        assert acct["assignee_fallback_count"] == 0
        # Missing FIXED bug (11) must be excluded from exact FIXED denominator (2 test queries x 1 bug = 2 excluded pairs)
        assert ff["test_prior_30d_not_yet_fixed"]["excluded_missing_fixed_pairs"] == 2
        assert ff["test_prior_30d_not_yet_fixed"]["denominator"] == 22
        # Mismatched assignee bug (12) must be excluded from exact assignee denominator (2 excluded pairs)
        assert ff["test_prior_30d_final_assignee_in_future"]["excluded_unmatched_assignee_pairs"] == 2
        assert ff["test_prior_30d_final_assignee_in_future"]["denominator"] == 22
        # And the MSR gate must fail closed on missing FIXED / mismatched assignee!
        assert out["msr2013_exact_fixed_and_assignee_leakage"]["verified"] is False
        assert out["required_checks_passed"] is False
        assert "firefox_all_train_have_exact_fixed" in out["msr2013_exact_fixed_and_assignee_leakage"]["failed_checks"]
        assert "firefox_all_train_assignees_match_csv" in out["msr2013_exact_fixed_and_assignee_leakage"]["failed_checks"]
    print("[PASS] Test 6: C-1 never substitutes CSV Changed for missing FIXED events and flags assignee mismatches")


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
    ]
    print("=== FAIL-CLOSED SCIENTIFIC INTEGRITY VERIFIER REGRESSION SUITE ===")
    for fn in tests:
        fn()
    print(f"\nALL {len(tests)}/{len(tests)} FAIL-CLOSED REGRESSION TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
