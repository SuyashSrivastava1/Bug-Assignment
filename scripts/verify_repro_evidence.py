"""
scripts/verify_repro_evidence.py

Independently verifies the committed reproducibility evidence bundle in
final_revised_submission/repro_evidence_0af7aba/:
  1. Exact SHA-256 checksums for all 8 files listed in SHA256SUMS.txt.
  2. Mathematical self-consistency of json_comparison_report.json (20,495 entries,
     exact classification counts, and 8 + 8 + 37 = 53 numeric diff accounting).
  3. Auditable PDF parity in pdf_latex_parity.json against both official tracked
     figures/*.pdf and bundled reproduced_figures/*.pdf (raw SHA-256, CreationDate-
     stripped equality, page counts, extracted-text SHA-256, and vector geometry).
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pdfplumber

ROOT = Path(__file__).resolve().parent.parent
EVIDENCE_DIR = ROOT / "final_revised_submission" / "repro_evidence_0af7aba"
C1_C2_EVIDENCE_DIR = ROOT / "final_revised_submission" / "repro_evidence_c1_c2"
EXPECTED_MANIFEST_FILES = [
    "dataset_fingerprint_manifest.json",
    "environment_manifest.json",
    "full_repro_0af7aba.log.gz",
    "historical_eclipse_meta.json",
    "json_comparison_report.json",
    "pdf_latex_parity.json",
    "reproduced_canonical_results.json",
    "reproduced_eclipse_meta.json",
]
CREATION_DATE_RE = re.compile(rb"/CreationDate\s*\([^)]*\)")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_sha256_manifest() -> None:
    sums_path = EVIDENCE_DIR / "SHA256SUMS.txt"
    if not sums_path.exists():
        raise AssertionError(f"Missing manifest: {sums_path}")
    lines = [l for l in sums_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    seen_files: list[str] = []
    for line in lines:
        parts = line.split("  ", 1)
        if len(parts) != 2:
            raise AssertionError(f"Malformed SHA256SUMS.txt line: {line!r}")
        expected_hex, fname = parts
        seen_files.append(fname)
        fpath = EVIDENCE_DIR / fname
        if not fpath.exists():
            raise AssertionError(f"Manifest entry missing on disk: {fpath}")
        actual_hex = sha256_bytes(fpath.read_bytes())
        if actual_hex != expected_hex:
            raise AssertionError(
                f"SHA-256 mismatch for {fname}: expected {expected_hex}, got {actual_hex}"
            )
    if sorted(seen_files) != sorted(EXPECTED_MANIFEST_FILES):
        raise AssertionError(
            f"SHA256SUMS.txt file list mismatch: got {sorted(seen_files)}, expected {sorted(EXPECTED_MANIFEST_FILES)}"
        )
    print(f"[PASS] SHA256SUMS.txt verified ({len(seen_files)}/8 evidence files exact match)")


def verify_json_comparison() -> None:
    cmp_path = EVIDENCE_DIR / "json_comparison_report.json"
    data = json.loads(cmp_path.read_text(encoding="utf-8"))
    all_cmp = data["all_comparisons"]
    sc = data["summary_counts"]
    counts = Counter(r["classification"] for r in all_cmp)

    assert len(all_cmp) == 20495, f"Expected 20495 entries, got {len(all_cmp)}"
    assert sc["total_comparisons_recorded"] == 20495
    assert sc["by_classification"] == dict(sorted(counts.items()))
    assert counts["deterministic_exact_match"] == 19100
    assert counts["deterministic_numeric_diff"] == 53
    assert counts["schema_or_key_order_diff"] == 20
    assert counts["schema_key_addition"] == 8
    assert counts["schema_key_omission"] == 1
    assert counts["timestamp_or_hardware_metadata"] == 1
    assert counts["environment_latency_diff"] == 1266
    assert counts["environment_latency_exact"] == 46
    assert sc["deterministic_data_leaves_compared"] == 19173
    assert sc["structural_schema_comparisons"] == 9
    assert sc["environment_and_timestamp_leaves_total"] == 1313
    assert sc["numeric_diff_accounting_total"] == 53
    assert sc["numeric_diff_accounting_by_section"] == {
        "datasets.Eclipse IDE.single_split_test": 8,
        "datasets.Eclipse IDE.single_split_conditional_stage2": 8,
        "datasets.Eclipse IDE.single_split_significance": 37,
    }
    assert all(sc["reconciliation_identities"].values())
    print("[PASS] json_comparison_report.json reconciled (20,495 entries; 8 + 8 + 37 = 53 numeric diffs)")


def verify_pdf_parity(
    parity_path: Path | None = None,
    root: Path | None = None,
) -> None:
    if parity_path is not None:
        parity_file = parity_path
    elif (C1_C2_EVIDENCE_DIR / "pdf_latex_parity.json").exists():
        parity_file = C1_C2_EVIDENCE_DIR / "pdf_latex_parity.json"
    else:
        parity_file = EVIDENCE_DIR / "pdf_latex_parity.json"
    repo_root = root if root is not None else ROOT
    par = json.loads(parity_file.read_text(encoding="utf-8"))
    pdfs = par["figures_pdf"]
    assert len(pdfs) == 5, f"Expected 5 PDF entries, got {len(pdfs)}"

    for entry in pdfs:
        tracked_p = repo_root / entry["file"]
        repro_p = repo_root / entry["reproduced_file"]
        assert tracked_p.exists(), f"Missing tracked PDF: {tracked_p}"
        assert repro_p.exists(), f"Missing bundled reproduced PDF: {repro_p}"

        t_raw = tracked_p.read_bytes()
        r_raw = repro_p.read_bytes()

        # Independent raw hash, binary equality, and file-size checks against JSON
        t_sha = sha256_bytes(t_raw)
        r_sha = sha256_bytes(r_raw)
        actual_sha_eq = (t_sha == r_sha)
        actual_bin_eq = (t_raw == r_raw)
        t_bytes = len(t_raw)
        r_bytes = len(r_raw)
        actual_size_eq = (t_bytes == r_bytes)

        assert t_sha == entry["tracked_sha256"], f"Tracked SHA mismatch for {entry['file']}"
        assert r_sha == entry["reproduced_sha256"], f"Reproduced SHA mismatch for {entry['reproduced_file']}"
        assert actual_sha_eq == entry["sha256_exact_match"], (
            f"sha256_exact_match mismatch for {entry['file']}: computed {actual_sha_eq}, JSON {entry['sha256_exact_match']}"
        )
        assert actual_sha_eq is False, f"Expected differing raw SHA-256 for {entry['file']}"
        assert actual_bin_eq == entry["binary_exact_match"], (
            f"binary_exact_match mismatch for {entry['file']}: computed {actual_bin_eq}, JSON {entry['binary_exact_match']}"
        )
        assert actual_bin_eq is False, f"Expected differing raw binary bytes for {entry['file']}"
        assert t_bytes == entry["tracked_bytes"], (
            f"tracked_bytes mismatch for {entry['file']}: computed {t_bytes}, JSON {entry['tracked_bytes']}"
        )
        assert r_bytes == entry["reproduced_bytes"], (
            f"reproduced_bytes mismatch for {entry['reproduced_file']}: computed {r_bytes}, JSON {entry['reproduced_bytes']}"
        )
        assert actual_size_eq == entry["byte_size_match"], (
            f"byte_size_match mismatch for {entry['file']}: computed {actual_size_eq}, JSON {entry['byte_size_match']}"
        )

        # Direct normalized-byte equality AND SHA-256 equality after CreationDate normalization
        t_strip = CREATION_DATE_RE.sub(b"/CreationDate (NORMALIZED)", t_raw)
        r_strip = CREATION_DATE_RE.sub(b"/CreationDate (NORMALIZED)", r_raw)
        norm_bytes_eq = (t_strip == r_strip)
        norm_sha_eq = (sha256_bytes(t_strip) == sha256_bytes(r_strip))
        assert norm_bytes_eq is True, f"Normalized PDF bytes differ beyond /CreationDate for {entry['file']}"
        assert norm_sha_eq is True, f"Normalized PDF SHA-256 differs beyond /CreationDate for {entry['file']}"
        assert entry["binary_exact_match_after_stripping_creation_date"] == norm_bytes_eq

        with pdfplumber.open(tracked_p) as pt, pdfplumber.open(repro_p) as pr:
            t_pages = len(pt.pages)
            r_pages = len(pr.pages)
            assert t_pages == entry["tracked_page_count"], f"Tracked page count mismatch for {entry['file']}"
            assert r_pages == entry["reproduced_page_count"], f"Reproduced page count mismatch for {entry['reproduced_file']}"
            assert t_pages == r_pages, f"Page count mismatch between tracked and reproduced for {entry['file']}"
            assert entry["page_count_match"] is True

            t_txt = "\n---PAGE---\n".join(pg.extract_text() or "" for pg in pt.pages)
            r_txt = "\n---PAGE---\n".join(pg.extract_text() or "" for pg in pr.pages)
            t_txt_sha = sha256_bytes(t_txt.encode("utf-8"))
            r_txt_sha = sha256_bytes(r_txt.encode("utf-8"))
            assert t_txt_sha == entry["tracked_extracted_text_sha256"], f"Tracked text SHA mismatch for {entry['file']}"
            assert r_txt_sha == entry["reproduced_extracted_text_sha256"], f"Reproduced text SHA mismatch for {entry['reproduced_file']}"
            assert t_txt_sha == r_txt_sha, f"Extracted text mismatch between tracked and reproduced for {entry['file']}"
            assert entry["extracted_text_exact_match"] is True

            t_geom = {
                "rects": sum(len(pg.rects) for pg in pt.pages),
                "lines": sum(len(pg.lines) for pg in pt.pages),
                "curves": sum(len(pg.curves) for pg in pt.pages),
            }
            t_geom["total"] = t_geom["rects"] + t_geom["lines"] + t_geom["curves"]
            r_geom = {
                "rects": sum(len(pg.rects) for pg in pr.pages),
                "lines": sum(len(pg.lines) for pg in pr.pages),
                "curves": sum(len(pg.curves) for pg in pr.pages),
            }
            r_geom["total"] = r_geom["rects"] + r_geom["lines"] + r_geom["curves"]
            assert t_geom == entry["tracked_vector_geometry"], (
                f"Tracked vector geometry mismatch for {entry['file']}: {t_geom} != {entry['tracked_vector_geometry']}"
            )
            assert r_geom == entry["reproduced_vector_geometry"], (
                f"Reproduced vector geometry mismatch for {entry['reproduced_file']}: {r_geom} != {entry['reproduced_vector_geometry']}"
            )
            assert t_geom == r_geom, f"Vector geometry mismatch between tracked and reproduced for {entry['file']}"
            assert entry["vector_geometry_exact_match"] is True

            t_meta = {str(k): str(v) for k, v in (pt.metadata or {}).items()}
            r_meta = {str(k): str(v) for k, v in (pr.metadata or {}).items()}
            all_meta_keys = sorted(set(t_meta.keys()) | set(r_meta.keys()))
            diff_meta_keys = [k for k in all_meta_keys if t_meta.get(k) != r_meta.get(k)]
            assert diff_meta_keys == ["CreationDate"], (
                f"Unexpected differing PDF metadata keys for {entry['file']}: {diff_meta_keys}"
            )
            assert entry["differing_pdf_metadata_keys"] == ["CreationDate"]

    print("[PASS] pdf_latex_parity.json verified against all 5 tracked & 5 reproduced PDFs (raw hashes, binary/size flags, CreationDate-stripped bytes, text, pages, vector geometry & metadata)")


def main() -> int:
    verify_sha256_manifest()
    verify_json_comparison()
    verify_pdf_parity()
    print("[PASS] All reproduction evidence checks succeeded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
