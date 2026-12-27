# C-1 and C-2 Test Suite Repair Report

**Manuscript ID:** Access-2026-58588  
**Generated (UTC):** `2026-12-27 10:40:28 UTC`  

## 1. Summary of Repaired Suites (Zero Failures, Zero Weakening)

| Suite | Command | Passed | Failed | Skipped | Status |
| :--- | :--- | ---: | ---: | ---: | :---: |
| 1. C-1/C-2 Adversarial Suite | `python scripts/test_c1_c2_temporal_integrity.py` | **51** | 0 | 0 | PASS |
| 2. Unit & Provenance Suite | `python test_model.py --unit-only` | **160** | 0 | 1 | PASS |
| 3. Fail-Closed Audit Verifier Suite | `python scripts/test_verify_scientific_integrity_audit.py` | **14** | 0 | 0 | PASS |
| 4. Repro Evidence Parity Script | `python scripts/verify_repro_evidence.py` | **4** | 0 | 0 | PASS |
| 5. Config D Validation Suite | `python experiments/temporal_eligibility_counterfactual/test_config_d_temporal_validation.py` | **7** | 0 | 0 | PASS |

*(The 1 `SKIP` in Suite 2 is the expected `Accuracy evaluation (--unit-only flag set)` skip.)*

---

## 2. Root-Cause Diagnosis & Non-Weakening Repair Details

### 2.1 `test_model.py --unit-only` Section 11 (`EvidencePDF`)
- **Original Purpose:** Verify that `scripts/verify_repro_evidence.py` (`verify_pdf_parity()`) validates tracked `figures/*.pdf` against freshly reproduced figures (raw SHA-256, `CreationDate`-stripped binary equality, page count, extracted-text SHA-256, `pdfplumber` vector geometry, and metadata keys) and rejects any single-field tampering.
- **Why It Failed:** `final_revised_submission/repro_evidence_0af7aba/pdf_latex_parity.json` is frozen against the pre-C-1/C-2 `0af7aba` figures, whereas live `figures/*.pdf` were regenerated under C-1/C-2.
- **Repair:** Preserved `final_revised_submission/repro_evidence_0af7aba/` **100% untouched** for historical provenance. Generated `final_revised_submission/repro_evidence_c1_c2/pdf_latex_parity.json` from `results/canonical_results.json` and `figures/*.pdf`, updated `scripts/verify_repro_evidence.py` to default `verify_pdf_parity()` to `repro_evidence_c1_c2/pdf_latex_parity.json` when present, and strengthened `test_model.py` Section 11 to assert the **exact expected field-specific `AssertionError` substring** on every negative tampering mutation.

### 2.2 `scripts/test_verify_scientific_integrity_audit.py` (Test 3)
- **Original Purpose:** Verify that `scripts/verify_scientific_integrity_audit.py` fails closed with nonzero exit status when a tracked LaTeX table (`tables/tab_main_results.tex`), dataset fingerprint, or M-4 count is tampered.
- **Why It Failed:** Line 195 attempted `.replace("23.50", "99.99", 1)` targeting the pre-C-1/C-2 Eclipse LTR Top-1 value `23.50`, which became a no-op after C-1/C-2 updated Eclipse LTR Top-1 to `22.00`.
- **Repair:** Updated Test 3's tamper target to `"22.00" -> "99.99"` and added `assert mutated_tex != orig_tex` so a no-op mutation can never silently pass.
