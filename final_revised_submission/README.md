# Submission files and audit reports (Access-2026-58588)

## Current

| Content | File |
| --- | --- |
| Results | `../results/canonical_results.json` |
| Claims and where they appear in the paper | `Claim_to_Manuscript_Evidence_Map.md` |
| Manuscript | `Main_Manuscript.pdf`, `Highlighted_Manuscript.pdf` |
| DOIs of the cited references | `DOI_Registry_Audit.md`, `DOI_Registry_Audit.csv` |
| Table and figure reproduction evidence | `repro_evidence_c1_c2/` |

If a report below disagrees with `results/canonical_results.json`, the results file is correct.

## Historical records

All other audit reports in this folder are kept as records of earlier checks. Several are read by the verification scripts, so they are not edited, moved or deleted.

**Written before the leakage correction (C-1/C-2).** These may show results that no longer apply:

- `Automated_Verification_Report.md`
- `Change_Log.md`
- `Full_Computational_Reproduction_Report.md`
- `Numerical_Audit_Report.md`
- `Public_Clone_Verification_Report.md`
- `Reproducibility_Audit_Report.md`
- `Scientific_Integrity_Audit_Report.md`
- `Scientific_Integrity_Audit_Validation_Report.md`, `scientific_integrity_audit_validation.json`, `scientific_integrity_audit_validation_public.json`
- `Technical_Audit_Report.md`
- `Temporal_Isolation_Audit.md`
- `proposed_eclipse_updates/`
- `repro_evidence_0af7aba/`

**Written during the leakage correction.** The `C1_C2_*.md` reports and `c1_c2_full_rerun.log.gz` describe the first corrected run. Bootstrap p-values were later changed from `b/n` to `(b+1)/(n+1)`, and the manuscript was edited afterwards, so their p-values, checksums and page counts can differ from the current files. `C1_C2_ORIGINAL_VS_CORRECTED_RESULTS.md` lists the results before and after the correction side by side.
