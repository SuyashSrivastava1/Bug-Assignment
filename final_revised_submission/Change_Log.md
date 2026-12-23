# Change Log (Access-2026-58588 Final Strict Revision)

| File | Reason for Change |
| :--- | :--- |
| `src/models/assigner.py` | Enforced strict `closed_at < query_ts` temporal boundary (`side="right"` -> `side="left"`) in `_get_temporal_stats()`. |
| `src/models/alkhazi_ltr.py` | Enforced strict `closed_at < query_ts` temporal boundary (`side="right"` -> `side="left"`) in `_extract_features_for_bug()`. |
| `test_model.py` | Added unit regression test verifying `closed_at == query_ts` is strictly excluded from `fix_time`. |
| `scripts/run_all_experiments.py` | Added validation-split `smoothing_validation_sweep` and `exact_match_validation_sweep` and explicitly separated `posthoc_test_diagnostics` from `validation_only_sweeps`. |
| `results/canonical_results.json` | Re-executed and merged fresh Eclipse IDE canonical suite under strict `side="left"` temporal isolation (40/40 assertions PASS); Firefox, Core, and Thunderbird verified bit-for-bit unchanged. |
| `tables/*.tex`, `figures/*.pdf`, `final_resubmission/tables/*.tex`, `final_resubmission/figures/*.pdf` | Programmatically regenerated all 11 LaTeX tables and 5 PDF figures via `scripts/generate_latex_artifacts.py` from updated `results/canonical_results.json`. |
| `website/static/index.html` | Removed obsolete "on leave / >95% workload" filter card and stale Eclipse `26.00% / 74.85% / 0.4437 / 209 devs` numbers; updated to canonical audited metrics. |
| `scripts/run_hyperparameter_sensitivity.py` | Added deprecation/scope docstring noting `scripts/run_all_experiments.py` is canonical and `WorkloadCap` is a non-binding historical diagnostic. |
| `README.md` | Synchronized strict-boundary Eclipse single-split Top-1 (`23.50%`), MRR (`0.3339`), Stage-2 conditional (`47.96% / 0.6815`), and `K=20` CPU latency (`56.04 ms`). |
| `scripts/verify_consistency.py` | Upgraded to run full canonical-JSON vs. `tables/*.tex` / `figures/*.pdf` / website parity in standalone clones, emit explicit `[SKIP]` for unavailable PDF/DOCX artifacts, check `No 'Section V-A2'` and `No '48.5%'`, and output Markdown reports via `--report-path`. |
| `final_resubmission/main.tex` & `final_resubmission/Highlighted_Manuscript.tex` | Synchronized all strict-boundary Eclipse single-split, TreeSHAP, prototype sensitivity, and latency metrics; labeled smoothing/exact-match checks in Section V-E as post-hoc descriptive diagnostics. |
| `final_resubmission/Response_to_Reviewers.tex`, `.docx`, `.pdf` | Updated `verify_consistency.py` scope accurately; clarified Table 11 validation (`22.00% / 0.3617`) vs. test (`23.50% / 0.3339`) in R1 C1; removed undocumented historical `48.5%` Popularity figure in R1 C3; corrected `40.1%` -> `40.15%` and `Section V-A2` -> `Section V-A, item 2, Audited Human Concentration Effects`; added live `doi.org` Handle API verification (`48/48 OK`); synchronized all strict-boundary Eclipse numbers; moderated opening tone. |
| `final_revised_submission/*` & `IEEE_Final_Resubmission_58588.zip` | Assembled all 9 deliverables (4 submission files + 5 audit/evidence reports) and refreshed the submission archive. Note: No `git commit` or `git push` performed per Rule 11. |
