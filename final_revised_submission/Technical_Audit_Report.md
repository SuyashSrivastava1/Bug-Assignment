# Technical Audit Report (Access-2026-58588)

## 1. Temporal Isolation Boundary Investigation (`src/models/assigner.py`, `src/models/alkhazi_ltr.py`)

- **Finding**: `_get_temporal_stats()` in `src/models/assigner.py` (line 412) and `_extract_features_for_bug()` in `src/models/alkhazi_ltr.py` (line 202) used `np.searchsorted(closed_ts, query_ts, side="right")`, which included records with `closed_at == query_ts`, whereas all other temporal lookups (`idx_arr`, `_dev_created_arr`, `_dev_first_comp_idx_sorted`, `_dev_comp_idx_arr`, `_dev_prod_idx_arr`, `c30`, `c90`) already used `side="left"` (strict `<`).
- **Empirical Quantification Across All 4 Datasets**:
  - **Validation & Test splits (all 4 repos)**: **0** equal-timestamp (`closed_at == query_ts`) queries.
  - **Mozilla Firefox & Thunderbird (train)**: **0** equal-timestamp queries.
  - **Mozilla Core (train)**: 7 equal-timestamp pairs total, of which **2** candidate rows (out of 348,289 training rows) appeared in Stage-1 Top-20. Retraining Mozilla Core with `side="left"` yielded **bit-for-bit identical** test metrics (`28.00% Top-1 / 43.00% Top-3 / 48.50% Top-5 / 0.3630 MRR`).
  - **Eclipse IDE (train)**: 5 equal-timestamp pairs total, of which **3** candidate rows (out of 59,060 training rows) appeared in Stage-1 Top-20. Retraining Eclipse IDE with `side="left"` shifted Eclipse single-split test slightly (`24.00% -> 23.50% Top-1`, `41.50% -> 42.50% Top-3`, `46.00% -> 46.50% Top-5`, `0.3362 -> 0.3339 MRR`), while 5-fold CV, ablation, and validation-split metrics remained **bit-for-bit identical**.
- **Correction & Regeneration**:
  - Changed `side="right"` -> `side="left"` in both `src/models/assigner.py` and `src/models/alkhazi_ltr.py`.
  - Added a dedicated unit regression test in `test_model.py` asserting that `closed_at == query_ts` is excluded from `fix_time` (verified **PASS**).
  - Re-ran the full canonical suite for Eclipse IDE (`scripts/run_all_experiments.py --datasets eclipse`), merged the fresh results into `results/canonical_results.json` (40/40 assertions PASS), regenerated all 11 LaTeX tables and 5 PDF figures via `scripts/generate_latex_artifacts.py`, and synchronized every affected number across `main.tex`, `Highlighted_Manuscript.tex`, `Response_to_Reviewers.docx/.pdf`, `README.md`, and `website/static/index.html`.

## 2. Sensitivity-Analysis Split Isolation (`scripts/run_all_experiments.py`)

- **Table 11 Panels A & B (`K` sweep and `alpha` sweep)**: Computed strictly on the **200-bug temporal validation split** (`k_validation_sweep`, `alpha_validation_sweep`; zero test-set tuning).
- **Smoothing (`0.00–0.20`) & Exact-Match Multiplier (`1.00–1.20`)**: Previously computed only on `test_bugs`. Added `smoothing_validation_sweep` and `exact_match_validation_sweep` strictly on `val_bugs` in `scripts/run_all_experiments.py`, explicitly separated `posthoc_test_diagnostics` from `validation_only_sweeps` in `hyper_section`, and updated Section V-E of `main.tex` to label the prose smoothing/exact-match summary explicitly as a **post-hoc descriptive diagnostic** (not used for model selection; LTR is invariant to both WSM-only parameters).
- **Workload Cutoff (`0.80–1.00`)**: Documented explicitly as a non-binding diagnostic (`WL_d = 0`, `0.00%` filter activation) omitted from Table 11.

## 3. Obsolete Availability/Workload & Legacy Benchmark Cleanup

- Audited the entire repository for `on leave`, `95%` workload, `180-day` commit inactivity, and stale Eclipse metrics.
- Cleaned `website/static/index.html` (replaced obsolete "Hard Filtering: on leave or >95% workload" card and stale `26.00% / 74.85% / 0.4437 / 10,000 bugs / 209 devs` metrics with the audited canonical pipeline and Eclipse/Thunderbird metrics).
- Annotated legacy standalone script `scripts/run_hyperparameter_sensitivity.py` to clarify it is superseded by `scripts/run_all_experiments.py` and that `WorkloadCap` is a non-binding historical diagnostic.

## 4. Consistency Verification System (`scripts/verify_consistency.py`)

- Upgraded `scripts/verify_consistency.py` so that:
  1. In **any public clone** (without `final_resubmission/`), it always performs full canonical-JSON vs. generated LaTeX table (`tables/*.tex`) and figure (`figures/*.pdf`) parity checks across all 4 repositories, plus website legacy checks, and emits explicit `[SKIP]` entries (never false `[PASS]`) for unavailable PDF/DOCX artifacts.
  2. In the **full submission workspace** (with `final_resubmission/`), it verifies `main.tex`, `references.bib`, `main.bbl`, `Main_Manuscript.pdf`, `Highlighted_Manuscript.pdf`, `Response_to_Reviewers.docx`, and `Response_to_Reviewers.pdf`, including the automated decimal-parity gate, `main.log` prose `Overfull \hbox > 5pt` gate, balanced-parentheses gate, and `pdfminer` bounding-box overflow gate.
  3. Supports `--report-path` to emit a structured Markdown audit report with Total / Passed / Failed / Skipped counts.

## 5. Bibliography & Live DOI Registry Audit

- Independently verified all **48** DOI entries in `final_resubmission/references.bib` (45 Crossref + 3 DataCite/arXiv) via live HTTPS requests to `https://doi.org/api/handles/{doi}`: **`OK=48, FAIL=0`**.
- Verified **0** invalid `10.5555/` ACM DL placeholder IDs across `.bib`, `.bbl`, and compiled PDFs, and verified official JMLR/NeurIPS/CiteSeerX URLs for the 5 non-DOI venues (`[5], [19], [20], [41], [43]`).
