# Change Log — Strict Temporal-Isolation & Reproducibility Revision (Access-2026-58588)

**Date:** 2026-12-23  
**Git History & Status:** Prior temporal-isolation and Mozilla Core rerun changes were pushed in commit `90fb3774f943137cfe195ba822ee86bdc6774fdc`. A subsequent independent reproducibility audit identified that `.gitignore` contained an unanchored `models/` rule that excluded `src/models/alkhazi_ltr.py` and `src/models/transformer_classifier.py` from commit `90fb3774`. The follow-up reproducibility fix below corrects `.gitignore` to `/models/`, tracks both original modules, hardens missing-cache error handling, separates local full-workspace verification (`Automated_Verification_Report.md`) from clean-clone public verification (`Public_Clone_Verification_Report.md`), and validates imports and regression tests in a fresh clone.

## 0. P0 Public-Repository Reproducibility Fix (Post-`90fb3774`)
- `.gitignore`: Anchored `models/` → `/models/` so top-level checkpoints/caches remain ignored while `src/models/alkhazi_ltr.py` and `src/models/transformer_classifier.py` are tracked.
- `src/models/alkhazi_ltr.py` & `src/models/transformer_classifier.py`: Added both original modules to Git tracking; added actionable `FileNotFoundError` / `RuntimeError` messages in `TransformerBugClassifier` when local HuggingFace weights or saved checkpoints are absent (no silent downloads).
- `scripts/verify_consistency.py`: Added Group A Python model source-existence and import checks (`BugAssigner`, `LTRDataBuilder`, `AlkhaziLTRBaseline`, `TransformerBugClassifier`) plus commit SHA, environment, command, and explicit artifact-parity vs. full-experiment scope reporting.
- `final_revised_submission/Public_Clone_Verification_Report.md`: Generated from a genuinely fresh Git clone in a separate temporary directory (`--public-clone-only`), keeping private response letters and untracked local LaTeX sources explicitly `SKIPPED` rather than counted as `PASS`.

## 1. Strict Timestamp-Based Temporal Isolation (`t(h) < t(B_new)`)
- `src/models/assigner.py`: Added `self._hist_created_arr`, sorted per-developer `(created_at, idx)` arrays in `fit()`, replaced row-index component-first-occurrence structures with timestamp-based `_dev_comp_first_ts` / `_dev_first_comp_ts_sorted`, enforced `np.searchsorted(_dev_created_arr, query_ts, side="left")` in `_get_temporal_stats()` and `_get_recency_features()`, and masked `similarities[_hist_created_arr >= query_ts] = -1.0` in `_get_candidate_features_with_embedding()` and `assign()`.
- `src/models/ltr_data_builder.py`: Replaced `sims[bug_idx:] = -1.0` with strict `sims[hist_created >= bug.created_at] = -1.0` (plus `sims[bug_idx] = -1.0`).
- `src/models/alkhazi_ltr.py`: Added timestamp-sorted per-developer arrays (`_dev_created_arr`, `_dev_comp_ts_arr`, `_dev_prod_ts_arr`), enforced `side="left"` timestamp search for all historical features, and masked `sims[_train_created_arr >= bug.created_at] = -1.0` in `train()` and `rank_test_bugs()`.
- `scripts/run_all_experiments.py`: Added explicit timestamp masking `s[assigner._hist_created_arr >= bug.created_at] = -1.0` in `evaluate_pipeline()`.
- `test_model.py`: Added 10 equal-timestamp regression tests exercising `BugAssigner`, `LTRDataBuilder`, and `AlkhaziLTRBaseline` under both equal-time bug-ID orderings (`73/73` passed).

## 2. Mozilla Core Full Canonical Rerun & Provenance
- Removed all 11 stale Mozilla Core LTR/Alkhazi checkpoints and ran `python -u scripts/run_all_experiments.py --datasets core` from scratch (`seed=42`, `40/40` assertions passed).
- Merged updated Mozilla Core results into `results/canonical_results.json` and added explicit per-dataset `dataset_provenance` metadata without overwriting the original top-level `generated_at` timestamp.
- Regenerated all 11 LaTeX tables (`tables/*.tex`) and 5 PDF figures (`figures/*.pdf`) via `scripts/generate_latex_artifacts.py` and copied them to `final_resubmission/`.

## 3. Manuscript, Response Letter, and README Synchronization
- `final_resubmission/main.tex` & `final_resubmission/Highlighted_Manuscript.tex`: Synchronized all updated Mozilla Core metrics (single-split `27.50% / 0.3606`, 5-fold CV `21.28% / 0.3045`, `+Recency` `34.50% / 0.4164` single-split and `25.20% / 0.3440` CV, TreeSHAP `4.70×`, CPU latency `168.88 ms` / `23.56 ms` / `27.34 ms`), honestly recalibrated Abstract, Section I, Section V-D, Section V-H, and Section VI to reflect strict-timestamp SPW neutrality on Core CV (`p_holm = 1.0000`), and recompiled clean & highlighted PDFs (0 LaTeX errors).
- `Response_to_Reviewers.tex`, `Response_to_Reviewers.docx`, `Response_to_Reviewers.pdf`: Regenerated programmatically with updated Core metrics, honest SPW ablation framing, and accurate Alkhazi vs. DistilRoBERTa latency comparison.
- `README.md`: Synchronized updated Mozilla Core metrics and empirical findings.

## 4. Reproducible Verification & DOI Registry Audit
- Created `scripts/verify_doi_registry.py` and ran live against `https://doi.org/api/handles/{doi}`: **`48/48 VERIFIED_OK`**, `5` non-DOI venues; saved `DOI_Registry_Audit.csv` and `DOI_Registry_Audit.md`.
- Refactored `scripts/verify_consistency.py` into 4 independent artifact groups (`--submission-dir`, `--source-dir`, `--response-docx`, `--response-pdf`, `--public-clone-only`), eliminating false passes and cascading skips.
- Added `final_revised_submission/Temporal_Isolation_Audit.md` and updated all audit reports in `final_revised_submission/`.
