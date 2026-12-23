# Technical Audit Report (Access-2026-58588)

**Audit Date:** 2026-12-23  
**Scope:** End-to-end technical audit of strict temporal isolation (`created_at < query_ts` and `closed_at < query_ts`), validation/test split integrity, live DOI Handle API registry verification, modular verifier architecture, and legacy artifact cleanup.

---

## 1. Strict Timestamp-Based Temporal Isolation (Code + All 4 Datasets)

- **Audit Result:** Independent scan of all four cleaned Bugzilla datasets confirmed **0** duplicate `created_at` groups in Eclipse IDE (`9,562`), Mozilla Firefox (`9,589`), and Thunderbird (`2,909`), and **7** duplicate `created_at` groups (**12** ordered pairs, **0** crossing any validation/test/CV split boundary) in Mozilla Core (`50,840`).
- **Fixes Applied:** Replaced all row-index temporal cutoffs (`sims[bug_idx:] = -1.0`, `np.searchsorted(idx_arr, bug_idx)`, `_dev_comp_first_idx`, `_dev_comp_idx_arr`) with strict timestamp cutoffs (`hist_created >= query_ts` and `np.searchsorted(..., query_ts, side="left")`) across `src/models/assigner.py`, `src/models/ltr_data_builder.py`, `src/models/alkhazi_ltr.py`, and `scripts/run_all_experiments.py`.
- **Regression Suite:** Added 10 equal-timestamp regression tests in `test_model.py` exercising `BugAssigner`, `LTRDataBuilder`, and `AlkhaziLTRBaseline` under both equal-time bug-ID orderings (`73/73` passed, `0` failed).
- **Rerun Scope & Provenance:**
  - **Mozilla Core** was rerun completely from scratch (all stale Core LTR/Alkhazi checkpoints deleted, `seed=42`, `40/40` assertions passed) and merged into `results/canonical_results.json` with explicit per-dataset `dataset_provenance` metadata.
  - **Eclipse IDE** was rerun after the `closed_at < query_ts` fix (`0` duplicate `created_at` groups).
  - **Mozilla Firefox** and **Thunderbird** had `0` duplicate `created_at` groups and `0` equal-`closed_at` queries; their canonical results remain unchanged and documented in `dataset_provenance`.
- **Full Details:** See `Temporal_Isolation_Audit.md`.

---

## 2. Sensitivity Analysis Split Integrity

- **Table 11 (Panels A & B):** Both $K \in \{5..30\}$ and $\alpha \in \{0.00..1.00\}$ sweeps run strictly on the **200-bug temporal validation split** (`k_validation_sweep`, `alpha_validation_sweep`), never touching the held-out 200-bug test split.
- **Smoothing & Exact-Match Sweeps:** Validation-split equivalents (`smoothing_validation_sweep`, `exact_match_validation_sweep`) are separated from `posthoc_test_diagnostics` in `scripts/run_all_experiments.py`, and Section V-E explicitly labels the prose smoothing/exact-match summary as a post-hoc descriptive diagnostic.

---

## 3. Independently Reproducible Live DOI Handle API Audit

- **Script:** `scripts/verify_doi_registry.py` extracts all cited entries from `final_resubmission/references.bib` (ordered via `main.bbl`), normalizes DOI strings, removes duplicates, and queries `https://doi.org/api/handles/{doi}` live.
- **Verified Result:** **`48/48 VERIFIED_OK`** (HTTP 200, `responseCode=1`: `45` Crossref/Other + `3` DataCite/arXiv), **`0` Not Found**, **`0` Network/Timeout Errors**, **`0` `10.5555/` pseudo-DOIs**, and **`5` non-DOI venues** (`[5]`, `[19]`, `[20]`, `[41]`, `[43]`) with official proceedings/journal URLs or CiteSeerX identifiers.
- **Audit Outputs:** `DOI_Registry_Audit.csv` and `DOI_Registry_Audit.md`.

---

## 4. Modular Partial-Artifact Consistency Verifier

- Refactored `scripts/verify_consistency.py` into four independent artifact groups:
  - **Group A** (Public repository: `canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `website/static/index.html`, `README.md`)
  - **Group B** (Final submission PDFs via `--submission-dir`, default `final_revised_submission/`)
  - **Group C** (Local LaTeX source workspace via `--source-dir`, default `final_resubmission/`)
  - **Group D** (Response-to-Reviewers via `--response-docx` and `--response-pdf`)
- Eliminated cascading early-return skips: missing artifacts produce explicit `[SKIP]` entries naming the missing file and skipped scope, never false `PASS`.
- Verified cleanly in both **Mode 1 (Full local submission workspace)** and **Mode 2 (Public repository clone simulation via `--public-clone-only`)**.

---

## 5. Legacy Artifact Cleanup

- Cleaned `website/static/index.html` (removed obsolete leave/`>95%` workload filter claims and stale `26.00% / 0.4437` Eclipse benchmark figures).
- Annotated legacy `scripts/run_hyperparameter_sensitivity.py` docstring.
- Verified `0` stale `response_letter*` files anywhere in the workspace.

---

## 6. Public-Repository Tracking & Clean-Clone Verification

- **Root Cause Fixed:** Commit `90fb3774` lacked `src/models/alkhazi_ltr.py` and `src/models/transformer_classifier.py` due to an unanchored `models/` rule in `.gitignore`. Anchoring `.gitignore` to `/models/` makes both original source modules trackable while keeping `/models/` checkpoints and caches ignored.
- **Verification Scope Separation:**
  - `Automated_Verification_Report.md` documents the **full local submission workspace** (including untracked local LaTeX sources in `final_resubmission/` and private `Response_to_Reviewers.docx`/`.pdf`).
  - `Public_Clone_Verification_Report.md` documents a **genuinely fresh public clone** (`--public-clone-only`), verifying public artifact parity and model source imports while explicitly reporting unavailable local LaTeX sources and private response files as `SKIPPED`.
- **Computational Reproduction Prerequisites:** Full end-to-end execution of `scripts/run_all_experiments.py` requires the cleaned CSV datasets under `data/` (tracked in the repository except raw Bugzilla dumps) and local HuggingFace caches for `all-MiniLM-L6-v2` and `distilroberta-base` (or `--skip-transformer` to skip DistilRoBERTa fine-tuning).
