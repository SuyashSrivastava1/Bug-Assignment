# End-to-End Reproducibility, Checkpoint Provenance & CI Audit Report (Access-2026-58588)

**Audit Date:** 2026-12-24  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Latest Verified Code Commit SHA:** `c0eaeabe4cf370ec5eea1c832814b131a8ff2128`  
**Latest Completed Successful GitHub Actions CI Run:** `https://github.com/SuyashSrivastava1/Bug-Assignment/actions/runs/51476196467` (**`completed` / `success`**, `10/10` steps on `c0eaeabe4cf370ec5eea1c832814b131a8ff2128`; supersedes completed successful run `51473284722` on `a6ef277cdc53ffc652c36e9630d10182f458f8f3` and run `51472735680` on `444f9535ac26d925d58637ac40f0fcbb474acd9a`)  
**Benchmark Environment:** `Windows-11-10.0.26300-SP0`, `Python 3.13.7`, CPU-only (`Intel Core Ultra 5 125U`, `16.59 GB RAM`)

---

## 1. Distinct Verification Scopes (Reported Separately)

GitHub Actions Linux CI is strictly distinct from local tests and full computational benchmark reproduction; CI does not execute the full 4-dataset benchmark or DistilRoBERTa fine-tuning.

| Verification Scope | Environment / Commit | Status | Passed / Failed / Skipped | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **A. GitHub Actions Linux CI** (imports, CLI `--help`, pinned MiniLM/Tokenizer/Model revisions, Transformer metadata validation, Alkhazi strict-timestamp, pinned-MiniLM `test_model.py --unit-only`, `--public-clone-only`) | `ubuntu-latest`, Python 3.13, CPU PyTorch (`c0eaeab`, run `51476196467`) | **PASS** | `10/10` steps (`0` fail) | Compatible Linux CPU ranges (does not force Windows-only `requirements-lock.txt` wheels); in CI without ignored `data/bugzilla/`, the 6 Bugzilla corpus loader tests skip cleanly |
| **B. Local Unit & Regression Suite** (`python test_model.py --unit-only`) | Windows 11, Python 3.13.7 (`c0eaeab`) | **PASS** | `111 PASS / 0 FAIL / 1 SKIP` (`Total=112`) | Covers models, SPW, scrubber, Eclipse CSV, Bugzilla corpus (6 tests), 12 strict-timestamp tests, 5 pinned-revision tests, 3 offline-load tests, stale-LTR rejection, 12 canonical Transformer cache tests, 5 isolated tokenizer tests, 4 isolated model-config tests, 2 latency checkpoint tests, and 4 metadata/hash tests |
| **C. Local Quick Eclipse LTR Evaluation** (`python test_model.py --quick`) | Windows 11, Python 3.13.7 (`c0eaeab`) | **PASS** | `124 PASS / 0 FAIL / 0 SKIP` (`Total=124`) | Isolated temp LTR trained strictly on `train_bugs` (`200`-bug Eclipse test: **Top-1 `23.50%`**, **Top-3 `42.50%`**, **Top-5 `46.50%`**, **MRR `0.3339`**); separate from canonical 4-dataset benchmark |
| **D. Two-Isolated-Directory LTR Repeatability (`test_model.py --quick` protocol)** | Two independent `tempfile.TemporaryDirectory()` dirs (`f458056`) | **PASS** | `8/8` checks exact (`max_abs_diff = 0.000e+00`) | Bit-for-bit identical train/test bug IDs (`9,362` / `200`), groups (`7,358` / `59,060` rows), feature matrix `X`, labels `y`, ranked predictions/scores, Top-1/3/5 (`23.50%/42.50%/46.50%`), and MRR (`0.333941`) |
| **E. Thunderbird End-to-End Smoke Benchmark (`--skip-transformer`)** | Fresh public clone, `seed=42`, 2 runs from scratch | **PASS** | `40/40` built-in assertions each (`0` non-latency diffs) | Bit-for-bit identical across Run 1 & Run 2 and exact match to `results/canonical_results.json` (`37.00% / 0.4607` Hybrid SPW + LTR) |
| **F. Full 4-Dataset Computational Reproduction (incl. DistilRoBERTa fine-tuning)** | Not re-executed from a fresh public clone | **NOT REPRODUCED** | — | Requires >5 CPU hours across Eclipse, Firefox, Mozilla Core, and Thunderbird plus pre-cached pinned HF revisions |

---

## 2. Canonical & Standalone Latency Checkpoint Validation

- **Canonical Runner (`scripts/run_all_experiments.py`):** Routes all single-split Transformer training/reuse through `fit_or_reuse_canonical_transformer(...)` → `TransformerBugClassifier.fit(...)` (no manual `data_hash`-only bypass). Cross-validation Thunderbird fold training intentionally uses `save_dir=None` (fresh training per fold).
- **Baseline Runner (`scripts/run_baselines.py`):** Passes `data_hash=split["data_hash"]` directly to `TransformerBugClassifier.fit(...)`.
- **Standalone Latency Benchmark (`scripts/run_latency_benchmark.py`):** Added `build_expected_transformer_meta()` and updated `benchmark_transformer()` (and both callers in `scripts/run_latency_benchmark.py` and `scripts/run_all_experiments.py`) to pass `expected_meta` validating `model_name`, pinned `revision`, `max_length=48`, `data_hash`, `train_bug_ids_hash`, `n_train`, `num_classes`, and `class_ids_hash` via `clf.load(clf_dir, expected_meta=expected_meta)`. Stale checkpoints raise `ValueError` rather than being silently skipped or benchmarked.
- **Latency Regression Tests (`test_model.py`):**
  - `LatencyTrCache: benchmark_transformer() loads checkpoint with matching dataset identity` — **PASS**
  - `LatencyTrCache: benchmark_transformer() rejects checkpoint with mismatched data_hash` — **PASS**

---

## 3. Isolated Post-Load Tokenizer & Model-Config Validation (`src/models/transformer_classifier.py`, `test_model.py`)

Each post-load check modifies **only** the single field under test while holding all other fields valid, confirming `load()` raises `ValueError` and leaves `clf.tokenizer is None` and `clf.model is None`:

- **Tokenizer (5 isolated tests — all PASS):**
  - Same class, wrong `vocab_size` (`30522` vs `50265`)
  - Same class & `vocab_size`, wrong `pad_token_id` (`0` vs `1`)
  - Wrong tokenizer `class_name` (same `vocab_size` & `pad_token_id`)
  - Wrong `tokenizer_identity.model_name` in `meta.json`
  - Wrong `tokenizer_identity.revision` in `meta.json`
- **Model Configuration (4 isolated tests — all PASS):**
  - Wrong `model_type` (`"bert"` vs `"roberta"`)
  - Wrong `num_labels` (`99` vs `2`)
  - Wrong `vocab_size` (`30522` vs `50265`)
  - Wrong `hidden_size` (`512` vs `768`)
- **Required Informational Environment Provenance:** `torch_version`, `transformers_version`, and `trained_at_utc` are required non-empty strings in `meta.json` (verified by missing-key tests) and compared strictly when `strict_env=True` or passed in `expected_meta`.

---

## 4. Scientific Integrity & Reproducibility Classification

- **Scientific Integrity:** `git diff --stat 90fb3774..HEAD` confirms **zero modifications** to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
- **Reproducibility Classification:** **Partially reproducible** — All public CI checks (`10/10` steps on `c0eaeab`), local `--unit-only` (`111/111`), local `--quick` (`124/124`), two-isolated-directory LTR repeatability (`8/8` exact), public artifact parity (`332/332`, `3` skips), and repeated Thunderbird `--skip-transformer` smoke runs (`2/2` bit-for-bit identical to canonical JSON) pass; the full 4-dataset benchmark including DistilRoBERTa fine-tuning has not yet been independently rerun from a clean public clone.
