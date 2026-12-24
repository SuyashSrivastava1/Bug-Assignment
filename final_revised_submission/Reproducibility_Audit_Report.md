# End-to-End Reproducibility, Checkpoint Provenance & CI Audit Report (Access-2026-58588)

**Audit Date:** 2026-12-24  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Latest Verified Code Commit SHA:** `9dad244452f3bbc569472344d6721b88473b32f2`  
**Latest Completed Successful GitHub Actions CI Run:** `https://github.com/SuyashSrivastava1/Bug-Assignment/actions/runs/51477806865` (**`completed` / `success`**, `10/10` steps on `9dad244452f3bbc569472344d6721b88473b32f2`; supersedes completed successful run `51476810277` on `deb1fbf709a985cf445135d412f1d493bdd5c6fe` and run `51476196467` on `c0eaeabe4cf370ec5eea1c832814b131a8ff2128`)  
**Benchmark Environment:** `Windows-11-10.0.26300-SP0`, `Python 3.13.7`, CPU-only (`Intel Core Ultra 5 125U`, `16.59 GB RAM`)

---

## 1. Distinct Verification Scopes (Reported Separately)

GitHub Actions Linux CI is strictly distinct from local tests and full computational benchmark reproduction; CI does not execute the full 4-dataset benchmark or DistilRoBERTa fine-tuning.

| Verification Scope | Environment / Commit | Status | Passed / Failed / Skipped | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **A. GitHub Actions Linux CI** (imports, CLI `--help`, pinned MiniLM/Tokenizer/Model revisions, Transformer metadata validation, Alkhazi strict-timestamp, pinned-MiniLM `test_model.py --unit-only`, `--public-clone-only`) | `ubuntu-latest`, Python 3.13, CPU PyTorch (`9dad244`, run `51477806865`) | **PASS** | `10/10` steps (`0` fail) | Compatible Linux CPU ranges (does not force Windows-only `requirements-lock.txt` wheels); in CI without ignored `data/bugzilla/`, the 6 Bugzilla corpus loader tests skip cleanly |
| **B. Local Unit & Regression Suite** (`python test_model.py --unit-only`) | Windows 11, Python 3.13.7 (`9dad244`) | **PASS** | `120 PASS / 0 FAIL / 1 SKIP` (`Total=121`) | Covers models, SPW, scrubber, Eclipse CSV, Bugzilla corpus (6 tests), 12 strict-timestamp tests, 5 pinned-revision tests, 3 offline-load tests, stale-LTR rejection, 12 canonical Transformer cache tests, 5 isolated tokenizer tests, 4 isolated model-config tests, 11 fail-closed latency checkpoint tests, and 4 metadata/hash tests |
| **C. Local Quick Eclipse LTR Evaluation** (`python test_model.py --quick`) | Windows 11, Python 3.13.7 (`9dad244`) | **PASS** | `133 PASS / 0 FAIL / 0 SKIP` (`Total=133`) | Isolated temp LTR trained strictly on `train_bugs` (`200`-bug Eclipse test: **Top-1 `23.50%`**, **Top-3 `42.50%`**, **Top-5 `46.50%`**, **MRR `0.3339`**); separate from canonical 4-dataset benchmark |
| **D. Two-Isolated-Directory LTR Repeatability (`test_model.py --quick` protocol)** | Two independent `tempfile.TemporaryDirectory()` dirs (`f458056`) | **PASS** | `8/8` checks exact (`max_abs_diff = 0.000e+00`) | Bit-for-bit identical train/test bug IDs (`9,362` / `200`), groups (`7,358` / `59,060` rows), feature matrix `X`, labels `y`, ranked predictions/scores, Top-1/3/5 (`23.50%/42.50%/46.50%`), and MRR (`0.333941`) |
| **E. Thunderbird End-to-End Smoke Benchmark (`--skip-transformer`)** | Fresh public clone, `seed=42`, 2 runs from scratch | **PASS** | `40/40` built-in assertions each (`0` non-latency diffs) | Bit-for-bit identical across Run 1 & Run 2 and exact match to `results/canonical_results.json` (`37.00% / 0.4607` Hybrid SPW + LTR) |
| **F. Full 4-Dataset Computational Reproduction (incl. DistilRoBERTa fine-tuning)** | Not re-executed from a fresh public clone | **NOT REPRODUCED** | — | Requires >5 CPU hours across Eclipse, Firefox, Mozilla Core, and Thunderbird plus pre-cached pinned HF revisions |

---

## 2. Fail-Closed Latency Checkpoint & Call-Site Provenance Validation

- **Fail-Closed Policy (`scripts/run_latency_benchmark.py`):**
  - `benchmark_transformer()` returns `None` **only** when `clf_dir` does not exist or is an empty directory containing no checkpoint files.
  - Any non-empty checkpoint directory missing `meta.json` or `label_classes.json`, or containing corrupted/incompatible metadata, raises `ValueError` immediately (never silently skipped).
  - Whenever a checkpoint exists, complete expected dataset identity (`model_name`, `revision`, `max_length`, `data_hash`, `train_bug_ids_hash`, `n_train`, `num_classes`, `class_ids_hash`) is **mandatory** (supplied via `expected_meta` or constructed from `train_bugs` + `resolutions` + `data_hash`); omitting expected dataset identity raises `ValueError`.
- **Full Call-Site Audit:** Both `benchmark_transformer()` callers (`scripts/run_latency_benchmark.py` and `scripts/run_all_experiments.py`) pass complete `train_bugs`, `resolutions`, `data_hash`, and `max_length=48`. Both `TransformerBugClassifier.load()` call sites (`_try_load_cached_checkpoint` and `benchmark_transformer`) pass full `expected_meta`.
- **11 Fail-Closed Latency Regression Tests (`test_model.py` — all PASS):** absent dir → `None`; empty dir → `None`; partial checkpoint missing `meta.json` → `ValueError`; missing `label_classes.json` → `ValueError`; corrupted `meta.json` → `ValueError`; matching checkpoint + identity → loads; mismatched `data_hash`, `train_bug_ids_hash`, `n_train`, `class_ids_hash` → each raises `ValueError`; caller omitting expected dataset identity → `ValueError`.

---

## 3. Isolated Post-Load Tokenizer & Model-Config Validation (`src/models/transformer_classifier.py`, `test_model.py`)

Each post-load check modifies **only** the single field under test while holding all other fields valid, confirming `load()` raises `ValueError` and leaves `clf.tokenizer is None` and `clf.model is None`:
- **Tokenizer (5 isolated tests — all PASS):** `vocab_size`, `pad_token_id`, `class_name`, `tokenizer_identity.model_name`, `tokenizer_identity.revision`.
- **Model Configuration (4 isolated tests — all PASS):** `model_type`, `num_labels`, `vocab_size`, `hidden_size`.
- **Required Informational Environment Provenance:** `torch_version`, `transformers_version`, and `trained_at_utc` are required non-empty strings in `meta.json` and compared strictly when `strict_env=True` or passed in `expected_meta`.

---

## 4. Scientific Integrity & Reproducibility Classification

- **Scientific Integrity:** `git diff --stat 90fb3774..HEAD` confirms **zero modifications** to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
- **Reproducibility Classification:** **Partially reproducible** — All public CI checks (`10/10` steps on `9dad244`), local `--unit-only` (`120/120`), local `--quick` (`133/133`), two-isolated-directory LTR repeatability (`8/8` exact), public artifact parity (`332/332`, `3` skips), and repeated Thunderbird `--skip-transformer` smoke runs (`2/2` bit-for-bit identical to canonical JSON) pass; the full 4-dataset benchmark including DistilRoBERTa fine-tuning has not yet been independently rerun from a clean public clone.
