# End-to-End Reproducibility, Checkpoint Provenance & CI Audit Report (Access-2026-58588)

**Audit Date:** 2026-12-24  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Latest Verified Code Commit SHA:** `444f9535ac26d925d58637ac40f0fcbb474acd9a`  
**Latest Completed Successful GitHub Actions CI Run:** `https://github.com/SuyashSrivastava1/Bug-Assignment/actions/runs/51472735680` (**`completed` / `success`**, `10/10` steps on `444f9535ac26d925d58637ac40f0fcbb474acd9a`; supersedes completed successful run `51471114610` on `bb56df28ba95d3546d27593d6a91e090128b9d65` and run `51461079396` on `f4580565b0aecacc97a378123bb227c50c9ede19`)  
**Benchmark Environment:** `Windows-11-10.0.26300-SP0`, `Python 3.13.7`, CPU-only (`Intel Core Ultra 5 125U`, `16.59 GB RAM`)

---

## 1. Distinct Verification Scopes (Reported Separately)

GitHub Actions Linux CI is strictly distinct from local full benchmark reproduction and does not run the full 4-dataset benchmark or DistilRoBERTa fine-tuning.

| Verification Scope | Environment / Commit | Status | Passed / Failed / Skipped | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **A. GitHub Actions Linux CI** (imports, CLI `--help`, pinned MiniLM/Tokenizer/Model revisions, Transformer metadata validation, Alkhazi strict-timestamp, pinned-MiniLM `test_model.py --unit-only`, `--public-clone-only`) | `ubuntu-latest`, Python 3.13, CPU PyTorch (`444f953`, run `51472735680`) | **PASS** | `10/10` steps (`0` fail) | Compatible Linux CPU ranges (does not force Windows-only `requirements-lock.txt` wheels) |
| **B. Local Unit & Regression Suite** (`python test_model.py --unit-only`) | Windows 11, Python 3.13.7 (`444f953`) | **PASS** | `102 PASS / 0 FAIL / 1 SKIP` (`Total=103`) | Covers models, SPW, scrubber, Eclipse CSV, Bugzilla corpus, 12 strict-timestamp tests, 5 pinned-revision tests (incl. separate Tokenizer & Model calls), 3 offline-load tests, stale-LTR rejection, 12 canonical Transformer cache tests, and 6 metadata/post-load tests |
| **C. Local Quick Eclipse LTR Evaluation** (`python test_model.py --quick`) | Windows 11, Python 3.13.7 (`444f953`) | **PASS** | `115 PASS / 0 FAIL / 0 SKIP` (`Total=115`) | Isolated temp LTR trained strictly on `train_bugs` (`200`-bug Eclipse test: **Top-1 `23.50%`**, **Top-3 `42.50%`**, **Top-5 `46.50%`**, **MRR `0.3339`**); separate from canonical 4-dataset benchmark |
| **D. Two-Isolated-Directory LTR Repeatability (`test_model.py --quick` protocol)** | Two independent `tempfile.TemporaryDirectory()` dirs (`f458056`) | **PASS** | `8/8` checks exact (`max_abs_diff = 0.000e+00`) | Bit-for-bit identical train/test bug IDs (`9,362` / `200`), groups (`7,358` / `59,060` rows), feature matrix `X`, labels `y`, ranked predictions/scores, Top-1/3/5 (`23.50%/42.50%/46.50%`), and MRR (`0.333941`) |
| **E. Thunderbird End-to-End Smoke Benchmark (`--skip-transformer`)** | Fresh public clone, `seed=42`, 2 runs from scratch | **PASS** | `40/40` built-in assertions each (`0` non-latency diffs) | Bit-for-bit identical across Run 1 & Run 2 and exact match to `results/canonical_results.json` (`37.00% / 0.4607` Hybrid SPW + LTR) |
| **F. Full 4-Dataset Computational Reproduction (incl. DistilRoBERTa fine-tuning)** | Not re-executed from a fresh public clone | **NOT REPRODUCED** | — | Requires >5 CPU hours across Eclipse, Firefox, Mozilla Core, and Thunderbird plus pre-cached pinned HF revisions |

---

## 2. Canonical Transformer Checkpoint Reuse Fix (`scripts/run_all_experiments.py`)

- **Bypass Eliminated:** `scripts/run_all_experiments.py` previously read `meta.json` manually and reused a saved Transformer checkpoint whenever `meta.get("data_hash") == data_hash`, bypassing full hyperparameter and provenance validation in `TransformerBugClassifier.fit()`.
- **Fix Applied:** Removed the manual `data_hash`-only shortcut and routed canonical Transformer training/reuse through `fit_or_reuse_canonical_transformer(...)`, which delegates directly to `TransformerBugClassifier.fit(train_bugs, resolutions, save_dir=tr_dir, data_hash=data_hash, epochs=transformer_epochs, batch_size=transformer_bs, lr=5e-5, seed=GLOBAL_SEED)` (`max_length=48`). Also aligned `scripts/run_latency_benchmark.py` (`benchmark_transformer(..., max_length=48)`) with the canonical checkpoint length, and confirmed `scripts/run_baselines.py` passes `data_hash=split["data_hash"]` directly to `fit()` (with deterministic fallback `compute_training_data_hash(train_bugs, resolutions)` if any caller passes `data_hash=""`).
- **End-to-End Regression Coverage (`test_model.py`):** Exercises `scripts.run_all_experiments.fit_or_reuse_canonical_transformer` directly across all 9 required scenarios: exact match reuse without retraining, rejection on mismatched `revision`, `data_hash`, `epochs`, `batch_size`, `lr`, `seed`, `max_length`, and rejection on missing or corrupted `meta.json` (in both `fit()` and `load()`).

---

## 3. Complete Transformer Metadata Validation Policy (`src/models/transformer_classifier.py`)

- **Strictly Enforced for Cache Reuse (`schema_version = 2`):**
  - `schema_version`, `model_name`, `revision`, `data_hash`, `train_bug_ids_hash`, `n_train`, `num_classes`, `class_ids_hash`, `epochs`, `batch_size`, `lr`, `seed`, `max_length`, `tokenizer_identity` (`class_name`, `model_name`, `revision`, `vocab_size`, `pad_token_id`), and `model_config` (`model_type`, `num_labels == num_classes`), plus `label_classes.json` length and SHA-256 cross-check.
- **Required Informational Environment Provenance:**
  - `torch_version`, `transformers_version`, and `trained_at_utc` are required non-empty strings in `meta.json` (missing or empty values are rejected); they are documented as informational environment provenance by default and also compared strictly when `strict_env=True` or explicitly passed in `expected_meta`.
- **Post-Load Verification in `load()`:**
  - After loading local `AutoTokenizer` and `AutoModelForSequenceClassification` (`local_files_only=True`), `_verify_loaded_objects_against_meta()` verifies that the loaded tokenizer (`class_name`, `vocab_size`, `pad_token_id`) and loaded `model.config` (`model_type`, `num_labels`, `vocab_size`, `hidden_size`) match `meta.json`, raising `ValueError` on any discrepancy. Base weight loading (`_load_pretrained_base()`) and fine-tuned checkpoint loading (`load()`) remain strictly separate with zero silent fallback.
- **LTR Checkpoint Isolation (`test_model.py`):**
  - Section 4 always calls `train_isolated_temp_ltr_assigner(...)` to train a temporary LTR checkpoint strictly on `train_bugs` inside `tempfile.TemporaryDirectory()`, verified by the stale `models/ltr_ranker.json` rejection regression test.

---

## 4. Scientific Integrity & Reproducibility Classification

- **Scientific Integrity:** `git diff --stat 90fb3774..HEAD` confirms **zero modifications** to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
- **Reproducibility Classification:** **Partially reproducible** — All public CI checks (`10/10` steps on `444f953`), local `--unit-only` (`102/102`), local `--quick` (`115/115`), two-isolated-directory LTR repeatability (`8/8` exact), public artifact parity (`332/332`, `3` skips), and repeated Thunderbird `--skip-transformer` smoke runs (`2/2` bit-for-bit identical to canonical JSON) pass; the full 4-dataset benchmark including DistilRoBERTa fine-tuning has not yet been independently rerun from a clean public clone.
