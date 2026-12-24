# End-to-End Reproducibility, Checkpoint Provenance & CI Audit Report (Access-2026-58588)

**Audit Date:** 2026-12-24  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Verified Live CI Commit SHA:** `f4580565b0aecacc97a378123bb227c50c9ede19`  
**Latest Verified GitHub Actions CI Run:** `https://github.com/SuyashSrivastava1/Bug-Assignment/actions/runs/51461079396` (**`completed` / `success`**, `10/10` steps; supersedes run `51422534119` on `1090479749bc0bf2434ae6909e603d35e59c068a` and run `51421495288` on `ff5408e`)  
**Benchmark Environment:** `Windows-11-10.0.26300-SP0`, `Python 3.13.7`, CPU-only (`Intel Core Ultra 5 125U`, `16.59 GB RAM`)

---

## 1. Distinct Verification Scopes (Not Merged)

To avoid overstating coverage, each verification scope is reported separately:

| Verification Scope | Environment / Commit | Status | Passed / Failed / Skipped | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **A. GitHub Actions Linux CI** (imports, CLI `--help`, pinned MiniLM/Tokenizer/Model revisions, Transformer metadata validation, Alkhazi strict-timestamp, pinned-MiniLM `test_model.py --unit-only`, `--public-clone-only`) | `ubuntu-latest`, Python 3.13, CPU PyTorch (`f458056`, run `51461079396`) | **PASS** | `10/10` steps (`0` fail) | Compatible Linux CPU ranges (does not force Windows-only lock wheels) |
| **B. Local Unit & Regression Suite** (`python test_model.py --unit-only`) | Windows 11, Python 3.13.7 (`f458056`) | **PASS** | `92 PASS / 0 FAIL / 1 SKIP` (`20 s`) | Covers models, SPW, scrubber, Eclipse CSV, Bugzilla corpus, 12 strict-timestamp tests, 5 pinned-revision tests (incl. separate Tokenizer & Model calls), 3 offline-load tests, stale-LTR rejection test, and 8 Transformer cache/metadata tests |
| **C. Fresh-Clone Eclipse LTR Evaluation (`test_model.py --quick` & full)** | Windows 11, Python 3.13.7 (isolated temp LTR, original thresholds preserved) | **PASS** | `--quick`: `89 PASS / 0 FAIL / 6 SKIP` (`61.1 s`); full: `89 PASS / 0 FAIL / 6 SKIP` (`139.6 s`) | Separate evaluation from the canonical 4-dataset benchmark; always trains a fresh temporary LTR checkpoint strictly on `train_bugs` inside `tempfile.TemporaryDirectory()` |
| **D. Two-Isolated-Directory LTR Repeatability (`test_model.py --quick` protocol)** | Two independent `tempfile.TemporaryDirectory()` working dirs (`f458056`) | **PASS** | `8/8` checks exact (`max_abs_diff = 0.000e+00`) | Bit-for-bit identical train/test bug IDs (`9,362` / `200`), groups (`7,358` / `59,060` rows), feature matrix `X`, labels `y`, ranked predictions/scores, Top-1/3/5 (`23.50%/42.50%/46.50%`), and MRR (`0.333941`) |
| **E. Thunderbird End-to-End Smoke Benchmark (`--skip-transformer`)** | Fresh public clone, `seed=42`, 2 runs from scratch | **PASS** | `40/40` built-in assertions each (`0` non-latency diffs) | Bit-for-bit identical across Run 1 & Run 2 and exact match to `results/canonical_results.json` (`37.00% / 0.4607` Hybrid SPW + LTR) |
| **F. Full 4-Dataset Computational Reproduction (incl. DistilRoBERTa fine-tuning)** | Not re-executed in fresh public clone | **NOT EXECUTED** | — | Requires >5 CPU hours across Eclipse, Firefox, Mozilla Core, and Thunderbird plus pre-cached pinned HF revisions |

---

## 2. LTR Checkpoint Provenance (`test_model.py`)

- **Defect Eliminated:** Section 4 of `test_model.py` previously loaded an ignored local `models/ltr_ranker.json` whenever present without validating dataset identity, split boundary, feature schema, or hyperparameters.
- **Fix Applied:** Introduced `train_isolated_temp_ltr_assigner(train_bugs, train_devs, resolutions, k=20)` which always fits `BugAssigner`, builds strictly-prior training features via `LTRDataBuilder`, trains `LTRTrainer`, and saves/loads the temporary checkpoint exclusively inside `tempfile.TemporaryDirectory()`. It never reads or mutates `models/ltr_ranker.json`.
- **Regression Test:** `StaleLTR: train_isolated_temp_ltr_assigner ignores stale models/ltr_ranker.json & trains fresh temp LTR` places a fake/corrupted `models/ltr_ranker.json` in a temporary workspace and asserts that it is untouched and ignored in favor of the freshly trained temporary checkpoint.

---

## 3. Transformer Checkpoint Provenance & Cache Invalidation (`src/models/transformer_classifier.py`)

- **Schema (`schema_version = 2`) saved in `meta.json`:**
  - `schema_version`, `model_name`, `revision`, `data_hash`, `train_bug_ids_hash`, `n_train`, `num_classes`, `class_ids_hash`, `epochs`, `batch_size`, `lr`, `seed`, `max_length`, `tokenizer_identity` (`class_name`, `model_name`, `revision`, `name_or_path`, `vocab_size`, `pad_token_id`), `torch_version`, `transformers_version`, `model_config`, `trained_at_utc`, `epoch_losses`, `train_time_s`.
- **Strict Cache Validation:** Before reusing a cached checkpoint in `fit()`, `validate_checkpoint_meta()` verifies every parameter above plus cross-checks `label_classes.json` against `num_classes` and `class_ids_hash`. Any mismatch or corrupted JSON rejects the cache and retrains from the pinned base revision (`fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`).
- **Distinct Loading Operations:** `_load_pretrained_base()` loads base pretrained weights strictly from the pinned HuggingFace revision with `local_files_only=True`; `load()` loads a fine-tuned local checkpoint, validates its `meta.json` and `label_classes.json`, and raises `FileNotFoundError` (missing) or `ValueError` (corrupted/incompatible) without ever falling back to untrained base weights.
- **Test Coverage:** Separate mocked boundary tests verify both `AutoTokenizer.from_pretrained` and `AutoModelForSequenceClassification.from_pretrained` receive `revision="fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"` and `local_files_only=True`, plus 8 cache tests covering exact hit, revision/data_hash/seed/lr/max_length mismatches, and corrupted `meta.json` rejection in both `load()` and `fit()`.

---

## 4. Scientific Integrity & Reproducibility Classification

- **Scientific Integrity:** `git diff --stat 90fb3774..HEAD` confirms **zero modifications** to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
- **Reproducibility Classification:** **Partially reproducible** — All public CI checks (`10/10` steps on `f458056`), unit/regression/provenance tests (`92/92`), two-isolated-directory LTR repeatability (`8/8` bit-for-bit identical), public artifact parity (`332/332`, `3` skips), and repeated Thunderbird `--skip-transformer` runs (`2/2` bit-for-bit identical to canonical JSON) pass; full 4-dataset computational reproduction including DistilRoBERTa fine-tuning has not yet been re-executed from a fresh public clone.
