# End-to-End Reproducibility, Checkpoint Provenance & CI Audit Report (Access-2026-58588)

**Audit Date:** 2026-12-24  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Latest Verified Code Commit SHA:** `9f2f05b7ae0243145a1f681e260b7aa13995f117`  
**Latest Completed Successful GitHub Actions CI Run:** `https://github.com/SuyashSrivastava1/Bug-Assignment/actions/runs/51479300578` (**`completed` / `success`**, `10/10` steps on `9f2f05b7ae0243145a1f681e260b7aa13995f117`; supersedes completed successful run `51478314411` on `22af78968a2e65905e1ac5ff127439868abe1e72` and run `51477806865` on `9dad244452f3bbc569472344d6721b88473b32f2`)  
**Benchmark Environment:** `Windows-11-10.0.26300-SP0`, `Python 3.13.7`, CPU-only (`Intel Core Ultra 5 125U`, `16.59 GB RAM`)

---

## 1. Distinct Verification Scopes (Local Windows vs. Linux CI Reported Separately)

GitHub Actions Linux CI is strictly distinct from local Windows tests and full computational benchmark reproduction; CI does not execute the full 4-dataset benchmark or DistilRoBERTa fine-tuning.

| Verification Scope | Environment / Commit | Status | Passed / Failed / Skipped | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **A. GitHub Actions Linux CI** (imports, CLI `--help`, pinned MiniLM/Tokenizer/Model revisions, Transformer metadata validation, Alkhazi strict-timestamp, pinned-MiniLM `test_model.py --unit-only`, `--public-clone-only`) | `ubuntu-latest`, Python 3.13, CPU PyTorch (`9f2f05b`, run `51479300578`) | **PASS** | `10/10` steps (`0` fail) | Compatible Linux CPU ranges (does not force Windows-only `requirements-lock.txt` wheels); in CI without ignored `data/bugzilla/`, the 6 Bugzilla corpus loader tests skip cleanly |
| **B. Local Unit & Regression Suite** (`python test_model.py --unit-only`) | Windows 11, Python 3.13.7 (`9f2f05b`) | **PASS** | `131 PASS / 0 FAIL / 1 SKIP` (`Total=132`) | Covers models, SPW, scrubber, Eclipse CSV, Bugzilla corpus (6 tests), 12 strict-timestamp tests, 5 pinned-revision tests, 3 offline-load tests, stale-LTR rejection, 12 canonical Transformer cache tests, 5 isolated tokenizer tests, 4 isolated model-config tests, 11 fail-closed latency checkpoint tests, 11 identity-consistency & value-validation tests, and 4 metadata/hash tests |
| **C. Local Quick Eclipse LTR Evaluation** (`python test_model.py --quick`) | Windows 11, Python 3.13.7 (`9f2f05b`) | **PASS** | `144 PASS / 0 FAIL / 0 SKIP` (`Total=144`) | Isolated temp LTR trained strictly on `train_bugs` (`200`-bug Eclipse test: **Top-1 `23.50%`**, **Top-3 `42.50%`**, **Top-5 `46.50%`**, **MRR `0.3339`**); separate from canonical 4-dataset benchmark |
| **D. Public-Clone Consistency Verification** (`python scripts/verify_consistency.py --public-clone-only`) | Windows 11, Python 3.13.7 (`9f2f05b`) | **PASS** | `332 PASS / 0 FAIL / 3 SKIP` (`Total=335`) | Verifies `canonical_results.json` vs. `tables/*.tex`, `figures/*.pdf`, `README.md`, tracked PDFs, and Python model imports |
| **E. Two-Isolated-Directory LTR Repeatability (`test_model.py --quick` protocol)** | Two independent `tempfile.TemporaryDirectory()` dirs (`f458056`) | **PASS** | `8/8` checks exact (`max_abs_diff = 0.000e+00`) | Bit-for-bit identical train/test bug IDs (`9,362` / `200`), groups (`7,358` / `59,060` rows), feature matrix `X`, labels `y`, ranked predictions/scores, Top-1/3/5 (`23.50%/42.50%/46.50%`), and MRR (`0.333941`) |
| **F. Thunderbird End-to-End Smoke Benchmark (`--skip-transformer`)** | Fresh public clone, `seed=42`, 2 runs from scratch | **PASS** | `40/40` built-in assertions each (`0` non-latency diffs) | Bit-for-bit identical across Run 1 & Run 2 and exact match to `results/canonical_results.json` (`37.00% / 0.4607` Hybrid SPW + LTR) |
| **G. Full 4-Dataset Computational Reproduction (incl. DistilRoBERTa fine-tuning)** | Not re-executed from a fresh public clone | **NOT REPRODUCED** | — | Requires >5 CPU hours across Eclipse, Firefox, Mozilla Core, and Thunderbird plus pre-cached pinned HF revisions |

---

## 2. Classifier Identity Consistency & `expected_meta` Value Validation

- **Identity-Override Prevention (`src/models/transformer_classifier.py`, `scripts/run_latency_benchmark.py`):**
  - `TransformerBugClassifier.load()` no longer lets `expected_meta` overwrite `model_name`, `revision`, or `max_length` in `check_spec`. Any conflict between `expected_meta` and the constructed classifier's normalized `self.model_name`, `self.revision`, or `self.max_length` raises `ValueError` **before** calling `AutoTokenizer.from_pretrained` or `AutoModelForSequenceClassification.from_pretrained`.
  - `benchmark_transformer()` constructs the classifier first (normalizing `revision=None` to the pinned revision), then runs `validate_latency_expected_meta(expected_meta, clf)` to enforce strict type/format checks (`model_name`, `revision`, `data_hash` non-empty strings; `train_bug_ids_hash`, `class_ids_hash` 64-char SHA-256 hex strings; `max_length`, `n_train`, `num_classes` positive `int`, rejecting `bool`) and strict agreement with `clf.model_name`, `clf.revision`, and `clf.max_length` before loading.
- **11 New Identity-Consistency & Value-Validation Regression Tests (`test_model.py` — all PASS):**
  - `LatencyTrIdentity: matching expected_meta with normalized pinned revision loads successfully`
  - `LatencyTrIdentity: conflicting expected_meta.model_name raises ValueError without calling loaders`
  - `LatencyTrIdentity: conflicting expected_meta.revision raises ValueError without calling loaders`
  - `LatencyTrIdentity: conflicting expected_meta.max_length raises ValueError without calling loaders` *(tests `benchmark_transformer(..., max_length=48)` with `expected_meta['max_length']=64`)*
  - `LatencyTrIdentity: TransformerBugClassifier.load() refuses max_length override without calling loaders`
  - `LatencyTrIdentity: invalid expected_meta (empty data_hash) raises ValueError without calling loaders`
  - `LatencyTrIdentity: invalid expected_meta (non-hex train_bug_ids_hash) raises ValueError without calling loaders`
  - `LatencyTrIdentity: invalid expected_meta (boolean n_train) raises ValueError without calling loaders`
  - `LatencyTrIdentity: invalid expected_meta (non-positive num_classes) raises ValueError without calling loaders`
  - `LatencyTrIdentity: invalid expected_meta (boolean max_length) raises ValueError without calling loaders`
  - `LatencyTrIdentity: invalid expected_meta (invalid class_ids_hash) raises ValueError without calling loaders`

---

## 3. Fail-Closed Latency & Post-Load Metadata Validation Summary

- **Fail-Closed Latency Policy (`scripts/run_latency_benchmark.py`):** Returns `None` only when `clf_dir` does not exist or is empty; raises `ValueError` for partial/corrupted checkpoints or missing expected dataset identity (`11/11` `LatencyTrCache` tests PASS).
- **Isolated Post-Load Checks (`src/models/transformer_classifier.py`, `test_model.py`):** `5/5` isolated tokenizer checks (`vocab_size`, `pad_token_id`, `class_name`, `tokenizer_identity.model_name`, `tokenizer_identity.revision`) and `4/4` isolated `model.config` checks (`model_type`, `num_labels`, `vocab_size`, `hidden_size`) all PASS and leave `clf.tokenizer is None and clf.model is None`.

---

## 4. Scientific Integrity & Reproducibility Classification

- **Scientific Integrity:** `git diff --stat 90fb3774..HEAD` confirms **zero modifications** to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
- **Reproducibility Classification:** **Partially reproducible** — All public CI checks (`10/10` steps on `9f2f05b`), local `--unit-only` (`131/131`), local `--quick` (`144/144`), public artifact parity (`332/332`, `3` skips), two-isolated-directory LTR repeatability (`8/8` exact), and repeated Thunderbird `--skip-transformer` smoke runs (`2/2` bit-for-bit identical to canonical JSON) pass; the full 4-dataset benchmark including DistilRoBERTa fine-tuning has not yet been independently rerun from a clean public clone.
