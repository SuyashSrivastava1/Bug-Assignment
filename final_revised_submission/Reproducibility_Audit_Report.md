# End-to-End Reproducibility, Checkpoint Provenance & CI Audit Report (Access-2026-58588)

**Audit Date:** 2026-12-24  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Latest Verified Code Commit SHA:** `0af7aba3799f941e184b0df208ef0c053a495128`  
**Latest Completed Successful GitHub Actions CI Run:** `https://github.com/SuyashSrivastava1/Bug-Assignment/actions/runs/51481954587` (**`completed` / `success`**, `10/10` steps on `0af7aba3799f941e184b0df208ef0c053a495128`; supersedes completed successful run `51480264358` on `20c30d122937359cd46377541c167fe32baa5b3b` and run `51479300578` on `9f2f05b7ae0243145a1f681e260b7aa13995f117`)  
**Benchmark Environment:** `Windows-11-10.0.26300-SP0`, `Python 3.13.7`, CPU-only (`Intel Core Ultra 5 125U`, `16.59 GB RAM`)

---

## 1. Distinct Verification Scopes (Local Windows vs. Linux CI Reported Separately)

GitHub Actions Linux CI is strictly distinct from local Windows tests and full computational benchmark reproduction; CI does not execute the full 4-dataset benchmark or DistilRoBERTa fine-tuning.

| Verification Scope | Environment / Commit | Status | Passed / Failed / Skipped | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **A. GitHub Actions Linux CI** (imports, CLI `--help`, pinned MiniLM/Tokenizer/Model revisions, Transformer metadata validation, Alkhazi strict-timestamp, pinned-MiniLM `test_model.py --unit-only`, `--public-clone-only`) | `ubuntu-latest`, Python 3.13, CPU PyTorch (`0af7aba`, run `51481954587`) | **PASS** | `10/10` steps (`0` fail) | Compatible Linux CPU ranges (does not force Windows-only `requirements-lock.txt` wheels); in CI without ignored `data/bugzilla/`, the 6 Bugzilla corpus loader tests skip cleanly |
| **B. Local Unit & Regression Suite** (`python test_model.py --unit-only`) | Windows 11, Python 3.13.7 (`0af7aba`) | **PASS** | `149 PASS / 0 FAIL / 1 SKIP` (`Total=150`) | Covers models, SPW, scrubber, Eclipse CSV, Bugzilla corpus (6 tests), 12 strict-timestamp tests, 5 pinned-revision tests, 3 offline-load tests, stale-LTR rejection, 12 canonical Transformer cache tests, 5 isolated tokenizer tests, 4 isolated model-config tests, 11 fail-closed latency checkpoint tests, 24 identity & `expected_meta` validation tests, 5 pinned-revision latency tests, and 4 metadata/hash tests |
| **C. Local Quick Eclipse LTR Evaluation** (`python test_model.py --quick`) | Windows 11, Python 3.13.7 (`0af7aba`) | **PASS** | `162 PASS / 0 FAIL / 0 SKIP` (`Total=162`) | Isolated temp LTR trained strictly on `train_bugs` (`200`-bug Eclipse test: **Top-1 `23.50%`**, **Top-3 `42.50%`**, **Top-5 `46.50%`**, **MRR `0.3339`**); separate from canonical 4-dataset benchmark |
| **D. Public-Clone Consistency Verification** (`python scripts/verify_consistency.py --public-clone-only`) | Windows 11, Python 3.13.7 (`0af7aba`) | **PASS** | `332 PASS / 0 FAIL / 3 SKIP` (`Total=335`) | Verifies `canonical_results.json` vs. `tables/*.tex`, `figures/*.pdf`, `README.md`, tracked PDFs, and Python model imports |
| **E. Two-Isolated-Directory LTR Repeatability (`test_model.py --quick` protocol)** | Two independent `tempfile.TemporaryDirectory()` dirs (`f458056`) | **PASS** | `8/8` checks exact (`max_abs_diff = 0.000e+00`) | Bit-for-bit identical train/test bug IDs (`9,362` / `200`), groups (`7,358` / `59,060` rows), feature matrix `X`, labels `y`, ranked predictions/scores, Top-1/3/5 (`23.50%/42.50%/46.50%`), and MRR (`0.333941`) |
| **F. Thunderbird End-to-End Smoke Benchmark (`--skip-transformer`)** | Fresh public clone, `seed=42`, 2 runs from scratch | **PASS** | `40/40` built-in assertions each (`0` non-latency diffs) | Bit-for-bit identical across Run 1 & Run 2 and exact match to `results/canonical_results.json` (`37.00% / 0.4607` Hybrid SPW + LTR) |
| **G. Full 4-Dataset Computational Reproduction (incl. DistilRoBERTa fine-tuning)** | Not re-executed from a fresh public clone | **NOT REPRODUCED** | — | Requires >5 CPU hours across Eclipse, Firefox, Mozilla Core, and Thunderbird plus pre-cached pinned HF revisions |

---

## 2. Exact Pinned-Revision Enforcement & Complete `expected_meta` Validation

- **Canonical Latency Benchmark Pinned-Revision Enforcement (`scripts/run_latency_benchmark.py`):**
  - `validate_latency_expected_meta()` now enforces that `clf.model_name` is present in `PINNED_TRANSFORMER_REVISIONS` (`{"distilroberta-base": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"}`) and that `clf.revision` equals the exact documented pinned revision before loading any tokenizer or model weights.
  - Rejects `"main"`, tags, arbitrary 40-character SHAs, internally consistent unpinned `(revision, expected_meta["revision"])` pairs, and unsupported model names with `ValueError`, while continuing to allow `revision=None` to normalize to the documented pin and preserving generic `TransformerBugClassifier(..., revision=...)` support for non-canonical experiments.
- **New Pinned-Revision & Complete `expected_meta` Regression Tests (`test_model.py` — all 18 newly added tests PASS, verifying neither tokenizer nor model loaders are called on rejection):**
  - `LatencyTrPin: explicit documented pinned revision loads successfully`
  - `LatencyTrPin: revision='main' raises ValueError without calling loaders`
  - `LatencyTrPin: arbitrary 40-char SHA raises ValueError without calling loaders`
  - `LatencyTrPin: matching unpinned rev + expected_meta['revision'] raises ValueError without calling loaders`
  - `LatencyTrPin: unsupported model_name raises ValueError without calling loaders`
  - `LatencyTrIdentity: missing expected_meta key '<key>' raises ValueError without calling loaders` *(8 isolated tests covering all 8 keys in `REQUIRED_LATENCY_EXPECTED_KEYS`)*
  - `LatencyTrIdentity: invalid expected_meta (<case>) raises ValueError without calling loaders` *(11 isolated tests covering empty `model_name`, empty `revision`, non-positive/boolean `max_length`, empty `data_hash`, non-hex `train_bug_ids_hash`, zero/boolean `n_train`, zero/boolean `num_classes`, and invalid `class_ids_hash`)*

---

## 3. Fail-Closed Latency, Identity-Override & Post-Load Validation Summary

- **Identity-Override Prevention:** Both `TransformerBugClassifier.load()` and `validate_latency_expected_meta()` refuse `expected_meta` conflicts against `model_name`, `revision`, and `max_length` before invoking loaders.
- **Fail-Closed Latency Policy:** Returns `None` only when `clf_dir` does not exist or is empty; raises `ValueError` for partial/corrupted checkpoints or missing expected dataset identity (`11/11` `LatencyTrCache` tests PASS).
- **Isolated Post-Load Checks:** `5/5` isolated tokenizer checks and `4/4` isolated `model.config` checks all PASS and leave `clf.tokenizer is None and clf.model is None`.

---

## 4. Scientific Integrity & Reproducibility Classification

- **Scientific Integrity:** `git diff --stat 90fb3774..HEAD` confirms **zero modifications** to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
- **Reproducibility Classification:** **Partially reproducible** — All public CI checks (`10/10` steps on `0af7aba`), local `--unit-only` (`149/149`), local `--quick` (`162/162`), public artifact parity (`332/332`, `3` skips), two-isolated-directory LTR repeatability (`8/8` exact), and repeated Thunderbird `--skip-transformer` smoke runs (`2/2` bit-for-bit identical to canonical JSON) pass; the full 4-dataset benchmark including DistilRoBERTa fine-tuning has not yet been independently rerun from a clean public clone.
