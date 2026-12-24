# End-to-End Reproducibility, Checkpoint Provenance & CI Audit Report (Access-2026-58588)

**Audit Date:** 2026-12-24  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Latest Verified Code Commit SHA:** `0af7aba3799f941e184b0df208ef0c053a495128`  
**Latest Completed Successful GitHub Actions CI Run:** `https://github.com/SuyashSrivastava1/Bug-Assignment/actions/runs/51481954587` (**`completed` / `success`**, `10/10` steps on `0af7aba3799f941e184b0df208ef0c053a495128`; supersedes completed successful run `51480264358` on `20c30d122937359cd46377541c167fe32baa5b3b` and run `51479300578` on `9f2f05b7ae0243145a1f681e260b7aa13995f117`)  
**Full Computational Reproduction Report:** [`Full_Computational_Reproduction_Report.md`](Full_Computational_Reproduction_Report.md)  
**Machine-Readable Evidence Bundle:** `final_revised_submission/repro_evidence_0af7aba/` (`SHA256SUMS.txt`)  
**Benchmark Environment:** `Windows-11-10.0.26300-SP0`, `Python 3.13.7`, CPU-only (`Intel64 Family 6 Model 170 Stepping 4`, `12` physical / `14` logical cores, `15.45 GB RAM`)

---

## 1. Distinct Verification Scopes (Local Windows, Linux CI & Full Reproduction Reported Separately)

Ordinary GitHub Actions Linux CI passing (`10/10` steps) verifies imports, CLI startup, pinned revisions, checkpoint metadata validation, `--unit-only` tests, and `--public-clone-only` artifact parity; **ordinary CI does NOT execute the full 4-dataset benchmark or DistilRoBERTa fine-tuning**. Full 4-dataset computational reproduction was executed separately in an isolated local public clone at `0af7aba3799f941e184b0df208ef0c053a495128`.

| Verification Scope | Environment / Commit | Status | Passed / Failed / Skipped | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **A. GitHub Actions Linux CI** (imports, CLI `--help`, pinned MiniLM/Tokenizer/Model revisions, Transformer metadata validation, Alkhazi strict-timestamp, pinned-MiniLM `test_model.py --unit-only`, `--public-clone-only`) | `ubuntu-latest`, Python 3.13, CPU PyTorch (`0af7aba`, run `51481954587`) | **PASS** | `10/10` steps (`0` fail) | Compatible Linux CPU ranges (does not force Windows-only `requirements-lock.txt` wheels); in CI without ignored `data/bugzilla/`, the 6 Bugzilla corpus loader tests skip cleanly. **Does not run the 4-dataset benchmark.** |
| **B. Local Unit & Regression Suite** (`python test_model.py --unit-only`) | Windows 11, Python 3.13.7 (`0af7aba`) | **PASS** | `149 PASS / 0 FAIL / 1 SKIP` (`Total=150`) | Covers models, SPW, scrubber, Eclipse CSV, Bugzilla corpus (6 tests), 12 strict-timestamp tests, 5 pinned-revision tests, 3 offline-load tests, stale-LTR rejection, 12 canonical Transformer cache tests, 5 isolated tokenizer tests, 4 isolated model-config tests, 11 fail-closed latency checkpoint tests, 24 identity & `expected_meta` validation tests, 5 pinned-revision latency tests, and 4 metadata/hash tests |
| **C. Local Quick Eclipse LTR Evaluation** (`python test_model.py --quick`) | Windows 11, Python 3.13.7 (`0af7aba`) | **PASS** | `162 PASS / 0 FAIL / 0 SKIP` (`Total=162`) | Isolated temp LTR trained strictly on `train_bugs` (`200`-bug Eclipse test: **Top-1 `23.50%`**, **Top-3 `42.50%`**, **Top-5 `46.50%`**, **MRR `0.3339`**); separate from canonical 4-dataset benchmark |
| **D. Public-Clone Consistency Verification** (`python scripts/verify_consistency.py --public-clone-only`) | Windows 11, Python 3.13.7 (`0af7aba`) | **PASS** | `332 PASS / 0 FAIL / 3 SKIP` (`Total=335`) | Verifies `canonical_results.json` vs. `tables/*.tex`, `figures/*.pdf`, `README.md`, tracked PDFs, and Python model imports |
| **E. Two-Isolated-Directory LTR Repeatability (`test_model.py --quick` protocol)** | Two independent `tempfile.TemporaryDirectory()` dirs (`f458056`) | **PASS** | `8/8` checks exact (`max_abs_diff = 0.000e+00`) | Bit-for-bit identical train/test bug IDs (`9,362` / `200`), groups (`7,358` / `59,060` rows), feature matrix `X`, labels `y`, ranked predictions/scores, Top-1/3/5 (`23.50%/42.50%/46.50%`), and MRR (`0.333941`) |
| **F. Full 4-Dataset Computational Reproduction (incl. DistilRoBERTa fine-tuning)** | Fresh isolated public clone on Windows 11 (`0af7aba`, `8h 45m 05s`, strict offline) | **SUBSTANTIALLY REPRODUCED** | `160/160` built-in checks (`EXIT=0`); `19,100/19,173` deterministic leaves exact | **Mozilla Core, Firefox, Thunderbird: 0 numeric diffs.** **Eclipse IDE:** 53 numeric diffs on DistilRoBERTa (`±0.50 pp` Top-1, `+0.0028`/`+0.0078` MRR, Cand. MRR `p_holm` `0.0036` → `0.0114`) traced to historical `batch_size=32, max_length=64` checkpoint reuse vs. `batch_size=64, max_length=48` fresh training. See `Full_Computational_Reproduction_Report.md`. |

---

## 2. Exact Pinned-Revision Enforcement & Complete `expected_meta` Validation

- **Canonical Latency Benchmark Pinned-Revision Enforcement (`scripts/run_latency_benchmark.py`):**
  - `validate_latency_expected_meta()` enforces that `clf.model_name` is present in `PINNED_TRANSFORMER_REVISIONS` (`{"distilroberta-base": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"}`) and that `clf.revision` equals the exact documented pinned revision before loading any tokenizer or model weights.
  - Rejects `"main"`, tags, arbitrary 40-character SHAs, internally consistent unpinned `(revision, expected_meta["revision"])` pairs, and unsupported model names with `ValueError`, while continuing to allow `revision=None` to normalize to the documented pin.
- **Identity-Override Prevention & Post-Load Validation (`src/models/transformer_classifier.py`, `test_model.py`):**
  - Both `TransformerBugClassifier.load()` and `validate_latency_expected_meta()` refuse `expected_meta` conflicts against `model_name`, `revision`, and `max_length` before invoking loaders.
  - `5/5` isolated tokenizer checks, `4/4` isolated `model.config` checks, `11/11` fail-closed `LatencyTrCache` checks, `24/24` `LatencyTrIdentity` checks, and `5/5` `LatencyTrPin` checks all PASS.

---

## 3. Manuscript Table & Figure Parity Status

- **Tracked Official Artifacts Preserved:** `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `Main_Manuscript.pdf`, and `Highlighted_Manuscript.pdf` remain **completely unmodified**.
- **Regenerated Table Parity:** `8/11` LaTeX tables match tracked files with `sha256_eq=True` (`0` diff lines); `tab_latency.tex` (`38` lines), `tab_baselines.tex` (`4` lines), and `tab_single_split_significance.tex` (`10` lines) reflect expected CPU timing variance and the Eclipse DistilRoBERTa provenance difference. Proposed replacement tables and diffs are staged separately in `final_revised_submission/proposed_eclipse_updates/` for review.
- **Regenerated PDF Parity:** All 5 PDFs match file sizes, extracted text, and vector geometry counts, with expected `/CreationDate` header binary/SHA-256 differences.

---

## 4. Scientific Integrity & Reproducibility Classification

- **Scientific Integrity:** `git diff --stat 90fb3774..HEAD` confirms **zero modifications** to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
- **Reproducibility Classification:** **Substantially reproduced with documented numerical differences** — All four datasets and all experiments ran to completion (`EXIT=0`, `160/160` assertions) from a fresh public clone at `0af7aba3799f941e184b0df208ef0c053a495128`, reproducing Mozilla Core, Firefox, Thunderbird, and all non-DistilRoBERTa Eclipse results bit-for-bit, with the sole deterministic discrepancy (Eclipse DistilRoBERTa) confirmed via original checkpoint metadata and documented with proposed review tables.
