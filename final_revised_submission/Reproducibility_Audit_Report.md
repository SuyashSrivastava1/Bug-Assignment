# End-to-End Reproducibility, Checkpoint Provenance & CI Audit Report (Access-2026-58588)

**Audit Date:** 2026-12-24  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Original Reproduction Code Commit SHA:** `0af7aba3799f941e184b0df208ef0c053a495128`  
**Evidence Verifier and Regression-Test Implementation Commit:** `8943a831d1531dde85ca692bd9900cc0612674f7`  
**CI Run Validating This Implementation Snapshot:** `https://github.com/SuyashSrivastava1/Bug-Assignment/actions/runs/51579415955` (**`completed` / `success`**, `11/11` steps on `8943a831d1531dde85ca692bd9900cc0612674f7`; supersedes run `51577338445` on `bef83e30263ea9251074e58988c9bbe2202e51f6` and run `51481954587` on original reproduction code commit `0af7aba3799f941e184b0df208ef0c053a495128`)  
**Live Branch-Head CI Status:** Inspect current runs independently at `https://github.com/SuyashSrivastava1/Bug-Assignment/actions`  
**Full Computational Reproduction Report:** [`Full_Computational_Reproduction_Report.md`](Full_Computational_Reproduction_Report.md)  
**Machine-Readable Evidence Bundle:** `final_revised_submission/repro_evidence_0af7aba/` (`SHA256SUMS.txt`)  
**Benchmark Environment:** `Windows-11-10.0.26300-SP0`, `Python 3.13.7`, CPU-only (`Intel64 Family 6 Model 170 Stepping 4`, `12` physical / `14` logical cores, **`15.45 GiB` / `16.59 GB` decimal RAM**)

> **Snapshot Scope Note:** This report records the fixed implementation verification snapshot at commit `8943a831d1531dde85ca692bd9900cc0612674f7` (CI run `51579415955`) and the separate full 4-dataset computational reproduction at original reproduction code commit `0af7aba3799f941e184b0df208ef0c053a495128`. Subsequent documentation-only commits do not alter the benchmark code, verification scripts, test suite, or evidence bundle validated in this snapshot.

---

## 1. Distinct Verification Scopes (Local Windows, Linux CI & Full Reproduction Reported Separately)

Ordinary GitHub Actions Linux CI passing (`11/11` steps) verifies imports, CLI startup, pinned revisions, checkpoint metadata validation, `--unit-only` tests, `--public-clone-only` artifact parity, and `scripts/verify_repro_evidence.py`; **ordinary CI does NOT execute the full 4-dataset benchmark or DistilRoBERTa fine-tuning**. Full 4-dataset computational reproduction was executed separately in an isolated local public clone at the original reproduction code commit `0af7aba3799f941e184b0df208ef0c053a495128` (distinct from subsequent verifier/test implementation commits such as `bef83e3` and `8943a83`).

| Verification Scope | Environment / Commit | Status | Passed / Failed / Skipped | Notes & Exact Skip Explanations |
| :--- | :--- | :---: | :---: | :--- |
| **A. GitHub Actions Linux CI** (`test_model.py --unit-only`, `verify_consistency.py --public-clone-only`, `verify_repro_evidence.py`, imports, CLI `--help`, pinned MiniLM/Tokenizer/Model revisions, metadata validation, Alkhazi strict-timestamp) | `ubuntu-latest`, Python 3.13, CPU PyTorch (implementation snapshot `8943a83`, run `51579415955`; original reproduction code commit `0af7aba`, run `51481954587`) | **PASS** | `11/11` steps (`0` fail): Linux CI `--unit-only` **`153 PASS / 0 FAIL / 7 SKIP`** (`Total=160`, incl. 10 `EvidencePDF` regression checks); `--public-clone-only` **`332 PASS / 0 FAIL / 3 SKIP`** (`Total=335`); `verify_repro_evidence.py` **`8/8` SHA-256 + `20,495` JSON + `5/5` PDF pairs PASS** | Compatible Linux CPU ranges. **7 Linux CI unit skips:** `6` Bugzilla corpus loader tests skipped because raw `data/bugzilla/` is gitignored + `1` Section 4 Eclipse accuracy benchmark skipped via `--unit-only`. **3 consistency skips:** `1` Group C local LaTeX sources + `2` Group D private `Response_to_Reviewers.docx`/`.pdf`. Step 11 (`scripts/verify_repro_evidence.py` at `8943a83`, run `51579415955`) verified all `8/8` `SHA256SUMS.txt` entries, `20,495` JSON comparisons (`8+8+37=53` numeric diffs), and all `5/5` tracked + bundled reproduced PDF pairs (raw SHA-256, binary/size flags, direct `/CreationDate`-stripped byte equality, page counts, extracted-text SHA-256, `rects`/`lines`/`curves`/`total` vector geometry, and `["CreationDate"]`-only metadata diffs). **Does not run the 4-dataset benchmark.** |
| **B. Local Unit & Regression Suite** (`python test_model.py --unit-only`) | Windows 11, Python 3.13.7 (snapshot `8943a83`) | **PASS** | `159 PASS / 0 FAIL / 1 SKIP` (`Total=160`) | Local Windows run (distinct from Linux CI `153/0/7`); includes the `6` local Bugzilla corpus loader tests and all `10` isolated `EvidencePDF` parity regression checks (only Section 4 accuracy skipped via `--unit-only`) |
| **C. Local Quick Eclipse LTR Evaluation** (`python test_model.py --quick`) | Windows 11, Python 3.13.7 (snapshot `8943a83`) | **PASS** | `172 PASS / 0 FAIL / 0 SKIP` (`Total=172`) | Isolated temp LTR trained strictly on `train_bugs` (`200`-bug Eclipse test: **Top-1 `23.50%`**, **Top-3 `42.50%`**, **Top-5 `46.50%`**, **MRR `0.3339`**); separate from canonical 4-dataset benchmark |
| **D. Local Public-Clone Consistency Verification** (`python scripts/verify_consistency.py --public-clone-only`) | Windows 11, Python 3.13.7 (snapshot `8943a83`) | **PASS** | `332 PASS / 0 FAIL / 3 SKIP` (`Total=335`) | Matches Linux CI counts identically (`3` skips: Group C local LaTeX sources + Group D private `.docx`/`.pdf`) |
| **E. Two-Isolated-Directory LTR Repeatability (`test_model.py --quick` protocol)** | Two independent `tempfile.TemporaryDirectory()` dirs (`f458056`) | **PASS** | `8/8` checks exact (`max_abs_diff = 0.000e+00`) | Bit-for-bit identical train/test bug IDs (`9,362` / `200`), groups (`7,358` / `59,060` rows), feature matrix `X`, labels `y`, ranked predictions/scores, Top-1/3/5 (`23.50%/42.50%/46.50%`), and MRR (`0.333941`) |
| **F. Full 4-Dataset Computational Reproduction (incl. DistilRoBERTa fine-tuning)** | Fresh isolated public clone on Windows 11 (original reproduction code commit `0af7aba`, `8h 45m 05s`, strict offline) | **SUBSTANTIALLY REPRODUCED** | `160/160` built-in checks (`EXIT=0`); `20,495` JSON entries reconciled (`19,100` exact, `53` Eclipse numeric diffs, `20` key-order, `8` schema additions, `1` schema omission, `1` timestamp diff, `1,266` latency diffs, `46` latency exact) | **Mozilla Core, Firefox, Thunderbird: `0` numeric diffs.** **Eclipse IDE:** `53` numeric diffs (`8` `single_split_test` + `8` `single_split_conditional_stage2` + `37` `single_split_significance`), confirmed via `historical_eclipse_meta.json` (`batch_size=32, max_length=64`) vs. `reproduced_eclipse_meta.json` (`batch_size=64, max_length=48`). See `Full_Computational_Reproduction_Report.md`. |

---

## 2. Exact Pinned-Revision Enforcement & Verification Coverage

- **Canonical Latency Benchmark Pinned-Revision Enforcement (`scripts/run_latency_benchmark.py`):**
  - `validate_latency_expected_meta()` enforces that `clf.model_name` is present in `PINNED_TRANSFORMER_REVISIONS` (`{"distilroberta-base": "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"}`) and that `clf.revision` equals the exact documented pinned revision before loading any tokenizer or model weights.
  - Rejects `"main"`, tags, arbitrary 40-character SHAs, internally consistent unpinned `(revision, expected_meta["revision"])` pairs, and unsupported model names with `ValueError`, while continuing to allow `revision=None` to normalize to the documented pin.
- **Identity-Override Prevention, Post-Load & PDF Parity Verification (`src/models/transformer_classifier.py`, `scripts/verify_repro_evidence.py`, `test_model.py`):**
  - Both `TransformerBugClassifier.load()` and `validate_latency_expected_meta()` refuse `expected_meta` conflicts against `model_name`, `revision`, and `max_length` before invoking loaders.
  - `5/5` isolated tokenizer checks, `4/4` isolated `model.config` checks, `11/11` fail-closed `LatencyTrCache` checks, `24/24` `LatencyTrIdentity` checks, `5/5` `LatencyTrPin` checks, and `10/10` isolated `EvidencePDF` parity regression checks all PASS.

---

## 3. Manuscript Table & Figure Parity Status (`pdf_latex_parity.json`)

- **Tracked Official Artifacts Preserved:** `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `Main_Manuscript.pdf`, and `Highlighted_Manuscript.pdf` remain **completely unmodified**.
- **Regenerated Table Parity:** `8/11` LaTeX tables match tracked files with `sha256_eq=True` (`0` diff lines); `tab_latency.tex` (`38` lines), `tab_baselines.tex` (`4` lines), and `tab_single_split_significance.tex` (`10` lines) reflect expected CPU timing variance and the Eclipse DistilRoBERTa provenance difference. Proposed replacement tables and diffs are staged separately in `final_revised_submission/proposed_eclipse_updates/` for review.
- **Regenerated PDF Parity (Auditable in `pdf_latex_parity.json` + Bundled `reproduced_figures/*.pdf`):** Raw binary and SHA-256 hashes differ for all 5 PDFs (`binary_exact_match=False`, `sha256_exact_match=False`) exclusively in Matplotlib's `/CreationDate` metadata (`differing_pdf_metadata_keys=["CreationDate"]`); direct normalized-byte equality (`binary_exact_match_after_stripping_creation_date`), `byte_size_match`, `page_count_match`, `extracted_text_exact_match`, and `vector_geometry_exact_match` are all **`True`** across all 5 figures and independently verified by `python scripts/verify_repro_evidence.py`.

---

## 4. Scientific Integrity & Reproducibility Classification

- **Scientific Integrity:** `git diff --stat 90fb3774..HEAD` confirms **zero modifications** to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
- **Reproducibility Classification:** **Substantially reproduced with documented numerical differences** — All four datasets and all experiments ran to completion (`EXIT=0`, `160/160` assertions) from a fresh public clone at original reproduction code commit `0af7aba3799f941e184b0df208ef0c053a495128`, reproducing Mozilla Core, Firefox, Thunderbird, and all non-DistilRoBERTa Eclipse results bit-for-bit, with all `53` Eclipse DistilRoBERTa numeric differences (`8` test + `8` conditional Stage-2 + `37` significance) accounted for and traced to historical checkpoint metadata.
