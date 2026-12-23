# End-to-End Reproducibility, Regression Testing & Deterministic Model Loading Audit (Access-2026-58588)

**Audit Date:** 2026-12-23  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Verified Public Commit SHA:** `3e3352cbbc1ddde08de496320388af6e1aaca484`  
**Environment:** `Windows-11-10.0.26300-SP0`, `Python 3.13.7`, CPU-only (`Intel Core Ultra 5 125U`, `16.59 GB RAM`)

---

## 1. Strict Offline Model Loading & Environment Pinning (Phases 1 & 2)

- **Defect Caught & Fixed:** In `sentence-transformers==2.7.0`, `SentenceTransformer.__init__()` does not accept `local_files_only=True`. Previously, `src/models/assigner.py` and `scripts/run_stage1_diagnostics.py` caught `TypeError`/`Exception` and silently retried `SentenceTransformer("all-MiniLM-L6-v2")` without offline enforcement.
- **Fix Applied:** Added `load_offline_sentence_transformer()` in `src/models/assigner.py` (reused by `scripts/run_stage1_diagnostics.py`), which resolves the local cache snapshot via `huggingface_hub.snapshot_download(repo_id=..., local_files_only=True)` before loading `SentenceTransformer(snapshot_dir)` and raises an actionable `FileNotFoundError` with exact `huggingface-cli download` commands if the cache is absent. `TransformerBugClassifier` enforces the same strict offline policy (`local_files_only=True`).
- **Pinned Environment Lock:** Added `requirements-lock.txt` pinning all tested package versions (`numpy==2.5.2`, `scipy==1.17.1`, `pandas==3.0.3`, `scikit-learn==1.8.0`, `xgboost==2.1.4`, `torch==2.13.0`, `transformers==4.57.6`, `sentence-transformers==2.7.0`, `shap==0.49.1`, `matplotlib==3.10.9`, `huggingface-hub==0.36.2`, `tokenizers==0.22.2`, `pdfplumber==0.11.10`, `python-docx==1.2.0`) and exact HuggingFace model revisions:
  - `sentence-transformers/all-MiniLM-L6-v2`: `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
  - `distilroberta-base`: `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`
  - Note: BM25 in `scripts/run_all_experiments.py` is implemented in pure NumPy/Python (`rank-bm25` is not required).

---

## 2. Fresh Public-Clone Import & Test Suite Execution (Phases 3, 4 & 5)

All checks below were executed inside a fresh clone of `https://github.com/SuyashSrivastava1/Bug-Assignment.git` at `3e3352cbbc1ddde08de496320388af6e1aaca484` (`%TEMP%\bug_assignment_e2e_clone`):

| Category / Command | Exit Code | Passed | Failed | Skipped | Not Executed | Runtime |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **7 Module & Script Imports** (`BugAssigner`, `LTRDataBuilder`, `AlkhaziLTRBaseline`, `TransformerBugClassifier`, `run_all_experiments`, `run_latency_benchmark`, `verify_consistency`) | `0` (all 7) | **7** | **0** | **0** | None | <10 s |
| `python test_model.py --unit-only` (unit, edge, scrubber, Eclipse CSV, 12 strict temporal-isolation tests incl. real `Alkhazi.train()` & `rank_test_bugs()`, 3 offline-loading tests) | `0` | **72** | **0** | **7** *(6 ignored `data/bugzilla/` + 1 `--unit-only`)* | Eclipse Section 4 accuracy | `22.16 s` |
| `python test_model.py --quick` (200-bug Eclipse Section 4 accuracy) | `1` | **79** | **6** | **6** *(ignored `data/bugzilla/`)* | None | `133.01 s` |
| `python test_model.py` (full 1,912-bug Eclipse Section 4 accuracy) | `1` | **78** | **7** | **6** *(ignored `data/bugzilla/`)* | None | `262.44 s` |
| `python scripts/verify_consistency.py --public-clone-only` | `0` | **332** | **0** | **3** *(Group C local LaTeX sources; Group D private `.docx`/`.pdf`)* | Full 4-repo `run_all_experiments.py` | ~15 s |

### Root-Cause Explanation of `test_model.py --quick` (6 FAIL) & Full `test_model.py` (7 FAIL)
- In a fresh public clone, `/models/` is ignored so `models/ltr_ranker.json` is not present. Section 4 of `test_model.py` checks `if ltr_model_path.exists(): assigner_eval.load_ltr_model(...)` and otherwise evaluates **untrained WSM-SPW** (`5.00%` Top-1 / `0.1854` MRR on 200-bug Eclipse; `2.35%` Top-1 / `0.1303` MRR on 1,912-bug Eclipse) against LTR-level accuracy assertions (`Top-1 > 15%`, `Top-3 > 30%`, `Top-5 > 40%`, `MRR > 0.15`, per-severity `> 10%/20%`). No test thresholds were weakened to mask this behavior.

### Strengthened Temporal-Isolation & Offline-Loading Regression Coverage (`test_model.py`)
- Replaced manual similarity masking in the Alkhazi test with spy instrumentation on the **real** `AlkhaziLTRBaseline.train()` and `AlkhaziLTRBaseline.rank_test_bugs()` methods, verifying that both paths apply their own strict `created_at < query_ts` mask, exclude equal-time and future-time bugs, exclude `closed_at == query_ts`, and produce identical outputs under both equal-time bug-ID orderings.
- Added 3 regression tests confirming `BugAssigner`, `TransformerBugClassifier.load()`, and `TransformerBugClassifier.fit()` raise `FileNotFoundError` when local cache/checkpoint files are missing.

---

## 3. Smoke Experiment Execution & Bit-for-Bit Determinism (Phases 6 & 7)

Executed twice from scratch inside the fresh public clone (`seed=42`, clearing `models/canonical_*.json`, `models/alkhazi_*.json`, and `results/canonical_checkpoint_thunderbird.json` between runs; never overwriting `results/canonical_results.json`):

- **Run 1 (`smoke_run_1.json`):** `python -u scripts/run_all_experiments.py --datasets thunderbird --skip-transformer --output-json smoke_run_1.json` → **`EXIT=0`**, `443.98 s` (`7.2 min`), **`40/40`** built-in consistency assertions passed.
- **Run 2 (`smoke_run_2.json`):** identical command from scratch → **`EXIT=0`**, `229.02 s` (`3.6 min`), **`40/40`** built-in consistency assertions passed.
- **Run 1 vs. Run 2 Determinism:** **`0` non-latency differences** — **100% bit-for-bit identical** across all single-split, adjacent validation, 5-fold CV, 9-variant ablation, TreeSHAP, Stage-2 conditional, sensitivity, prototype sensitivity, and paired bootstrap metrics/CIs/p-values.
- **Run 1 vs. Canonical `results/canonical_results.json["datasets"]["Thunderbird"]`:**
  - `Hybrid SPW + LTR (Proposed)`: `37.00% / 0.4607` (Run 1) == `37.00% / 0.4607` (Run 2) == `37.00% / 0.4607` (Canonical)
  - `Hybrid SPW + LTR + Recency`: `34.00% / 0.4513` (Run 1) == `34.00% / 0.4513` (Run 2) == `34.00% / 0.4513` (Canonical)
  - `WSM-SPW`: `24.50% / 0.3788` (Run 1) == `24.50% / 0.3788` (Run 2) == `24.50% / 0.3788` (Canonical)
  - `Alkhazi et al. (2020) [TF-IDF Pool]`: `31.50% / 0.4295` (Run 1) == `31.50% / 0.4295` (Run 2) == `31.50% / 0.4295` (Canonical)
  - Only expected difference: `--skip-transformer` removes the 2 DistilRoBERTa baselines from the Holm family (`11` vs. `13` single-split, `6` vs. `7` CV), shifting 2 Holm-adjusted Top-1 p-values by `0.0002–0.0003` while all raw metrics, folds, ablations, TreeSHAP values, and raw `p_boot` values are bit-for-bit identical.

---

## 4. Scientific Integrity & Reproducibility Classification (Phases 9 & 10)

- **Scientific Integrity:** Zero changes to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
- **CI Automation:** Added `.github/workflows/ci.yml` verifying imports, CLI startup, strict offline-loading & Alkhazi temporal-isolation checks, and `--public-clone-only` artifact parity on every push/PR (no weights or private files bundled).
- **Reproducibility Classification:** **Partially reproducible** — All source imports, unit/temporal-isolation/offline-loading tests (`72/72`), public artifact-parity checks (`332/332`, `3` skips), and the full Thunderbird `--skip-transformer` smoke benchmark (`2/2` runs bit-for-bit identical to each other and to `canonical_results.json`) succeed from a fresh public clone, while (i) full 4-repository execution including DistilRoBERTa fine-tuning on Eclipse, Firefox, and Mozilla Core was not re-executed inside the fresh clone due to CPU runtime (>1 hour + ~4 hours DistilRoBERTa), (ii) local HuggingFace caches must be pre-populated for offline execution, and (iii) `test_model.py` Section 4 requires a trained `models/ltr_ranker.json` to pass its LTR accuracy thresholds.
