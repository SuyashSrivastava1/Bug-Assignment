# End-to-End Reproducibility, CI Hardening & Deterministic Model Loading Audit (Access-2026-58588)

**Audit Date:** 2026-12-23  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Verified Live CI Commit SHA:** `ff5408e` (following clean-clone test verification at `bcdaf4fddfd14f543cd17f13e6ad99345b03b8ec`)  
**Live GitHub Actions CI Run:** `https://github.com/SuyashSrivastava1/Bug-Assignment/actions/runs/51421495288` (**`completed` / `success`**)  
**Environment:** `Windows-11-10.0.26300-SP0`, `Python 3.13.7`, CPU-only (`Intel Core Ultra 5 125U`, `16.59 GB RAM`)

---

## 1. GitHub Actions CI Hardening (Phases 1 & 4)

- **Root Causes Fixed:**
  1. `.github/workflows/ci.yml` previously had an unquoted `sentence-transformers>=2.7,<3.0` constraint that bash parsed as I/O redirection (`3.0: No such file or directory`).
  2. `psutil` (imported by `scripts/run_latency_benchmark.py`) was missing from `requirements.txt` and CI installation.
  3. The inline Alkhazi strict-timestamp CI check passed positional arguments to `Bug(...)` instead of keyword arguments (`module=`, `product=`, `created_at=`).
- **Fixes Applied:**
  - Upgraded CI to **Python 3.13**, CPU-only PyTorch (`--index-url https://download.pytorch.org/whl/cpu`), properly quoted version constraints (`sentence-transformers==2.7.0`, `xgboost==2.1.4`, `psutil>=5.9,<8.0`, etc.), and pip dependency caching.
  - Added automated CI verification for all 7 model/script imports, CLI `--help` startup, pinned HuggingFace revision enforcement, strict offline-loading `FileNotFoundError` behavior, real `AlkhaziLTRBaseline.train()` / `rank_test_bugs()` strict-timestamp isolation, and `scripts/verify_consistency.py --public-clone-only`.
- **Live CI Result:** Run `51421495288` (`https://github.com/SuyashSrivastava1/Bug-Assignment/actions/runs/51421495288`) completed with **`conclusion: success`** across all 9 workflow steps on `ubuntu-latest` (no local model weights or private submission files required).

---

## 2. Exact Pinned Model Revisions & Complete Dependency Lock (Phases 2 & 5)

- **Pinned Revisions Enforced in Code (Zero Silent Network Fallback):**
  - `src/models/assigner.py` (`PINNED_SENTENCE_TRANSFORMER_REVISIONS` + `load_offline_sentence_transformer()`): passes `revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"` and `local_files_only=True` directly to `huggingface_hub.snapshot_download()` for `sentence-transformers/all-MiniLM-L6-v2` (works on `sentence-transformers==2.7.0` and `3.x+`), raising an actionable `FileNotFoundError` with exact `huggingface-cli download ... --revision ...` commands when the cache is absent. Reused by `scripts/run_stage1_diagnostics.py`.
  - `src/models/transformer_classifier.py` (`PINNED_TRANSFORMER_REVISIONS`): defaults `revision="fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"` for `distilroberta-base` and passes `revision=self.revision, local_files_only=True` to both `AutoTokenizer.from_pretrained()` and `AutoModelForSequenceClassification.from_pretrained()` in `fit()`, while `load()` strictly reads from the local fine-tuned checkpoint directory.
- **Complete Transitive Environment Lock (`requirements-lock.txt`):**
  - Regenerated from `python -m pip freeze` in the verified `Python 3.13.7` CPU-only environment (`104` pinned direct and transitive packages, including `numpy==2.5.2`, `scipy==1.17.1`, `pandas==3.0.3`, `scikit-learn==1.8.0`, `xgboost==2.1.4`, `torch==2.13.0`, `transformers==4.57.6`, `sentence-transformers==2.7.0`, `huggingface-hub==0.36.2`, `tokenizers==0.22.2`, `shap==0.49.1`, `matplotlib==3.10.9`, `psutil==7.2.2`, `pdfplumber==0.11.10`, `python-docx==1.2.0`), with explicit CPU PyTorch index notes and pinned HuggingFace commit hashes.

---

## 3. Fresh Public-Clone Test Suite & Verification Results (Phase 3)

All checks below were executed inside a fresh clone of `https://github.com/SuyashSrivastava1/Bug-Assignment.git` (`bcdaf4fddfd14f543cd17f13e6ad99345b03b8ec`, `%TEMP%\bug_assignment_final_clone`):

| Category / Command | Exit Code | Passed | Failed | Skipped | Runtime | Key Metrics / Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Live GitHub Actions CI** (`ff5408e`, run `51421495288`) | `0` | **9/9 steps** | **0** | **0** | ~2.5 min | Imports, CLI `--help`, pinned revisions, offline loading, Alkhazi strict-timestamp, `--public-clone-only` |
| `python test_model.py --unit-only` | `0` | **76** | **0** | **7** *(6 ignored `data/bugzilla/` + 1 `--unit-only`)* | `8.90 s` | Includes 4 pinned-revision tests, 3 offline-loading tests, and 12 strict temporal-isolation tests (incl. real `Alkhazi.train()` & `rank_test_bugs()`) |
| `python test_model.py --quick` | `0` | **89** | **0** | **6** *(ignored `data/bugzilla/`)* | `61.12 s` | Temporary LTR trained strictly on chronological `train_bugs` (`200`-bug Eclipse test: **Top-1 `23.50%`**, **Top-3 `42.50%`**, **Top-5 `46.50%`**, **MRR `0.3339`**) |
| `python test_model.py` (full) | `0` | **89** | **0** | **6** *(ignored `data/bugzilla/`)* | `139.55 s` | Temporary LTR trained strictly on chronological `train_bugs` (`1,912`-bug Eclipse test: **Top-1 `21.97%`**, **Top-3 `42.31%`**, **Top-5 `47.86%`**, **MRR `0.3255`**) |
| `python scripts/verify_consistency.py --public-clone-only` | `0` | **332** | **0** | **3** *(untracked local LaTeX sources & private `.docx`/`.pdf`)* | ~15 s | Verifies `canonical_results.json` vs. `tables/*.tex`, `figures/*.pdf`, `README.md`, `Main_Manuscript.pdf`, `Highlighted_Manuscript.pdf`, and Python imports |

### Resolution of Fresh-Clone `test_model.py` Failures (Zero Threshold Weakening)
- Previously, because `/models/` is gitignored, `test_model.py` Section 4 silently fell back to untrained WSM-SPW (`5.00%` Top-1 on `--quick`; `2.35%` Top-1 on full) when `models/ltr_ranker.json` was missing, causing 6–7 assertion failures.
- **Fix Applied:** Section 4 of `test_model.py` now sorts Eclipse bugs strictly chronologically by `(b.created_at, str(b.id))`, builds strictly-prior `train_devs` via `build_developers_for_subset(train_bugs, ...)`, loads `models/ltr_ranker.json` if present, and otherwise trains a temporary XGBoost LambdaMART model strictly on `train_bugs` inside `tempfile.TemporaryDirectory()` (zero test-set leakage, zero repository mutations). All original accuracy thresholds (`Top-1 > 15%`, `Top-3 > 30%`, `Top-5 > 40%`, `MRR > 0.15`, per-severity `> 10%/20%`) remain completely unchanged and pass in both `--quick` and full modes.

---

## 4. Smoke Experiment Determinism (Previously Verified in Clean Clone)

Executed twice from scratch on Thunderbird (`seed=42`, `python -u scripts/run_all_experiments.py --datasets thunderbird --skip-transformer`):
- **Run 1 (`443.98 s`) vs. Run 2 (`229.02 s`):** `EXIT=0` on both, `40/40` built-in consistency assertions passed, **`0` non-latency differences** (100% bit-for-bit identical across all metrics, folds, ablations, TreeSHAP values, and bootstrap CIs/p-values).
- **Exact Match to `results/canonical_results.json`:** `Hybrid SPW + LTR` (`37.00% / 0.4607`), `Hybrid SPW + LTR + Recency` (`34.00% / 0.4513`), `WSM-SPW` (`24.50% / 0.3788`), and `Alkhazi et al. (2020) [TF-IDF Pool]` (`31.50% / 0.4295`) match canonical JSON verbatim.

---

## 5. Scientific Integrity & Reproducibility Classification (Phases 6 & 7)

- **Scientific Integrity:** `git diff --stat 90fb3774..HEAD` confirms **zero modifications** to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
- **Reproducibility Classification:** **Partially reproducible** — All public CI checks (`9/9` steps), source imports, pinned-revision/offline-loading/temporal-isolation unit tests (`76/76`), fresh-clone `--quick` and full `test_model.py` LTR evaluations (`89/89` each, `0` failures, original thresholds preserved), public artifact-parity checks (`332/332`, `3` skips), and repeated Thunderbird `--skip-transformer` end-to-end runs (`2/2` bit-for-bit identical to canonical JSON) succeed from a fresh public clone; however, (i) full 4-repository re-execution including DistilRoBERTa fine-tuning across Eclipse, Firefox, and Mozilla Core was not re-executed inside the fresh clone due to CPU runtime (>5 hours total), and (ii) offline execution requires pre-populating the local HuggingFace cache at the two pinned commit revisions.
