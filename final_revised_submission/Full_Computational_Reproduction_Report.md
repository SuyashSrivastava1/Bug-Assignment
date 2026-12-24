# Full 4-Dataset Computational Reproduction Report (Access-2026-58588)

**Reproduction Date:** 2026-12-24  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Exact Code Commit SHA:** `0af7aba3799f941e184b0df208ef0c053a495128`  
**Final Reproducibility Classification:** **Substantially reproduced with documented numerical differences**  
**Machine-Readable Evidence Bundle:** `final_revised_submission/repro_evidence_0af7aba/` (with SHA-256 manifest `SHA256SUMS.txt`)  
**Proposed Eclipse Table Updates (Review Only):** `final_revised_submission/proposed_eclipse_updates/`

---

## 1. Isolated Reproduction Environment

Executed locally on Windows from a fresh public clone (`%TEMP%\bug_assignment_full_repro_0af7aba`) at detached HEAD `0af7aba3799f941e184b0df208ef0c053a495128` with an isolated HuggingFace cache (`%TEMP%\hf_cache_repro_0af7aba`), zero reused local checkpoints, and strict offline execution (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).

> **Note:** Ordinary GitHub Actions Linux CI (`ubuntu-latest`) verifies imports, CLI startup, pinned revisions, checkpoint metadata validation, `--unit-only` tests, and `--public-clone-only` artifact parity; CI does **not** execute this 8.75-hour 4-dataset computational reproduction.

| Property | Recorded Value (`environment_manifest.json`) |
| :--- | :--- |
| **Git Commit SHA** | `0af7aba3799f941e184b0df208ef0c053a495128` |
| **OS** | `Windows-11-10.0.26300-SP0` |
| **CPU** | `Intel64 Family 6 Model 170 Stepping 4, GenuineIntel` (`12` physical / `14` logical cores) |
| **RAM** | `15.45 GB` |
| **Python** | `3.13.7` |
| **PyTorch** | `2.13.0+cpu` (`cuda_available: false`) |
| **Transformers / SentenceTransformers / HF Hub** | `4.57.6` / `2.7.0` / `0.36.2` |
| **NumPy / SciPy / pandas / scikit-learn / XGBoost** | `2.5.2` / `1.17.1` / `3.0.3` / `1.8.0` / `2.1.4` |
| **Matplotlib / SHAP (installed)** | `3.10.9` / `0.49.1` *(Note: `import shap` raises `ImportError: Numba needs NumPy 2.4 or less. Got NumPy 2.5.`; `scripts/run_all_experiments.py` does not import `shap` and computes exact TreeSHAP via XGBoost's native `pred_interactions=True`)* |

---

## 2. Dataset Availability & Split Accounting (`src/evaluation/dataset_utils.py`)

All four canonical datasets are present in the fresh public clone. Per `load_canonical_split()` in `src/evaluation/dataset_utils.py`:
- **Main single-split evaluation:** `train_bugs = resolvable[:-n_test]` and `test_bugs = resolvable[-n_test:]` (`len(train_bugs) + len(test_bugs) == total_clean_bugs`).
- **Adjacent validation evaluation:** `val_bugs = resolvable[-(n_test + n_val):-n_test]` and `train_sub_bugs = resolvable[:-(n_test + n_val)]`. **The 200 validation bugs are strictly contained inside `train_bugs`** (`len(train_sub_bugs) + len(val_bugs) == len(train_bugs)`) and must **not** be added to `total_clean_bugs` twice.

| Dataset | Source File | Total Clean Bugs | Main Split (`train_bugs` / `test_bugs`) | Adjacent Validation (`train_sub_bugs` / `val_bugs`) | Train Dev Classes *(Total)* | `data_hash` / `val_data_hash` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Eclipse IDE** | `data/eclipse/final dataset for work ecllipse.csv` | `9,562` | `9,362 / 200` | `9,162 / 200` | `167` *(187)* | `e6fddaaea959` / `b10a518672ab` |
| **Mozilla Firefox** | `data/mozilla_firefox/mozilla_firefox.csv` | `9,589` | `9,389 / 200` | `9,189 / 200` | `840` *(847)* | `a409988f1cd9` / `7bbc9da95fa3` |
| **Mozilla Core** | `data/mozilla_core/mozilla_core.csv` | `50,840` | `50,640 / 200` | `50,440 / 200` | `1,996` *(2,000)* | `ee5532286eeb` / `83e05448b48e` |
| **Thunderbird** | `data/thunderbird/thunderbird.csv` | `2,909` | `2,709 / 200` | `2,509 / 200` | `326` *(339)* | `d0cb141a391c` / `c7fbacf103a9` |

Full chronological UTC boundaries and SHA-256 `train_bug_ids_hash` / `class_ids_hash` fingerprints are published in `final_revised_submission/repro_evidence_0af7aba/dataset_fingerprint_manifest.json`.

---

## 3. Exact Pinned Pretrained Revisions & Published Evidence Bundle

- **Pinned Revisions Used (Isolated HF Cache, `max_workers=1`):**
  - `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
  - `distilroberta-base` @ `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`
- **Command Executed:**
  ```powershell
  python -u scripts/run_all_experiments.py --output-json results/reproduced_canonical_results.json
  ```
- **Published Evidence Files (`final_revised_submission/repro_evidence_0af7aba/`, verified in `SHA256SUMS.txt`):**
  - `full_repro_0af7aba.log.gz` (compressed original 1,181,002-byte execution log; uncompressed SHA-256 recorded in `environment_manifest.json`)
  - `reproduced_canonical_results.json` (833,788 bytes)
  - `json_comparison_report.json` (complete 19,173-leaf machine-readable comparison)
  - `pdf_latex_parity.json` (binary + SHA-256 parity for all 5 PDFs and 11 LaTeX tables)
  - `dataset_fingerprint_manifest.json` & `environment_manifest.json`
  - `historical_eclipse_meta.json` & `reproduced_eclipse_meta.json`

---

## 4. Execution Status, Runtime & Machine-Readable JSON Comparison

- **Runtime:** `31,505.18 s` (`524.7 min` / `8 h 45 m 05 s`, `2026-12-24T01:39:29Z` → `10:24:34Z`), **`EXIT_CODE=0`**, **`160/160` built-in consistency checks PASSED** (`40/40` per dataset).
- **Verified JSON Leaf Counts (`json_comparison_report.json`):**
  - **Deterministic leaves compared:** **`19,173`** (`19,100` exact matches, **`53` deterministic numeric diffs**, `20` deterministic key-order entries in `single_split_holm_family_keys` + `9` schema additions = `29` schema/key-order entries).
  - **Environment/latency leaves compared:** **`1,313`** (`1,267` expected CPU timing differences).
  - **Non-Eclipse datasets (Mozilla Firefox, Mozilla Core, Thunderbird):** **`0` deterministic numeric differences** across all single-split models, adjacent validation split, 5-fold CV (including Thunderbird DistilRoBERTa CV), 9-variant ablations, TreeSHAP, sensitivity sweeps, and significance tests.

| Dataset | Model (Single-Split Test, `N=200`) | Published (Top-1 / Top-3 / Top-5 / MRR) | Reproduced (Top-1 / Top-3 / Top-5 / MRR) | Exact Match? |
| :--- | :--- | :---: | :---: | :---: |
| **Eclipse IDE** | Hybrid SPW + LTR (Proposed) | `23.50 / 42.50 / 46.50 / 0.3339` | `23.50 / 42.50 / 46.50 / 0.3339` | **EXACT** |
| **Eclipse IDE** | Hybrid SPW + LTR + Recency | `25.00 / 43.50 / 47.00 / 0.3441` | `25.00 / 43.50 / 47.00 / 0.3441` | **EXACT** |
| **Eclipse IDE** | Alkhazi et al. (2020) [TF-IDF Pool] | `30.50 / 42.50 / 47.00 / 0.3811` | `30.50 / 42.50 / 47.00 / 0.3811` | **EXACT** |
| **Eclipse IDE** | DistilRoBERTa (Cand. Space) | `17.50 / 32.50 / 43.50 / 0.2705` | `18.00 / 34.50 / 43.00 / 0.2783` | **DIFF** (`+0.50 pp / +0.0078`) |
| **Eclipse IDE** | DistilRoBERTa (Full Pool) | `16.00 / 26.50 / 36.00 / 0.2617` | `15.50 / 28.50 / 35.00 / 0.2645` | **DIFF** (`-0.50 pp / +0.0028`) |
| **Mozilla Firefox** | Hybrid SPW + LTR / DistilRoBERTa Cand. | `31.50 / 0.4261` \| `26.50 / 0.3610` | `31.50 / 0.4261` \| `26.50 / 0.3610` | **EXACT** |
| **Mozilla Core** | Hybrid SPW + LTR / DistilRoBERTa Cand. | `27.50 / 0.3606` \| `21.00 / 0.3044` | `27.50 / 0.3606` \| `21.00 / 0.3044` | **EXACT** |
| **Thunderbird** | Hybrid SPW + LTR / DistilRoBERTa Cand. | `37.00 / 0.4607` \| `27.50 / 0.3873` | `37.00 / 0.4607` \| `27.50 / 0.3873` | **EXACT** |

---

## 5. Confirmed Root Cause of Eclipse DistilRoBERTa Difference & Proposed Updates

- **Confirmed via Historical Checkpoint Metadata (`historical_eclipse_meta.json` vs. `reproduced_eclipse_meta.json`):**
  - The original workspace's `models/transformer_clf_eclipse/meta.json` was trained at **`batch_size=32`** (`max_length=64` from `run_baselines.py`; `epoch_losses = [3.2559, 2.1669, 1.9255, 1.7692, 1.6637]`) and had been reused by the former `data_hash`-only shortcut in `run_all_experiments.py`.
  - In the fresh `0af7aba` clone (with the bypass removed), `run_all_experiments.py` trained Eclipse DistilRoBERTa from scratch at **`batch_size=64, max_length=48`** (`epoch_losses = [3.5425, 2.3207, 2.0592, 1.9132, 1.8262]`). On Mozilla Firefox, both runs used `batch_size=64, max_length=48` and produced identical epoch losses (`[5.6877, 4.6315, 4.3885]`) and identical test metrics.
- **Holm-Adjusted MRR $p$-value Shift (`0.0036` → `0.0114`):** In the 13-comparison Holm-Bonferroni family, `DistilRoBERTa (Cand. Space)` MRR raw $p$ shifted from `0.0006` to `0.0019` (step-down rank 8, multiplier `6`), giving `p_holm = 0.0114` (`*`, $<0.05$) instead of `0.0036` (`\dagger`, $<0.01$). Qualitative conclusions are unchanged.
- **Proposed Tables (Separate Review Folder — Official Artifacts Untouched):** Replacement `tab_baselines.tex`, `tab_single_split_significance.tex`, unified diffs, and full analysis are staged in `final_revised_submission/proposed_eclipse_updates/`.

---

## 6. True Binary & SHA-256 PDF / LaTeX Parity (`pdf_latex_parity.json`)

- **PDF Figures (`figures/*.pdf`, 5 files):** All 5 regenerated PDFs match tracked file sizes (`19,897 B`, `61,795 B`, `24,415 B`, `27,133 B`, `30,578 B`) and have **100% identical extracted text and vector geometry counts** (`pdfplumber`: `[154]`, `[216]`, `[46]`, `[36]`, `[249]`), **but raw binary and SHA-256 comparisons are NOT identical (`binary_eq=False`, `sha256_eq=False`)** because Matplotlib embeds `/CreationDate` timestamps in PDF headers.
- **LaTeX Tables (`tables/*.tex`, 11 files):**
  - **8/11 exact SHA-256 & line-for-line match (`diff_lines=0`):** `tab_ablation.tex`, `tab_conditional_stage2.tex`, `tab_cv_significance.tex`, `tab_main_results.tex`, `tab_sensitivity.tex`, `tab_shap.tex`, `tab_temporal_cv.tex`, `tab_temporal_cv_top35.tex`.
  - **3/11 expected diffs:** `tab_latency.tex` (`38` lines, CPU timing variance), `tab_baselines.tex` (`4` lines, Eclipse DistilRoBERTa), `tab_single_split_significance.tex` (`10` lines, Eclipse DistilRoBERTa + Holm step-down).

---

## 7. Final Verification Suite (Reported Separately)

- `python test_model.py --unit-only`: **`149` Passed / `0` Failed / `1` Skipped** (`Total=150`, `EXIT=0`)
- `python test_model.py --quick`: **`162` Passed / `0` Failed / `0` Skipped** (`Total=162`, `EXIT=0`)
- `python scripts/verify_consistency.py --public-clone-only`: **`332` Passed / `0` Failed / `3` Skipped** (`Total=335`, `EXIT=0`)
- **Scientific Artifact Integrity:** Zero modifications to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
