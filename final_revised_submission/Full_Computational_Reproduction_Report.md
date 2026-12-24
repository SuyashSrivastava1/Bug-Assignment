# Full 4-Dataset Computational Reproduction Report (Access-2026-58588)

**Reproduction Date:** 2026-12-24  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Reproduction Code Commit SHA:** `0af7aba3799f941e184b0df208ef0c053a495128`  
**Final Reproducibility Classification:** **Substantially reproduced with documented numerical differences**  
**Machine-Readable Evidence Bundle:** `final_revised_submission/repro_evidence_0af7aba/` (SHA-256 manifest: `SHA256SUMS.txt`)  
**Proposed Eclipse Table Updates (Review Only):** `final_revised_submission/proposed_eclipse_updates/`

---

## 1. Isolated Reproduction Environment

Executed locally on Windows from a fresh public clone (`%TEMP%\bug_assignment_full_repro_0af7aba`) at detached HEAD `0af7aba3799f941e184b0df208ef0c053a495128` with an isolated HuggingFace cache (`%TEMP%\hf_cache_repro_0af7aba`), zero reused local checkpoints, and strict offline execution (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).

> **Note:** Ordinary GitHub Actions Linux CI (`ubuntu-latest`) verifies imports, CLI startup, pinned revisions, checkpoint metadata validation, `--unit-only` tests, and `--public-clone-only` artifact parity; CI does **not** execute this 8.75-hour 4-dataset computational reproduction.

| Property | Recorded Value (`environment_manifest.json`) |
| :--- | :--- |
| **Reproduction Code Commit SHA** | `0af7aba3799f941e184b0df208ef0c053a495128` |
| **OS** | `Windows-11-10.0.26300-SP0` |
| **CPU** | `Intel64 Family 6 Model 170 Stepping 4, GenuineIntel` (`12` physical / `14` logical cores) |
| **RAM** | **`15.45 GiB` (`16.59 GB` decimal; `16,587,612,160` bytes)** |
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
- **Published Evidence Files (`final_revised_submission/repro_evidence_0af7aba/`, all 8 committed LF/binary Git objects verified in `SHA256SUMS.txt` and enforced by `.gitattributes` + `scripts/verify_repro_evidence.py`):**
  - `full_repro_0af7aba.log.gz` (`93,793` committed bytes; compressed original `1,181,002`-byte execution log; uncompressed SHA-256 recorded in `environment_manifest.json`)
  - `reproduced_canonical_results.json` (`805,373` committed LF Git-object bytes; `833,788` bytes under Windows CRLF prior to `.gitattributes` `eol=lf` normalization—an exact `28,415`-byte `\r` newline difference)
  - `json_comparison_report.json` (`6,750,531` committed LF bytes; programmatically reconciled `20,495`-entry comparison)
  - `pdf_latex_parity.json` (`12,447` committed LF bytes; auditable binary, SHA-256, `/CreationDate`-stripped, extracted-text, page-count, and vector-geometry parity against official `figures/*.pdf` and bundled `reproduced_figures/*.pdf`)
  - `dataset_fingerprint_manifest.json` (`4,063` committed bytes) & `environment_manifest.json` (`988` committed bytes)
  - `historical_eclipse_meta.json` (`287` committed bytes) & `reproduced_eclipse_meta.json` (`1,232` committed bytes)
  - `reproduced_figures/*.pdf` (all 5 regenerated PDF figures bundled separately for independent public verification without modifying official `figures/*.pdf`)

---

## 4. Programmatically Reconciled JSON Comparison (`json_comparison_report.json`)

- **Runtime:** `31,505.18 s` (`524.7 min` / `8 h 45 m 05 s`, `2026-12-24T01:39:29Z` → `10:24:34Z`), **`EXIT_CODE=0`**, **`160/160` built-in consistency checks PASSED** (`40/40` per dataset).
- **Exact Classification Reconciliation Across All `20,495` Entries in `all_comparisons`:**

| Comparison Category | Classification Label | Count | Notes |
| :--- | :--- | :---: | :--- |
| **Deterministic Data Leaves (`19,173`)** | `deterministic_exact_match` | `19,100` | Bit-for-bit identical leaves |
| | `deterministic_numeric_diff` | `53` | Exclusively Eclipse DistilRoBERTa (`8 + 8 + 37 = 53`; see Section 5) |
| | `schema_or_key_order_diff` | `20` | List ordering in `single_split_holm_family_keys` (Firefox `10`, Thunderbird `10`) |
| **Structural Schema Comparisons (`9`)** | `schema_key_addition` | `8` | 4 validation-sweep keys added on Firefox + 4 on Thunderbird |
| | `schema_key_omission` | `1` | `metadata.dataset_provenance` (audit-only metadata absent in fresh output) |
| **Environment & Timestamp Leaves (`1,313`)** | `timestamp_or_hardware_metadata` | `1` | `metadata.generated_at` |
| | `environment_latency_diff` | `1,266` | Expected CPU wall-clock timing differences |
| | `environment_latency_exact` | `46` | Timing leaves matching exactly |
| **Total (`19,173 + 9 + 1,313`)** | **All `all_comparisons` entries** | **`20,495`** | Self-consistency assertions verified |

- **Non-Eclipse datasets (Mozilla Firefox, Mozilla Core, Thunderbird):** **`0` deterministic numeric differences** across every section (`single_split_test`, `single_split_conditional_stage2`, `adjacent_validation_split`, `temporal_cv`, `temporal_cv_conditional_stage2`, `single_split_ablation`, `temporal_cv_ablation`, `hyperparameter_sensitivity`, `single_split_significance`, `temporal_cv_significance`, `stage1_retrieval`, `tree_shap`, `prototype_sensitivity`).

### Key Single-Split Model Comparison (`N=200`)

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

## 5. Complete Accounting of All 53 Deterministic Numeric Differences (Eclipse IDE DistilRoBERTa)

All `53` deterministic numeric differences in `json_comparison_report.json` reside in three sections of `datasets.Eclipse IDE` (zero numeric differences anywhere else):
1. **`datasets.Eclipse IDE.single_split_test` (`8` differences):** Top-1, Top-3, Top-5, and MRR for `DistilRoBERTa (Cand Space)` and `DistilRoBERTa (Full Pool)` (shown in the table above).
2. **`datasets.Eclipse IDE.single_split_conditional_stage2` (`8` differences):** Stage-2 conditional ranking metrics restricted to the `98` Eclipse test queries whose true resolver is captured in the Stage-1 candidate pool (`R@20 = 49.00%`):

| Eclipse Conditional Stage-2 Metric (`d* in C_i`) | Published | Reproduced | Abs Diff |
| :--- | :---: | :---: | :---: |
| `DistilRoBERTa (Cand Space).cond_top1` (%) | `35.71` | `36.73` | `+1.02` |
| `DistilRoBERTa (Cand Space).cond_top1_miss_rate` (%) | `64.29` | `63.27` | `-1.02` |
| `DistilRoBERTa (Cand Space).cond_top3` (%) | `66.33` | `70.41` | `+4.08` |
| `DistilRoBERTa (Cand Space).cond_top5` (%) | `88.78` | `87.76` | `-1.02` |
| `DistilRoBERTa (Cand Space).cond_mrr` | `0.5519` | `0.5680` | `+0.0161` |
| `DistilRoBERTa (Full Pool).cond_top3` (%) | `48.98` | `53.06` | `+4.08` |
| `DistilRoBERTa (Full Pool).cond_top5` (%) | `59.18` | `58.16` | `-1.02` |
| `DistilRoBERTa (Full Pool).cond_mrr` | `0.4468` | `0.4554` | `+0.0086` |

*(Note: `DistilRoBERTa (Full Pool)` `cond_top1` and `cond_top1_miss_rate` remained exact at `28.57%` / `71.43%`, and all non-DistilRoBERTa conditional Stage-2 metrics—including `Hybrid SPW + LTR` in Table 17—are 100% identical.)*

3. **`datasets.Eclipse IDE.single_split_significance` (`37` differences):** Paired bootstrap and McNemar statistics for Eclipse DistilRoBERTa (Cand. Space & Full Pool) plus 3 cascading Holm-Bonferroni step-down Top-1 `p_holm` updates (`TF-IDF`, `kNN`, `Alkhazi [TF-IDF]`). Notably, Candidate-Space MRR `p_holm` shifts from `0.0036` (`\dagger`, $<0.01$) to `0.0114` (`*`, $<0.05$) at step-down rank 8 (`0.0019 * 6`). Every individual path and value is recorded in `final_revised_submission/repro_evidence_0af7aba/json_comparison_report.json`.

- **Confirmed Root Cause (`historical_eclipse_meta.json` vs. `reproduced_eclipse_meta.json`):** The original workspace's `models/transformer_clf_eclipse/meta.json` was trained at **`batch_size=32`** (`max_length=64` from `run_baselines.py`; `epoch_losses = [3.2559, 2.1669, 1.9255, 1.7692, 1.6637]`) and had been silently reused via the former `data_hash`-only shortcut in `run_all_experiments.py`. In the fresh `0af7aba` clone, Eclipse DistilRoBERTa was trained cleanly from scratch at `run_all_experiments.py`'s **`batch_size=64, max_length=48`** (`epoch_losses = [3.5425, 2.3207, 2.0592, 1.9132, 1.8262]`). On Mozilla Firefox, both runs used `batch_size=64, max_length=48` and produced identical epoch losses (`[5.6877, 4.6315, 4.3885]`) and identical test metrics.
- **Proposed Tables (Review Only — Official Artifacts Untouched):** Replacement `tab_baselines.tex`, `tab_single_split_significance.tex`, unified diffs, and full analysis are staged in `final_revised_submission/proposed_eclipse_updates/`.

---

## 6. Auditable PDF & LaTeX Artifact Parity (`pdf_latex_parity.json`)

- **PDF Figures (`figures/*.pdf`, 5 files):**
  - **Raw Binary & SHA-256:** `binary_exact_match=False` and `sha256_exact_match=False` for all 5 PDFs (file size equality is **not** treated as binary equality).
  - **Auditable Content & Metadata Verification (independently verifiable in public clones via `python scripts/verify_repro_evidence.py` comparing tracked `figures/*.pdf` against bundled `repro_evidence_0af7aba/reproduced_figures/*.pdf`):** Across all 5 PDFs, `differing_pdf_metadata_keys` is exclusively `["CreationDate"]`, `binary_exact_match_after_stripping_creation_date` is **`True`** (all non-`/CreationDate` bytes are identical), `page_count_match` is **`True`** (`1` page each), `extracted_text_exact_match` is **`True`** (identical text SHA-256), and `vector_geometry_exact_match` is **`True`** (exact `rects`, `lines`, `curves` totals: `154`, `216`, `46`, `36`, `249`).
- **LaTeX Tables (`tables/*.tex`, 11 files):**
  - **8/11 exact SHA-256 & line-for-line match (`diff_lines=0`):** `tab_ablation.tex`, `tab_conditional_stage2.tex`, `tab_cv_significance.tex`, `tab_main_results.tex`, `tab_sensitivity.tex`, `tab_shap.tex`, `tab_temporal_cv.tex`, `tab_temporal_cv_top35.tex`.
  - **3/11 expected diffs:** `tab_latency.tex` (`38` lines, CPU timing variance), `tab_baselines.tex` (`4` lines, Eclipse DistilRoBERTa), `tab_single_split_significance.tex` (`10` lines, Eclipse DistilRoBERTa + Holm step-down).

---

## 7. Final Verification Suite (Reported Separately)

- **Local Windows (`Python 3.13.7`):**
  - `python test_model.py --unit-only`: **`149` Passed / `0` Failed / `1` Skipped** (`Total=150`, `EXIT=0`)
  - `python test_model.py --quick`: **`162` Passed / `0` Failed / `0` Skipped** (`Total=162`, `EXIT=0`)
  - `python scripts/verify_consistency.py --public-clone-only`: **`332` Passed / `0` Failed / `3` Skipped** (`Total=335`, `EXIT=0`)
- **Scientific Artifact Integrity:** Zero modifications to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.
