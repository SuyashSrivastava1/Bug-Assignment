# Full 4-Dataset Computational Reproduction Report (Access-2026-58588)

**Reproduction Date:** 2026-12-24  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Exact Code Commit SHA:** `0af7aba3799f941e184b0df208ef0c053a495128`  
**Final Reproducibility Classification:** **Substantially reproduced with documented numerical differences**

---

## 1. Isolated Reproduction Environment

Executed from a genuinely fresh public clone (`%TEMP%\bug_assignment_full_repro_0af7aba`) at detached HEAD `0af7aba3799f941e184b0df208ef0c053a495128` with a clean isolated HuggingFace cache (`%TEMP%\hf_cache_repro_0af7aba`), zero reused local checkpoints, and strict offline execution (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, sandboxed with zero OS network access).

| Property | Recorded Value |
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

## 2. Dataset Availability & Fingerprints (Fresh Public Clone)

All four canonical datasets are present and tracked in the fresh public clone. Zero datasets were missing, replaced, or patched.

| Dataset | Source File | Clean Bugs | Train / Val / Test | Train Dev Classes | `data_hash` / `val_data_hash` | Chronological Train → Test Boundary (UTC) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Eclipse IDE** | `data/eclipse/final dataset for work ecllipse.csv` | `9,562` | `9,362 / 200 / 200` | `167` *(187 total)* | `e6fddaaea959` / `b10a518672ab` | `2001-10-10`–`2014-06-20` → `2014-06-22`–`2016-08-26` |
| **Mozilla Firefox** | `data/mozilla_firefox/mozilla_firefox.csv` | `9,589` | `9,389 / 200 / 200` | `840` *(847 total)* | `a409988f1cd9` / `7bbc9da95fa3` | `2001-06-04`–`2012-10-31` → `2012-11-01`–`2012-12-29` |
| **Mozilla Core** | `data/mozilla_core/mozilla_core.csv` | `50,840` | `50,640 / 200 / 200` | `1,996` *(2,000 total)* | `ee5532286eeb` / `83e05448b48e` | `1997-03-28`–`2012-12-07 06:44` → `2012-12-07 07:06`–`2012-12-30` |
| **Thunderbird** | `data/thunderbird/thunderbird.csv` | `2,909` | `2,709 / 200 / 200` | `326` *(339 total)* | `d0cb141a391c` / `c7fbacf103a9` | `2000-04-12`–`2012-05-24 04:43` → `2012-05-24 11:06`–`2012-12-18` |

**Ordered Training Bug-ID & Developer Class-ID SHA-256 Fingerprints:**
- **Eclipse IDE:** `train_bug_ids_hash=20f55a1f3678e78ec382306f5941dd384e6802b2013dbf55ea905d86e2ad679f`, `class_ids_hash=96665bb9f6f22ebdd06b03f3b0ed149b93505e164ee66da597567c110c23c356`
- **Mozilla Firefox:** `train_bug_ids_hash=77d0a8a1272710f5220156e28634008f91d3d7f561599a444da59715f3e47bfd`, `class_ids_hash=b4971d9fa4363b1a4940a72f23d4c9f39bc25a33642726707eed2ef36d0fb04c`
- **Mozilla Core:** `train_bug_ids_hash=f3318c44b61443a0a4bc770b3a019492f77d4e5be32796db76e39078013f3a50`, `class_ids_hash=ab69d2cca73cc8052a61fd85a87b3799acc531cbd35add3176958729ded1010c`
- **Thunderbird:** `train_bug_ids_hash=f93e2b36654a25172a9da139d00a9eae346beda01a2e3fa5c766acee0c76c655`, `class_ids_hash=da733b5992c82035943a850062652dd669b6801078b90c2e123bc3336b7d6c54`

---

## 3. Exact Pinned Pretrained Model Revisions & Commands Used

Both models were pre-populated into `%TEMP%\hf_cache_repro_0af7aba` using `snapshot_download(..., max_workers=1)` (note: `max_workers=1` avoids a Windows `WinError 1314` multi-threaded symlink race on non-Developer-Mode Windows hosts):
- `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- `distilroberta-base` @ `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`

**Exact Experiment Command (zero `--skip-transformer`, zero `--use-checkpoints`, strict offline):**
```powershell
$env:HF_HOME = "$env:TEMP\hf_cache_repro_0af7aba"
$env:HUGGINGFACE_HUB_CACHE = "$env:TEMP\hf_cache_repro_0af7aba\hub"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -u scripts/run_all_experiments.py --output-json results/reproduced_canonical_results.json
```

---

## 4. Per-Dataset Execution Status & Runtime

- **Start (UTC):** `2026-12-24T01:39:29Z` | **End (UTC):** `2026-12-24T10:24:34Z`
- **Total Wall-Clock Runtime:** **`31,505.18 s` (`524.7 min` / `8 h 45 m 05 s`)** on CPU-only
- **Exit Code:** **`0`** | **Built-in Consistency Gate:** **`160/160` checks PASSED** (`40/40` per dataset)
- **Saved Full Execution Log:** `scratch/full_repro_0af7aba.log` (and task log `steps/5537/output.txt`)

| Dataset | Status | Built-in Gate | Non-Latency Numeric Diffs vs. `canonical_results.json` |
| :--- | :---: | :---: | :--- |
| **Eclipse IDE** | **COMPLETED** | `40/40 PASS` | **`0`** on all non-DistilRoBERTa models, 5-fold CV, ablations, TreeSHAP & sensitivity; **53 leaves** on Eclipse DistilRoBERTa + downstream Eclipse single-split significance (see Section 6) |
| **Mozilla Firefox** | **COMPLETED** | `40/40 PASS` | **`0` numeric diffs** *(14 schema/key-ordering additions: validation sweeps `exact_match_validation_sweep` / `smoothing_validation_sweep` & `single_split_holm_family_keys` order)* |
| **Mozilla Core** | **COMPLETED** | `40/40 PASS` | **`0` diffs** (`100%` bit-for-bit identical across all deterministic leaves) |
| **Thunderbird** | **COMPLETED** | `40/40 PASS` | **`0` numeric diffs** including 5-fold DistilRoBERTa CV *(same 14 schema/key-ordering additions as Firefox)* |

---

## 5. Per-Dataset Metric Comparison (`results/canonical_results.json` vs. Fresh Reproduction)

Across **19,173 deterministic leaves** compared:
- **Mozilla Core, Mozilla Firefox, and Thunderbird:** **100% bit-for-bit identical** on every single model (Hybrid SPW + LTR, +Recency, WSM-SPW, WSM-Uniform, kNN, SVM Cand/Full, Alkhazi TF-IDF/Hybrid, DistilRoBERTa Cand/Full, TF-IDF, BM25, SBERT, Stage-1 Recall@K, 5-fold CV, 9-variant ablations, TreeSHAP, and sensitivity sweeps).
- **Eclipse IDE:** **100% bit-for-bit identical** on all non-DistilRoBERTa models, 5-fold CV, 9-variant ablations, TreeSHAP, Stage-1 Recall@K, and sensitivity sweeps.

| Dataset | Model (Single-Split Test, `N=200`) | Published (Top-1 / Top-3 / Top-5 / MRR) | Reproduced (Top-1 / Top-3 / Top-5 / MRR) | Exact Match? |
| :--- | :--- | :---: | :---: | :---: |
| **Eclipse IDE** | Hybrid SPW + LTR (Proposed) | `23.50 / 42.50 / 46.50 / 0.3339` | `23.50 / 42.50 / 46.50 / 0.3339` | **EXACT** |
| **Eclipse IDE** | Hybrid SPW + LTR + Recency | `25.00 / 43.50 / 47.00 / 0.3441` | `25.00 / 43.50 / 47.00 / 0.3441` | **EXACT** |
| **Eclipse IDE** | Alkhazi et al. (2020) [TF-IDF Pool] | `30.50 / 42.50 / 47.00 / 0.3811` | `30.50 / 42.50 / 47.00 / 0.3811` | **EXACT** |
| **Eclipse IDE** | DistilRoBERTa (Cand. Space) | `17.50 / 32.50 / 43.50 / 0.2705` | `18.00 / 34.50 / 43.00 / 0.2783` | **DIFF** (`+0.50 pp / +0.0078`) |
| **Eclipse IDE** | DistilRoBERTa (Full Pool) | `16.00 / 26.50 / 36.00 / 0.2617` | `15.50 / 28.50 / 35.00 / 0.2645` | **DIFF** (`-0.50 pp / +0.0028`) |
| **Mozilla Firefox** | Hybrid SPW + LTR (Proposed) | `31.50 / 51.50 / 58.00 / 0.4261` | `31.50 / 51.50 / 58.00 / 0.4261` | **EXACT** |
| **Mozilla Firefox** | DistilRoBERTa (Cand. Space / Full) | `26.50 / 0.3610` \| `28.00 / 0.3536` | `26.50 / 0.3610` \| `28.00 / 0.3536` | **EXACT** |
| **Mozilla Core** | Hybrid SPW + LTR (Proposed) | `27.50 / 43.00 / 48.50 / 0.3606` | `27.50 / 43.00 / 48.50 / 0.3606` | **EXACT** |
| **Mozilla Core** | DistilRoBERTa (Cand. Space / Full) | `21.00 / 0.3044` \| `17.00 / 0.2768` | `21.00 / 0.3044` \| `17.00 / 0.2768` | **EXACT** |
| **Thunderbird** | Hybrid SPW + LTR (Proposed) | `37.00 / 51.00 / 57.50 / 0.4607` | `37.00 / 51.00 / 57.50 / 0.4607` | **EXACT** |
| **Thunderbird** | DistilRoBERTa (Cand. Space / Full) | `27.50 / 0.3873` \| `24.00 / 0.3801` | `27.50 / 0.3873` \| `24.00 / 0.3801` | **EXACT** |

**Environment-Dependent Latency Comparison (`K=20` Hybrid SPW + LTR / DistilRoBERTa CPU mean_ms):**
- Eclipse IDE: `56.04 ms` vs `57.01 ms` | DistilRoBERTa: `24.44 ms` vs `24.78 ms`
- Mozilla Firefox: `56.70 ms` vs `57.37 ms` | DistilRoBERTa: `28.26 ms` vs `23.16 ms`
- Mozilla Core: `168.88 ms` vs `169.26 ms` | DistilRoBERTa: `23.56 ms` vs `24.94 ms`
- Thunderbird: `33.66 ms` vs `35.83 ms` | DistilRoBERTa: `33.13 ms` vs `24.43 ms`

---

## 6. Root-Cause Diagnosis of the Single Documented Numerical Difference (Eclipse DistilRoBERTa)

- **Cause Category:** Historical code-level checkpoint-reuse provenance discrepancy (NOT nondeterminism or data mismatch).
- **Evidence Verified from Checkpoint Metadata:**
  - In the original development workspace, `models/transformer_clf_eclipse/meta.json` recorded **`batch_size=32`** (trained earlier by `scripts/run_baselines.py` at `max_length=64`; `epoch_losses = [3.2559, 2.1669, 1.9255, 1.7692, 1.6637]`). When `results/canonical_results.json` was generated, `scripts/run_all_experiments.py` still contained the `data_hash`-only reuse shortcut that silently loaded that `batch_size=32, max_length=64` checkpoint for Eclipse.
  - By contrast, on Mozilla Firefox, both the original workspace and our fresh isolated clone trained with `epochs=3, batch_size=64, max_length=48` and produced **bit-for-bit identical** epoch losses (`[5.6877, 4.6315, 4.3885]`) and test metrics.
  - In our fresh isolated clone at `0af7aba` (zero pre-existing checkpoints and the `data_hash`-only bypass removed), `scripts/run_all_experiments.py` trained Eclipse DistilRoBERTa from scratch at its configured **`epochs=5, batch_size=64, max_length=48`** (`epoch_losses = [3.5425, 2.3207, 2.0592, 1.9132, 1.8262]`), shifting Eclipse DistilRoBERTa by `±0.50 pp` Top-1 (`1` bug out of `200`) and `+0.0028` / `+0.0078` MRR, and shifting Eclipse DistilRoBERTa Cand. Space MRR `p_holm` from `0.0036` (`\dagger`, `< 0.01`) to `0.0114` (`*`, `< 0.05`). All qualitative conclusions remain unchanged (`Hybrid SPW + LTR` still significantly outperforms DistilRoBERTa in MRR on all four repositories).
- **Tracked Scientific Artifacts Preserved:** Per scientific integrity rules, `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `Main_Manuscript.pdf`, and `Highlighted_Manuscript.pdf` were **NOT modified**.

---

## 7. Manuscript Table & Figure Regeneration Parity (`scripts/generate_latex_artifacts.py`)

Executed inside the isolated clone using `results/reproduced_canonical_results.json`:
- **All 5 PDF Figures (`figures/*.pdf`):** Regenerated cleanly with **exact byte-size match** (`dataset_characteristics.pdf`: `19,897 B`, `dev_long_tail.pdf`: `61,795 B`, `perf_grouped_bar.pdf`: `24,415 B`, `proto_similarity_heatmap.pdf`: `27,133 B`, `stage1_recall_curve.pdf`: `30,578 B`).
- **8 of 11 LaTeX Tables — 100% Character-for-Character Identical:** `tab_main_results.tex`, `tab_ablation.tex`, `tab_conditional_stage2.tex`, `tab_cv_significance.tex`, `tab_sensitivity.tex`, `tab_shap.tex`, `tab_temporal_cv.tex`, `tab_temporal_cv_top35.tex`.
- **3 of 11 LaTeX Tables with Expected/Documented Diffs:**
  - `tab_latency.tex` (`38` lines): expected CPU wall-clock timing variance.
  - `tab_baselines.tex` (`4` lines): exclusively the 2 Eclipse DistilRoBERTa rows described in Section 6.
  - `tab_single_split_significance.tex` (`10` lines): exclusively Eclipse single-split DistilRoBERTa & cascading Holm-adjusted Top-1 p-values.

---

## 8. Final Verification Suite (Reported Separately from Full Reproduction)

Executed in the main workspace after the isolated reproduction completed:
- `python test_model.py --unit-only`: **`149` Passed / `0` Failed / `1` Skipped** (`Total=150`, `EXIT=0`)
- `python test_model.py --quick`: **`162` Passed / `0` Failed / `0` Skipped** (`Total=162`, `EXIT=0`)
- `python scripts/verify_consistency.py --public-clone-only`: **`332` Passed / `0` Failed / `3` Skipped** (`Total=335`, `EXIT=0`)
- **Scientific Artifact Integrity (`git diff --stat 90fb3774..HEAD`):** **Zero modifications** to `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/Main_Manuscript.pdf`, or `final_revised_submission/Highlighted_Manuscript.pdf`.

---

## 9. Final Reproducibility Classification

**Classification:** **Substantially reproduced with documented numerical differences**

- **Justification:** Every single dataset (Eclipse IDE, Mozilla Firefox, Mozilla Core, Thunderbird) and every required experiment (all 13 models including Fine-Tuned DistilRoBERTa, 5-fold temporal CV including Thunderbird DistilRoBERTa CV, 9-variant ablations, TreeSHAP + null baseline, sensitivity sweeps, and 7-stage CPU latency) ran to completion (`EXIT=0`, `160/160` consistency assertions) from a fresh public clone at `0af7aba3799f941e184b0df208ef0c053a495128` in strict offline mode. Mozilla Firefox, Mozilla Core, Thunderbird, and all non-DistilRoBERTa Eclipse models reproduced **100% bit-for-bit identically** (`8/11` LaTeX tables and `5/5` PDF figures identical). The sole deterministic numerical discrepancy (Eclipse DistilRoBERTa `±0.50 pp` Top-1 / `+0.0028`–`+0.0078` MRR) is fully traced to the historical `batch_size=32, max_length=64` vs. `batch_size=64, max_length=48` checkpoint-reuse provenance difference.
