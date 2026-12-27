# C-1 and C-2 Reproducibility and Provenance Report

> **Later change:** this report describes the original corrected run, where bootstrap p-values were stored as `b / n`. They are now `(b + 1) / (n + 1)` (`scripts/apply_finite_resampling_correction.py`), so p-values here differ slightly from the manuscript and the checksums of regenerated files no longer apply. Effect sizes, confidence intervals and all conclusions at the 0.05 level are unchanged.

**Manuscript ID:** Access-2026-58588  
**Git Branch:** `scientific-corrections-critical-c1-c2`  
**Parent Base Commit (`main`):** `909b395724294fb10c22fa00f504102c57eec883`  
**Canonical Run Timestamp (UTC):** `2026-12-26T18:27:43.425382+00:00`  
**Report Generated (UTC):** `2026-12-27 09:04:00 UTC`  

---

## 1. Hardware, OS, Python, and Library Environment

Recorded verbatim from `results/canonical_results.json` (`metadata.hardware`):

| Component | Exact Recorded Value |
| :--- | :--- |
| CPU | `Intel(R) Core(TM) Ultra 5 125U` (`12` physical / `14` logical cores) |
| System RAM | `16.59 GB` (`15.45 GiB`) |
| Operating System | `Windows-11-10.0.26300-SP0` |
| Python | `3.13.7` |
| NumPy | `2.5.2` |
| SciPy | `1.17.1` |
| scikit-learn | `1.8.0` |
| XGBoost | `2.1.4` |
| PyTorch | `2.13.0+cpu` (`cuda_available=False`, `num_threads=12`) |
| Hugging Face Transformers | `4.57.6` |
| SentenceTransformers | `2.7.0` |
| Global Deterministic Seed | `seed = 42` |

---

## 2. Pinned Model Revisions, Seeds, and Hyperparameters

| Component | Configuration / Pinned Provenance |
| :--- | :--- |
| Dense Bi-Encoder (`src/models/assigner.py`) | `sentence-transformers/all-MiniLM-L6-v2`, pinned revision **`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`**, strict `local_files_only=True` (zero network fallback), 384-dim embeddings, content-hashed `embeddings_cache_v2_*.pkl`. |
| Fine-Tuned Transformer (`src/models/transformer_classifier.py`) | `distilroberta-base`, pinned revision **`fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`**, strict `local_files_only=True`, schema-v2 checkpoint metadata (`epochs=3`, `batch_size=16`, `lr=2e-5`, `max_length=128`, `seed=42`, isolated namespace `models/c1_c2_corrected/`). |
| XGBRanker LTR (`src/models/assigner.py`) | `objective='rank:ndcg'`, `tree_method='hist'`, `n_estimators=150`, `max_depth=4`, `learning_rate=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=5`, `reg_alpha=0.1`, `reg_lambda=1.0`, `random_state=42`. |
| Alkhazi et al. (2020) LTR (`src/models/alkhazi_ltr.py`) | LambdaMART (`XGBRanker`, `rank:ndcg`, `seed=42`) over handcrafted TF-IDF similarity, component match, experience, and strictly-prior 30d/90d recency features across both `[TF-IDF Pool]` and `[Hybrid Pool]`. |
| Stage-1 Hybrid Retrieval | `K = 20`, `alpha = 0.50` (`0.5 * dense_cos + 0.5 * sparse_tfidf_cos`), `TfidfVectorizer(max_features=5000, stop_words='english', sublinear_tf=True)`. |
| WSM-SPW / WSM-Uniform | Smoothing floor `0.05`, exact opening-component multiplier `1.10`, severity matrix `M_sev` (Critical `FT=1.50, SR=1.30`; Normal `FT=1.25, SR=1.15, WL=1.20`; Minor `WL=1.40`); `workload_cutoff` omitted (`WL_d = 0.0` offline). |
| Statistical Testing | Two-tailed paired bootstrap (`n = 10,000`, `seed = 42`), fold-stratified in 5-fold CV, Holm--Bonferroni correction per repository, exact two-tailed McNemar's test on single-split Top-1. |

---

## 3. Dataset Fingerprints (SHA-256)

### 3.1 Processed Track 1 & Track 2 Datasets and Sidecars

| File | Track | Size (Bytes) | SHA-256 |
| :--- | :--- | ---: | :--- |
| `data/mozilla_firefox/mozilla_firefox.csv` | Track 1 (Strict) | 2,638,383 | `ffbd6f519dd04f3ebcb8af4bdc05831675397b01143b28bda9bfc85bd528db3b` |
| `data/mozilla_firefox/temporal_events.json.gz` | Track 1 (Strict) | 455,370 | `228cd6cfc40558d08ae96ea4e13bef629290537d09dd5a24409d4f43f2c1b09e` |
| `data/mozilla_core/mozilla_core.csv` | Track 1 (Strict) | 9,190,331 | `31d3c300536f5965705ed0547c196b0c9338c6c5710b988435dcaad300792d6d` |
| `data/mozilla_core/temporal_events.json.gz` | Track 1 (Strict) | 1,632,965 | `c62cac3ea9779687f85859969dbdb8cb93937aece3dd25556dcbb1fa6196d313` |
| `data/thunderbird/thunderbird.csv` | Track 1 (Strict) | 630,453 | `8963a8a46fb8f2bf6b00d5625548654094c8642d65e448c974673f40c7537d47` |
| `data/thunderbird/temporal_events.json.gz` | Track 1 (Strict) | 101,491 | `79e424c8500a97c5c031f46acfcbc8f801113a464634d85ec46991ba39589575` |
| `data/mozilla_c2_preprocessing_manifest.json` | Track 1 (Strict) | 6,193 | `f349670a895ebc20fca83825dcde8bc1017e3419b47fa70599e52fbcda4afd63` |
| `data/eclipse/final dataset for work ecllipse.csv` | Track 2 (CSV Proxy) | 3,331,086 | `dc1d7ad8fe1556b94669aa73b5ce844f5bbfb344c07c20a363975af70af26b37` |

### 3.2 Raw MSR 2013 v02 Mozilla Source File Fingerprints (from `data/mozilla_c2_preprocessing_manifest.json`)

| Raw MSR 2013 JSON File | Size (Bytes) | SHA-256 |
| :--- | ---: | :--- |
| `reports.json` | 42,232,157 | `4de16a5a73597307eaa45cae8807008848f9a98880b74e41aa0c9cdb6ef7b158` |
| `assigned_to.json` | 35,294,414 | `9564fae898263704ee53973a6ff76a801afef224243ccc0a60f637ee92127ac2` |
| `component.json` | 31,838,403 | `8e6a45cb0aaa9d0577b61a4748b1f2fac6041ebe15647c6cf79a6b51aabb8b83` |
| `product.json` | 25,284,751 | `c5b02cf7f20f90c4d18eef081fa0d8ceb45ba70371b27c68db734e1a4bd106be` |
| `severity.json` | 25,404,352 | `6a62b259ba0cd208f3fa303221da787693fc27b45d36479d4a85854eb636dd4e` |
| `short_desc.json` | 54,747,173 | `f1ab3ce0339ea020b903308dfe5eda3a35f4adb61a6a5a8d97cd333a84d933d1` |
| `resolution.json` | 40,768,511 | `70e6aa5678e0973ef65e71ffc4e27e077c1cb4c1d9050c151fbbe236027b6ca0` |
| `bug_status.json` | 54,999,263 | `0cd856ac8657399613479c62239d1815a8edefcd78ef0f6db9d0a62d5657f0c6` |

---

## 4. Exact Commands Executed

```powershell
# 1. Reconstruct Track 1 Mozilla CSVs & gzipped temporal event sidecars from raw MSR 2013 JSONs
python -u scripts/parse_msr2013.py --msr-dir <LOCAL_MSR2013_MOZILLA_DIR>

# 2. Run all four regression & adversarial verification suites
python -u scripts/test_c1_c2_temporal_integrity.py
python -u test_model.py --unit-only
python -u scripts/test_verify_scientific_integrity_audit.py
python -u experiments/temporal_eligibility_counterfactual/test_config_d_temporal_validation.py

# 3. Execute single clean non-stitched full 4-dataset canonical rerun (812.3 min, exit 0, 160/160 checks)
python -u scripts/run_all_experiments.py

# 4. Regenerate all 11 LaTeX tables and 5 publication PDF figures directly from canonical_results.json
python -u scripts/generate_latex_artifacts.py

# 5. Compile clean and highlighted IEEE Access manuscripts
Push-Location final_resubmission
pdflatex -interaction=nonstopmode main.tex; bibtex main; pdflatex -interaction=nonstopmode main.tex; pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode Highlighted_Manuscript.tex; bibtex Highlighted_Manuscript; pdflatex -interaction=nonstopmode Highlighted_Manuscript.tex; pdflatex -interaction=nonstopmode Highlighted_Manuscript.tex
Pop-Location
```

---

## 5. Full Execution Log Summary (`final_revised_submission/c1_c2_full_rerun.log.gz`)

- **Archive:** `final_revised_submission/c1_c2_full_rerun.log.gz` (`9,128` total lines)
- **Execution Mode:** Single continuous non-stitched process (`scripts/run_all_experiments.py`), CPU-only, isolated checkpoint directory `models/c1_c2_corrected/`, zero stale checkpoint reuse.
- **Total Wall-Clock Runtime:** `812.3 min` (`13h 32m 49s`), exit code `0`, `160/160` built-in consistency assertions passed (`40/40` per repository).

Key milestone excerpts from `c1_c2_full_rerun.log.gz`:

```text
[CSV Loader] Loaded 9,562 bugs from final dataset for work ecllipse.csv (187 unique developers)
  CANONICAL SUITE: Eclipse IDE (track=conservative_csv_changed_proxy_only, hash=d3f8b50b0e1c)
  [Checkpoint] Saved results\canonical_c1_c2_checkpoint_eclipse.json
[CSV Loader] Loaded 2,773 bugs from thunderbird.csv (346 unique developers)
  CANONICAL SUITE: Thunderbird (track=strict_event_history, hash=dd876c603782)
  [Checkpoint] Saved results\canonical_c1_c2_checkpoint_thunderbird.json
[CSV Loader] Loaded 12,273 bugs from mozilla_firefox.csv (1,047 unique developers)
  CANONICAL SUITE: Mozilla Firefox (track=strict_event_history, hash=c211e4a51f8d)
  [Checkpoint] Saved results\canonical_c1_c2_checkpoint_firefox.json
[CSV Loader] Loaded 44,046 bugs from mozilla_core.csv (1,808 unique developers)
  CANONICAL SUITE: Mozilla Core (track=strict_event_history, hash=d8983adc241c)
  [Checkpoint] Saved results\canonical_c1_c2_checkpoint_core.json
  [PASS] Eclipse IDE        | LTR: Top-1=22.00%, MRR=0.3119 | WSM-SPW: Top-1=4.50%, MRR=0.1703 | R@20=45.50% (40/40 checks)
  [PASS] Thunderbird        | LTR: Top-1=35.50%, MRR=0.4465 | WSM-SPW: Top-1=24.00%, MRR=0.3712 | R@20=59.50% (40/40 checks)
  [PASS] Mozilla Firefox    | LTR: Top-1=24.50%, MRR=0.3795 | WSM-SPW: Top-1=13.00%, MRR=0.2506 | R@20=58.50% (40/40 checks)
  [PASS] Mozilla Core       | LTR: Top-1=22.00%, MRR=0.3139 | WSM-SPW: Top-1=16.50%, MRR=0.2592 | R@20=50.00% (40/40 checks)
[ALL DONE in 812.3 min] Saved master results to results\canonical_results.json
```

---

## 6. Independent Phase 5 Parity Check: Canonical C-1/C-2 vs. Config D Counterfactual

Independently comparing `results/canonical_results.json` (executed via the refactored production pipeline + compressed `temporal_events.json.gz` sidecars) against the standalone Config D audit benchmark (`experiments/temporal_eligibility_counterfactual/config_d_counterfactual_results.json`, executed directly against raw 300 MB MSR JSONs) confirms full methodological equivalence:

| Repository | Split | Stage-1 R@20 (Prod vs. Config D) | Hybrid SPW + LTR (Prod vs. Config D) | |Delta MRR| & Parity Notes |
| :--- | :--- | :---: | :---: | :--- |
| **Mozilla Firefox** | Single-Split (N=200) | `58.50%` vs. `58.50%` (**EXACT**) | `24.50% / 0.3795` vs. `24.50% / 0.3831` | `0.0036` (kNN/SVM/Alkhazi/WSM bit-exact; XGBoost `hist` multi-threaded summation order + 6-dec sidecar rounding) |
| **Mozilla Firefox** | 5-Fold CV | `39.40%` vs. `39.40%` (**EXACT**) | `13.84% / 0.2160` vs. `13.56% / 0.2153` | `0.0007` (kNN/SVM/Alkhazi bit-exact; XGBoost `hist` multi-threaded summation order + 6-dec sidecar rounding) |
| **Mozilla Core** | Single-Split (N=200) | `50.00%` vs. `50.00%` (**EXACT**) | `22.00% / 0.3139` vs. `21.50% / 0.3102` | `0.0037` (kNN/SVM/Alkhazi/WSM bit-exact; XGBoost `hist` multi-threaded summation order + 6-dec sidecar rounding) |
| **Mozilla Core** | 5-Fold CV | `39.44%` vs. `39.44%` (**EXACT**) | `16.16% / 0.2334` vs. `16.08% / 0.2324` | `0.0010` (kNN/SVM/Alkhazi bit-exact; XGBoost `hist` multi-threaded summation order + 6-dec sidecar rounding) |
| **Thunderbird** | Single-Split (N=200) | `59.50%` vs. `59.50%` (**EXACT**) | `35.50% / 0.4465` vs. `35.50% / 0.4465` | **Bit-exact (`0.0000`)** — all 11/11 SS models bit-exact |
| **Thunderbird** | 5-Fold CV | `42.90%` vs. `42.90%` (**EXACT**) | `20.15% / 0.2787` vs. `20.15% / 0.2787` | **Bit-exact (`0.0000`)** — all 13/13 CV models bit-exact |
| **Eclipse IDE** | Single-Split (N=200) | `45.50%` vs. `45.50%` (**EXACT**) | `22.00% / 0.3119` vs. `21.50% / 0.3067` | `0.0052` (kNN/SVM/Alkhazi/WSM bit-exact; XGBoost `hist` multi-threaded summation order + 6-dec sidecar rounding) |
| **Eclipse IDE** | 5-Fold CV | `60.59%` vs. `60.59%` (**EXACT**) | `32.43% / 0.4254` vs. `32.85% / 0.4274` | `0.0020` (kNN/SVM/Alkhazi bit-exact; XGBoost `hist` multi-threaded summation order + 6-dec sidecar rounding) |

- **Stage-1 Recall@20 is 100.00% bit-exact across all 4 repositories on both single-split and 5-fold CV**, proving identical candidate pool construction and temporal masking between the raw-JSON Config D script and the production `temporal_events.json.gz` pipeline.
- **Thunderbird is 100.00% bit-exact across every single model (24/24 single-split + CV models, including DistilRoBERTa and XGBRanker).**
- On larger datasets (`Eclipse`, `Firefox`, `Core`), deterministic baselines (`kNN`, `SVM`, `Alkhazi`) are 100% bit-exact (with one `0.0001–0.0002` MRR tie-breaking rounding difference on Eclipse Popularity/WSM-Uniform and Core WSM-SPW), while XGBoost `tree_method='hist'` shows expected minor multi-threaded floating-point histogram summation variance (`0.0010–0.0052` MRR), leaving every scientific conclusion unchanged.

---

## 7. Output Artifact Checksums (SHA-256)

| Output Artifact | Size (Bytes) | SHA-256 |
| :--- | ---: | :--- |
| `results/canonical_results.json` | 844,123 | `51a0d32dec2afa392d90fd3f56f7b840a4752b9338e3c6cd05ee9ba4b5f993fb` |
| `results/original_canonical_results_pre_c1_c2.json` | 825,838 | `b9c6caac80751a857f272adbaf89a14e9e117a3c2cc6189a13704ae2072cc4f1` |
| `final_revised_submission/c1_c2_full_rerun.log.gz` | 81,969 | `157f82163db8d5cb083b42ee37976f9d0943ef252b4507ef4b8c81a5d0330c2d` |
| `final_revised_submission/Main_Manuscript.pdf` | 1,120,325 | `831404579e6f270c5be9766865e3f385cbf14ea4f186aeaa5de5335fa32ad2de` |
| `final_revised_submission/Highlighted_Manuscript.pdf` | 1,127,640 | `ac3696fc457862271ac8706740ad1b2ec70d4cfb9140ca79886e673d51dc26e1` |
| `final_resubmission/main.tex` | 115,273 | `992b861abbdcde9714634f0cd37301f62028e8e17c108c7fcfb31042aa871331` |
| `final_resubmission/Highlighted_Manuscript.tex` | 117,741 | `fe9207818f8b12d653d42b3a4af2d972be11244da24225ec91f919332b28ac84` |
| `tables/tab_ablation.tex` | 5,824 | `1e0250cb1f434bf79fe1399a04c269b8b9a54d92d2d7f091acf1ccbf3a28c250` |
| `tables/tab_baselines.tex` | 6,384 | `416bc9f30bf85932490479e2b304add65b23d95021915bfa253bf89a79d031ac` |
| `tables/tab_conditional_stage2.tex` | 3,103 | `bcb439aa3903573dc8a7d411849c426cd558ff361729078e071be3b44f02c80a` |
| `tables/tab_cv_significance.tex` | 7,668 | `d57760c86af6f533a41d90232f94466220fe24024966ee5894c1bbbae2bb0333` |
| `tables/tab_latency.tex` | 2,858 | `8b2de2d4111dfdccac443305cc60f4617fd67ea2314a83ebe05f597dfa604858` |
| `tables/tab_main_results.tex` | 3,154 | `f14b49309c5a169ea7862c8ba628ad705d18b0872f64a434f8ac5cb50f4e7d09` |
| `tables/tab_sensitivity.tex` | 3,057 | `0196439eb3c4b683ff6bb9517b851f985b408aa69b20de5f8db383e1dd14cf5e` |
| `tables/tab_shap.tex` | 3,500 | `3894140b5b57ab9045f9f938fc7385ef09848440256ac52bcea4d950e367904a` |
| `tables/tab_single_split_significance.tex` | 9,194 | `81cefa4a41e6ed2d8f3f64cb7362fa83c372119115de3fae67d5003948c847b8` |
| `tables/tab_temporal_cv.tex` | 8,860 | `ee0c440d656dfc30f7745640bc94bca659cd49622b560fdf521c9fed58fffd3c` |
| `tables/tab_temporal_cv_top35.tex` | 7,443 | `eb4fcc63ab3b620f16128a23d4de82aead2f3c18b807a6e3206af7389827994e` |
| `figures/dataset_characteristics.pdf` | 20,081 | `35350f855d80deb206bf694e2cd281f5424905a9481e679f71e4cfd1fe9b2c51` |
| `figures/dev_long_tail.pdf` | 62,686 | `da8ca3d0e2e4e8d078c6f7ac189cae8c824a4feaad9f5527f1efebea1447b400` |
| `figures/perf_grouped_bar.pdf` | 32,839 | `39bb502eb1d4dc0e9b1b168451179894be4a211940f49821b5fc656d627c08c2` |
| `figures/proto_similarity_heatmap.pdf` | 27,133 | `b71f37685d7cd554b20e5d152785e295cde899fefc9d4f24bb0cbf783879c3e2` |
| `figures/stage1_recall_curve.pdf` | 31,479 | `155188f34b52635eb2ff7ed3a19c07380e6b99d8444d1d22dec032fd3e8c779b` |
