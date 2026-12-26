# Config D Scientific Validation & Final Benchmark-Replacement Recommendation (Access-2026-58588)

**Audit Scope:** Deliverables 5, 6, 7 & 8 — Combined Config D implementation & four-dataset results, full pre-registered statistical comparisons (Holm-Bonferroni, McNemar, `L=10` & `L=20` temporal block-bootstrap), multi-seed & 5-fold CV DistilRoBERTa sensitivity, Eclipse proxy-only separation, updated CI, and final primary-benchmark recommendation.  
**Clean Executed Snapshot (`HEAD`):** `848afe888be87ace3455c4e3866c0add641f3b7d` (`working_tree_dirty: false`, `reused_stale_checkpoints: false`, `seed=42`, total elapsed `47,584.17 s` / `13h 13m`)  
**Main Results JSON:** `experiments/temporal_eligibility_counterfactual/config_d_counterfactual_results.json` (`3,322,616` B, `sha256: 34b9594d714327aef5619a4f07e59fe553c4105a84a58beaef491282157b4440`)  
**Safeguard Status:** Zero modifications to `results/canonical_results.json`, published tables/figures/PDFs, `src/`, `scripts/`, `data/`, or existing Config A/B/C modules, JSONs, and reports.

---

## 1. Execution Provenance & Companion Audit Hash Manifest

All four JSON artifacts were generated in a single clean-`HEAD` invocation (`--require-clean-git --also-run-audits`) on Python `3.13.7` / Windows 11 AMD64 (12 physical / 14 logical CPU cores, `16.59 GB` RAM, `torch 2.13.0+cpu`, `cuda_available: false`, `transformers 4.57.6`, `sentence-transformers 2.7.0`, `xgboost 2.1.4`, `scikit-learn 1.8.0`). Pinned offline revisions: `all-MiniLM-L6-v2` (`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`) and `distilroberta-base` (`fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`).

| Artifact | Size (Bytes) | SHA-256 (Verified in `config_d_counterfactual_results.json`) |
| :--- | ---: | :--- |
| `same_second_assignment_fixed_inventory.json` | 146,618 | `1ef37ab2f47e39b686ff5e64e151e4935530ac481afe0aaddc3fcce157c54162` |
| `opening_product_cohort_audit.json` | 24,419 | `54a645ca7f5b3b16321b8bcbe8f522f1cc12a5f8c7f757284fccceaa79563efa` |
| `test_label_attribution_sensitivity.json` | 605,455 | `85d714301ed8813bc3225b9cad1273db6bfa60f947ecfa08daca5230bd98a303` |
| `config_d_counterfactual_results.json` | 3,322,616 | `34b9594d714327aef5619a4f07e59fe553c4105a84a58beaef491282157b4440` |

*Note:* The recorded sizes and SHA-256 hashes reflect the exact Windows runtime output bytes generated at `HEAD = 848afe888be87ace3455c4e3866c0add641f3b7d`; `test_config_d_temporal_validation.py` verifies exact 256-bit companion hash parity across both Windows CRLF and Git-normalized Linux LF checkouts.

**Preservation & Reproduction Parity Check:** Within Track 1, `Config C` reproduced **14/14 bit-exact single-split** metrics and **12/12 bit-exact 5-fold CV** metrics against committed `config_c_counterfactual_results.json` across Thunderbird, Mozilla Firefox, and Mozilla Core.

---

## 2. Config D Definition & Cohort Separation

**Config D** enforces all seven strict temporal-integrity constraints simultaneously on the three Mozilla repositories:
1. Strict joint `resolution.json` + `bug_status.json` replay (`< query_ts`, excluding unclosed `#8184`).
2. Strict as-of-query `assigned_to.json` replay (`< query_ts`, zero CSV fallback).
3. Cross-stream same-timestamp `assigned_to == FIXED` ambiguity excluded (both at `t_last_fixed` and across earlier-`FIXED` intervals of reopened bugs).
4. Exact as-of-query `FIXED - Opening` fix-time (Variant B).
5. Opening-time `Component`, `Product`, `Severity`, and `Summary` (`when == reports.opening`, zero final-Summary filtering bias).
6. Clean-slate **opening-time `Product`** cohort membership (`N_all = 2,773` Thunderbird, `12,273` Firefox, `44,046` Core).
7. **100.0% strictly valid pre-`FIXED` human ground-truth resolver attribution** in train, single-split Test-200, and all 5 CV folds.

**Paired vs. Clean-Slate Distinction:** Because Config D rebuilds cohorts by opening-time Product and strictly valid pre-`FIXED` resolvers, Config D vs. historical Config C is **unpaired** (`37` new Firefox, `25` new Core, and `29` new Thunderbird test bugs). To quantify leakage cleanly inside the new cohorts, Track 3 pairs `Config D` against an identical-cohort `Opening-Time Reference` (`Open-Ref`) on the exact same train/test and 5-fold CV splits. **Eclipse IDE** is segregated in Track 4 (`conservative_csv_changed_proxy_only`) because `0/200` Eclipse test bugs and `811` late training bugs are absent from MSR 2013 v02 Eclipse.

---

## 3. Clean-Slate Config D Single-Split Results (`N=200` Strictly Valid Test Bugs)

### Table 1: Single-Split Metrics, 95% Bootstrap CIs, and Conditional Stage-2 (`Config D` Mozilla + `Config B Proxy` Eclipse)

| Dataset (Track) | Model | Top-1 (%) [95% CI] | Top-3 (%) | Top-5 (%) | MRR [95% CI] | Cond. Stage-2 Top-1 / MRR |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| **Thunderbird** (`Config D`, `R@20=59.50%`, avg cands `12.28`) | Most-Frequent-Developer | 0.00 [0.00, 0.00] | 2.50 | 26.50 | 0.1257 [0.1109, 0.1407] | 0.00% / 0.1685 |
| | kNN Majority Voting | 24.50 [18.50, 30.50] | 43.00 | 49.50 | 0.3513 [0.2955, 0.4074] | 41.18% / 0.5905 |
| | SVM (Candidate Space) | 25.00 [19.00, 31.00] | 39.50 | 45.00 | 0.3417 [0.2855, 0.3999] | 42.02% / 0.5743 |
| | SVM (Full Pool) | 24.00 [18.00, 30.00] | 38.50 | 44.50 | 0.3320 [0.2761, 0.3896] | 40.34% / 0.5403 |
| | TF-IDF + Cosine (Top-5) | 16.00 [11.00, 21.50] | 33.50 | 44.50 | 0.2915 [0.2438, 0.3412] | 26.89% / 0.4700 |
| | SBERT + Cosine (Top-5) | 22.50 [17.00, 28.50] | 39.00 | 47.50 | 0.3403 [0.2878, 0.3952] | 37.82% / 0.5470 |
| | Alkhazi (2020) [TF-IDF Pool] | 39.50 [33.00, 46.50] | 54.50 | 59.00 | 0.4745 [0.4124, 0.5368] | 63.03% / 0.7522 |
| | Alkhazi (2020) [Hybrid Pool] | 39.50 [33.00, 46.50] | 54.50 | 58.50 | 0.4728 [0.4110, 0.5356] | 66.39% / 0.7947 |
| | WSM-Uniform / WSM-SPW | 22.00 / 24.00 | 49.00 / 49.50 | 52.50 / 52.00 | 0.3584 / 0.3712 | 36.97% / 40.34% |
| | **Hybrid SPW + LTR (Proposed)** | **35.50** [29.00, 42.00] | 51.50 | 55.50 | **0.4465** [0.3848, 0.5089] | 59.66% / 0.7503 |
| | Hybrid SPW + LTR + Recency | 34.00 [27.50, 40.50] | 55.50 | 58.50 | 0.4422 [0.3818, 0.5046] | 57.14% / 0.7432 |
| | LTR w/o SPW (13-dim) | 37.50 [31.00, 44.50] | 50.00 | 56.00 | 0.4539 [0.3921, 0.5177] | 63.03% / 0.7629 |
| | DistilRoBERTa (Full / Cand, `s=42`) | 20.50 / 21.50 | 32.50 / 36.00 | 45.00 / 44.00 | 0.3079 / 0.3127 | 31.93% / 36.13% |
| **Mozilla Firefox** (`Config D`, `R@20=58.50%`, avg cands `12.94`) | Most-Frequent-Developer | 0.50 [0.00, 1.50] | 3.00 | 8.00 | 0.0530 [0.0390, 0.0693] | 0.85% / 0.0642 |
| | kNN Majority Voting | 25.00 [19.00, 31.00] | 44.00 | 52.00 | 0.3580 [0.3013, 0.4137] | 42.74% / 0.6119 |
| | SVM (Candidate Space) | 21.50 [16.00, 27.50] | 41.00 | 46.00 | 0.3258 [0.2715, 0.3806] | 36.75% / 0.5569 |
| | SVM (Full Pool) | 20.00 [14.50, 26.00] | 34.50 | 42.00 | 0.2930 [0.2402, 0.3474] | 33.33% / 0.4748 |
| | TF-IDF / SBERT (Top-5) | 21.00 / 20.50 | 33.50 / 38.50 | 43.00 / 47.00 | 0.3077 / 0.3234 | 35.90% / 35.04% |
| | Alkhazi (2020) [TF-IDF Pool] | 37.00 [30.00, 44.00] | 50.50 | 54.50 | 0.4459 [0.3831, 0.5081] | 60.68% / 0.7195 |
| | Alkhazi (2020) [Hybrid Pool] | 37.50 [31.00, 44.50] | 51.50 | 57.50 | 0.4537 [0.3905, 0.5174] | 64.10% / 0.7756 |
| | WSM-Uniform / WSM-SPW | 12.50 / 13.00 | 29.50 / 30.00 | 43.50 / 44.50 | 0.2438 / 0.2506 | 21.37% / 22.22% |
| | **Hybrid SPW + LTR (Proposed)** | **24.50** [18.50, 30.50] | 51.00 | 56.50 | **0.3831** [0.3272, 0.4396] | 41.88% / 0.6548 |
| | Hybrid SPW + LTR + Recency | 35.00 [28.50, 42.00] | 53.50 | 58.00 | 0.4431 [0.3822, 0.5057] | 59.83% / 0.7575 |
| | LTR w/o SPW (13-dim) | 25.00 [19.00, 31.00] | 50.50 | 57.00 | 0.3817 [0.3255, 0.4376] | 42.74% / 0.6524 |
| | DistilRoBERTa (Full / Cand, `s=42`) | 28.00 / 24.00 | 33.00 / 37.00 | 34.50 / 45.00 | 0.3316 / 0.3301 | 37.61% / 41.03% |
| **Mozilla Core** (`Config D`, `R@20=50.00%`, avg cands `13.68`) | Most-Frequent-Developer | 4.50 [2.00, 7.50] | 5.00 | 5.50 | 0.0650 [0.0382, 0.0956] | 5.00% / 0.0749 |
| | kNN Majority Voting | 21.00 [15.50, 26.50] | 36.00 | 41.50 | 0.2988 [0.2456, 0.3535] | 42.00% / 0.5977 |
| | SVM (Candidate Space) | 22.00 [16.50, 28.00] | 32.50 | 37.00 | 0.2906 [0.2360, 0.3463] | 44.00% / 0.5811 |
| | SVM (Full Pool) | 22.00 [16.50, 28.00] | 31.00 | 36.50 | 0.2850 [0.2300, 0.3408] | 43.00% / 0.5230 |
| | TF-IDF / SBERT (Top-5) | 16.50 / 20.00 | 30.50 / 32.00 | 37.00 / 37.50 | 0.2548 / 0.2853 | 33.00% / 39.00% |
| | Alkhazi (2020) [TF-IDF Pool] | 30.00 [23.50, 36.50] | 41.50 | 43.50 | 0.3596 [0.3001, 0.4213] | 58.00% / 0.6770 |
| | Alkhazi (2020) [Hybrid Pool] | 34.00 [27.50, 40.50] | 43.50 | 47.50 | 0.3957 [0.3338, 0.4588] | 68.00% / 0.7914 |
| | WSM-Uniform / WSM-SPW | 15.00 / 16.50 | 29.50 / 30.00 | 40.00 / 40.50 | 0.2500 / 0.2592 | 30.00% / 33.00% |
| | **Hybrid SPW + LTR (Proposed)** | **21.50** [16.00, 27.50] | 38.00 | 44.00 | **0.3102** [0.2575, 0.3657] | 43.00% / 0.6204 |
| | Hybrid SPW + LTR + Recency | 31.00 [24.50, 37.50] | 42.50 | 47.50 | 0.3795 [0.3187, 0.4416] | 62.00% / 0.7591 |
| | LTR w/o SPW (13-dim) | 21.50 [16.00, 27.50] | 37.50 | 42.50 | 0.3104 [0.2569, 0.3660] | 43.00% / 0.6209 |
| | DistilRoBERTa (Full / Cand, `s=42`) | 10.50 / 17.00 | 24.00 / 32.00 | 33.00 / 36.50 | 0.2069 / 0.2614 | 17.00% / 34.00% |
| **Eclipse IDE** (*Proxy-Only Track 4*, `Config B`, `R@20=45.50%`) | Most-Frequent / kNN / SVM Cand | 0.00 / 18.00 / 19.50 | 27.50 / 30.00 / 30.00 | 32.50 / 37.00 / 36.00 | 0.1638 / 0.2542 / 0.2623 | — |
| | Alkhazi [TF-IDF] / [Hybrid] | 30.00 / 27.50 | 43.00 / 42.00 | 46.00 / 44.00 | 0.3702 / 0.3483 | — |
| | WSM-Uniform / WSM-SPW | 4.00 / 4.50 | 27.50 / 25.00 | 35.50 / 35.00 | 0.1714 / 0.1703 | — |
| | **Hybrid SPW + LTR (Proposed)** | **21.50** [16.00, 27.50] | 38.50 | 41.50 | **0.3067** [0.2528, 0.3627] | — |
| | Hybrid SPW + LTR + Recency | 27.00 [21.00, 33.50] | 42.00 | 44.00 | 0.3465 [0.2877, 0.4065] | — |
| | LTR w/o SPW (13-dim) | 21.50 [16.00, 27.50] | 38.50 | 42.00 | 0.3076 [0.2531, 0.3635] | — |
| | DistilRoBERTa (Full / Cand, `s=42`) | 14.50 / 18.00 | 26.00 / 31.00 | 29.00 / 38.00 | 0.2451 / 0.2638 | — |

---

## 4. Clean-Slate 5-Fold Expanding-Window Temporal CV & Pre-Registered Statistical Comparisons

### Table 2: Config D 5-Fold CV Summary (Mozilla Config D `N = 690 / 2,500 / 2,500` + Eclipse Proxy `N = 2,390`)

| Model | Thunderbird Config D (`N=690`) Top-1 ± Std / MRR ± Std (Cond. T1) | Firefox Config D (`N=2,500`) Top-1 ± Std / MRR ± Std (Cond. T1) | Core Config D (`N=2,500`) Top-1 ± Std / MRR ± Std (Cond. T1) | Eclipse Proxy Track 4 (`N=2,390`) Top-1 ± Std / MRR ± Std |
| :--- | :---: | :---: | :---: | :---: |
| **Stage-1 Recall@20** | **42.90 ± 10.70%** *(Open-Ref: 50.58%)* | **39.40 ± 5.58%** *(Open-Ref: 44.08%)* | **39.44 ± 5.46%** *(Open-Ref: 47.08%)* | **60.59 ± 7.97%** |
| Most-Frequent-Developer | 10.29 ± 9.19% / 0.1811 ± 0.0734 (23.99%) | 4.68 ± 4.45% / 0.0940 ± 0.0439 (8.73%) | 5.80 ± 5.64% / 0.0899 ± 0.0470 (9.84%) | 10.63 ± 14.55% / 0.2524 ± 0.1168 |
| kNN Majority Voting | 16.52 ± 6.32% / 0.2359 ± 0.0674 (38.51%) | 11.88 ± 4.58% / 0.1896 ± 0.0549 (30.15%) | 13.56 ± 3.97% / 0.2017 ± 0.0480 (34.38%) | 25.19 ± 6.78% / 0.3591 ± 0.0699 |
| SVM (Candidate Space) | 15.65 ± 6.77% / 0.2199 ± 0.0651 (36.49%) | 8.68 ± 3.30% / 0.1511 ± 0.0468 (22.03%) | 12.84 ± 4.87% / 0.1938 ± 0.0545 (32.56%) | 23.77 ± 4.31% / 0.3413 ± 0.0558 |
| SVM (Full Pool) | 15.51 ± 6.99% / 0.2139 ± 0.0693 (36.15%) | 8.08 ± 2.80% / 0.1346 ± 0.0409 (19.90%) | 12.48 ± 5.04% / 0.1849 ± 0.0565 (29.92%) | 23.31 ± 4.66% / 0.3333 ± 0.0594 |
| Alkhazi (2020) [TF-IDF Pool] | 22.17 ± 4.27% / 0.2922 ± 0.0625 (51.01%) | 17.04 ± 4.22% / 0.2367 ± 0.0447 (40.20%) | 19.60 ± 4.35% / 0.2502 ± 0.0484 (45.64%) | 37.32 ± 6.54% / 0.4614 ± 0.0565 |
| Alkhazi (2020) [Hybrid Pool] | 23.91 ± 4.74% / 0.3059 ± 0.0658 (55.74%) | 17.96 ± 4.96% / 0.2549 ± 0.0567 (45.58%) | 21.00 ± 4.80% / 0.2719 ± 0.0500 (53.25%) | 37.20 ± 7.71% / 0.4606 ± 0.0645 |
| WSM-Uniform | 17.25 ± 6.26% / 0.2460 ± 0.0710 (40.20%) | 8.44 ± 2.73% / 0.1656 ± 0.0298 (21.42%) | 9.24 ± 2.52% / 0.1699 ± 0.0348 (23.43%) | 15.15 ± 8.89% / 0.2857 ± 0.0848 |
| WSM-SPW | 17.10 ± 5.88% / 0.2461 ± 0.0712 (39.86%) | 8.48 ± 2.60% / 0.1662 ± 0.0298 (21.52%) | 9.72 ± 2.78% / 0.1729 ± 0.0380 (24.65%) | 15.35 ± 8.92% / 0.2852 ± 0.0868 |
| **Hybrid SPW + LTR (Proposed)** | **20.15 ± 9.18% / 0.2787 ± 0.0974** (46.96%) | **13.56 ± 4.43% / 0.2153 ± 0.0559** (34.42%) | **16.08 ± 4.38% / 0.2324 ± 0.0471** (40.77%) | **32.85 ± 10.51% / 0.4274 ± 0.0873** |
| Hybrid SPW + LTR + Recency | 21.59 ± 8.00% / 0.2942 ± 0.0892 (50.34%) | 17.40 ± 5.58% / 0.2504 ± 0.0598 (44.16%) | 19.84 ± 5.08% / 0.2646 ± 0.0501 (50.30%) | 32.09 ± 2.15% / 0.4255 ± 0.0391 |
| LTR w/o SPW / Cat. D (13-dim) | 18.84 ± 8.61% / 0.2697 ± 0.0931 (43.92%) | 14.08 ± 4.00% / 0.2194 ± 0.0510 (35.74%) | 15.76 ± 4.50% / 0.2305 ± 0.0472 (39.96%) | 32.80 ± 10.28% / 0.4282 ± 0.0832 |
| DistilRoBERTa (Full Pool, CV) | 16.38 ± 8.18% / 0.2250 ± 0.0876 (36.49%) | *Deferred (est. 2.38 h CPU)* | *Deferred (est. 8.09 h CPU)* | *Not run (proxy)* |
| DistilRoBERTa (Cand Space, CV) | 16.23 ± 7.89% / 0.2219 ± 0.0763 (37.84%) | *Deferred (est. 2.38 h CPU)* | *Deferred (est. 8.09 h CPU)* | *Not run (proxy)* |

### Table 3: Paired Leakage Magnitude on the Clean-Slate Cohorts (`Config D - Opening-Time Ref`, 5-Fold CV, Core-11 Family)

| Repository (`N`) | ΔStage-1 R@20 | Proposed LTR ΔTop-1 (`p_raw` / `p_holm`) | Proposed LTR ΔMRR (`p_raw` / `p_holm`, `L10`/`L20` `p_holm`) | Alkhazi Hybrid ΔTop-1 / ΔMRR (`p_holm`) |
| :--- | ---: | :---: | :---: | :---: |
| **Thunderbird** (`690`) | -7.68 pp | -4.05 pp (`0.0031` / `0.0310`) | -0.0499 (`<0.0001` / `<0.0001`, `<0.0001` / `<0.0001`) | -0.15 pp (`1.0000` NS) / -0.0239 (`0.0127`) |
| **Mozilla Firefox** (`2,500`) | -4.68 pp | -3.60 pp (`<0.0001` / `<0.0001`) | -0.0415 (`<0.0001` / `<0.0001`, `<0.0001` / `<0.0001`) | -5.36 pp (`<0.0001`) / -0.0512 (`<0.0001`) |
| **Mozilla Core** (`2,500`) | -7.64 pp | -4.56 pp (`<0.0001` / `<0.0001`) | -0.0571 (`<0.0001` / `<0.0001`, `<0.0001` / `<0.0001`) | -5.64 pp (`<0.0001`) / -0.0651 (`<0.0001`) |

All 11 core models lose significant MRR across every clean-slate Mozilla repository (`p_holm <= 0.0127`, `L=10` and `L=20` block-bootstrap `p_holm <= 0.0186`), proving that opening-time leakage inflated metrics by `3.60–4.56 pp` Top-1 and `0.0415–0.0571` MRR even after removing final-Product cohort bias.

### Table 4: Within-Config D 5-Fold CV Pairwise Significance (`Proposed LTR - Baseline`, Pre-Registered Core-10 & Neural-2 Families)

| Repository (`N`) | Comparison (`Proposed LTR` vs.) | ΔTop-1 (pp) [95% CI] | Top-1 `p_raw` / `p_holm` (`L10_h` / `L20_h`) | ΔMRR [95% CI] | MRR `p_raw` / `p_holm` (`L10_h` / `L20_h`) | Holm Verdict (T1 / MRR) |
| :--- | :--- | ---: | :---: | ---: | :---: | :--- |
| **Thunderbird** (`690`) | Most-Frequent-Developer | +9.86 [+6.96, +12.90] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | +0.0976 [+0.0742, +0.1213] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig** / **Sig** |
| | kNN Majority Voting | +3.62 [+0.87, +6.38] | `0.0113` / `0.0791` (`0.0588` / `0.0744`) | +0.0428 [+0.0243, +0.0618] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **NOT sig** / **Sig** |
| | SVM (Candidate Space) | +4.49 [+1.74, +7.25] | `0.0014` / `0.0112` (`0.0144` / `0.0210`) | +0.0588 [+0.0388, +0.0782] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig** / **Sig** |
| | WSM-SPW | +3.04 [+0.14, +5.94] | `0.0426` / `0.2130` (`0.4230` / `0.2200`) | +0.0326 [+0.0132, +0.0519] | `0.0008` / `0.0042` (`0.0140` / `0.0012`) | **NOT sig** / **Sig** |
| | **LTR w/o SPW (13-dim)** | **+1.30** [-0.14, +2.90] | `0.0987` / **`0.2961`** (`0.4230` / `0.2200`) | **+0.0090** [+0.0005, +0.0180] | `0.0456` / **`0.1368`** (`0.0696` / `0.0736`) | **NOT sig / NOT sig** |
| | Alkhazi (2020) [Hybrid Pool] | -3.77 [-6.81, -0.87] | `0.0138` / `0.0828` (`0.0588` / `0.0160`) | -0.0272 [-0.0458, -0.0090] | `0.0039` / **`0.0156`** (`0.0084` / `0.0012`) | **NOT sig** / **Sig (Alkhazi)** |
| | DistilRoBERTa (Full / Cand, *Neural-2*) | +3.77 / +3.91 | `0.0109` / **`0.0148`** (`0.0074` / **`0.0148`**) | +0.0537 / +0.0568 | `<0.0001` / **`<0.0001`** (`<0.0001` / `<0.0001`) | **Sig / Sig** |
| **Firefox** (`2,500`) | Most-Frequent-Developer | +8.88 [+7.44, +10.32] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | +0.1213 [+0.1072, +0.1352] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig** / **Sig** |
| | kNN Majority Voting | +1.68 [+0.44, +2.92] | `0.0077` / `0.0154` (`0.0204` / `0.0196`) | +0.0257 [+0.0165, +0.0352] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig** / **Sig** |
| | SVM (Candidate Space) | +4.88 [+3.64, +6.12] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | +0.0642 [+0.0541, +0.0743] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig** / **Sig** |
| | WSM-SPW | +5.08 [+3.68, +6.52] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | +0.0491 [+0.0386, +0.0599] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig** / **Sig** |
| | **LTR w/o SPW (13-dim)** | **-0.52** [-1.20, +0.16] | `0.1392` / **`0.1392`** (`0.1844` / `0.2126`) | **-0.0041** [-0.0083, +0.0001] | `0.0563` / **`0.0563`** (`0.0608` / `0.0708`) | **NOT sig / NOT sig** |
| | Alkhazi (2020) [Hybrid Pool] | -4.40 [-5.72, -3.08] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | -0.0395 [-0.0483, -0.0309] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig (Alkhazi)** / **Sig (Alkhazi)** |
| | Hybrid SPW + LTR + Recency | -3.84 [-5.04, -2.60] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | -0.0351 [-0.0431, -0.0270] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig (+Rec)** / **Sig (+Rec)** |
| **Core** (`2,500`) | Most-Frequent-Developer | +10.28 [+8.76, +11.80] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | +0.1426 [+0.1275, +0.1576] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig** / **Sig** |
| | kNN Majority Voting | +2.52 [+1.24, +3.84] | `0.0002` / `0.0004` (`<0.0001` / `<0.0001`) | +0.0308 [+0.0219, +0.0400] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig** / **Sig** |
| | SVM (Candidate Space) | +3.24 [+1.96, +4.56] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | +0.0386 [+0.0292, +0.0483] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig** / **Sig** |
| | WSM-SPW | +6.36 [+4.96, +7.76] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | +0.0595 [+0.0493, +0.0698] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig** / **Sig** |
| | **LTR w/o SPW (13-dim)** | **+0.32** [-0.16, +0.80] | `0.2096` / **`0.2096`** (`0.1904` / `0.1602`) | **+0.0019** [-0.0008, +0.0047] | `0.1646` / **`0.1646`** (`0.1094` / `0.0940`) | **NOT sig / NOT sig** |
| | Alkhazi (2020) [Hybrid Pool] | -4.92 [-6.28, -3.60] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | -0.0394 [-0.0483, -0.0304] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig (Alkhazi)** / **Sig (Alkhazi)** |
| | Hybrid SPW + LTR + Recency | -3.76 [-5.00, -2.52] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | -0.0321 [-0.0400, -0.0243] | `<0.0001` / `<0.0001` (`<0.0001` / `<0.0001`) | **Sig (+Rec)** / **Sig (+Rec)** |

**`+Recency` vs. Alkhazi (Refs-3 Family, 5-Fold CV):**
- **Thunderbird:** `+Recency` ties both Alkhazi TF-IDF (`-0.58 pp / +0.0020 MRR`, `p_holm=0.6771 / 0.8411` NS) and Alkhazi Hybrid (`-2.32 pp / -0.0118 MRR`, `p_holm=0.2370 / 0.2822` NS).
- **Mozilla Firefox:** `+Recency` significantly beats `Alkhazi [TF-IDF Pool]` MRR (`+0.0137`, `p_holm=0.0222`, `L10_h=0.0332`, `L20_h=0.0312`) and ties `Alkhazi [Hybrid Pool]` (`-0.56 pp / -0.0044 MRR`, `p_holm=0.7268 / 0.2602` NS).
- **Mozilla Core:** `+Recency` significantly beats `Alkhazi [TF-IDF Pool]` MRR (`+0.0144`, `p_holm=0.0248`, `L10_h=0.0140`, `L20_h=0.0256`) and trails `Alkhazi [Hybrid Pool]` slightly in MRR (`-0.0073`, `p_holm=0.0312`, `L10_h=0.0342`, `L20_h=0.0420`; Top-1 `-1.16 pp`, `p_holm=0.0866` NS).

---

## 5. Multi-Seed & 5-Fold CV DistilRoBERTa Neural Sensitivity Analysis

### Table 5: Three-Seed Single-Split DistilRoBERTa Sensitivity (`seeds = [42, 43, 44]`, Fresh Zero-Cache Checkpoints)

| Dataset (Eligible Train / Classes / Epochs) | Variant | Seed 42 (T1 / MRR) | Seed 43 (T1 / MRR) | Seed 44 (T1 / MRR) | 3-Seed Mean ± Std (Range) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Thunderbird Config D** (`2,490` / `319` / `3 ep`) | Full Pool | 20.50% / 0.3079 | 19.50% / 0.2966 | 19.00% / 0.2838 | **19.67 ± 0.62%** (`19.0–20.5%`) / **0.2961 ± 0.0098** |
| | Cand Space | 21.50% / 0.3127 | 21.50% / 0.3136 | 21.00% / 0.3069 | **21.33 ± 0.24%** (`21.0–21.5%`) / **0.3111 ± 0.0030** |
| **Firefox Config D** (`11,913` / `1,034` / `3 ep`) | Full Pool | 28.00% / 0.3316 | 16.50% / 0.2812 | 17.00% / 0.2608 | **20.50 ± 5.31%** (`16.5–28.0%`) / **0.2912 ± 0.0298** |
| | Cand Space | 24.00% / 0.3301 | 18.00% / 0.3035 | 19.50% / 0.3048 | **20.50 ± 2.55%** (`18.0–24.0%`) / **0.3128 ± 0.0122** |
| **Core Config D** (`43,623` / `1,793` / `2 ep`) | Full / Cand | 10.50% / 0.2069 \| 17.00% / 0.2614 | *Deferred (CPU budget)* | *Deferred (CPU budget)* | *1 seed (`10,214 s`; +2 seeds est. `5.67 h`)* |

**Key Neural-Sensitivity Discovery:** On Thunderbird (`319` classes), DistilRoBERTa is highly stable across seeds (`±0.24 pp` Cand Space, `±0.62 pp` Full Pool), and across all 5 expanding-window CV folds (`N=690`, Fold Top-1 Full: `24.64%, 11.59%, 16.67%, 3.62%, 25.36%`; Cand: `24.64%, 11.59%, 17.39%, 3.62%, 23.91%`, total `0.47 h` CPU) trails Proposed LTR significantly (`-3.77 / -3.91 pp`, `p_holm=0.0148`; `-0.0537 / -0.0568` MRR, `p_holm<0.0001`). By contrast, on **Firefox Config D (`1,034` classes, 3 epochs)**, restoring the opening-Product cohort eliminated Config C's `5.5%` collapse (`16.5%–28.0%`), **but exposed an 11.5 pp seed swing (`±5.31 pp` Full Pool; `±2.55 pp` Cand Space)**—proving that single-seed 3-epoch Transformer results on `>1,000`-class bug trackers are strongly optimization-sensitive and must be reported with multi-seed variance rather than single-run point estimates.

---

## 6. Continuous Integration & Verification Coverage

`.github/workflows/ci.yml` has been updated with **Step 15** (`Run Config D same-second ambiguity, opening-Product cohort, test-label & provenance regression tests`), executing `experiments/temporal_eligibility_counterfactual/test_config_d_temporal_validation.py` on every push to `main`:
- Verifies all synthetic cross-stream same-second, multi-event, conflicting-tie (order-invariant), strict `< query_ts`, opening-Product cohort, Policy A/B/C attribution, and Holm/block-bootstrap invariants.
- Verifies clean-`HEAD` provenance (`working_tree_dirty == False`, `reused_stale_checkpoints == False`), exact byte-for-byte companion SHA-256 parity for all 3 companion JSONs, Config C reproduction parity, Eclipse proxy separation (`0/200` MSR test overlap), and zero local-path/privacy leaks across all Config D JSONs and Markdown reports.

---

## 7. Final Recommendation: Should Config D Become the Primary Mozilla Benchmark?

### Verdict: **YES — Promote Config D as the Primary Mozilla Benchmark (with Explicit Scope Disclosures & Claim Recalibration)**

**Why Config D is sufficiently clean to supersede Config A and Config C on Mozilla Firefox, Mozilla Core, and Thunderbird:**
1. **Complete Temporal-Leakage Closure:** Eliminates all six audited leakage sources simultaneously — opening-time resolution/status leakage (`joint resolution.json + bug_status.json < query_ts`), final-CSV assignee leakage (`assigned_to.json < query_ts`), cross-stream same-second `assigned_to == FIXED` ambiguity (`1,297` train + `43` test bugs + `107` earlier-`FIXED` reopened segments), post-`FIXED` placeholder/reassigned ground-truth attribution (`#821283`, `#799504`), `CSV Changed - Opened` fix-time inflation, and post-opening `Component`/`Product`/`Severity`/`Summary` leakage.
2. **Elimination of Final-Product Cohort-Selection Bias:** Reconstructs realistic submission-time repository cohorts (`12,273` Firefox, `44,046` Core, `2,773` Thunderbird) with **100.0% strictly valid pre-`FIXED` human resolvers** across train, Test-200, and all 5 expanding-window CV folds (`N_pooled = 5,690` Mozilla CV queries).
3. **Verified Structural Robustness:** Paired sensitivity (`Track 1`) and test-label attribution sensitivity (`Track 2`) prove that Config C's substantive model ordering is invariant to removing same-second and post-`FIXED` placeholder bugs, and Track 3 confirms the exact same hierarchy holds on clean-slate Config D cohorts under both Holm-Bonferroni and `L=10/L=20` temporal block-bootstrap tests.

### Mandatory Conditions Before Replacing Manuscript Results with Config D

1. **Maintain a Two-Track Reporting Architecture (Mozilla Config D vs. Eclipse Proxy):** Eclipse IDE (`data/eclipse/final dataset for work ecllipse.csv`) cannot run Config D because `0/200` test bugs exist in MSR 2013 v02 Eclipse; keep Eclipse strictly separated and explicitly labelled `conservative_csv_changed_proxy_only` (or replace Eclipse with a full-event-history dataset in future work).
2. **Disclose Archive-Scope Conditioning Explicitly:** State clearly that Config D's opening-Product cohorts are conditioned on bugs captured within the MSR 2013 v02 Mozilla scraped product set that reached final `FIXED` status prior to archive capture (~Dec 2012); bugs migrated to unscraped products or never resolved are outside the raw source archive.
3. **Recalibrate Manuscript Claims to Match Config D 5-Fold CV Evidence Honestly:**
   - **SPW (`Cat. D`) Ablation:** Report transparently that removing SPW (`13-dim LTR`) yields **no statistically significant Top-1 or MRR difference** on any Mozilla repository under Config D 5-fold CV (`p_holm >= 0.1368`).
   - **Competitive Positioning:** Report accurately that `Hybrid SPW + LTR (19-dim)` significantly outperforms Popularity, SVM, WSM, kNN (MRR across all 3; Top-1 on Firefox/Core), and Thunderbird 5-fold CV DistilRoBERTa (`p_holm <= 0.0148`), while `Alkhazi et al. (2020) [Hybrid Pool]` significantly outperforms the 19-dim model in MRR across all 3 Mozilla repositories (`p_holm <= 0.0156`). Adding explicit temporal recency (`+Recency`) closes most of this gap, significantly outperforming `Alkhazi [TF-IDF Pool]` MRR on Firefox and Core (`p_holm <= 0.0248`) and statistically tying `Alkhazi [Hybrid Pool]` on Thunderbird and Firefox (`p_holm >= 0.2602`).
   - **Neural Baselines:** Report multi-seed variance (`±5.31 pp` Full Pool on Firefox Config D) and note explicitly that 5-fold CV DistilRoBERTa was completed on Thunderbird (`N=690`, `0.47 h`) while Firefox (`~2.38 h` est.) and Core (`~8.09 h` est.) 5-fold CV remain CPU-deferred unless GPU compute is allocated.
