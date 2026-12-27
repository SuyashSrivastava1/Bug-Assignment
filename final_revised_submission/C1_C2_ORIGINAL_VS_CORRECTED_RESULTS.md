# Original (Pre-C-1/C-2) vs. Corrected (Strict C-1/C-2) Complete Numerical Comparison

> **Later change:** this report describes the original corrected run, where bootstrap p-values were stored as `b / n`. They are now `(b + 1) / (n + 1)` (`scripts/apply_finite_resampling_correction.py`), so p-values here differ slightly from the manuscript and the checksums of regenerated files no longer apply. Effect sizes, confidence intervals and all conclusions at the 0.05 level are unchanged.

**Manuscript ID:** Access-2026-58588  
**Original Snapshot:** `results/original_canonical_results_pre_c1_c2.json`  
**Corrected Snapshot:** `results/canonical_results.json`  
**Generated Programmatically (UTC):** `2026-12-27 09:04:00 UTC`  

Every numerical entry below is computed directly from the two canonical JSON archives without manual transcription.

---

## 1. Dataset Cohort & Structural Characteristics Comparison

| Repository | Track | Bugs (Orig -> Corr, Delta) | Devs (Orig -> Corr) | Comps (Orig -> Corr) | Singletons % | Top-10 % | In-Train UB (Test) | CV N (Orig -> Corr) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mozilla Firefox** | Track 1 (Strict Event-History) | 9,589 -> **12,273** (+2,684) | 847 -> 1,047 | 47 -> 64 | 41.91% -> 41.26% | 27.54% -> 21.39% | 96.50% -> 96.00% | 2,395 -> 2,500 |
| **Mozilla Core** | Track 1 (Strict Event-History) | 50,840 -> **44,046** (-6,794) | 2,000 -> 1,808 | 176 -> 295 | 35.30% -> 34.07% | 16.35% -> 16.07% | 97.00% -> 96.50% | 2,500 -> 2,500 |
| **Thunderbird** | Track 1 (Strict Event-History) | 2,909 -> **2,773** (-136) | 339 -> 346 | 21 -> 23 | 47.79% -> 48.84% | 53.11% -> 52.61% | 90.50% -> 89.00% | 725 -> 690 |
| **Eclipse IDE** | Track 2 (Conservative CSV-Changed Proxy Only) | 9,562 -> **9,562** (+0) | 187 -> 187 | 23 -> 23 | 22.99% -> 22.99% | 66.94% -> 66.94% | 78.50% -> 78.50% | 2,390 -> 2,390 |

*Why Mozilla Firefox grew (`+2,684` bugs) while Mozilla Core shrank (`-6,794` bugs):* Partitioning strictly by **opening-time `Product`** (fixing C-2 cohort-selection bias) retained `3,359` Firefox-opened bugs later moved into Core/other products after triage, while excluding `902` Core Category 4b same-second ties, `834` Category 3 post-`FIXED` placeholder attributions, `142` Category 4 post-`FIXED` transfers, and bugs originally opened in Firefox/other products.

---

## 2. Single-Split Held-Out Test Comparison ($N = 200$ per Repository)

### 2.1 Mozilla Firefox — Track 1 (Strict Event-History)

- **Stage-1 Recall@20:** `63.00%` -> **`58.50%`** (`-4.50 pp`)
- **Average Unique Candidates ($|C_i|$):** `12.63` -> **`12.94`** (`+0.31`)

| Model | Orig Top-1 / 3 / 5 (%) | Corr Top-1 / 3 / 5 (%) | Delta Top-1 | Orig MRR | Corr MRR | Delta MRR | Corr vs. LTR MRR $p_{\text{holm}}$ | Corr Exact McNemar (Top-1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Most-Frequent-Developer (Popularity) | 0.50 / 3.50 / 6.50 | **0.50 / 3.00 / 8.00** | `+0.00 pp` | 0.0520 | **0.0530** | `+0.0010` | `< 0.0001` | `< 0.0001` |
| TF-IDF + Cosine [Val-Selected Top-5 Sum] | 22.00 / 40.00 / 48.50 | **23.00 / 37.50 / 46.00** | `+1.00 pp` | 0.3398 | **0.3383** | `-0.0015` | `0.0988` | `0.6776` |
| BM25 [Val-Selected Top-5 Sum] | 24.00 / 38.00 / 46.00 | **25.50 / 35.50 / 44.00** | `+1.50 pp` | 0.3475 | **0.3444** | `-0.0031` | `0.2748` | `0.8555` |
| SBERT + Cosine [Val-Selected Top-5 Sum] | 25.50 / 44.00 / 52.00 | **23.00 / 41.00 / 50.50** | `-2.50 pp` | 0.3769 | **0.3494** | `-0.0275` | `0.2748` | `0.7111` |
| kNN Majority Voting | 24.50 / 44.50 / 53.50 | **25.00 / 44.00 / 52.00** | `+0.50 pp` | 0.3648 | **0.3580** | `-0.0068` | `0.2748` | `1.0000` |
| SVM (Candidate Space) | 23.50 / 44.00 / 54.50 | **21.50 / 41.00 / 46.00** | `-2.00 pp` | 0.3562 | **0.3258** | `-0.0304` | `0.0414` | `0.3449` |
| SVM (Full Pool) | 22.00 / 39.50 / 49.00 | **20.00 / 34.50 / 42.00** | `-2.00 pp` | 0.3295 | **0.2930** | `-0.0365` | `0.0027` | `0.1360` |
| Alkhazi et al. (2020) [TF-IDF Pool] | 36.00 / 50.00 / 56.50 | **37.00 / 50.50 / 54.50** | `+1.00 pp` | 0.4355 | **0.4459** | `+0.0104` | `0.0133` | `< 0.0001` |
| Alkhazi et al. (2020) [Hybrid Pool] | 35.50 / 55.50 / 62.00 | **37.50 / 51.50 / 57.50** | `+2.00 pp` | 0.4558 | **0.4537** | `-0.0021` | `< 0.0001` | `< 0.0001` |
| DistilRoBERTa (Full Pool) | 28.00 / 35.00 / 36.00 | **22.00 / 33.50 / 35.00** | `-6.00 pp` | 0.3536 | **0.2950** | `-0.0586` | `0.0414` | `0.5831` |
| DistilRoBERTa (Cand. Space) | 26.50 / 38.50 / 51.00 | **19.50 / 34.50 / 42.50** | `-7.00 pp` | 0.3610 | **0.3022** | `-0.0588` | `0.0032` | `0.1641` |
| WSM-Uniform ($W_j = 1/6$) | 18.00 / 33.00 / 44.00 | **12.50 / 29.50 / 43.50** | `-5.50 pp` | 0.2933 | **0.2438** | `-0.0495` | `< 0.0001` | `0.0003` |
| WSM-SPW (Dynamic Weights) | 18.00 / 34.00 / 45.00 | **13.00 / 30.00 / 44.50** | `-5.00 pp` | 0.2971 | **0.2506** | `-0.0465` | `< 0.0001` | `0.0004` |
| Hybrid SPW + LTR (Proposed, 19-dim) | 31.50 / 51.50 / 58.00 | **24.50 / 50.00 / 56.50** | `-7.00 pp` | 0.4261 | **0.3795** | `-0.0466` | *(reference)* | *(reference)* |
| Hybrid SPW + LTR + Recency (22-dim) | 36.00 / 56.00 / 61.00 | **35.00 / 54.00 / 58.00** | `-1.00 pp` | 0.4627 | **0.4455** | `-0.0172` | `0.0002` *(raw)* | `0.0005` |

### 2.2 Mozilla Core — Track 1 (Strict Event-History)

- **Stage-1 Recall@20:** `53.50%` -> **`50.00%`** (`-3.50 pp`)
- **Average Unique Candidates ($|C_i|$):** `13.23` -> **`13.68`** (`+0.45`)

| Model | Orig Top-1 / 3 / 5 (%) | Corr Top-1 / 3 / 5 (%) | Delta Top-1 | Orig MRR | Corr MRR | Delta MRR | Corr vs. LTR MRR $p_{\text{holm}}$ | Corr Exact McNemar (Top-1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Most-Frequent-Developer (Popularity) | 5.00 / 6.00 / 6.00 | **4.50 / 5.00 / 5.50** | `-0.50 pp` | 0.0739 | **0.0650** | `-0.0089` | `< 0.0001` | `< 0.0001` |
| TF-IDF + Cosine [Val-Selected Top-5 Sum] | 22.50 / 39.00 / 44.00 | **19.00 / 32.00 / 37.00** | `-3.50 pp` | 0.3257 | **0.2756** | `-0.0501` | `0.1908` | `0.3075` |
| BM25 [Val-Selected Top-5 Sum] | 24.00 / 37.00 / 43.50 | **20.00 / 31.50 / 36.50** | `-4.00 pp` | 0.3330 | **0.2810** | `-0.0520` | `0.5515` | `0.5572` |
| SBERT + Cosine [Val-Selected Top-5 Sum] | 22.50 / 39.00 / 44.50 | **21.00 / 32.50 / 37.50** | `-1.50 pp` | 0.3345 | **0.2956** | `-0.0389` | `0.7510` | `0.8642` |
| kNN Majority Voting | 23.00 / 42.50 / 47.00 | **21.00 / 36.00 / 41.50** | `-2.00 pp` | 0.3365 | **0.2988** | `-0.0377` | `0.7510` | `0.8506` |
| SVM (Candidate Space) | 26.50 / 40.00 / 43.50 | **22.00 / 32.50 / 37.00** | `-4.50 pp` | 0.3430 | **0.2906** | `-0.0524` | `0.6532` | `1.0000` |
| SVM (Full Pool) | 26.00 / 36.50 / 41.00 | **22.00 / 31.00 / 36.50** | `-4.00 pp` | 0.3249 | **0.2850** | `-0.0399` | `0.6532` | `1.0000` |
| Alkhazi et al. (2020) [TF-IDF Pool] | 36.00 / 45.50 / 49.00 | **30.00 / 41.50 / 43.50** | `-6.00 pp` | 0.4152 | **0.3596** | `-0.0556` | `0.1744` | `0.0052` |
| Alkhazi et al. (2020) [Hybrid Pool] | 38.00 / 49.50 / 52.50 | **34.00 / 43.50 / 47.50** | `-4.00 pp` | 0.4418 | **0.3957** | `-0.0461` | `< 0.0001` | `< 0.0001` |
| DistilRoBERTa (Full Pool) | 17.00 / 32.00 / 37.00 | **10.50 / 24.00 / 33.00** | `-6.50 pp` | 0.2768 | **0.2070** | `-0.0698` | `0.0022` | `0.0011` |
| DistilRoBERTa (Cand. Space) | 21.00 / 36.00 / 41.50 | **17.00 / 32.00 / 36.50** | `-4.00 pp` | 0.3044 | **0.2614** | `-0.0430` | `0.1855` | `0.1641` |
| WSM-Uniform ($W_j = 1/6$) | 16.00 / 34.50 / 44.50 | **15.00 / 29.50 / 40.00** | `-1.00 pp` | 0.2754 | **0.2500** | `-0.0254` | `0.0160` | `0.0288` |
| WSM-SPW (Dynamic Weights) | 16.00 / 37.50 / 45.00 | **16.50 / 30.00 / 40.50** | `+0.50 pp` | 0.2831 | **0.2592** | `-0.0239` | `0.0882` | `0.0989` |
| Hybrid SPW + LTR (Proposed, 19-dim) | 27.50 / 43.00 / 48.50 | **22.00 / 38.50 / 44.00** | `-5.50 pp` | 0.3606 | **0.3139** | `-0.0467` | *(reference)* | *(reference)* |
| Hybrid SPW + LTR + Recency (22-dim) | 34.50 / 48.50 / 51.50 | **30.50 / 44.00 / 47.50** | `-4.00 pp` | 0.4164 | **0.3778** | `-0.0386` | `< 0.0001` *(raw)* | `0.0009` |

### 2.3 Thunderbird — Track 1 (Strict Event-History)

- **Stage-1 Recall@20:** `63.50%` -> **`59.50%`** (`-4.00 pp`)
- **Average Unique Candidates ($|C_i|$):** `12.01` -> **`12.28`** (`+0.27`)

| Model | Orig Top-1 / 3 / 5 (%) | Corr Top-1 / 3 / 5 (%) | Delta Top-1 | Orig MRR | Corr MRR | Delta MRR | Corr vs. LTR MRR $p_{\text{holm}}$ | Corr Exact McNemar (Top-1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Most-Frequent-Developer (Popularity) | 0.00 / 2.50 / 24.50 | **0.00 / 2.50 / 26.50** | `+0.00 pp` | 0.1257 | **0.1257** | `+0.0000` | `< 0.0001` | `< 0.0001` |
| TF-IDF + Cosine [Val-Selected Top-5 Sum] | 22.00 / 41.50 / 51.00 | **22.50 / 42.00 / 50.50** | `+0.50 pp` | 0.3521 | **0.3499** | `-0.0022` | `< 0.0001` | `< 0.0001` |
| BM25 [Val-Selected Top-5 Sum] | 23.00 / 41.00 / 53.00 | **25.00 / 41.00 / 51.50** | `+2.00 pp` | 0.3587 | **0.3658** | `+0.0071` | `0.0012` | `0.0019` |
| SBERT + Cosine [Val-Selected Top-5 Sum] | 24.00 / 45.50 / 53.00 | **26.00 / 46.50 / 54.00** | `+2.00 pp` | 0.3717 | **0.3885** | `+0.0168` | `0.0096` | `0.0013` |
| kNN Majority Voting | 25.00 / 42.00 / 53.50 | **24.50 / 43.00 / 49.50** | `-0.50 pp` | 0.3594 | **0.3513** | `-0.0081` | `< 0.0001` | `0.0002` |
| SVM (Candidate Space) | 23.50 / 38.50 / 46.50 | **25.00 / 39.50 / 45.00** | `+1.50 pp` | 0.3375 | **0.3417** | `+0.0042` | `< 0.0001` | `0.0015` |
| SVM (Full Pool) | 22.50 / 36.50 / 42.00 | **24.00 / 38.50 / 44.50** | `+1.50 pp` | 0.3205 | **0.3320** | `+0.0115` | `< 0.0001` | `0.0006` |
| Alkhazi et al. (2020) [TF-IDF Pool] | 31.50 / 54.50 / 58.50 | **39.50 / 54.50 / 59.00** | `+8.00 pp` | 0.4295 | **0.4745** | `+0.0450` | `0.1466` | `0.2005` |
| Alkhazi et al. (2020) [Hybrid Pool] | 32.00 / 55.50 / 62.00 | **39.50 / 54.50 / 58.50** | `+7.50 pp` | 0.4487 | **0.4728** | `+0.0241` | `0.1038` | `0.1516` |
| DistilRoBERTa (Full Pool) | 24.00 / 44.50 / 53.00 | **20.50 / 32.50 / 45.00** | `-3.50 pp` | 0.3801 | **0.3079** | `-0.0722` | `< 0.0001` | `0.0004` |
| DistilRoBERTa (Cand. Space) | 27.50 / 46.00 / 51.00 | **21.50 / 36.00 / 44.00** | `-6.00 pp` | 0.3873 | **0.3127** | `-0.0746` | `< 0.0001` | `0.0005` |
| WSM-Uniform ($W_j = 1/6$) | 22.00 / 48.50 / 55.50 | **22.00 / 49.00 / 52.50** | `+0.00 pp` | 0.3636 | **0.3584** | `-0.0052` | `< 0.0001` | `0.0001` |
| WSM-SPW (Dynamic Weights) | 24.50 / 49.00 / 55.50 | **24.00 / 49.50 / 52.00** | `-0.50 pp` | 0.3788 | **0.3712** | `-0.0076` | `0.0005` | `0.0014` |
| Hybrid SPW + LTR (Proposed, 19-dim) | 37.00 / 51.00 / 57.50 | **35.50 / 51.50 / 55.50** | `-1.50 pp` | 0.4607 | **0.4465** | `-0.0142` | *(reference)* | *(reference)* |
| Hybrid SPW + LTR + Recency (22-dim) | 34.00 / 55.00 / 61.50 | **34.00 / 55.50 / 58.50** | `+0.00 pp` | 0.4513 | **0.4422** | `-0.0091` | `0.7845` *(raw)* | `0.7011` |

### 2.4 Eclipse IDE — Track 2 (Conservative CSV-Changed Proxy Only)

- **Stage-1 Recall@20:** `49.00%` -> **`45.50%`** (`-3.50 pp`)
- **Average Unique Candidates ($|C_i|$):** `10.77` -> **`10.71`** (`-0.06`)

| Model | Orig Top-1 / 3 / 5 (%) | Corr Top-1 / 3 / 5 (%) | Delta Top-1 | Orig MRR | Corr MRR | Delta MRR | Corr vs. LTR MRR $p_{\text{holm}}$ | Corr Exact McNemar (Top-1) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Most-Frequent-Developer (Popularity) | 0.00 / 27.50 / 32.50 | **0.00 / 27.50 / 32.50** | `+0.00 pp` | 0.1646 | **0.1640** | `-0.0006` | `< 0.0001` | `< 0.0001` |
| TF-IDF + Cosine [Val-Selected Top-5 Sum] | 18.00 / 27.50 / 35.00 | **17.00 / 26.50 / 33.50** | `-1.00 pp` | 0.2663 | **0.2540** | `-0.0123` | `0.0088` | `0.0755` |
| BM25 [Val-Selected Top-5 Sum] | 16.00 / 29.50 / 33.50 | **15.00 / 28.50 / 32.50** | `-1.00 pp` | 0.2551 | **0.2453** | `-0.0098` | `0.0027` | `0.0125` |
| SBERT + Cosine [Val-Selected Top-5 Sum] | 14.50 / 24.50 / 34.00 | **14.00 / 24.50 / 33.50** | `-0.50 pp` | 0.2351 | **0.2301** | `-0.0050` | `0.0010` | `0.0037` |
| kNN Majority Voting | 18.50 / 31.50 / 40.00 | **18.00 / 30.00 / 37.00** | `-0.50 pp` | 0.2661 | **0.2542** | `-0.0119` | `0.0088` | `0.1686` |
| SVM (Candidate Space) | 21.00 / 33.00 / 40.00 | **19.50 / 30.00 / 36.00** | `-1.50 pp` | 0.2848 | **0.2623** | `-0.0225` | `0.0120` | `0.4049` |
| SVM (Full Pool) | 21.00 / 32.00 / 37.50 | **19.50 / 28.50 / 34.00** | `-1.50 pp` | 0.2883 | **0.2647** | `-0.0236` | `0.0198` | `0.4244` |
| Alkhazi et al. (2020) [TF-IDF Pool] | 30.50 / 46.00 / 49.00 | **30.00 / 43.00 / 46.00** | `-0.50 pp` | 0.3811 | **0.3702** | `-0.0109` | `0.0160` | `0.0052` |
| Alkhazi et al. (2020) [Hybrid Pool] | 29.00 / 43.00 / 46.00 | **27.50 / 42.00 / 44.00** | `-1.50 pp` | 0.3658 | **0.3483** | `-0.0175` | `0.0198` | `0.0433` |
| DistilRoBERTa (Full Pool) | 16.00 / 26.50 / 36.00 | **15.50 / 26.00 / 32.00** | `-0.50 pp` | 0.2617 | **0.2502** | `-0.0115` | `0.0160` | `0.0241` |
| DistilRoBERTa (Cand. Space) | 17.50 / 32.50 / 43.50 | **16.50 / 30.50 / 40.00** | `-1.00 pp` | 0.2705 | **0.2565** | `-0.0140` | `0.0114` | `0.0708` |
| WSM-Uniform ($W_j = 1/6$) | 4.00 / 28.50 / 40.00 | **4.00 / 27.50 / 35.50** | `+0.00 pp` | 0.1815 | **0.1714** | `-0.0101` | `< 0.0001` | `< 0.0001` |
| WSM-SPW (Dynamic Weights) | 5.00 / 26.50 / 40.00 | **4.50 / 25.00 / 35.00** | `-0.50 pp` | 0.1846 | **0.1703** | `-0.0143` | `< 0.0001` | `< 0.0001` |
| Hybrid SPW + LTR (Proposed, 19-dim) | 23.50 / 42.50 / 46.50 | **22.00 / 39.00 / 42.00** | `-1.50 pp` | 0.3339 | **0.3119** | `-0.0220` | *(reference)* | *(reference)* |
| Hybrid SPW + LTR + Recency (22-dim) | 25.00 / 43.50 / 47.00 | **26.50 / 42.00 / 44.00** | `+1.50 pp` | 0.3441 | **0.3435** | `-0.0006` | `0.0203` *(raw)* | `0.0636` |

---

## 3. Adjacent 200-Bug Temporal Validation Split Comparison

| Repository | Stage-1 R@20 (Orig -> Corr) | WSM-SPW Top-1 / MRR (Orig -> Corr) | Hybrid SPW + LTR Top-1 / MRR (Orig -> Corr) | +Recency Top-1 / MRR (Orig -> Corr) | Alkhazi [Hybrid] Top-1 / MRR (Orig -> Corr) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mozilla Firefox** | 54.50% -> 42.00% | 19.00/0.2910 -> 11.00/0.1837 | 28.50/0.3767 -> **13.00/0.2328** | 29.00/0.3983 -> **21.00/0.2850** | 35.00/0.4339 -> 25.00/0.3132 |
| **Mozilla Core** | 52.50% -> 48.50% | 13.50/0.2423 -> 13.50/0.2363 | 29.00/0.3603 -> **28.50/0.3405** | 34.00/0.4056 -> **31.00/0.3718** | 32.00/0.3966 -> 29.50/0.3608 |
| **Thunderbird** | 52.50% -> 45.50% | 14.50/0.2686 -> 13.50/0.2348 | 28.50/0.3615 -> **19.00/0.2795** | 31.50/0.3949 -> **30.00/0.3600** | 28.00/0.3779 -> 30.50/0.3605 |
| **Eclipse IDE** | 56.50% -> 45.50% | 8.00/0.2053 -> 6.50/0.1741 | 22.00/0.3617 -> **15.00/0.2721** | 30.00/0.4229 -> **20.00/0.3135** | 33.50/0.4318 -> 26.00/0.3483 |

---

## 4. Stage-2 Conditional Ranking Fidelity Comparison ($d^* \in C_i$, $K = 20$)

| Repository | Model | Single-Split Cond. Top-1 / MRR (Orig -> Corr) | Single-Split Miss % (Orig -> Corr) | 5-Fold CV Cond. Top-1 / MRR (Orig -> Corr) | 5-Fold CV Miss % (Orig -> Corr) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Mozilla Firefox** | Hybrid SPW + LTR | 50.00% / 0.6763 -> **41.88% / 0.6488** | 50.00% -> 58.12% | 40.33% / 0.5767 -> **35.13% / 0.5483** | 59.67% -> 64.87% |
| **Mozilla Firefox** | Hybrid SPW + LTR + Recency | 57.14% / 0.7345 -> **59.83% / 0.7615** | 42.86% -> 40.17% | 41.95% / 0.6168 -> **44.97% / 0.6389** | 58.05% -> 55.03% |
| **Mozilla Core** | Hybrid SPW + LTR | 51.40% / 0.6740 -> **44.00% / 0.6279** | 48.60% -> 56.00% | 42.46% / 0.6075 -> **40.97% / 0.5916** | 57.54% -> 59.03% |
| **Mozilla Core** | Hybrid SPW + LTR + Recency | 64.49% / 0.7783 -> **61.00% / 0.7556** | 35.51% -> 39.00% | 50.28% / 0.6863 -> **50.20% / 0.6712** | 49.72% -> 49.80% |
| **Thunderbird** | Hybrid SPW + LTR | 58.27% / 0.7255 -> **59.66% / 0.7503** | 41.73% -> 40.34% | 45.57% / 0.6393 -> **46.96% / 0.6497** | 54.43% -> 53.04% |
| **Thunderbird** | Hybrid SPW + LTR + Recency | 53.54% / 0.7106 -> **57.14% / 0.7432** | 46.46% -> 42.86% | 45.57% / 0.6428 -> **50.34% / 0.6857** | 54.43% -> 49.66% |
| **Eclipse IDE** | Hybrid SPW + LTR | 47.96% / 0.6815 -> **48.35% / 0.6854** | 52.04% -> 51.65% | 57.26% / 0.7306 -> **53.52% / 0.7021** | 42.74% -> 46.48% |
| **Eclipse IDE** | Hybrid SPW + LTR + Recency | 51.02% / 0.7023 -> **58.24% / 0.7549** | 48.98% -> 41.76% | 52.63% / 0.7103 -> **51.93% / 0.6982** | 47.37% -> 48.07% |

---

## 5. Five-Fold Expanding-Window Temporal Cross-Validation Comparison

### 5.1 Mozilla Firefox — Track 1 (Strict Event-History) ($N$: `2,395` -> **`2,500`**)

- **Stage-1 Recall@20 Mean ± Std:** `43.59 ± 9.14%` -> **`39.40 ± 5.58%`** (`-4.19 pp`)

| Model | Orig Top-1 / MRR | Corr Top-1 ± Std / Top-3 / Top-5 (%) | Corr MRR ± Std | Delta Top-1 / MRR | Corr LTR−Base Delta MRR [95% CI] | Corr MRR $p_{\text{holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Most-Frequent-Developer | 5.59% / 0.1142 | **4.68 ± 4.45** / 7.92 / 13.72 | **0.0940 ± 0.0439** | `-0.91 pp` / `-0.0202` | `+0.1221` `[+0.1081, +0.1359]` | `< 0.0001` |
| kNN Majority Voting | 14.20% / 0.2191 | **11.88 ± 4.58** / 22.16 / 27.84 | **0.1896 ± 0.0549** | `-2.32 pp` / `-0.0295` | `+0.0264` `[+0.0173, +0.0356]` | `< 0.0001` |
| SVM (Candidate Space) | 11.40% / 0.1898 | **8.68 ± 3.30** / 17.00 / 22.56 | **0.1511 ± 0.0468** | `-2.72 pp` / `-0.0387` | `+0.0649` `[+0.0546, +0.0753]` | `< 0.0001` |
| SVM (Full Pool) | 10.35% / 0.1705 | **8.08 ± 2.80** / 15.16 / 19.60 | **0.1346 ± 0.0409** | `-2.27 pp` / `-0.0359` | `+0.0814` `[+0.0699, +0.0931]` | `< 0.0001` |
| Alkhazi et al. (2020) [TF-IDF Pool] | 19.42% / 0.2644 | **17.04 ± 4.22** / 29.52 / 32.80 | **0.2367 ± 0.0447** | `-2.38 pp` / `-0.0277` | `-0.0207` `[-0.0317, -0.0098]` | `0.0003` |
| Alkhazi et al. (2020) [Hybrid Pool] | 20.75% / 0.2825 | **17.96 ± 4.96** / 31.64 / 35.88 | **0.2549 ± 0.0567** | `-2.79 pp` / `-0.0276` | `-0.0388` `[-0.0477, -0.0300]` | `< 0.0001` |
| WSM-Uniform | 9.52% / 0.1877 | **8.44 ± 2.73** / 20.92 / 26.76 | **0.1656 ± 0.0298** | `-1.08 pp` / `-0.0221` | `+0.0505` `[+0.0399, +0.0611]` | `< 0.0001` |
| WSM-SPW | 9.94% / 0.1898 | **8.48 ± 2.60** / 20.80 / 26.68 | **0.1662 ± 0.0298** | `-1.46 pp` / `-0.0236` | `+0.0499` `[+0.0394, +0.0606]` | `< 0.0001` |
| Hybrid SPW + LTR (Proposed) | 17.58% / 0.2514 | **13.84 ± 3.88** / 27.08 / 32.28 | **0.2160 ± 0.0536** | `-3.74 pp` / `-0.0354` | *(reference)* | *(reference)* |
| Hybrid SPW + LTR + Recency | 18.29% / 0.2689 | **17.72 ± 5.44** / 31.20 / 35.88 | **0.2517 ± 0.0594** | `-0.57 pp` / `-0.0172` | `-0.0357` `[-0.0433, -0.0279]` | `< 0.0001` *(raw)* |

**Corrected Head-to-Head `+Recency` Comparisons (Fold-Stratified Two-Tailed Paired Bootstrap, $n=10{,}000$):**
- `Hybrid SPW + LTR + Recency` minus `Hybrid SPW + LTR (Proposed)`: Delta Top-1 = `+3.88 pp` ($p_{\text{strat}} < 0.0001$), Delta MRR = `+0.0357` 95% CI `[+0.0279, +0.0433]` ($p_{\text{strat}} < 0.0001$).
- `Hybrid SPW + LTR + Recency` minus `Alkhazi et al. (2020) [TF-IDF Pool]`: Delta Top-1 = `+0.68 pp` ($p_{\text{strat}} = 0.2996$), Delta MRR = `+0.0150` 95% CI `[+0.0044, +0.0257]` ($p_{\text{strat}} = 0.0051$).
- `Hybrid SPW + LTR + Recency` minus `Alkhazi et al. (2020) [Hybrid Pool]`: Delta Top-1 = `-0.24 pp` ($p_{\text{strat}} = 0.6908$), Delta MRR = `-0.0031` 95% CI `[-0.0107, +0.0046]` ($p_{\text{strat}} = 0.4135$).

### 5.2 Mozilla Core — Track 1 (Strict Event-History) ($N$: `2,500` -> **`2,500`**)

- **Stage-1 Recall@20 Mean ± Std:** `50.12 ± 3.84%` -> **`39.44 ± 5.46%`** (`-10.68 pp`)

| Model | Orig Top-1 / MRR | Corr Top-1 ± Std / Top-3 / Top-5 (%) | Corr MRR ± Std | Delta Top-1 / MRR | Corr LTR−Base Delta MRR [95% CI] | Corr MRR $p_{\text{holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Most-Frequent-Developer | 5.28% / 0.0884 | **5.80 ± 5.64** / 8.44 / 9.88 | **0.0899 ± 0.0470** | `+0.52 pp` / `+0.0015` | `+0.1435` `[+0.1285, +0.1582]` | `< 0.0001` |
| kNN Majority Voting | 17.24% / 0.2632 | **13.56 ± 3.97** / 23.36 / 28.48 | **0.2017 ± 0.0480** | `-3.68 pp` / `-0.0615` | `+0.0317` `[+0.0227, +0.0407]` | `< 0.0001` |
| SVM (Candidate Space) | 18.68% / 0.2705 | **12.84 ± 4.87** / 22.16 / 26.84 | **0.1938 ± 0.0545** | `-5.84 pp` / `-0.0767` | `+0.0395` `[+0.0301, +0.0490]` | `< 0.0001` |
| SVM (Full Pool) | 18.00% / 0.2538 | **12.48 ± 5.04** / 20.96 / 25.04 | **0.1849 ± 0.0565** | `-5.52 pp` / `-0.0689` | `+0.0484` `[+0.0370, +0.0597]` | `< 0.0001` |
| Alkhazi et al. (2020) [TF-IDF Pool] | 25.16% / 0.3199 | **19.60 ± 4.35** / 29.48 / 32.96 | **0.2502 ± 0.0484** | `-5.56 pp` / `-0.0697` | `-0.0168` `[-0.0284, -0.0056]` | `0.0051` |
| Alkhazi et al. (2020) [Hybrid Pool] | 27.64% / 0.3588 | **21.00 ± 4.80** / 31.96 / 35.80 | **0.2719 ± 0.0500** | `-6.64 pp` / `-0.0869` | `-0.0385` `[-0.0473, -0.0297]` | `< 0.0001` |
| WSM-Uniform | 12.84% / 0.2235 | **9.24 ± 2.52** / 20.32 / 26.48 | **0.1699 ± 0.0348** | `-3.60 pp` / `-0.0536` | `+0.0635` `[+0.0535, +0.0736]` | `< 0.0001` |
| WSM-SPW | 13.08% / 0.2267 | **9.72 ± 2.78** / 20.64 / 26.56 | **0.1730 ± 0.0379** | `-3.36 pp` / `-0.0537` | `+0.0604` `[+0.0504, +0.0706]` | `< 0.0001` |
| Hybrid SPW + LTR (Proposed) | 21.28% / 0.3045 | **16.16 ± 4.32** / 27.48 / 33.24 | **0.2334 ± 0.0467** | `-5.12 pp` / `-0.0711` | *(reference)* | *(reference)* |
| Hybrid SPW + LTR + Recency | 25.20% / 0.3440 | **19.80 ± 4.92** / 31.56 / 36.16 | **0.2648 ± 0.0497** | `-5.40 pp` / `-0.0792` | `-0.0314` `[-0.0393, -0.0238]` | `< 0.0001` *(raw)* |

**Corrected Head-to-Head `+Recency` Comparisons (Fold-Stratified Two-Tailed Paired Bootstrap, $n=10{,}000$):**
- `Hybrid SPW + LTR + Recency` minus `Hybrid SPW + LTR (Proposed)`: Delta Top-1 = `+3.64 pp` ($p_{\text{strat}} < 0.0001$), Delta MRR = `+0.0314` 95% CI `[+0.0238, +0.0393]` ($p_{\text{strat}} < 0.0001$).
- `Hybrid SPW + LTR + Recency` minus `Alkhazi et al. (2020) [TF-IDF Pool]`: Delta Top-1 = `+0.20 pp` ($p_{\text{strat}} = 0.7672$), Delta MRR = `+0.0146` 95% CI `[+0.0033, +0.0259]` ($p_{\text{strat}} = 0.0110$).
- `Hybrid SPW + LTR + Recency` minus `Alkhazi et al. (2020) [Hybrid Pool]`: Delta Top-1 = `-1.20 pp` ($p_{\text{strat}} = 0.0443$), Delta MRR = `-0.0072` 95% CI `[-0.0139, -0.0003]` ($p_{\text{strat}} = 0.0399$).

### 5.3 Thunderbird — Track 1 (Strict Event-History) ($N$: `725` -> **`690`**)

- **Stage-1 Recall@20 Mean ± Std:** `52.97 ± 9.74%` -> **`42.90 ± 10.70%`** (`-10.07 pp`)

| Model | Orig Top-1 / MRR | Corr Top-1 ± Std / Top-3 / Top-5 (%) | Corr MRR ± Std | Delta Top-1 / MRR | Corr LTR−Base Delta MRR [95% CI] | Corr MRR $p_{\text{holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Most-Frequent-Developer | 10.48% / 0.1985 | **10.29 ± 9.19** / 15.94 / 24.64 | **0.1811 ± 0.0734** | `-0.19 pp` / `-0.0174` | `+0.0976` `[+0.0742, +0.1213]` | `< 0.0001` |
| kNN Majority Voting | 19.59% / 0.2869 | **16.52 ± 6.32** / 26.81 / 32.90 | **0.2359 ± 0.0674** | `-3.07 pp` / `-0.0510` | `+0.0428` `[+0.0243, +0.0618]` | `< 0.0001` |
| SVM (Candidate Space) | 19.72% / 0.2826 | **15.65 ± 6.77** / 25.22 / 29.13 | **0.2199 ± 0.0651** | `-4.07 pp` / `-0.0627` | `+0.0588` `[+0.0388, +0.0782]` | `< 0.0001` |
| SVM (Full Pool) | 19.45% / 0.2717 | **15.51 ± 6.99** / 24.78 / 28.55 | **0.2139 ± 0.0693** | `-3.94 pp` / `-0.0578` | `+0.0649` `[+0.0438, +0.0861]` | `< 0.0001` |
| Alkhazi et al. (2020) [TF-IDF Pool] | 23.31% / 0.3194 | **22.17 ± 4.27** / 34.64 / 38.98 | **0.2922 ± 0.0625** | `-1.14 pp` / `-0.0272` | `-0.0135` `[-0.0333, +0.0071]` | `0.1962` |
| Alkhazi et al. (2020) [Hybrid Pool] | 24.69% / 0.3401 | **23.91 ± 4.74** / 36.23 / 40.29 | **0.3059 ± 0.0658** | `-0.78 pp` / `-0.0342` | `-0.0272` `[-0.0458, -0.0090]` | `0.0078` |
| WSM-Uniform | 17.52% / 0.2822 | **17.25 ± 6.26** / 29.28 / 34.64 | **0.2460 ± 0.0710** | `-0.27 pp` / `-0.0362` | `+0.0328` `[+0.0136, +0.0522]` | `0.0028` |
| WSM-SPW | 17.79% / 0.2839 | **17.10 ± 5.88** / 29.28 / 34.20 | **0.2461 ± 0.0712** | `-0.69 pp` / `-0.0378` | `+0.0326` `[+0.0132, +0.0519]` | `0.0028` |
| Hybrid SPW + LTR (Proposed) | 24.14% / 0.3386 | **20.15 ± 9.18** / 34.49 / 37.68 | **0.2787 ± 0.0974** | `-3.99 pp` / `-0.0599` | *(reference)* | *(reference)* |
| Hybrid SPW + LTR + Recency | 24.14% / 0.3405 | **21.59 ± 8.00** / 36.37 / 39.27 | **0.2942 ± 0.0892** | `-2.55 pp` / `-0.0463` | `-0.0155` `[-0.0314, +0.0004]` | `0.0558` *(raw)* |
| DistilRoBERTa (Full Pool) | 16.69% / 0.2610 | **16.38 ± 8.18** / 23.04 / 27.10 | **0.2250 ± 0.0876** | `-0.31 pp` / `-0.0360` | `+0.0537` `[+0.0310, +0.0770]` | `< 0.0001` |
| DistilRoBERTa (Cand Space) | 16.97% / 0.2636 | **16.23 ± 7.89** / 22.75 / 29.86 | **0.2219 ± 0.0763** | `-0.74 pp` / `-0.0417` | `+0.0568` `[+0.0375, +0.0768]` | `< 0.0001` |

**Corrected Head-to-Head `+Recency` Comparisons (Fold-Stratified Two-Tailed Paired Bootstrap, $n=10{,}000$):**
- `Hybrid SPW + LTR + Recency` minus `Hybrid SPW + LTR (Proposed)`: Delta Top-1 = `+1.45 pp` ($p_{\text{strat}} = 0.2702$), Delta MRR = `+0.0155` 95% CI `[-0.0004, +0.0314]` ($p_{\text{strat}} = 0.0558$).
- `Hybrid SPW + LTR + Recency` minus `Alkhazi et al. (2020) [TF-IDF Pool]`: Delta Top-1 = `-0.58 pp` ($p_{\text{strat}} = 0.6771$), Delta MRR = `+0.0020` 95% CI `[-0.0177, +0.0218]` ($p_{\text{strat}} = 0.8411$).
- `Hybrid SPW + LTR + Recency` minus `Alkhazi et al. (2020) [Hybrid Pool]`: Delta Top-1 = `-2.32 pp` ($p_{\text{strat}} = 0.0790$), Delta MRR = `-0.0118` 95% CI `[-0.0277, +0.0037]` ($p_{\text{strat}} = 0.1411$).

### 5.4 Eclipse IDE — Track 2 (Conservative CSV-Changed Proxy Only) ($N$: `2,390` -> **`2,390`**)

- **Stage-1 Recall@20 Mean ± Std:** `65.98 ± 7.22%` -> **`60.59 ± 7.97%`** (`-5.39 pp`)

| Model | Orig Top-1 / MRR | Corr Top-1 ± Std / Top-3 / Top-5 (%) | Corr MRR ± Std | Delta Top-1 / MRR | Corr LTR−Base Delta MRR [95% CI] | Corr MRR $p_{\text{holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Most-Frequent-Developer | 10.63% / 0.2571 | **10.63 ± 14.55** / 29.54 / 40.79 | **0.2523 ± 0.1167** | `+0.00 pp` / `-0.0048` | `+0.1730` `[+0.1598, +0.1859]` | `< 0.0001` |
| kNN Majority Voting | 26.23% / 0.3865 | **25.19 ± 6.78** / 42.64 / 50.96 | **0.3591 ± 0.0699** | `-1.04 pp` / `-0.0274` | `+0.0662` `[+0.0552, +0.0773]` | `< 0.0001` |
| SVM (Candidate Space) | 27.78% / 0.3931 | **23.77 ± 4.31** / 39.46 / 47.70 | **0.3413 ± 0.0558** | `-4.01 pp` / `-0.0518` | `+0.0841` `[+0.0718, +0.0963]` | `< 0.0001` |
| SVM (Full Pool) | 27.36% / 0.3894 | **23.31 ± 4.66** / 37.78 / 45.31 | **0.3333 ± 0.0594** | `-4.05 pp` / `-0.0561` | `+0.0920` `[+0.0785, +0.1055]` | `< 0.0001` |
| Alkhazi et al. (2020) [TF-IDF Pool] | 40.04% / 0.5036 | **37.32 ± 6.54** / 54.52 / 57.87 | **0.4614 ± 0.0565** | `-2.72 pp` / `-0.0422` | `-0.0361` `[-0.0491, -0.0232]` | `< 0.0001` |
| Alkhazi et al. (2020) [Hybrid Pool] | 40.17% / 0.5084 | **37.20 ± 7.71** / 54.10 / 58.20 | **0.4606 ± 0.0645** | `-2.97 pp` / `-0.0478` | `-0.0353` `[-0.0461, -0.0246]` | `< 0.0001` |
| WSM-Uniform | 16.65% / 0.3057 | **15.19 ± 8.90** / 36.07 / 48.91 | **0.2859 ± 0.0848** | `-1.46 pp` / `-0.0198` | `+0.1394` `[+0.1284, +0.1508]` | `< 0.0001` |
| WSM-SPW | 16.74% / 0.3051 | **15.35 ± 8.92** / 35.73 / 48.54 | **0.2852 ± 0.0868** | `-1.39 pp` / `-0.0199` | `+0.1401` `[+0.1289, +0.1516]` | `< 0.0001` |
| Hybrid SPW + LTR (Proposed) | 37.78% / 0.4821 | **32.43 ± 10.13** / 51.00 / 57.07 | **0.4254 ± 0.0836** | `-5.35 pp` / `-0.0567` | *(reference)* | *(reference)* |
| Hybrid SPW + LTR + Recency | 34.73% / 0.4687 | **31.46 ± 3.04** / 51.88 / 58.24 | **0.4230 ± 0.0360** | `-3.27 pp` / `-0.0457` | `+0.0023` `[-0.0070, +0.0122]` | `0.6337` *(raw)* |

**Corrected Head-to-Head `+Recency` Comparisons (Fold-Stratified Two-Tailed Paired Bootstrap, $n=10{,}000$):**
- `Hybrid SPW + LTR + Recency` minus `Hybrid SPW + LTR (Proposed)`: Delta Top-1 = `-0.96 pp` ($p_{\text{strat}} = 0.2183$), Delta MRR = `-0.0023` 95% CI `[-0.0122, +0.0070]` ($p_{\text{strat}} = 0.6337$).
- `Hybrid SPW + LTR + Recency` minus `Alkhazi et al. (2020) [TF-IDF Pool]`: Delta Top-1 = `-5.86 pp` ($p_{\text{strat}} < 0.0001$), Delta MRR = `-0.0384` 95% CI `[-0.0509, -0.0264]` ($p_{\text{strat}} < 0.0001$).
- `Hybrid SPW + LTR + Recency` minus `Alkhazi et al. (2020) [Hybrid Pool]`: Delta Top-1 = `-5.73 pp` ($p_{\text{strat}} < 0.0001$), Delta MRR = `-0.0376` 95% CI `[-0.0470, -0.0285]` ($p_{\text{strat}} < 0.0001$).

---

## 6. Nine-Variant 5-Fold Temporal CV Ablation Study (Original vs. Corrected)

### 6.1 Mozilla Firefox

| Ablation Variant | Orig Top-1 / MRR | Corr Top-1 ± Std | Corr MRR ± Std | Corr Full−Var Delta MRR [95% CI] | Corr $p_{\text{strat}}$ / $p_{\text{holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full LTR (19-dim) | 17.58% / 0.2514 | 13.84 ± 3.88% | 0.2160 ± 0.0536 | *(reference)* | *(reference)* |
| LTR w/ Weighted SPW (W_1..W_6) | 18.04% / 0.2555 | 13.52 ± 4.16% | 0.2158 ± 0.0540 | `+0.0002` `[-0.0037, +0.0042]` | `0.9280` / `1.0000` |
| LTR w/o SPW / Cat. D (13-dim) | 18.16% / 0.2568 | 14.04 ± 3.98% | 0.2190 ± 0.0510 | `-0.0029` `[-0.0069, +0.0011]` | `0.1525` / `0.7625` |
| LTR + PCA-6 Control | 18.12% / 0.2569 | 14.08 ± 3.90% | 0.2184 ± 0.0530 | `-0.0024` `[-0.0067, +0.0018]` | `0.2748` / `1.0000` |
| LTR + RandProj-6 Control | 18.16% / 0.2562 | 13.76 ± 4.22% | 0.2165 ± 0.0549 | `-0.0005` `[-0.0048, +0.0038]` | `0.8286` / `1.0000` |
| LTR w/o Interaction / Cat. B (15-dim) | 15.37% / 0.2326 | 10.48 ± 3.70% | 0.1827 ± 0.0498 | `+0.0333` `[+0.0257, +0.0410]` | `< 0.0001` / `< 0.0001` |
| LTR w/o Severity / Cat. C (16-dim) | 18.37% / 0.2566 | 13.64 ± 4.05% | 0.2155 ± 0.0553 | `+0.0005` `[-0.0028, +0.0039]` | `0.7513` / `1.0000` |
| WSM-SPW | 9.94% / 0.1898 | 8.48 ± 2.60% | 0.1662 ± 0.0298 | `+0.0499` `[+0.0394, +0.0606]` | `< 0.0001` / `< 0.0001` |
| WSM-Uniform | 9.52% / 0.1877 | 8.44 ± 2.73% | 0.1656 ± 0.0298 | `+0.0505` `[+0.0399, +0.0611]` | `< 0.0001` / `< 0.0001` |
- *Direct Weighted SPW ($W_1\text{--}W_6$) minus `w/o SPW (13-dim)`:* Delta MRR = `-0.0031`, $p_{\text{strat}} = 0.1011$.

### 6.2 Mozilla Core

| Ablation Variant | Orig Top-1 / MRR | Corr Top-1 ± Std | Corr MRR ± Std | Corr Full−Var Delta MRR [95% CI] | Corr $p_{\text{strat}}$ / $p_{\text{holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full LTR (19-dim) | 21.28% / 0.3045 | 16.16 ± 4.32% | 0.2334 ± 0.0467 | *(reference)* | *(reference)* |
| LTR w/ Weighted SPW (W_1..W_6) | 21.36% / 0.3051 | 15.96 ± 4.32% | 0.2326 ± 0.0468 | `+0.0007` `[-0.0019, +0.0034]` | `0.5905` / `1.0000` |
| LTR w/o SPW / Cat. D (13-dim) | 21.08% / 0.3037 | 16.24 ± 4.38% | 0.2339 ± 0.0464 | `-0.0006` `[-0.0038, +0.0026]` | `0.7394` / `1.0000` |
| LTR + PCA-6 Control | 21.24% / 0.3053 | 16.28 ± 4.72% | 0.2344 ± 0.0493 | `-0.0011` `[-0.0041, +0.0020]` | `0.5020` / `1.0000` |
| LTR + RandProj-6 Control | 21.52% / 0.3064 | 15.84 ± 4.51% | 0.2318 ± 0.0484 | `+0.0015` `[-0.0016, +0.0047]` | `0.3290` / `1.0000` |
| LTR w/o Interaction / Cat. B (15-dim) | 17.56% / 0.2688 | 13.04 ± 3.45% | 0.2056 ± 0.0373 | `+0.0278` `[+0.0205, +0.0351]` | `< 0.0001` / `< 0.0001` |
| LTR w/o Severity / Cat. C (16-dim) | 21.24% / 0.3048 | 16.24 ± 4.44% | 0.2342 ± 0.0470 | `-0.0009` `[-0.0034, +0.0017]` | `0.5207` / `1.0000` |
| WSM-SPW | 13.08% / 0.2267 | 9.72 ± 2.78% | 0.1730 ± 0.0379 | `+0.0604` `[+0.0504, +0.0706]` | `< 0.0001` / `< 0.0001` |
| WSM-Uniform | 12.84% / 0.2235 | 9.24 ± 2.52% | 0.1699 ± 0.0348 | `+0.0635` `[+0.0535, +0.0736]` | `< 0.0001` / `< 0.0001` |
- *Direct Weighted SPW ($W_1\text{--}W_6$) minus `w/o SPW (13-dim)`:* Delta MRR = `-0.0013`, $p_{\text{strat}} = 0.4213$.

### 6.3 Thunderbird

| Ablation Variant | Orig Top-1 / MRR | Corr Top-1 ± Std | Corr MRR ± Std | Corr Full−Var Delta MRR [95% CI] | Corr $p_{\text{strat}}$ / $p_{\text{holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full LTR (19-dim) | 24.14% / 0.3386 | 20.15 ± 9.18% | 0.2787 ± 0.0974 | *(reference)* | *(reference)* |
| LTR w/ Weighted SPW (W_1..W_6) | 24.83% / 0.3412 | 19.13 ± 6.82% | 0.2720 ± 0.0852 | `+0.0067` `[-0.0019, +0.0155]` | `0.1332` / `0.3996` |
| LTR w/o SPW / Cat. D (13-dim) | 25.24% / 0.3438 | 18.84 ± 8.61% | 0.2697 ± 0.0931 | `+0.0090` `[+0.0005, +0.0180]` | `0.0456` / `0.1825` |
| LTR + PCA-6 Control | 24.69% / 0.3435 | 18.98 ± 7.42% | 0.2681 ± 0.0861 | `+0.0106` `[+0.0011, +0.0209]` | `0.0365` / `0.1825` |
| LTR + RandProj-6 Control | 24.00% / 0.3379 | 17.39 ± 8.50% | 0.2621 ± 0.0949 | `+0.0166` `[+0.0081, +0.0256]` | `0.0004` / `0.0032` |
| LTR w/o Interaction / Cat. B (15-dim) | 24.55% / 0.3381 | 19.27 ± 8.82% | 0.2728 ± 0.0922 | `+0.0059` `[-0.0058, +0.0177]` | `0.3293` / `0.3996` |
| LTR w/o Severity / Cat. C (16-dim) | 25.24% / 0.3429 | 19.27 ± 7.58% | 0.2729 ± 0.0874 | `+0.0058` `[-0.0024, +0.0141]` | `0.1653` / `0.3996` |
| WSM-SPW | 17.79% / 0.2839 | 17.10 ± 5.88% | 0.2461 ± 0.0712 | `+0.0326` `[+0.0132, +0.0519]` | `0.0008` / `0.0049` |
| WSM-Uniform | 17.52% / 0.2822 | 17.25 ± 6.26% | 0.2460 ± 0.0710 | `+0.0328` `[+0.0136, +0.0522]` | `0.0007` / `0.0049` |
- *Direct Weighted SPW ($W_1\text{--}W_6$) minus `w/o SPW (13-dim)`:* Delta MRR = `+0.0023`, $p_{\text{strat}} = 0.5844$.

### 6.4 Eclipse IDE

| Ablation Variant | Orig Top-1 / MRR | Corr Top-1 ± Std | Corr MRR ± Std | Corr Full−Var Delta MRR [95% CI] | Corr $p_{\text{strat}}$ / $p_{\text{holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Full LTR (19-dim) | 37.78% / 0.4821 | 32.43 ± 10.13% | 0.4254 ± 0.0836 | *(reference)* | *(reference)* |
| LTR w/ Weighted SPW (W_1..W_6) | 36.44% / 0.4751 | 32.38 ± 10.27% | 0.4257 ± 0.0859 | `-0.0003` `[-0.0041, +0.0034]` | `0.8687` / `0.8687` |
| LTR w/o SPW / Cat. D (13-dim) | 37.49% / 0.4804 | 33.39 ± 10.06% | 0.4311 ± 0.0853 | `-0.0058` `[-0.0097, -0.0020]` | `0.0023` / `0.0115` |
| LTR + PCA-6 Control | 37.95% / 0.4827 | 32.80 ± 10.15% | 0.4280 ± 0.0853 | `-0.0026` `[-0.0069, +0.0015]` | `0.2203` / `0.4406` |
| LTR + RandProj-6 Control | 36.86% / 0.4778 | 31.76 ± 10.34% | 0.4202 ± 0.0872 | `+0.0051` `[+0.0009, +0.0095]` | `0.0206` / `0.0824` |
| LTR w/o Interaction / Cat. B (15-dim) | 30.88% / 0.4236 | 28.49 ± 5.34% | 0.3923 ± 0.0522 | `+0.0330` `[+0.0241, +0.0420]` | `< 0.0001` / `< 0.0001` |
| LTR w/o Severity / Cat. C (16-dim) | 37.99% / 0.4856 | 33.22 ± 9.50% | 0.4299 ± 0.0816 | `-0.0045` `[-0.0087, -0.0004]` | `0.0341` / `0.1023` |
| WSM-SPW | 16.74% / 0.3051 | 15.35 ± 8.92% | 0.2852 ± 0.0868 | `+0.1401` `[+0.1289, +0.1516]` | `< 0.0001` / `< 0.0001` |
| WSM-Uniform | 16.65% / 0.3057 | 15.19 ± 8.90% | 0.2859 ± 0.0848 | `+0.1394` `[+0.1284, +0.1508]` | `< 0.0001` / `< 0.0001` |
- *Direct Weighted SPW ($W_1\text{--}W_6$) minus `w/o SPW (13-dim)`:* Delta MRR = `-0.0055`, $p_{\text{strat}} = 0.0025$.

---

## 7. TreeSHAP Interaction & Null Baseline Comparison

| Repository | Orig Max SPW×Cand (Real/Null) | Corr Max SPW×Cand (Real/Null) | Corr Top-5 Real/Null | Corr Cand×Cand Max | Corr Cat. A / B / C / D Main Effects | Corr Null Test MRR vs. Real |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Mozilla Firefox** | 0.00863 (1.16×) | **0.00742 (1.46×)** | **1.39×** (was 1.21×) | 0.04377 | 0.8587 / 1.4547 / 0.0180 / 0.0723 | 0.3915 vs. 0.3795 |
| **Mozilla Core** | 0.01055 (4.70×) | **0.00585 (3.18×)** | **3.81×** (was 3.17×) | 0.04096 | 0.6941 / 1.3422 / 0.0045 / 0.0609 | 0.3136 vs. 0.3139 |
| **Thunderbird** | 0.01654 (1.92×) | **0.01528 (1.43×)** | **1.29×** (was 1.37×) | 0.06244 | 1.4370 / 1.0034 / 0.0325 / 0.2053 | 0.4427 vs. 0.4465 |
| **Eclipse IDE** | 0.01079 (1.06×) | **0.00756 (1.57×)** | **1.31×** (was 1.02×) | 0.06630 | 0.9589 / 1.6716 / 0.0099 / 0.0537 | 0.3025 vs. 0.3119 |

---

## 8. Hyperparameter Sweeps (Validation-Only), Prototype Wording, and CPU Latency

### 8.1 Validation-Only $K$ and $\alpha$ Sweeps & Retrained Prototype Sensitivity (Corrected)

| Repository | Val $K=5 \to 20 \to 30$ R@K (%) | Val $K=5 \to 20 \to 30$ LTR MRR | Val $\alpha=0.00$ / $0.50$ / $1.00$ LTR MRR | Retrained Proto Set A / B / C Top-1 (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Mozilla Firefox** | 29.50 -> 42.00 -> 46.50 | 0.2027 -> 0.2328 -> 0.2430 | 0.2154 / 0.2328 / 0.2509 | 24.50 / 26.00 / 26.50 |
| **Mozilla Core** | 34.50 -> 48.50 -> 56.00 | 0.3017 -> 0.3405 -> 0.3565 | 0.2992 / 0.3405 / 0.3254 | 22.00 / 21.50 / 23.00 |
| **Thunderbird** | 29.50 -> 45.50 -> 48.50 | 0.2475 -> 0.2795 -> 0.2825 | 0.2641 / 0.2795 / 0.2940 | 35.50 / 37.00 / 36.50 |
| **Eclipse IDE** | 31.00 -> 45.50 -> 51.50 | 0.2400 -> 0.2721 -> 0.2861 | 0.2768 / 0.2721 / 0.2762 | 22.00 / 19.50 / 22.00 |

### 8.2 CPU Inference Latency Comparison (`batch_size=1`, `K=20`, Mean / p95 ms)

| Repository | Hybrid SPW + LTR (Orig -> Corr) | +Recency (Corr) | WSM-SPW (Corr) | Alkhazi (Corr) | DistilRoBERTa (Corr) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mozilla Firefox** | 56.70/65.77 -> **81.22/95.51** | 82.63/95.89 | 77.16/115.98 | 13.91/17.77 | 24.79/35.81 |
| **Mozilla Core** | 168.88/230.73 -> **183.21/236.60** | 184.10/237.26 | 179.37/240.11 | 61.04/77.42 | 35.05/52.80 |
| **Thunderbird** | 33.66/38.52 -> **38.51/45.95** | 39.53/46.08 | 48.72/61.61 | 5.37/7.77 | 24.73/35.66 |
| **Eclipse IDE** | 56.04/63.79 -> **62.25/72.00** | 64.00/73.96 | 60.62/83.47 | 7.20/8.57 | 22.30/32.47 |

---

## 9. Baseline Ranking Shifts (Original vs. Corrected)

Ordered by MRR (highest to lowest) on **5-Fold Expanding-Window Temporal CV**:

**Mozilla Firefox:**
- *Original Top-5 (by CV MRR):* Alkhazi et al. (2020) [Hybrid Pool] (`0.2825`) > Hybrid SPW + LTR + Recency (`0.2689`) > Alkhazi et al. (2020) [TF-IDF Pool] (`0.2644`) > Hybrid SPW + LTR (Proposed) (`0.2514`) > kNN Majority Voting (`0.2191`)
- *Corrected Top-5 (by CV MRR):* Alkhazi et al. (2020) [Hybrid Pool] (`0.2549`) > Hybrid SPW + LTR + Recency (`0.2517`) > Alkhazi et al. (2020) [TF-IDF Pool] (`0.2367`) > Hybrid SPW + LTR (Proposed) (`0.2160`) > kNN Majority Voting (`0.1896`)

**Mozilla Core:**
- *Original Top-5 (by CV MRR):* Alkhazi et al. (2020) [Hybrid Pool] (`0.3588`) > Hybrid SPW + LTR + Recency (`0.3440`) > Alkhazi et al. (2020) [TF-IDF Pool] (`0.3199`) > Hybrid SPW + LTR (Proposed) (`0.3045`) > SVM (Candidate Space) (`0.2705`)
- *Corrected Top-5 (by CV MRR):* Alkhazi et al. (2020) [Hybrid Pool] (`0.2719`) > Hybrid SPW + LTR + Recency (`0.2648`) > Alkhazi et al. (2020) [TF-IDF Pool] (`0.2502`) > Hybrid SPW + LTR (Proposed) (`0.2334`) > kNN Majority Voting (`0.2017`)

**Thunderbird:**
- *Original Top-5 (by CV MRR):* Hybrid SPW + LTR + Recency (`0.3405`) > Alkhazi et al. (2020) [Hybrid Pool] (`0.3401`) > Hybrid SPW + LTR (Proposed) (`0.3386`) > Alkhazi et al. (2020) [TF-IDF Pool] (`0.3194`) > kNN Majority Voting (`0.2869`)
- *Corrected Top-5 (by CV MRR):* Alkhazi et al. (2020) [Hybrid Pool] (`0.3059`) > Hybrid SPW + LTR + Recency (`0.2942`) > Alkhazi et al. (2020) [TF-IDF Pool] (`0.2922`) > Hybrid SPW + LTR (Proposed) (`0.2787`) > WSM-SPW (`0.2461`)

**Eclipse IDE:**
- *Original Top-5 (by CV MRR):* Alkhazi et al. (2020) [Hybrid Pool] (`0.5084`) > Alkhazi et al. (2020) [TF-IDF Pool] (`0.5036`) > Hybrid SPW + LTR (Proposed) (`0.4821`) > Hybrid SPW + LTR + Recency (`0.4687`) > SVM (Candidate Space) (`0.3931`)
- *Corrected Top-5 (by CV MRR):* Alkhazi et al. (2020) [TF-IDF Pool] (`0.4614`) > Alkhazi et al. (2020) [Hybrid Pool] (`0.4606`) > Hybrid SPW + LTR (Proposed) (`0.4254`) > Hybrid SPW + LTR + Recency (`0.4230`) > kNN Majority Voting (`0.3591`)

---

## 10. Honest Reassessment of Scientific Conclusions (Phase 7 Questions)

Removing C-1 temporal leakage and C-2 post-triage field leakage substantially lowers absolute performance across all four repositories (`-1.50` to `-7.00` pp single-split LTR Top-1; `-3.74` to `-5.35` pp 5-fold CV LTR Top-1; `-4.19` to `-10.68` pp 5-fold CV Stage-1 Recall@20) and requires candid revisions to the paper's claims:

1. **Does SPW remain beneficial as a standalone accuracy booster?** **No — SPW yields no statistically significant standalone 5-fold CV MRR gain over `w/o SPW (13-dim)` or `PCA-6` after Holm--Bonferroni correction on any repository.** It is statistically neutral on Mozilla Firefox (`-0.0029`, $p_{\text{holm}} = 0.7625$), Mozilla Core (`-0.0006`, $p_{\text{holm}} = 1.0000$), and Thunderbird (`+0.0090`, raw $p_{\text{strat}} = 0.0456$ / $p_{\text{holm}} = 0.1825$), and **significantly trails `w/o SPW` on Track 2 Eclipse IDE Proxy (`-0.0058`, $p_{\text{holm}} = 0.0115$)**. Replacing raw $R_1$–$R_6$ with severity-weighted $W_1$–$W_6$ is statistically indistinguishable ($p_{\text{holm}} \ge 0.3996$). While SPW shows `3.18×` above-null TreeSHAP interaction strength on Mozilla Core (`1.43×–1.57×` elsewhere), the manuscript now frames SPW candidly as an *interpretable, zero-additional-encoding query-context representation* rather than an empirically proven standalone ranking booster.
2. **Does the proposed LTR model remain competitive?** **Yes against non-recency baselines; No without recency against Alkhazi et al. (2020).** Across 5-fold CV, recency-free `Hybrid SPW + LTR` significantly beats WSM-SPW, WSM-Uniform, Popularity, $k$NN Voting, Candidate-Space SVM, Full-Pool SVM, and Thunderbird DistilRoBERTa in MRR on every evaluated repository ($p_{\text{holm}} \le 0.0028$; $< 0.0001$ on Firefox, Core, and Eclipse Proxy). However, recency-free LTR **trails Alkhazi et al. (2020) across all four repositories**. Adding strictly-prior developer recency (`Hybrid SPW + LTR + Recency`, 22-dim) significantly boosts CV accuracy on Firefox (`+3.88 pp`, $p_{\text{strat}} < 0.0001$) and Core (`+3.64 pp`, $p_{\text{strat}} < 0.0001$) and **surpasses Alkhazi [TF-IDF Pool] in CV MRR** on Firefox ($p_{\text{strat}} = 0.0051$) and Core ($p_{\text{strat}} = 0.0110$), while **Alkhazi [Hybrid Pool]** remains the highest-scoring overall CV model (statistically tied with `+Recency` on Firefox $p = 0.4135$ and Thunderbird $p = 0.1411$, ahead on Core $p = 0.0399$ and Eclipse Proxy $p < 0.0001$).
3. **Does the improvement of LTR over WSM remain statistically significant?** **Yes, decisively in 5-fold CV across all four repositories** (`+0.0326` to `+0.1401` MRR, $p_{\text{holm}} = 0.0028$ on Thunderbird and $< 0.0001$ on Firefox, Core, and Eclipse Proxy), confirming that non-linear GBDT ranking over linear WSM is a genuine driver of ranking quality. On Mozilla Core's small 200-bug single split, the MRR margin over WSM-SPW (`+0.0548`) is non-significant after 13-way Holm correction ($p_{\text{holm}} = 0.0882$), and WSM edges out LTR on Fold 1 of Firefox and Thunderbird where early-fold training histories are sparse.
4. **Do the conclusions hold uniformly across all four datasets?** **No — and Track 1 vs. Track 2 differences are explicitly reported.** Category B bug--developer interactions drive large CV gains on Firefox (`+0.0333`), Core (`+0.0278`), and Eclipse Proxy (`+0.0330`, all $p_{\text{holm}} < 0.0001$) but are statistically neutral on smaller Thunderbird (`+0.0059`, $p_{\text{holm}} = 0.3996$). Adding recency strongly helps Firefox and Core, trends positively on Thunderbird ($p = 0.0558$), and is neutral on Track 2 Eclipse Proxy ($p = 0.6337$).
5. **Did baseline rankings change after removing C-1 and C-2?** **Yes, meaningfully.** On single-split Firefox and Core, recency-free `Hybrid SPW + LTR` no longer leads all retrieval baselines on Top-1 (`BM25` 25.50% and `kNN` 25.00% edge out LTR's 24.50% on Firefox; `SVM` ties LTR at 22.00% on Core), though LTR still leads on MRR and significantly dominates them in 5-fold CV ($p_{\text{holm}} \le 0.0018$ Top-1, $< 0.0001$ MRR). On Thunderbird single split, `Alkhazi [TF-IDF Pool]` (`39.50% / 0.4745`) and `Alkhazi [Hybrid Pool]` (`39.50% / 0.4728`) overtook `Hybrid SPW + LTR` (`35.50% / 0.4465`), reversing the pre-correction ordering (`37.00%` LTR vs. `31.50%–32.00%` Alkhazi). `DistilRoBERTa` dropped sharply on Track 1 Mozilla (`-3.50` to `-7.00` pp Top-1) once post-triage component/summary leakage was removed.
6. **Were the Abstract, Introduction, Contributions, Discussion, Threats to Validity, and Conclusion revised accordingly?** **Yes.** `final_resubmission/main.tex` (and `Highlighted_Manuscript.tex`) reflects every corrected metric verbatim, segregates Track 1 vs. Track 2 across all prose/tables/figures, removes all unsupported SPW superiority claims, states the Alkhazi / `+Recency` hierarchy candidly, discloses the 15 unique active offline feature dimensions and CV coverage limitations, and frames the leak-free empirical findings transparently.
