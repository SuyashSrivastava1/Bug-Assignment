# Test-Label Attribution Sensitivity Report (Access-2026-58588)

**Audit Scope:** Deliverable 4 (Requirement #3 — Ground-truth test-label attribution policies A, B, and C on canonical Mozilla Test-200 splits)  
**Clean Code Snapshot (`HEAD`):** `848afe888be87ace3455c4e3866c0add641f3b7d` (`working_tree_dirty: false`)  
**Machine-Readable Results:** `experiments/temporal_eligibility_counterfactual/test_label_attribution_sensitivity.json` (`sha256: 85d714301ed8813bc3225b9cad1273db6bfa60f947ecfa08daca5230bd98a303`)  

---

## 1. Three Ground-Truth Test-Label Attribution Policies

Across the `600` canonical held-out Mozilla Test-200 bugs (`200` each for Firefox, Core, and Thunderbird), raw MSR `assigned_to.json` and `resolution.json` inspection shows that two bugs remained assigned to placeholder accounts at `FIXED` (`Mozilla Core #821283` and `Thunderbird #799504`) and `43` additional bugs (`6` Firefox, `12` Core, `25` Thunderbird) received their final human assignment at the exact same Unix second as `t_last_fixed`. We therefore compare three explicit attribution policies on predictions from both `Config C` and `Config C_no_samesec`:

- **Policy A (`all_200_final_csv`):** Existing final CSV ground-truth attribution (`N = 200 / 200 / 200`).
- **Policy B (`exclude_post_fixed_placeholder`):** Excludes test bugs assigned to placeholders at `FIXED` (`#821283` on Core, `#799504` on Thunderbird -> `N = 200` Firefox, `199` Core, `199` Thunderbird).
- **Policy C (`strict_pre_fixed_human_only`):** Evaluates **only** test bugs with an unambiguous human developer established strictly `< t_last_fixed`, never treating a post-`FIXED` or same-second human assignment as the proven fixer (`N = 194` Firefox, `187` Core, `174` Thunderbird; `555 / 600` total).

---

## 2. Per-Bug Audit of Excluded Test Cases

### Policy B Exclusions (Post-FIXED Placeholder -> Later Human)

| Repository | Test Index | Bug ID | Assignment Category | Stage-1 Captured CSV Dev (`C` / `C_noSame`) | Proposed LTR Top-1 / RR (`C_noSame`) | Alkhazi Hybrid Top-1 (`C_noSame`) |
| :--- | ---: | :--- | :--- | :---: | :---: | :---: |
| Mozilla Core | 82 | `#821283` | `3_post_fixed_placeholder_to_human` | Yes / Yes | Miss / `0.5000` | Hit |
| Thunderbird | 162 | `#799504` | `3_post_fixed_placeholder_to_human` | No / No | Miss / `0.0000` | Miss |

### Policy C Additional Exclusions (Cross-Stream Same-Second `assigned_to == t_last_fixed`)

| Repository | Excluded Same-Second Test Bugs | Stage-1 Captured (`C` / `C_noSame`) | Proposed LTR Hits (`C` / `C_noSame`) | Alkhazi Hybrid Hits (`C_noSame`) |
| :--- | ---: | :---: | :---: | :---: |
| Mozilla Firefox | 6 | 3/6 (50.0%) / 3/6 (50.0%) | 2/6 (33.3%) / 2/6 (33.3%) | 3/6 (50.0%) |
| Mozilla Core | 12 | 5/12 (41.7%) / 5/12 (41.7%) | 3/12 (25.0%) / 3/12 (25.0%) | 3/12 (25.0%) |
| Thunderbird | 25 | 12/25 (48.0%) / 12/25 (48.0%) | 5/25 (20.0%) / 2/25 (8.0%) | 4/25 (16.0%) |

Notably, on Thunderbird, the `25` excluded same-second test bugs had markedly lower Stage-1 capture (`48.0%` vs. `60.92%` on clean bugs) and lower Top-1 hit rates (`8.0%` LTR, `16.0%` Alkhazi Hybrid), confirming that same-second test closures represent noisy post-hoc/triager attribution rather than artificially easy cases inflating reported metrics.

---

## 3. Ranking Metrics & 95% Bootstrap CIs Across Policies A, B, and C (`Config C_no_samesec`)

All absolute 95% confidence intervals are computed via 10,000 bootstrap resamples (`seed=42`).

### Table 1: Thunderbird (`Config C_no_samesec` — Policy A `N=200`, Policy B `N=199`, Policy C `N=174`)

| Model | Policy A (`N=200`) Top-1 [95% CI] / MRR [95% CI] | Policy B (`N=199`) Top-1 / MRR | Policy C (`N=174`) Top-1 [95% CI] / MRR [95% CI] | Δ(C - A) Top-1 / MRR |
| :--- | :---: | :---: | :---: | :---: |
| Stage-1 Recall@20 | 59.00% | 59.30% | 60.92% | +1.92 pp |
| **Hybrid SPW + LTR (Proposed)** | 33.50% [27.00, 40.00] / 0.4320 [0.3716, 0.4928] | 33.67% / 0.4341 | **37.36%** [30.46, 44.25] / **0.4659** [0.4015, 0.5323] | +3.86 pp / +0.0339 |
| Hybrid SPW + LTR + Recency | 34.50% [28.00, 41.00] / 0.4425 [0.3825, 0.5034] | 34.67% / 0.4447 | 36.78% [29.89, 44.25] / 0.4661 [0.4017, 0.5322] | +2.28 pp / +0.0236 |
| Alkhazi (2020) [Hybrid Pool] | 34.50% [28.00, 41.00] / 0.4386 [0.3778, 0.5002] | 34.67% / 0.4408 | 37.36% [30.46, 44.83] / 0.4677 [0.4033, 0.5340] | +2.86 pp / +0.0291 |
| Alkhazi (2020) [TF-IDF Pool] | 34.00% [27.50, 40.50] / 0.4446 [0.3847, 0.5045] | 34.17% / 0.4468 | 36.78% [29.89, 44.25] / 0.4687 [0.4054, 0.5350] | +2.78 pp / +0.0241 |
| SVM (Candidate Space) | 22.00% [16.50, 28.00] / 0.3184 [0.2643, 0.3743] | 22.11% / 0.3200 | 24.14% [17.82, 30.46] / 0.3352 [0.2762, 0.3966] | +2.14 pp / +0.0168 |
| kNN Majority Voting | 21.50% [16.00, 27.50] / 0.3263 [0.2745, 0.3812] | 21.61% / 0.3279 | 22.99% [17.24, 29.31] / 0.3426 [0.2860, 0.4021] | +1.49 pp / +0.0163 |
| WSM-SPW | 24.50% [19.00, 30.50] / 0.3648 [0.3098, 0.4206] | 24.62% / 0.3666 | 25.86% [19.54, 32.76] / 0.3827 [0.3224, 0.4438] | +1.36 pp / +0.0179 |
| DistilRoBERTa (Cand Space) | 16.00% [11.00, 21.50] / 0.2758 [0.2282, 0.3249] | 16.08% / 0.2772 | 17.24% [11.49, 22.99] / 0.2945 [0.2420, 0.3484] | +1.24 pp / +0.0187 |

### Table 2: Mozilla Firefox (`Config C_no_samesec` — Policy A `N=200`, Policy B `N=200`, Policy C `N=194`)

| Model | Policy A (`N=200`) Top-1 [95% CI] / MRR [95% CI] | Policy B (`N=200`) Top-1 / MRR | Policy C (`N=194`) Top-1 [95% CI] / MRR [95% CI] | Δ(C - A) Top-1 / MRR |
| :--- | :---: | :---: | :---: | :---: |
| Stage-1 Recall@20 | 58.00% | 58.00% | 58.25% | +0.25 pp |
| **Hybrid SPW + LTR (Proposed)** | 28.50% [22.50, 35.00] / 0.3958 [0.3384, 0.4553] | 28.50% / 0.3958 | 28.35% [22.16, 35.05] / 0.3952 [0.3381, 0.4542] | -0.15 pp / -0.0006 |
| Hybrid SPW + LTR + Recency | 39.00% [32.50, 46.00] / 0.4617 [0.3991, 0.5248] | 39.00% / 0.4617 | 39.18% [32.47, 45.88] / 0.4631 [0.4008, 0.5273] | +0.18 pp / +0.0014 |
| Alkhazi (2020) [Hybrid Pool] | 36.50% [30.00, 43.00] / 0.4412 [0.3800, 0.5048] | 36.50% / 0.4412 | 36.08% [29.38, 42.78] / 0.4394 [0.3792, 0.5016] | -0.42 pp / -0.0018 |
| Alkhazi (2020) [TF-IDF Pool] | 36.50% [30.00, 43.00] / 0.4346 [0.3720, 0.4971] | 36.50% / 0.4346 | 36.60% [29.90, 43.30] / 0.4377 [0.3755, 0.5008] | +0.10 pp / +0.0031 |
| SVM (Candidate Space) | 19.50% [14.00, 25.00] / 0.3119 [0.2603, 0.3654] | 19.50% / 0.3119 | 19.59% [13.92, 25.26] / 0.3126 [0.2612, 0.3673] | +0.09 pp / +0.0007 |
| kNN Majority Voting | 24.00% [18.50, 30.00] / 0.3540 [0.3005, 0.4100] | 24.00% / 0.3540 | 24.23% [18.56, 30.41] / 0.3546 [0.2999, 0.4113] | +0.23 pp / +0.0006 |
| WSM-SPW | 19.00% [13.99, 24.50] / 0.2970 [0.2462, 0.3489] | 19.00% / 0.2970 | 18.56% [13.40, 24.23] / 0.2933 [0.2430, 0.3464] | -0.44 pp / -0.0037 |

### Table 3: Mozilla Core (`Config C_no_samesec` — Policy A `N=200`, Policy B `N=199`, Policy C `N=187`)

| Model | Policy A (`N=200`) Top-1 [95% CI] / MRR [95% CI] | Policy B (`N=199`) Top-1 / MRR | Policy C (`N=187`) Top-1 [95% CI] / MRR [95% CI] | Δ(C - A) Top-1 / MRR |
| :--- | :---: | :---: | :---: | :---: |
| Stage-1 Recall@20 | 51.50% | 51.26% | 51.87% | +0.37 pp |
| **Hybrid SPW + LTR (Proposed)** | 23.50% [17.50, 29.50] / 0.3294 [0.2741, 0.3847] | 23.62% / 0.3286 | 23.53% [17.65, 29.41] / 0.3283 [0.2714, 0.3862] | +0.03 pp / -0.0011 |
| Hybrid SPW + LTR + Recency | 31.00% [24.50, 37.50] / 0.3832 [0.3234, 0.4427] | 31.16% / 0.3826 | 31.55% [25.13, 37.97] / 0.3875 [0.3243, 0.4509] | +0.55 pp / +0.0043 |
| Alkhazi (2020) [Hybrid Pool] | 33.50% [27.00, 40.00] / 0.3988 [0.3365, 0.4600] | 33.17% / 0.3957 | 33.69% [27.27, 40.64] / 0.3997 [0.3353, 0.4648] | +0.19 pp / +0.0009 |
| Alkhazi (2020) [TF-IDF Pool] | 32.00% [25.50, 38.50] / 0.3712 [0.3092, 0.4328] | 31.66% / 0.3680 | 31.55% [25.13, 38.50] / 0.3676 [0.3050, 0.4324] | -0.45 pp / -0.0036 |
| SVM (Candidate Space) | 22.50% [17.00, 28.50] / 0.3021 [0.2471, 0.3571] | 22.61% / 0.3020 | 22.46% [16.58, 28.34] / 0.3008 [0.2439, 0.3575] | -0.04 pp / -0.0013 |
| kNN Majority Voting | 23.50% [18.00, 29.50] / 0.3207 [0.2655, 0.3753] | 23.12% / 0.3173 | 22.46% [16.58, 28.34] / 0.3152 [0.2589, 0.3723] | -1.04 pp / -0.0055 |
| WSM-SPW | 16.00% [11.00, 21.00] / 0.2716 [0.2231, 0.3209] | 16.08% / 0.2719 | 16.58% [11.23, 21.93] / 0.2772 [0.2259, 0.3290] | +0.58 pp / +0.0056 |

*(Parallel Policy A/B/C tables for `config_c_reproduced` show identical stability and are stored in full inside `test_label_attribution_sensitivity.json`.)*

---

## 4. Statistical Robustness on the Strict Policy C Subset

- **Paired `Config C_no_samesec - Config C` restricted to Policy C (`N = 174 / 194 / 187`, 13-model core family):** Zero models reach Holm significance on any repository (`Proposed LTR`: Thunderbird `+2.30 pp / +0.0166 MRR, p_holm=1.0000`; Firefox `-2.58 pp / -0.0185 MRR, p_raw=0.0298 / p_holm=0.3874` NS; Core `+0.00 pp / +0.0017 MRR, p_holm=1.0000`).
- **Within-`Config C_no_samesec` Model Ordering on Policy C (`12-model` baseline family):**
  - **Thunderbird (`N=174`):** Proposed LTR significantly beats Popularity (`+37.36 pp, p_holm<0.0001`), kNN (`+14.37 pp, p_holm<0.0001`), SVM Cand (`+13.22 pp, p_holm=0.0021`), and WSM-SPW (`+11.49 pp, p_holm=0.0055`), while tying Alkhazi Hybrid (`+0.00 pp, p_holm=1.0000`) and `13-dim LTR w/o SPW` (`+1.15 pp, p_holm=1.0000`).
  - **Firefox (`N=194`):** Proposed LTR significantly beats Popularity (`+27.84 pp`), SVM Cand (`+8.76 pp, p_holm=0.0198`), and WSM-SPW (`+9.79 pp, p_holm=0.0198`), ties `13-dim LTR w/o SPW` (`+0.52 pp, p_holm=0.6608`), and significantly trails both Alkhazi Hybrid (`-7.73 pp, p_holm=0.0198`) and `+Recency` (`-10.82 pp, p_holm=0.0011`).
  - **Core (`N=187`):** Proposed LTR significantly beats Popularity (`+18.18 pp, p_holm<0.0001`), ties kNN, SVM, and `13-dim LTR w/o SPW` (`p_holm >= 0.4404`), and significantly trails Alkhazi Hybrid (`-10.16 pp, p_holm<0.0001`) and `+Recency` (`-8.02 pp, p_holm=0.0081`).

**Conclusion:** Excluding the two post-`FIXED` placeholder bugs (`#821283`, `#799504`) and all `43` same-second test bugs changes zero substantive model-ranking conclusions, while eliminating invalid ground-truth attribution.
