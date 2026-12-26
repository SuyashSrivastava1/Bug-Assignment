# Combined Config C Counterfactual Validation & Benchmark Replacement Recommendation

**Manuscript:** *Hybrid Semantic Prototype Weighting and Learning-to-Rank for Automated Bug Assignment* (IEEE Access `Access-2026-58588`)  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Experiment Runner:** `experiments/temporal_eligibility_counterfactual/run_config_c_counterfactual.py` (`v2.0.0-config-c-full-temporal-validation`)  
**Primary Machine-Readable Evidence:** `experiments/temporal_eligibility_counterfactual/config_c_counterfactual_results.json` (`sha256: 06ef64364fb123c8c3539fa71dd8ff69e903b474349866aeb228e6151b823367`)  
**Executed Clean Code Snapshot:** `HEAD = 470b001de7fe69026ad3a2802c4e87f4a51d3093` (`working_tree_dirty: false`, `dirty_file_count: 0`, `reused_stale_checkpoints: false`, `seed = 42`, total CPU runtime `74,902.46 s` = `20h 48m 22s`)  
**Companion Audit Reports:**
- `experiments/temporal_eligibility_counterfactual/Assignment_History_Audit_Report.md`
- `experiments/temporal_eligibility_counterfactual/Fix_Time_Reconstruction_Report.md`
- `experiments/temporal_eligibility_counterfactual/C2_Opening_Metadata_Reconstruction_Report.md`

---

## 1. Executive Summary

This report synthesizes a complete, isolated, clean-snapshot four-dataset counterfactual study evaluating the combined impact of closing **all four empirically verified temporal leakage channels** identified in previous scientific-integrity audits:
1. **Strict Completion-Time Eligibility (`Config B`):** Joint `(resolution.json, bug_status.json)` as-of-query replay requiring `created_at < query_ts AND latest_res(when < query_ts) == FIXED AND latest_status(when < query_ts) in {RESOLVED, VERIFIED, CLOSED}` on Mozilla repositories, and explicitly separated `conservative_csv_changed_proxy` (`created_at < query_ts AND closed_at < query_ts`) on Eclipse IDE.
2. **Strict As-Of-Query Assignment History (`assigned_to.json`):** Replaces final CSV `Assignee` with historical `assigned_to(when < query_ts)`, excludes `217` ambiguous post-`FIXED` human-to-other-human bugs without silent CSV fallback, and enforces order-invariant equal-timestamp tie rules.
3. **Exact `FIXED`-Event Fix-Time (`Variant B`):** Replaces inflated CSV `Changed - Opened` with exact as-of-query `(t_fixed_obs(query_ts) - opening_ts) / 3600` (zero future re-fix leak on reopened bugs), with Conservative Clean-Only `Variant C` evaluated as a sensitivity bound.
4. **C-2 Opening-Time Metadata Reconstruction:** Replaces final post-triage `Component`, `Product`, `Severity`, and `Summary` (`short_desc`) with exact `when == reports.opening` values (zero CSV fallback, preserving literal empty `""` opening fields) and re-encodes opening-time `Summary` freshly at canonical `batch_size=32`.

**Headline Scientific Outcomes:**
1. **Exact Baseline Reproducibility Verified (44/44 Core Single-Split Parity):** Fixing embedding batching to encode `train_bugs` and `test_bugs` independently at canonical `batch_size=32` achieved **11/11 bit-exact non-Transformer core parity on every single repository (`44/44`)** against `results/canonical_results.json`, plus **6/8 exact fresh DistilRoBERTa parity** (Thunderbird `2/2`, Firefox `2/2`, Core `2/2` bit-exact; Eclipse reproduces the known PyTorch `2.13` CPU fresh-train shift). In 5-fold CV, Config A matched `11/11` on Firefox and Core, `9/11` on Thunderbird, and `8/11` on Eclipse (only float32-vs-float64 TF-IDF tie-breaks in Alkhazi `<= 0.08 pp` / `0.0014` MRR and a `0.0001` Popularity MRR rounding difference).
2. **Temporal Leakage Causes Large, Statistically Significant Inflation Across All Four Repositories in 5-Fold CV (`N = 8,010`):** Moving from `Config A` to `Config C` (Mozilla) or `Config B` (Eclipse proxy) drops Stage-1 Recall@20 by **`-4.88 pp`** (Firefox), **`-5.39 pp`** (Eclipse proxy), **`-7.32 pp`** (Thunderbird), and **`-7.72 pp`** (Mozilla Core), and drops `Hybrid SPW + LTR (Proposed)` by **`-2.48 pp / -0.0434 MRR`** (Thunderbird, MRR `p_holm < 0.0001`), **`-2.63 pp / -0.0284 MRR`** (Firefox, both `p_holm < 0.0001`), **`-4.20 pp / -0.0543 MRR`** (Core, both `p_holm < 0.0001`), and **`-4.94 pp / -0.0547 MRR`** (Eclipse proxy, both `p_holm < 0.0001`). Every single MRR drop remains highly significant under both Holm-Bonferroni (`p_holm < 0.0001`) and temporal block-bootstrap (`L=10` and `L=20`, `p_holm < 0.0001`).
3. **C-2 Opening-Time Metadata Adds a Major Second Drop on Mozilla Core Beyond Config B:** On Mozilla Core 5-fold CV (`N = 2,500`), moving from `Config B → Config C` produces an *additional* highly significant decline across almost all models: Stage-1 Recall@20 `-2.96 pp`, `Hybrid SPW + LTR` `-2.04 pp` (`p_holm = 0.0035`) / `-0.0240 MRR` (`p_holm < 0.0001`), `Hybrid SPW + LTR + Recency` `-2.60 pp / -0.0299 MRR` (`p_holm < 0.0001`), and `Alkhazi [Hybrid Pool]` `-4.36 pp / -0.0402 MRR` (`p_holm < 0.0001`). On Firefox CV (`N = 2,395`), `Config C` vs. `Config B` is statistically neutral (`dR@20 = +0.34 pp`, all `p_holm >= 0.0957`), while on Thunderbird CV (`N = 725`) Stage-1 Recall@20 drops a further `-1.94 pp`.
4. **Core Relative Ordering Holds Against Classical Baselines, While SPW Null Effect & Alkhazi Strength Sharpen:** Under strict Config C (and Eclipse Config B) 5-fold CV, `Hybrid SPW + LTR (Proposed)` still decisively beats Popularity, kNN Majority Voting, SVM (Cand Space), SVM (Full Pool), WSM-Uniform, and WSM-SPW across all 4 repositories (`p_holm <= 0.0110` Top-1, `p_holm < 0.0001` MRR, confirmed at `L=10` and `L=20`). However:
   - Removing the 6 SPW prototype features (`LTR w/o SPW 13-dim`) produces **zero statistically significant difference** on any dataset (`|ΔTop-1| <= 0.28 pp`, `|ΔMRR| <= 0.0021`, all `p_holm >= 0.2680`).
   - `Alkhazi et al. (2020) [Hybrid Pool]` significantly outperforms `Hybrid SPW + LTR (Proposed)` on Firefox (`+3.47 pp / +0.0323 MRR`), Core (`+5.24 pp / +0.0443 MRR`), and Eclipse Config B (`+4.35 pp / +0.0332 MRR`, all `p_holm < 0.0001`), and leads numerically on Thunderbird (`+2.21 pp, p_holm = 0.3640`; MRR `+0.0199, p_raw = 0.0143, p_holm = 0.0572`). Adding the 3 recency features (`Hybrid SPW + LTR + Recency`) narrows the gap substantially on Firefox (statistically tied with `Alkhazi [Hybrid Pool]`, `p_holm = 0.7680` Top-1 / `0.3255` MRR) and Core (`-1.32 pp, p_holm = 0.0640`; MRR `-0.0086, p_holm = 0.0236`).
5. **Final Benchmark-Replacement Verdict:** **Qualified Recommendation — Promote Config C for Mozilla (3 datasets) with Explicit Eclipse Proxy Separation; Do NOT Silently Replace All 4 Datasets Yet.** Config C is fully verified and reproducible on Firefox, Core, and Thunderbird, but a blanket 4-dataset canonical replacement is blocked primarily by **(a)** missing raw Eclipse Bugzilla event logs, **(b)** final-Product cohort selection (`5,521` migrated Mozilla training bugs), **(c)** two post-`FIXED` test-label attributions (`#821283`, `#799504`), and **(d)** absence of 5-fold CV DistilRoBERTa runs due to CPU compute constraints.

---

## 2. Exact Baseline Reproducibility Audit (`Config A` vs. `results/canonical_results.json`)

To guarantee that counterfactual deltas are not confounded by implementation drift, `Config A` was engineered to reproduce `results/canonical_results.json` from scratch using fresh pinned offline `all-MiniLM-L6-v2` embeddings (`batch_size=32`, encoding `train_bugs` and `test_bugs` independently) and fresh zero-cache `distilroberta-base` fine-tuning (`seed=42`).

### 2.1 Single-Split Config A Parity (`N = 200` per Dataset)

| Repository | Non-Transformer Core (11 Metrics/Models) | DistilRoBERTa (Full Pool & Cand Space) | Notes |
|---|---:|---:|---|
| **Thunderbird** | **11 / 11 EXACT** | **2 / 2 EXACT** (`24.00%/0.3801`, `27.50%/0.3873`) | **13/13 bit-exact** |
| **Mozilla Firefox** | **11 / 11 EXACT** | **2 / 2 EXACT** (`28.00%/0.3536`, `26.50%/0.3610`) | **13/13 bit-exact** |
| **Mozilla Core** | **11 / 11 EXACT** | **2 / 2 EXACT** (`17.00%/0.2768`, `21.00%/0.3044`) | **13/13 bit-exact** |
| **Eclipse IDE** | **11 / 11 EXACT** | **0 / 2** (`15.50%/0.2645` vs. `16.00%/0.2617`; `18.00%/0.2783` vs. `17.50%/0.2705`) | Reproduces exact previously documented PyTorch `2.13` CPU fresh-train shift (`Full_Computational_Reproduction_Report.md`) |
| **Total** | **44 / 44 EXACT** | **6 / 8 EXACT** | Zero non-Transformer drift anywhere |

### 2.2 5-Fold Expanding-Window CV Config A Parity (`N = 8,010` Pooled Queries)

| Repository (`N_pooled`) | Exact Parity | Specific Minor Deviations vs. `results/canonical_results.json` | Root Cause |
|---|---:|---|---|
| **Mozilla Firefox** (`2,395`) | **11 / 11 EXACT** | None | Bit-exact across all 11 entries |
| **Mozilla Core** (`2,500`) | **11 / 11 EXACT** | None | Bit-exact across all 11 entries |
| **Thunderbird** (`725`) | **9 / 11 EXACT** | Alkhazi TF-IDF MRR `0.3187` vs. `0.3194` (`-0.0007`, Top-1 identical `23.31%`); Alkhazi Hybrid `24.55%/0.3392` vs. `24.69%/0.3401` (`-0.14 pp` = 1 bug / `-0.0009` MRR) | `float32` vs. `float64` sparse TF-IDF cosine tie-breaking in early small CV folds |
| **Eclipse IDE** (`2,390`) | **8 / 11 EXACT** | Alkhazi TF-IDF `39.96%/0.5022` vs. `40.04%/0.5036` (`-0.08 pp`); Alkhazi Hybrid `40.13%/0.5081` vs. `40.17%/0.5084` (`-0.04 pp`); Popularity MRR `0.2572` vs. `0.2571` (`+0.0001`, Top-1 identical `10.63%`) | `float32` vs. `float64` sparse TF-IDF cosine tie-breaking + 4th-decimal rounding |

Every single `Stage-1 Recall@20`, `Hybrid SPW + LTR`, `Hybrid SPW + LTR + Recency`, `WSM-Uniform`, `WSM-SPW`, `kNN`, `SVM (Cand Space)`, and `SVM (Full Pool)` 5-fold CV figure is **100% bit-exact across all 4 repositories**.

---

## 3. Four-Dataset Single-Split Results (`N = 200`, All 15 Models + Fresh DistilRoBERTa)

All DistilRoBERTa checkpoints were trained from scratch inside isolated temporary directories (`reused_stale_checkpoints: false`, `distilroberta-base` revision `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`, `max_length=48`, `lr=5e-5`, `seed=42`).

### 3.1 Thunderbird (`n_train = 2,709`, `n_test = 200`, `eligible@T_split: A=2,709 / B=2,625 / C=2,622`)

| Model | Config A (T1 / T3 / T5 / MRR) | Config B (T1 / T3 / T5 / MRR) | Config C (T1 / T3 / T5 / MRR) | `C - A` ΔT1 (`p_raw` / `p_holm`) | `C - A` ΔMRR (`p_raw` / `p_holm` / `b10_h` / `b20_h`) |
|---|---:|---:|---:|---:|---:|
| *Stage-1 Recall@20* | *63.50% (127/200)* | *61.50% (123/200)* | *59.50% (119/200)* | *-4.00 pp* | — |
| Most-Frequent-Developer | 0.00 / 2.50 / 24.50 / 0.1257 | 0.00 / 2.50 / 24.50 / 0.1234 | 0.00 / 2.50 / 24.50 / 0.1235 | +0.00 (1.0000 / 1.0000) | -0.0023 (0.0000 / **0.0000** / **0.0000** / **0.0000**) |
| TF-IDF + Cosine (Top-5) | 18.00 / 34.00 / 45.00 / 0.3004 | 16.00 / 31.50 / 41.50 / 0.2798 | 15.00 / 34.00 / 42.50 / 0.2768 | -3.00 (0.2357 / 1.0000) | -0.0236 (0.1775 / 1.0000 / 1.0000 / 1.0000) |
| SBERT + Cosine (Top-5) | 21.00 / 37.50 / 48.00 / 0.3307 | 21.00 / 38.50 / 47.50 / 0.3287 | 22.50 / 37.00 / 46.00 / 0.3336 | +1.50 (0.5132 / 1.0000) | +0.0029 (0.8205 / 1.0000 / 1.0000 / 1.0000) |
| kNN Majority Voting | 25.00 / 42.00 / 53.50 / 0.3594 | 23.00 / 42.50 / 50.50 / 0.3434 | 22.50 / 42.50 / 50.50 / 0.3391 | -2.50 (0.3251 / 1.0000) | -0.0203 (0.2280 / 1.0000 / 1.0000 / 1.0000) |
| SVM (Candidate Space) | 23.50 / 38.50 / 46.50 / 0.3375 | 19.50 / 36.00 / 42.50 / 0.3099 | 23.50 / 37.00 / 43.50 / 0.3284 | +0.00 (1.0000 / 1.0000) | -0.0091 (0.6240 / 1.0000 / 1.0000 / 1.0000) |
| SVM (Full Pool) | 22.50 / 36.50 / 42.00 / 0.3205 | 19.50 / 34.00 / 40.50 / 0.2966 | 22.50 / 37.50 / 43.00 / 0.3220 | +0.00 (1.0000 / 1.0000) | +0.0015 (0.9351 / 1.0000 / 1.0000 / 1.0000) |
| DistilRoBERTa (Full Pool) | 24.00 / 44.50 / 53.00 / 0.3801 | 14.00 / 27.00 / 43.00 / 0.2639 | 17.00 / 28.00 / 41.00 / 0.2848 | -7.00 (0.0057 / 0.0798) | -0.0953 (0.0000 / **0.0000** / **0.0000** / **0.0224**) |
| DistilRoBERTa (Cand Space) | 27.50 / 46.00 / 51.00 / 0.3873 | 17.50 / 36.00 / 45.00 / 0.2964 | 17.50 / 34.00 / 46.00 / 0.2935 | -10.00 (0.0000 / **0.0000**) | -0.0938 (0.0000 / **0.0000** / **0.0000** / **0.0224**) |
| Alkhazi (2020) [TF-IDF Pool] | 31.50 / 54.50 / 58.50 / 0.4295 | 36.00 / 53.00 / 59.50 / 0.4526 | 31.50 / 54.50 / 60.00 / 0.4307 | +0.00 (1.0000 / 1.0000) | +0.0013 (0.9452 / 1.0000 / 1.0000 / 1.0000) |
| Alkhazi (2020) [Hybrid Pool] | 32.00 / 55.50 / 62.00 / 0.4487 | 36.00 / 54.00 / 61.00 / 0.4570 | 31.50 / 52.00 / 58.50 / 0.4228 | -0.50 (0.9075 / 1.0000) | -0.0259 (0.1186 / 1.0000 / 1.0000 / 1.0000) |
| WSM-Uniform | 22.00 / 48.50 / 55.50 / 0.3636 | 21.50 / 48.50 / 54.50 / 0.3573 | 20.00 / 49.00 / 52.50 / 0.3441 | -2.00 (0.4226 / 1.0000) | -0.0195 (0.2114 / 1.0000 / 0.6160 / 0.3850) |
| WSM-SPW | 24.50 / 49.00 / 55.50 / 0.3788 | 25.00 / 49.00 / 54.50 / 0.3773 | 23.00 / 48.50 / 53.00 / 0.3636 | -1.50 (0.5780 / 1.0000) | -0.0152 (0.3247 / 1.0000 / 1.0000 / 1.0000) |
| LTR w/o SPW / Cat. D (13-dim) | 35.00 / 52.00 / 57.00 / 0.4506 | 33.00 / 51.00 / 56.00 / 0.4316 | 34.00 / 50.00 / 53.50 / 0.4312 | -1.00 (0.7822 / 1.0000) | -0.0193 (0.2932 / 1.0000 / 1.0000 / 1.0000) |
| **Hybrid SPW + LTR (Proposed)** | **37.00 / 51.00 / 57.50 / 0.4607** | **32.50 / 52.50 / 56.00 / 0.4295** | **33.00 / 51.00 / 54.00 / 0.4261** | -4.00 (0.1036 / 1.0000) | -0.0345 (0.0462 / 0.5544 / 0.1704 / 0.2904) |
| **Hybrid SPW + LTR + Recency** | **34.00 / 55.00 / 61.50 / 0.4513** | **34.50 / 56.50 / 60.50 / 0.4568** | **33.50 / 54.00 / 59.00 / 0.4414** | -0.50 (0.9221 / 1.0000) | -0.0098 (0.5964 / 1.0000 / 1.0000 / 1.0000) |

### 3.2 Mozilla Firefox (`n_train = 9,389`, `n_test = 200`, `eligible@T_split: A=9,389 / B=9,234 / C=9,221`)

| Model | Config A (T1 / T3 / T5 / MRR) | Config B (T1 / T3 / T5 / MRR) | Config C (T1 / T3 / T5 / MRR) | `C - A` ΔT1 (`p_raw` / `p_holm`) | `C - A` ΔMRR (`p_raw` / `p_holm` / `b10_h` / `b20_h`) |
|---|---:|---:|---:|---:|---:|
| *Stage-1 Recall@20* | *63.00% (126/200)* | *60.00% (120/200)* | *60.00% (120/200)* | *-3.00 pp* | — |
| Most-Frequent-Developer | 0.50 / 3.50 / 6.50 / 0.0520 | 0.50 / 3.50 / 6.50 / 0.0514 | 0.50 / 3.50 / 6.50 / 0.0514 | +0.00 (1.0000 / 1.0000) | -0.0006 (0.0002 / **0.0026** / **0.0000** / **0.0000**) |
| TF-IDF + Cosine (Top-5) | 22.00 / 36.50 / 43.00 / 0.3270 | 21.00 / 34.50 / 41.50 / 0.3104 | 23.50 / 34.00 / 42.50 / 0.3265 | +1.50 (0.5402 / 1.0000) | -0.0005 (0.9736 / 1.0000 / 1.0000 / 1.0000) |
| SBERT + Cosine (Top-5) | 22.00 / 41.00 / 52.00 / 0.3444 | 21.00 / 39.00 / 50.00 / 0.3312 | 19.50 / 35.00 / 45.50 / 0.3181 | -2.50 (0.2406 / 1.0000) | -0.0262 (0.0523 / 0.5230 / 0.2662 / 0.1260) |
| kNN Majority Voting | 24.50 / 44.50 / 53.50 / 0.3648 | 23.50 / 44.50 / 52.00 / 0.3535 | 23.50 / 44.00 / 52.00 / 0.3541 | -1.00 (0.7072 / 1.0000) | -0.0108 (0.3918 / 1.0000 / 1.0000 / 1.0000) |
| SVM (Candidate Space) | 23.50 / 44.00 / 54.50 / 0.3562 | 16.00 / 39.50 / 49.00 / 0.2988 | 19.50 / 40.00 / 46.50 / 0.3137 | -4.00 (0.1207 / 1.0000) | -0.0424 (0.0212 / 0.2332 / 0.2662 / **0.0330**) |
| SVM (Full Pool) | 22.00 / 39.50 / 49.00 / 0.3295 | 16.00 / 33.50 / 41.50 / 0.2722 | 18.00 / 34.00 / 41.00 / 0.2776 | -4.00 (0.1011 / 1.0000) | -0.0519 (0.0055 / 0.0660 / 0.1248 / **0.0000**) |
| DistilRoBERTa (Full Pool) | 28.00 / 35.00 / 36.00 / 0.3536 | 3.00 / 22.00 / 35.50 / 0.1682 | 5.50 / 35.00 / 38.00 / 0.2210 | -22.50 (0.0000 / **0.0000**) | -0.1326 (0.0000 / **0.0000** / **0.0000** / **0.0000**) |
| DistilRoBERTa (Cand Space) | 26.50 / 38.50 / 51.00 / 0.3610 | 11.00 / 32.50 / 41.00 / 0.2529 | 12.50 / 35.50 / 39.50 / 0.2685 | -14.00 (0.0000 / **0.0000**) | -0.0925 (0.0000 / **0.0000** / **0.0000** / **0.0000**) |
| Alkhazi (2020) [TF-IDF Pool] | 36.00 / 50.00 / 56.50 / 0.4355 | 37.50 / 48.50 / 53.50 / 0.4376 | 38.00 / 50.00 / 52.50 / 0.4426 | +2.00 (0.4080 / 1.0000) | +0.0071 (0.6728 / 1.0000 / 1.0000 / 1.0000) |
| Alkhazi (2020) [Hybrid Pool] | 35.50 / 55.50 / 62.00 / 0.4558 | 36.00 / 51.00 / 58.50 / 0.4454 | 38.50 / 51.00 / 58.50 / 0.4568 | +3.00 (0.1894 / 1.0000) | +0.0011 (0.9445 / 1.0000 / 1.0000 / 1.0000) |
| WSM-Uniform | 18.00 / 33.00 / 44.00 / 0.2933 | 18.50 / 32.50 / 44.00 / 0.2934 | 17.00 / 33.50 / 48.00 / 0.2849 | -1.00 (0.6329 / 1.0000) | -0.0084 (0.4773 / 1.0000 / 1.0000 / 1.0000) |
| WSM-SPW | 18.00 / 34.00 / 45.00 / 0.2971 | 19.00 / 33.00 / 46.00 / 0.2990 | 18.50 / 34.50 / 48.50 / 0.2966 | +0.50 (0.8736 / 1.0000) | -0.0005 (0.9665 / 1.0000 / 1.0000 / 1.0000) |
| LTR w/o SPW / Cat. D (13-dim) | 32.50 / 52.50 / 58.00 / 0.4321 | 29.00 / 52.00 / 55.00 / 0.4003 | 30.50 / 50.50 / 56.00 / 0.4112 | -2.00 (0.5306 / 1.0000) | -0.0209 (0.2210 / 1.0000 / 1.0000 / 1.0000) |
| **Hybrid SPW + LTR (Proposed)** | **31.50 / 51.50 / 58.00 / 0.4261** | **30.00 / 51.00 / 55.00 / 0.4070** | **31.00 / 49.50 / 56.00 / 0.4129** | -0.50 (0.9144 / 1.0000) | -0.0131 (0.3821 / 1.0000 / 1.0000 / 1.0000) |
| **Hybrid SPW + LTR + Recency** | **36.00 / 56.00 / 61.00 / 0.4627** | **40.00 / 54.50 / 57.50 / 0.4707** | **38.50 / 52.00 / 58.00 / 0.4641** | +2.50 (0.3179 / 1.0000) | +0.0013 (0.9341 / 1.0000 / 1.0000 / 1.0000) |

### 3.3 Mozilla Core (`n_train = 50,640`, `n_test = 200`, `eligible@T_split: A=50,640 / B=50,400 / C=50,197`)

| Model | Config A (T1 / T3 / T5 / MRR) | Config B (T1 / T3 / T5 / MRR) | Config C (T1 / T3 / T5 / MRR) | `C - A` ΔT1 (`p_raw` / `p_holm`) | `C - A` ΔMRR (`p_raw` / `p_holm` / `b10_h` / `b20_h`) |
|---|---:|---:|---:|---:|---:|
| *Stage-1 Recall@20* | *53.50% (107/200)* | *53.50% (107/200)* | *51.50% (103/200)* | *-2.00 pp* | — |
| Most-Frequent-Developer | 5.00 / 6.00 / 6.00 / 0.0739 | 5.00 / 6.00 / 6.00 / 0.0738 | 5.00 / 6.00 / 6.00 / 0.0738 | +0.00 (1.0000 / 1.0000) | -0.0001 (0.0004 / **0.0060** / **0.0000** / **0.0000**) |
| TF-IDF + Cosine (Top-5) | 19.50 / 35.00 / 41.50 / 0.2971 | 18.00 / 34.00 / 39.50 / 0.2837 | 17.00 / 31.00 / 39.00 / 0.2680 | -2.50 (0.1725 / 1.0000) | -0.0291 (0.0146 / 0.2044 / **0.0140** / **0.0000**) |
| SBERT + Cosine (Top-5) | 21.00 / 36.50 / 42.00 / 0.3129 | 21.00 / 35.00 / 40.00 / 0.3052 | 21.50 / 35.00 / 41.50 / 0.3090 | +0.50 (0.8783 / 1.0000) | -0.0039 (0.7171 / 1.0000 / 1.0000 / 1.0000) |
| kNN Majority Voting | 23.00 / 42.50 / 47.00 / 0.3365 | 22.00 / 40.50 / 44.50 / 0.3210 | 24.00 / 40.00 / 43.00 / 0.3278 | +1.00 (0.6356 / 1.0000) | -0.0087 (0.4366 / 1.0000 / 1.0000 / 1.0000) |
| SVM (Candidate Space) | 26.50 / 40.00 / 43.50 / 0.3430 | 25.00 / 38.00 / 41.50 / 0.3278 | 24.00 / 35.00 / 40.00 / 0.3153 | -2.50 (0.2144 / 1.0000) | -0.0277 (0.0443 / 0.3546 / 0.4554 / **0.0182**) |
| SVM (Full Pool) | 26.00 / 36.50 / 41.00 / 0.3249 | 26.00 / 35.50 / 40.00 / 0.3175 | 24.50 / 34.00 / 39.00 / 0.3088 | -1.50 (0.4857 / 1.0000) | -0.0161 (0.2479 / 1.0000 / 1.0000 / 1.0000) |
| DistilRoBERTa (Full Pool) | 17.00 / 32.00 / 37.00 / 0.2768 | 18.50 / 31.50 / 39.50 / 0.2794 | 15.00 / 27.50 / 32.50 / 0.2463 | -2.00 (0.3806 / 1.0000) | -0.0305 (0.0321 / 0.3210 / 0.2132 / 0.1512) |
| DistilRoBERTa (Cand Space) | 21.00 / 36.00 / 41.50 / 0.3044 | 22.00 / 35.50 / 41.00 / 0.3066 | 19.00 / 35.00 / 40.50 / 0.2856 | -2.00 (0.3504 / 1.0000) | -0.0188 (0.1857 / 1.0000 / 1.0000 / 1.0000) |
| Alkhazi (2020) [TF-IDF Pool] | 36.00 / 45.50 / 49.00 / 0.4152 | 33.50 / 44.00 / 48.50 / 0.3951 | 32.00 / 43.50 / 45.50 / 0.3768 | -4.00 (0.0547 / 0.7111) | -0.0383 (0.0155 / 0.2044 / 0.3674 / **0.0360**) |
| Alkhazi (2020) [Hybrid Pool] | 38.00 / 49.50 / 52.50 / 0.4418 | 36.00 / 49.00 / 52.00 / 0.4302 | 33.50 / 45.50 / 49.50 / 0.4032 | -4.50 (0.0362 / 0.5205) | -0.0386 (0.0275 / 0.3025 / 0.6656 / 0.0924) |
| WSM-Uniform | 16.00 / 34.50 / 44.50 / 0.2754 | 16.50 / 34.00 / 44.00 / 0.2773 | 16.50 / 34.50 / 43.00 / 0.2754 | +0.50 (0.8945 / 1.0000) | -0.0000 (0.9999 / 1.0000 / 1.0000 / 1.0000) |
| WSM-SPW | 16.00 / 37.50 / 45.00 / 0.2831 | 16.50 / 36.50 / 45.50 / 0.2846 | 17.00 / 35.50 / 44.00 / 0.2804 | +1.00 (0.7104 / 1.0000) | -0.0027 (0.8656 / 1.0000 / 1.0000 / 1.0000) |
| LTR w/o SPW / Cat. D (13-dim) | 27.50 / 44.00 / 48.50 / 0.3605 | 27.00 / 41.50 / 48.00 / 0.3570 | 24.00 / 39.00 / 47.50 / 0.3299 | -3.50 (0.1293 / 1.0000) | -0.0306 (0.0486 / 0.3546 / 0.6656 / 0.6944) |
| **Hybrid SPW + LTR (Proposed)** | **27.50 / 43.00 / 48.50 / 0.3606** | **27.00 / 41.00 / 48.00 / 0.3541** | **23.50 / 39.50 / 46.50 / 0.3270** | -4.00 (0.0755 / 0.9060) | -0.0336 (0.0239 / 0.2868 / 0.4200 / 0.3424) |
| **Hybrid SPW + LTR + Recency** | **34.50 / 48.50 / 51.50 / 0.4164** | **31.50 / 47.00 / 51.00 / 0.3982** | **30.00 / 46.50 / 49.50 / 0.3821** | -4.50 (0.0347 / 0.5205) | -0.0343 (0.0394 / 0.3546 / 0.2784 / 0.0924) |

### 3.4 Eclipse IDE — Explicitly Separated Proxy Track (`n_train = 9,362`, `n_test = 200`, `eligible@T_split: A=9,362 / B=9,259`; `Config C = not_applicable_no_raw_msr_history`)

| Model | Config A (T1 / T3 / T5 / MRR) | Config B [Proxy] (T1 / T3 / T5 / MRR) | `B - A` ΔT1 (`p_raw` / `p_holm`) | `B - A` ΔMRR (`p_raw` / `p_holm` / `b10_h` / `b20_h`) |
|---|---:|---:|---:|---:|
| *Stage-1 Recall@20* | *49.00% (98/200)* | *45.50% (91/200)* | *-3.50 pp* | — |
| Most-Frequent-Developer | 0.00 / 27.50 / 32.50 / 0.1646 | 0.00 / 27.50 / 32.50 / 0.1638 | +0.00 (1.0000 / 1.0000) | -0.0008 (0.0000 / **0.0000** / **0.0000** / **0.0052**) |
| TF-IDF + Cosine (Top-5) | 17.00 / 28.00 / 35.00 / 0.2600 | 16.50 / 26.50 / 33.50 / 0.2495 | -0.50 (0.8450 / 1.0000) | -0.0106 (0.2838 / 0.9088 / 0.7700 / 1.0000) |
| SBERT + Cosine (Top-5) | 17.50 / 27.00 / 35.50 / 0.2600 | 16.00 / 26.50 / 34.00 / 0.2469 | -1.50 (0.1294 / 1.0000) | -0.0131 (0.0731 / 0.4480 / 0.1908 / 0.4008) |
| kNN Majority Voting | 18.50 / 31.50 / 40.00 / 0.2661 | 18.00 / 30.00 / 37.00 / 0.2542 | -0.50 (0.6284 / 1.0000) | -0.0119 (0.0060 / 0.0780 / **0.0024** / **0.0052**) |
| SVM (Candidate Space) | 21.00 / 33.00 / 40.00 / 0.2848 | 19.50 / 30.00 / 36.00 / 0.2623 | -1.50 (0.2535 / 1.0000) | -0.0225 (0.0136 / 0.1496 / 0.1460 / 0.1854) |
| SVM (Full Pool) | 21.00 / 32.00 / 37.50 / 0.2883 | 19.50 / 28.50 / 34.00 / 0.2647 | -1.50 (0.2535 / 1.0000) | -0.0236 (0.0107 / 0.1284 / 0.0880 / 0.0572) |
| DistilRoBERTa (Full Pool) | 15.50 / 28.50 / 35.00 / 0.2645 | 14.50 / 26.00 / 29.00 / 0.2451 | -1.00 (0.6285 / 1.0000) | -0.0193 (0.0640 / 0.4480 / 0.2672 / 0.2336) |
| DistilRoBERTa (Cand Space) | 18.00 / 34.50 / 43.00 / 0.2783 | 18.00 / 31.00 / 38.00 / 0.2638 | +0.00 (1.0000 / 1.0000) | -0.0145 (0.0915 / 0.4575 / 0.3598 / 0.0580) |
| Alkhazi (2020) [TF-IDF Pool] | 30.50 / 46.00 / 49.00 / 0.3811 | 30.00 / 43.00 / 46.00 / 0.3702 | -0.50 (0.9126 / 1.0000) | -0.0109 (0.4715 / 0.9430 / 0.9384 / 1.0000) |
| Alkhazi (2020) [Hybrid Pool] | 29.00 / 43.00 / 46.00 / 0.3658 | 27.50 / 42.00 / 44.00 / 0.3483 | -1.50 (0.5640 / 1.0000) | -0.0175 (0.2272 / 0.9088 / 0.7700 / 1.0000) |
| WSM-Uniform | 4.00 / 28.50 / 40.00 / 0.1815 | 4.00 / 27.50 / 35.50 / 0.1714 | +0.00 (1.0000 / 1.0000) | -0.0101 (0.0017 / **0.0238** / **0.0000** / **0.0030**) |
| WSM-SPW | 5.00 / 26.50 / 40.00 / 0.1846 | 4.50 / 25.00 / 35.00 / 0.1703 | -0.50 (0.6316 / 1.0000) | -0.0143 (0.0157 / 0.1570 / **0.0000** / **0.0030**) |
| LTR w/o SPW / Cat. D (13-dim) | 24.00 / 41.00 / 45.50 / 0.3330 | 21.50 / 38.50 / 42.00 / 0.3076 | -2.50 (0.2025 / 1.0000) | -0.0253 (0.0359 / 0.2872 / 0.7700 / 1.0000) |
| **Hybrid SPW + LTR (Proposed)** | **23.50 / 42.50 / 46.50 / 0.3339** | **21.50 / 38.50 / 41.50 / 0.3067** | -2.00 (0.3432 / 1.0000) | -0.0272 (0.0278 / 0.2502 / 0.3984 / 0.3066) |
| **Hybrid SPW + LTR + Recency** | **25.00 / 43.50 / 47.00 / 0.3441** | **27.00 / 42.00 / 44.00 / 0.3465** | +2.00 (0.4744 / 1.0000) | +0.0024 (0.8830 / 0.9430 / 0.9384 / 1.0000) |

### 3.5 Diagnostic Explanation of the Sharp DistilRoBERTa Drop on Firefox & Thunderbird
A striking single-split finding is the steep drop of fresh `DistilRoBERTa (Full Pool)` from `Config A → Config B` on **Firefox** (`28.00% → 3.00%`, `-25.00 pp`, `p_holm < 0.0001`; `Cand Space`: `26.50% → 11.00%`, `-15.50 pp`) and **Thunderbird** (`24.00% → 14.00%`, `-10.00 pp`, `p_holm < 0.0001`), compared to near-invariance on **Mozilla Core** (`17.00% → 18.50%` in B, `15.00%` in C, `p_holm = 1.0000`) and **Eclipse** (`15.50% → 14.50%`, `p_holm = 1.0000`). A targeted split-boundary diagnostic reveals two compounding mechanisms:
1. **Heavy Concentration of Future-Resolved Pre-Split Bugs Among Active Test-200 Developers:** Of the last 200 training bugs immediately preceding `T_split`, **90 / 200 (45.0%)** on Firefox and **42 / 200 (21.0%)** on Thunderbird were still unresolved at `T_split`. Overall, **82.6% (`128 / 155`)** of Firefox's excluded training bugs and **82.1% (`69 / 84`)** of Thunderbird's excluded training bugs belonged to the exact developers appearing in Test-200. On Firefox, the top four Test-200 developers account for `101 / 200 (50.5%)` of all test queries; two of them are recently active newcomers (`22` test bugs each) who lost **37.5% (`16 → 10`)** and **33.3% (`15 → 10`)** of their entire training history when unresolved pre-split bugs were removed! On Thunderbird, two major test developers (`31` and `13` test bugs) lost **29.6% (`54 → 38`)** and **38.7% (`31 → 19`)** of their training examples, and `2` test bugs became newly unseen.
2. **Interaction With 3-Epoch Softmax Under-Convergence Over 837 Classes:** Under the canonical 3-epoch CPU training budget (`lr=5e-5`, final loss `4.39` in A vs. `4.42` in B and `4.49` in C), stripping 33%–38% of recent examples from emerging 10-to-16-bug classes pushes their Top-1 logits just below entrenched legacy classes (notice Firefox Top-5 remains `35.50%` in B and `38.00%` in C vs. `36.00%` in A, and Top-3 recovers to `35.00%` in C—identical to Config A!). In contrast, Mozilla Core's top Test-200 developers already possess `346–2,164` prior resolved bugs, so removing `240` unresolved pre-split bugs (`0.47%` of `50,640`) leaves DistilRoBERTa stable. This empirically demonstrates both **(i)** how opening-time leakage artificially props up batch neural classifiers on emerging developers right before `T_split`, and **(ii)** why a single 3-epoch CPU fine-tuning run exhibits high Top-1 variance over 800+ imbalanced classes.

---

## 4. Four-Dataset 5-Fold Expanding-Window Temporal CV (`N = 8,010` Pooled Queries)

Because `N = 200` single splits have wide confidence intervals (`±4–5 pp`), 5-fold expanding-window temporal CV (`N = 725` Thunderbird, `2,390` Eclipse, `2,395` Firefox, `2,500` Core) provides the high-powered primary statistical evaluation.

### 4.1 Aggregate 5-Fold CV Performance (Mean ± Std Over 5 Folds)

| Repository (`N_pooled`) | Model | Config A (Top-1 / MRR) | Config B (Top-1 / MRR) | Config C (Top-1 / MRR) | Pooled Cond. Top-1 (A / B / C) |
|---|---|---:|---:|---:|---:|
| **Thunderbird** (`725`) | *Stage-1 Recall@20* | *52.97 ± 9.74%* | *47.59 ± 11.93%* | *45.65 ± 11.53%* | — |
| | Popularity | 10.48 ± 10.23 / 0.1985 | 10.48 ± 10.23 / 0.1831 | 10.48 ± 10.23 / 0.1826 | 19.79 / 22.03 / 22.96 |
| | kNN Majority Voting | 19.59 ± 6.07 / 0.2869 | 18.62 ± 6.51 / 0.2657 | 17.52 ± 6.65 / 0.2504 | 36.98 / 39.13 / 38.37 |
| | SVM (Candidate Space) | 19.72 ± 5.46 / 0.2826 | 17.93 ± 7.10 / 0.2473 | 16.42 ± 6.58 / 0.2320 | 37.24 / 37.68 / 35.95 |
| | WSM-SPW | 17.79 ± 8.26 / 0.2839 | 17.10 ± 8.90 / 0.2649 | 16.55 ± 8.15 / 0.2556 | 33.59 / 35.94 / 36.25 |
| | Alkhazi [TF-IDF Pool] | 23.31 ± 6.33 / 0.3187 | 24.28 ± 6.71 / 0.3119 | 23.03 ± 6.51 / 0.3037 | 42.19 / 49.86 / 48.04 |
| | Alkhazi [Hybrid Pool] | 24.55 ± 5.70 / 0.3392 | 25.66 ± 6.39 / 0.3339 | 23.86 ± 7.07 / 0.3151 | 46.35 / 53.91 / 52.27 |
| | LTR w/o SPW (13-dim) | 25.24 ± 7.18 / 0.3438 | 21.93 ± 8.29 / 0.3064 | 21.93 ± 8.40 / 0.2970 | 47.66 / 46.09 / 48.04 |
| | **Hybrid SPW + LTR** | **24.14 ± 8.50 / 0.3386** | **22.21 ± 8.18 / 0.3075** | **21.65 ± 7.49 / 0.2952** | 45.57 / 46.67 / 47.43 |
| | **Hybrid SPW + LTR + Rec** | **24.14 ± 5.77 / 0.3405** | **24.41 ± 5.46 / 0.3248** | **21.38 ± 5.72 / 0.3024** | 45.57 / 51.30 / 46.83 |
| **Mozilla Firefox** (`2,395`) | *Stage-1 Recall@20* | *43.59 ± 9.14%* | *38.37 ± 10.51%* | *38.71 ± 10.16%* | — |
| | Popularity | 5.59 ± 4.76 / 0.1142 | 5.59 ± 4.76 / 0.1083 | 5.59 ± 4.76 / 0.1083 | 8.91 / 10.34 / 11.11 |
| | kNN Majority Voting | 14.20 ± 5.01 / 0.2191 | 12.19 ± 4.46 / 0.1926 | 11.86 ± 5.29 / 0.1881 | 32.57 / 31.77 / 30.64 |
| | SVM (Candidate Space) | 11.40 ± 4.75 / 0.1898 | 8.43 ± 3.33 / 0.1492 | 8.73 ± 3.75 / 0.1507 | 26.15 / 21.98 / 22.55 |
| | WSM-SPW | 9.94 ± 4.23 / 0.1898 | 8.94 ± 4.33 / 0.1712 | 8.23 ± 3.48 / 0.1651 | 22.80 / 23.29 / 21.25 |
| | Alkhazi [TF-IDF Pool] | 19.42 ± 8.10 / 0.2644 | 17.79 ± 7.90 / 0.2414 | 17.87 ± 7.21 / 0.2389 | 42.43 / 44.40 / 43.37 |
| | Alkhazi [Hybrid Pool] | 20.75 ± 8.71 / 0.2825 | 18.50 ± 8.58 / 0.2547 | 18.41 ± 8.13 / 0.2554 | 47.61 / 48.20 / 47.57 |
| | LTR w/o SPW (13-dim) | 18.16 ± 6.48 / 0.2568 | 15.28 ± 6.78 / 0.2242 | 15.20 ± 5.97 / 0.2250 | 41.67 / 39.83 / 39.27 |
| | **Hybrid SPW + LTR** | **17.58 ± 6.57 / 0.2514** | **14.82 ± 6.56 / 0.2207** | **14.95 ± 7.00 / 0.2230** | 40.33 / 38.63 / 38.62 |
| | **Hybrid SPW + LTR + Rec** | **18.29 ± 8.04 / 0.2689** | **16.24 ± 7.76 / 0.2400** | **17.87 ± 8.13 / 0.2516** | 41.95 / 42.33 / 46.17 |
| **Mozilla Core** (`2,500`) | *Stage-1 Recall@20* | *50.12 ± 3.84%* | *45.36 ± 4.85%* | *42.40 ± 5.19%* | — |
| | Popularity | 5.28 ± 3.71 / 0.0884 | 5.28 ± 3.71 / 0.0863 | 5.28 ± 3.71 / 0.0866 | 9.18 / 9.96 / 9.72 |
| | kNN Majority Voting | 17.24 ± 3.23 / 0.2632 | 15.16 ± 3.35 / 0.2337 | 14.40 ± 3.93 / 0.2195 | 34.40 / 33.42 / 33.96 |
| | SVM (Candidate Space) | 18.68 ± 3.74 / 0.2705 | 16.24 ± 3.42 / 0.2331 | 14.04 ± 4.82 / 0.2108 | 37.27 / 35.80 / 33.11 |
| | WSM-SPW | 13.08 ± 1.73 / 0.2267 | 12.12 ± 2.40 / 0.2104 | 11.16 ± 2.16 / 0.1915 | 26.10 / 26.72 / 26.32 |
| | Alkhazi [TF-IDF Pool] | 25.16 ± 2.63 / 0.3199 | 23.52 ± 3.45 / 0.2915 | 19.72 ± 4.18 / 0.2594 | 47.65 / 49.38 / 43.87 |
| | Alkhazi [Hybrid Pool] | 27.64 ± 2.65 / 0.3588 | 26.68 ± 3.26 / 0.3346 | 22.32 ± 4.59 / 0.2944 | 55.15 / 58.82 / 52.64 |
| | LTR w/o SPW (13-dim) | 21.08 ± 4.10 / 0.3037 | 19.20 ± 4.50 / 0.2757 | 16.80 ± 4.26 / 0.2484 | 42.06 / 42.33 / 39.62 |
| | **Hybrid SPW + LTR** | **21.28 ± 4.29 / 0.3045** | **19.12 ± 5.02 / 0.2741** | **17.08 ± 4.30 / 0.2501** | 42.46 / 42.15 / 40.28 |
| | **Hybrid SPW + LTR + Rec** | **25.20 ± 2.30 / 0.3440** | **23.60 ± 3.35 / 0.3158** | **21.00 ± 3.37 / 0.2859** | 50.28 / 52.03 / 49.53 |
| **Eclipse IDE [Proxy]** (`2,390`) | *Stage-1 Recall@20* | *65.98 ± 7.22%* | *60.59 ± 7.97%* | *N/A (no raw MSR)* | — |
| | Popularity | 10.63 ± 14.55 / 0.2572 | 10.63 ± 14.55 / 0.2524 | *N/A* | 15.98 / 17.47 / *N/A* |
| | kNN Majority Voting | 26.23 ± 6.87 / 0.3865 | 25.19 ± 6.78 / 0.3591 | *N/A* | 39.76 / 41.57 / *N/A* |
| | SVM (Candidate Space) | 27.78 ± 6.10 / 0.3931 | 23.77 ± 4.31 / 0.3413 | *N/A* | 42.11 / 39.23 / *N/A* |
| | WSM-SPW | 16.74 ± 9.93 / 0.3051 | 15.35 ± 8.92 / 0.2852 | *N/A* | 25.36 / 25.35 / *N/A* |
| | Alkhazi [TF-IDF Pool] | 39.96 ± 5.24 / 0.5022 | 37.32 ± 6.54 / 0.4614 | *N/A* | 58.15 / 58.63 / *N/A* |
| | Alkhazi [Hybrid Pool] | 40.13 ± 5.70 / 0.5081 | 37.20 ± 7.71 / 0.4606 | *N/A* | 60.81 / 61.40 / *N/A* |
| | LTR w/o SPW (13-dim) | 37.49 ± 8.35 / 0.4804 | 32.80 ± 10.28 / 0.4282 | *N/A* | 56.82 / 54.14 / *N/A* |
| | **Hybrid SPW + LTR** | **37.78 ± 8.13 / 0.4821** | **32.85 ± 10.51 / 0.4274** | *N/A* | 57.26 / 54.21 / *N/A* |
| | **Hybrid SPW + LTR + Rec** | **34.73 ± 4.50 / 0.4687** | **32.09 ± 2.15 / 0.4255** | *N/A* | 52.63 / 52.97 / *N/A* |

### 4.2 Cross-Config 5-Fold CV Statistical Comparisons (Raw vs. Holm-Bonferroni & Block-Bootstrap `L=10`, `L=20`)

Every cross-config family tests `m = 11` models simultaneously with Holm-Bonferroni FWER (`alpha = 0.05`). Bold `p`-values are significant at `alpha = 0.05`.

| Dataset & Contrast | Model | ΔTop-1 (pp) [95% CI] | T1 `p_raw` / `p_holm` | T1 `b10_h` / `b20_h` | ΔMRR [95% CI] | MRR `p_raw` / `p_holm` | MRR `b10_h` / `b20_h` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Thunderbird `C - A`** (`dR@20 = -7.32`) | Hybrid SPW + LTR | -2.48 [-4.97, +0.00] | **0.0492** / 0.2952 | 0.4044 / 0.4452 | -0.0434 [-0.0622, -0.0247] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | Hybrid SPW + LTR + Rec | -2.76 [-5.24, -0.28] | **0.0305** / 0.2135 | 0.2448 / 0.2928 | -0.0380 [-0.0582, -0.0188] | **0.0000** / **0.0000** | **0.0016** / **0.0012** |
| | Alkhazi [Hybrid Pool] | -0.69 [-3.45, +1.93] | 0.6122 / 1.0000 | 1.0000 / 1.0000 | -0.0241 [-0.0445, -0.0041] | **0.0207** / **0.0414** | 0.0616 / **0.0400** |
| | SVM (Cand Space) | -3.31 [-5.52, -1.10] | **0.0045** / **0.0495** | 0.0616 / **0.0462** | -0.0506 [-0.0690, -0.0327] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| **Thunderbird `C - B`** (`dR@20 = -1.94`) | Hybrid SPW + LTR | -0.55 [-2.48, +1.38] | 0.5796 / 1.0000 | 1.0000 / 1.0000 | -0.0122 [-0.0272, +0.0025] | 0.1004 / 0.5020 | 0.5704 / 0.6344 |
| | Hybrid SPW + LTR + Rec | -3.03 [-5.24, -0.97] | **0.0051** / 0.0561 | **0.0198** / **0.0198** | -0.0224 [-0.0390, -0.0065] | **0.0059** / 0.0590 | **0.0260** / **0.0300** |
| | Alkhazi [Hybrid Pool] | -1.79 [-4.14, +0.55] | 0.1443 / 1.0000 | 1.0000 / 1.0000 | -0.0188 [-0.0365, -0.0015] | **0.0351** / 0.2205 | 0.2532 / 0.1792 |
| **Firefox `C - A`** (`dR@20 = -4.88`) | Hybrid SPW + LTR | -2.63 [-3.88, -1.38] | **0.0000** / **0.0000** | **0.0000** / **0.0000** | -0.0284 [-0.0379, -0.0189] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | Hybrid SPW + LTR + Rec | -0.42 [-1.84, +1.00] | 0.5609 / 1.0000 | 1.0000 / 1.0000 | -0.0173 [-0.0283, -0.0061] | **0.0014** / **0.0014** | **0.0054** / **0.0070** |
| | Alkhazi [Hybrid Pool] | -2.34 [-3.72, -0.96] | **0.0005** / **0.0030** | **0.0060** / **0.0000** | -0.0272 [-0.0377, -0.0164] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | SVM (Cand Space) | -2.67 [-3.76, -1.59] | **0.0000** / **0.0000** | **0.0000** / **0.0000** | -0.0391 [-0.0482, -0.0301] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| **Firefox `C - B`** (`dR@20 = +0.34`) | Hybrid SPW + LTR | +0.13 [-0.96, +1.25] | 0.8208 / 1.0000 | 1.0000 / 1.0000 | +0.0023 [-0.0055, +0.0101] | 0.5582 / 1.0000 | 1.0000 / 1.0000 |
| | Hybrid SPW + LTR + Rec | +1.63 [+0.46, +2.80] | **0.0088** / 0.0968 | 0.1012 / **0.0330** | +0.0115 [+0.0030, +0.0200] | **0.0087** / 0.0957 | 0.0616 / **0.0352** |
| | Alkhazi [Hybrid Pool] | -0.08 [-1.29, +1.17] | 0.8927 / 1.0000 | 1.0000 / 1.0000 | +0.0006 [-0.0082, +0.0092] | 0.8827 / 1.0000 | 1.0000 / 1.0000 |
| **Core `C - A`** (`dR@20 = -7.72`) | Hybrid SPW + LTR | -4.20 [-5.56, -2.88] | **0.0000** / **0.0000** | **0.0000** / **0.0000** | -0.0543 [-0.0650, -0.0438] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | Hybrid SPW + LTR + Rec | -4.20 [-5.60, -2.80] | **0.0000** / **0.0000** | **0.0000** / **0.0000** | -0.0581 [-0.0696, -0.0464] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | Alkhazi [Hybrid Pool] | -5.32 [-6.72, -3.92] | **0.0000** / **0.0000** | **0.0000** / **0.0000** | -0.0643 [-0.0759, -0.0524] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | SVM (Cand Space) | -4.64 [-5.84, -3.44] | **0.0000** / **0.0000** | **0.0000** / **0.0000** | -0.0597 [-0.0697, -0.0499] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| **Core `C - B`** (`dR@20 = -2.96`) | Hybrid SPW + LTR | -2.04 [-3.24, -0.88] | **0.0007** / **0.0035** | **0.0060** / **0.0150** | -0.0240 [-0.0331, -0.0151] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | Hybrid SPW + LTR + Rec | -2.60 [-3.84, -1.36] | **0.0000** / **0.0000** | **0.0000** / **0.0000** | -0.0299 [-0.0398, -0.0200] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | Alkhazi [Hybrid Pool] | -4.36 [-5.68, -3.04] | **0.0000** / **0.0000** | **0.0000** / **0.0000** | -0.0402 [-0.0505, -0.0296] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | SVM (Cand Space) | -2.20 [-3.20, -1.16] | **0.0000** / **0.0000** | **0.0000** / **0.0000** | -0.0223 [-0.0303, -0.0142] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| **Eclipse `B - A` [Proxy]** (`dR@20 = -5.39`) | Hybrid SPW + LTR | -4.94 [-6.28, -3.60] | **0.0000** / **0.0000** | **0.0000** / **0.0000** | -0.0547 [-0.0640, -0.0454] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | Hybrid SPW + LTR + Rec | -2.64 [-4.23, -1.13] | **0.0005** / **0.0025** | **0.0060** / **0.0050** | -0.0432 [-0.0544, -0.0323] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | Alkhazi [Hybrid Pool] | -2.93 [-4.39, -1.42] | **0.0001** / **0.0007** | **0.0028** / **0.0000** | -0.0474 [-0.0583, -0.0367] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |
| | SVM (Cand Space) | -4.02 [-5.06, -2.97] | **0.0000** / **0.0000** | **0.0000** / **0.0000** | -0.0518 [-0.0598, -0.0438] | **0.0000** / **0.0000** | **0.0000** / **0.0000** |

### 4.3 Within-Config Scientific Conclusions Under Strict Config C (Mozilla) & Config B (Eclipse)

This table directly tests whether the manuscript's comparative claims survive under strict zero-leakage temporal isolation in 5-fold CV (`m = 10` Holm family for `Hybrid SPW + LTR` vs. all baselines; `m = 3` Holm family for `+Recency` vs. references):

| Within-Config 5-Fold CV Comparison | Thunderbird (Config C, `N=725`) | Mozilla Firefox (Config C, `N=2,395`) | Mozilla Core (Config C, `N=2,500`) | Eclipse IDE (Config B Proxy, `N=2,390`) |
|---|---|---|---|---|
| **Proposed LTR vs. Popularity** | `+11.17 pp` / `+0.1127` (**`p_h<0.0001`**) | `+9.35 pp` / `+0.1147` (**`p_h<0.0001`**) | `+11.80 pp` / `+0.1636` (**`p_h<0.0001`**) | `+22.22 pp` / `+0.1750` (**`p_h<0.0001`**) |
| **Proposed LTR vs. kNN Voting** | `+4.14 pp` (`p_h=0.0110`) / `+0.0449` (**`<0.0001`**) | `+3.09 pp` / `+0.0349` (**`p_h<0.0001`**) | `+2.68 pp` (`p_h=0.0008`) / `+0.0307` (**`<0.0001`**) | `+7.66 pp` / `+0.0683` (**`p_h<0.0001`**) |
| **Proposed LTR vs. SVM (Cand)** | `+5.24 pp` / `+0.0633` (**`p_h<0.0001`**) | `+6.22 pp` / `+0.0723` (**`p_h<0.0001`**) | `+3.04 pp` / `+0.0394` (**`p_h<0.0001`**) | `+9.08 pp` / `+0.0861` (**`p_h<0.0001`**) |
| **Proposed LTR vs. WSM-SPW** | `+5.10 pp` (`p_h=0.0048`) / `+0.0397` (**`<0.0001`**) | `+6.72 pp` / `+0.0580` (**`p_h<0.0001`**) | `+5.92 pp` / `+0.0586` (**`p_h<0.0001`**) | `+17.49 pp` / `+0.1422` (**`p_h<0.0001`**) |
| **Proposed LTR vs. LTR w/o SPW (13-d)** | `-0.28 pp` (`p_h=1.0000`) / `-0.0017` (`0.9477`) | `-0.25 pp` (`p_h=0.4545`) / `-0.0021` (`0.2833`) | `+0.28 pp` (`p_h=0.3205`) / `+0.0017` (`0.2680`) | `+0.04 pp` (`p_h=0.8937`) / `-0.0008` (`1.0000`) |
| **Proposed LTR vs. Alkhazi [TF-IDF]** | `-1.38 pp` (`p_h=0.8451`) / `-0.0085` (`0.9477`) | `-2.92 pp` (**`<0.0001`**) / `-0.0159` (**`0.0064`**) | `-2.64 pp` (**`0.0003`**) / `-0.0092` (`0.2212`) | `-4.48 pp` / `-0.0340` (**`p_h<0.0001`**) |
| **Proposed LTR vs. Alkhazi [Hybrid]** | `-2.21 pp` (`0.3640`) / `-0.0199` (`p_r=0.0143`, `p_h=0.0572`, `b20_h=0.0360`) | `-3.47 pp` / `-0.0323` (**`p_h<0.0001`**) | `-5.24 pp` / `-0.0443` (**`p_h<0.0001`**) | `-4.35 pp` / `-0.0332` (**`p_h<0.0001`**) |
| **+Recency vs. Proposed LTR** | `-0.28 pp` (`0.8124`) / `+0.0072` (`0.6318`) | `+2.92 pp` / `+0.0286` (**`p_h<0.0001`**) | `+3.92 pp` / `+0.0357` (**`p_h<0.0001`**) | `-0.75 pp` (`0.3114`) / `-0.0019` (`0.6954`) |
| **+Recency vs. Alkhazi [TF-IDF]** | `-1.66 pp` (`0.3798`) / `-0.0013` (`0.8888`) | `+0.00 pp` (`1.0000`) / `+0.0127` (**`p_h=0.0406`**) | `+1.28 pp` (`p_h=0.0640`) / `+0.0265` (**`<0.0001`**) | `-5.23 pp` / `-0.0359` (**`p_h<0.0001`**) |
| **+Recency vs. Alkhazi [Hybrid]** | `-2.48 pp` (`p_r=0.0451`, `p_h=0.1353`) / `-0.0127` (`0.2139`) | `-0.54 pp` (`0.7680`) / `-0.0038` (`0.3255`) | `-1.32 pp` (`p_r=0.0320`, `p_h=0.0640`) / `-0.0086` (**`0.0236`**) | `-5.10 pp` / `-0.0351` (**`p_h<0.0001`**) |

*(Every statistically significant `p_holm < 0.05` result in the first 4 rows also holds at `p_holm <= 0.0070` under both `L=10` and `L=20` temporal block-bootstrap!)*

---

## 5. Statistical Methodology & Multiple-Testing Sensitivity Audit

All statistical families (`statistical_validation.py`) explicitly separate `p_raw_two_tailed` from step-down **Holm-Bonferroni** `p_holm_two_tailed` (FWER `alpha = 0.05`), report exact McNemar's tests (raw and Holm) on single splits, and run **contiguous temporal block-bootstrap** (`L = 10` and `L = 20`, `10,000` resamples, `seed = 42`) to guard against serial autocorrelation across chronologically adjacent bugs.

**Key Sensitivity Takeaways:**
1. **Holm-Bonferroni Prevents Single-Split False Positives:** Across `N = 200` single splits, numerous raw `p_raw < 0.05` contrasts disappear under family-wise correction—for example, Thunderbird `C - A` Proposed LTR MRR (`-0.0345`, `p_raw = 0.0462` → `p_holm = 0.5544`), Core `C - A` Proposed LTR MRR (`-0.0336`, `p_raw = 0.0239` → `p_holm = 0.2868`), and Core `C - A` `+Recency` Top-1 (`-4.50 pp`, `p_raw = 0.0347` → `p_holm = 0.5205`). Never citing uncorrected `p_raw` as significant prevents overclaiming on `N = 200` splits.
2. **High-Power 5-Fold CV Effects Survive Both Holm & Block-Bootstrap:** On `N = 2,390–2,500` CV splits, every major cross-config (`C - A` and Core `C - B`) and within-config (`Proposed LTR` vs. Popularity/kNN/SVM/WSM) conclusion yields concordant significance across iid paired bootstrap (`p_holm`), `L = 10` block-bootstrap (`b10_h`), and `L = 20` block-bootstrap (`b20_h`).
3. **Borderline Divergences Explicitly Flagged:**
   - Thunderbird CV `C - B` for `+Recency` (`-3.03 pp / -0.0224 MRR`) is marginally non-significant under iid Holm (`p_holm = 0.0561 / 0.0590`) yet significant under temporal block-bootstrap (`b10_h = 0.0198 / 0.0260`, `b20_h = 0.0198 / 0.0300`), because negative shifts cluster tightly in specific temporal windows (Folds 3–4).
   - Firefox CV `C - A` `WSM-Uniform` Top-1 (`-1.29 pp`) is `p_holm = 0.0576` (iid) vs. `b10_h = 0.0392`, `b20_h = 0.0352`.
   - Firefox CV `C - B` `+Recency` (`+1.63 pp / +0.0115 MRR`) is `p_holm = 0.0968 / 0.0957` (iid) vs. `b20_h = 0.0330 / 0.0352`.

---

## 6. Complete Execution Environment & Provenance Manifest (Requirement #7)

- **Git Snapshot:** `470b001de7fe69026ad3a2802c4e87f4a51d3093` (`working_tree_dirty: false`, `dirty_file_count: 0`)
- **Runtime & Hardware:** `Windows 11 (AMD64)`, `Python 3.13.7`, CPU-only (`cuda_available: false`), `total_elapsed_seconds: 74,902.46 s`
- **Exact Package Versions:** `torch 2.13.0+cpu`, `transformers 4.57.6`, `sentence-transformers 2.7.0`, `huggingface-hub 0.36.2`, `xgboost 2.1.4`, `scikit-learn 1.8.0`, `numpy 2.5.2`, `scipy 1.17.1`, `pandas 3.0.3`
- **Pinned Offline Models:**
  - `sentence-transformers/all-MiniLM-L6-v2` @ `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (`encode_batch_size=32`, `local_files_only=true`)
  - `distilroberta-base` @ `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b` (`max_length=48`, `lr=5e-5`, `seed=42`, epochs `5/3/2/3`, batch sizes `64/64/64/32` for Eclipse/Firefox/Core/Thunderbird)
- **Model Configs JSON Digest:** `c7ab73572385aa0d93a229f9a5041bd29a473bdf9b43b36d0a542e496440a0c2`
- **Fresh Zero-Cache DistilRoBERTa Checkpoints (`reused_stale_checkpoints: false` across all 11 runs):**

| Dataset | Config | `n_train` (`excl`) | Classes | Epochs | Elapsed (s) | `weights_sha256` (first 16 hex) | `meta_sha256` (first 16 hex) |
|---|---|---:|---:|---:|---:|---|---|
| Thunderbird | A | 2,709 (0) | 326 | 3 | 837.48 | `4582463a65390d7f` | `44d0d7f07222d94b` |
| Thunderbird | B | 2,625 (84) | 317 | 3 | 768.28 | `56e5d002a8b05e25` | `42e9ce5353898c16` |
| Thunderbird | C | 2,622 (87) | 316 | 3 | 695.31 | `08e12c7bfe03e799` | `065ddd81a33e3f58` |
| Eclipse IDE | A | 9,362 (0) | 167 | 5 | 3,231.07 | `fe7ceed0274d5fb5` | `33fc381e2fde3c6a` |
| Eclipse IDE | B [Proxy] | 9,259 (103) | 157 | 5 | 3,391.72 | `bddb520c97d2e024` | `c59bc6f766227f43` |
| Mozilla Firefox | A | 9,389 (0) | 840 | 3 | 2,459.70 | `09caa498e9dc49de` | `1a9e1c5de1025c46` |
| Mozilla Firefox | B | 9,234 (155) | 837 | 3 | 2,465.84 | `fd2ced06a1b7afc1` | `58854c6f40d33b7a` |
| Mozilla Firefox | C | 9,221 (168) | 837 | 3 | 2,362.86 | `cb6173328292a50d` | `a8a9daec046c7937` |
| Mozilla Core | A | 50,640 (0) | 1,996 | 2 | 10,602.67 | `f39490d745a37d27` | `1c83be643915b1ac` |
| Mozilla Core | B | 50,400 (240) | 1,982 | 2 | 13,476.71 | `bedae7d5b89d6eae` | `6b8d32ccba448272` |
| Mozilla Core | C | 50,197 (443) | 1,973 | 2 | 9,196.97 | `b893a72f6a75e65d` | `e838e75e875c789f` |

- **Output JSON SHA-256 Digests:**
  - `assignment_history_audit.json` (`32,877` B): `a288e54c87c4892f45636d4ac37902e9f363b9fa9a1cd693ffccf933e565b47c`
  - `fix_time_reconstruction_audit.json` (`18,566` B): `3f2c7b9f595f5eeb0b288a2c8835e2c36f29f124ca33436b3f7ac729147f9bfd`
  - `c2_metadata_reconstruction_audit.json` (`25,627` B): `4d235e90d900d4beedc606ff0e4c8c1acb9ca9215aea4a673b7a708ea8c90e70`
  - `config_c_counterfactual_results.json` (`4,191,380` B): `06ef64364fb123c8c3539fa71dd8ff69e903b474349866aeb228e6151b823367`
  *(Note: `companion_audit_output_hashes` inside `config_c_counterfactual_results.json` is empty `{}` because `run_config_c_counterfactual.py` executed standalone without companion-hash CLI arguments; all four independent artifact digests are recorded verbatim above and verified against disk bytes.)*
- **All 16 Imported Source Dependencies, 4 CSV Datasets, `results/canonical_results.json`, and 8 Raw MSR 2013 JSON Digests** are recorded verbatim under `input_and_dependency_hashes` inside `config_c_counterfactual_results.json` with zero machine-specific file paths.

---

## 7. Final Scientific Recommendation: Should Config C Replace the Published Benchmark?

### Verdict: **NO to an Unconditional Blanket 4-Dataset Replacement; YES to Adopting Config C as the Primary Leakage-Free Benchmark for the Three Mozilla Repositories While Explicitly Separating Eclipse IDE as a Proxy-Only Evaluation**

A scientific benchmark replacement is justified only when the replacement is simultaneously **(a) more faithful to real-world triage**, **(b) complete across every reported dataset**, and **(c) independently reproducible**. Evaluating Config C against all three criteria yields a clear, evidence-backed decision:

#### Why Config C Substantially Improves Upon the Published `Config A` Benchmark on Mozilla
1. **Eliminates Four Proven Leakage Channels:** Config A's opening-time eligibility (`created_at < query_ts`) leaks unresolved pre-split resolutions, post-`FIXED` assignee reattributions (`217` ambiguous human→human + `1,020` placeholder→human), post-`FIXED` verification durations (`+159` to `+575 h` inflation), and post-triage `Summary`/`Component`/`Severity`/`Product` edits (`42.1%–50.2%` of training bugs, `25.0%–25.5%` of test bugs). Combined, these inflate 5-fold CV Stage-1 Recall@20 by **`+4.88` to `+7.72 pp`** and `Hybrid SPW + LTR` Top-1 by **`+2.48` to `+4.20 pp`** (MRR `+0.0284` to `+0.0543`, all `p_holm < 0.0001`).
2. **Bit-Exact Baseline Anchor & Complete Provenance:** Achieving `44/44` single-split Config A parity proves that every reported Config A → B → C delta isolates genuine temporal-leakage effects rather than software drift.
3. **Preserves Scientific Transparency on Relative Rankings:** Config C strengthens the paper's integrity by showing that `Hybrid SPW + LTR` still decisively beats classical baselines (Popularity, kNN, SVM, WSM) while transparently revealing that **(i)** SPW (`Cat. D`) does not provide a statistically significant standalone gain over 13-dim LTR in 5-fold CV (`|ΔTop-1| <= 0.28 pp`) and **(ii)** `Alkhazi et al. (2020) [Hybrid Pool]` remains the strongest single model across Mozilla Core, Firefox, and Eclipse (`+Recency` narrows the Firefox gap to statistical parity and beats `Alkhazi [TF-IDF Pool]` on Core/Firefox MRR).

#### Four Specific Remaining Gaps Blocking an Immediate Blanket 4-Dataset Replacement
1. **Eclipse IDE Cannot Run Config C Without Raw Bugzilla Logs (Primary Blocker):** The tracked Eclipse dataset (`data/eclipse/final dataset for work ecllipse.csv`) is a static CSV snapshot lacking raw `resolution`, `bug_status`, `assigned_to`, `component`, `product`, `severity`, and `short_desc` transition logs. Only `Config B (conservative_csv_changed_proxy)` can be evaluated honestly on Eclipse; replacing all four datasets under a single "Config C" label would either misrepresent Eclipse or drop 25% of the paper's benchmark suite.
2. **Final-Product Cohort-Selection Leakage Remains in Fixed Split Membership:** To enable exact paired comparisons against Config A, train/test membership was held fixed to the existing CSV cohorts—which were originally filtered by **final** `Product` (`scripts/parse_msr2013.py`), admitting `409` Firefox (`+3` test), `5,020` Core (`+12` test), and `92` Thunderbird (`+3` test) bugs that were initially filed under another Product (and excluding bugs initially filed in these products that later migrated out). A truly clean-slate benchmark should define cohort membership strictly by opening-time `Product`.
3. **Minor Test-Label Attribution & Neural CV Scope Limitations:** Two of `600` Mozilla test bugs (`Core #821283`, `Thunderbird #799504`) were still assigned to `nobody@mozilla.org` at `FIXED` and received their human label afterward; and CPU-only compute (`20.8 h` for 11 single-split DistilRoBERTa runs) precluded 5-fold CV DistilRoBERTa evaluation and multi-seed variance sweeps for the 3-epoch Firefox/Thunderbird sensitivity observed in Section 3.5.
4. **Public Reproducibility Depends on External MSR 2013 Raw JSONs:** Re-executing Config C end-to-end requires the external `~310 MB` MSR 2013 v02 Mozilla raw JSON archive (not committed to Git due to size/redistribution norms), whereas the public repository's self-contained regression suite (`test_config_c_temporal_validation.py`) verifies every temporal invariant deterministically on synthetic fixtures in GitHub Actions CI.

#### Recommended Action Plan for `Access-2026-58588`
- **Immediate Manuscript Revision (Recommended):** Do **not** silently overwrite `results/canonical_results.json` until the authors explicitly approve updating the manuscript tables/text. When updating the manuscript for final publication/rebuttal, **adopt Config C as the primary strict temporal evaluation for Mozilla Firefox, Mozilla Core, and Thunderbird**, retain **Config A** explicitly labeled as an *opening-time legacy baseline* quantifying temporal-leakage optimism, isolate **Eclipse IDE** clearly as a *conservative `Changed`-timestamp proxy track (`Config B`)* pending raw Eclipse Bugzilla logs, and align all claims regarding SPW (`Cat. D`), `+Recency`, DistilRoBERTa, and `Alkhazi et al. (2020)` strictly with the Holm-corrected and block-bootstrap-verified 5-fold CV tables in Section 4.
- **Full Four-Dataset Next-Generation Benchmark (If Desired Prior to Replacement):** Acquire raw Eclipse Bugzilla event-history logs, regenerate Mozilla cohorts filtered by opening-time `Product`, and execute GPU-accelerated multi-seed DistilRoBERTa across 5-fold CV before superseding the canonical benchmark.
