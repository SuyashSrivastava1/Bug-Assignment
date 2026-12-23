# Temporal Isolation Audit (Access-2026-58588)

**Audit Date:** 2026-12-23  
**Scope:** Independent audit of strict chronological isolation ($t(h) < t(B_{\mathrm{new}})$ and $\mathrm{closed\_at}(h) < t(B_{\mathrm{new}})$) across all four cleaned Bugzilla datasets, all candidate-retrieval paths, and all historical developer feature calculations.

---

## 1. Duplicate Opening Timestamp Scan Across Cleaned Datasets

Every cleaned repository was loaded via the canonical preprocessing pipeline (`src/evaluation/dataset_utils.py:load_canonical_split`, which sorts resolvable human-fixed bugs by `(created_at, str(bug_id))`) and scanned for duplicate `created_at` timestamps and split-boundary crossings (`val_start = N-400`, `test_start = N-200`, and all 5 expanding-window CV fold boundaries):

| Repository | Clean Bugs ($N$) | Duplicate `created_at` Groups | Ordered Equal-Time Pairs ($i < j$) | Same-Developer Pairs | Split / CV Boundary Crossings |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Eclipse IDE** | 9,562 | **0** | 0 | 0 | 0 |
| **Mozilla Firefox** | 9,589 | **0** | 0 | 0 | 0 |
| **Mozilla Core** | 50,840 | **7** | 12 | 0 | **0** |
| **Thunderbird** | 2,909 | **0** | 0 | 0 | 0 |

### Mozilla Core Duplicate Opening Timestamp Groups (Independently Reproduced)

| Opening Timestamp (UTC / Local IST) | Row Indices | Bug IDs | Resolver IDs | Same Dev? | Crosses Split/CV Boundary? |
| :--- | :--- | :--- | :--- | :---: | :---: |
| `1998-08-01 23:30:00Z` (`1998-08-02 05:00:00` IST) | `[13, 14, 15, 16]` | `574, 577, 588, 596` | `[14, 13, 15, 12]` | No | No |
| `1998-08-18 23:30:00Z` (`1998-08-19 05:00:00` IST) | `[23, 24]` | `5716, 678` | `[19, 20]` | No | No |
| `1998-08-19 23:30:00Z` (`1998-08-20 05:00:00` IST) | `[25, 26]` | `684, 686` | `[18, 14]` | No | No |
| `1999-03-16 09:10:38Z` (`1999-03-16 14:40:38` IST) | `[660, 661]` | `3854, 3855` | `[16, 70]` | No | No |
| `2008-03-19 11:43:12Z` (`2008-03-19 17:13:12` IST) | `[26745, 26746]` | `424018, 424019` | `[61, 368]` | No | No |
| `2010-01-29 07:15:40Z` (`2010-01-29 12:45:40` IST) | `[33561, 33562]` | `543100, 543101` | `[1237, 789]` | No | No |
| `2010-04-12 08:55:40Z` (`2010-04-12 14:25:40` IST) | `[34527, 34528]` | `558934, 558935` | `[1048, 1283]` | No | No |

---

## 2. Root-Cause Audit & Code Fixes Implemented

Previously, while fix-time lookup used `np.searchsorted(closed_ts, query_ts, side="left")`, training-time candidate retrieval (`sims[bug_idx:] = -1.0`) and several developer-history lookups (`_get_temporal_stats`, `_get_recency_features`, `_dev_comp_first_idx`, `AlkhaziLTRBaseline._extract_features_for_bug`) used row-index cutoffs (`bug_idx`) rather than strict timestamp cutoffs (`created_at < query_ts`).

**Fixes applied across all temporal code paths:**
1. **`src/models/assigner.py`**:
   - Added `self._hist_created_arr`, sorted per-developer `(created_at, idx)` pairs in `fit()` so `_dev_created_arr[dev_id]` is monotonically non-decreasing regardless of input bug-ID ordering, and replaced row-index component-first-occurrence lookups with timestamp-based `_dev_comp_first_ts` and `_dev_first_comp_ts_sorted`.
   - Updated `_get_temporal_stats()` and `_get_recency_features()` to cut strictly by `np.searchsorted(self._dev_created_arr[dev_id], query_ts, side="left")` whenever timestamps are present.
   - Updated `_get_candidate_features_with_embedding()` and `assign()` to mask `similarities[self._hist_created_arr >= query_ts] = -1.0`.
2. **`src/models/ltr_data_builder.py`**:
   - Replaced `sims[bug_idx:] = -1.0` with `sims[hist_created >= bug.created_at] = -1.0` (plus `sims[bug_idx] = -1.0`).
3. **`src/models/alkhazi_ltr.py`**:
   - Added timestamp-sorted per-developer arrays (`_dev_created_arr`, `_dev_comp_ts_arr`, `_dev_prod_ts_arr`), enforced `np.searchsorted(..., query_ts, side="left")` for experience, component/product counts, recency/activity, and fix time, and masked `sims[self._train_created_arr >= bug.created_at] = -1.0` in both `train()` and `rank_test_bugs()`.
4. **`scripts/run_all_experiments.py`**:
   - Added explicit evaluation-time timestamp masking `s[assigner._hist_created_arr >= bug.created_at] = -1.0` in `evaluate_pipeline()`.
5. **`test_model.py`**:
   - Added 10 regression tests exercising `BugAssigner`, `LTRDataBuilder`, and `AlkhaziLTRBaseline` under both equal-time bug-ID orderings (`73/73` unit & regression tests passed, `0` failed).

---

## 3. Before vs. After Practical Leakage Impact on Mozilla Core

Out of **12** possible ordered equal-time pairs across **9** later-indexed training queries (`qidx` = `14, 15, 16, 24, 26, 661, 26746, 33562, 34528`):

| Leakage Dimension | Hybrid SPW + LTR (`train_bugs`, $N=50{,}640$) | Alkhazi TF-IDF LTR (`train_bugs`, $N=50{,}640$) |
| :--- | :---: | :---: |
| Queries with $\ge 1$ equal-time earlier bug | 9 | 9 |
| Queries retrieving an equal-time bug in Top-20 (before fix) | **5** (`qidx` 14, 15, 16, 24, 26; 8 ordered pairs) | **5** (`qidx` 14, 15, 16, 24, 26; 8 ordered pairs) |
| Candidate pools changed by fix | **5** | **5** |
| LTR training queries actually retained (`actual_dev in pool`) | **1** (`qidx=26`, `bug_id=686`, `actual_dev=14`) | **1** (`qidx=26`, `bug_id=686`, `actual_dev=14`) |
| LTR training feature rows affected (out of 348,289 / 348,290) | **2** (+1 added row `dev=5`; 1 modified row `dev=18`) | **1** (pool & `dev=18` modified) |

### Exact Feature-Level Diff on Retained Query `qidx=26` (`bug_id=686`, `dev=18`, equal-time sibling `bug_id=684` at `qidx=25`)

| Feature | Before Fix (`bug_idx` cutoff) | After Fix (`created_at < query_ts`) |
| :--- | :---: | :---: |
| `num_past_bugs_fixed` / `experience` | `2.0` | `1.0` |
| `domain_skill` | `70.0` (included equal-time `Layout` bug) | `60.0` |
| `recent_activity_30d` / `recent_activity_90d` | `2.0` / `2.0` | `1.0` / `1.0` |
| `recency_days` | `0.0` | `10.0` |
| `fix_time` / `component_match` | `862.8167 h` / `False` | `862.8167 h` / `False` (unchanged) |
| Candidate pool size for `bug_id=686` | `17` | `18` (`dev=5` entered freed Top-20 slot) |

---

## 4. Metric Impact After Full From-Scratch Mozilla Core Rerun

All stale Core LTR and Alkhazi checkpoints were deleted and `python -u scripts/run_all_experiments.py --datasets core` was executed completely from scratch (`seed=42`, `40/40` internal consistency assertions passed). Adding 1 row (`348,289 -> 348,290`) and correcting `dev=18`'s features slightly perturbed XGBRanker tree splits on Mozilla Core:

| Mozilla Core Metric | Before Fix | After Strict-Timestamp Fix |
| :--- | :---: | :---: |
| Single-Split Test LTR (Top-1 / MRR) | `28.00% / 0.3630` | **`27.50% / 0.3606`** |
| Single-Split Test +Recency (Top-1 / MRR) | `34.00% / 0.4130` | **`34.50% / 0.4164`** |
| Single-Split Test Alkhazi [TF-IDF] (Top-1 / MRR) | `36.50% / 0.4162` | **`36.00% / 0.4152`** |
| Single-Split Test Alkhazi [Hybrid] (Top-1 / MRR) | `37.50% / 0.4400` | **`38.00% / 0.4418`** |
| 5-Fold CV Full LTR (Top-1 / MRR) | `21.76% / 0.3083` | **`21.28% / 0.3045`** |
| 5-Fold CV +Recency (Top-1 / MRR) | `25.72% / 0.3471` | **`25.20% / 0.3440`** |
| 5-Fold CV Ablation: Full LTR vs. w/o SPW (`p_holm`) | `0.3083 vs. 0.3042 (p_holm=0.0372)` | **`0.3045 vs. 0.3037 (p_holm=1.0000)`** |
| 5-Fold CV Ablation: Full LTR vs. PCA-6 (`p_holm`) | `0.3083 vs. 0.3032 (p_holm=0.0195)` | **`0.3045 vs. 0.3053 (p_holm=1.0000)`** |
| TreeSHAP SPW Max / Null Max (Ratio) | `0.01047 / 0.00155 (6.74×)` | **`0.01055 / 0.00224 (4.70×)`** |
| CPU Latency `K=20` LTR / DistilRoB / Alkhazi (Mean ms) | `238.56 / 62.69 / 41.62` | **`168.88 / 23.56 / 27.34`** |

**Substantive Scientific Finding:** Under strict timestamp isolation, SPW no longer shows a statistically significant 5-fold CV MRR gain over `w/o SPW`, `PCA-6`, or `RandProj-6` on Mozilla Core (`p_holm = 1.0000`). All tables, figures, manuscript prose (Abstract, Sections I, V-A–V-H, VI), Response to Reviewers, and `README.md` have been updated to report this honestly.
