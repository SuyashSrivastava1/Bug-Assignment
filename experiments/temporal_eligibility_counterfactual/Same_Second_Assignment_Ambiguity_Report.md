# Cross-Stream Same-Second Assignment / FIXED Ambiguity Audit Report (Access-2026-58588)

**Audit Scope:** Deliverable 1 (Same-second assignment/FIXED ambiguity inventory) & Deliverable 2 (Corrected order-invariant assignment-history parser, regression tests, and paired same-cohort sensitivity)  
**Clean Code Snapshot (`HEAD`):** `848afe888be87ace3455c4e3866c0add641f3b7d` (`working_tree_dirty: false`, `reused_stale_checkpoints: false`)  
**Machine-Readable Inventory:** `experiments/temporal_eligibility_counterfactual/same_second_assignment_fixed_inventory.json` (`sha256: 1ef37ab2f47e39b686ff5e64e151e4935530ac481afe0aaddc3fcce157c54162`)  
**Paired Sensitivity Results:** `experiments/temporal_eligibility_counterfactual/config_d_counterfactual_results.json` (Track 1)  
**Safeguard Status:** Strictly read-only toward `results/canonical_results.json`, official manuscript tables/figures/PDFs, and existing Config A/B/C modules and outputs.

---

## 1. Root Cause & Corrected Cross-Stream Assignment Parser

In the prior Config C implementation (`assignment_history_audit.py`), `classify_bug_assignment_history()` queried `eval_assigned_to_at(tl, t_last_fixed, inclusive=True)`. When an `assigned_to.json` event shared the **exact same Unix second** (`when == t_last_fixed`) as the final `FIXED` event in `resolution.json`, `inclusive=True` treated that developer as already established at `FIXED`. Because `assigned_to.json` and `resolution.json` are independent event streams logged at 1-second resolution, timestamp equality does **not** establish whether the developer was assigned before the bug was marked `FIXED` or assigned contemporaneously/afterward during triage closure.

The corrected parser `classify_bug_assignment_history_strict()` in `experiments/temporal_eligibility_counterfactual/config_d_assignment_audit.py` enforces four strict invariants:

1. **Zero `inclusive=True` Establishment Claims:** Pre-`FIXED` developer identity is evaluated strictly via `when < t_last_fixed` (`inclusive=False`).
2. **Cross-Stream Same-Timestamp Ambiguity (`4b_same_timestamp_assignment_fixed_ambiguous`):** Any bug with one or more `assigned_to.json` events at `t == t_last_fixed` is classified as **ambiguous** and excluded from training targets, batch classifier training pools, and historical developer features (never resolved via JSON array order or arbitrary tie-breakers).
3. **Order-Invariant Intra-Stream Conflict Detection (`5_conflicting_tie_at_or_after_fixed`):** Multiple distinct `assigned_to.json` values sharing the same timestamp are collapsed into `AMBIGUOUS_SENTINEL` regardless of array ordering; unresolved pre-`FIXED` conflicts or conflicts at `t >= t_last_fixed` are permanently excluded.
4. **Strict `< query_ts` Historical Replay + Earlier-`FIXED` Reopened Protection:** `StrictAssignedToSchedule` preserves strict `when < query_ts` eligibility for all unambiguous historical bugs and additionally blocks intermediate historical intervals `(t_fix_earlier, t_fix_next]` whenever a reopened bug had a same-second assignment tie at an earlier `FIXED` event (enabled in Config D).

---

## 2. Complete Same-Second Assignment / FIXED Inventory (Canonical Mozilla Splits)

Across the three canonical Mozilla splits (`62,738` training bugs and `600` Test-200 bugs), our corrected parser reproduces **exact 1,250** training bugs previously accepted as established by Config C (`198` Firefox, `932` Core, `120` Thunderbird), and additionally uncovers **47** training bugs (`1` Firefox, `46` Core) with an `assigned_to.json` event at `t_last_fixed` coupled with post-`FIXED` changes (total **`1,297` training bugs** with `any_assignment_at_last_fixed`), **`107` reopened training bugs** with a same-second tie at an earlier `FIXED` timestamp, and **`43` canonical Test-200 bugs** (`6` Firefox, `12` Core, `25` Thunderbird).

### Table 1: Exhaustive 7-Category Strict Assignment-History Taxonomy (Canonical Splits)

| Strict Assignment Category | Firefox Train (`N=9,389`) | Firefox Test (`N=200`) | Core Train (`N=50,640`) | Core Test (`N=200`) | Thunderbird Train (`N=2,709`) | Thunderbird Test (`N=200`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_strict_unambiguous_pre_fixed` (Valid) | 9,100 | 194 | 48,561 | 187 | 2,544 | 174 |
| `2_strict_pre_fixed_reverted_same_human` (Valid) | 8 | 0 | 37 | 0 | 1 | 0 |
| `3_post_fixed_placeholder_to_human` (Invalid pre-FIXED) | 69 | 0 | 900 | 1 (`#821283`) | 41 | 1 (`#799504`) |
| `4_post_fixed_human_to_other_human` (Ambiguous) | 13 | 0 | 163 | 0 | 3 | 0 |
| **`4b_same_timestamp_assignment_fixed_ambiguous` (Ambiguous)** | **199** | **6** | **978** | **12** | **120** | **25** |
| `5_conflicting_tie_at_or_after_fixed` (Ambiguous) | 0 | 0 | 0 | 0 | 0 | 0 |
| `6_missing_or_malformed_history` (Unclosed `#8184`) | 0 | 0 | 1 | 0 | 0 | 0 |
| **Strict Pre-FIXED Valid Human Total (%)** | **9,108 (97.01%)** | **194 (97.00%)** | **48,598 (95.97%)** | **187 (93.50%)** | **2,545 (93.95%)** | **174 (87.00%)** |
| *Previously accepted in Config C (`inclusive=True`)* | *198* | *6* | *932* | *12* | *120* | *25* |
| *Other same-second w/ post-FIXED changes* | *1* | *0* | *46* | *0* | *0* | *0* |
| *Reopened bugs w/ earlier-FIXED same-second tie* | *22* | *—* | *78* | *—* | *7* | *—* |

### Table 2: Sub-Type Breakdown of Same-Second Training Bugs & Developer Population Impact

| Diagnostic Sub-Type / Impact Metric | Mozilla Firefox | Mozilla Core | Thunderbird | Mozilla Total |
| :--- | ---: | ---: | ---: | ---: |
| Config C established: placeholder -> final human at `t_last_fixed` | 178 | 806 | 98 | 1,082 |
| Config C established: other human -> final human at `t_last_fixed` | 20 | 125 | 22 | 167 |
| Config C established: missing prior (`t_last_fixed == opening`) | 0 | 1 | 0 | 1 |
| **Subtotal previously accepted by Config C (`inclusive=True`)** | **198** | **932** | **120** | **1,250** |
| Other same-second: `t_last_fixed == opening` w/ post-`FIXED` changes | 0 | 33 | 0 | 33 |
| Other same-second: final human changed away at `t_last_fixed` then reverted | 0 | 10 | 0 | 10 |
| Other same-second: non-matching transition w/ post-`FIXED` changes | 1 | 3 | 0 | 4 |
| **Total `4b` same-second training bugs** | **199** | **978** | **120** | **1,297** |
| Multi-event / conflicting events at `t_last_fixed` in raw Mozilla data | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Unique training developers affected (any same-second bug) | 80 | 280 | 55 | 415 |
| Unique training developers before -> after excluding same-second bugs | 840 -> 825 | 1,996 -> 1,967 | 326 -> 311 | — |
| Training developers losing **all** training bugs upon exclusion | 15 | 29 | 15 | 59 |

Complete sorted bug ID lists for all `1,297` training bugs (`199` Firefox, `978` Core, `120` Thunderbird), all `43` canonical Test-200 bugs (`6` Firefox: `#810642, #812962, #814275, #822035, #822284, #823436`; `12` Core: `#819940, #821358, #821442, #821448, #821495, #821843, #822143, #822313, #823148, #823825, #823964, #824097`; `25` Thunderbird: `#759114..#813638`), and all `107` earlier-`FIXED` reopened bugs are archived in `same_second_assignment_fixed_inventory.json`.

### Eclipse IDE Raw MSR Coverage Check

Verification against the sibling MSR 2013 v02 Eclipse `reports.json` (`165,547` bugs, IDs `1..345,065`, `sha256: 3372f1656592211c...`) confirms that `data/eclipse/final dataset for work ecllipse.csv` spans Bug IDs `43..500,344`: **`8,551 / 9,362` training bugs** overlap, **`811` late training bugs** are missing, and **`0 / 200` held-out test bugs** exist in MSR 2013 v02. Eclipse IDE therefore cannot support event-history same-second or opening-Product reconstruction and remains strictly segregated as a `conservative_csv_changed_proxy_only` track.

---

## 3. Paired Same-Cohort Sensitivity Analysis: `Config C_no_samesec` vs. `Config C`

Holding the canonical final-Product splits and C-2 opening-time embeddings fixed, Track 1 first verified **14/14 bit-exact single-split** and **12/12 bit-exact 5-fold CV** reproduction parity of `Config C` against committed `config_c_counterfactual_results.json` across all three Mozilla repositories, then isolated exclusively removing the `1,297` same-second training bugs (`Config C_no_samesec`).

### Table 3: Training Groups, Candidate Pools, and Feature-Replay Impact (`Config C_no_samesec` vs. `Config C`)

| Pipeline Impact Metric | Thunderbird | Mozilla Firefox | Mozilla Core |
| :--- | ---: | ---: | ---: |
| LTR training groups (`Config C` -> `C_no_samesec`) | 1,303 -> 1,246 (-62 / +5) | 4,012 -> 3,921 (-104 / +13) | 21,347 -> 20,924 (-458 / +35) |
| LTR training unique devs (`Config C` -> `C_no_samesec`) | 291 -> 280 | 752 -> 739 | 1,778 -> 1,757 |
| LTR shared candidate rows with any feature change (%) | 27.93% | 16.75% | 20.73% |
| — `experience` / `fix_time` / `knn_affinity` changed (%) | 27.93% / 27.93% / 27.92% | 16.75% / 16.75% / 16.75% | 20.73% / 20.73% / 20.73% |
| — `recent_activity_90d` / `recency_days` changed (%) | 4.83% / 2.72% | 3.65% / 0.93% | 4.73% / 1.22% |
| Alkhazi training groups (`Config C` -> `C_no_samesec`) | 1,240 -> 1,182 | 3,636 -> 3,562 | 18,312 -> 17,955 |
| Test-200 queries with changed Top-20 bug slots / dev pool | 131 / 104 | 96 / 90 | 86 / 71 |
| Test-200 shared candidate rows with feature change (%) | 51.00% | 41.53% | 57.65% |
| Single-Split Stage-1 Recall@20 (`Config C` -> `C_no_samesec`) | 59.50% -> 59.00% (-0.50 pp) | 60.00% -> 58.00% (-2.00 pp) | 51.50% -> 51.50% (+0.00 pp) |
| 5-Fold CV Stage-1 Recall@20 (`Config C` -> `C_no_samesec`) | 45.65% -> 45.24% (-0.41 pp) | 38.71% -> 38.33% (-0.38 pp) | 42.40% -> 42.36% (-0.04 pp) |

### Table 4: Paired 5-Fold CV Ranking Impact (`Config C_no_samesec - Config C`, Pre-Registered 11-Model Core Family)

| Repository (Pooled `N`) | Model | Config C (Top-1 / MRR) | `C_no_samesec` (Top-1 / MRR) | ΔTop-1 (pp) | Top-1 `p_raw` / `p_holm` | ΔMRR | MRR `p_raw` / `p_holm` | Block `L=10` / `L=20` `p_holm` (MRR) | Holm Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Thunderbird** (`N=725`) | Hybrid SPW + LTR (Proposed) | 21.65% / 0.2952 | 21.65% / 0.2939 | +0.00 | 1.0000 / 1.0000 | -0.0013 | 0.8197 / 1.0000 | 1.0000 / 1.0000 | NOT significant |
| | Hybrid SPW + LTR + Recency | 21.38% / 0.3024 | 22.48% / 0.3073 | +1.10 | 0.2107 / 1.0000 | +0.0049 | 0.3542 / 1.0000 | 1.0000 / 1.0000 | NOT significant |
| | Alkhazi (2020) [Hybrid Pool] | 23.86% / 0.3151 | 23.17% / 0.3092 | -0.69 | 0.3538 / 1.0000 | -0.0059 | 0.2203 / 1.0000 | 0.8220 / 0.7230 | NOT significant |
| | SVM (Candidate Space) | 16.42% / 0.2320 | 15.31% / 0.2245 | -1.11 | 0.0158 / 0.1738 | -0.0075 | 0.0160 / 0.1760 | 0.0836 / 0.0836 | NOT significant |
| | kNN Majority Voting | 17.52% / 0.2504 | 16.83% / 0.2450 | -0.69 | 0.0942 / 0.8478 | -0.0054 | 0.0296 / 0.2664 | 0.1300 / 0.0836 | NOT significant |
| **Firefox** (`N=2,395`) | Hybrid SPW + LTR (Proposed) | 14.95% / 0.2230 | 14.99% / 0.2215 | +0.04 | 0.8859 / 1.0000 | -0.0015 | 0.4147 / 1.0000 | 1.0000 / 1.0000 | NOT significant |
| | Hybrid SPW + LTR + Recency | 17.87% / 0.2516 | 17.50% / 0.2465 | -0.37 | 0.2619 / 1.0000 | -0.0051 | 0.0079 / 0.0790 | 0.1560 / 0.2700 | NOT significant |
| | Alkhazi (2020) [Hybrid Pool] | 18.41% / 0.2554 | 17.95% / 0.2518 | -0.46 | 0.1615 / 1.0000 | -0.0036 | 0.0613 / 0.4904 | 0.5600 / 0.6208 | NOT significant |
| | Alkhazi (2020) [TF-IDF Pool] | 17.87% / 0.2389 | 17.29% / 0.2343 | -0.58 | 0.0632 / 0.6952 | -0.0046 | 0.0185 / 0.1665 | 0.2196 / 0.4536 | NOT significant |
| | Most-Frequent-Developer | 5.59% / 0.1083 | 5.59% / 0.1076 | +0.00 | 1.0000 / 1.0000 | -0.0007 | <0.0001 / <0.0001 | <0.0001 / <0.0001 | Significant (MRR only) |
| **Core** (`N=2,500`) | Hybrid SPW + LTR (Proposed) | 17.08% / 0.2501 | 17.16% / 0.2506 | +0.08 | 0.7834 / 1.0000 | +0.0005 | 0.7710 / 1.0000 | 1.0000 / 1.0000 | NOT significant |
| | Hybrid SPW + LTR + Recency | 21.00% / 0.2859 | 21.04% / 0.2858 | +0.04 | 0.9000 / 1.0000 | -0.0001 | 0.9785 / 1.0000 | 1.0000 / 1.0000 | NOT significant |
| | Alkhazi (2020) [Hybrid Pool] | 22.32% / 0.2944 | 22.72% / 0.2970 | +0.40 | 0.1585 / 1.0000 | +0.0026 | 0.1352 / 0.9464 | 0.9086 / 1.0000 | NOT significant |
| | Alkhazi (2020) [TF-IDF Pool] | 19.72% / 0.2594 | 20.28% / 0.2638 | +0.56 | 0.0451 / 0.4510 | +0.0044 | 0.0129 / 0.1290 | 0.1060 / 0.1300 | NOT significant |
| | Most-Frequent-Developer | 5.28% / 0.0866 | 5.28% / 0.0863 | +0.00 | 1.0000 / 1.0000 | -0.0003 | <0.0001 / <0.0001 | <0.0001 / <0.0001 | Significant (MRR only) |

On single-split (`N=200`), all 12 learned non-Transformer models likewise exhibit **zero Holm-significant** Top-1 or MRR shifts across all three repositories (`Proposed LTR`: Thunderbird `+0.50 pp / +0.0059`, `p_holm=1.0000`; Firefox `-2.50 pp / -0.0171`, `p_raw=0.0366 / p_holm=0.4758` NS; Core `+0.00 pp / +0.0024`, `p_holm=1.0000`). On Thunderbird paired single-split DistilRoBERTa (dedicated 2-model neural family), removing the 120 same-second training bugs reduced MRR modestly (`Full: 17.00%/0.2848 -> 15.50%/0.2601`, `p_holm=0.0006`; `Cand: 17.50%/0.2935 -> 16.00%/0.2758`, `p_holm=0.0036`; Top-1 `p_holm=0.2738` NS).

---

## 4. Regression Test Verification

All synthetic edge cases required for cross-stream assignment/FIXED parsing are automated in `experiments/temporal_eligibility_counterfactual/test_config_d_temporal_validation.py` (Tests 1–2) and run in GitHub Actions CI:
- Assignment strictly before `FIXED` (`1_strict_unambiguous_pre_fixed`),
- Assignment strictly after `FIXED` (`3_post_fixed_placeholder_to_human` and `4_post_fixed_human_to_other_human`),
- Exact same-timestamp assignment and `FIXED` (`when == t_last_fixed` from placeholder, other human, opening, and revert-away transitions),
- Multiple identical assignment events sharing `t_last_fixed`,
- Conflicting equal-timestamp assignment events verified under reversed JSON array orders (100% order-invariant),
- Earlier-`FIXED` same-second reopened segment blocking and strict `< query_ts` cross-bug boundary enforcement.
