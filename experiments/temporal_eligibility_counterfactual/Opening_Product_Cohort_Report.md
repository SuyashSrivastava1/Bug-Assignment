# Opening-Time Product Cohort Reconstruction Report (Access-2026-58588)

**Audit Scope:** Deliverable 3 — Clean-slate cohort reconstruction using opening-time `Product` (`when == reports.opening`) instead of final CSV `Product`  
**Clean Code Snapshot (`HEAD`):** `848afe888be87ace3455c4e3866c0add641f3b7d` (`working_tree_dirty: false`)  
**Machine-Readable Audit:** `experiments/temporal_eligibility_counterfactual/opening_product_cohort_audit.json` (`sha256: 54a645ca7f5b3b16321b8bcbe8f522f1cc12a5f8c7f757284fccceaa79563efa`)  
**Builder Implementation:** `experiments/temporal_eligibility_counterfactual/config_d_cohort_builder.py`

---

## 1. Motivation & Clean-Slate Cohort Selection Rules

In the canonical pipeline (`scripts/parse_msr2013.py`), Mozilla repositories were partitioned by each bug's **final** `product.json` entry and filtered on **final** `short_desc.json`. Our C-2 audit showed that `412` Firefox bugs (`409` train + `3` test), `5,032` Core bugs (`5,020` train + `12` test), and `95` Thunderbird bugs (`92` train + `3` test) were originally opened under a *different* Bugzilla Product before migrating post-opening. While Config C held split membership constant for strictly paired comparisons against Config A/B, eliminating final-Product cohort-selection bias requires rebuilding each repository cohort from scratch.

`config_d_cohort_builder.py` scans all bugs in raw MSR 2013 Mozilla `reports.json` with zero reliance on existing CSV splits and builds two explicitly distinguished cohorts per repository:

1. **Full Opening-Time Product Cohort (`opening_product_full`):**
   - Unambiguous opening-time `Product == P` (`when == reports.opening` in `product.json`; `0` ambiguous opening-Product ties exist in the entire raw archive).
   - Valid, conflict-free joint `resolution.json` + `bug_status.json` history ending in `FIXED` + closed (`RESOLVED`/`VERIFIED`/`CLOSED`), cleanly excluding unclosed final-status anomalies such as Core `#8184`.
   - Unambiguous non-placeholder final human `assigned_to.json` entry.
   - Valid non-empty **opening-time** `Summary` (`when == reports.opening` in `short_desc.json`), eliminating post-opening summary cohort-selection bias. This excludes `48` 1998 Bugzilla 1.x Core bugs with literal empty opening summary `""`, while **rescuing** `1` Firefox bug (`#248215`) and `7` Core bugs (`#97620`, `#216714`, `#252836`, `#268482`, `#492675`, `#580077`, plus 1 additional tie) whose opening summary was valid but whose final summary was later cleared or tied.
2. **Config D Strictly-Valid Pre-FIXED Opening-Product Cohort (`config_d_strict_cohort`):**
   - Restricts `opening_product_full` strictly to bugs passing `is_strict_pre_fixed_resolver_valid == True` (Categories `1_strict_unambiguous_pre_fixed` and `2_strict_pre_fixed_reverted_same_human`): an unambiguous human developer established strictly `< t_last_fixed`, zero cross-stream same-second `assigned_to == t_last_fixed` ties, zero post-`FIXED` placeholder-to-human attribution, and zero post-`FIXED` human-to-other-human attribution.
   - Sorted chronologically by `(opening_ts, str(bug_id))` and split using the exact documented policy (`test_size = 200`, `val_size = 200`, 5-fold expanding-window CV `fold_size = N // 5`, `test_per_fold = min(500, max(100, fold_size // 4))`), without forcing old train/test membership to remain fixed.

---

## 2. Bugs Entering and Leaving Each Repository Cohort

### Table 1: Full Opening-Product Cohort vs. Canonical Final-Product CSV Cohort

| Cohort Accounting Metric | Mozilla Firefox | Mozilla Core | Thunderbird |
| :--- | ---: | ---: | ---: |
| Canonical Final-Product CSV Cohort (`N`) | 9,589 | 50,840 | 2,909 |
| **Full Opening-Product Cohort (`N`)** | **12,653** | **45,924** | **2,960** |
| Net Bug Count Change (`ΔN`) | **+3,064 (+31.95%)** | **-4,916 (-9.67%)** | **+51 (+1.75%)** |
| Retained Bugs (in both cohorts) | 9,177 | 45,759 | 2,814 |
| **Entering Bugs** (opened in `P`, absent from final-`P` CSV) | **3,476** | **165** | **146** |
| — Top destination final Products of entering bugs | Core (3,378), Browser (94), Bugzilla (3), Firefox rescued empty-final-desc (1) | Firefox (147), Thunderbird (10), Core rescued empty-final-desc (7), Bugzilla (1) | Core (134), Browser (7), Firefox (5) |
| **Leaving Bugs** (in final-`P` CSV, excluded from opening-`P`) | **412** | **5,081** | **95** |
| — Migrated from another opening Product | 412 | 5,032 | 95 |
| — Excluded: empty opening summary `""` | 0 | 48 | 0 |
| — Excluded: unclosed final status (`#8184`) | 0 | 1 | 0 |
| — Top origin opening Products of leaving bugs | Core (147), Mozilla Labs (99), Toolkit (35), Web Apps (31), Browser (26) | Firefox (3,378), PSM (281), Browser (259), Mozilla App Suite (211), Fennec (147), Thunderbird (134) | MailNews (24), Browser (13), Core (10), Mozilla Localizations (10), MailNews Core (8) |

The dominant cross-product migration in Mozilla Bugzilla is **Firefox -> Core** (`3,378` bugs originally reported against Firefox that were subsequently triaged down into Core). Under final-Product selection, these `3,378` bugs were retroactively stripped out of Firefox and injected into Core; opening-time selection restores them to Firefox, where a live triager actually receives them at bug submission time.

### Table 2: Config D Strictly-Valid Pre-FIXED Cohort vs. Canonical Final-Product Cohort

In the chronological last 200 bugs of `opening_product_full`, `8` Firefox bugs (`4b` same-second), `13` Core bugs (`12` `4b` + `1` `3_post_fixed_placeholder`), and `26` Thunderbird bugs (`25` `4b` + `1` `3_post_fixed_placeholder`) lacked strictly valid pre-`FIXED` human attribution. Filtering to `config_d_strict_cohort` guarantees **100.0% (200/200)** strictly valid pre-`FIXED` test labels and **100.0%** strictly valid 5-fold CV labels.

| Config D Transition Metric | Mozilla Firefox | Mozilla Core | Thunderbird |
| :--- | ---: | ---: | ---: |
| **Config D Strict Cohort (`N_all`)** | **12,273** (`12,073` train / `200` test) | **44,046** (`43,846` train / `200` test) | **2,773** (`2,573` train / `200` test) |
| Net Change vs. Canonical Final-Product (`ΔN`) | +2,684 | -6,794 | -136 |
| Retained / Entering / Leaving Bugs | 8,913 / 3,360 / 676 | 43,887 / 159 / 6,953 | 2,629 / 144 / 280 |
| New Test-200 Overlap w/ Canonical Test-200 | 163 / 200 (37 new, 37 dropped) | 175 / 200 (25 new, 25 dropped) | 171 / 200 (29 new, 29 dropped) |
| New Train Overlap w/ Canonical Train | 8,722 | 43,687 | 2,438 |
| Train Unique Developers (Canonical -> Config D) | 840 -> 1,039 (+230 entering, -31 leaving) | 1,996 -> 1,803 (+11 entering, -204 leaving) | 326 -> 331 (+33 entering, -28 leaving) |
| Config D Split Hashes (`all` / `train` / `test`) | `d1f0af859fca` / `78ce9d2b08be` / `afcfa53f7089` | `e02a91d8d481` / `ea613f07c413` / `b98ab4152830` | `111a7d1ff4ea` / `401e58d8fc4b` / `841d81975449` |

---

## 3. Developer Populations, Class Distributions & CV Split Layouts

### Table 3: Structural Distribution Shift (Canonical Final-Product vs. Config D Opening-Product)

| Structural Property | Firefox (Canon -> Config D) | Core (Canon -> Config D) | Thunderbird (Canon -> Config D) |
| :--- | :---: | :---: | :---: |
| Total Bugs (`N_all`) | 9,589 -> **12,273** | 50,840 -> **44,046** | 2,909 -> **2,773** |
| Unique Developers (All / Train / Test) | 847/840/48 -> **1,047/1,039/63** | 2,000/1,996/88 -> **1,808/1,803/90** | 339/326/42 -> **346/331/41** |
| Opening Components | 47 -> **64** | 176 -> **295** | 21 -> **23** |
| Singleton Developers (%) | 355 (41.91%) -> **432 (41.26%)** | 706 (35.30%) -> **616 (34.07%)** | 162 (47.79%) -> **169 (48.84%)** |
| Top-1 Developer Share (%) | 5.36% -> **3.91%** | 4.29% -> **3.95%** | 13.65% -> **14.28%** |
| Top-10 Developer Share (%) | 27.54% -> **21.39%** | 16.35% -> **16.07%** | 53.11% -> **52.61%** |
| Test Bugs w/ Resolver Seen in Train | 193/200 (96.5%) -> **192/200 (96.0%)** | 194/200 (97.0%) -> **193/200 (96.5%)** | 181/200 (90.5%) -> **178/200 (89.0%)** |
| 5-Fold CV (`fold_size` / `test_per_fold` / `pooled N`) | 1,917/479/2,395 -> **2,454/500/2,500** | 10,168/500/2,500 -> **8,809/500/2,500** | 581/145/725 -> **554/138/690** |

**Key Structural Takeaway:** Restoring opening-time Product selection makes **Firefox substantially harder and more realistic** (`+23.6%` more unique developers, `63` vs. `48` active test developers, Top-10 concentration dropping `-6.15 pp` from `27.54%` to `21.39%`, and `+3,378` cross-boundary bugs later resolved by Core specialists), while **Core** becomes cleaner (`-6,794` bugs, `-193` train devs, yet `295` true opening-time components vs. `176` consolidated final components).

---

## 4. Explicit Separation of Paired vs. Clean-Slate Comparisons

Because Config D modifies cohort membership (`37` new Firefox, `25` new Core, and `29` new Thunderbird bugs in Test-200, plus shifted 5-fold CV fold boundaries), **Config D is NOT paired bug-for-bug with Config C or Config A**. Accordingly:
- **Paired Same-Cohort Comparisons** are confined strictly to (a) Track 1 (`Config C_no_samesec - Config C` on canonical final-Product splits), (b) Track 2 (Policies A/B/C on canonical Test-200), and (c) Track 3's internal `Config D - Opening-Time Ref` and within-Config D model comparisons on the exact same clean-slate cohort.
- **Cross-Cohort Comparisons** (Config D vs. historical Config C) are explicitly tagged `clean_slate_opening_product_cohort_unpaired_vs_final_product_config_c` and interpreted descriptively rather than via paired hypothesis tests.

**Archive-Scope Caveat:** Because raw MSR 2013 v02 Mozilla only archived selected Bugzilla products (`Core`, `Firefox`, `Thunderbird`, `Bugzilla`, `Browser`, `Firebird`, `Phoenix`, `NGLayout`, `Mozilla`), bugs originally opened under `Firefox`/`Core`/`Thunderbird` that migrated to unscraped products (e.g., `Toolkit` or `SeaMonkey` final products) remain outside the source archive. Eclipse IDE remains excluded from opening-Product reconstruction because `0/200` Eclipse test bugs exist in MSR 2013 v02 Eclipse.
