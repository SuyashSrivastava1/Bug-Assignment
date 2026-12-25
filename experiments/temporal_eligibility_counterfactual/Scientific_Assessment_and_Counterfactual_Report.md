# Counterfactual Temporal-Eligibility Validation & Scientific Assessment Report (Access-2026-58588)

**Manuscript:** *Hybrid Semantic Prototype Weighting and Learning-to-Rank for Automated Bug Assignment* (IEEE Access, Manuscript ID: `Access-2026-58588`)  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Audited Baseline HEAD:** `9f1060dc820502fd43cbe42612b6cb91c66d8ca8`  
**Primary Machine-Readable Evidence:**
- Phase 1 Independent Reproduction: `experiments/temporal_eligibility_counterfactual/phase1_independent_reproduction.json` (`SHA-256: 28785083287f5b14c99b20cd7ebde7f8717877e0aff656b6416a2f35bb181bd5`)
- Phase 2/3 Full Counterfactual Results: `experiments/temporal_eligibility_counterfactual/counterfactual_results.json` (`SHA-256: a2b3a693aa4dee011dc6df9060a4f12c86d77a1a3f6d14ab30e9c0c84b93bbd0`)
- Phase 1 Companion Report: `experiments/temporal_eligibility_counterfactual/Independent_Discrepancy_Reproduction_Report.md` (`144 / 144` exact assertions passed against verifier `v2.3.0`)

**Safeguard Compliance:** `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `final_revised_submission/*`, `data/*`, `src/*`, `scripts/*`, and `models/*` were **NOT modified** during this validation. Zero stale LTR or Transformer checkpoints were reused (`reused_stale_checkpoints: false`, `seed = 42`, total fresh CPU runtime `6,413.56 s`).

---

## Executive Summary

Enforcing **strict completion-time temporal isolation** (`Config B`: `created_at < query_ts` AND `latest_resolution(when < query_ts) == FIXED` AND `latest_bug_status(when < query_ts) in {RESOLVED, VERIFIED, CLOSED}` on Mozilla Firefox, Mozilla Core, and Thunderbird via exact MSR 2013 joint event-history replay; clearly labelled `conservative_csv_changed_proxy` `created_at < query_ts AND closed_at < query_ts` on Eclipse IDE) **materially degrades absolute accuracy across all four datasets and alters key relative model rankings** compared to the published opening-time-only baseline (`Config A`: `created_at < query_ts`, with `closed_at < query_ts` applied only to `fix_time`):

1. **Large, Uniform Stage-1 Recall@20 Contraction (5-Fold CV, `N = 8,010` pooled queries):** Stage-1 Recall@20 drops by **`-4.76` to `-5.39 pp`** on every repository (`Eclipse: -5.39 pp`, `Thunderbird: -5.38 pp`, `Firefox: -5.22 pp`, `Core: -4.76 pp`), directly lowering the upper bound reachable by every Stage-2 reranker.
2. **Highly Significant End-to-End Drops for the Proposed Model (`Hybrid SPW + LTR`):** Across 5-fold expanding-window temporal CV, `Hybrid SPW + LTR` drops by **`-1.68` to `-4.90 pp` Top-1** (`p <= 0.0009` on 3/4 repositories; `p = 0.0935` on Thunderbird) and **`-0.0282` to `-0.0533` MRR (`p <= 0.0003` on all 4 repositories)**. On the held-out `N = 200` test splits, it drops on all 4 repositories (`-0.50` to `-4.50 pp` Top-1; significantly on MRR for Eclipse `p = 0.0258`, Firefox `p = 0.0178`, and Thunderbird `p = 0.0048`).
3. **Severe Collapse of Batch Supervised Classifiers at the Split Boundary:** Although only `0.47%`–`3.10%` of training bugs overall remain unclosed at `T_split`, **`18.0%`–`45.0%` of the final 200 pre-split training bugs** and **`32.0%`–`92.0%` of the final 50 pre-split training bugs** were not yet closed at `T_split`. Removing these future-resolved labels causes **Thunderbird fresh zero-cache DistilRoBERTa** to drop **`-10.00 pp` Top-1** (`24.00% -> 14.00%` Full-Pool, `dMRR = -0.1162`, `p < 0.0001`; `27.50% -> 17.50%` Cand-Space, `dMRR = -0.0909`, `p < 0.0001`) and **Mozilla Firefox SVM (Candidate Space)** to drop **`-7.50 pp` Top-1** on the single split (`23.50% -> 16.00%`, `p = 0.0001`).
4. **Reversal of Relative Performance vs. Published LTR Baseline (`Alkhazi et al., 2020`):** Under Config A, Thunderbird was the sole dataset where `Hybrid SPW + LTR (Proposed)` nominally led `Alkhazi [Hybrid Pool]` on the single split (`37.00%` vs `32.00%`) and tied on 5-fold CV (`24.14%` vs `24.69%`, `p_holm = 0.7010`). Under strict Config B, **this reverses**: `Alkhazi [Hybrid Pool]` beats `Hybrid SPW + LTR` on Thunderbird single-split (`36.00%` vs `32.50%`) and **now significantly outperforms `Hybrid SPW + LTR` on 5-fold CV across ALL FOUR repositories (`p_holm <= 0.0175` Top-1 and `p_holm <= 0.0024` MRR on 4/4 datasets)**. Meanwhile, `Hybrid SPW + LTR` retains highly significant advantages over `Most-Frequent-Developer`, `WSM-Uniform`, `WSM-SPW`, `kNN`, `SVM`, `TF-IDF/SBERT Top-5 Profile`, and `DistilRoBERTa`, and SPW ablation (`Full LTR` vs `LTR w/o SPW`) remains statistically null on 4/4 datasets.
5. **Mozilla Core Bug `#8184` Is Non-Material:** Isolating Bug `#8184`'s unclosed `1999-08-19 NEW` status entry changes `0 / 200` Core test candidate developer pools (`0.00%` test feature changes; `0.37%` shared LTR training rows) and produces **zero statistically significant Top-1 or practical MRR changes across all 13 Core models** (`Hybrid SPW + LTR`: `27.00% / 0.3573` vs `28.00% / 0.3614`, `p = 0.4350` Top-1 / `p = 0.4375` MRR).
6. **Final Recommendation:** **Do NOT retain the current opening-time evaluation as the primary benchmark.** Replace the official Mozilla experiments with strict completion-time isolation (joint `resolution.json` + `bug_status.json` replay) alongside remediation/disclosure of `C-2` post-triage field mutations, clearly separate Eclipse as a conservative CSV `Changed` proxy (unless raw Eclipse event logs are obtained), and revise all manuscript temporal-isolation claims and relative-performance conclusions accordingly.

---

## 1. Provenance, SHA-256 Digests & Experimental Scope

All counterfactual code and evidence live exclusively under `experiments/temporal_eligibility_counterfactual/` and were executed from clean repository state `9f1060dc820502fd43cbe42612b6cb91c66d8ca8` with `seed = 42`, offline pinned `all-MiniLM-L6-v2` (encoded fresh in-memory with zero disk writes to `models/`), and zero stale checkpoints.

### 1.1 Source, Dataset, Raw MSR & Output SHA-256 Registry

| Artifact Category | Tracked / Redacted Path | Size (Bytes) | Exact SHA-256 |
| :--- | :--- | ---: | :--- |
| Phase 1 Script | `experiments/temporal_eligibility_counterfactual/independent_discrepancy_reproduction.py` | 39,839 | `7b4df14b9426343cd48a1f15690d1a826e736f16a1183d1cd5f0dc1a2e53f6ca` |
| Eligibility Module | `experiments/temporal_eligibility_counterfactual/temporal_eligibility.py` | 15,268 | `7639609399968fd74c36046118b550abc33fdfdc227223f41bed49005efef3fb` |
| Counterfactual Runner | `experiments/temporal_eligibility_counterfactual/run_counterfactual_experiments.py` | 70,672 | `3728c6599857e35272cafbccf0c8764ae8325ef2578e9f5147a5cfa7e793c710` |
| Untouched Canonical Reference | `results/canonical_results.json` | 825,838 | `b9c6caac80751a857f272adbaf89a14e9e117a3c2cc6189a13704ae2072cc4f1` |
| Dataset — Eclipse IDE | `data/eclipse/final dataset for work ecllipse.csv` | 3,331,086 | `dc1d7ad8fe1556b94669aa73b5ce844f5bbfb344c07c20a363975af70af26b37` |
| Dataset — Mozilla Firefox | `data/mozilla_firefox/mozilla_firefox.csv` | 3,190,571 | `f35a5286b60cd054ddd6d17cfb7268d442d9113fa1a371b0e33d07d616bd0272` |
| Dataset — Mozilla Core | `data/mozilla_core/mozilla_core.csv` | 16,899,753 | `d1361e2af69e4c260d44551e7a00d200a2701e0cf9299c3bd75bc117c53ea2fe` |
| Dataset — Thunderbird | `data/thunderbird/thunderbird.csv` | 1,127,411 | `04a31b122021c21323619f6c5063a23eac1b1a6bba4f871decf410710aa7d432` |
| Raw MSR (Local, Uncommitted) | `external_local_msr2013_archive (path redacted)/resolution.json` | 40,768,511 | `70e6aa5678e0973ef65e71ffc4e27e077c1cb4c1d9050c151fbbe236027b6ca0` |
| Raw MSR (Local, Uncommitted) | `external_local_msr2013_archive (path redacted)/bug_status.json` | 54,999,263 | `0cd856ac8657399613479c62239d1815a8edefcd78ef0f6db9d0a62d5657f0c6` |
| Raw MSR (Local, Uncommitted) | `external_local_msr2013_archive (path redacted)/reports.json` | 42,232,157 | `4de16a5a73597307eaa45cae8807008848f9a98880b74e41aa0c9cdb6ef7b158` |
| Raw MSR (Local, Uncommitted) | `external_local_msr2013_archive (path redacted)/assigned_to.json` | 35,294,414 | `9564fae898263704ee53973a6ff76a801afef224243ccc0a60f637ee92127ac2` |
| Phase 1 Output JSON | `experiments/temporal_eligibility_counterfactual/phase1_independent_reproduction.json` | 18,863 | `28785083287f5b14c99b20cd7ebde7f8717877e0aff656b6416a2f35bb181bd5` |
| Phase 3 Output JSON | `experiments/temporal_eligibility_counterfactual/counterfactual_results.json` | 771,382 | `a2b3a693aa4dee011dc6df9060a4f12c86d77a1a3f6d14ab30e9c0c84b93bbd0` |

### 1.2 Fresh Single-Split Trained Model Checkpoint Hashes (Zero Reuse)

Every XGBRanker (`19-dim`, `22-dim +Recency`, `13-dim w/o SPW`, `Alkhazi 15-dim`) and Thunderbird DistilRoBERTa checkpoint was trained from scratch in isolated temporary memory/directories and fingerprinted via SHA-256 (first 16 hex shown; full 64-hex digests recorded in `counterfactual_results.json`):

| Dataset | Config | `Hybrid SPW+LTR (19d)` | `LTR + Recency (22d)` | `LTR w/o SPW (13d)` | `Alkhazi LTR (15d)` | Fresh DistilRoBERTa Weights / Meta |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Eclipse IDE | A (Open) | `8d9c406b00d7229d` | `e838b26d5292af34` | `39bd2a2e970a1042` | `7f655fe4feb0d3c9` | *(not trained — CPU budget)* |
| Eclipse IDE | B (Proxy) | `56623a7dd588438f` | `3fdda3bf88bbadfb` | `7659a9f0c00c3b1c` | `ca2a7413224f62fd` | *(not trained — CPU budget)* |
| Mozilla Firefox | A (Open) | `24fca39f06318960` | `20cf0956a8efbc52` | `1a1fc4623e219dd3` | `e264375644e1e04b` | *(not trained — CPU budget)* |
| Mozilla Firefox | B (Strict) | `52096d11f6ab7264` | `19fdb0d0ca883269` | `71e79a9c93c13eb3` | `1141a2d354b779ed` | *(not trained — CPU budget)* |
| Mozilla Core | A (Open) | `d1c9debef3699784` | `6cf093d7458f31b7` | `c6e6ab468bb88548` | `026d359241e87021` | *(not trained — CPU budget)* |
| Mozilla Core | B (Strict) | `f99a9e070286bd85` | `0977931e5d14ae86` | `416589a36021885a` | `44fd22f9732aeee5` | *(not trained — CPU budget)* |
| Mozilla Core | B-8184-Ctrl | `773f869c853ae313` | `b97f4fee25e7a0f4` | `80f7d0dce2fc83a8` | `79bc8a461aaf36eb` | *(not trained — CPU budget)* |
| Thunderbird | A (Open) | `757f0624ed4c238d` | `4b9f01987d80024f` | `4d594c948b693bba` | `ccf71c52de38d904` | `4582463a65390d7f` / `6980a751fb0eba04` |
| Thunderbird | B (Strict) | `d7e097e31676207f` | `a11ec4c9a0a3ac78` | `a405ea303a3c9581` | `f525c24afe1f632f` | `56e5d002a8b05e25` / `4b38f691332bf2d4` |

### 1.3 Eligibility Definitions & Explicit Eclipse Caveat

- **Config A (`opening_time_baseline`):** Reproduces the published codebase: historical bug $h$ is eligible for Stage-1 retrieval, experience, domain skill, component match, similarity features, and `30d`/`90d`/recency counts whenever `created_at(h) < query_ts`; `closed_at(h) < query_ts` is applied solely to `fix_time`. Batch classifiers (`SVM`, `DistilRoBERTa`) train on all `train_bugs` opened prior to `T_split`.
- **Config B (`strict_completion_time`):**
  - **Mozilla Firefox (`9,389` train), Mozilla Core (`50,640` train), Thunderbird (`2,709` train):** Exact joint as-of-query replay over raw MSR 2013 `resolution.json` + `bug_status.json` (`utc_offset = -19,800 s`, `0` missing/incomplete/malformed/ambiguous histories across all `62,738` training bugs). Bug $h$ is eligible at `query_ts` iff `created_at(h) < query_ts` AND `latest_resolution(when < query_ts) == "FIXED"` AND `latest_bug_status(when < query_ts) in {"RESOLVED", "VERIFIED", "CLOSED"}`. Applied uniformly to Stage-1 retrieval, every historical/developer/recency/fix-time feature, LTR & Alkhazi training replay, and batch classifiers at `T_split`.
  - **Eclipse IDE (`9,362` train) — Conservative Proxy Label:** Because `data/eclipse/final dataset for work ecllipse.csv` is a static CSV snapshot lacking raw Bugzilla status/resolution transition logs, Config B enforces `created_at(h) < query_ts AND closed_at(h) < query_ts` (`closed_at` parsed from the CSV `Changed` timestamp). **This is explicitly labelled a conservative closure proxy and NOT an exact `FIXED` resolution event**, because post-fix comments or verification edits advance `Changed` beyond the original `FIXED` transition. Eclipse Config B therefore represents a conservative upper bound on completion-time delay.
- **Transformer Scope:** Fresh zero-cache CPU fine-tuning of `distilroberta-base` (pinned revision `fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b`, 3 epochs, batch size 32) was executed for both Config A (`817.04 s`) and Config B (`792.38 s`) on **Thunderbird** (the dataset with the highest fraction of unclosed training bugs at `T_split`, `3.10%`). Eclipse, Firefox, and Core DistilRoBERTa retraining was deferred outside this counterfactual audit's CPU budget; any future full canonical replacement must retrain DistilRoBERTa on all 4 datasets.

### 1.4 Config A Parity Verification Against `results/canonical_results.json`

To ensure that `Config B - Config A` measures **only** the temporal-eligibility rule change and not an unrelated implementation divergence, Config A was cross-checked against `results/canonical_results.json`:

- **Single-Split (`N = 200`):**
  - **Mozilla Firefox:** **`11 / 11` exact matches** across Stage-1 Recall@20 and all 10 comparable models (`Hybrid SPW + LTR`: `31.50% / 0.4261`, `+Recency`: `36.00% / 0.4627`, `Alkhazi [TF-IDF]`: `36.00% / 0.4355`, `Alkhazi [Hybrid]`: `35.50% / 0.4558`, etc.).
  - **Thunderbird:** **`11 / 11` exact matches** PLUS **bit-exact parity on fresh zero-cache DistilRoBERTa** (`Full Pool`: `24.00% / 44.50% / 53.00% / 0.3801`; `Cand Space`: `27.50% / 46.00% / 51.00% / 0.3873`).
  - **Eclipse IDE (`9 / 11` exact) & Mozilla Core (`9 / 11` exact):** Stage-1 Recall@20, Popularity, kNN, SVM (Cand & Full), WSM-Uniform, WSM-SPW, and both Alkhazi LTR models match `results/canonical_results.json` **bit-exactly**. Only the dense-embedding-dependent `XGBRanker` models differ by tiny float32 split-boundary shifts (`Eclipse LTR`: `25.00% / 0.3397` vs canonical `23.50% / 0.3339`; `Eclipse +Rec`: `25.50% / 0.3502` vs `25.00% / 0.3441`; `Core LTR`: `27.50% / 0.3589` vs `27.50% / 0.3606`; `Core +Rec`: `34.00% / 0.4110` vs `34.50% / 0.4164`) caused by fresh in-memory `all-MiniLM-L6-v2` encoding (`batch_size = 64` over full `all_bugs` without `.pkl` caches vs. per-split `batch_size = 32` length-sorted padding in `assigner.py`, which produces $\sim 10^{-7}$ float32 cosine-similarity tie flips).
- **5-Fold CV (`N = 8,010`):** `Stage-1 Recall@20`, `kNN`, `SVM (Cand)`, `SVM (Full)`, `Alkhazi [TF-IDF]`, `Alkhazi [Hybrid]`, `WSM-Uniform`, and `WSM-SPW` match `results/canonical_results.json` **100% bit-exactly across all 4 repositories**, Thunderbird matches **`11 / 11` bit-exactly** (including `LTR` and `+Recency`), and `LTR`/`+Recency` on Eclipse/Firefox/Core agree within `0.04–0.40 pp` Top-1 (`0.0007–0.0018` MRR). Because **Config A and Config B inside each dataset share the exact same fresh `all_dense` matrix**, `Config B - Config A` has **zero** embedding-precision confounding.

---

## 2. Phase 1 Summary — Independent Confirmation of the 616-Bug Discrepancy Partition

Complete Phase 1 evidence is documented in `experiments/temporal_eligibility_counterfactual/Independent_Discrepancy_Reproduction_Report.md` and `phase1_independent_reproduction.json`. In brief, an independently authored piecewise timestamp-grouped state machine (zero imports from `scripts/verify_scientific_integrity_audit.py`) achieved **`144 / 144` exact assertion parity** with verifier `v2.3.0`:
- `0` Firefox discrepancies, `0` Thunderbird discrepancies, `0` conflicting equal-timestamp ties across all `62,738` Mozilla training bugs.
- Exhaustive, mutually exclusive 5-way Mozilla Core partition (`616` bugs total = `1.22%` of `50,640` Core training bugs): `72` legacy Bugzilla 1.x `REOPENED` without resolution clear + `1` unclosed final status tail (`Bug #8184`) + `35` initial-`FIXED`-while-open migration records + `470` delayed resolution clears + `38` post-`FIXED` `NEW`/`ASSIGNED` transitions (`72 + 1 + 35 + 470 + 38 + 0 = 616`, zero pairwise overlaps).
- All recalculated historical impacts match verbatim (`615` finite-interval bugs: `10,422` affected Core training queries [`20.58%`], `32,059` prior-bug pairs, `22,935` dev-experience pairs, `497` published Top-20 slots, `2,462` LTR groups with candidate dev-feature changes; Legacy `72` alone: `1,384` queries [`2.73%`], `1,947` pairs, `74` Top-20 slots, `357` LTR groups; Bug `#8184` alone: `48,342` queries [`95.46%`], `1,306` LTR groups for `shaver@mozilla.org`).

---

## 3. Deliverable 4 — Detailed Analysis of Changed Training Samples, Developers, Stage-1 Pools & LTR Features

### 3.1 Split-Boundary Exclusion & Recency Concentration (`T_split`, Single-Split)

Although the global fraction of training bugs unclosed at `T_split` appears modest (`0.47%`–`3.10%`), those bugs are **heavily concentrated immediately prior to `T_split`**, precisely where developer-activity and recency signals are most predictive of test-window assignments:

| Dataset | Config B Eligibility Basis | Total Train | Excluded at `T_split` (`%`) | Excluded in Last 200 Train Bugs | Excluded in Last 100 Train Bugs | Excluded in Last 50 Train Bugs | Unique Train Devs (`A -> B`, Lost) | Test Bugs Owned by Lost Devs | Complex Multi/Finite-Interval Bugs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **Eclipse IDE** | Conservative CSV `Changed` proxy | 9,362 | 103 (`1.10%`) | 36 (`18.0%`) | 27 (`27.0%`) | 16 (`32.0%`) | `167 -> 157` (`-10`) | 3 | 0 |
| **Mozilla Firefox** | Exact MSR joint (`res + status`) | 9,389 | 155 (`1.65%`) | 90 (`45.0%`) | 69 (`69.0%`) | 46 (`92.0%`) | `840 -> 837` (`-3`) | 0 | 904 |
| **Mozilla Core** | Exact MSR joint (`res + status`) | 50,640 | 240 (`0.47%`) | 84 (`42.0%`) | 59 (`59.0%`) | 39 (`78.0%`) | `1,996 -> 1,982` (`-14`) | 3 | 4,828 |
| **Thunderbird** | Exact MSR joint (`res + status`) | 2,709 | 84 (`3.10%`) | 42 (`21.0%`) | 28 (`28.0%`) | 16 (`32.0%`) | `326 -> 317` (`-9`) | 2 | 182 |

**Thunderbird Active-Developer Concentration Mechanism:** On Thunderbird, the top 6 test-period resolvers own `145 / 200` (`72.5%`) of the test set and account for **`53 / 84` (`63.1%`)** of all excluded pre-split training bugs — including Developer `#249` (`31` test bugs; lost `16 / 54 = 29.6%` of training examples), Developer `#32` (`13` test bugs; lost `12 / 31 = 38.7%`), and Developer `#124` (`44` test bugs; lost `11 / 134 = 8.2%`). Under Config A, supervised classifiers (`DistilRoBERTa`, `SVM`) and retrieval indices receive those unresolved bugs' post-`T_split` fixer labels as training supervision before those bugs were actually resolved.

### 3.2 Training Replay Distortion: LTR Groups, Candidate Rows, Unique Developers & Test Pools (Single-Split)

During historical LTR and Alkhazi training replay, every training query $B_i$ is subject to completion-time filtering of *all* earlier bugs $h$ still open at $t(B_i)$ — causing massive structural shifts in ranking groups, candidate pools, and developer features:

| Dataset | LTR Groups (`A -> B`, Drop / Add) | LTR Cand. Rows (`A -> B`, Drop / Add) | Shared LTR Rows w/ Feature Change (`%`) | LTR Unique Devs (`A -> B`) | Alkhazi Groups (`A -> B`) | Shared Alkhazi Rows w/ Feature Change (`%`) | Test Queries w/ Changed Top-20 Bug Slots (`N=200`) | Test Queries w/ Changed Cand. Dev Pool (`N=200`) | Shared Test Cand. Rows w/ Feature Change (`%`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eclipse IDE** *(proxy)* | `7,358 -> 6,469` (`-961` / `+72`) | `59,059 -> 51,251` (`-12,403` / `+4,595`) | `37,543 / 46,656` (**`80.47%`**) | `154 -> 143` | `7,057 -> 6,198` | `38,247 / 47,335` (**`80.80%`**) | `57` (`28.5%`) | `30` (`15.0%`) | `915 / 2,124` (**`43.08%`**) |
| **Mozilla Firefox** | `5,134 -> 4,047` (`-1,193` / `+106`) | `66,741 -> 52,090` (`-22,830` / `+8,179`) | `20,064 / 43,911` (**`45.69%`**) | `778 -> 746` | `4,730 -> 3,733` | `20,672 / 45,001` (**`45.94%`**) | `72` (`36.0%`) | `49` (`24.5%`) | `711 / 2,487` (**`28.59%`**) |
| **Mozilla Core** | `26,667 -> 22,556` (`-4,651` / `+540`) | `348,290 -> 291,177` (`-94,427` / `+37,314`) | `165,657 / 253,863` (**`65.25%`**) | `1,869 -> 1,804` | `23,148 -> 19,519` | `150,245 / 240,943` (**`62.36%`**) | `41` (`20.5%`) | `23` (`11.5%`) | `619 / 2,629` (**`23.55%`**) |
| **Thunderbird** | `1,627 -> 1,335` (`-330` / `+38`) | `18,474 -> 14,216` (`-6,889` / `+2,631`) | `5,494 / 11,585` (**`47.42%`**) | `306 -> 289` | `1,542 -> 1,251` | `5,654 / 11,348` (**`49.82%`**) | `59` (`29.5%`) | `46` (`23.0%`) | `553 / 2,361` (**`23.42%`**) |

### 3.3 Per-Feature Change Breakdown on Shared LTR & Alkhazi Training Candidate Rows

| Feature Group & Feature Name | Eclipse IDE *(proxy)* | Mozilla Firefox | Mozilla Core | Thunderbird |
| :--- | ---: | ---: | ---: | ---: |
| **LTR:** `experience`, `num_past_bugs_fixed`, `knn_affinity`, `cosine_sim_mean` | `80.47%` | `45.69%` | `65.25%` | `47.42%` |
| **LTR:** `recent_activity_90d` | `55.91%` | `34.89%` | `51.75%` | `34.45%` |
| **LTR:** `recent_activity_30d` | `49.81%` | `27.70%` | `44.98%` | `28.30%` |
| **LTR:** `recency_days` | `49.45%` | `28.69%` | `42.03%` | `29.80%` |
| **LTR:** `domain_skill` | `12.40%` | `6.53%` | `3.55%` | `7.10%` |
| **LTR:** `cosine_sim_max` | `7.62%` | `4.30%` | `4.08%` | `5.51%` |
| **LTR:** `component_match` | `1.17%` | `1.42%` | `1.36%` | `2.14%` |
| **LTR:** `fix_time` *(already used `closed_at < query_ts` in Config A)* | `0.00%` | `0.00%` | `0.37%` *(reopened/unclosed)* | `0.00%` |
| **LTR:** `success_rate`, `workload`, severity flags, `proto_*` (`R_1..R_6`) | `0.00%` | `0.00%` | `0.00%` | `0.00%` |
| **Alkhazi:** `experience`, `product_fix_count` | `80.15%` / `64.74%` | `43.93%` / `43.93%` | `61.62%` / `61.62%` | `46.90%` / `46.90%` |
| **Alkhazi:** `tfidf_sim_mean` / `component_fix_ratio` | `79.25%` / `45.43%` | `43.58%` / `29.49%` | `61.41%` / `37.62%` | `46.67%` / `36.14%` |
| **Alkhazi:** `recent_activity_90d` / `recent_activity_30d` / `recency_days` | `54.58%` / `48.51%` / `48.33%` | `33.43%` / `26.35%` / `27.39%` | `48.39%` / `42.09%` / `39.34%` | `34.64%` / `28.50%` / `29.35%` |
| **Alkhazi:** `mean_fix_time` | `0.00%` | `0.00%` | `0.34%` | `0.00%` |

*(Notice the sanity-check confirmation: `fix_time` and `mean_fix_time` change `0.00%` on Eclipse, Firefox, and Thunderbird because Config A already applied `closed_at < query_ts` to `fix_time`, and change by exactly `0.37%` / `0.34%` on Mozilla Core solely because of the 616 reopened/unclosed Core histories!)*

### 3.4 Per-Fold Change Accounting Across 5-Fold Expanding-Window Temporal CV (`N = 8,010`)

Early CV folds suffer the largest Stage-1 Recall@20 contractions because shorter historical windows amplify the proportion of recently opened, still-unresolved bugs:

| Dataset | Fold | Train Size | Excl. at Fold `T_split` | Test Size | Stage-1 R@20 (`A -> B`, `Delta`) | Test Queries w/ Changed Dev Pool | LTR Groups (`A -> B`) | Shared LTR Rows Changed |
| :--- | :---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| **Eclipse IDE** *(proxy)* | F1 | 1,434 | 267 (`18.6%`) | 478 | `73.43% -> 70.50%` (`-2.93 pp`) | 258 (`54.0%`) | `1,191 -> 963` | `97.88%` |
| | F2 | 3,346 | 408 (`12.2%`) | 478 | `69.87% -> 63.60%` (`-6.27 pp`) | 307 (`64.2%`) | `2,728 -> 2,344` | `91.08%` |
| | F3 | 5,258 | 343 (`6.5%`) | 478 | `69.46% -> 63.39%` (`-6.07 pp`) | 230 (`48.1%`) | `4,263 -> 3,767` | `88.38%` |
| | F4 | 7,170 | 330 (`4.6%`) | 478 | `64.44% -> 59.00%` (`-5.44 pp`) | 168 (`35.1%`) | `5,745 -> 5,045` | `86.37%` |
| | F5 | 9,082 | 174 (`1.9%`) | 478 | `52.72% -> 46.44%` (`-6.28 pp`) | 92 (`19.2%`) | `7,170 -> 6,302` | `81.34%` |
| **Mozilla Firefox** | F1 | 1,438 | 238 (`16.6%`) | 479 | `26.51% -> 20.25%` (`-6.26 pp`) | 431 (`90.0%`) | `638 -> 423` | `56.81%` |
| | F2 | 3,355 | 366 (`10.9%`) | 479 | `42.17% -> 33.61%` (`-8.56 pp`) | 360 (`75.2%`) | `1,633 -> 1,216` | `52.36%` |
| | F3 | 5,272 | 281 (`5.3%`) | 479 | `47.60% -> 43.22%` (`-4.38 pp`) | 264 (`55.1%`) | `2,684 -> 2,022` | `48.51%` |
| | F4 | 7,189 | 361 (`5.0%`) | 479 | `49.69% -> 44.68%` (`-5.01 pp`) | 279 (`58.2%`) | `3,771 -> 2,908` | `46.32%` |
| | F5 | 9,106 | 172 (`1.9%`) | 479 | `51.98% -> 50.10%` (`-1.88 pp`) | 99 (`20.7%`) | `4,938 -> 3,895` | `45.97%` |
| **Mozilla Core** | F1 | 9,668 | 1,722 (`17.8%`) | 500 | `52.00% -> 43.40%` (`-8.60 pp`) | 441 (`88.2%`) | `5,514 -> 4,558` | `91.15%` |
| | F2 | 19,836 | 1,461 (`7.4%`) | 500 | `43.60% -> 38.20%` (`-5.40 pp`) | 391 (`78.2%`) | `10,132 -> 8,292` | `81.81%` |
| | F3 | 30,004 | 1,428 (`4.8%`) | 500 | `54.00% -> 50.80%` (`-3.20 pp`) | 300 (`60.0%`) | `15,270 -> 12,675` | `72.85%` |
| | F4 | 40,172 | 1,657 (`4.1%`) | 500 | `48.00% -> 43.60%` (`-4.40 pp`) | 259 (`51.8%`) | `20,960 -> 17,625` | `68.47%` |
| | F5 | 50,340 | 347 (`0.7%`) | 500 | `53.00% -> 50.80%` (`-2.20 pp`) | 88 (`17.6%`) | `26,492 -> 22,401` | `65.46%` |
| **Thunderbird** | F1 | 436 | 169 (`38.8%`) | 145 | `43.45% -> 31.72%` (`-11.73 pp`) | 144 (`99.3%`) | `240 -> 181` | `49.09%` |
| | F2 | 1,017 | 251 (`24.7%`) | 145 | `48.97% -> 46.21%` (`-2.76 pp`) | 131 (`90.3%`) | `578 -> 438` | `43.73%` |
| | F3 | 1,598 | 222 (`13.9%`) | 145 | `62.07% -> 56.55%` (`-5.52 pp`) | 117 (`80.7%`) | `944 -> 746` | `48.04%` |
| | F4 | 2,179 | 159 (`7.3%`) | 145 | `43.45% -> 38.62%` (`-4.83 pp`) | 94 (`64.8%`) | `1,291 -> 1,037` | `50.54%` |
| | F5 | 2,760 | 75 (`2.7%`) | 145 | `66.90% -> 64.83%` (`-2.07 pp`) | 30 (`20.7%`) | `1,656 -> 1,362` | `47.18%` |

---

## 4. Deliverable 3 — Per-Dataset Comparison of Config A vs. Config B Metrics

All p-values below are two-tailed from `10,000`-resample paired bootstrap (single split) or fold-stratified paired bootstrap (5-fold CV), traced directly to `counterfactual_results.json`. Bolded deltas denote statistical significance at `p < 0.05`.

### 4.1 5-Fold Expanding-Window Temporal CV (`N = 8,010` Pooled Queries — Primary Statistical Evidence)

#### Eclipse IDE (`N = 2,390`, `5 x 478`; Config B = Conservative CSV `Changed` Proxy)
- **Stage-1 Recall@20:** `65.98 ± 7.22%` (`1,577/2,390`) -> `60.59 ± 7.97%` (`1,448/2,390`), **`Delta = -5.39 pp`**.

| Model | Config A (Top-1 / Top-3 / Top-5 / MRR) | Config B (Top-1 / Top-3 / Top-5 / MRR) | `Delta Top-1` [95% CI], `p` | `Delta MRR` [95% CI], `p` | Cond. Stage-2 Top-1 (`A -> B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Most-Frequent-Developer** | `10.63 / 29.54 / 42.51 / 0.2572` | `10.63 / 29.54 / 40.84 / 0.2524` | `+0.00` [`+0.00, +0.00`], `1.0000` | **`-0.0048`** [`-0.0053, -0.0044`], `<0.0001` | `15.98 -> 17.47` |
| **kNN Majority Voting** | `26.23 / 47.32 / 55.69 / 0.3865` | `25.19 / 42.64 / 50.96 / 0.3591` | **`-1.04`** [`-1.72, -0.38`], `0.0025` | **`-0.0274`** [`-0.0328, -0.0218`], `<0.0001` | `39.76 -> 41.57` |
| **SVM (Candidate Space)** | `27.78 / 46.19 / 54.94 / 0.3931` | `23.77 / 39.46 / 47.70 / 0.3413` | **`-4.01`** [`-5.06, -2.97`], `<0.0001` | **`-0.0518`** [`-0.0598, -0.0438`], `<0.0001` | `42.11 -> 39.23` |
| **SVM (Full Pool)** | `27.36 / 45.15 / 52.64 / 0.3894` | `23.31 / 37.78 / 45.31 / 0.3333` | **`-4.05`** [`-5.06, -3.05`], `<0.0001` | **`-0.0561`** [`-0.0643, -0.0480`], `<0.0001` | `41.15 -> 38.12` |
| **Alkhazi (2020) [TF-IDF Pool]** | `40.04 / 60.96 / 64.10 / 0.5036` | `37.32 / 54.52 / 57.87 / 0.4614` | **`-2.72`** [`-4.18, -1.26`], `0.0003` | **`-0.0422`** [`-0.0530, -0.0315`], `<0.0001` | `58.15 -> 58.63` |
| **Alkhazi (2020) [Hybrid Pool]** | `40.17 / 61.67 / 65.19 / 0.5084` | `37.20 / 54.10 / 58.20 / 0.4606` | **`-2.97`** [`-4.44, -1.46`], `<0.0001` | **`-0.0478`** [`-0.0587, -0.0371`], `<0.0001` | `60.88 -> 61.40` |
| **WSM-Uniform** | `16.65 / 37.82 / 51.42 / 0.3057` | `15.15 / 36.07 / 48.91 / 0.2857` | **`-1.50`** [`-2.34, -0.71`], `0.0002` | **`-0.0200`** [`-0.0257, -0.0144`], `<0.0001` | `25.24 -> 25.00` |
| **WSM-SPW** | `16.74 / 37.36 / 51.00 / 0.3051` | `15.35 / 35.73 / 48.54 / 0.2852` | **`-1.39`** [`-2.22, -0.59`], `0.0009` | **`-0.0199`** [`-0.0258, -0.0141`], `<0.0001` | `25.36 -> 25.35` |
| **Hybrid SPW + LTR (Proposed)** | `37.62 / 57.20 / 62.97 / 0.4805` | `32.72 / 51.13 / 57.49 / 0.4272` | **`-4.90`** [`-6.23, -3.51`], `<0.0001` | **`-0.0533`** [`-0.0628, -0.0439`], `<0.0001` | `57.01 -> 54.01` |
| **Hybrid SPW + LTR + Recency** | `34.77 / 57.91 / 64.31 / 0.4680` | `32.09 / 51.67 / 57.66 / 0.4260` | **`-2.68`** [`-4.23, -1.13`], `0.0009` | **`-0.0420`** [`-0.0533, -0.0312`], `<0.0001` | `52.69 -> 52.97` |
| **LTR w/o SPW / Cat. D (13d)** | `37.32 / 57.78 / 63.56 / 0.4808` | `32.89 / 51.67 / 57.03 / 0.4296` | **`-4.43`** [`-5.77, -3.10`], `<0.0001` | **`-0.0512`** [`-0.0606, -0.0420`], `<0.0001` | `56.56 -> 54.28` |

#### Mozilla Firefox (`N = 2,395`, `5 x 479`; Config B = Exact MSR Joint Replay)
- **Stage-1 Recall@20:** `43.59 ± 9.14%` (`1,044/2,395`) -> `38.37 ± 10.51%` (`919/2,395`), **`Delta = -5.22 pp`**.

| Model | Config A (Top-1 / Top-3 / Top-5 / MRR) | Config B (Top-1 / Top-3 / Top-5 / MRR) | `Delta Top-1` [95% CI], `p` | `Delta MRR` [95% CI], `p` | Cond. Stage-2 Top-1 (`A -> B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Most-Frequent-Developer** | `5.59 / 11.27 / 16.45 / 0.1142` | `5.59 / 11.27 / 14.07 / 0.1083` | `+0.00` [`+0.00, +0.00`], `1.0000` | **`-0.0059`** [`-0.0066, -0.0052`], `<0.0001` | `12.84 -> 14.58` |
| **kNN Majority Voting** | `14.20 / 25.51 / 32.07 / 0.2191` | `12.19 / 22.67 / 28.47 / 0.1926` | **`-2.01`** [`-2.71, -1.29`], `<0.0001` | **`-0.0265`** [`-0.0321, -0.0211`], `<0.0001` | `32.57 -> 31.77` |
| **SVM (Candidate Space)** | `11.40 / 22.26 / 27.68 / 0.1898` | `8.43 / 16.99 / 21.96 / 0.1492` | **`-2.97`** [`-3.84, -2.09`], `<0.0001` | **`-0.0406`** [`-0.0476, -0.0339`], `<0.0001` | `26.15 -> 21.98` |
| **SVM (Full Pool)** | `10.35 / 20.42 / 23.93 / 0.1705` | `7.97 / 15.24 / 19.12 / 0.1321` | **`-2.38`** [`-3.26, -1.54`], `<0.0001` | **`-0.0384`** [`-0.0455, -0.0315`], `<0.0001` | `23.75 -> 20.78` |
| **Alkhazi (2020) [TF-IDF Pool]** | `19.42 / 31.65 / 35.66 / 0.2644` | `17.79 / 29.14 / 33.07 / 0.2414` | **`-1.63`** [`-2.71, -0.58`], `0.0025` | **`-0.0230`** [`-0.0314, -0.0148`], `<0.0001` | `42.43 -> 44.40` |
| **Alkhazi (2020) [Hybrid Pool]** | `20.75 / 33.91 / 38.83 / 0.2825` | `18.50 / 31.11 / 35.45 / 0.2547` | **`-2.25`** [`-3.30, -1.17`], `0.0001` | **`-0.0278`** [`-0.0359, -0.0195`], `<0.0001` | `47.61 -> 48.20` |
| **WSM-Uniform** | `9.52 / 23.88 / 31.19 / 0.1877` | `8.69 / 22.05 / 28.31 / 0.1701` | **`-0.83`** [`-1.46, -0.25`], `0.0057` | **`-0.0176`** [`-0.0223, -0.0129`], `<0.0001` | `21.84 -> 22.63` |
| **WSM-SPW** | `9.94 / 23.59 / 31.19 / 0.1898` | `8.94 / 21.92 / 28.14 / 0.1712` | **`-1.00`** [`-1.63, -0.38`], `0.0015` | **`-0.0186`** [`-0.0235, -0.0137`], `<0.0001` | `22.80 -> 23.29` |
| **Hybrid SPW + LTR (Proposed)** | `17.87 / 29.77 / 35.16 / 0.2528` | `14.78 / 27.06 / 31.48 / 0.2204` | **`-3.09`** [`-4.13, -2.00`], `<0.0001` | **`-0.0324`** [`-0.0402, -0.0247`], `<0.0001` | `41.00 -> 38.52` |
| **Hybrid SPW + LTR + Recency** | `18.58 / 33.40 / 38.87 / 0.2703` | `16.16 / 31.07 / 35.28 / 0.2394` | **`-2.42`** [`-3.59, -1.21`], `<0.0001` | **`-0.0309`** [`-0.0398, -0.0217`], `<0.0001` | `42.62 -> 42.11` |
| **LTR w/o SPW / Cat. D (13d)** | `18.20 / 30.23 / 35.49 / 0.2576` | `15.28 / 27.06 / 31.98 / 0.2242` | **`-2.92`** [`-4.01, -1.84`], `<0.0001` | **`-0.0334`** [`-0.0414, -0.0254`], `<0.0001` | `41.76 -> 39.83` |

#### Mozilla Core (`N = 2,500`, `5 x 500`; Config B = Exact MSR Joint Replay)
- **Stage-1 Recall@20:** `50.12 ± 3.84%` (`1,253/2,500`) -> `45.36 ± 4.85%` (`1,134/2,500`), **`Delta = -4.76 pp`**.

| Model | Config A (Top-1 / Top-3 / Top-5 / MRR) | Config B (Top-1 / Top-3 / Top-5 / MRR) | `Delta Top-1` [95% CI], `p` | `Delta MRR` [95% CI], `p` | Cond. Stage-2 Top-1 (`A -> B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Most-Frequent-Developer** | `5.28 / 8.08 / 10.52 / 0.0884` | `5.28 / 8.00 / 10.04 / 0.0863` | `+0.00` [`+0.00, +0.00`], `1.0000` | **`-0.0021`** [`-0.0026, -0.0016`], `<0.0001` | `10.53 -> 11.64` |
| **kNN Majority Voting** | `17.24 / 31.40 / 38.36 / 0.2632` | `15.16 / 28.16 / 33.80 / 0.2337` | **`-2.08`** [`-2.84, -1.32`], `<0.0001` | **`-0.0295`** [`-0.0353, -0.0239`], `<0.0001` | `34.40 -> 33.42` |
| **SVM (Candidate Space)** | `18.68 / 31.40 / 37.52 / 0.2705` | `16.24 / 26.04 / 31.36 / 0.2331` | **`-2.44`** [`-3.32, -1.56`], `<0.0001` | **`-0.0374`** [`-0.0447, -0.0304`], `<0.0001` | `37.27 -> 35.80` |
| **SVM (Full Pool)** | `18.00 / 28.96 / 33.44 / 0.2538` | `15.52 / 24.84 / 28.56 / 0.2176` | **`-2.48`** [`-3.40, -1.60`], `<0.0001` | **`-0.0362`** [`-0.0438, -0.0291`], `<0.0001` | `35.91 -> 34.22` |
| **Alkhazi (2020) [TF-IDF Pool]** | `25.16 / 37.88 / 41.32 / 0.3199` | `23.52 / 33.84 / 37.12 / 0.2915` | **`-1.64`** [`-2.68, -0.64`], `0.0016` | **`-0.0284`** [`-0.0366, -0.0204`], `<0.0001` | `47.65 -> 49.38` |
| **Alkhazi (2020) [Hybrid Pool]** | `27.64 / 42.72 / 47.40 / 0.3588` | `26.68 / 38.72 / 43.20 / 0.3346` | `-0.96` [`-2.00, +0.12`], `0.0773` | **`-0.0242`** [`-0.0323, -0.0162`], `<0.0001` | `55.15 -> 58.82` |
| **WSM-Uniform** | `12.84 / 26.20 / 35.16 / 0.2235` | `12.00 / 24.96 / 32.68 / 0.2077` | **`-0.84`** [`-1.44, -0.28`], `0.0042` | **`-0.0158`** [`-0.0205, -0.0113`], `<0.0001` | `25.62 -> 26.46` |
| **WSM-SPW** | `13.08 / 26.76 / 35.60 / 0.2267` | `12.12 / 25.80 / 32.92 / 0.2104` | **`-0.96`** [`-1.60, -0.32`], `0.0024` | **`-0.0163`** [`-0.0213, -0.0112`], `<0.0001` | `26.10 -> 26.72` |
| **Hybrid SPW + LTR (Proposed)** | `20.88 / 37.04 / 43.52 / 0.3027` | `19.20 / 32.96 / 39.40 / 0.2745` | **`-1.68`** [`-2.68, -0.72`], `0.0009` | **`-0.0282`** [`-0.0355, -0.0210`], `<0.0001` | `41.66 -> 42.33` |
| **Hybrid SPW + LTR + Recency** | `25.52 / 42.88 / 47.36 / 0.3456` | `23.36 / 38.20 / 42.68 / 0.3141` | **`-2.16`** [`-3.24, -1.04`], `0.0004` | **`-0.0315`** [`-0.0400, -0.0229`], `<0.0001` | `50.92 -> 51.50` |
| **LTR w/o SPW / Cat. D (13d)** | `21.08 / 37.08 / 43.48 / 0.3039` | `19.36 / 33.72 / 39.00 / 0.2755` | **`-1.72`** [`-2.68, -0.80`], `0.0005` | **`-0.0284`** [`-0.0359, -0.0214`], `<0.0001` | `42.06 -> 42.68` |

#### Thunderbird (`N = 725`, `5 x 145`; Config B = Exact MSR Joint Replay)
- **Stage-1 Recall@20:** `52.97 ± 9.74%` (`384/725`) -> `47.59 ± 11.93%` (`345/725`), **`Delta = -5.38 pp`**.

| Model | Config A (Top-1 / Top-3 / Top-5 / MRR) | Config B (Top-1 / Top-3 / Top-5 / MRR) | `Delta Top-1` [95% CI], `p` | `Delta MRR` [95% CI], `p` | Cond. Stage-2 Top-1 (`A -> B`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Most-Frequent-Developer** | `10.48 / 17.52 / 26.21 / 0.1985` | `10.48 / 15.59 / 23.59 / 0.1831` | `+0.00` [`+0.00, +0.00`], `1.0000` | **`-0.0154`** [`-0.0203, -0.0108`], `<0.0001` | `19.79 -> 22.03` |
| **kNN Majority Voting** | `19.59 / 33.52 / 40.69 / 0.2869` | `18.62 / 30.90 / 37.79 / 0.2657` | `-0.97` [`-2.07, +0.14`], `0.0872` | **`-0.0212`** [`-0.0302, -0.0125`], `<0.0001` | `36.98 -> 39.13` |
| **SVM (Candidate Space)** | `19.72 / 32.14 / 38.62 / 0.2826` | `17.93 / 27.17 / 31.17 / 0.2473` | **`-1.79`** [`-3.45, -0.27`], `0.0312` | **`-0.0353`** [`-0.0494, -0.0218`], `<0.0001` | `37.24 -> 37.68` |
| **SVM (Full Pool)** | `19.45 / 30.48 / 34.90 / 0.2717` | `17.38 / 25.93 / 29.66 / 0.2327` | **`-2.07`** [`-3.72, -0.41`], `0.0178` | **`-0.0390`** [`-0.0537, -0.0250`], `<0.0001` | `36.72 -> 36.52` |
| **Alkhazi (2020) [TF-IDF Pool]** | `23.31 / 38.76 / 44.83 / 0.3194` | `24.28 / 36.97 / 41.24 / 0.3119` | `+0.97` [`-1.66, +3.59`], `0.4596` | `-0.0075` [`-0.0268, +0.0114`], `0.4325` | `42.19 -> 49.86` |
| **Alkhazi (2020) [Hybrid Pool]** | `24.69 / 41.24 / 47.45 / 0.3401` | `25.66 / 39.31 / 44.69 / 0.3339` | `+0.97` [`-1.52, +3.31`], `0.4370` | `-0.0062` [`-0.0233, +0.0113`], `0.5015` | `46.61 -> 53.91` |
| **WSM-Uniform** | `17.52 / 34.35 / 42.07 / 0.2822` | `17.10 / 32.14 / 38.35 / 0.2643` | `-0.42` [`-1.24, +0.41`], `0.3174` | **`-0.0179`** [`-0.0248, -0.0114`], `<0.0001` | `33.07 -> 35.94` |
| **WSM-SPW** | `17.79 / 34.62 / 41.93 / 0.2839` | `17.10 / 32.14 / 38.62 / 0.2649` | `-0.69` [`-1.66, +0.28`], `0.1670` | **`-0.0190`** [`-0.0264, -0.0119`], `0.0001` | `33.59 -> 35.94` |
| **Hybrid SPW + LTR (Proposed)** | `24.14 / 41.38 / 46.21 / 0.3386` | `22.21 / 37.38 / 42.07 / 0.3075` | `-1.93` [`-4.14, +0.28`], `0.0935` | **`-0.0311`** [`-0.0468, -0.0158`], `0.0003` | `45.57 -> 46.67` |
| **Hybrid SPW + LTR + Recency** | `24.14 / 41.93 / 48.69 / 0.3405` | `24.41 / 39.31 / 44.41 / 0.3248` | `+0.27` [`-1.93, +2.48`], `0.8043` | `-0.0157` [`-0.0321, +0.0006`], `0.0611` | `45.57 -> 51.30` |
| **LTR w/o SPW / Cat. D (13d)** | `25.10 / 41.79 / 46.76 / 0.3432` | `21.93 / 37.52 / 41.79 / 0.3064` | **`-3.17`** [`-5.38, -1.10`], `0.0042` | **`-0.0368`** [`-0.0524, -0.0220`], `0.0001` | `47.40 -> 46.09` |

### 4.2 Held-Out Chronological Single-Split (`N = 200` per Repository)

| Dataset (Stage-1 R@20 `A -> B`) | Model | Config A (Top-1 / MRR) | Config B (Top-1 / MRR) | `Delta Top-1`, `p` | `Delta MRR`, `p` | McNemar `(B_only/A_only, p)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Eclipse IDE** *(proxy)* | Hybrid SPW + LTR (Proposed) | `25.00 / 0.3397` | `22.50 / 0.3131` | `-2.50`, `0.2061` | **`-0.0266`**, `0.0258` | `4/9`, `0.2668` |
| `49.00% -> 45.50%` (`-3.50 pp`) | Hybrid SPW + LTR + Recency | `25.50 / 0.3502` | `28.00 / 0.3498` | `+2.50`, `0.3041` | `-0.0004`, `0.9783` | `12/7`, `0.3593` |
| | LTR w/o SPW (13d) | `24.00 / 0.3338` | `21.50 / 0.3096` | `-2.50`, `0.2320` | `-0.0242`, `0.0549` | `5/10`, `0.3018` |
| | Alkhazi (2020) [TF-IDF Pool] | `30.50 / 0.3811` | `30.00 / 0.3702` | `-0.50`, `0.9126` | `-0.0109`, `0.4715` | `11/12`, `1.0000` |
| | Alkhazi (2020) [Hybrid Pool] | `29.00 / 0.3658` | `27.50 / 0.3483` | `-1.50`, `0.5640` | `-0.0175`, `0.2272` | `8/11`, `0.6476` |
| | SVM (Candidate Space) | `21.00 / 0.2848` | `19.50 / 0.2623` | `-1.50`, `0.2535` | **`-0.0225`**, `0.0136` | `1/4`, `0.3750` |
| | kNN Majority Voting | `18.50 / 0.2661` | `18.00 / 0.2542` | `-0.50`, `0.6284` | **`-0.0119`**, `0.0060` | `0/1`, `1.0000` |
| **Mozilla Firefox** | Hybrid SPW + LTR (Proposed) | `31.50 / 0.4261` | `28.50 / 0.3962` | `-3.00`, `0.1371` | **`-0.0299`**, `0.0178` | `4/10`, `0.1796` |
| `63.00% -> 60.00%` (`-3.00 pp`) | Hybrid SPW + LTR + Recency | `36.00 / 0.4627` | `37.50 / 0.4561` | `+1.50`, `0.4410` | `-0.0066`, `0.5905` | `7/4`, `0.5488` |
| | LTR w/o SPW (13d) | `31.50 / 0.4284` | `28.00 / 0.3956` | `-3.50`, `0.1152` | **`-0.0328`**, `0.0103` | `5/12`, `0.1435` |
| | Alkhazi (2020) [TF-IDF Pool] | `36.00 / 0.4355` | `37.50 / 0.4376` | `+1.50`, `0.4757` | `+0.0021`, `0.8495` | `8/5`, `0.5811` |
| | Alkhazi (2020) [Hybrid Pool] | `35.50 / 0.4558` | `36.00 / 0.4454` | `+0.50`, `0.8776` | `-0.0104`, `0.3520` | `6/5`, `1.0000` |
| | SVM (Candidate Space) | `23.50 / 0.3562` | `16.00 / 0.2988` | **`-7.50`**, `0.0001` | **`-0.0574`**, `<0.0001` | **`0/15`, `0.0001`** |
| | SVM (Full Pool) | `22.00 / 0.3295` | `16.00 / 0.2722` | **`-6.00`**, `0.0006` | **`-0.0573`**, `<0.0001` | **`0/12`, `0.0005`** |
| **Mozilla Core** | Hybrid SPW + LTR (Proposed) | `27.50 / 0.3589` | `27.00 / 0.3573` | `-0.50`, `0.8216` | `-0.0016`, `0.8335` | `2/3`, `1.0000` |
| `53.50% -> 53.50%` (`0.00 pp`) | Hybrid SPW + LTR + Recency | `34.00 / 0.4110` | `33.00 / 0.4054` | `-1.00`, `0.6322` | `-0.0056`, `0.5964` | `4/6`, `0.7539` |
| | LTR w/o SPW (13d) | `28.00 / 0.3641` | `27.00 / 0.3572` | `-1.00`, `0.5427` | `-0.0069`, `0.4028` | `2/4`, `0.6875` |
| | Alkhazi (2020) [TF-IDF Pool] | `36.00 / 0.4152` | `33.50 / 0.3951` | `-2.50`, `0.0824` | **`-0.0201`**, `0.0183` | `1/6`, `0.1250` |
| | Alkhazi (2020) [Hybrid Pool] | `38.00 / 0.4418` | `36.00 / 0.4302` | `-2.00`, `0.2077` | `-0.0116`, `0.2389` | `2/6`, `0.2891` |
| | SVM (Candidate Space) | `26.50 / 0.3430` | `25.00 / 0.3278` | `-1.50`, `0.3397` | `-0.0152`, `0.0936` | `2/5`, `0.4531` |
| | kNN Majority Voting | `23.00 / 0.3365` | `22.00 / 0.3210` | `-1.00`, `0.2746` | **`-0.0155`**, `0.0069` | `0/2`, `0.5000` |
| **Thunderbird** | Hybrid SPW + LTR (Proposed) | `37.00 / 0.4607` | `32.50 / 0.4295` | **`-4.50`**, `0.0139` | **`-0.0312`**, `0.0048` | **`2/11`, `0.0225`** |
| `63.50% -> 61.50%` (`-2.00 pp`) | Hybrid SPW + LTR + Recency | `34.00 / 0.4513` | `34.50 / 0.4568` | `+0.50`, `0.8973` | `+0.0055`, `0.6341` | `8/7`, `1.0000` |
| | LTR w/o SPW (13d) | `35.00 / 0.4506` | `33.00 / 0.4316` | `-2.00`, `0.3743` | `-0.0190`, `0.1103` | `6/10`, `0.4545` |
| | Alkhazi (2020) [TF-IDF Pool] | `31.50 / 0.4295` | `36.00 / 0.4526` | **`+4.50`**, `0.0281` | `+0.0231`, `0.0701` | **`12/3`, `0.0352`** |
| | Alkhazi (2020) [Hybrid Pool] | `32.00 / 0.4487` | `36.00 / 0.4570` | **`+4.00`**, `0.0272` | `+0.0083`, `0.4741` | **`10/2`, `0.0386`** |
| | SVM (Candidate Space) | `23.50 / 0.3375` | `19.50 / 0.3099` | **`-4.00`**, `0.0168` | **`-0.0276`**, `0.0118` | **`1/9`, `0.0215`** |
| | **DistilRoBERTa (Full Pool)** | `24.00 / 0.3801` | `14.00 / 0.2639` | **`-10.00`**, `<0.0001` | **`-0.1162`**, `<0.0001` | **`0/20`, `<0.0001`** |
| | **DistilRoBERTa (Cand Space)** | `27.50 / 0.3873` | `17.50 / 0.2964` | **`-10.00`**, `<0.0001` | **`-0.0909`**, `<0.0001` | **`1/21`, `<0.0001`** |

*(Full 13-model / 15-model single-split rows including `Most-Frequent-Developer`, `WSM-Uniform`, `WSM-SPW`, `TF-IDF + Cosine Top-5`, and `SBERT + Cosine Top-5` are preserved in `counterfactual_results.json`.)*

---

## 5. Mozilla Core Bug `#8184` Sensitivity Analysis

Mozilla Core Bug `#8184` (`shaver@mozilla.org`, `train_idx = 1560`) was opened and resolved `FIXED` on `1999-06-15`, then received a bulk-migration `NEW` status transition on `1999-08-19T12:50:33Z` with no subsequent `RESOLVED` log entry despite `reports.current_status == "RESOLVED"`. To test whether this single anomaly distorts Mozilla Core test results, we ran a controlled experiment comparing **Strict Config B** (`#8184` excluded after `1999-08-19`) against **Config B-8184-Control** (identical strict joint eligibility on all `50,639` other bugs while treating `#8184` alone as closed after its `1999-06-15 FIXED` event):

- **Pool & Feature Impact:** `0 / 200` test queries changed candidate developer pools (`0.00%` of `2,649` shared test candidate rows changed any feature; `5 / 200` queries had a raw Top-20 bug-slot swap without changing candidate developers); `0` LTR training groups were added or dropped (`22,556 -> 22,556`); only `1,072 / 291,133` (`0.37%`) of shared LTR training rows changed (`experience`, `fix_time`, `knn_affinity`, `num_past_bugs_fixed`, `cosine_sim_mean` for `shaver@mozilla.org` rows).
- **Test-Split Outcome (`N = 200`, Strict B minus B-8184-Control):**
  - `Stage-1 Recall@20`: `53.50%` (`107/200`) vs `53.50%` (`107/200`), **`Delta = 0.00 pp`**.
  - `Hybrid SPW + LTR (Proposed)`: `27.00% / 0.3573` vs `28.00% / 0.3614` (`dT1 = -1.00 pp`, `p = 0.4350`; `dMRR = -0.0041`, `p = 0.4375`; McNemar `1/3`, `p = 0.6250`).
  - `Hybrid SPW + LTR + Recency`: `33.00% / 0.4054` vs `33.00% / 0.4071` (`dT1 = 0.00 pp`, `p = 1.0000`; `dMRR = -0.0017`, `p = 0.6714`; McNemar `1/1`, `p = 1.0000`).
  - `LTR w/o SPW (13d)`: `27.00% / 0.3572` vs `27.50% / 0.3598` (`dT1 = -0.50 pp`, `p = 0.6326`; `dMRR = -0.0026`, `p = 0.3584`).
  - `Alkhazi [TF-IDF Pool]`: `33.50% / 0.3951` vs `34.50% / 0.3995` (`dT1 = -1.00 pp`, `p = 0.2737`; `dMRR = -0.0044`, `p = 0.2701`).
  - `Alkhazi [Hybrid Pool]`: `36.00% / 0.4302` vs `36.50% / 0.4319` (`dT1 = -0.50 pp`, `p = 0.7676`; `dMRR = -0.0017`, `p = 0.7232`).
  - `Most-Frequent-Developer`, `kNN`, `SVM (Cand)`, `WSM-Uniform`, `WSM-SPW`, `TF-IDF Top-5`, `SBERT Top-5`: **exact `0.00 pp` Top-1 and `0.0000` MRR difference** (`p = 1.0000`). (`SVM Full Pool` shows identical `26.00% / 35.50% / 40.00%` Top-1/3/5 and identical 4-decimal MRR `0.3175`, McNemar `0/0, p = 1.0000`, with a sub-`10^{-4}` tail-rank shift yielding bootstrap `p = 0.0170` on `0.0000` rounded `dMRR`.)
- **Verdict:** **Bug `#8184` does NOT materially affect final Mozilla Core test results.** Excluding it under strict joint replay is clean, conservative, and free of statistical impact, and should simply be documented as a 1-bug Bugzilla 1.x migration artifact.

---

## 6. Phase 4 — Direct Answers to All Five Scientific Assessment Questions

### Question 1: Does strict completion-time isolation materially change the paper's principal results?
**Yes — substantially and with high statistical significance across all four repositories.**
- Across 5-fold expanding-window temporal CV (`N = 8,010` pooled queries), Stage-1 Recall@20 falls by **`-4.76` to `-5.39 pp`** across all 4 repositories, and `Hybrid SPW + LTR (Proposed)` falls by **`-1.68` to `-4.90 pp` Top-1** (`p <= 0.0009` on Eclipse, Firefox, Core; `p = 0.0935` on Thunderbird) and **`-0.0282` to `-0.0533` MRR (`p <= 0.0003` on all 4 datasets)**.
- On held-out single splits (`N = 200`), `Hybrid SPW + LTR` drops significantly on MRR in 3 of 4 repositories (`-0.0266` Eclipse `p = 0.0258`, `-0.0299` Firefox `p = 0.0178`, `-0.0312` Thunderbird `p = 0.0048`; `-4.50 pp` Top-1 Thunderbird `p = 0.0139`), while batch classifiers suffer severe boundary drops (`Firefox SVM Cand -7.50 pp, p = 0.0001`; `Thunderbird DistilRoBERTa -10.00 pp, p < 0.0001`).
- Structurally, **`45.69%`–`80.47%`** of shared LTR training candidate rows change features, **`12.1%`–`21.2%`** of LTR training groups drop out, and **`18.0%`–`92.0%`** of the most recent 50–200 pre-split training bugs were unclosed at `T_split`. The opening-time baseline (`Config A`) therefore meaningfully inflates absolute triage accuracy by leaking future resolution knowledge across chronological boundaries.

### Question 2: Which datasets and metrics are most affected?
- **Most Affected Datasets (5-Fold CV & Single-Split):**
  1. **Eclipse IDE *(conservative CSV `Changed` proxy)*:** Largest 5-fold CV drop for `Hybrid SPW + LTR` (`-4.90 pp` Top-1, `-0.0533` MRR, `-5.39 pp` R@20; `80.47%` shared LTR training rows altered). Caveat: reflects `Changed` timestamp conservatism rather than exact `FIXED` events.
  2. **Mozilla Firefox *(exact MSR joint)*:** Largest exact-MSR 5-fold CV drop for `Hybrid SPW + LTR` (`-3.09 pp` Top-1, `-0.0324` MRR, `-5.22 pp` R@20) and `SVM (Cand)` (`-2.97 pp` CV, `-7.50 pp` single-split), driven by **`92%` (`46/50`)** of the final 50 pre-split training bugs being unclosed at `T_split`.
  3. **Thunderbird *(exact MSR joint)*:** Highest global unclosed training fraction (`3.10%`), largest Fold-1 R@20 drop (`-11.73 pp`), largest single-split drop for `Hybrid SPW + LTR` (`-4.50 pp`, `p = 0.0139`) and `DistilRoBERTa` (`-10.00 pp`, `p < 0.0001`).
  4. **Mozilla Core *(exact MSR joint)*:** Large early-fold CV drops (`-8.60 pp` Fold-1 R@20; `-4.76 pp` mean R@20; `-1.68 pp / -0.0282 MRR` LTR CV), but smallest final single-split drop (`0.00 pp` R@20; `-0.50 pp` LTR) because `50,640` historical bugs buffer `T_split` (`0.47%` unclosed overall).
- **Most Affected Metrics & Model Families:**
  - **End-to-end Top-3 (`-2.71` to `-6.07 pp` LTR CV), Top-5 (`-3.68` to `-5.48 pp`), and MRR (`-0.0282` to `-0.0533`)** suffer more uniformly than Top-1 because Stage-1 Recall@20 directly truncates candidate coverage.
  - **Conditional Stage-2 accuracy** (`Top-1 | captured`) changes far less — and actually *improves* for recency-aware `Alkhazi [Hybrid]` on all 4 repos in CV (`+0.52` to `+7.30 pp`) — showing that Stage-1 contraction is the primary driver for retrieval rankers, while **batch classifiers (`DistilRoBERTa`, `SVM`)** suffer double exposure (loss of recent training labels + candidate-pool contraction).
  - **Explicit recency-aware LTR (`Alkhazi`, `Hybrid SPW + LTR + Recency`)** is markedly more resilient under strict completion-time isolation than static `Hybrid SPW + LTR`, `SVM`, or `DistilRoBERTa`.

### Question 3: Does strict filtering change the relative performance of the proposed method against the baselines?
**Yes — it reverses the paper's sole Thunderbird lead over `Alkhazi et al. (2020)` and widens `Alkhazi`'s advantage across all 4 repositories, while preserving the proposed method's lead over classical, IR, WSM, and Transformer baselines:**

| Within-Config 5-Fold CV Comparison (`Proposed LTR` minus Baseline) | Eclipse (`A -> B`) | Firefox (`A -> B`) | Core (`A -> B`) | Thunderbird (`A -> B`) | Relative-Conclusion Change? |
| :--- | :---: | :---: | :---: | :---: | :--- |
| vs. `Alkhazi [Hybrid Pool]` (Top-1, `p_holm`) | `-2.55 (0.0047)` -> **`-4.48 (<0.0001)`** | `-2.88 (<0.0001)` -> **`-3.72 (<0.0001)`** | `-6.76 (<0.0001)` -> **`-7.48 (<0.0001)`** | `-0.55 (0.7010 n.s.)` -> **`-3.45 (0.0175 sig.)`** | **YES — Alkhazi [Hybrid] now significantly beats Proposed LTR on 4/4 repos (`p_holm <= 0.0175` Top-1, `<= 0.0024` MRR)!** |
| vs. `Alkhazi [TF-IDF Pool]` (Top-1, `p_holm`) | `-2.43 (0.0090)` -> **`-4.60 (<0.0001)`** | `-1.54 (0.0352)` -> **`-3.01 (0.0001)`** | `-4.28 (<0.0001)` -> **`-4.32 (<0.0001)`** | `+0.83 (0.5763)` -> `-2.07 (0.1461)` | **YES — Thunderbird lead reverses to deficit; Eclipse/Firefox deficits double!** |
| `+Recency` vs. `Proposed LTR` (Top-1, `p`) | `-2.85 (0.0005)` -> `-0.63 (0.4065 n.s.)` | `+0.71 (0.2655 n.s.)` -> **`+1.38 (0.0201 sig.)`** | `+4.64 (<0.0001)` -> **`+4.16 (<0.0001)`** | `+0.00 (1.0000 n.s.)` -> **`+2.21 (0.0460 sig.)`** | **YES — Recency penalty on Eclipse disappears; Recency gain becomes newly significant on Firefox & Thunderbird!** |
| `+Recency` vs. `Alkhazi [Hybrid]` (Top-1, `p`) | `-5.40 (<0.0001)` -> `-5.10 (<0.0001)` | `-2.17 (0.0009)` -> `-2.34 (0.0001)` | `-2.12 (0.0014)` -> **`-3.32 (<0.0001)`** | `-0.55 (0.6627)` -> `-1.24 (0.3113)` | **Stable/Widened — Alkhazi [Hybrid] still significantly beats `+Recency` on 3/4 repos (tied on TB).** |
| `+Recency` vs. `Alkhazi [TF-IDF]` (Top-1, `p`) | `-5.27 (<0.0001)` -> `-5.23 (<0.0001)` | `-0.84 (0.2248 n.s.)` -> **`-1.63 (0.0089 sig.)`** | `+0.36 (0.6314)` -> `-0.16 (0.8251)` | `+0.83 (0.5442)` -> `+0.14 (0.9182)` | **YES — `+Recency` loses parity with Alkhazi [TF-IDF] on Firefox CV (`p = 0.0089`).** |
| vs. `LTR w/o SPW (13d)` (Top-1 / MRR, `p_holm`) | `+0.29 (0.48)` -> `-0.17 (0.61)` | `-0.33 (0.33)` -> `-0.50 (0.15)` | `-0.20 (0.49)` -> `-0.16 (0.53)` | `-0.97 (0.23)` -> `+0.28 (0.73)` | **Unchanged — SPW ablation remains statistically null across 4/4 datasets.** |
| vs. `kNN`, `SVM (Cand/Full)`, `WSM`, `Pop` | All **`+7.53` to `+22.09 pp` (`p_holm < 0.0001`)** | All **`+2.59` to `+9.19 pp` (`p_holm <= 0.0001`)** | All **`+2.96` to `+13.92 pp` (`p_holm < 0.0001`)** | All **`+3.59` to `+11.72 pp` (`p_holm <= 0.0053`)** | **Unchanged — Proposed LTR still significantly outperforms all classical/WSM baselines on 4/4 repos.** |
| vs. `DistilRoBERTa` (Single-Split, TB only) | *(not run)* | *(not run)* | *(not run)* | `+9.50/+13.00` -> **`+15.00/+18.50 pp` (`p < 0.0001`)** | **Widened — Proposed LTR's lead over DistilRoBERTa grows by `+5.50 pp` under strict isolation.** |

Additionally, on the held-out single split (`N = 200`):
- **Thunderbird:** `Hybrid SPW + LTR` flips from leading `Alkhazi [TF-IDF / Hybrid]` (`+5.50 / +5.00 pp`) to **trailing both (`-3.50 / -3.50 pp`)**.
- **Mozilla Firefox:** `Hybrid SPW + LTR`'s deficit vs. `Alkhazi [TF-IDF / Hybrid]` widens from non-significant (`-4.50 / -4.00 pp`, `p = 0.14 / 0.18`) to **statistically significant (`-9.00 pp, p = 0.0022` / `-7.50 pp, p = 0.0085`)**, while `+Recency` jumps `+9.00 pp` over `Proposed LTR` (`p = 0.0007`).

### Question 4: Are existing manuscript claims about temporal isolation supportable?
**No.** Three explicit claims in `Main_Manuscript.pdf` (Page 5, Section III-b, *Strict Temporal Isolation and Dynamic Attribute Computation*) are directly contradicted by the published implementation and these counterfactual results:
1. **Item 3 (`Domain Skill`):** States *"Quantified as the developer's prior component experience strictly from past fixes **completed** before $t(B_{\text{new}})$."* — **Unsupported:** In `src/models/assigner.py`, `DS_d` (along with `Exp_d`, `A_d`, `CM_d`, `N_past`, `S_max`, `S_mean`, and recency features) filters on `created_at < t(B_new)`, not completion time; only `FT_d` enforces `closed_at < t(B_new)`.
2. **Concluding Claim:** States *"This isolation boundary enforces strict chronological separation by construction, **ensuring that no future bug reports, future resolution durations, or subsequent status transitions enter the feature space at prediction time**."* — **Unsupported:** Unclosed bugs' future `FIXED` status and future resolving developer leak into Stage-1 pools (`11.5%`–`24.5%` of test queries change candidate pools), training replay (`45.7%`–`80.5%` of shared LTR rows change), and batch classifiers (`18%`–`92%` of the final 50–200 pre-split training bugs), inflating CV metrics by `+1.68` to `+4.90 pp` (`Hybrid SPW + LTR`) and up to `+10.00 pp` (`DistilRoBERTa`).
3. **Item 4 (`Retrieval Index Isolation`):** Still carries stale text (*"setting similarity scores to $-1.0$ for all indices $\ge \text{idx}(B_{\text{new}})$"*) inconsistent with both the timestamp-masked code (`hist_created >= bug.created_at`) and Item 3's *"completed before $t(B_{\text{new}})$"* phrasing.
4. **Remaining `C-2` Post-Triage Field Leakage Caveat:** Even under Config B, the tracked CSV files store final post-triage `Component`, `Product`, `Severity`, and `Summary` strings (mutated after opening on `33.3%`–`56.9%` of Mozilla bugs per the prior scientific integrity audit). Therefore, **neither Config A nor Config B alone justifies an unqualified "zero temporal leakage" claim** without also reconstructing opening-time query metadata from raw MSR logs.

### Question 5: Final Recommendation — Retain Opening-Time Framing or Replace with Strict Completion-Time Results?

**Recommendation: REPLACE the official experimental benchmark with Strict Completion-Time Isolation (`Config B`) before manuscript resubmission — do NOT retain the current opening-time framing as the primary evaluation.**

**Why retaining Config A (even re-labelled) is scientifically indefensible:**
1. **Unrealistic Oracle Information:** At triage time $t(B_{\text{new}})$, an operational bug-assignment system cannot know which currently open bugs will eventually be resolved as `FIXED` or which developer will fix them weeks later. Config A feeds those future outcomes directly into Stage-1 candidate generation, developer features, and classifier labels for `18%`–`92%` of the most recent pre-split bugs.
2. **Material Distortion of Principal Findings:** The leakage is not cosmetic — it significantly inflates every major metric (`+4.76` to `+5.39 pp` Stage-1 R@20; `+1.68` to `+4.90 pp` `Hybrid SPW + LTR` CV Top-1; `+10.00 pp` Thunderbird `DistilRoBERTa`), and **reverses a flagship comparative claim** (turning Thunderbird's apparent `Hybrid SPW + LTR` lead/tie vs. `Alkhazi et al.` into a significant `Alkhazi [Hybrid]` victory on 4/4 repositories).
3. **Stronger, More Honest Scientific Contribution Under Strict Isolation:** Replacing the experiments with strict completion-time isolation (and transparently reporting the Config A -> Config B boundary-leakage effect!) turns a fatal validity vulnerability into a genuine methodological contribution for the bug-triage literature — demonstrating quantitatively how opening-time splitting inflates neural (`DistilRoBERTa`, `SVM`) and static LTR baselines while revealing the decisive importance of completion-time-isolated recency features (`Alkhazi`, `Hybrid SPW + LTR + Recency`).

**Required Execution Checklist for the Subsequent Official Manuscript Revision (Outside This Read-Only Validation):**
1. **Mozilla Primary Suite (`Firefox`, `Core`, `Thunderbird`):** Adopt exact MSR 2013 joint `resolution.json` + `bug_status.json` completion-time eligibility (`Config B`) across Stage-1 retrieval, all historical features, LTR/Alkhazi replay, SVM, and fresh `DistilRoBERTa` retraining on all repositories.
2. **Address `C-2` Simultaneously:** Before regenerating `results/canonical_results.json`, reconstruct initial opening-time `Summary`, `Component`, `Product`, and `Severity` from raw MSR logs (or run an explicit `C-2` opening-metadata counterfactual) so `C-1` and `C-2` are resolved together and no post-triage leakage claims remain overstated.
3. **Eclipse IDE Treatment:** Do **not** equate Eclipse's static CSV `Changed` timestamp with exact Bugzilla `FIXED` transition replay. Either acquire raw Eclipse MSR 2013 transition logs (if available in Lamkanfi et al.'s Eclipse archive) or explicitly separate Eclipse in the manuscript as a secondary/sensitivity benchmark evaluated under the *conservative CSV `Changed` proxy*.
4. **Update Manuscript Framing & Claims:** Remove unqualified "zero leakage" / "subsequent status transitions" claims unless both `C-1` and `C-2` are enforced; report honestly that under strict completion-time isolation (a) `Alkhazi et al. [Hybrid Pool]` is the strongest overall LTR model across 4/4 datasets in CV, (b) explicit recency features substantially boost `Hybrid SPW + LTR` across Mozilla repositories, (c) `Hybrid SPW + LTR` still significantly beats `WSM`, `kNN`, `SVM`, IR profile retrieval, and CPU `DistilRoBERTa`, and (d) raw SPW prototypes alone yield null incremental gain over 13-dim LambdaMART.

---

## 7. Known Limitations & Verification Gate

- **Transformer Coverage:** Fresh zero-cache DistilRoBERTa Config A vs. Config B retraining was executed on Thunderbird (`24.00% -> 14.00%` Full-Pool, `27.50% -> 17.50%` Cand-Space, `p < 0.0001`), demonstrating high sensitivity of neural supervised classifiers to split-boundary completion filtering; Eclipse, Firefox, and Core DistilRoBERTa retraining remains required if adopting Config B as the official canonical suite.
- **Eclipse Static CSV Proxy:** Eclipse Config B uses `closed_at < query_ts` derived from the CSV `Changed` field and cannot distinguish exact `FIXED` resolution times from subsequent verification/comment edits.
- **`C-2` Post-Triage Field Mutations:** Held constant in this `C-1` counterfactual to isolate completion-time eligibility cleanly; must be addressed before claiming complete absence of temporal leakage.
- **Automated Regression Tests:** `experiments/temporal_eligibility_counterfactual/test_counterfactual_temporal_eligibility.py` enforces fail-closed `--msr-dir` checks, independent state-machine boundary & ambiguous-tie invariance, vectorized schedule parity, full Config A vs. B feature isolation, Bug `#8184` isolation, Eclipse proxy labelling, and privacy/artifact hygiene in GitHub Actions CI without requiring private raw MSR files.
