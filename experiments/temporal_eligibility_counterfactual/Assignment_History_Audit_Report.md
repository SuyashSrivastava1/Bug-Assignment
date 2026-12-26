# Assignment-History Temporal Audit Report (`assigned_to.json`)

**Manuscript:** *Hybrid Semantic Prototype Weighting and Learning-to-Rank for Automated Bug Assignment* (IEEE Access `Access-2026-58588`)  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Audit Script:** `experiments/temporal_eligibility_counterfactual/assignment_history_audit.py` (`v1.0.0-assignment-history-audit`)  
**Primary Machine-Readable Evidence:** `experiments/temporal_eligibility_counterfactual/assignment_history_audit.json` (`sha256: a288e54c87c4892f45636d4ac37902e9f363b9fa9a1cd693ffccf933e565b47c`)  
**Downstream Ablation Evidence:** `experiments/temporal_eligibility_counterfactual/config_c_counterfactual_results.json` (`sha256: 06ef64364fb123c8c3539fa71dd8ff69e903b474349866aeb228e6151b823367`)  
**Code Snapshot Provenance:** Audit executed from clean `HEAD` `2f3b0a079a661e5b877d73b06e6c108b696b44aa` (`working_tree_dirty: false`, elapsed `1,104.96 s`); downstream `B+Assign` ablation executed from clean `HEAD` `470b001de7fe69026ad3a2802c4e87f4a51d3093` (`working_tree_dirty: false`).

---

## 1. Executive Summary

Prior counterfactual experiments (`Config B`, strict completion-time isolation) loaded `assigned_to.json` inside `RawMSRCache` but still obtained bug-to-developer identities from the final CSV `Assignee` snapshot. This audit independently parses raw MSR 2013 `assigned_to.json` event logs across all **62,738** Mozilla training bugs and **600** Mozilla test bugs (Firefox, Mozilla Core, and Thunderbird), reconciles them against CSV `Assignee`, tests whether `resolution.json["who"]` is a valid resolver proxy, applies order-invariant equal-timestamp tie rules, and quantifies both feature-level and downstream ranking impact.

**Key Findings:**
1. **100.0% Final-Snapshot Reconciliation:** Final CSV `Assignee` matches the final event in `assigned_to.json` on **62,738 / 62,738 (100.00%)** Mozilla training bugs and **600 / 600 (100.00%)** Mozilla test bugs (`0` mismatches).
2. **Post-`FIXED` Assignment Mutations Are Non-Trivial:** Across Mozilla training sets, **92** Firefox (`0.98%`), **1,151** Core (`2.27%`), and **45** Thunderbird (`1.66%`) bugs experienced an assignee change strictly *after* their last `FIXED` transition. Of these, **83** Firefox (`0.88%`), **1,110** Core (`2.19%`), and **44** Thunderbird (`1.62%`) had a different assignee at the `FIXED` timestamp than in the final CSV:
   - **Placeholder → Human post-`FIXED` (Category 3):** `70` Firefox, `909` Core, `41` Thunderbird (e.g., `nobody@mozilla.org` at `FIXED`, retroactively attributed to a human developer later).
   - **Human → Different Human post-`FIXED` (Category 4, Ambiguous Resolver Identity):** `13` Firefox, `201` Core, `3` Thunderbird (`217` total). Under strict non-fabrication rules, these are classified as **ambiguous resolver identity and excluded** rather than silently attributed via final CSV `Assignee`.
3. **Pre-`FIXED` Reassignments Drive Massive Historical Feature Drift:** Because `2,503` Firefox, `22,601` Core, and `998` Thunderbird training bugs have dynamic `assigned_to.json` timelines (including intermediate assignees and post-`FIXED` attribution delays), replacing static CSV `Assignee` with strict as-of-query `assigned_to(when < query_ts)` changes historical developer experience on **12.03%** of shared LTR training rows in Firefox (`6,222 / 51,733`), **35.42%** in Mozilla Core (`100,092 / 282,593`), and **5.66%** in Thunderbird (`799 / 14,129`).
4. **`resolution.json["who"]` Empirically Invalidated as Resolver Identity:** Every `who` value (`62,738 / 62,738`) is an anonymized integer Bugzilla `userid` with **no userid-to-email mapping table** in MSR 2013 v02. Moreover, `34.46%–46.07%` of unique `who` IDs mark bugs `FIXED` across multiple distinct final assignees (`94.28%–96.84%` of all bugs are closed by a multi-assignee `who`), confirming `who` records the status-transition actor (often a tree sheriff, merger, or reviewer) rather than the developer who authored the fix.
5. **Downstream Ranking Effect (`B+Assign` vs. `Config B`, Matched CSV Embeddings):** On the held-out Test-200 split, adding strict as-of-query assignment-history isolation alone leaves Stage-1 Recall@20 unchanged (`0.00 pp` on all three Mozilla datasets) and produces **zero Holm-Bonferroni significant accuracy shifts** (`p_holm >= 0.2695` across all 11 models and all 3 repositories), with small positive point shifts for `Hybrid SPW + LTR (Proposed)` (`+1.00 pp` Thunderbird, `+1.00 pp` Firefox, `+1.50 pp` Core) and small negative shifts for `Alkhazi [TF-IDF Pool]` on Thunderbird (`-2.50 pp`, `p_raw = 0.0376`, `p_holm = 0.4136`).
6. **Eclipse IDE Explicit Unavailability:** `data/eclipse/final dataset for work ecllipse.csv` is a static CSV snapshot without raw Bugzilla `assigned_to.json` event logs (`status: unavailable_static_csv_no_raw_assigned_to_history`). No assignment history is fabricated or substituted for Eclipse IDE.

---

## 2. Methodology & Strict Temporal Rules

### 2.1 Parsing and Timestamp Normalization
For every Mozilla bug in the canonical training and test splits (`src/evaluation/dataset_utils.py`), the audit parses raw `assigned_to.json`, `resolution.json`, `bug_status.json`, and `reports.json` directly from the external MSR 2013 v02 Mozilla archive (local machine path redacted; exact SHA-256 digests recorded in Section 7). The verified UTC-to-CSV local timestamp offset (`-19,800 s`, matching `temporal_eligibility.py`) maps CSV timestamps onto raw Unix epoch seconds.

### 2.2 Order-Invariant Equal-Timestamp Tie Handling
Events in `assigned_to.json` are grouped by exact integer Unix timestamp `when`. Original JSON array ordering is **never** assumed authoritative when multiple events share the same `when`:
- If all events at timestamp `t` have the identical lowercased assignee string, the state at `t` is unambiguous.
- If two or more events at timestamp `t` carry **conflicting** assignee strings, the state during `[t, t_next)` is set to `AMBIGUOUS_SENTINEL` regardless of JSON array order.
- A bug with a conflicting equal-timestamp tie at or after its last `FIXED` event is classified into Category 5 and permanently excluded. A pre-`FIXED` tie that is superseded by a later unambiguous event before `FIXED` is ambiguous *only* during its tie window `[t_tie, t_resolve)`.

### 2.3 Exhaustive Six-Category Taxonomy
Every bug is assigned to exactly one mutually exclusive category (programmatically asserted via `sum_equals_n_bugs == true`):
1. **`1_unambiguous_established_at_fixed`:** The final CSV human assignee was already unambiguously assigned at or before the last `FIXED` event and never changed afterward.
2. **`2_post_fixed_reverted_same_human`:** Assigned to the final human at `FIXED`, changed post-`FIXED`, and later reverted to the identical human.
3. **`3_post_fixed_placeholder_to_human`:** Assigned to a placeholder/triage account (e.g., `nobody@mozilla.org`) at `FIXED`, then assigned to the final human at `t_assign > t_fixed`. Under strict as-of-query rules (`when < query_ts`), the bug is **unattributed (excluded)** for `query_ts <= t_assign` and attributed to the human only for `query_ts > t_assign`.
4. **`4_post_fixed_human_to_other_human`:** Assigned to human developer A at `FIXED`, then reassigned to human developer B (`final CSV`) after `FIXED`. Because resolver identity cannot be determined without post-`FIXED` hindsight or external patch-author logs, the bug is marked **ambiguous resolver identity and excluded** at all query timestamps (zero silent CSV fallback).
5. **`5_conflicting_tie_at_or_after_fixed`:** Conflicting equal-timestamp tie at or after last `FIXED` (excluded).
6. **`6_missing_or_malformed_history`:** Missing or empty `assigned_to.json` record (excluded; zero CSV fallback).

---

## 3. Empirical Reconciliation & Exhaustive Taxonomy

### 3.1 Training Splits (`N = 62,738` Mozilla Training Bugs)

| Metric / Taxonomy Category | Mozilla Firefox (`N=9,389`) | Mozilla Core (`N=50,640`) | Thunderbird (`N=2,709`) |
|---|---:|---:|---:|
| Final CSV matches final `assigned_to.json` | 9,389 (100.00%) | 50,640 (100.00%) | 2,709 (100.00%) |
| Final CSV mismatches | 0 | 0 | 0 |
| Already assigned strictly before last `FIXED` | 9,108 (97.01%) | 48,608 (95.99%) | 2,545 (93.95%) |
| Assigned at identical timestamp as last `FIXED` | 198 (2.11%) | 932 (1.84%) | 120 (4.43%) |
| Already assigned at or before last `FIXED` | 9,306 (99.12%) | 49,530 (97.81%) | 2,665 (98.38%) |
| Assignee changed strictly after last `FIXED` | 92 (0.98%) | 1,151 (2.27%) | 45 (1.66%) |
| Assignee at last `FIXED` differs from final CSV | 83 (0.88%) | 1,110 (2.19%) | 44 (1.62%) |
| **Cat. 1:** Unambiguous established at `FIXED` | 9,297 (99.02%) | 49,489 (97.73%) | 2,664 (98.34%) |
| **Cat. 2:** Post-`FIXED` reverted same human | 9 (0.10%) | 41 (0.08%) | 1 (0.04%) |
| **Cat. 3:** Post-`FIXED` placeholder → human | 70 (0.75%) | 909 (1.80%) | 41 (1.51%) |
| **Cat. 4:** Post-`FIXED` human → other human (**excluded**) | 13 (0.14%) | 201 (0.40%) | 3 (0.11%) |
| **Cat. 5:** Conflicting tie at/after `FIXED` (**excluded**) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| **Cat. 6:** Missing/malformed history (**excluded**) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |
| Exhaustive partition check (`sum_equals_n_bugs`) | `true` | `true` | `true` |
| Bugs with dynamic multi-event `assigned_to` timelines | 2,503 (26.66%) | 22,601 (44.63%) | 998 (36.84%) |
| Auxiliary intermediate human devs observed prior to final | 104 | 409 | 42 |

*Note on `already_assigned_at_or_before_last_fixed` vs. `strictly_before + same_timestamp` on Mozilla Core:* `48,608 + 932 = 49,540` exceeds `49,530` by `10` bugs because `10` bugs had both a pre-`FIXED` assignment and an additional same-timestamp event at `FIXED` (both boolean conditions triggered independently), whereas the 6-category taxonomy is strictly mutually exclusive (`49,489 + 41 + 909 + 201 + 0 + 0 = 50,640`).

### 3.2 Equal-Timestamp Conflicting Ties
Zero bugs across all three Mozilla repositories had a conflicting equal-timestamp tie at or after their last `FIXED` event (`Cat. 5 = 0`). Three training bugs had a **pre-`FIXED`** conflicting equal-timestamp tie that was subsequently resolved by an unambiguous assignment event strictly before `FIXED`:
- **Mozilla Firefox:** Bug `#607518` (`1` pre-`FIXED` tie, resolved before `FIXED`).
- **Mozilla Core:** Bugs `#589529` and `#719531` (`1` pre-`FIXED` tie each, both resolved before `FIXED`).
- **Thunderbird:** `0` conflicting ties.

During the brief tie interval `[t_tie, t_resolve)`, all three bugs evaluate to `AMBIGUOUS_SENTINEL` identically under any JSON array permutation; once unambiguously assigned before `FIXED`, they are valid from their `FIXED` completion timestamp onward.

### 3.3 Held-Out Test Splits (`N = 200` per Repository)

| Test-200 Metric | Mozilla Firefox | Mozilla Core | Thunderbird |
|---|---:|---:|---:|
| Final CSV matches final `assigned_to.json` | 200 / 200 | 200 / 200 | 200 / 200 |
| **Cat. 1:** Unambiguous established at `FIXED` | 200 (100.0%) | 199 (99.5%) | 199 (99.5%) |
| **Cat. 3:** Post-`FIXED` placeholder → human | 0 (0.0%) | 1 (0.5%, Bug `#821283`) | 1 (0.5%, Bug `#799504`) |
| **Cat. 4–6:** Ambiguous / Tie / Missing | 0 | 0 | 0 |

Two test-split bugs (`Core #821283` and `Thunderbird #799504`) were still assigned to a placeholder account (`nobody@mozilla.org`) at their `FIXED` transition and were retroactively assigned to their final human developer shortly afterward. Test split membership (`N = 200`) and ground-truth evaluation labels are held fixed across Configs A, B, and C for paired comparability, and these two post-`FIXED` test-label attributions are explicitly disclosed as a minor residual label-provenance caveat.

---

## 4. Empirical Validation of `resolution.json["who"]`

Before ruling out `resolution.json["who"]` as a potential disambiguator for Category 4 (human-to-other-human post-`FIXED` reassignments), we empirically audited `who` on the last `FIXED` event of all **62,738** Mozilla training bugs:

| `resolution.json["who"]` Validation Metric | Mozilla Firefox (`N=9,389`) | Mozilla Core (`N=50,640`) | Thunderbird (`N=2,709`) |
|---|---:|---:|---:|
| `who` present on last `FIXED` event | 9,389 (100.0%) | 50,640 (100.0%) | 2,709 (100.0%) |
| `who` type is anonymized integer `userid` (string count = 0) | 9,389 (100.0%) | 50,640 (100.0%) | 2,709 (100.0%) |
| `userid`-to-email lookup table present in MSR 2013 v02 | `false` | `false` | `false` |
| Unique `who` IDs closing bugs | 432 | 1,424 | 148 |
| `who` IDs closing bugs across `>= 2` distinct final assignees | 188 (43.52%) | 656 (46.07%) | 51 (34.46%) |
| Bugs closed by a multi-assignee `who` ID | 8,995 (95.80%) | 49,042 (96.84%) | 2,554 (94.28%) |
| Lower-bound bugs where final assignee ≠ `who`'s dominant assignee | 4,842 (51.57%) | 22,900 (45.22%) | 1,152 (42.52%) |
| `who` equals bug reporter `userid` | 1,555 (16.56%) | 8,352 (16.49%) | 423 (15.61%) |
| `who` equals actor who set final `assigned_to` | 4,639 (49.41%) | 21,632 (42.72%) | 1,591 (58.73%) |

**Illustrative Top Closers (`resolution.json["who"]`):**
- **Mozilla Core `who=373476`:** marked **3,192** bugs `FIXED` across **425** distinct final assignees; its single most frequent assignee accounts for only **2.69%** (`86 / 3,192`) of its closures (classic tree-sheriff / merge-landing profile). Similarly, `who=75935` closed `1,778` bugs across `321` assignees (`3.32%` dominant share) and `who=240353` closed `1,243` bugs across `258` assignees (`3.30%` dominant share).
- **Mozilla Firefox `who=402526`:** closed `509` bugs across `73` assignees (`10.22%` dominant share); `who=373476` closed `339` bugs across `105` assignees (`5.60%` dominant share).
- **Thunderbird `who=112088`:** closed `669` bugs across `130` assignees (`23.77%` dominant share).

**Verdict:** `UNRELIABLE_AS_RESOLVER_IDENTITY`. `resolution.json["who"]` is structurally unmappable to developer emails in MSR 2013 v02 and semantically records the Bugzilla status-transition actor (commonly a release sheriff, reviewer, or merge manager) rather than the developer who fixed the bug.

---

## 5. Pipeline Feature & Downstream Ranking Impact (`B+Assign` vs. `Config B`)

### 5.1 Historical Attribution, Candidate Pool, Batch Classifier, and LTR Group/Row Impact

| Impact Dimension (`B+Assign` vs. `Config B`, Matched CSV Embeddings) | Mozilla Firefox | Mozilla Core | Thunderbird |
|---|---:|---:|---:|
| **Historical Training Queries Affected** | 8,983 / 9,389 (95.68%) | 50,607 / 50,640 (99.93%) | 2,612 / 2,709 (96.42%) |
| Changed prior bug attributions (cumulative query × prior pairs) | 83,570 | 10,718,928 | 8,281 |
| — dropped (placeholder/ambiguous at `query_ts`) | 76,668 | 10,225,053 | 6,399 |
| — reattributed to earlier intermediate human | 6,902 | 493,875 | 1,882 |
| Changed `(query, developer)` experience pairs | 77,803 | 3,835,722 | 9,012 |
| **Batch Classifier Eligible Train Bugs at `T_split`** (`B → B+Assign`) | 9,234 → 9,221 (`-13`) | 50,400 → 50,197 (`-203`) | 2,625 → 2,622 (`-3`) |
| **LTR Training Replay Groups** (`B → B+Assign`, dropped/added) | 4,047 → 4,042 (`-14 / +9`) | 22,555 → 22,313 (`-366 / +124`) | 1,335 → 1,333 (`-3 / +1`) |
| — LTR groups dropped due to ambiguous target bug | 4 | 77 | 0 |
| **LTR Shared Training Rows w/ Any Feature Change** | 19,373 / 51,733 (37.45%) | 163,172 / 282,593 (57.74%) | 3,101 / 14,129 (21.95%) |
| — `experience` / `num_past_bugs_fixed` changed | 6,222 (12.03%) | 100,092 (35.42%) | 799 (5.66%) |
| — `fix_time` changed (via reassigned dev history) | 18,924 (36.58%) | 155,797 (55.13%) | 2,814 (19.92%) |
| — `recent_activity_90d` changed | 1,044 (2.02%) | 23,096 (8.17%) | 155 (1.10%) |
| **Alkhazi Shared Training Rows w/ Any Feature Change** | 19,367 / 52,658 (36.78%) | 154,022 / 270,729 (56.89%) | 3,077 / 13,672 (22.51%) |
| **Test-200 Stage-1 Recall@20** (`B → B+Assign`) | 60.00% → 60.00% (`0.00 pp`) | 53.50% → 53.50% (`0.00 pp`) | 61.50% → 61.50% (`0.00 pp`) |
| Test-200 queries w/ changed Top-20 bug slots / candidate dev pool | 14 / 13 | 34 / 16 | 3 / 3 |
| Test-200 shared candidate rows w/ any feature change | 586 / 2,520 (23.25%) | 902 / 2,637 (34.21%) | 120 / 2,387 (5.03%) |
| Test-200 shared candidate rows w/ `experience` changed | 350 / 2,520 (13.89%) | 776 / 2,637 (29.43%) | 33 / 2,387 (1.38%) |

### 5.2 Isolated Ranking Impact on Single-Split Test-200 (`B+Assign` minus `Config B`, Matched CSV Embeddings)

Each dataset defines an 11-model Holm-Bonferroni test family (`m = 11`, FWER `alpha = 0.05`, `10,000` paired bootstrap resamples).

| Dataset | Model | Config B (Top-1 / MRR) | B+Assign (Top-1 / MRR) | ΔTop-1 (pp) | Top-1 `p_raw` / `p_holm` | ΔMRR | MRR `p_raw` / `p_holm` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Firefox** | Hybrid SPW + LTR (Proposed) | 30.00% / 0.4070 | 31.00% / 0.4101 | +1.00 | 0.6324 / 1.0000 | +0.0030 | 0.7488 / 1.0000 |
| **Firefox** | Hybrid SPW + LTR + Recency | 40.00% / 0.4707 | 38.00% / 0.4622 | -2.00 | 0.1392 / 1.0000 | -0.0085 | 0.1754 / 1.0000 |
| **Firefox** | Alkhazi (2020) [TF-IDF Pool] | 37.50% / 0.4376 | 36.00% / 0.4311 | -1.50 | 0.3385 / 1.0000 | -0.0065 | 0.3215 / 1.0000 |
| **Firefox** | Alkhazi (2020) [Hybrid Pool] | 36.00% / 0.4454 | 35.50% / 0.4443 | -0.50 | 0.7628 / 1.0000 | -0.0011 | 0.8034 / 1.0000 |
| **Core** | Hybrid SPW + LTR (Proposed) | 27.00% / 0.3541 | 28.50% / 0.3642 | +1.50 | 0.1288 / 1.0000 | +0.0100 | 0.0313 / 0.3130 |
| **Core** | Hybrid SPW + LTR + Recency | 31.50% / 0.3982 | 33.50% / 0.4099 | +2.00 | 0.0665 / 0.7315 | +0.0116 | 0.0245 / 0.2695 |
| **Core** | Alkhazi (2020) [TF-IDF Pool] | 33.50% / 0.3951 | 34.00% / 0.3995 | +0.50 | 0.8137 / 1.0000 | +0.0043 | 0.5588 / 1.0000 |
| **Core** | Alkhazi (2020) [Hybrid Pool] | 36.00% / 0.4302 | 36.00% / 0.4285 | +0.00 | 1.0000 / 1.0000 | -0.0017 | 0.7867 / 1.0000 |
| **Thunderbird** | Hybrid SPW + LTR (Proposed) | 32.50% / 0.4295 | 33.50% / 0.4385 | +1.00 | 0.5850 / 1.0000 | +0.0090 | 0.2411 / 1.0000 |
| **Thunderbird** | Hybrid SPW + LTR + Recency | 34.50% / 0.4568 | 36.50% / 0.4634 | +2.00 | 0.2605 / 1.0000 | +0.0066 | 0.4233 / 1.0000 |
| **Thunderbird** | Alkhazi (2020) [TF-IDF Pool] | 36.00% / 0.4526 | 33.50% / 0.4441 | -2.50 | 0.0376 / 0.4136 | -0.0085 | 0.1595 / 1.0000 |
| **Thunderbird** | Alkhazi (2020) [Hybrid Pool] | 36.00% / 0.4570 | 34.00% / 0.4492 | -2.00 | 0.0667 / 0.6670 | -0.0078 | 0.1710 / 1.0000 |

**Interpretation:** Although strict as-of-query `assigned_to.json` replay substantially alters historical developer-experience and fix-time feature matrices (`21.95%–57.74%` of shared LTR training rows), removing post-`FIXED` assignee lookahead and excluding the `217` ambiguous human-to-other-human bugs produces **zero Holm-adjusted significant accuracy degradations** on the Test-200 splits—confirming that the major drop from Config A to Config B is driven by completion-time filtering (`unresolved` pre-split bugs) rather than assignment-history corrections.

---

## 6. Eclipse IDE Limitation

Eclipse IDE (`data/eclipse/final dataset for work ecllipse.csv`, `9,362` train / `200` test bugs) is a static CSV export without raw Bugzilla `assigned_to.json` logs. Accordingly, assignment-history auditing is marked `unavailable_static_csv_no_raw_assigned_to_history` and no assignment history is reconstructed or assumed for Eclipse.

---

## 7. Input & Output SHA-256 Provenance

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `experiments/temporal_eligibility_counterfactual/assignment_history_audit.py` | 46,407 | `6e230aef8be3e946fe957f92f7374cd90113bc1aee6510191e947520747bb7ed` |
| `experiments/temporal_eligibility_counterfactual/temporal_eligibility.py` | 15,268 | `7639609399968fd74c36046118b550abc33fdfdc227223f41bed49005efef3fb` |
| `data/mozilla_firefox/mozilla_firefox.csv` | 3,190,571 | `f35a5286b60cd054ddd6d17cfb7268d442d9113fa1a371b0e33d07d616bd0272` |
| `data/mozilla_core/mozilla_core.csv` | 16,899,753 | `d1361e2af69e4c260d44551e7a00d200a2701e0cf9299c3bd75bc117c53ea2fe` |
| `data/thunderbird/thunderbird.csv` | 1,127,411 | `04a31b122021c21323619f6c5063a23eac1b1a6bba4f871decf410710aa7d432` |
| `msr_raw_assigned_to.json` *(external archive, path redacted)* | 35,294,414 | `9564fae898263704ee53973a6ff76a801afef224243ccc0a60f637ee92127ac2` |
| `msr_raw_resolution.json` *(external archive, path redacted)* | 40,768,511 | `70e6aa5678e0973ef65e71ffc4e27e077c1cb4c1d9050c151fbbe236027b6ca0` |
| `msr_raw_bug_status.json` *(external archive, path redacted)* | 54,999,263 | `0cd856ac8657399613479c62239d1815a8edefcd78ef0f6db9d0a62d5657f0c6` |
| `msr_raw_reports.json` *(external archive, path redacted)* | 42,232,157 | `4de16a5a73597307eaa45cae8807008848f9a98880b74e41aa0c9cdb6ef7b158` |
| **Output:** `experiments/temporal_eligibility_counterfactual/assignment_history_audit.json` | 32,877 | `a288e54c87c4892f45636d4ac37902e9f363b9fa9a1cd693ffccf933e565b47c` |
