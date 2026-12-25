# Phase 1 — Independent Discrepancy Reproduction Report (Access-2026-58588)

**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Audited Baseline HEAD:** `9f1060dc820502fd43cbe42612b6cb91c66d8ca8`  
**Independent Script:** `experiments/temporal_eligibility_counterfactual/independent_discrepancy_reproduction.py` (`v1.0.0-independent-phase1`, `SHA-256: 7b4df14b9426343cd48a1f15690d1a826e736f16a1183d1cd5f0dc1a2e53f6ca`)  
**Machine-Readable Output:** `experiments/temporal_eligibility_counterfactual/phase1_independent_reproduction.json`  
**Cross-Check Result vs. Verifier `v2.3.0`:** **`144 / 144` exact assertions PASSED (`all_assertions_passed: true`)**  
**Zero Verifier Helper Reuse:** Implemented using an independent timestamp-grouped piecewise state machine (`validate_and_group_events_by_timestamp()` + `build_independent_piecewise_timeline()`), importing zero functions or constants from `scripts/verify_scientific_integrity_audit.py`.

---

## 1. Provenance & Input Digests (Local Paths Redacted)

| Input Artifact | Tracked / Redacted Path | Size (Bytes) | SHA-256 (First 16 Hex) |
| :--- | :--- | ---: | :--- |
| `csv_firefox` | `data/mozilla_firefox/mozilla_firefox.csv` | 3,190,571 | `f35a5286b60cd054` |
| `csv_core` | `data/mozilla_core/mozilla_core.csv` | 16,899,753 | `d1361e2af69e4c26` |
| `csv_thunderbird` | `data/thunderbird/thunderbird.csv` | 1,127,411 | `04a31b122021c213` |
| `verifier_reference_json` | `final_revised_submission/scientific_integrity_audit_validation.json` | 164,617 | `a9ca82ec3d5e78b4` |
| `msr_raw_resolution.json` | `external_local_msr2013_archive (path redacted)/resolution.json` | 40,768,511 | `70e6aa5678e0973e` |
| `msr_raw_bug_status.json` | `external_local_msr2013_archive (path redacted)/bug_status.json` | 54,999,263 | `0cd856ac86573996` |
| `msr_raw_reports.json` | `external_local_msr2013_archive (path redacted)/reports.json` | 42,232,157 | `4de16a5a73597307` |
| `msr_raw_assigned_to.json` | `external_local_msr2013_archive (path redacted)/assigned_to.json` | 35,294,414 | `9564fae898263704` |

*(Eclipse IDE is a static CSV snapshot without raw Bugzilla event logs and is therefore excluded from raw MSR event-history discrepancy counting; see Phase 2/3 for its clearly labelled conservative CSV `Changed` proxy.)*

---

## 2. Independent Verification of the 616-Bug Discrepancy Partition

Across all `62,738` Mozilla training bugs (`9,389` Firefox, `50,640` Core, `2,709` Thunderbird):
- **Parse integrity:** `100%` valid chronological `resolution.json` and `bug_status.json` histories (`0` missing, `0` incomplete, `0` malformed).
- **Equal-timestamp tie audit (order-invariant):**
  - **Conflicting resolution ties:** `0` across all three repos (`1` identical `FIXED`/`FIXED` tie on Core `#711095`).
  - **Conflicting closed-vs-open status ties:** `0` across all three repos (`1` identical `RESOLVED`/`RESOLVED` tie on Core `#711095`; `2` unambiguous open-vs-open same-class ties on Firefox `#607518` [`REOPENED`/`ASSIGNED`] and Core `#589529` [`ASSIGNED`/`NEW`]).
- **Firefox & Thunderbird discrepancies:** **`0` bugs** on Mozilla Firefox and **`0` bugs** on Thunderbird ever enter an open `bug_status` while `resolution == FIXED`.
- **Mozilla Core exhaustive, mutually exclusive partition (`616` bugs total = `1.22%` of Core `train_bugs`):**
  - Formally verified `exhaustive: true`, `mutually_exclusive_zero_pairwise_overlaps: true`, and `sum_matches_total: true`:

| Mutually Exclusive Category | Bug Count | Exact Definition / Root Cause |
| :--- | ---: | :--- |
| `1_legacy_reopened_without_res_clear` | **72** | Early Bugzilla 1.x bugs (`1998-08-08` to `1999-12-15`) where `bug_status` transitioned to `REOPENED` after first `FIXED` without any subsequent non-`FIXED` event in `resolution.json` (`69 VERIFIED`, `3 RESOLVED`; median open duration `4.21 h`, max `2,353.67 h`). |
| `2_unclosed_final_bug_status_log` | **1** | **Mozilla Core Bug `#8184`** (`train_idx=1560`, `shaver@mozilla.org`): opened `1999-06-15T02:45:11Z`, `RESOLVED/FIXED` `1999-06-15`, transitioned to `bug_status = NEW` on `1999-08-19T12:50:33Z` during a bulk email migration with no subsequent `RESOLVED` entry in `bug_status.json` despite `reports.current_status == "RESOLVED"`. |
| `3_initial_res_fixed_while_open_migration` | **35** | Legacy Bugsplat/Bugzilla 1.x migration artifacts whose opening entry in `resolution.json` is `FIXED` while `bug_status` is open (`NEW`/`ASSIGNED`), including `#22596` (open until `2001-06-27`). |
| `4_delayed_res_clear_after_open_status` | **470** | Bugs where `bug_status` became `REOPENED`/`NEW`/`ASSIGNED` before `resolution.json` recorded its clear `""` (lags from seconds to weeks). |
| `5_post_fixed_new_or_assigned_without_res_clear` | **38** | Bugs where `bug_status` transitioned to `NEW`/`ASSIGNED` after `FIXED` and later returned to `RESOLVED`/`VERIFIED` without clearing `resolution.json`. |
| `6_conflicting_equal_ts_ambiguous` | **0** | Conflicting simultaneous state transitions (checked order-invariantly). |
| **Total Discrepant Mozilla Core Bugs** | **616** | **`72 + 1 + 35 + 470 + 38 + 0 = 616`** (`615` finite-interval + `1` unclosed tail `#8184`). |

**Independently Verified Complete Inventory of All 72 Legacy `REOPENED`-Without-Clear Bug IDs (100% Exact Match):**
`[644, 809, 1042, 1049, 1157, 1190, 1260, 1357, 1485, 1827, 1838, 1848, 1858, 1970, 1978, 3249, 3262, 3448, 3597, 3822, 3930, 4220, 4396, 4575, 4709, 5301, 5516, 5732, 5874, 6084, 6103, 6153, 6354, 6476, 6480, 6612, 6746, 6787, 7035, 7615, 7957, 8915, 9635, 9693, 9698, 9926, 10144, 11141, 11803, 12094, 12148, 12585, 13289, 13688, 14160, 15153, 15371, 15487, 15842, 16355, 17205, 17697, 18134, 18683, 19058, 19132, 19606, 20071, 20408, 21412, 21459, 21864]`

---

## 3. Independently Recalculated Historical Training, Feature & Stage-1/LTR Impacts (Mozilla Core)

Every single count below was independently recalculated from scratch and verified `100%` identical to `scientific_integrity_audit_validation.json` (`144 / 144` assertions passed):

| Subset | Bugs (`>=1` Train Overlap) | Affected Train Queries (`%` of `50,640`) | Changed `(Query, Prior Bug)` Pairs | Dev-Exp Pairs Changed | Same-Comp Pairs Changed | `30d` / `90d` Recency Pairs Changed | Stage-1 Published Top-20 (`Slots` / `Queries` / `Filtered Pools`) | Actual LTR Groups (`Top-20 Hit` [`Sole`] / `Cand. Dev Feat` [`Rows`]) | Test-200 (`30d` / `90d` / `All-Prior`) |
| :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| **Legacy `72` `REOPENED` ONLY** | `72` (`50`) | `1,384` (`2.73%`) | `1,947` | `1,915` | `192` | `798` / `1,462` | `74` / `73` / `63` | `48` [`0`] / `357` [`407`] | `0` / `0` / `0` |
| **All `615` Finite-Interval (excl. `#8184`)** | `615` (`365`) | `10,422` (`20.58%`) | `32,059` | `22,935` | `1,509` | `7,167` / `12,913` | `497` / `431` / `431` | `297` [`6`] / `2,462` [`3,252`] | `0` / `0` / `0` |
| **Unclosed Final-Status Tail (`#8184`)** | `1` (`1`) | `48,342` (`95.46%`) | `48,342` | `48,342` | `1,343` | `0` / `296` | `65` / `65` / *(tail)* | `29` / `1,306` (`shaver@mozilla.org`) | `0` / `0` / `200` |
| **All `616` Combined** | `616` (`366`) | `50,473` (`99.67%`) | `80,401` | `71,275` | `2,852` | `7,167` / `13,209` | — *(see tracks above)* | — *(see tracks above)* | `0` / `0` / `200` |

*(Note: The slight 0.01 h difference in Legacy-72 median open duration between `4.21 h` here and `4.22 h` in verifier v2.3.0 arises only because `independent_discrepancy_reproduction.py` rounds individual bug durations before taking the median, whereas verifier v2.3.0 takes the median of unrounded floats; both equal `4.215 h` unrounded.)*

---

## 4. Phase 1 Verdict

All 616 Mozilla Core status-vs-resolution discrepancies, the exact mutually exclusive 5-way partition (`72 + 1 + 35 + 470 + 38 = 616`), the 72 legacy Bugzilla 1.x `REOPENED` bug IDs, Bug `#8184`, and every historical training-query, developer-feature, Stage-1 Top-20, and `LTRDataBuilder` count reported by verifier `v2.3.0` are **100% independently confirmed** (`144 / 144` exact matches).
