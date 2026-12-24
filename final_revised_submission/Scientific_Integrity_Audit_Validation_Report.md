# Second-Stage Evidence Validation Report — Scientific Integrity Audit (Access-2026-58588)

**Manuscript Title:** *Hybrid Semantic Prototype Weighting and Learning-to-Rank for Automated Bug Assignment*  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Audited Source Snapshot:** `7c556c2b5d14dd1d39810eb78732c6d5c0d7df6a`  
**First-Stage Audit Report Commit:** `6cacd6f2698d7843d0e70257e061f7e23455d408`  
**Hardened As-of-Query Verifier & Clean Execution Snapshot:** `c84769dab0fc67cd64a6fad861682cfcca3adb08` (`working_tree_dirty: false`)  
**Verifier Version & SHA-256:** `2.1.0-as-of-query-fail-closed` (`63c048926cf91ac123cff10fcfacb0c55c44b878020e699a37fa166dcfab7b8a`)  
**Audited First-Stage Report SHA-256:** `72888a76bc51fc6e34603038955a945f6d5c531461284d98242686092ce22526`  
**Validation Date:** 2026-12-24  
**Validation Mode:** Strictly **Read-Only** toward all official scientific outputs (zero modifications to `Main_Manuscript.pdf`, `Highlighted_Manuscript.pdf`, `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `src/`, `data/`, or model checkpoints).

> **Provenance Note:** Both machine-readable validation JSONs (`scientific_integrity_audit_validation_public.json` and `scientific_integrity_audit_validation.json`) were generated against the **clean, uncommitted-free commit `c84769dab0fc67cd64a6fad861682cfcca3adb08`** (`working_tree_dirty: false`). The subsequent documentation/evidence commit adds only these two JSONs and updates this report without altering executable code, tests, or scientific artifacts.

---

## Executive Summary

This second-stage evidence validation independently audited every finding, numerical claim, line citation, statistical interpretation, and temporal-isolation statement in `final_revised_submission/Scientific_Integrity_Audit_Report.md` using a newly built, standalone, strictly read-only verification script (`scripts/verify_scientific_integrity_audit.py`) that emits full SHA-256-hashed, machine-readable results (`final_revised_submission/scientific_integrity_audit_validation.json`).

### Key Second-Stage Validation Outcomes

1. **Fail-Closed Programmatic Reproducibility (Dual-Mode & Regression-Tested):**
   - **Zero hardcoded confirmations:** Every structural gate (`required_tracked_inputs_integrity`, `dataset_fingerprint_integrity`, `temporal_isolation_code_path_audit`, `tables_and_pdf_parity_baseline`) and all `19` findings (`23` required gates total) derive their pass/fail status and explanation strictly from observed code-line matches, SHA-256 dataset fingerprints, canonical JSON assertions, `11/11` LaTeX table parity, and PDF-decimal parity. Any failed required gate exits nonzero (`exit code 1`).
   - **Public-Tracked-Only Mode** (`final_revised_submission/scientific_integrity_audit_validation_public.json`, zero local machine paths, zero private data): Executed cleanly at commit `c84769d` (`working_tree_dirty: false`), `23/23` required gates PASSED, `47` tracked repository inputs hashed, `11/11` LaTeX tables exact match, `0` missing PDF decimals, while marking `4` optional/unverifiable checks (`C-1` as-of-query MSR `FIXED`, `C-1` Stage-1 recall, `C-2` MSR mutations, and `Eclipse` raw Bugzilla log) explicitly conditional/unverified.
   - **Full Local MSR 2013 Mode** (`final_revised_submission/scientific_integrity_audit_validation.json`, local path redacted as `external_local_msr2013_archive (path redacted)`): Executed cleanly at commit `c84769d` (`working_tree_dirty: false`), `23/23` required gates PASSED, `54` inputs hashed (`47` tracked + `7` local MSR JSONs; restricted raw data never committed), `0` missing/incomplete/malformed resolution histories, `0` silent CSV `Changed` fallbacks, `100%` CSV-verified final `Assignee` matches across all `63,338` clean Mozilla bugs, full chronological **as-of-query resolution-state replay** (`latest(when < query_ts) == FIXED`) accounting for `5,809` reopening histories across both 30d/90d windows and Stage-1 `Recall@20`, and `100%` timestamp-verified post-opening mutations (`last_when > reports.opening`) across all four fields (`Component`, `Product`, `Severity`, `Summary`), leaving only `Eclipse IDE` raw Bugzilla activity history unverified (`1` conditional item).
   - **Fail-Closed Regression Suite & CI Integration:** Expanded `scripts/test_verify_scientific_integrity_audit.py` to **`11/11` tests passing** proving nonzero exit codes on missing required files, modified source lines, tampered dataset fingerprint hashes, tampered LaTeX tables, tampered quantitative counts (`52` vs. `53` Eclipse diffs), explicitly supplied missing `--msr-dir`, injected `M-6` fold boundary crossings (`causes_data_leakage` strictly derived), synthetic missing/incomplete/malformed histories and mismatched CSV assignees (`C-1`), synthetic non-post-opening/unverified-assignee mutations (`C-2`), local path leaks, all 6 synthetic as-of-query reopening/boundary/malformed resolution scenarios, and Stage-1 retrieval diagnostics using identical as-of-query resolution logic. Integrated both public-mode audit verification and the 11-test regression suite into `.github/workflows/ci.yml`.
2. **Temporal-Isolation Documentation Reconciled (`C-1`):**
   - Established the exact code-path boundary between **Condition A: strict opening-time isolation (`created_at < query_ts`)** and **Condition B: strict completion-time isolation (`resolved_at < query_ts` or `closed_at < query_ts`)**.
   - Confirmed that `strict_timestamp_isolation_verified: true` in `results/canonical_results.json` and the temporal regression tests in `test_model.py` (`73/73` at commit `2026-12-23`, expanded to `153 passed / 7 skipped / 160 total` in CI) certify **Condition A everywhere and Condition B exclusively for `fix_time` (`FT_d`)**. Notably, `test_model.py:529` explicitly discards `valid_indices`, `exp`, `ds`, and `comp_match` (`_, _, _ft_at_boundary, _, _ = ...`) when probing a `closed_at == query_ts` bug.
3. **Overstatements & Citation Precision Corrected in `Scientific_Integrity_Audit_Report.md`:**
   - **`M-3`:** Removed the overstatement `"conceals"` (Section V-B p. 12 and Table 16B already report Alkhazi `[Hybrid Pool]`'s lead on 3/4 repositories, and Table 14 / Table 16B captions transparently label Panel B p-values as raw two-tailed `p_strat`). Distinguished transparent nominal significance ($m=1$: Thunderbird `p_strat = 0.0286`) from familywise Holm-Bonferroni control ($m=2$: `0.0572`, $m=3$: `0.0858`, $m=4$: `0.0572`; Core `< 0.0001` survives every family).
   - **`M-6`:** Explicitly separated **data leakage** (`0/20` folds have any train/test `created_at` boundary crossing; `causes_data_leakage = False`) from **correlated evaluation estimates** caused by Fold 5 overlapping the single-split `test_bugs` (`145–200 / 200`) and `val_bugs` (`200 / 200` on Eclipse/Firefox/Core) alongside sparse non-contiguous coverage (`4.92%` on Core).
   - **`M-4`:** Verified all `53` Eclipse DistilRoBERTa comparison diffs (`8` test + `8` cond. Stage-2 + `37` significance) and enumerated all **3** `0.01`-threshold crossings (`0` crossings of `0.05`), separating confirmed undisclosed training schedules from the *potential concern* of converged GPU transformer accuracy.
   - **Exact 1-Indexed Line Citations Fixed:** Corrected ~15 approximate line numbers across 11 source files plus `Full_Computational_Reproduction_Report.md` line **`94`** (previously mis-cited as line `77`).

---

## 1. Reproducible Read-Only Verification Pipeline & Input Provenance

### 1.1 Standalone Fail-Closed Verifier, Regression Suite & Dual Outputs

- **Verifier Script:** `scripts/verify_scientific_integrity_audit.py` (`v2.1.0-as-of-query-fail-closed`, `SHA-256: 63c048926cf91ac123cff10fcfacb0c55c44b878020e699a37fa166dcfab7b8a`)
- **Fail-Closed Regression Suite:** `scripts/test_verify_scientific_integrity_audit.py` (`11/11` passing on isolated temporary fixtures)
- **Public-Tracked-Only Validation JSON (Zero Local Paths / Zero Private Data):** `final_revised_submission/scientific_integrity_audit_validation_public.json`
- **Local-MSR Validation JSON (Path Redacted, SHA-256 Digests Preserved):** `final_revised_submission/scientific_integrity_audit_validation.json`
- **Privacy & Read-Only Guarantees:** Never writes to `data/`, `results/`, `tables/`, `figures/`, `models/`, or submission PDFs; refuses to emit JSON if any local Windows/POSIX home path leaks (`check_no_local_paths_in_text`); checks `git status --porcelain` *before* writing output and explicitly warns if the working tree is dirty.

| Execution Mode | Command | Snapshot (`dirty`) | Required Gates | Inputs Hashed | `C-1` / `C-2` Raw MSR Status | Conditional / Unverified Items |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| **Public Clone (CI & Public Artifact)** | `python scripts/verify_scientific_integrity_audit.py --no-msr --no-stage1-recall --output-json ...` | `c84769d` (`False`) | **23/23 PASS** (`EXIT=0`) | `47` (`47` tracked, `0` untracked) | `conditional_unavailable_raw_msr2013_not_supplied` | **4** (`C-1` MSR, `C-1` Stage-1, `C-2` MSR, Eclipse raw log) |
| **Full Local MSR 2013 Validation** | `python scripts/verify_scientific_integrity_audit.py --output-json ...` | `c84769d` (`False`) | **23/23 PASS** (`EXIT=0`) | `54` (`47` tracked, `7` redacted local MSR JSONs) | `verified_from_local_msr2013_json` (Mozilla); `unverified_no_raw_eclipse_activity_log` (Eclipse) | **1** (Eclipse raw Bugzilla activity log) |

### 1.2 Primary Input Inventory (SHA-256 Digest Extract)

All `54` hashed inputs (4 CSV datasets, `dataset_fingerprint_manifest.json`, 13 audit/result/PDF artifacts, 13 source/test scripts, 11 `tables/*.tex`, 5 `figures/*.pdf`, and 7 optional local raw MSR 2013 JSONs labeled `external_local_msr2013_archive (path redacted)/<file>`) are recorded under `input_inventory_sha256` (with the public JSON containing strictly the `47` tracked repository inputs). Key digests:

| Input Label | Path / Redacted Label | Tracked in Git | Size (Bytes) | SHA-256 (First 16 Hex) |
| :--- | :--- | :---: | ---: | :--- |
| `verifier_script` | `scripts/verify_scientific_integrity_audit.py` | Yes | 121,970 | `63c048926cf91ac1` |
| `audit_report_md` | `final_revised_submission/Scientific_Integrity_Audit_Report.md` | Yes | 59,170 | `72888a76bc51fc6e` |
| `csv_eclipse` | `data/eclipse/final dataset for work ecllipse.csv` | Yes | 3,331,086 | `dc1d7ad8fe1556b9` |
| `csv_firefox` | `data/mozilla_firefox/mozilla_firefox.csv` | Yes | 3,190,571 | `f35a5286b60cd054` |
| `csv_core` | `data/mozilla_core/mozilla_core.csv` | Yes | 16,899,753 | `d1361e2af69e4c26` |
| `csv_thunderbird` | `data/thunderbird/thunderbird.csv` | Yes | 1,127,411 | `04a31b122021c213` |
| `canonical_results` | `results/canonical_results.json` | Yes | 825,838 | `b9c6caac80751a85` |
| `reproduced_canonical_results` | `final_revised_submission/repro_evidence_0af7aba/reproduced_canonical_results.json` | Yes | 805,373 | `ff0cf8b806ef7da3` |
| `json_comparison_report` | `final_revised_submission/repro_evidence_0af7aba/json_comparison_report.json` | Yes | 6,750,531 | `c4a8901da75c6da6` |
| `main_manuscript_pdf` | `final_revised_submission/Main_Manuscript.pdf` | Yes | 1,044,976 | `8b1ae553b82f56a8` |
| `highlighted_manuscript_pdf` | `final_revised_submission/Highlighted_Manuscript.pdf` | Yes | 1,048,658 | `4f379247f70e8fce` |
| `msr_raw_resolution.json` | `external_local_msr2013_archive (path redacted)/resolution.json` | **No** (local only) | 40,768,511 | `70e6aa5678e0973e` |
| `msr_raw_assigned_to.json` | `external_local_msr2013_archive (path redacted)/assigned_to.json` | **No** (local only) | 35,294,414 | `9564fae898263704` |
| `msr_raw_reports.json` | `external_local_msr2013_archive (path redacted)/reports.json` | **No** (local only) | 42,232,157 | `4de16a5a73597307` |
| `msr_raw_component.json` | `external_local_msr2013_archive (path redacted)/component.json` | **No** (local only) | 31,838,403 | `8e6a45cb0aaa9d05` |
| `msr_raw_product.json` | `external_local_msr2013_archive (path redacted)/product.json` | **No** (local only) | 25,284,751 | `c5b02cf7f20f90c4` |
| `msr_raw_severity.json` | `external_local_msr2013_archive (path redacted)/severity.json` | **No** (local only) | 25,404,352 | `6a62b259ba0cd208` |
| `msr_raw_short_desc.json` | `external_local_msr2013_archive (path redacted)/short_desc.json` | **No** (local only) | 54,747,173 | `f1ab3ce0339ea020` |

---

## 2. Reconciliation of Existing Temporal-Isolation Documentation

### 2.1 Formal Distinction: Condition A vs. Condition B

Prior audit documents conflated two mathematically distinct temporal conditions:

- **Condition A — Strict Opening-Time Isolation (`created_at(h) < t(B_new)`):**
  Ensures that no bug opened simultaneously with or after the query bug (`created_at >= query_ts`) can enter Stage-1 similarity retrieval or developer historical attributes, eliminating self-retrieval and equal-timestamp bug-ID ordering artifacts (such as the 7 duplicate-opening groups in Mozilla Core). **Crucially, Condition A allows a historical bug `h` opened before `t(B_new)` to be indexed with its eventual `FIXED` resolver even when `h` was still open, unassigned, or unresolved at `t(B_new)`.**
- **Condition B — Strict Completion-Time Isolation (`resolved_at(h) < t(B_new)` or justified `closed_at(h) < t(B_new)`):**
  Ensures that a historical bug `h` enters Stage-1 retrieval, candidate-pool resolver mappings, experience/domain counts, recency windows, and fix-time averages **only after its resolution/assignment outcome was actually observable prior to `t(B_new)`**. Using exact `Resolution == FIXED` timestamps (`resolved_at`, available in raw MSR 2013 `resolution.json`) avoids over-filtering post-fix `VERIFIED` edits, whereas CSV `Changed` (`closed_at`, the only closure proxy in static Eclipse CSV) provides a conservative upper bound.

### 2.2 Exact Code-Path & Regression-Test Enforcement Matrix

Every temporal lookup in the codebase and regression suite was verified line-by-line:

| Subsystem / Feature | Exact Code Path & 1-Indexed Line(s) | Enforces Condition A (`created_at < query_ts`)? | Enforces Condition B (`closed_at / resolved_at < query_ts`)? | Covered by `test_model.py`? |
| :--- | :--- | :---: | :---: | :--- |
| **Stage-1 Retrieval (Assigner)** | `src/models/assigner.py:617, 787` | **Yes** (`_hist_created_arr >= query_ts`) | **No** | Cond. A only (L683–688, L726) |
| **Stage-1 Retrieval (LTR Builder)** | `src/models/ltr_data_builder.py:105` | **Yes** (`hist_created >= bug.created_at`) | **No** | Cond. A only (L701) |
| **Stage-1 Retrieval (Eval Pipeline)** | `scripts/run_all_experiments.py:194` | **Yes** (`_hist_created_arr >= bug.created_at`) | **No** | Cond. A only (L687) |
| **Stage-1 Retrieval (Alkhazi)** | `src/models/alkhazi_ltr.py:278, 329` | **Yes** (`_train_created_arr >= bug.created_at`) | **No** | Cond. A only (L703, L710) |
| **`experience`, `valid_indices`, `knn_aff`, `sim_max`** | `src/models/assigner.py:469` | **Yes** (`searchsorted(_dev_created_arr, query_ts, "left")`) | **No** | Cond. A only (L690, L693); **ignored at L529** |
| **`domain_skill`, `component_match`** | `src/models/assigner.py:489` | **Yes** (`searchsorted(first_comp_ts_sorted, query_ts, "left")`) | **No** | Cond. A only (L690, L693); **ignored at L529** |
| **`recent_activity_30d/90d`, `recency_days`** | `src/models/assigner.py:517` | **Yes** (`searchsorted(_dev_created_arr, query_ts, "left")`) | **No** | Cond. A only (L696, L698) |
| **Alkhazi `exp`, `comp/prod`, `30d/90d`, `recency`** | `src/models/alkhazi_ltr.py:179, 219` | **Yes** (`searchsorted(..., query_ts, "left")`) | **No** | Cond. A only (L718) |
| **Fix Time (`FT_d` / `mean_fix_time`)** | `src/models/assigner.py:481`<br>`src/models/alkhazi_ltr.py:231` | Implicit (`created_at <= closed_at`) | **Yes — `closed_at < query_ts` ONLY HERE** | **Cond. B verified ONLY for `fix_time`** (L529–534) |

**Forensic Evidence from `test_model.py:521–534` and `683–727`:**
- In `test_model.py:521–534`, historical bug `id=2` has `created_at=1200.0` and `closed_at=2000.0` while `_t_query` has `created_at=2000.0`. Line 529 calls `_, _, _ft_at_boundary, _, _ = _t_assigner._get_temporal_stats(_t_dev, _t_query, bug_idx=None)` — **explicitly discarding** `valid_indices` (which includes `id=2`), `exp` (`2.0`), `ds`, and `comp_match`, and asserting only `_ft_at_boundary == 10.0`.
- All 12 `Equal-TS` tests (`test_model.py:683–727`, evolved from the 10 tests cited when `Temporal_Isolation_Audit.md` recorded `73/73` passing tests on `2026-12-23`) use `b_early(created=1000, closed=1500)` and equal-opening queries at `t=2000`, so they verify **Condition A (`created_at < query_ts`) invariance under bug-ID permutation** and never construct an open-at-query historical bug (`created_at < query_ts <= closed_at`) for retrieval, counts, or recency.

### 2.3 Artifact-by-Artifact Documentation Reconciliation

| Prior Document / Field | What It Accurately Established | Where Its Scope Was Over-Generalized or Ambiguous | Reconciled Accurate Interpretation |
| :--- | :--- | :--- | :--- |
| **`Temporal_Isolation_Audit.md`** | Correctly scanned all 4 cleaned CSVs for duplicate `created_at` groups (`0, 0, 7, 0`), fixed row-index `bug_idx` cutoffs (`sims[bug_idx:] = -1.0`), and documented exact Mozilla Core impact (`qidx=26`, `bug_id=686`). | Opening scope line (`"strict chronological isolation (t(h) < t(B_new) and closed_at(h) < t(B_new)) across... all candidate-retrieval paths, and all historical developer feature calculations"`) overstates Condition B coverage. | Certifies **Condition A (`created_at < query_ts`) across all paths** + **Condition B (`closed_at < query_ts`) for `fix_time` only**. Does **not** prove completion-time isolation for retrieval, experience/domain counts, or recency. |
| **`Technical_Audit_Report.md`** | Accurately summarizes the equal-`created_at` fix, `73/73` test run on `2026-12-23`, validation-split Table 11 integrity, `48/48` live DOI check, and `.gitignore` `/models/` fix. | Scope line repeats `created_at < query_ts and closed_at < query_ts` without scoping `closed_at < query_ts` strictly to `fix_time`. | Same scoping clarification: equal-`created_at` fixes do not prevent unclosed historical bugs (`created_at < query_ts <= fixed_at`) from entering candidate pools or recency counts. |
| **`Claim_to_Manuscript_Evidence_Map.md`** | Accurately maps Response-to-Reviewers claims to exact manuscript tables and `canonical_results.json` values. | Row `R3 C1–C8` cites `t(h) < t(B_new)` (`73/73` tests) as verifying strict temporal isolation without flagging the opening-time vs. completion-time gap (`C-1`) or `parse_msr2013.py` post-triage fields (`C-2`). | Maps numerical and structural parity accurately, but does **not** certify completion-time (`resolved_at < query_ts`) or submission-time initial-field (`sorted_history[0]`) isolation. |
| **`results/canonical_results.json`<br>`strict_timestamp_isolation_verified: true`** | Records per-dataset audit notes (`Eclipse`: rerun after `closed_at < query_ts` fix; `Core`: rerun after `created_at < query_ts` fix; `Firefox`/`Thunderbird`: `0` duplicate `created_at` and `0` equal-`closed_at` queries). | The boolean name `strict_timestamp_isolation_verified` could be misread by external readers as certifying full completion-time (`resolved_at < query_ts`) and triage-time input isolation. | **Canonical meaning (read-only clarification; JSON left untouched):** Certifies strictly that (1) equal/future opening timestamps (`created_at >= query_ts`) are excluded via timestamp cutoffs (eliminating row-order artifacts), and (2) `closed_at == query_ts` is excluded from `fix_time`. It does **not** certify `resolved_at < query_ts` on Stage-1 retrieval/counts/recency (`C-1`) or initial-field parsing (`C-2`). |

### 2.4 Tracked-CSV vs. Local-MSR Evidence Separation for `C-1` and `C-2`

To guarantee zero ambiguity about what an external public-clone reviewer can reproduce vs. what requires the local MSR 2013 JSON archive:

| Finding | Evidence Layer | Reproducible From Public Git Clone Alone? | Verified Numerators / Denominators & Filtering Condition |
| :--- | :--- | :---: | :--- |
| **`C-1`** | **Code-path audit** (`assigner.py:469,481,489,517,617,787`, `ltr_data_builder.py:105`, `alkhazi_ltr.py:179,219,231,278,329`, `run_all_experiments.py:194`) | **Yes (100%)** | Confirmed `closed_at < query_ts` applies solely to `fix_time`. |
| **`C-1`** | **Tracked CSV `Changed >= query_ts` unclosed rates** (`data/*.csv`) | **Yes (100%)** | Prior-30d test pairs with `closed_at >= query_ts`: Eclipse `72/128` (`56.25%`), Firefox `5,659/11,745` (`48.18%`), Core `12,156/69,808` (`17.41%`), Thunderbird `522/1,527` (`34.18%`). Prior-90d: `455/1,438` (`31.64%`), `12,972/64,526` (`20.10%`), `20,934/289,330` (`7.24%`), `2,213/12,448` (`17.78%`). Train unclosed at `T_split`: `103/9,362` (`1.10%`), `195/9,389` (`2.08%`), `285/50,640` (`0.56%`), `89/2,709` (`3.29%`). LTR 500-bug sample mean unclosed: `11.94%`, `14.42%`, `13.44%`, `22.64%`. |
| **`C-1`** | **As-of-query Mozilla `resolution.json` state replay & CSV-verified final-assignee timestamps** (`resolution.json`, `assigned_to.json`, zero silent CSV `Changed` fallback) | **Conditional on local raw MSR 2013 JSONs** (Eclipse **unverified**) | **Training provenance (`62,738` bugs):** `100%` valid resolution histories (`0` missing/incomplete/malformed, `0` silent CSV `Changed` fallbacks) and `100%` CSV `Assignee` matches (`0` mismatched). Reopening histories (`FIXED` -> non-`FIXED`): Firefox `904` (`9.63%`), Core `4,723` (`9.33%`), Thunderbird `182` (`6.72%`; total `5,809`). Prior-30d not-`FIXED` as-of-query / CSV-verified future assignee: Firefox `4,774/11,745` (`40.65%`) / `3,653/11,745` (`31.10%`); Core `11,371/69,808` (`16.29%`) / `3,632/69,808` (`5.20%`); Thunderbird `475/1,527` (`31.11%`) / `337/1,527` (`22.07%`). Prior-90d not-`FIXED` as-of-query: Firefox `10,137/64,526` (`15.71%`), Core `18,182/289,330` (`6.28%`), Thunderbird `2,065/12,448` (`16.59%`). |
| **`C-1`** | **Stage-1 Top-20 `Recall@20` drop** (read-only embedding caches + local MSR, identical as-of-query replay) | **Conditional on local caches + raw MSR 2013** | Kept strictly separated into `conservative_csv_changed_basis` vs. `exact_msr_as_of_query_fixed_basis` (`0` excluded invalid histories). Queries with $\ge 1$ not-`FIXED` bug in Top-20: Firefox `72/200` (`36.0%`; `117/4,000` slots; `37/200` future assignee), Core `32/200` (`16.0%`; `42/4,000` slots; `12/200`), Thunderbird `59/200` (`29.5%`; `85/4,000` slots; `50/200`), Eclipse (`closed_at >= t`) `37/200` (`18.5%`). Strict as-of-query `R@20`: Firefox `63.00% -> 60.00%` (`-3.00 pp`), Thunderbird `63.50% -> 61.50%` (`-2.00 pp`), Core `53.50% -> 53.50%` (`0.00 pp`); conservative CSV `closed_at < t` Eclipse: `49.00% -> 45.50%` (`-3.50 pp`). |
| **`C-2`** | **Code defect** (`scripts/parse_msr2013.py:43-53, 94-97`) | **Yes (100%)** | `get_latest_value()` (`sorted_history[-1]`) extracts final post-triage `Product`, `Component`, `Severity`, and `Summary`. |
| **`C-2`** | **Timestamp-validated empirical post-opening mutation rates** (`component.json`, `product.json`, `severity.json`, `short_desc.json`, `assigned_to.json`, `reports.json`) | **Conditional on local raw MSR 2013 JSONs** (Eclipse **unverified**) | Across all `63,338` Mozilla bugs (`9,589` Firefox, `50,840` Core, `2,909` Thunderbird): `0` missing/incomplete histories, `0` missing `reports.opening`, `100%` `assigned_to[-1] == CSV Assignee`, and `0` first-to-final differences with `last_when <= opening` (so `first_to_final_diff == verified_post_opening_mutation` on all 4 fields). **Firefox** (`9,589` / `200`): Component `2,494` (`26.01%`; `1,617`=`16.86%` >= ver. assign) / `18` (`9.00%`; `8`=`4.00%`), Product `412` (`4.30%`; `188`=`1.96%`) / `3` (`1.50%`; `2`=`1.00%`), Severity `816` (`8.51%`; `270`=`2.82%`) / `2` (`1.00%`; `1`=`0.50%`), Summary `2,832` (`29.53%`; `1,325`=`13.82%`) / `39` (`19.50%`; `17`=`8.50%`). **Core** (`50,840` / `200`): Component `13,765` (`27.08%`; `6,095`=`11.99%`) / `20` (`10.00%`; `5`=`2.50%`), Product `5,032` (`9.90%`; `1,317`=`2.59%`) / `12` (`6.00%`; `3`=`1.50%`), Severity `5,109` (`10.05%`; `1,849`=`3.64%`) / `10` (`5.00%`; `2`=`1.00%`), Summary `15,031` (`29.57%`; `7,348`=`14.45%`) / `33` (`16.50%`; `15`=`7.50%`). **Thunderbird** (`2,909` / `200`): Component `385` (`13.23%`; `95`=`3.27%`) / `16` (`8.00%`; `3`=`1.50%`), Product `95` (`3.27%`; `37`=`1.27%`) / `3` (`1.50%`; `2`=`1.00%`), Severity `345` (`11.86%`; `79`=`2.72%`) / `16` (`8.00%`; `6`=`3.00%`), Summary `845` (`29.05%`; `368`=`12.65%`) / `29` (`14.50%`; `9`=`4.50%`). |

### 2.5 As-of-Query Resolution-State Replay Recalculation vs. Prior Last-`FIXED` Estimate (`431aace`)

Previously (`431aace`), `verify_scientific_integrity_audit.py` extracted a single scalar timestamp (`last_fixed_ts`) per bug. Under `v2.1.0-as-of-query-fail-closed`, both the 30d/90d leakage statistics and Stage-1 `Recall@20` diagnostics replay the chronologically sorted `resolution.json` timeline strictly before `query_ts` (`when < query_ts`) and mark a bug eligible iff the latest observable state before `query_ts` is `"FIXED"`:

| Repository (`train_bugs`) | Bugs w/ Reopening Histories (`FIXED` -> non-`FIXED`) | Prior-30d Not-`FIXED`: Prior Scalar -> **As-of-Query** (Changed Pairs, $\Delta$) | Prior-90d Not-`FIXED`: Prior Scalar -> **As-of-Query** (Changed Pairs, $\Delta$) | Stage-1 Top-20 Not-`FIXED` Slots / Queries (Changed Slots) | Stage-1 Strict `Recall@20` ($\Delta$ vs. Published) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Mozilla Firefox** (`9,389`) | **`904`** (`9.63%`) | `4,896` (`41.69%`) -> **`4,774` (`40.65%`)** (`122` pairs, `-1.04 pp`) | `10,291` (`15.95%`) -> **`10,137` (`15.71%`)** (`154` pairs, `-0.24 pp`) | `125 -> 117 / 4,000` (`2.93%`); `76 -> 72 / 200` (`36.0%`) (**`8` slots**) | `120 / 200` (**`60.00%`**, **`-3.00 pp`**; unchanged) |
| **Mozilla Core** (`50,640`) | **`4,723`** (`9.33%`) | `11,450` (`16.40%`) -> **`11,371` (`16.29%`)** (`79` pairs, `-0.11 pp`) | `18,498` (`6.39%`) -> **`18,182` (`6.28%`)** (`316` pairs, `-0.11 pp`) | `43 -> 42 / 4,000` (`1.05%`); `33 -> 32 / 200` (`16.0%`) (**`1` slot**) | `107 / 200` (**`53.50%`**, **`0.00 pp`**; unchanged) |
| **Thunderbird** (`2,709`) | **`182`** (`6.72%`) | `522` (`34.18%`) -> **`475` (`31.11%`)** (`47` pairs, `-3.07 pp`) | `2,126` (`17.08%`) -> **`2,065` (`16.59%`)** (`61` pairs, `-0.49 pp`) | `85 -> 85 / 4,000` (`2.12%`); `59 -> 59 / 200` (`29.5%`) (`0` slots) | `123 / 200` (**`61.50%`**, **`-2.00 pp`**; unchanged) |
| **Eclipse IDE** (`9,362`) | *Unverified (static CSV)* | *Unverified* (CSV `Changed`: `56.25%`) | *Unverified* (CSV `Changed`: `31.64%`) | *Unverified* (CSV `Changed`: `37/200` = `18.5%`) | *Unverified* (CSV `closed_at < t`: `45.50%`, `-3.50 pp`) |

- **Why all real-dataset shifts moved from `old_ineligible -> new_eligible` (`248` prior-30d pairs, `531` prior-90d pairs, `9` Stage-1 slots; `0` `old_eligible -> new_ineligible`):** Every cleaned training bug ends in `Resolution == FIXED`, so its final event in `resolution.json` is `FIXED`. When a bug was `FIXED` before `query_ts`, reopened *after* `query_ts`, and re-fixed later, the scalar `last_fixed_ts` approximation had wrongly treated it as not yet fixed at `query_ts`.
- **Legacy Bugzilla 1.x Limitation Note:** Across `72` early-1998/1999 Mozilla Core bugs (`0` in Firefox or Thunderbird; all ~12+ years before the 2012 test split), legacy Bugzilla 1.x recorded `REOPENED` in `bug_status.json` without clearing `resolution.json`. None fall inside the 2012 test 30d/90d windows, but full historical LTR replay on 1998–1999 Core bugs should cross-check `bug_status.json` alongside `resolution.json`.

---

## 3. Reassessment of Statistical & Cross-Validation Findings (`M-3`, `M-6`, `M-4`)

### 3.1 `M-3` Reassessment: Alkhazi `[Hybrid Pool]` Omission & Panel B Multiple-Comparison Scope

- **Overstatement Identified & Corrected:** The first-stage report stated that omitting `Alkhazi [Hybrid Pool]` from Tables 14–16A *"conceals the top-performing 5-fold CV baseline"*. Second-stage verification of `Main_Manuscript.pdf` Section V-B (p. 12), `tables/tab_temporal_cv.tex`, and `tables/tab_cv_significance.tex` confirmed that:
  1. **Transparent disclosure exists in Section V-B and Table 16 Panel B:** The manuscript explicitly reports that `Alkhazi [Hybrid Pool]` outperforms `Hybrid SPW + LTR + Recency` on 3/4 repositories (`Eclipse -0.0397`, `Firefox -0.0137`, `Core -0.0148`) and ties on Thunderbird (`+0.0004`, `p_strat = 0.9571`).
  2. **Captions explicitly label raw `p_strat`:** Both `tab_cv_significance.tex` (`"raw two-tailed $p_{\mathrm{strat}}$"`) and `tab_temporal_cv.tex` (`"raw fold-stratified $p_{\mathrm{strat}}$"`) explicitly state that `+Recency` / Panel B p-values are unadjusted nominal fold-stratified p-values, NOT Holm-adjusted.
- **What Remains Strictly Confirmed (Nuanced Finding):**
  1. **Omission from Primary CV Tables (Tables 14, 15, 16A):** `Alkhazi [Hybrid Pool]` is already computed across all 5 folds in `canonical_results.json` and achieves the highest 5-fold CV Top-1 and MRR overall (`Eclipse 40.17%/0.5084`, `Firefox 20.75%/0.2825`, `Core 27.64%/0.3588`, `Thunderbird 24.69%/0.3401`), beating recency-free `Hybrid SPW + LTR` on **4/4 repositories** (`∆MRR = -0.0263` Eclipse, `-0.0311` Firefox, `-0.0543` Core, all `p_strat < 0.0001`; `-0.0015` Thunderbird, `p_strat = 0.8629`). Its absolute per-fold/mean CV values and direct LTR comparison are omitted from Tables 14, 15, and 16A, and it is excluded from `cv_holm_keys` (`scripts/run_all_experiments.py:946`).
  2. **Header Ambiguity in Table 14:** Table 14 prints `+Recency`'s raw `p_strat` inside a column headed `$p_{\mathrm{holm}}$ (vs. LTR)` (clarified only in the caption).
  3. **Nominal ($m=1$) vs. Familywise Holm ($m \ge 2$) Scope for Thunderbird `p_strat = 0.0286`:**

| Comparison Family Definition | Family Size ($m$) | Thunderbird `+Recency` vs. `Alkhazi [TF-IDF]` MRR $p$-Value | Mozilla Core `+Recency` vs. `Alkhazi [TF-IDF]` MRR $p$-Value | Survives $\alpha = 0.05$ on Thunderbird? |
| :--- | :---: | :---: | :---: | :---: |
| **Nominal pre-planned single pairwise test** (as transparently labeled in Table 16B caption) | `1` | `0.0286` (raw `p_strat`) | `< 0.0001` | Yes (nominal only) |
| **Holm-Bonferroni within-repo Alkhazi comparators** (`TF-IDF` + `Hybrid` pools) | `2` | **`0.0572`** | `< 0.0001` | **No** |
| **Holm-Bonferroni within-repo Panel B** (`LTR`, `Alkhazi TF-IDF`, `Alkhazi Hybrid`) | `3` | **`0.0858`** | `< 0.0001` | **No** |
| **Holm-Bonferroni cross-repo 4-dataset family** (`+Recency` vs. `Alkhazi TF-IDF` across 4 repos) | `4` | **`0.0572`** | `< 0.0001` | **No** (Core survives) |

**Conclusion for `M-3`:** `Scientific_Integrity_Audit_Report.md` has been refined to remove `"conceals"`, credit the transparent caption labeling, and frame Thunderbird's `0.0286` precisely as a **nominal-vs-familywise inference tension** alongside the omission of `Alkhazi [Hybrid Pool]`'s CV rows from Tables 14–16A.

---

### 3.2 `M-6` Reassessment: Exact 20-Fold CV Index Ranges, Gaps, Overlaps & No-Leakage Confirmation

Verified programmatically from `scripts/run_all_experiments.py:554–565` (`fold_size = N // 5`, `test_per_fold = min(500, max(100, fold_size // 4))`, `f_start = f_idx * fold_size - test_per_fold`):

| Repository (`N`, `fs`, `tpf`) | Coverage (`5×tpf / N`) | Inter-Fold Untested Gap | Trailing Untested | Single-Split `val_200` / `test_200` Ranges | Fold 1–4 Test Ranges (0 Overlap w/ Val/Test) | Fold 5 Train / Test Ranges | Fold 5 Overlap w/ `val_200` | Fold 5 Overlap w/ `test_200` | Train/Test `created_at` Boundary Crossings (All 5 Folds) |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| **Eclipse IDE** (`9,562`, `1,912`, `478`) | **24.99%** (`2,390`) | `1,434` bugs | `2` | `[9162:9362)` / `[9362:9562)` | `[1434:1912)`, `[3346:3824)`, `[5258:5736)`, `[7170:7648)` | `[0:9082)` / `[9082:9560)` | **200 / 200** | **198 / 200** | **0 / 5** |
| **Mozilla Firefox** (`9,589`, `1,917`, `479`) | **24.98%** (`2,395`) | `1,438` bugs | `4` | `[9189:9389)` / `[9389:9589)` | `[1438:1917)`, `[3355:3834)`, `[5272:5751)`, `[7189:7668)` | `[0:9106)` / `[9106:9585)` | **200 / 200** | **196 / 200** | **0 / 5** |
| **Mozilla Core** (`50,840`, `10,168`, `500`) | **4.92%** (`2,500`) | `9,668` bugs | `0` | `[50440:50640)` / `[50640:50840)` | `[9668:10168)`, `[19836:20336)`, `[30004:30504)`, `[40172:40672)` | `[0:50340)` / `[50340:50840)` | **200 / 200** | **200 / 200** | **0 / 5** |
| **Thunderbird** (`2,909`, `581`, `145`) | **24.92%** (`725`) | `436` bugs | `4` | `[2509:2709)` / `[2709:2909)` | `[436:581)`, `[1017:1162)`, `[1598:1743)`, `[2179:2324)` | `[0:2760)` / `[2760:2905)` | **0 / 200** | **145 / 200** | **0 / 5** |

**Critical Distinction (Not Conflated):**
- **Does `M-6` cause train/test data leakage?** **NO.** Across all `20` folds (`4 repos × 5 folds`), `0` training bugs have `created_at >= min(fold_test.created_at)`, and no fold test bug ever enters its own fold's training set (`causes_data_leakage = False`).
- **What does `M-6` actually cause?** **Correlated evaluation estimates** (`causes_correlated_eval_with_single_split = True`) because Fold 5 re-evaluates `72.5%–100%` of the single-split `test_bugs` and `100%` of `val_bugs` (on Eclipse/Firefox/Core), combined with **undisclosed non-contiguous sparse sampling** (`4.92%` of Mozilla Core across 5 `500`-bug probes separated by `9,668`-bug gaps). `Scientific_Integrity_Audit_Report.md` has been updated to make this distinction explicit.

---

### 3.3 `M-4` Reassessment: Exhaustive Reconciliation of All 53 Eclipse Diffs & Significance Markers

From `final_revised_submission/repro_evidence_0af7aba/json_comparison_report.json` (`20,495` total comparisons):
- **Total `deterministic_numeric_diff` entries:** **`53`** (`100%` in `datasets.Eclipse IDE.*`).
- **Exact section decomposition:** `8` (`single_split_test`) + `8` (`single_split_conditional_stage2`) + `37` (`single_split_significance`) = **`53`**.
- **Exhaustive Threshold-Crossing Audit (`0.01` and `0.05` across all 37 significance entries):** Exactly **3** p-values cross `0.01` and **0** cross `0.05`:

| Exact JSON Path (`datasets.Eclipse IDE.single_split_significance.*`) | Published (`canonical_results.json`) | Reproduced (`0af7aba`) | Threshold Crossed | Direction & Effect on Published Manuscript Markers / Claims |
| :--- | :---: | :---: | :---: | :--- |
| `DistilRoBERTa (Cand Space).paired_bootstrap.delta_mrr.p_value_holm_two_tailed` | `0.0036` (`<0.01`) | **`0.0114`** (`<0.05`) | **`0.01`** | **Weakens:** Changes Table 7 Eclipse marker from `^{\dagger\uparrow}` to `^{*\uparrow}` and refutes Section V-B's exact claim of `MRR p_holm < 0.01` on Eclipse (retains `< 0.05`). |
| `DistilRoBERTa (Full Pool).mcnemar.p_value_exact` | `0.0201` (`<0.05`) | **`0.0090`** (`<0.01`) | **`0.01`** | **Strengthens:** Updates Table 18 Eclipse Full-Pool McNemar exact p-value (`0.0201 -> 0.0090`); no Table 7 marker change (Table 7 marks MRR `p_holm`). |
| `DistilRoBERTa (Full Pool).paired_bootstrap.delta_top1_pp.p_value_two_tailed` | `0.0164` (`<0.05`) | **`0.0063`** (`<0.01`) | **`0.01`** | **Strengthens raw Top-1:** Updates Table 18 raw Top-1 p-value; its Holm-adjusted Top-1 `p_holm` shifts `0.1160 -> 0.0504` (remains `>= 0.05`, no marker change). |

*(All other `p_value` diffs — including Full-Pool MRR `p_holm`: `0.0156 -> 0.0155` and the 3 cascading Holm step-down Top-1 updates for `TF-IDF`, `kNN`, and `Alkhazi [TF-IDF]` — cross neither `0.01` nor `0.05`.)*

**Evidentiary Separation:**
- **Confirmed:** (a) stale Eclipse checkpoint mismatch (`bs=32, max_length=64, 14.53 min/epoch` vs. script's `bs=64, max_length=48, 10.60 min/epoch`) shifting Table 7 `† -> *`; (b) undisclosed heterogeneous CPU epochs (`2/3/3/5`), `max_length=48`, and high final training losses (`4.5225` Core, `4.3885` Firefox, verified from tracked `full_repro_0af7aba.log.gz`); and (c) undisclosed input-feature asymmetry (`transformer_classifier.py:161` prepends `bug.module`, unlike TF-IDF/BM25/SBERT/kNN/SVM).
- **Potential Concern (not proven):** Whether GPU-converged multi-epoch DistilRoBERTa fine-tuning would close or overturn Hybrid SPW + LTR's accuracy lead on Core/Firefox requires new GPU experiments.

---

### 3.4 Exact Corrections Applied to `Scientific_Integrity_Audit_Report.md`

| Finding / Section | First-Stage Text / Line Citation | Verified Second-Stage Correction Applied |
| :--- | :--- | :--- |
| `C-1` lines | `assigner.py:415-468,535,786`, `ltr_data_builder.py:123`, `alkhazi_ltr.py:163-198,250,294`, `run_all_experiments.py:185` | `assigner.py:469,481,489,517,617,787`, `ltr_data_builder.py:105`, `alkhazi_ltr.py:179,219,231,278,329`, `run_all_experiments.py:194`; separated tracked-CSV vs. local-MSR-conditional evidence. |
| `C-2` lines & status | `parse_msr2013.py:45-54,93-101` | `parse_msr2013.py:43-53,94-97`; separated confirmed tracked code defect from local-MSR-conditional mutation rates & Eclipse unverifiability. |
| `M-1` lines | `assigner.py:489-508`, `ltr_data_builder.py:155-160,180-206` | `assigner.py:561-583` (`563,568,572,574`), `ltr_data_builder.py:150-156,179-203`. |
| `M-2` lines | `base.py:118,174`, `assigner.py:444` | `base.py:123,130,175,182`, `assigner.py:497`. |
| `M-3` lines & framing | `run_all_experiments.py:895-938`, `generate_latex_artifacts.py:488-580`; `"conceals"` | `run_all_experiments.py:946-983`, `generate_latex_artifacts.py:578-845`; removed `"conceals"`, credited transparent raw `p_strat` caption labels & Sec. V-B/Table 16B disclosures, reported `m=1,2,3,4` sensitivity. |
| `M-4` lines & diffs | `run_all_experiments.py:490-496,696-698`, `transformer_classifier.py:139`; listed only 1 threshold crossing | `run_all_experiments.py:492-505,663,1388`, `transformer_classifier.py:160-161`; enumerated all 3 `0.01`-threshold crossings (`0` at `0.05`) and separated confirmed schedule omissions from potential GPU-convergence concern. |
| `M-6` lines & framing | `run_all_experiments.py:631-643` | `run_all_experiments.py:554-565`; explicitly confirmed `0/20` boundary crossings (`NOT data leakage`) vs. correlated evaluation estimates + sparse non-contiguous coverage. |
| `Mod-1`–`Mod-6` & `Min-3` lines | `assigner.py:473`, `ltr_data_builder.py:88,123`, `run_all_experiments.py:253,1066-1096,1134-1161`, `run_latency_benchmark.py:397-413`, `ltr_trainer.py:61-130 (76-78)`, `dataset_utils.py:400-415`, `csv_loader.py:55,77`, `parse_msr2013.py:98,123`, `generate_latex_artifacts.py:165,217`, **`Full_Computational_Reproduction_Report.md:77`** | `assigner.py:547`, `ltr_data_builder.py:80,105`, `run_all_experiments.py:250,1266-1292,1343-1370`, `run_latency_benchmark.py:475-492`, `ltr_trainer.py:65-125 (86)`, `dataset_utils.py:401-417 (413)`, `csv_loader.py:58,80`, `parse_msr2013.py:97,126`, `generate_latex_artifacts.py:186,245`, **`Full_Computational_Reproduction_Report.md:94`**. |

---

## 4. Complete 19-Finding Second-Stage Verification Matrix

Every finding from `Scientific_Integrity_Audit_Report.md` was independently re-verified against exact source lines, `canonical_results.json`, tracked `tables/*.tex`, `figures/*.pdf`, and both tracked PDFs (`Main_Manuscript.pdf` & `Highlighted_Manuscript.pdf`):

| ID | Exact Verified Source Location(s) | Exact Verified Evidence (from `scientific_integrity_audit_validation.json`) | Reproduction Status (Public Clone / Local MSR) | Classification | Impact Category |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **`C-1`** | `assigner.py:469,481,489,517,617,787`; `ltr_data_builder.py:105`; `alkhazi_ltr.py:179,219,231,278,329`; `run_all_experiments.py:194`; `Main_Manuscript.pdf` Sec. III-b (p. 5), Alg. 1 L13 | Only `fix_time` filters `closed_at < query_ts`. CSV `Changed >= query_ts` prior-30d: `56.25%` (`72/128`), `48.18%` (`5,659/11,745`), `17.41%` (`12,156/69,808`), `34.18%` (`522/1,527`). Local MSR as-of-query `not FIXED` prior-30d: `40.65%` (`4,774`), `16.29%` (`11,371`), `31.11%` (`475`) (`5,809` reopening histories); future assignee `31.10%`, `5.20%`, `22.07%`; Stage-1 `R@20` drops `-3.50`, `-3.00`, `0.00`, `-2.00 pp`. | **Public:** Code + CSV verified.<br>**Local MSR + cache:** As-of-query `FIXED`/assignee + `R@20` verified (Eclipse raw log unavailable). | **Confirmed** (code & CSV) / **Conditional on unavailable raw MSR 2013** (as-of-query `FIXED` & `R@20`) | **Threatens scientific conclusions** (temporal-isolation claims, recency models, `R@20` bounds) |
| **`C-2`** | `scripts/parse_msr2013.py:43-53,94-97`; `Main_Manuscript.pdf` Sec. III-b (p. 5), IV-A (pp. 7–8), Table 9 | `parse_msr2013.py` extracts final `sorted_history[-1]` for `Product`, `Component`, `Severity`, `Summary`. Local MSR post-opening `Component` mutation: Firefox `26.01%` (`16.86%` at/after assign), Core `27.08%` (`11.99%`), Thunderbird `13.23%` (`3.27%`); `Summary` `29.05%–29.57%`. | **Public:** Code defect verified.<br>**Local MSR:** Mutation rates verified (Eclipse static CSV unverifiable). | **Confirmed** (code) / **Conditional on unavailable raw MSR 2013** (empirical rates) | **Threatens scientific conclusions** (inflates component-dependent accuracy across all Mozilla models) |
| **`M-1`** | `assigner.py:561-583` (`563,568,572,574`); `ltr_data_builder.py:150-156,179-203`; `Main_Manuscript.pdf` Table 1 (p. 6), Sec. III-b (p. 5), Table 9 | Col 7 `num_past_bugs_fixed` == Col 0 `experience` (`float(len(valid_indices))`, NOT `#matched bugs in Top-K`); Col 9 `cosine_sim_mean` == Col 5 `knn_affinity`. Unique non-constant offline dims = `15` (not `17`). Duplicate cols carry `7.1%–19.8%` of Cat. B TreeSHAP (`0.1401, 0.1717, 0.1305, 0.2435`). | **Public:** 100% reproduced. | **Confirmed** | **Affects interpretation & methodological accuracy** (Table 1 schema, Cat. A/B SHAP & ablation meaning) |
| **`M-2`** | `assigner.py:497`; `src/loaders/base.py:123,130,175,182`; `csv_loader.py:128`; `Main_Manuscript.pdf` Sec. III (p. 4), Table 3 (p. 7) | `ds = min(100.0, 50.0 + n_comps * 10.0)` (project-wide breadth on `[50,100]`, independent of `bug.module`); `FT_d` in **hours** (medians `552.8–855.2 h`, not days); `SR_d = 100.0` (not `1.0`). | **Public:** 100% reproduced. | **Confirmed** | **Affects methodological accuracy / reporting quality** (wrong formula meaning, units, and ranges) |
| **`M-3`** | `run_all_experiments.py:946-983`; `generate_latex_artifacts.py:578-845`; `tables/tab_temporal_cv*.tex`, `tab_cv_significance.tex`; `Main_Manuscript.pdf` pp. 1, 11–12, 21–23 | `Alkhazi [Hybrid Pool]` (`40.17%/0.5084`, `20.75%/0.2825`, `27.64%/0.3588`, `24.69%/0.3401`; beats LTR on 4/4 repos) omitted from Tables 14, 15, 16A & `cv_holm_keys`. Captions transparently label Panel B as raw `p_strat`, but Table 14 mixes raw `p_strat` in `$p_{\mathrm{holm}}$` col and Thunderbird `0.0286` fails Holm for $m \ge 2$ (`0.0572`–`0.0858`). | **Public:** 100% reproduced. | **Confirmed (with nuance)** | **Affects comparative conclusions & statistical inference** (strongest CV baseline missing from main CV tables; Thunderbird significance is nominal-only) |
| **`M-4`** | `run_all_experiments.py:492-505,663,1388`; `transformer_classifier.py:160-161`; `repro_evidence_0af7aba/*`; `Main_Manuscript.pdf` Tables 7, 8, 18, Sec. V-B | All `53` Eclipse diffs (`8+8+37`) from stale `bs=32, max_length=64` checkpoint. `3` `0.01`-crossings (`0` at `0.05`): Cand. Space MRR `p_holm 0.0036 -> 0.0114` (`† -> *`), Full-Pool McNemar `0.0201 -> 0.0090`, Full-Pool raw Top-1 `0.0164 -> 0.0063`. Undisclosed `epochs=2/3/3/5`, `max_length=48`, losses `4.39–4.52`, and `module: description` input asymmetry. | **Public:** 100% reproduced via `repro_evidence_0af7aba/` + code (`local_untracked` meta optional). | **Confirmed** (checkpoint mismatch & undisclosed setup) / **Potential concern** (converged GPU accuracy) | **Changes specific published significance marker & table cells** (Table 7 `† -> *`, Sec. V-B `<0.01` Eclipse claim; preserves `<0.05` and ranking) |
| **`M-5`** | `data/eclipse/final dataset for work ecllipse.csv`; `Main_Manuscript.pdf` Sec. IV-A-a (p. 8), V-A-1 (p. 9), Table 6 | P1 (`1,074`, `a–z`) & P2 (`3,191`, `a–w`) span alphabet, but **P3 (`5,735` = `57.35%`) has `0` assignees in `e–z`** (`a:1153, b:966, c:1871, d:1745`, max `darin.eclipse`). | **Public:** 100% reproduced. | **Confirmed** | **Affects external validity & cross-project interpretation** (confounds Eclipse concentration & pool size) |
| **`M-6`** | `run_all_experiments.py:554-565`; `Main_Manuscript.pdf` Sec. IV-A (p. 8), V-G (p. 14), Tables 4, 14–16 | **0/20 folds have train/test `created_at` crossings (NOT data leakage).** Corpus coverage `4.92%` Core (`9,668`-bug gaps) & `24.92%–24.99%` others (`436–1,438`-bug gaps); Fold 5 overlaps `198, 196, 200, 145` of `test_200` and `200, 200, 200, 0` of `val_200`. | **Public:** 100% reproduced. | **Confirmed (correlated estimates, NOT leakage)** | **Affects statistical independence & reporting quality** (CV Fold 5 correlated with single-split tail; sparse Core coverage) |
| **`Mod-1`** | `assigner.py:547,850-852`; `ltr_data_builder.py:80`; `run_all_experiments.py:250`; `run_latency_benchmark.py:475-492`; `Main_Manuscript.pdf` Eq. (3) (p. 4), Table 12 | Accuracy paths never append severity (`bug.description` only), contradicting Eq. (3). Table 12 WSM-SPW calls `assigner.assign()`, executing a redundant second SBERT pass with severity appended, making linear WSM slower than LTR on 3/4 repos (`58.78–155.54` vs. `33.66–56.70 ms`). | **Public:** 100% reproduced. | **Confirmed** | **Affects latency comparison validity & Eq. (3) fidelity** (does not alter published accuracy rankings) |
| **`Mod-2`** | `ltr_data_builder.py:105`; `ltr_trainer.py:65,86`; `run_all_experiments.py`; `Main_Manuscript.pdf` Sec. III-b item 4 (p. 5), III-c item 5 (p. 7) | Sec. III-b describes superseded row-index masking (`>= idx`) instead of implemented `hist_created >= bug.created_at`. `LTRTrainer.cross_validate()` shuffles randomly (`np.random.shuffle`) and is never called by `run_all_experiments.py`. | **Public:** 100% reproduced. | **Confirmed** | **Reporting quality / code-paper fidelity only** |
| **`Mod-3`** | `run_all_experiments.py:1266-1292,1343-1370`; `Main_Manuscript.pdf` Tables 11, 13 (pp. 19–20) | Table 11A (`k_val_sweep`) sweeps $K$ at inference on the fixed-$K=20$ model, while 11B (`alpha_val_sweep`) retrains per $\alpha$. Table 13 (`proto_sens`) evaluates on the 200-bug test split (`Set A == single_split_test` on 4/4 repos) without naming the split in caption/text. | **Public:** 100% reproduced. | **Confirmed** | **Reporting quality / protocol transparency only** |
| **`Mod-4`** | `results/canonical_results.json`; `repro_evidence_0af7aba/json_comparison_report.json` | `generated_at: 2026-12-09`, stitched `dataset_provenance` (`2026-12-09` Firefox/Thunderbird + `2026-12-23` Eclipse/Core), causing `8` schema additions, `1` omission, `20` key-order diffs vs. clean `0af7aba` run. | **Public:** 100% reproduced. | **Confirmed** | **Reproducibility hygiene only** (no non-Eclipse metric changes) |
| **`Mod-5`** | `results/canonical_results.json`; `src/evaluation/dataset_utils.py:401-417 (413)`; `Main_Manuscript.pdf` Sec. V-D (p. 13), Tables 10, 14, 16, 18 | `W_1..W_6` vs. `w/o SPW` is significantly negative on Eclipse (`∆MRR = -0.0053, p_strat = 0.0294`), omitted from Sec. V-D (`0.0294` absent from PDF). `dataset_utils.py:413` multiplies `0.0 * (m - k) = 0.0`, printing `p_holm < 0.0001` despite discrete bound `m / 10,001`. | **Public:** 100% reproduced. | **Confirmed** | **Reporting completeness & p-value bound precision** (does not alter statistical decisions at $\alpha=0.05$) |
| **`Mod-6`** | `src/loaders/csv_loader.py:58,80`; `scripts/parse_msr2013.py:97,126`; `Full_Computational_Reproduction_Report.md:94`; `Main_Manuscript.pdf` Sec. III (pp. 3–4) | `Bug.description` holds only Bugzilla `Summary` (one-line title), not full bug descriptions. `Full_Computational_Reproduction_Report.md` line **`94`** prints Eclipse Alkhazi as `42.50 / 47.00` instead of canonical/reproduced `46.00 / 49.00`. | **Public:** 100% reproduced. | **Confirmed** | **Reporting quality / companion-doc transcription accuracy only** |
| **`Min-1`** | `results/canonical_results.json`; `Main_Manuscript.pdf` Sec. V-E (p. 14) | Text claims WSM-SPW smoothing MRR varies `< 0.004`; actual spans: Eclipse **`0.0042`**, Thunderbird **`0.0046`**, Firefox `0.0036`, Core `0.0036`. | **Public:** 100% reproduced. | **Confirmed** | **Reporting quality only** |
| **`Min-2`** | `results/canonical_results.json`; `Main_Manuscript.pdf` Sec. V-C (p. 13) | Text states `14.9×–34.3×`; exact Core `Cat_A / Cat_D = 0.822993 / 0.055446 = 14.8431×` (rounds to `14.8×`; `0.8230 / 0.0554 = 14.8556×`). | **Public:** 100% reproduced. | **Confirmed** | **Reporting quality only** |
| **`Min-3`** | `scripts/generate_latex_artifacts.py:186,245`; `Main_Manuscript.pdf` Fig. 4(c) (p. 11), Fig. 6 (p. 12) | `ax.set_ylim(20, 92)` clips Firefox (`96.5%`) & Core (`97.0%`) `In-Train Upper Bound` reference lines completely off Fig. 6; Fig. 4(c) `ylim(0,105)` places `96.5%` bar label against legend border. | **Public:** 100% reproduced. | **Confirmed** | **Visual presentation quality only** |
| **`Min-4`** | `final_revised_submission/Main_Manuscript.pdf` vs. `Highlighted_Manuscript.pdf` (pp. 2, 7–8, 11, 13) | Verified directly via column-cropped PDF text: `0` numerical differences, `4` editorial drifts — Contrib. 5 `recency-augmented` omitted in HL; Sec. IV-A `Default hyperparameters` vs. `5-fold` sentence order swapped; Sec. V-B item 3 heading `and Hybrid SPW + LTR + Recency` omitted in HL; Sec. V-D `with fold-stratified paired bootstrap` omitted in HL. | **Public:** 100% reproduced. | **Confirmed** | **Editorial consistency between submission PDFs only** |
| **`Min-5`** | `Main_Manuscript.pdf` Sec. II (pp. 2–3), Alg. 1 (p. 6), Ref. [5] (p. 25), Ref. [34] (p. 26) | Alg. 1 L24 computes unused `Score_WSM(d)` inside LTR loop & L5–L7 omit temporal filter; p. 2 spells `Ćubranić` (acute) vs. Ref. [5] `Čubranić` (caron); Sec. II heading says `(2022–2025)` while Ref. [34] is `2026`. | **Public:** 100% reproduced. | **Confirmed** | **Editorial / pseudocode quality only** |

---

## 5. Scope of Future Remediation (Rerun Required vs. Reporting-Only)

Per the strict read-only rule of this second-stage validation, **no official artifacts were modified**. When the authors proceed to a formal remediation pass, the verified findings partition cleanly into two operational tracks:

1. **Track 1 — Requires Code/Data Fixes & Full Clean Single-Run Experimental Rerun:**
   - **`C-1`** (enforce strict completion-time filtering `resolved_at < query_ts` / `closed_at < query_ts` across Stage-1 retrieval, counts, and recency, plus add completion-time regression tests to `test_model.py`).
   - **`C-2`** (switch `scripts/parse_msr2013.py:94–97` from `get_latest_value()` to `sorted_history[0]` for triage-time `Product`, `Component`, `Severity`, `Summary`, preserving final `Resolution`/`Assignee`).
   - **`M-1` / `M-2` (if fixed in code rather than re-documented):** deduplicate Cat. B columns, implement true `#matched bugs in Top-K`, and align `DS_d` / `FT_d` / `SR_d` if desired.
   - **`Mod-1` (latency):** remove redundant second SBERT pass in `benchmark_wsm_and_alkhazi()`.
   - **`M-4` + `Mod-4`:** execute one clean end-to-end `scripts/run_all_experiments.py` run with zero stale checkpoint reuse or multi-date stitching (reconciling Eclipse DistilRoBERTa and updating `strict_timestamp_isolation_verified` metadata semantics).
2. **Track 2 — Programmatic Table/Figure Regeneration & Manuscript/Doc Alignment (No Extra Model Retraining Beyond Track 1):**
   - Add `Alkhazi [Hybrid Pool]` to Tables 14–16A & `cv_holm_keys`, separate raw `p_strat` from `p_holm` in Table 14, and qualify nominal vs. Holm-adjusted Panel B claims (`M-3`).
   - Document DistilRoBERTa schedule/losses/input format (`M-4`), Eclipse P3 `a–d` truncation (`M-5`), exact CV fold ranges/gaps/Fold-5 overlap (`M-6`), `Mod-2`, `Mod-3`, `Mod-5`, `Mod-6` (including `Full_Computational_Reproduction_Report.md:94`), and `Min-1`–`Min-5` (including Fig. 6 `ylim(20, 104)` and clean-vs-highlighted PDF synchronization).
