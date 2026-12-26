# C-2 Opening-Time Metadata Reconstruction Report

**Manuscript:** *Hybrid Semantic Prototype Weighting and Learning-to-Rank for Automated Bug Assignment* (IEEE Access `Access-2026-58588`)  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Audit Script:** `experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py` (`v1.0.0-fixtime-c2-audit`)  
**Primary Machine-Readable Evidence:** `experiments/temporal_eligibility_counterfactual/c2_metadata_reconstruction_audit.json` (`sha256: 4d235e90d900d4beedc606ff0e4c8c1acb9ca9215aea4a673b7a708ea8c90e70`)  
**Downstream Ablation Evidence:** `experiments/temporal_eligibility_counterfactual/config_c_counterfactual_results.json` (`sha256: 06ef64364fb123c8c3539fa71dd8ff69e903b474349866aeb228e6151b823367`)  
**Code Snapshot Provenance:** Audit executed from clean `HEAD` `2f3b0a079a661e5b877d73b06e6c108b696b44aa` (`working_tree_dirty: false`, elapsed `572.43 s`); downstream matched-text (`C_matched_text`) and full opening-Summary (`Config C`) evaluations executed from clean `HEAD` `470b001de7fe69026ad3a2802c4e87f4a51d3093` (`working_tree_dirty: false`).

---

## 1. Executive Summary

Finding **C-2** of the Scientific Integrity Audit documented that the tracked Mozilla CSV files (`scripts/parse_msr2013.py`) retain each bug's **final** post-triage `Component`, `Product`, `Severity`, and `Summary` (`short_desc`) rather than the values observable when the bug was opened. This audit reconstructs exact opening-time values for all four attributes directly from raw MSR 2013 field-history logs (`component.json`, `product.json`, `severity.json`, `short_desc.json`, `reports.json`), enforces strict boundary rules with zero silent CSV fallback, and decomposes the downstream effect into:
1. **Structured Metadata Only (`C_matched_text`):** Restores opening-time `Component`, `Product`, and `Severity` while holding CSV `Summary` embeddings constant.
2. **Full Opening-Time Reconstruction (`Config C`):** Also restores opening-time `Summary` (`short_desc`) and freshly re-encodes dense MiniLM (`batch_size=32`) and sparse TF-IDF representations.

**Key Findings:**
1. **100.0% Exact Opening-Timestamp Coverage with Zero Ambiguity:** Every single Mozilla bug across all three repositories (`62,738` train + `600` test) has an unambiguous opening event at `when == reports.opening` for all four fields (`0` missing histories, `0` pre-opening anomalies, `0` conflicting ties at opening, `0` silent CSV fallbacks). Literal empty strings at opening (`1` Core component, Bug `#133`; `48` early 1998 Core summaries) are preserved verbatim as `""`.
2. **Nearly Half of Training Bugs and One Quarter of Test Bugs Were Mutated Post-Opening:** At least one of `{Component, Product, Severity, Summary}` changed strictly after opening on **50.17%** of Firefox training bugs (`4,710 / 9,389`), **47.67%** of Mozilla Core (`24,142 / 50,640`), and **42.08%** of Thunderbird (`1,140 / 2,709`), and on **25.00%–25.50%** of Test-200 bugs (`50`, `51`, and `50 / 200`). Summary (`29.14%–29.94%`) and Component (`13.62%–27.14%`) are the dominant mutation channels.
3. **Opening-Time `Summary` Massively Reshapes Stage-1 Retrieval:** Re-encoding opening-time `Summary` alters Top-20 retrieved historical slots on **194 / 200 (97.0%)** Firefox, **200 / 200 (100.0%)** Core, and **200 / 200 (100.0%)** Thunderbird test queries, changes candidate developer pools on **185–188 / 200 (92.5%–94.0%)** queries, and drops Stage-1 Recall@20 by an **additional `-2.00 pp`** on both Mozilla Core (`53.50% → 51.50%`) and Thunderbird (`61.50% → 59.50%`) on top of Config B (Firefox remains `60.00% → 60.00%`).
4. **Structured Metadata Alone vs. Full Opening-Summary Effect:** Restoring opening `Component`/`Product`/`Severity` alone (`C_matched_text`) modifies `28.36%–33.05%` of shared LTR training rows (`54.64%–67.11%` of Alkhazi rows) without changing Stage-1 pools, yielding small, Holm-non-significant single-split shifts (e.g., Core Alkhazi TF-IDF `-3.00 pp`, `p_raw = 0.0491`, `p_holm = 0.5401`; Firefox Proposed LTR `-3.00 pp`, `p_raw = 0.0493`, `p_holm = 0.5423`). Adding opening-time `Summary` (`Config C` vs. `Config B`) drives strong, Holm-significant degradation in **5-Fold Temporal CV** on **Mozilla Core** (`R@20 -2.96 pp`; `Hybrid SPW + LTR` Top-1 `-2.04 pp`, `p_holm = 0.0035`, MRR `-0.0240`, `p_holm < 0.0001`; `Alkhazi [Hybrid Pool]` Top-1 `-4.36 pp`, `p_holm < 0.0001`, MRR `-0.0402`, `p_holm < 0.0001`), while Firefox CV (`dR@20 = +0.34 pp`) is statistically neutral (`p_holm >= 0.0957`) and Thunderbird CV shows moderate negative shifts (`dR@20 = -1.94 pp`, `+Recency` Top-1 `-3.03 pp`, `p_holm = 0.0561`, `b10/b20 p_holm = 0.0198`).
5. **Product Cohort-Selection Caveat Explicitly Preserved:** `409` Firefox train (`+3` test), `5,020` Core train (`+12` test), and `92` Thunderbird train (`+3` test) bugs were originally filed under a different Bugzilla `Product` before migrating into the final product cohort used by `scripts/parse_msr2013.py`. Train/test split membership is held fixed for paired comparability across Configs A, B, and C while restoring each bug's true opening-time `Product` attribute; this cohort-selection boundary is explicitly factored into the final benchmark-replacement assessment.
6. **Eclipse IDE Explicit Unavailability:** Eclipse IDE lacks raw Bugzilla field-history logs (`status: unavailable_static_csv_no_raw_field_history`); no metadata is fabricated.

---

## 2. Strict Opening-Time Reconstruction Rules

For each bug `b` and each field `f ∈ {component, product, severity, short_desc}`:
1. Extract the exact opening Unix timestamp `opening_ts = int(reports[b.id]["opening"])`.
2. Inspect all events in `f.json[b.id]`:
   - Any event with `when < opening_ts` is flagged `pre_opening_anomaly` (never silently ignored).
   - Strictly exclude every event with `when > opening_ts` (post-opening triage/resolution edits).
   - Collect all events with `when == opening_ts`. If multiple distinct values exist at `opening_ts`, flag `ambiguous_tie_at_opening` regardless of JSON array ordering (zero CSV fallback).
   - If the unique value at `opening_ts` is literal `""`, flag `empty_at_opening` and preserve `""` verbatim (never substitute a later non-empty edit or final CSV value).
   - If no event exists at `opening_ts`, flag `no_event_at_opening` / `missing_history` (zero CSV fallback).
3. **Cross-Bug Equal-Timestamp Boundary Check:** While a bug's *own* opening metadata is observable at `when == b.opening_ts`, **no other bug `h`** with `h.opening_ts == query_ts` or `h.fixed_ts == query_ts` is ever admitted as prior knowledge (`strict < query_ts` enforced across all historical lookups; `16` Core training bugs share an opening timestamp with another Core training bug, `0` share an opening timestamp with any Test-200 bug, and `cross_bug_equal_ts_treated_as_prior = false`).

---

## 3. Per-Field Post-Opening Mutation Audit

### 3.1 Training Splits (`N = 62,738` Mozilla Training Bugs)

| Field / Audit Check | Mozilla Firefox (`N=9,389`) | Mozilla Core (`N=50,640`) | Thunderbird (`N=2,709`) |
|---|---:|---:|---:|
| **Any of 4 fields mutated post-opening** | **4,710 (50.17%)** | **24,142 (47.67%)** | **1,140 (42.08%)** |
| Missing / ambiguous / pre-opening anomaly (any field) | 0 | 0 | 0 |
| `Component` mutated post-opening | 2,476 (26.37%) | 13,745 (27.14%) | 369 (13.62%) |
| `Product` mutated post-opening | 409 (4.36%) | 5,020 (9.91%) | 92 (3.40%) |
| `Severity` (raw 7-class) mutated post-opening | 814 (8.67%) | 5,099 (10.07%) | 329 (12.14%) |
| `Severity` (mapped 3-class one-hot) changed | 737 (7.85%) | 4,387 (8.66%) | 289 (10.67%) |
| `Summary` (`short_desc`) mutated post-opening | 2,777 (29.58%) | 14,757 (29.14%) | 811 (29.94%) |
| Literal empty `""` preserved at opening (`Component` / `Summary`) | 0 / 0 | 1 (`#133`) / 48 | 0 / 0 |

**Sample Early Mozilla Core Bugs with Literal Empty Opening `Summary` (`48` total, preserved as `""`):** `#1425, #1461, #1725, #1868, #2125, #2797, #3636, #4128, #4143, #4279, #6217, #6529, #6965, #6992, #7222, ...` (all 1998–1999 early Bugzilla migrations). Bug `#133` had literal empty `Component = ""` at opening.

### 3.2 Held-Out Test Splits (`N = 200` per Repository)

| Field / Audit Check (Test-200) | Mozilla Firefox | Mozilla Core | Thunderbird |
|---|---:|---:|---:|
| **Any of 4 fields mutated post-opening** | **50 (25.00%)** | **51 (25.50%)** | **50 (25.00%)** |
| Missing / ambiguous / empty at opening | 0 | 0 | 0 |
| `Component` mutated post-opening | 18 (9.00%) | 20 (10.00%) | 16 (8.00%) |
| `Product` mutated post-opening | 3 (1.50%) | 12 (6.00%) | 3 (1.50%) |
| `Severity` (raw / mapped 3-class) mutated post-opening | 2 (1.00%) / 2 (1.00%) | 10 (5.00%) / 9 (4.50%) | 16 (8.00%) / 15 (7.50%) |
| `Summary` (`short_desc`) mutated post-opening | 39 (19.50%) | 33 (16.50%) | 29 (14.50%) |

### 3.3 Top Cross-Product Migrations (Cohort-Selection Caveat)
- **Mozilla Firefox (`409` train, `3` test):** `Core → Firefox` (`145` train, `2` test), `Mozilla Labs → Firefox` (`99`), `Toolkit → Firefox` (`35`), `Web Apps → Firefox` (`31`), `Browser → Firefox` (`26`), `Mozilla Localizations → Firefox` (`16`), `mozilla.org → Firefox` (`13` train, `1` test).
- **Mozilla Core (`5,020` train, `12` test):** `Firefox → Core` (`3,371` train, `7` test), `PSM → Core` (`281`), `Browser → Core` (`259`), `Mozilla Application Suite → Core` (`211`), `Fennec → Core` (`147`), `Thunderbird → Core` (`134`), `Boot2Gecko → Core` (`96` train, `4` test), `MailNews Core → Core` (`1` test).
- **Thunderbird (`92` train, `3` test):** `MailNews → Thunderbird` (`24`), `Browser → Thunderbird` (`13`), `Core → Thunderbird` (`9` train, `1` test), `Mozilla Localizations → Thunderbird` (`9` train, `1` test), `MailNews Core → Thunderbird` (`7` train, `1` test).

---

## 4. Pipeline Impact Decomposition: Matched-Text Metadata vs. Opening Summary

### 4.1 Feature & Retrieval Perturbation

| Perturbation Metric | Mozilla Firefox | Mozilla Core | Thunderbird |
|---|---:|---:|---:|
| **Step 1: `C_matched_text` vs. `B+Assign+FixTimeB` (Opening Comp/Prod/Sev ONLY, matched CSV Summary)** | | | |
| Test-200 Stage-1 Recall@20 shift / changed Top-20 slots | `0.00 pp` / `0` | `0.00 pp` / `0` | `0.00 pp` / `0` |
| LTR shared train rows w/ any feature change | 17,176 / 51,972 (33.05%) | 82,651 / 287,535 (28.74%) | 4,022 / 14,180 (28.36%) |
| — `component_match` changed | 8,177 (15.73%) | 40,220 (13.99%) | 1,538 (10.85%) |
| — `domain_skill` changed | 7,632 (14.68%) | 28,299 (9.84%) | 1,914 (13.50%) |
| — `severity_is_critical` / `normal` / `minor` changed | 4.27% / 6.69% / 3.14% | 7.08% / 7.89% / 1.47% | 4.33% / 8.31% / 4.83% |
| Alkhazi shared train rows w/ any feature change | 34,112 / 53,000 (64.36%) | 185,899 / 277,010 (67.11%) | 7,512 / 13,749 (54.64%) |
| Test-200 shared candidate rows w/ any feature change | 461 / 2,530 (18.22%) | 601 / 2,648 (22.70%) | 492 / 2,388 (20.60%) |
| **Step 2: Full C-2 Opening `Summary` + Comp/Prod/Sev (vs. `B+Assign`, Hybrid MiniLM+TF-IDF)** | | | |
| Test-200 Stage-1 Recall@20 (`CSV text → Opening text`) | 60.00% → 60.00% (`0.00 pp`) | 53.50% → 51.50% (**`-2.00 pp`**) | 61.50% → 59.50% (**`-2.00 pp`**) |
| Test-200 queries w/ changed Top-20 retrieved bug slots | **194 / 200 (97.0%)** | **200 / 200 (100.0%)** | **200 / 200 (100.0%)** |
| Test-200 queries w/ changed candidate developer pool | **185 / 200 (92.5%)** | **187 / 200 (93.5%)** | **188 / 200 (94.0%)** |
| Test-200 shared cand rows w/ `component_match` changed | 117 / 2,040 (5.74%) | 191 / 2,119 (9.01%) | 154 / 1,985 (7.76%) |
| Test-200 shared cand rows w/ `domain_skill` changed | 254 / 2,040 (12.45%) | 222 / 2,119 (10.48%) | 150 / 1,985 (7.56%) |

### 4.2 Single-Split Test-200 Ranking Decomposition (`B+Assign+FixTimeB` → `C_matched_text` → Full `Config C`)

| Dataset | Model | `B+Assign+FixTimeB` (Top-1 / MRR) | `C_matched_text` (Top-1 / MRR) | `C_matched_text` Δ vs. prev (`p_raw` / `p_holm` T1) | Full `Config C` (Top-1 / MRR) | Full `C` vs. `B` ΔTop-1 (`p_raw` / `p_holm`) |
|---|---|---:|---:|---:|---:|---:|
| **Firefox** | Hybrid SPW + LTR (Proposed) | 31.50% / 0.4138 | 28.50% / 0.3975 | -3.00 (0.0493 / 0.5423) | 31.00% / 0.4129 | +1.00 (0.7500 / 1.0000) |
| **Firefox** | Hybrid SPW + LTR + Recency | 39.00% / 0.4655 | 38.50% / 0.4603 | -0.50 (0.8508 / 1.0000) | 38.50% / 0.4641 | -1.50 (0.5420 / 1.0000) |
| **Firefox** | Alkhazi (2020) [TF-IDF Pool] | 37.00% / 0.4341 | 38.00% / 0.4408 | +1.00 (0.6379 / 1.0000) | 38.00% / 0.4426 | +0.50 (0.8917 / 1.0000) |
| **Firefox** | Alkhazi (2020) [Hybrid Pool] | 35.50% / 0.4424 | 37.50% / 0.4512 | +2.00 (0.2675 / 1.0000) | 38.50% / 0.4568 | +2.50 (0.2061 / 1.0000) |
| **Core** | Hybrid SPW + LTR (Proposed) | 25.50% / 0.3465 | 27.00% / 0.3505 | +1.50 (0.2517 / 1.0000) | 23.50% / 0.3270 | -3.50 (0.0877 / 1.0000) |
| **Core** | Hybrid SPW + LTR + Recency | 33.00% / 0.4048 | 33.00% / 0.4077 | +0.00 (1.0000 / 1.0000) | 30.00% / 0.3821 | -1.50 (0.5117 / 1.0000) |
| **Core** | Alkhazi (2020) [TF-IDF Pool] | 34.50% / 0.4033 | 31.50% / 0.3862 | -3.00 (0.0491 / 0.5401) | 32.00% / 0.3768 | -1.50 (0.4762 / 1.0000) |
| **Core** | Alkhazi (2020) [Hybrid Pool] | 36.50% / 0.4317 | 34.00% / 0.4198 | -2.50 (0.0809 / 0.8090) | 33.50% / 0.4032 | -2.50 (0.2313 / 1.0000) |
| **Thunderbird** | Hybrid SPW + LTR (Proposed) | 35.50% / 0.4458 | 34.00% / 0.4449 | -1.50 (0.3360 / 1.0000) | 33.00% / 0.4261 | +0.50 (0.9053 / 1.0000) |
| **Thunderbird** | Hybrid SPW + LTR + Recency | 36.50% / 0.4650 | 36.50% / 0.4675 | +0.00 (1.0000 / 1.0000) | 33.50% / 0.4414 | -1.00 (0.7704 / 1.0000) |
| **Thunderbird** | Alkhazi (2020) [TF-IDF Pool] | 35.50% / 0.4535 | 35.50% / 0.4541 | +0.00 (1.0000 / 1.0000) | 31.50% / 0.4307 | -4.50 (0.0296 / 0.4440) |
| **Thunderbird** | Alkhazi (2020) [Hybrid Pool] | 36.00% / 0.4601 | 35.00% / 0.4540 | -1.00 (0.6348 / 1.0000) | 31.50% / 0.4228 | -4.50 (0.0371 / 0.5194) |

**Key Insight:** On large-scale **Mozilla Core**, `C_matched_text` (opening Component/Product/Severity) alone accounts for most of `Alkhazi`'s single-split drop (`-3.00 pp` / `-2.50 pp`) because `Alkhazi` relies heavily on `component_match`, `component_fix_count`, and `product_fix_count` (`67.11%` of rows change), whereas `Hybrid SPW + LTR` drops primarily when opening-time `Summary` replaces post-triage edited summaries (`27.00% → 23.50%` single-split; `-2.04 pp` Top-1 / `-0.0240` MRR, `p_holm <= 0.0035` in 5-fold CV!). This proves empirically that **post-opening summary and component mutations are a genuine, quantitatively substantial source of evaluation optimism on Mozilla Core**.

---

## 5. Provenance & SHA-256 Digests

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py` | 44,314 | `3e3465471e1103df69a7c7375595c564cb77db7687da2ad2a122ba842c666f10` |
| `msr_raw_component.json` *(external archive, path redacted)* | 31,838,403 | `8e6a45cb0aaa9d0577b61a4748b1f2fac6041ebe15647c6cf79a6b51aabb8b83` |
| `msr_raw_product.json` *(external archive, path redacted)* | 25,284,751 | `c5b02cf7f20f90c4d18eef081fa0d8ceb45ba70371b27c68db734e1a4bd106be` |
| `msr_raw_severity.json` *(external archive, path redacted)* | 25,404,352 | `6a62b259ba0cd208f3fa303221da787693fc27b45d36479d4a85854eb636dd4e` |
| `msr_raw_short_desc.json` *(external archive, path redacted)* | 54,747,173 | `f1ab3ce0339ea020b903308dfe5eda3a35f4adb61a6a5a8d97cd333a84d933d1` |
| **Output:** `experiments/temporal_eligibility_counterfactual/c2_metadata_reconstruction_audit.json` | 25,627 | `4d235e90d900d4beedc606ff0e4c8c1acb9ca9215aea4a673b7a708ea8c90e70` |
