# Critical Scientific Correction Report — C-1 and C-2

**Manuscript ID:** Access-2026-58588  
**Title:** Hybrid Semantic Prototype Weighting and Learning-to-Rank for Automated Bug Assignment  
**Git Branch:** `scientific-corrections-critical-c1-c2` (branched cleanly from `main` @ `909b395724294fb10c22fa00f504102c57eec883`)  
**Generated (UTC):** `2026-12-27 09:04:00 UTC`  
**Scope Boundary Honored:** `Response_to_Reviewers.tex/.docx/.pdf`, `experiments/temporal_eligibility_counterfactual/*`, `data/eclipse/*`, and `main` remain untouched. Pre-correction canonical results are preserved verbatim at `results/original_canonical_results_pre_c1_c2.json`.

---

## 1. Executive Summary

Independent audit (`final_revised_submission/STRICT_RESPONSE_TO_REVIEWERS_AUDIT.md`, `Scientific_Integrity_Audit_Report.md`, and `Scientific_Integrity_Audit_Validation_Report.md`) identified two **CRITICAL** scientific-integrity defects in the pre-correction experimental pipeline plus secondary provenance and schema discrepancies:

1. **C-1 (Opening-Time vs. Completion-Time Temporal Leakage):** Across Stage-1 candidate retrieval, KNN Affinity, developer experience, domain skill, component matching, 30d/90d recency, LTR training replay, Alkhazi et al. (2020) feature construction, and all retrieval/classifier baselines, the pre-correction pipeline filtered historical bugs only by `created_at(h) < created_at(B_new)` (and row-index masking `sims[bug_idx:] = -1.0` during LTR training). Only fix-time averages checked `closed_at < query_ts`. Consequently, bugs *opened* before a query but *resolved, reopened, or reassigned* after the query leaked into historical developer statistics, candidate pools, and training targets.
2. **C-2 (Post-Triage Final-Field Leakage & Final-Product Cohort Bias):** `scripts/parse_msr2013.py` called `get_latest_value()` on MSR 2013 Bugzilla transition logs for `Product`, `Component`, `Severity`, and `Summary`, injecting post-triage human edits made after submission into triage-time model inputs and partitioning Mozilla cohorts by final rather than opening-time `Product`. Final CSV `Assignee` fields also admitted post-`FIXED` placeholder-to-human attributions (Category 3), post-`FIXED` human-to-other-human transfers (Category 4), and ambiguous cross-stream same-second `assigned_to == FIXED` ties (Category 4b).
3. **Two-Track Provenance Separation (Eclipse IDE Proxy):** Static Eclipse IDE CSV data lacks raw Bugzilla transition histories for the evaluation window (the MSR 2013 v02 Eclipse JSON archive ends before `0/200` held-out test bugs and `811` late training bugs and omits opening-time field histories for the test window). Rather than conflating datasets of unequal provenance, evaluation is explicitly separated into **Track 1 (`strict_event_history`: Mozilla Firefox, Mozilla Core, Thunderbird)** and **Track 2 (`conservative_csv_changed_proxy_only`: Eclipse IDE)** across code, canonical JSON results, all 11 LaTeX tables, all 5 PDF figures, and manuscript prose.
4. **Executable Feature Schema & Experimental Disclosure Alignment (M-1/M-2):** Aligned all manuscript equations, tables, and prose with the executable code: `FT_d` in hours (exact `(t_fixed - t_open) / 3600`), offline neutral defaults `SR_d = 100.0` and `WL_d = 0.0`, `15` unique active offline dimensions in the 19-dim schema (`num_past_bugs_fixed == Exp_d`, `cosine_sim_mean == A_d`; `18` in 22-dim `+Recency`), `DS_d = min(100, 50 + 10 * n_comps)` component breadth on `[50, 100]`, non-contiguous 5-fold CV tail coverage (`5.68%` Core, `20.37%–24.99%` others) with Fold 5 tail overlap, and inference-only fixed-model `K` sweeps.

---

## 2. Original Defects and Root Causes

| Defect ID | Pre-Correction Root Cause | Affected Code Paths | Concrete Empirical Impact |
| :--- | :--- | :--- | :--- |
| **C-1** | `assigner.py`, `ltr_data_builder.py`, `alkhazi_ltr.py`, `run_baselines.py`, and `run_stage1_diagnostics.py` checked only `created_at(h) < query_ts` (or row index `sims[bug_idx:] = -1.0`), ignoring completion time, reopening transitions (`resolution.json` + legacy Bugzilla 1.x `bug_status.json` `REOPENED`), and `assigned_to.json` transitions. Batch models (`SVM`, `DistilRoBERTa`, `Popularity`) included training bugs unresolved at `T_split`. | `src/models/assigner.py`, `src/models/ltr_data_builder.py`, `src/models/alkhazi_ltr.py`, `scripts/run_baselines.py`, `scripts/run_stage1_diagnostics.py`, `scripts/run_latency_benchmark.py`, `scripts/run_all_experiments.py` | Unresolved, reopened, and post-query-reassigned bugs inflated Stage-1 Recall@20 (`-3.50` to `-4.50` pp single-split; `-4.19` to `-10.68` pp 5-fold CV), experience/recency features, and downstream ranking scores. Equal-timestamp bugs were ordered arbitrarily by bug ID. |
| **C-2** | `scripts/parse_msr2013.py` called `get_latest_value()` for `Product`, `Component`, `Severity`, and `Summary`, and accepted final CSV `Assignee` regardless of whether assignment preceded `FIXED`. | `scripts/parse_msr2013.py`, `data/mozilla_firefox/mozilla_firefox.csv`, `data/mozilla_core/mozilla_core.csv`, `data/thunderbird/thunderbird.csv` | Eliminated `14,930` post-opening `Component` edits, `3,655` `Product` moves, `5,875` `Severity` edits, and `17,310` `Summary` edits across retained Mozilla cohorts (`59,092` bugs), plus excluded `985` Category 3, `168` Category 4, and `1,292` Category 4b ambiguous same-second ties. |
| **Track 2 Proxy Conflation** | Eclipse static CSV (`final dataset for work ecllipse.csv`) was grouped alongside Mozilla datasets under a single leakage-free claim despite lacking raw opening/transition histories for `0/200` test bugs and `811` late training bugs. | `src/evaluation/dataset_utils.py`, `scripts/generate_latex_artifacts.py`, `final_resubmission/main.tex` | Segregated explicitly into Track 2 (`conservative_csv_changed_proxy_only`) using `created_at(h) < t_q AND closed_at(h) < t_q` (CSV `Changed` timestamp), never conflated with Track 1. |

---

## 3. Formal Temporal Eligibility Definitions

All temporal eligibility rules are centralized in **`src/evaluation/temporal_eligibility.py`** (`TemporalEligibilityContext`) and applied uniformly across every retrieval, feature-generation, training-replay, baseline, diagnostic, and latency path.

### 3.1 Track 1 — Strict Event-History Isolation (Mozilla Firefox, Mozilla Core, Thunderbird)

For a query bug $B_{\text{new}}$ with UTC report-creation timestamp $t_q = t_{\text{open}}(B_{\text{new}})$, a historical bug $h$ is eligible at $t_q$ with observable human resolver $d_{\text{obs}}(h, t_q)$ if and only if (Manuscript Eq. 7):

$$h \in \mathcal{H}_{\text{elig}}(t_q) \iff t_{\text{open}}(h) < t_q \;\land\; \mathrm{Res}_{< t_q}(h) = \texttt{FIXED} \;\land\; \mathrm{Stat}_{< t_q}(h) \in \{\texttt{RESOLVED}, \texttt{VERIFIED}, \texttt{CLOSED}\} \;\land\; d_{\text{obs}}(h, t_q) \text{ is unambiguous human } (t_{\text{asgn}} < t_{\text{fixed}} < t_q).$$

Fail-closed guarantees enforced by `temporal_eligibility.py`:
- **Strict inequality (`< t_q`):** Any event with `when >= t_q` (including same-second ties `when == t_q`) is strictly excluded regardless of bug ID ordering.
- **Order-invariant tie handling:** Every raw stream (`resolution.json`, `bug_status.json`, `assigned_to.json`, and opening-time metadata streams) is grouped by timestamp without trusting JSON array order. Conflicting values at an identical timestamp mark the state ambiguous and fail-closed ineligible.
- **Joint `resolution` + `bug_status` piecewise replay:** Reconstructs exact eligibility intervals `[(start_ts, end_ts, fixed_ts), ...]` so bugs fixed before $t_q$ and later reopened before $t_q$ (including legacy Bugzilla 1.x `REOPENED` transitions where `resolution.json` was not cleared) are masked out during reopened intervals and only re-enter after an unambiguous subsequent re-resolution strictly before $t_q$.
- **Strict pre-`FIXED` assignment attribution:** Replay over `assigned_to.json` enforces $t_{\text{asgn}} < t_{\text{fixed}} < t_q$, rejecting cross-stream same-second `assigned_to == FIXED` ties (Category 4b), post-`FIXED` placeholder-to-human attributions (Category 3), and post-`FIXED` human-to-other-human transfers (Category 4).
- **As-of-query fix duration (Variant B):** Fix time uses the exact observed completion duration at $t_q$, $FT_h = (t_{\text{fixed}}(h, t_q) - t_{\text{open}}(h)) / 3600$ hours, never leaking later reopen/re-fix timestamps.
- **Compact deterministic sidecars:** Per-bug compressed transition sidecars (`data/*/temporal_events.json.gz`, written with `mtime=0` for deterministic gzip bytes) store exact opening timestamps, piecewise eligibility intervals, and cleaned assignment timelines so the entire pipeline reproduces without requiring the ~300 MB raw MSR 2013 JSON dump.

### 3.2 Track 2 — Conservative CSV-`Changed` Proxy Only (Eclipse IDE)

Because the Eclipse dataset (`data/eclipse/final dataset for work ecllipse.csv`) is a static CSV export lacking opening-time field histories and transition logs for the evaluation window, Track 2 enforces (Manuscript Eq. 8):

$$h \in \mathcal{H}_{\text{proxy}}(t_q) \iff t_{\text{open}}(h) < t_q \;\land\; t_{\text{changed}}(h) < t_q,$$

using the CSV `Changed` timestamp (`closed_at`) as a conservative completion-time proxy ($FT_h = (t_{\text{changed}}(h) - t_{\text{open}}(h)) / 3600$ hours). Because `Changed` reflects the last recorded modification rather than the first `FIXED` event (and opening-time `Component`/`Severity`/`Summary` edits cannot be audited on the static export), Eclipse IDE is permanently labelled `conservative_csv_changed_proxy_only` and segregated from Track 1.

### 3.3 Batch-Model Split Cutoff ($T_{\text{split}}$)

Batch classifiers (`SVM`, `Fine-Tuned DistilRoBERTa`), `Popularity`, and static retrieval indices filter their training sets strictly to bugs eligible before $T_{\text{split}}$ (`get_eligible_mask_and_resolvers(T_split)`), removing training bugs opened before $T_{\text{split}}$ that were unresolved at $T_{\text{split}}$:

- **Mozilla Firefox** (Track 1 (Strict Event-History)): `11,913` / `12,073` training bugs eligible at $T_{\text{split}}$ (`-160` excluded; `1,034` eligible developers).
- **Mozilla Core** (Track 1 (Strict Event-History)): `43,623` / `43,846` training bugs eligible at $T_{\text{split}}$ (`-223` excluded; `1,793` eligible developers).
- **Thunderbird** (Track 1 (Strict Event-History)): `2,490` / `2,573` training bugs eligible at $T_{\text{split}}$ (`-83` excluded; `319` eligible developers).
- **Eclipse IDE** (Track 2 (Conservative CSV-Changed Proxy Only)): `9,259` / `9,362` training bugs eligible at $T_{\text{split}}$ (`-103` excluded; `157` eligible developers).

---

## 4. Data Treatment and Track 1 Preprocessing Funnel

Rebuilding Mozilla cohorts from the 8 raw MSR 2013 v02 JSON files (`reports.json`, `resolution.json`, `bug_status.json`, `assigned_to.json`, `product.json`, `component.json`, `severity.json`, `short_desc.json`) strictly at `when == reports.opening` and partitioning strictly by opening-time `Product` produces the exact selection funnel recorded in `data/mozilla_c2_preprocessing_manifest.json`:

| Funnel Stage / Count | Mozilla Firefox (T1) | Mozilla Core (T1) | Thunderbird (T1) | Total Track 1 |
| :--- | ---: | ---: | ---: | ---: |
| 01. All bugs opened in opening `Product` | 138,416 | 190,611 | 37,614 | 366,641 |
| Excluded: not jointly finally `FIXED` + closed | 119,139 | 110,619 | 32,257 | 262,015 |
| Excluded: conflicting resolution/status tie | 0 | 1 | 0 | 1 |
| Excluded: final `FIXED` but unclosed status | 0 | 2 | 0 | 2 |
| 02. Jointly finally `FIXED` and closed | 19,277 | 79,989 | 5,357 | 104,623 |
| Excluded: placeholder/bot final assignee | 6,624 | 34,017 | 2,397 | 43,038 |
| 03. Final human assignee | 12,653 | 45,972 | 2,960 | 61,585 |
| Excluded: empty opening `Summary` | 0 | 48 | 0 | 48 |
| 04. Valid non-empty opening `Summary` | 12,653 | 45,924 | 2,960 | 61,537 |
| Excluded: Cat. 3 post-`FIXED` placeholder-to-human | 109 | 834 | 42 | 985 |
| Excluded: Cat. 4 post-`FIXED` human-to-other-human | 23 | 142 | 3 | 168 |
| Excluded: Cat. 4b same-second `assigned_to == FIXED` tie | 248 | 902 | 142 | 1,292 |
| Retained: Cat. 1 strict unambiguous pre-`FIXED` | 12,257 | 44,029 | 2,771 | 59,057 |
| Retained: Cat. 2 strict pre-`FIXED` reverted same human | 16 | 17 | 2 | 35 |
| **05. Final Track 1 Strict Cohort (Cat. 1 + Cat. 2)** | 12,273 | 44,046 | 2,773 | 59,092 |

**Post-opening field mutations eliminated in the retained Track 1 cohorts** (compared against pre-correction `get_latest_value()` final values):

| Field Reconstructed at `when == t_open` | Mozilla Firefox | Mozilla Core | Thunderbird | Total Track 1 |
| :--- | ---: | ---: | ---: | ---: |
| `Component` | 5,371 | 9,130 | 429 | 14,930 |
| `Product` | 3,359 | 152 | 144 | 3,655 |
| `Severity` | 1,332 | 4,205 | 338 | 5,875 |
| `Summary` | 4,258 | 12,205 | 847 | 17,310 |

- Ambiguous opening-`Product` bugs excluded: `0`; missing opening-timestamp bugs excluded: `0`.
- **Track 2 (Eclipse IDE Static CSV Proxy):** `9,562` human-resolved `FIXED` bugs retained from the `10,000`-row static export (`226` non-`FIXED` + `212` placeholder inboxes removed; priority-stratified slice `1,074 P1 + 3,191 P2 + 5,735 P3` alphabetically truncated at `darin.eclipse`, excluding 100% of `e`–`z` developers in P3). Combined across both tracks: **`68,654` eligible bugs** (`59,092` Track 1 + `9,562` Track 2) and **`3,388` project-level developer profiles** (`3,201` Track 1 + `187` Track 2).

---

## 5. Exact Files Changed and Code Modifications

Working-tree delta relative to base commit `909b395724294fb10c22fa00f504102c57eec883` (`34` tracked files modified, `12` new files created; `Response_to_Reviewers.*`, `experiments/temporal_eligibility_counterfactual/*`, and `data/eclipse/*` strictly untouched):

### 5.1 Core Source Code & Pipeline Modules

| File | Role | Exact C-1 / C-2 Changes Implemented |
| :--- | :--- | :--- |
| `src/evaluation/temporal_eligibility.py` *(new)* | Centralized temporal engine | Implements order-invariant event validation (`validate_and_group_events_by_timestamp`), joint `resolution` + `bug_status` piecewise eligibility replay (including legacy Bugzilla 1.x `REOPENED` transitions), pre-`FIXED` `assigned_to` replay rejecting Categories 3/4/4b, opening-time field extraction (`when == t_open`), deterministic gzipped sidecar I/O (`mtime=0`), and `TemporalEligibilityContext` for Track 1 (`strict_event_history`) and Track 2 (`conservative_csv_changed_proxy_only`). |
| `scripts/parse_msr2013.py` | Mozilla MSR 2013 parser | Removed all `get_latest_value()` calls for input features; extracts opening-time `Product`, `Component`, `Severity`, and `Summary` at `when == reports.opening`; partitions cohorts strictly by opening-time `Product`; enforces joint final `FIXED` + closed status and strict pre-`FIXED` human attribution (Categories 1 & 2); writes deterministic gzipped `temporal_events.json.gz` sidecars and `data/mozilla_c2_preprocessing_manifest.json`. |
| `src/loaders/base.py`, `src/loaders/csv_loader.py` | Data loaders | Propagated `temporal_events_path` and `temporal_track` metadata cleanly through dataset loading without modifying Eclipse CSV rows. |
| `src/evaluation/dataset_utils.py` | Canonical dataset helper | Attaches per-dataset `temporal_track` (`strict_event_history` vs. `conservative_csv_changed_proxy_only`), auto-loads compressed sidecars for Track 1, constructs `TemporalEligibilityContext` for splits/CV, and exposes `filter_training_bugs_for_batch_cutoff()` ($T_{\text{split}}$ filtering). |
| `src/models/assigner.py` | Stage-1 retrieval, WSM & LTR inference | Wired `TemporalEligibilityContext` into Stage-1 hybrid similarity masking, candidate extraction, KNN Affinity ($A_d$), Experience ($\mathit{Exp}_d$), Fix Time ($FT_d$, exact hours), Domain Skill ($DS_d$), Component Match ($CM_d$), and 30d/90d/exponential recency features. Added content-hashed `embeddings_cache_v2_*.pkl` keyed by bug IDs + summaries + components so opening-time text never collides with pre-correction caches. |
| `src/models/ltr_data_builder.py` | LTR training-pair replay | Replaced row-index `sims[bug_idx:] = -1.0` with centralized `TemporalEligibilityContext.get_eligible_mask_and_resolvers(query_ts)` so equal-timestamp and unresolved bugs are masked strictly by timestamp and completion state; resolves historical developer identities as-of-query. |
| `src/models/alkhazi_ltr.py` | Prior LTR baseline (Alkhazi 2020) | Replaced opening-time filtering with centralized `TemporalEligibilityContext` across TF-IDF/Hybrid candidate pooling, prior experience/component counts, TF-IDF developer affinity, and strictly-prior 30d/90d recency windows (both training and inference). |
| `scripts/run_baselines.py` | All competitive baselines | Enforced centralized per-query `TemporalEligibilityContext` in kNN Voting and retrieval baselines (TF-IDF, BM25, SBERT) and strict $T_{\text{split}}$ batch filtering in Popularity, SVM (Candidate-Space & Full-Pool), and Fine-Tuned DistilRoBERTa. |
| `scripts/run_stage1_diagnostics.py` | Stage-1 Recall@K & $\alpha$ sweeps | Enforced centralized `TemporalEligibilityContext` per query across dense, sparse, and hybrid retrieval diagnostics. |
| `scripts/run_latency_benchmark.py` | CPU latency benchmark | Benchmarks full end-to-end 7-stage CPU latency including centralized as-of-query C-1 masking (`batch_size=1`), with `models/c1_c2_corrected` checkpoint provenance validation. |
| `scripts/run_all_experiments.py` | Master canonical runner | Runs all 4 repositories under strict C-1/C-2 rules using isolated checkpoint namespace `models/c1_c2_corrected`, adds `SVM (Full Pool)` and `Alkhazi [Hybrid Pool]` to 5-fold CV, records `Batch Training Eligibility at T_split` and `temporal_isolation_track`, and runs 160 built-in consistency assertions (`40/40` per repo). |
| `scripts/generate_latex_artifacts.py` | Tables & figures generator | Emits explicit Track 1 vs. Track 2 banners across all 11 LaTeX tables and 5 PDF figures; includes `Hybrid SPW + LTR + Recency`, `SVM (Full Pool)`, and `Alkhazi [Hybrid Pool]` in CV tables; fixes legend placement and `ylim` scaling. |
| `scripts/test_c1_c2_temporal_integrity.py` *(new)* | Adversarial regression suite | 51 automated assertions covering all 15 mandatory Phase 4 adversarial C-1/C-2 scenarios, Track 1 gzipped sidecar round-trip integrity, and Track 2 Eclipse proxy invariants. |

### 5.2 Data, Results, Tables, Figures, and Manuscript Artifacts

- **Reconstructed Track 1 Data & Sidecars:** `data/mozilla_firefox/{mozilla_firefox.csv, temporal_events.json.gz}`, `data/mozilla_core/{mozilla_core.csv, temporal_events.json.gz}`, `data/thunderbird/{thunderbird.csv, temporal_events.json.gz}`, and `data/mozilla_c2_preprocessing_manifest.json`.
- **Canonical Results (Preserving Pre-Correction Baseline):** `results/canonical_results.json` (new strict C-1/C-2 results) and `results/original_canonical_results_pre_c1_c2.json` (untouched archived pre-correction results).
- **Regenerated LaTeX Tables (11) & Figures (5):** `tables/tab_*.tex` and `figures/*.pdf`, synchronized to `final_resubmission/tables/` and `final_resubmission/figures/`.
- **Updated Manuscript Sources & Compiled PDFs:** `final_resubmission/main.tex` -> `final_revised_submission/Main_Manuscript.pdf` (29 pages, 0 margin overflows, 0 unresolved `??`), and `final_resubmission/Highlighted_Manuscript.tex` -> `final_revised_submission/Highlighted_Manuscript.pdf` (30 pages, 53 wrapping yellow `highlightbox` regions, 100% token-for-token LaTeX source substantive parity with `main.tex`).
- **Full Rerun Execution Log:** `final_revised_submission/c1_c2_full_rerun.log.gz` (`812.3 min`, exit code `0`, `160/160` built-in checks passed).

### 5.3 Exact `git diff --stat` Summary

```text
data/mozilla_core/mozilla_core.csv                 | 129603 ++++++------------
 data/mozilla_firefox/mozilla_firefox.csv           |  18338 +--
 data/thunderbird/thunderbird.csv                   |   4828 +-
 figures/dataset_characteristics.pdf                |    Bin 19897 -> 20081 bytes
 figures/dev_long_tail.pdf                          |    Bin 61795 -> 62686 bytes
 figures/perf_grouped_bar.pdf                       |    Bin 24415 -> 32839 bytes
 figures/proto_similarity_heatmap.pdf               |    Bin 27133 -> 27133 bytes
 figures/stage1_recall_curve.pdf                    |    Bin 30578 -> 31479 bytes
 .../Highlighted_Manuscript.pdf                     |    Bin 1048658 -> 1127640 bytes
 final_revised_submission/Main_Manuscript.pdf       |    Bin 1044976 -> 1120325 bytes
 results/canonical_results.json                     |  27244 ++--
 scripts/generate_latex_artifacts.py                |    460 +-
 scripts/parse_msr2013.py                           |    523 +-
 scripts/run_all_experiments.py                     |    220 +-
 scripts/run_baselines.py                           |    246 +-
 scripts/run_latency_benchmark.py                   |     65 +-
 scripts/run_stage1_diagnostics.py                  |     41 +-
 src/evaluation/dataset_utils.py                    |     78 +-
 src/loaders/base.py                                |     11 +-
 src/loaders/csv_loader.py                          |      8 +-
 src/models/alkhazi_ltr.py                          |    321 +-
 src/models/assigner.py                             |    327 +-
 src/models/ltr_data_builder.py                     |     37 +-
 tables/tab_ablation.tex                            |     80 +-
 tables/tab_baselines.tex                           |     82 +-
 tables/tab_conditional_stage2.tex                  |     22 +-
 tables/tab_cv_significance.tex                     |     87 +-
 tables/tab_latency.tex                             |     42 +-
 tables/tab_main_results.tex                        |     36 +-
 tables/tab_sensitivity.tex                         |     26 +-
 tables/tab_shap.tex                                |     58 +-
 tables/tab_single_split_significance.tex           |    114 +-
 tables/tab_temporal_cv.tex                         |     83 +-
 tables/tab_temporal_cv_top35.tex                   |     83 +-
 34 files changed, 68634 insertions(+), 114429 deletions(-)
```

---

## 6. Remaining Limitations and Explicit Scope Notes

1. **Track 2 Eclipse IDE Proxy Boundary:** Eclipse IDE (`9,562` bugs) remains a static CSV benchmark using `Changed < t_q` as a conservative completion-time proxy. It lacks opening-time field histories for the evaluation window and is a priority-stratified 10k slice alphabetically truncated at `darin.eclipse`. No claim of Track 1-equivalent strict isolation is made for Eclipse IDE.
2. **Conservative Exclusion of Ambiguous Attributions:** Enforcing unambiguous pre-`FIXED` human attribution excludes cross-stream same-second `assigned_to == FIXED` ties (`248` Firefox, `902` Core, `142` Thunderbird), post-`FIXED` placeholder-to-human attributions (`109` / `834` / `42`), and post-`FIXED` human-to-other-human transfers (`23` / `142` / `3`).
3. **Genuine Opening-Time Field Noise:** Raw user-submitted `Component`, `Severity`, and `Summary` fields contain real pre-triage noise (e.g., `295` opening Core components vs. `176` post-triage components), realistically lowering exact component-match and retrieval scores relative to leaky benchmarks.
4. **Offline Schema Neutral Defaults & Mirror Columns:** In offline Bugzilla archives lacking live open queues and verified rework labels, `SR_d = 100.0` and `WL_d = 0.0` remain neutral constants (`0.0000` TreeSHAP main effect), and Category B's `num_past_bugs_fixed` and `cosine_sim_mean` mirror Category A's `Exp_d` and `A_d`, leaving `15` unique active offline features in the 19-dim schema (`18` in the 22-dim `+Recency` extension).
5. **5-Fold Expanding-Window CV Coverage & Tail Overlap:** Fixed-size chronological fold windows at quintile boundaries (`500` Firefox/Core, `138` Thunderbird, `478` Eclipse) cover `5.68%` of Mozilla Core (`8,309`-bug gaps between folds) and `20.37%–24.99%` of the other three repositories, and Fold 5 overlaps the single-split test and adjacent validation tail windows (`197/200` test on Firefox, `199/200` Core, `138/200` Thunderbird, `198/200` Eclipse).
6. **Deferred Items (Explicitly Out of Scope for This Task):** Per task instructions, `final_revised_submission/Response_to_Reviewers.tex/.docx/.pdf` has **not** been modified yet; it (along with `scripts/verify_consistency.py`, `README.md`, `website/`, and any refreshed C-1/C-2 `repro_evidence` parity manifest) should be updated in the subsequent response-revision pass after the corrected manuscript and reports are reviewed.
