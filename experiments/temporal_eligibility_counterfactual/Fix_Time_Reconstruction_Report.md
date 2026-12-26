# Exact Fix-Time Reconstruction Report (Variants A, B, and C)

**Manuscript:** *Hybrid Semantic Prototype Weighting and Learning-to-Rank for Automated Bug Assignment* (IEEE Access `Access-2026-58588`)  
**Repository:** `https://github.com/SuyashSrivastava1/Bug-Assignment`  
**Audit Script:** `experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py` (`v1.0.0-fixtime-c2-audit`)  
**Primary Machine-Readable Evidence:** `experiments/temporal_eligibility_counterfactual/fix_time_reconstruction_audit.json` (`sha256: 3f2c7b9f595f5eeb0b288a2c8835e2c36f29f124ca33436b3f7ac729147f9bfd`)  
**Downstream Ablation Evidence:** `experiments/temporal_eligibility_counterfactual/config_c_counterfactual_results.json` (`sha256: 06ef64364fb123c8c3539fa71dd8ff69e903b474349866aeb228e6151b823367`)  
**Code Snapshot Provenance:** Audit executed from clean `HEAD` `2f3b0a079a661e5b877d73b06e6c108b696b44aa` (`working_tree_dirty: false`, elapsed `6.75 s`); downstream fix-time ablations executed from clean `HEAD` `470b001de7fe69026ad3a2802c4e87f4a51d3093` (`working_tree_dirty: false`).

---

## 1. Executive Summary

Both the canonical pipeline (`Config A`) and prior completion-time counterfactual (`Config B`) computed bug fix duration as CSV `Changed - Opened` (`fix_time_hours`), which conflates actual resolution latency with post-`FIXED` verification, comment, flag, or metadata edits. This audit reconstructs exact `FIXED`-event durations from raw MSR 2013 `resolution.json`, `bug_status.json`, and `reports.json` across all three Mozilla repositories and systematically compares three variants:
- **Variant A (`CSV Changed - Opened`):** Existing static CSV duration proxy.
- **Variant B (`Exact As-Of-Query FIXED - Opening`):** Exact duration `(t_fixed_obs(query_ts) - opening_ts) / 3600` computed strictly from the active `FIXED+closed` segment observable at `query_ts` (zero future re-fix leakage on reopened bugs).
- **Variant C (`Conservative Clean Single-Positive-FIXED Only`):** Excludes all reopened/multi-`FIXED` bugs, status-vs-resolution discrepant histories (`616` Core bugs), ambiguous histories, and non-positive (`0.0 h` instant-fix) durations (`39` Core bugs).

**Key Findings:**
1. **Substantial Upward Bias in CSV `Changed - Opened`:** Across eligible training bugs at `T_split`, Variant A overstates mean fix duration over exact Variant B by **+460.44 h** on Firefox (`3,165.91 h` vs. `2,705.47 h`), **+574.69 h** on Mozilla Core (`4,112.91 h` vs. `3,538.22 h`), and **+158.91 h** on Thunderbird (`5,027.33 h` vs. `4,868.43 h`). Exactly **28.65%** (Firefox), **28.45%** (Core), and **11.10%** (Thunderbird) of bugs differ by more than 24 hours between Variants A and B.
2. **Large Developer-Level Feature Shifts:** Replacing Variant A with Variant B shifts developer mean fix time by `> 1 hour` for **51.25%** of active Firefox developers (`429 / 837`, mean `|Δ| = 485.79 h`), **47.24%** of Core developers (`932 / 1,973`, mean `|Δ| = 531.97 h`), and **34.49%** of Thunderbird developers (`109 / 316`, mean `|Δ| = 336.80 h`). Replacing Variant B with Conservative Variant C drops `904` Firefox, `4,869` Core, and `182` Thunderbird reopened/discrepant/zero-duration bugs, reducing developer rank correlation from `rho(A, B) = 0.9430–0.9791` to `rho(A, C) = 0.8530–0.9128`.
3. **Massive LTR / Alkhazi Feature-Matrix Changes:** Switching `fix_time` from Variant A to Variant B alters **75.29%** (Thunderbird), **88.57%** (Firefox), and **94.21%** (Core) of shared LTR training rows (and `75.63%–95.07%` of Alkhazi rows), and `78.98%–89.77%` of Test-200 candidate rows—while holding every other feature bit-identical.
4. **Modest, Holm-Non-Significant Downstream Ranking Impact:** Despite altering `75%–94%` of `fix_time` feature values, **zero** model shifts between Variant A → B or Variant B → C survive Holm-Bonferroni correction (`alpha = 0.05`) on any Mozilla repository (either atop `B+Assign` or atop full `Config C`), confirming that Stage-2 rankings are primarily driven by similarity, component match, experience, and recency rather than exact fix-duration scale. The largest uncorrected shift is on Mozilla Core `Hybrid SPW + LTR (Proposed)` (`-3.00 pp`, `p_raw = 0.0196`, `p_holm = 0.2156`; MRR `-0.0177`, `p_raw = 0.0078`, `p_holm = 0.0858`), while `Hybrid SPW + LTR + Recency` and `Alkhazi` change by `<= 0.50 pp` on Core.
5. **Eclipse IDE Conservative Proxy Separation:** Eclipse IDE lacks raw Bugzilla transition histories and explicitly retains Variant A (`conservative_csv_changed_proxy`, default median `548.5042 h`); Variants B and C are marked `unavailable_static_csv_no_raw_resolution_history`.

---

## 2. Reopened / Re-Fixed Bug Chronology Rules

A subtle leakage risk arises whenever a historical bug is fixed once at `t_fix1`, later reopened at `t_reopen`, and finally re-fixed at `t_fix2`:
- **Variant B (Exact As-Of-Query `FIXED`):** Replays the joint `(resolution.json, bug_status.json)` state machine (merging contiguous closed states such as `RESOLVED → VERIFIED` so verification never registers as reopening):
  - For `query_ts` inside the first eligible `FIXED+closed` interval `(t_fix1, t_reopen]`, the bug's observable fix duration is strictly `(t_fix1 - opening_ts) / 3600.0`—**never** leaking the future `t_fix2`!
  - While reopened (`t_reopen < query_ts <= t_fix2`), the bug is ineligible and excluded from both retrieval and fix-time averages.
  - Once re-resolved (`query_ts > t_fix2`), its observable fix duration updates to `(t_fix2 - opening_ts) / 3600.0`.
- **Variant C (Conservative Clean Single-Positive-`FIXED` Only):** Permanently excludes from fix-time aggregation every bug with `>= 2` distinct `FIXED+closed` intervals (reopened/multi-`FIXED`), any status-vs-resolution discrepancy (`616` Core bugs), any ambiguous/invalid history, or any non-positive duration (`t_fix <= opening_ts`, `39` instant-fix Core bugs). Developers whose entire history is excluded fall back to the clean training-split median (`529.71 h` Firefox, `509.38 h` Core, `710.02 h` Thunderbird).

**Magnitude of First-vs-Last `FIXED` Gap on Reopened Training Bugs:**
- **Mozilla Firefox (`904` multi-`FIXED` bugs):** mean `(t_fix_last - t_fix_first) = 1,710.87 h`, median `192.60 h`.
- **Mozilla Core (`4,725` multi-`FIXED` bugs):** mean `2,251.58 h`, median `332.84 h`.
- **Thunderbird (`182` multi-`FIXED` bugs):** mean `3,889.38 h`, median `464.14 h`.

---

## 3. Bug-Level & Developer-Level Reconstruction Results

### 3.1 Training-Pool Diagnostic Counts

| Diagnostic Count | Mozilla Firefox (`N=9,389`) | Mozilla Core (`N=50,640`) | Thunderbird (`N=2,709`) | Eclipse IDE (`N=9,362`) |
|---|---:|---:|---:|---:|
| Variant A default median (hours) | 813.8267 | 862.8167 | 911.9111 | 548.5042 *(proxy)* |
| Variant B default positive median (hours) | 587.9239 | 580.5969 | 810.1014 | *unavailable* |
| Variant C default positive median (hours) | 529.7092 | 509.3794 | 710.0225 | *unavailable* |
| Clean single positive `FIXED` (included in Variant C) | 8,485 (90.37%) | 45,771 (90.39%) | 2,527 (93.28%) | *unavailable* |
| Multi-`FIXED` / reopened (dynamic in B, excluded in C) | 904 (9.63%) | 4,834 (9.55%) | 182 (6.72%) | *unavailable* |
| Status-vs-resolution discrepant (excluded in C) | 0 | 616 (1.22%) | 0 | *unavailable* |
| Zero-duration instant fix `0.0 h` (excluded in C) | 0 | 39 (0.08%) | 0 | *unavailable* |
| Negative-duration anomalies / ambiguous histories | 0 / 0 | 0 / 0 | 0 / 0 | *unavailable* |
| Total excluded in Variant C | 904 (9.63%) | 4,869 (9.61%) | 182 (6.72%) | *unavailable* |

*(On Mozilla Core, the 616 status-vs-resolution discrepant bugs overlap heavily with the 4,834 multi-`FIXED` bugs, so the exact union excluded in Variant C is `4,869 = 50,640 - 45,771`.)*

### 3.2 Bug-Level Duration Distribution at `T_split` (Eligible Human-Assigned Bugs)

| Metric at `T_split` | Mozilla Firefox (`N=9,221`) | Mozilla Core (`N=50,197`) | Thunderbird (`N=2,622`) |
|---|---:|---:|---:|
| **Variant A (CSV):** Mean / Median / P90 (h) | 3,165.91 / 806.19 / 8,591.95 | 4,112.91 / 859.03 / 10,947.54 | 5,027.33 / 838.16 / 15,643.55 |
| **Variant B (Exact `FIXED`):** Mean / Median / P90 (h) | 2,705.47 / 574.44 / 7,445.47 | 3,538.22 / 578.75 / 8,946.22 | 4,868.43 / 726.04 / 15,212.57 |
| **Variant C (Conservative Clean):** `N_valid` / Mean / Median / P90 (h) | `8,331` / 2,557.13 / 512.48 / 7,102.45 | `45,442` / 3,335.60 / 507.19 / 8,349.31 | `2,445` / 4,569.30 / 659.81 / 14,410.39 |
| Mean inflation `A - B` (h) | +460.44 | +574.69 | +158.91 |
| Bugs differing `> 1 sec` (`A` vs. `B`) | 3,251 (35.26%) | 18,021 (35.90%) | 412 (15.71%) |
| Bugs differing `> 1 h` (`A` vs. `B`) | 3,131 (33.96%) | 17,037 (33.94%) | 380 (14.49%) |
| Bugs differing `> 24 h` (`A` vs. `B`) | 2,642 (28.65%) | 14,279 (28.45%) | 291 (11.10%) |
| Bugs differing `> 7 days` (`A` vs. `B`) | 1,694 (18.37%) | 9,596 (19.12%) | 142 (5.42%) |
| Exact `B == C` match on clean single-`FIXED` subset | `true` | `true` | `true` |

### 3.3 Developer-Level Mean Fix-Time Shift at `T_split`

| Developer-Level Metric at `T_split` | Mozilla Firefox (`837` devs) | Mozilla Core (`1,973` devs) | Thunderbird (`316` devs) |
|---|---:|---:|---:|
| Mean of dev mean fix times: `A` / `B` / `C` (h) | 4,456.03 / 3,970.24 / 3,578.85 | 6,033.00 / 5,501.04 / 4,936.86 | 7,290.76 / 6,953.96 / 6,282.06 |
| Devs shifting `> 1 h` (`A` vs. `B`) | 429 (51.25%) | 932 (47.24%) | 109 (34.49%) |
| Devs shifting `> 24 h` (`A` vs. `B`) | 354 (42.29%) | 780 (39.53%) | 78 (24.68%) |
| Mean / Median `|Δ|` (`A` vs. `B`) (h) | 485.79 / 2.93 | 531.97 / 0.01 | 336.80 / 0.00 |
| Devs shifting `> 1 h` (`B` vs. `C`) | 258 (30.82%) | 766 (38.82%) | 69 (21.84%) |
| Mean `|Δ|` (`B` vs. `C`) (h) | 583.98 | 797.35 | 784.51 |
| Devs falling back to default median in Variant C | 32 | 69 | 11 |
| Spearman rank correlation `rho(A, B)` | 0.9430 | 0.9540 | 0.9791 |
| Spearman rank correlation `rho(B, C)` | 0.9066 | 0.9102 | 0.9325 |
| Spearman rank correlation `rho(A, C)` | 0.8530 | 0.8643 | 0.9128 |

---

## 4. Downstream Feature & Ranking Impact (Matched-Text & Full Config C)

### 4.1 LTR & Alkhazi Feature Matrix Perturbation (Zero Candidate-Pool Changes)

Because fix-time enters only Stage-2 ranking features (`fix_time` in LTR/WSM, `mean_fix_time` in Alkhazi), Stage-1 Recall@20 and candidate pools are **100% invariant (`0` changed pools)** across Variants A, B, and C:

| Comparison | Dataset | LTR Shared Rows `fix_time` Changed | Alkhazi Shared Rows `mean_fix_time` Changed | Test-200 Shared Rows `fix_time` Changed |
|---|---|---:|---:|---:|
| **Variant B minus Variant A** (atop `B+Assign`) | Firefox | 46,032 / 51,972 (88.57%) | 46,865 / 53,000 (88.42%) | 2,253 / 2,530 (89.05%) |
| **Variant B minus Variant A** (atop `B+Assign`) | Core | 270,888 / 287,535 (94.21%) | 263,342 / 277,010 (95.07%) | 2,377 / 2,648 (89.77%) |
| **Variant B minus Variant A** (atop `B+Assign`) | Thunderbird | 10,676 / 14,180 (75.29%) | 10,399 / 13,749 (75.63%) | 1,886 / 2,388 (78.98%) |
| **Variant C minus Variant B** (atop `B+Assign`) | Firefox | 39,970 / 51,972 (76.91%) | 40,817 / 53,000 (77.01%) | 2,062 / 2,530 (81.50%) |
| **Variant C minus Variant B** (atop `B+Assign`) | Core | 258,548 / 287,535 (89.92%) | 251,568 / 277,010 (90.82%) | 2,351 / 2,648 (88.78%) |
| **Variant C minus Variant B** (atop `B+Assign`) | Thunderbird | 8,589 / 14,180 (60.57%) | 8,441 / 13,749 (61.39%) | 1,646 / 2,388 (68.93%) |
| **Variant C minus Variant B** (atop full `Config C`) | Firefox | 39,870 / 51,902 (76.82%) | 40,274 / 52,233 (77.10%) | 2,025 / 2,535 (79.88%) |
| **Variant C minus Variant B** (atop full `Config C`) | Core | 253,296 / 281,159 (90.09%) | 243,400 / 267,412 (91.02%) | 2,417 / 2,717 (88.96%) |
| **Variant C minus Variant B** (atop full `Config C`) | Thunderbird | 8,434 / 13,903 (60.66%) | 8,419 / 13,569 (62.05%) | 1,652 / 2,394 (69.01%) |

### 4.2 Single-Split Test-200 Ranking Impact (11-Model Holm Families, `m = 11`)

#### A. Exact `FIXED` Variant B vs. CSV Variant A (Atop `B+Assign`, Matched CSV Embeddings)

| Dataset | Model | Variant A (`B+Assign`) | Variant B (`+FixTime B`) | ΔTop-1 (pp) | Top-1 `p_raw` / `p_holm` | ΔMRR | MRR `p_raw` / `p_holm` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Firefox** | Hybrid SPW + LTR (Proposed) | 31.00% / 0.4101 | 31.50% / 0.4138 | +0.50 | 0.8656 / 1.0000 | +0.0037 | 0.6440 / 1.0000 |
| **Firefox** | Hybrid SPW + LTR + Recency | 38.00% / 0.4622 | 39.00% / 0.4655 | +1.00 | 0.4432 / 1.0000 | +0.0033 | 0.5446 / 1.0000 |
| **Firefox** | Alkhazi (2020) [Hybrid Pool] | 35.50% / 0.4443 | 35.50% / 0.4424 | +0.00 | 1.0000 / 1.0000 | -0.0019 | 0.6214 / 1.0000 |
| **Firefox** | WSM-SPW | 19.00% / 0.2978 | 18.50% / 0.2933 | -0.50 | 0.6251 / 1.0000 | -0.0045 | 0.1546 / 1.0000 |
| **Core** | Hybrid SPW + LTR (Proposed) | 28.50% / 0.3642 | 25.50% / 0.3465 | -3.00 | 0.0196 / 0.2156 | -0.0177 | 0.0078 / 0.0858 |
| **Core** | Hybrid SPW + LTR + Recency | 33.50% / 0.4099 | 33.00% / 0.4048 | -0.50 | 0.6315 / 1.0000 | -0.0051 | 0.0834 / 0.6672 |
| **Core** | Alkhazi (2020) [Hybrid Pool] | 36.00% / 0.4285 | 36.50% / 0.4317 | +0.50 | 0.6381 / 1.0000 | +0.0032 | 0.2457 / 1.0000 |
| **Core** | WSM-SPW | 16.50% / 0.2840 | 15.50% / 0.2730 | -1.00 | 0.4487 / 1.0000 | -0.0110 | 0.0439 / 0.3951 |
| **Thunderbird** | Hybrid SPW + LTR (Proposed) | 33.50% / 0.4385 | 35.50% / 0.4458 | +2.00 | 0.2962 / 1.0000 | +0.0073 | 0.4164 / 1.0000 |
| **Thunderbird** | Hybrid SPW + LTR + Recency | 36.50% / 0.4634 | 36.50% / 0.4650 | +0.00 | 1.0000 / 1.0000 | +0.0016 | 0.8499 / 1.0000 |
| **Thunderbird** | Alkhazi (2020) [Hybrid Pool] | 34.00% / 0.4492 | 36.00% / 0.4601 | +2.00 | 0.0710 / 0.7100 | +0.0110 | 0.0640 / 0.6400 |
| **Thunderbird** | WSM-SPW | 25.00% / 0.3769 | 22.00% / 0.3621 | -3.00 | 0.0200 / 0.2200 | -0.0148 | 0.0167 / 0.1837 |

#### B. Conservative Clean-Only Variant C vs. Exact Variant B (Sensitivity Check Atop Full `Config C`)

| Dataset | Model | Config C (Variant B) | Config C (Variant C) | ΔTop-1 (pp) | Top-1 `p_raw` / `p_holm` | ΔMRR | MRR `p_raw` / `p_holm` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Firefox** | Hybrid SPW + LTR (Proposed) | 31.00% / 0.4129 | 29.00% / 0.4014 | -2.00 | 0.1992 / 1.0000 | -0.0115 | 0.1242 / 1.0000 |
| **Firefox** | Hybrid SPW + LTR + Recency | 38.50% / 0.4641 | 39.00% / 0.4675 | +0.50 | 0.8125 / 1.0000 | +0.0035 | 0.5798 / 1.0000 |
| **Firefox** | Alkhazi (2020) [Hybrid Pool] | 38.50% / 0.4568 | 40.00% / 0.4637 | +1.50 | 0.1290 / 1.0000 | +0.0069 | 0.1163 / 1.0000 |
| **Core** | Hybrid SPW + LTR (Proposed) | 23.50% / 0.3270 | 23.00% / 0.3239 | -0.50 | 0.6362 / 1.0000 | -0.0031 | 0.4052 / 1.0000 |
| **Core** | Hybrid SPW + LTR + Recency | 30.00% / 0.3821 | 31.50% / 0.3911 | +1.50 | 0.2471 / 1.0000 | +0.0090 | 0.1362 / 1.0000 |
| **Core** | Alkhazi (2020) [Hybrid Pool] | 33.50% / 0.4032 | 34.00% / 0.4055 | +0.50 | 0.6292 / 1.0000 | +0.0023 | 0.4662 / 1.0000 |
| **Thunderbird** | Hybrid SPW + LTR (Proposed) | 33.00% / 0.4261 | 34.50% / 0.4373 | +1.50 | 0.2503 / 1.0000 | +0.0112 | 0.0785 / 0.7065 |
| **Thunderbird** | Hybrid SPW + LTR + Recency | 33.50% / 0.4414 | 34.00% / 0.4460 | +0.50 | 0.8636 / 1.0000 | +0.0045 | 0.5854 / 1.0000 |
| **Thunderbird** | Alkhazi (2020) [Hybrid Pool] | 31.50% / 0.4228 | 34.00% / 0.4371 | +2.50 | 0.0346 / 0.3806 | +0.0142 | 0.0296 / 0.3256 |

**Takeaway:** Variant B (`Exact As-Of-Query FIXED - Opening`) is scientifically preferable to Variant A (which leaks post-`FIXED` verification/comment durations and inflates means by `159–575 h`) and preferable to Variant C as the primary estimator (because Variant C forces `11–69` active developers onto global fallback medians without producing any Holm-significant gain over Variant B, while Variant C confirms robustness as a sensitivity bound).

---

## 5. Provenance & SHA-256 Digests

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `experiments/temporal_eligibility_counterfactual/fix_time_and_c2_audit.py` | 44,314 | `3e3465471e1103df69a7c7375595c564cb77db7687da2ad2a122ba842c666f10` |
| **Output:** `experiments/temporal_eligibility_counterfactual/fix_time_reconstruction_audit.json` | 18,566 | `3f2c7b9f595f5eeb0b288a2c8835e2c36f29f124ca33436b3f7ac729147f9bfd` |

*(All CSV dataset and raw MSR 2013 JSON SHA-256 digests match `Assignment_History_Audit_Report.md` Section 7 and are recorded verbatim inside `fix_time_reconstruction_audit.json`.)*
