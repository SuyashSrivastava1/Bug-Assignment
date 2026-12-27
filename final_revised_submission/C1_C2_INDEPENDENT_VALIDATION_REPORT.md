# C-1 and C-2 Independent Follow-Up Validation Report

**Manuscript ID:** Access-2026-58588  
**Branch:** `scientific-corrections-critical-c1-c2`  
**Generated (UTC):** `2026-12-27 10:40:28 UTC`  

## Executive Verdict: **INDEPENDENTLY VALIDATED**

Independent code inspection, adversarial invariant execution, 300-bug raw MSR 2013 opening-time sampling, end-to-end manuscript verification, repaired non-weakening test suites (0 failures), and Production vs. Config D parity analysis all confirm that **C-1 (strict completion-time & assignment-history temporal isolation)** and **C-2 (opening-time field reconstruction & opening-`Product` cohort selection)** are **independently validated** on Track 1 (Mozilla Firefox, Mozilla Core, Thunderbird), while Track 2 (Eclipse IDE) is transparently segregated and labelled as a conservative CSV-`Changed` proxy only.

---

## 1. Task 3 — Independent Verification of `src/evaluation/temporal_eligibility.py` & Production Call Sites

### 1.1 Nine Core Temporal Invariants

| # | Invariant Verified | Status |
| ---: | :--- | :---: |
| 1 | 1. Joint resolution+status replay & strict < t_q | `PASS` |
| 2 | 2-3. Reopening invalidates & re-resolution restores at t=501 with exact Variant B fix time | `PASS` |
| 3 | 4. Assignment strictly < FIXED (rejects post-FIXED placeholder->human & same-second ties) | `PASS` |
| 4 | 5-6. Same-timestamp conflicts fail closed & JSON array-order invariant | `PASS` |
| 5 | 7-9. Strict < t_q, future-closed bug excluded from dev features | `PASS` |

### 1.2 Production Call-Site Audit (Zero Legacy Row-Index or Opening-Only Fallbacks)

| Production Module | Uses Centralized `TemporalEligibilityContext` | Legacy `sims[bug_idx:]` Row Mask |
| :--- | :---: | :---: |
| `src/models/assigner.py` | `True` | `False` |
| `src/models/ltr_data_builder.py` | `True` | `False` |
| `src/models/alkhazi_ltr.py` | `True` | `False` |
| `src/evaluation/dataset_utils.py` | `True` | `False` |
| `scripts/run_baselines.py` | `True` | `False` |
| `scripts/run_stage1_diagnostics.py` | `True` | `False` |
| `scripts/run_latency_benchmark.py` | `True` | `False` |
| `scripts/run_all_experiments.py` | `True` | `False` |

---

## 2. Task 4 — Independent C-2 Random Sample Verification (300 Bugs: 100 per Mozilla Dataset)

- **Deterministic Sampling Seed:** `20261227` (`n = 100` per Mozilla repository; `300` total).
- **Verification Method:** Directly compared raw MSR 2013 v02 JSONs (`reports.json`, `product.json`, `component.json`, `severity.json`, `short_desc.json`) at `when == reports.opening` against regenerated CSV rows AND `src/loaders/csv_loader.py` -> `Bug` model inputs (accounting for canonical 3-class severity mapping `{blocker, critical, major} -> critical`, `{normal} -> normal`, `{minor, trivial, enhancement} -> minor`). Final post-triage values were **never** used to reconstruct opening metadata.

| Repository | Sampled | Exact CSV + Model Input Matches | Post-Opening `Product` Mutations | Post-Opening `Component` Mutations | Post-Opening `Severity` Mutations | Post-Opening `Summary` Mutations |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| **Mozilla Firefox** | 100 | **100/100 (100%)** | 28 | 49 | 13 | 31 |
| **Mozilla Core** | 100 | **100/100 (100%)** | 0 | 25 | 6 | 35 |
| **Thunderbird** | 100 | **100/100 (100%)** | 5 | 17 | 9 | 41 |

### 2.1 Sampled Bug IDs & Concrete Mutated Examples

**Mozilla Firefox (100 sampled IDs):** `778128, 321279, 279093, 642176, 430792, 318331, 362283, 395636, 468313, 381750, 301678, 727867, 371276, 722672, 407512, 460609, 365805, 682244, 607482, 448572, 312391, 385982, 730340, 349196, 471302, 416554, 510234, 520535, 340866, 272927, 566736, 588478, 303213, 564188, 423677, 596487, 217664, 783729, 374150, 391980, 624329, 475798, 624952, 327464, 375777, 411875, 418920, 354263, 762452, 597374, 667576, 549898, 416650, 593614, 300733, 593107, 352424, 240317, 581023, 688461, 345583, 259325, 390739, 384519, 460933, 442245, 333833, 422972, 528046, 387172, 713504, 581242, 340895, 398398, 440457, 263759, 335691, 497098, 352106, 305216, 629257, 243271, 501545, 309085, 330076, 737792, 378577, 449596, 394079, 325665, 436175, 716751, 405809, 406730, 415329, 325224, 455213, 411829, 329383, 556342`

- Bug `778128` (`2012-07-27 04:41:38`): Opening `(Firefox, Untriaged, normal)` vs. Final `(Core, Canvas: 2D, normal)`
- Bug `321279` (`2005-12-22 13:01:08`): Opening `(Firefox, Location Bar and Autocomplete, normal)` vs. Final `(Core, Widget: Win32, normal)`
- Bug `279093` (`2005-01-20 00:58:52`): Opening `(Firefox, Shell Integration, minor)` vs. Final `(Firefox, Shell Integration, major)`

**Mozilla Core (100 sampled IDs):** `47478, 328906, 720771, 44147, 200417, 194266, 37029, 537157, 88952, 22863, 458813, 420610, 19515, 669611, 629876, 455840, 120005, 499519, 75271, 308145, 814117, 243056, 28724, 344057, 348748, 662000, 2341, 612408, 74146, 399941, 367630, 785324, 3929, 57691, 119494, 549958, 180309, 6888, 352097, 31854, 352601, 365742, 316159, 409087, 577918, 95400, 801440, 97088, 31378, 457618, 539553, 698860, 656640, 16826, 739139, 1225, 776672, 344557, 526174, 254997, 701962, 682925, 405693, 207973, 566869, 405186, 663920, 374765, 688787, 351942, 197234, 384901, 113733, 355894, 48879, 684266, 533001, 404425, 572129, 590812, 39373, 604058, 545334, 674276, 742195, 76525, 44046, 178725, 353551, 63906, 373882, 100214, 720949, 105709, 101423, 407495, 6475, 351202, 599089, 777883`

- Bug `47478` (`2000-08-03 09:02:54`): Opening `(Core, Printing: Output, normal)` vs. Final `(Core, Printing: Output, major)`
- Bug `194266` (`2003-02-20 12:49:54`): Opening `(Core, Layout: HTML Frames, normal)` vs. Final `(Core, Layout: HTML Frames, minor)`
- Bug `19515` (`1999-11-21 20:52:27`): Opening `(Core, Editor, normal)` vs. Final `(Core, Editor, normal)`

**Thunderbird (100 sampled IDs):** `514858, 239610, 679218, 517607, 340978, 498514, 525537, 517514, 721378, 561043, 558107, 355633, 730211, 550844, 800525, 341369, 320884, 735331, 514706, 433801, 515422, 635318, 450038, 217149, 368617, 327504, 690526, 721506, 292589, 688991, 432840, 490115, 501163, 792965, 302470, 670976, 747415, 361150, 271855, 375111, 519188, 275199, 451333, 465011, 265595, 506633, 346696, 677345, 531912, 329433, 479290, 405440, 381948, 389730, 270069, 460443, 505558, 470145, 668869, 482717, 340314, 467994, 526292, 499020, 763522, 276716, 268491, 715961, 735292, 673322, 368822, 701016, 472129, 271644, 303948, 523803, 742677, 323531, 454622, 223408, 297776, 373996, 544807, 665142, 478571, 700657, 773262, 436673, 452296, 680695, 685345, 582801, 245325, 504802, 753478, 441429, 355409, 784975, 255560, 374578`

- Bug `525537` (`2009-10-30 12:06:26`): Opening `(Thunderbird, Search, normal)` vs. Final `(Thunderbird, Search, normal)`
- Bug `517514` (`2009-09-18 09:28:43`): Opening `(Thunderbird, Account Manager, enhancement)` vs. Final `(Thunderbird, Account Manager, enhancement)`
- Bug `561043` (`2010-04-22 00:58:44`): Opening `(Thunderbird, Message Reader UI, minor)` vs. Final `(Thunderbird, Message Reader UI, minor)`

---

## 3. Task 5 — End-to-End Audit of `Main_Manuscript.pdf`

**Result:** `23/23` automated checks **PASSED** (`0` failed, `0` unresolved `??`).

| Check | Status |
| :--- | :---: |
| Track 1 vs Track 2 explicitly separated | `PASS` |
| Eclipse explicitly labelled Conservative CSV-Changed Proxy Only | `PASS` |
| No claim of strict event-history isolation for Eclipse | `PASS` |
| Total 68,654 bugs & 3,388 profiles | `PASS` |
| Mozilla Firefox 12,273 / Core 44,046 / Thunderbird 2,773 / Eclipse 9,562 | `PASS` |
| Opening-time mutations eliminated (5,371 / 9,130 / 429; 3,359 / 152 / 144; 1,332 / 4,205 / 338; 4,258 / 12,205 / 847) | `PASS` |
| 19-dim schema with 15 unique active offline dims disclosed | `PASS` |
| CV non-contiguous coverage 5.68% Core & 20.37%-24.99% others disclosed | `PASS` |
| Mozilla Firefox SS LTR Top-1 (24.50%) & MRR (0.3795) present | `PASS` |
| Mozilla Firefox CV LTR Top-1 (13.84%) & MRR (0.2160) present | `PASS` |
| Mozilla Firefox SS Stage-1 R@20 (58.50%) present | `PASS` |
| Mozilla Core SS LTR Top-1 (22.00%) & MRR (0.3139) present | `PASS` |
| Mozilla Core CV LTR Top-1 (16.16%) & MRR (0.2334) present | `PASS` |
| Mozilla Core SS Stage-1 R@20 (50.00%) present | `PASS` |
| Thunderbird SS LTR Top-1 (35.50%) & MRR (0.4465) present | `PASS` |
| Thunderbird CV LTR Top-1 (20.15%) & MRR (0.2787) present | `PASS` |
| Thunderbird SS Stage-1 R@20 (59.50%) present | `PASS` |
| Eclipse IDE SS LTR Top-1 (22.00%) & MRR (0.3119) present | `PASS` |
| Eclipse IDE CV LTR Top-1 (32.43%) & MRR (0.4254) present | `PASS` |
| Eclipse IDE SS Stage-1 R@20 (45.50%) present | `PASS` |
| SPW neutrality / Eclipse loss (p_holm = 0.0115) disclosed | `PASS` |
| Recency-free LTR trails Alkhazi disclosed | `PASS` |
| Unresolved ?? count == 0 | `PASS` |
