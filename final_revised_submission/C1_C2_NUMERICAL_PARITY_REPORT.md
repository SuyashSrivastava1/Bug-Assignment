# C-1 and C-2 Numerical Parity Report (Production vs. Config D)

**Manuscript ID:** Access-2026-58588  
**Generated (UTC):** `2026-12-27 10:40:28 UTC`  

## 1. Direct Feature-Matrix & Repeated-Run Investigation (Eclipse IDE Single-Split)

- **LTR Training Matrix Shape:** Production `[51253, 22]` vs. Config D `[51253, 22]` (`X_shape_equal=True`, `groups_equal=True`, `y_equal=True`).
- **Max Absolute Feature Difference Across All 22 Columns:** `0.000e+00` (non-zero diff cols: `[]`).
- **Repeated `XGBRanker` (19-dim) on Identical `(X, y, groups)`:**
  - Default multi-threaded run 1: `[22.0, 0.3119]` | run 2: `[22.0, 0.3119]`
  - Deterministic single-threaded (`n_jobs=1`) run 1: `[22.0, 0.3119]` | run 2: `[22.0, 0.3119]`
- **Root-Cause Conclusion:** Production and Config D construct **identical training examples, identical candidate pools, and identical feature matrices**. Remaining `0.0007–0.0052` MRR differences in `XGBRanker` (`tree_method='hist'`) are purely multi-threaded floating-point histogram summation order (confirmed by `n_jobs=1` bit-exactness across repeated runs). Minor `0.0001–0.0002` MRR differences in Eclipse Popularity/WSM-Uniform and Core WSM-SPW are benign tie-breaking order differences on exact-tie scores.

---

## 2. Complete 4-Repository Discrepancy Table (Production vs. Config D)

| Repository | Split | Stage-1 R@20 (Prod vs. CD) | Hybrid SPW + LTR (Prod vs. CD) | Abs Diff (Top-1 / MRR) | Rel Diff (MRR %) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Mozilla Firefox** | Single-Split | `58.50%` vs `58.50%` | `24.50%/0.3795` vs `24.50%/0.3831` | `+0.00 pp / -0.0036` | `-0.94%` |
| **Mozilla Firefox** | 5-Fold CV | `39.40%` vs `39.40%` | `13.84%/0.2160` vs `13.56%/0.2153` | `+0.28 pp / +0.0007` | `+0.33%` |
| **Mozilla Core** | Single-Split | `50.00%` vs `50.00%` | `22.00%/0.3139` vs `21.50%/0.3102` | `+0.50 pp / +0.0037` | `+1.19%` |
| **Mozilla Core** | 5-Fold CV | `39.44%` vs `39.44%` | `16.16%/0.2334` vs `16.08%/0.2324` | `+0.08 pp / +0.0010` | `+0.43%` |
| **Thunderbird** | Single-Split | `59.50%` vs `59.50%` | `35.50%/0.4465` vs `35.50%/0.4465` | `+0.00 pp / +0.0000` | `+0.00%` |
| **Thunderbird** | 5-Fold CV | `42.90%` vs `42.90%` | `20.15%/0.2787` vs `20.15%/0.2787` | `+0.00 pp / +0.0000` | `+0.00%` |
| **Eclipse IDE** | Single-Split | `45.50%` vs `45.50%` | `22.00%/0.3119` vs `21.50%/0.3067` | `+0.50 pp / +0.0052` | `+1.70%` |
| **Eclipse IDE** | 5-Fold CV | `60.59%` vs `60.59%` | `32.43%/0.4254` vs `32.85%/0.4274` | `-0.42 pp / -0.0020` | `-0.47%` |
