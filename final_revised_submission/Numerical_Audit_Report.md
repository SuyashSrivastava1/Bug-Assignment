# Numerical Audit Report (Access-2026-58588)

All metrics below were verified directly against `results/canonical_results.json` (`seed=42`, strict `closed_at < query_ts` temporal boundary) and checked against `tables/*.tex`, `Main_Manuscript.pdf`, `Highlighted_Manuscript.pdf`, `Response_to_Reviewers.docx`, and `Response_to_Reviewers.pdf`.

## 1. Audited Dataset Characteristics (Tables 4 & 6)

| Repository | Clean Bugs | Train / Test | Val Split | Unique Devs | Components | Top-1 Human Share | Top-10 Share | In-Train UB | Stage-1 R@20 | 5-Fold CV ($N$, fold size) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eclipse IDE** | 9,562 | 9,362 / 200 | 9,162 / 200 | 187 | 23 | 14.62% (1,398) | 66.94% | 78.50% | 49.00% | 2,390 (478/fold) |
| **Mozilla Firefox** | 9,589 | 9,389 / 200 | 9,189 / 200 | 847 | 47 | 5.36% (514) | 27.54% | 96.50% | 63.00% | 2,395 (479/fold) |
| **Mozilla Core** | 50,840 | 50,640 / 200 | 50,440 / 200 | 2,000 | 176 | 4.29% (2,179) | 16.35% | 97.00% | 53.50% | 2,500 (500/fold) |
| **Thunderbird** | 2,909 | 2,709 / 200 | 2,509 / 200 | 339 | 21 | 13.65% (397) | 53.11% | 90.50% | 63.50% | 725 (145/fold) |
| **Total** | **72,900** | — | — | **3,373** (project-level) | — | — | — | — | — | — |

## 2. Single-Split Test vs. Adjacent Validation Split (Tables 5 & 7)

| Repository | WSM-SPW Test Top-1 / MRR | LTR Test Top-1 / Top-3 / Top-5 / MRR | Abs. / Rel. Top-1 Gain over WSM-SPW | LTR Adj. Val Top-1 / MRR | Stage-2 Cond. Top-1 / MRR / Miss (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Eclipse IDE** | 5.00% / 0.1846 | **23.50% / 42.50% / 46.50% / 0.3339** | +18.50 pp / +370.0% | 22.00% / 0.3617 | 47.96% / 0.6815 / 52.04% |
| **Mozilla Firefox** | 18.00% / 0.2971 | **31.50% / 51.50% / 58.00% / 0.4261** | +13.50 pp / +75.0% | 28.50% / 0.3767 | 50.00% / 0.6763 / 50.00% |
| **Mozilla Core** | 16.00% / 0.2831 | **28.00% / 43.00% / 48.50% / 0.3630** | +12.00 pp / +75.0% | 29.00% / 0.3624 | 52.34% / 0.6786 / 47.66% |
| **Thunderbird** | 24.50% / 0.3788 | **37.00% / 52.50% / 57.50% / 0.4607** | +12.50 pp / +51.0% | 28.50% / 0.3615 | 58.27% / 0.7255 / 41.73% |

## 3. 5-Fold Expanding-Window CV & Ablation Verification (Tables 10, 14, 15, 16)

- **Eclipse IDE**: LTR `37.78±8.13% / 0.4821±0.0729`, +Recency `34.73±4.50% / 0.4687±0.0492`, Alkhazi [TF-IDF] `40.04±5.35% / 0.5036±0.0509` (`p_holm=0.0012` ↓). Ablation: Full `0.4821` vs. Weighted SPW `0.4751` (`p_holm=0.0100`), w/o SPW `0.4804` (`p_holm=0.9254`), w/o Cat B `0.4236` (`p_holm<0.0001`).
- **Mozilla Firefox**: LTR `17.58±6.57% / 0.2514±0.0865`, +Recency `18.29±8.04% / 0.2689±0.0935`, Alkhazi [TF-IDF] `19.42±8.10% / 0.2644±0.0912` (`p_holm=0.0195` ↓). Ablation: Full `0.2514` vs. Weighted SPW `0.2555` (`p_holm=0.0385`), w/o SPW `0.2568` (`p_holm=0.0276`), PCA-6 `0.2569` (`p_holm=0.0215`), RandProj-6 `0.2562` (`p_holm=0.0276`).
- **Mozilla Core**: LTR `21.76±4.42% / 0.3083±0.0393`, +Recency `25.72±2.32% / 0.3471±0.0251`, Alkhazi [TF-IDF] `25.36±2.63% / 0.3201±0.0271` (`+Recency` vs. Alkhazi [TF-IDF]: `p_strat<0.0001`). Ablation: Full `0.3083` vs. w/o SPW `0.3042` (`p_holm=0.0372`), PCA-6 `0.3032` (`p_holm=0.0195`), RandProj-6 `0.3052` (`p_holm=0.0848`).
- **Thunderbird**: LTR `24.14±8.50% / 0.3386±0.0807`, +Recency `24.14±5.77% / 0.3405±0.0679`, Alkhazi [TF-IDF] `23.31±6.33% / 0.3194±0.0748` (`+Recency` vs. Alkhazi [TF-IDF]: `p_strat=0.0286`), DistilRoBERTa (Cand. Space) `16.97±10.47% / 0.2636±0.1004` (`p_holm<0.0001` ↑).

## 4. TreeSHAP & Latency Verification (Tables 8, 9, 12)

- **TreeSHAP (Table 9)**: SPW max `0.00863–0.01654`, Null max `0.00155–0.01016`, Real/Null max ratio **`6.74x`** (Core) vs. **`1.06x–1.92x`** (Eclipse `1.06x`, Firefox `1.16x`, Thunderbird `1.92x`); CC max `0.04014–0.09100` (`3.8x–6.6x` larger than SPW max); Cat. B main (`1.2324–1.9706`) and Cat. A main (`0.8296–1.3955`) are `7.7x–34.3x` larger than Cat. D (`0.0504–0.1599`).
- **CPU Latency at `K=20`, `batch_size=1` (Tables 8 & 12)**: Hybrid SPW + LTR mean (p95) = `33.66 (38.52) ms` Thunderbird, `56.04 (63.79) ms` Eclipse (`K=5..30: 54.45–56.65 ms`), `56.70 (65.77) ms` Firefox, `238.56 (274.91) ms` Core (`K=5..30: 186.15–238.56 ms`). DistilRoBERTa = `24.44–62.69 ms` mean (`36.06–97.71 ms` p95); Alkhazi = `4.48–41.62 ms`; WSM-SPW = `58.79–249.19 ms`. DistilRoBERTa CPU training = `8.8–80.3 min/epoch` (verified from `models/transformer_clf_*/meta.json`).

## 5. Automated Decimal-Parity Gate Result

Every decimal token extracted from the author-written sections of `Response_to_Reviewers.docx` and `Response_to_Reviewers.pdf` was matched verbatim against `final_resubmission/main.tex` + `final_resubmission/tables/*.tex`: **0 unmapped decimals**.
