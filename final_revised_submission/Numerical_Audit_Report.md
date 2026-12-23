# Numerical Audit Report (Access-2026-58588)

**Audit Date:** 2026-12-23  
**Single Source of Truth:** `results/canonical_results.json` (`seed = 42`, with per-dataset `dataset_provenance` tracking the strict-timestamp Mozilla Core and Eclipse IDE reruns).

---

## 1. Cross-Artifact Synchronization Summary

Every table (`tables/tab_*.tex`, Tables 4–18), figure (`figures/*.pdf`, Figures 2–6), prose number in `Main_Manuscript.pdf` and `Highlighted_Manuscript.pdf`, author-written response metric in `Response_to_Reviewers.docx` and `Response_to_Reviewers.pdf`, and summary metric in `README.md` was regenerated and verified against `results/canonical_results.json`.

### Single-Split Held-Out Test (200 Bugs) & Stage-2 Conditional Fidelity

| Repository | Hybrid SPW + LTR (Top-1 / MRR) | +Recency (Top-1 / MRR) | WSM-SPW (Top-1 / MRR) | Alkhazi [TF-IDF] (Top-1 / MRR) | Stage-1 R@20 | Cond. Top-1 / MRR / Miss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eclipse IDE** | `23.50% / 0.3339` | `25.00% / 0.3441` | `5.00% / 0.1846` | `30.50% / 0.3811` | `49.00%` | `47.96% / 0.6815 / 52.04%` |
| **Mozilla Firefox** | `31.50% / 0.4261` | `36.00% / 0.4627` | `18.00% / 0.2971` | `36.00% / 0.4355` | `63.00%` | `50.00% / 0.6763 / 50.00%` |
| **Mozilla Core** *(rerun)* | `27.50% / 0.3606` | `34.50% / 0.4164` | `16.00% / 0.2831` | `36.00% / 0.4152` | `53.50%` | `51.40% / 0.6740 / 48.60%` |
| **Thunderbird** | `37.00% / 0.4607` | `34.00% / 0.4513` | `24.50% / 0.3788` | `31.50% / 0.4295` | `63.50%` | `58.27% / 0.7255 / 41.73%` |

### 5-Fold Expanding-Window Temporal CV (Mean ± Std)

| Repository ($N$) | Hybrid SPW + LTR | +Recency (22-dim) | WSM-SPW | Alkhazi [TF-IDF Pool] | Alkhazi [Hybrid Pool] |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Eclipse IDE** (`2,390`) | `37.78±8.13% / 0.4821±0.0729` | `34.73±4.50% / 0.4687±0.0492` | `16.74±9.93% / 0.3051±0.0912` | `40.04±5.35% / 0.5036±0.0509` | `40.17±5.45% / 0.5084±0.0504` |
| **Mozilla Firefox** (`2,395`) | `17.58±6.57% / 0.2514±0.0865` | `18.29±8.04% / 0.2689±0.0935` | `9.94±4.23% / 0.1898±0.0547` | `19.42±8.10% / 0.2644±0.0912` | `20.75±7.89% / 0.2826±0.0890` |
| **Mozilla Core** (`2,500`) *(rerun)* | `21.28±4.29% / 0.3045±0.0393` | `25.20±2.30% / 0.3440±0.0241` | `13.08±1.73% / 0.2267±0.0233` | `25.16±2.63% / 0.3199±0.0281` | `27.64±2.65% / 0.3588±0.0273` |
| **Thunderbird** (`725`) | `24.14±8.50% / 0.3386±0.0807` | `24.14±5.77% / 0.3405±0.0679` | `17.79±8.26% / 0.2839±0.0815` | `23.31±6.33% / 0.3194±0.0748` | `24.69±6.12% / 0.3401±0.0714` |

### 5-Fold CV Ablation (Mozilla Core Rerun Highlight — Table 10)

| Variant | Core Top-1 (Mean ± Std) | Core MRR (Mean ± Std) | $\Delta\mathrm{MRR}$ vs. Full LTR | $p_{\mathrm{strat}} / p_{\mathrm{holm}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **Full LTR (Raw $R_1$–$R_6$)** | `21.28±4.29%` | `0.3045±0.0393` | --- | --- |
| LTR w/ Weighted SPW ($W_1$–$W_6$) | `21.36±4.07%` | `0.3051±0.0386` | `-0.0007` | `0.6780 / 1.0000` |
| w/o SPW / Cat. D (13-dim) | `21.08±4.10%` | `0.3037±0.0382` | `+0.0008` | `0.6340 / 1.0000` |
| LTR + PCA-6 Control | `21.24±4.05%` | `0.3053±0.0383` | `-0.0008` | `0.6586 / 1.0000` |
| LTR + RandProj-6 Control | `21.52±4.03%` | `0.3064±0.0375` | `-0.0019` | `0.2535 / 1.0000` |
| w/o Interaction / Cat. B (15-dim) | `17.56±3.39%` | `0.2688±0.0320` | `+0.0357` | `<0.0001 / <0.0001` |
| w/o Severity / Cat. C (16-dim) | `21.24±4.24%` | `0.3048±0.0389` | `-0.0004` | `0.8305 / 1.0000` |
| WSM-SPW | `13.08±1.73%` | `0.2267±0.0233` | `+0.0778` | `<0.0001 / <0.0001` |
| WSM-Uniform ($W_j=1/6$) | `12.84±2.23%` | `0.2235±0.0220` | `+0.0810` | `<0.0001 / <0.0001` |

### TreeSHAP & Measured CPU Latency (`K = 20`, Mean / p95 ms)

| Repository | TreeSHAP SPW Max / Null Max (Ratio) | Null Test MRR | LTR Mean / p95 (ms) | DistilRoBERTa Mean / p95 (ms) | Alkhazi Mean / p95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Eclipse IDE** | `0.01079 / 0.01016 (1.06×)` | `0.3392` | `56.04 / 63.79` | `24.44 / 36.06` | `4.48 / 5.83` |
| **Mozilla Firefox** | `0.00863 / 0.00741 (1.16×)` | `0.4318` | `56.70 / 65.77` | `28.26 / 44.37` | `9.12 / 10.88` |
| **Mozilla Core** *(rerun)* | `0.01055 / 0.00224 (4.70×)` | `0.3625` | `168.88 / 230.73` | `23.56 / 33.00` | `27.34 / 31.17` |
| **Thunderbird** | `0.01654 / 0.00862 (1.92×)` | `0.4563` | `33.66 / 38.52` | `33.13 / 54.68` | `4.35 / 5.22` |

---

## 2. Automated Decimal-Parity Gate

`scripts/verify_consistency.py` checked every decimal value in the author-written sections of `Response_to_Reviewers.docx` and `Response_to_Reviewers.pdf` against `main.tex` + `tables/*.tex`, confirming **0 unmapped decimals** (`missing: []`) and **0 failures** across all checks.
