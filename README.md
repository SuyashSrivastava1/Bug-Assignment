# Hybrid Semantic Prototype Weighting and Learning-to-Rank for Automated Bug Assignment

[![Python 3.13](https://img.shields.io/badge/Python-3.13.7-blue.svg)](https://www.python.org/downloads/)
[![CI](https://github.com/SuyashSrivastava1/Bug-Assignment/actions/workflows/ci.yml/badge.svg)](https://github.com/SuyashSrivastava1/Bug-Assignment/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![IEEE Access](https://img.shields.io/badge/IEEE%20Access-Access--2026--58588-00629B.svg)](https://ieeeaccess.ieee.org/)
[![Reproducibility](https://img.shields.io/badge/CPU--Only-seed%3D42-orange.svg)](#reproducing-the-paper)

Official replication package for **IEEE Access Manuscript ID: `Access-2026-58588`**:
> **Hybrid Semantic Prototype Weighting and Learning-to-Rank for Automated Bug Assignment**  
> Suyash Srivastava and Muthukumaran K.  
> School of Computer Science and Engineering, Vellore Institute of Technology (VIT), Chennai, India

---

## Overview

Automated bug assignment routes incoming issue reports to qualified developers in large software repositories. This repository implements a **two-stage CPU-only bug assignment pipeline**:

1. **Stage-1 Hybrid Candidate Retrieval (`K = 20`)**: Combines dense semantic similarity (`all-MiniLM-L6-v2` Sentence-BERT) and sparse lexical matching (`TF-IDF`) to retrieve the top-20 most relevant historical bugs and extract their resolving developers.
2. **Semantic Prototype Weighting (SPW)**: Projects each bug report onto 6 domain-expert prototype embeddings (*experience*, *fix time/urgency*, *fix reliability*, *workload/low-priority capacity*, *module/domain expertise*, *historical similarity*) to capture semantic bug-type context.
3. **Strictly-Prior Feature Engineering (19-dim)**: Constructs strictly chronological developer-profile, bug-developer interaction, severity, and SPW features using only bugs resolved prior to the query timestamp.
4. **Stage-2 Learning-to-Rank Reranker**: Reranks the candidate developer pool using **XGBoost LambdaMART** (`rank:ndcg`).
5. **Interpretability & Artifact Generation**: Computes **TreeSHAP** feature attributions and programmatically generates all manuscript tables (`tables/*.tex`) and figures (`figures/*.pdf`) directly from `results/canonical_results.json`.

---

## Repository Structure

```text
Bug-Assignment/
├── data/
│   ├── eclipse/final dataset for work ecllipse.csv
│   ├── mozilla_core/mozilla_core.csv
│   ├── mozilla_firefox/mozilla_firefox.csv
│   └── thunderbird/thunderbird.csv
├── figures/                         # Publication-ready PDFs generated from canonical_results.json
├── results/
│   └── canonical_results.json       # Single source of truth for all reported metrics (seed=42)
├── scripts/
│   ├── parse_msr2013.py             # MSR 2013 Bugzilla corpus parser & placeholder scrubber
│   ├── run_all_experiments.py       # Master benchmark suite (single-split, 5-fold CV, ablations, SHAP, latency)
│   ├── generate_latex_artifacts.py  # Generates tables/*.tex and figures/*.pdf from canonical_results.json
│   ├── verify_consistency.py        # Automated consistency & artifact verification gate
│   └── ...                          # Supporting baseline, ablation, sensitivity, and diagnostic modules
├── src/
│   ├── evaluation/                  # Chronological splitting and evaluation utilities
│   ├── loaders/                     # Bugzilla, CSV, and GitHub issue loaders
│   ├── models/                      # SPW assigner, 19-dim LTR builder, XGBoost trainer, Alkhazi & DistilRoBERTa baselines
│   └── router.py                    # End-to-end routing interface
├── tables/                          # LaTeX tables generated from canonical_results.json
├── website/                         # Lightweight Flask demo UI
├── main.py                          # CLI entry point
├── test_model.py                    # Unit and edge-case test suite
├── requirements.txt
└── LICENSE
```

---

## Audited Datasets & Preprocessing

All four benchmark repositories are derived from the **MSR 2013 Bugzilla Mining Challenge** dataset (Lamkanfi et al., MSR 2013). Using `scripts/parse_msr2013.py`, raw records are filtered strictly to **`Resolution == FIXED`** and scrubbed of non-human/placeholder accounts (`"None"`, `*.bugs`, `inbox`, etc.).

| Repository | Clean Bugs | Train / Test (Single Split) | Developers | Components | Singleton Dev % | Top-10 Dev Share | Stage-1 R@20 | In-Train UB | Date Range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eclipse IDE** | 9,562 | 9,362 / 200 | 187 | 23 | 22.99% | 66.94% | 49.00% | 78.50% | 2001-10-10 to 2016-08-26 |
| **Mozilla Firefox** | 9,589 | 9,389 / 200 | 847 | 47 | 41.91% | 27.54% | 63.00% | 96.50% | 2001-06-04 to 2012-12-29 |
| **Mozilla Core** | 50,840 | 50,640 / 200 | 2,000 | 176 | 35.30% | 16.35% | 53.50% | 97.00% | 1997-03-28 to 2012-12-30 |
| **Thunderbird** | 2,909 | 2,709 / 200 | 339 | 21 | 47.79% | 53.11% | 63.50% | 90.50% | 2000-04-12 to 2012-12-18 |

---

## Canonical Benchmark Results

All metrics below are taken verbatim from [`results/canonical_results.json`](results/canonical_results.json) (`seed = 42`).

### 1. Single-Split Chronological Holdout (200 Test Bugs)

| Model | Eclipse IDE (Top-1 / MRR) | Mozilla Firefox (Top-1 / MRR) | Mozilla Core (Top-1 / MRR) | Thunderbird (Top-1 / MRR) |
| :--- | :---: | :---: | :---: | :---: |
| **Hybrid SPW + LTR (Proposed)** | **23.50% / 0.3339** | **31.50% / 0.4261** | **27.50% / 0.3606** | **37.00% / 0.4607** |
| Hybrid SPW + LTR + Recency (22-dim) | 25.00% / 0.3441 | 36.00% / 0.4627 | 34.50% / 0.4164 | 34.00% / 0.4513 |
| Stage-2 Cond. (Hybrid SPW + LTR, $d^* \in C_i$) | 47.96% / 0.6815 | 50.00% / 0.6763 | 51.40% / 0.6740 | 58.27% / 0.7255 |
| WSM-SPW | 5.00% / 0.1846 | 18.00% / 0.2971 | 16.00% / 0.2831 | 24.50% / 0.3788 |
| kNN Majority Voting | 18.50% / 0.2661 | 24.50% / 0.3648 | 23.00% / 0.3365 | 25.00% / 0.3594 |
| SVM (Candidate Space) | 21.00% / 0.2848 | 23.50% / 0.3562 | 26.50% / 0.3430 | 23.50% / 0.3375 |
| DistilRoBERTa (Dipongkor 2023, Cand. Space) | 17.50% / 0.2705 | 26.50% / 0.3610 | 21.00% / 0.3044 | 27.50% / 0.3873 |
| Alkhazi et al. (2020) [TF-IDF Pool] | 30.50% / 0.3811 | 36.00% / 0.4355 | 36.00% / 0.4152 | 31.50% / 0.4295 |

### 2. 5-Fold Expanding-Window Temporal Cross-Validation (Mean ± Std)

| Model | Eclipse IDE (Top-1 / MRR) | Mozilla Firefox (Top-1 / MRR) | Mozilla Core (Top-1 / MRR) | Thunderbird (Top-1 / MRR) |
| :--- | :---: | :---: | :---: | :---: |
| **Hybrid SPW + LTR (Proposed)** | **37.78±8.13% / 0.4821±0.0729** | **17.58±6.57% / 0.2514±0.0865** | **21.28±4.29% / 0.3045±0.0393** | **24.14±8.50% / 0.3386±0.0807** |
| Hybrid SPW + LTR + Recency (22-dim) | 34.73±4.50% / 0.4687±0.0492 | 18.29±8.04% / 0.2689±0.0935 | 25.20±2.30% / 0.3440±0.0241 | 24.14±5.77% / 0.3405±0.0679 |
| WSM-SPW | 16.74±9.93% / 0.3051±0.0912 | 9.94±4.23% / 0.1898±0.0547 | 13.08±1.73% / 0.2267±0.0233 | 17.79±8.26% / 0.2839±0.0815 |
| kNN Majority Voting | 26.23±6.87% / 0.3865±0.0707 | 14.20±5.01% / 0.2191±0.0735 | 17.24±3.23% / 0.2632±0.0347 | 19.59±6.07% / 0.2869±0.0580 |
| SVM (Candidate Space) | 27.78±6.10% / 0.3931±0.0639 | 11.40±4.75% / 0.1898±0.0674 | 18.68±3.74% / 0.2705±0.0367 | 19.72±5.46% / 0.2826±0.0571 |
| Alkhazi et al. (2020) [TF-IDF Pool] | 40.04±5.35% / 0.5036±0.0509 | 19.42±8.10% / 0.2644±0.0912 | 25.16±2.63% / 0.3199±0.0281 | 23.31±6.33% / 0.3194±0.0748 |

> *Note:* DistilRoBERTa 5-fold CV was additionally evaluated on Thunderbird (`16.97±10.47%` Top-1, `0.2636±0.1004` MRR) under the CPU fine-tuning budget.

### Key Empirical Findings

- **Consistent Gains Over Neural & Classical Baselines**: `Hybrid SPW + LTR` outperforms `WSM-SPW`, `kNN Majority Voting`, `SVM (Candidate Space)`, and `DistilRoBERTa (Candidate Space)` across all four repositories on the 200-bug single splits and in 5-fold temporal CV (with DistilRoBERTa evaluated in 5-fold CV on Thunderbird).
- **Comparison with Alkhazi et al. (2020)**: `Hybrid SPW + LTR` achieves the highest Top-1 and MRR on **Thunderbird** (`37.00% / 0.4607` single-split; `24.14% / 0.3386` 5-fold CV) and higher Top-3/Top-5 on **Mozilla Firefox** (`51.50% / 58.00%` vs. `50.00% / 56.50%`), while Alkhazi et al. (2020) leads in Top-1 on Eclipse IDE, Mozilla Firefox, and Mozilla Core due to strong recency and activity-frequency weighting in TF-IDF candidate pools. Adding strictly-prior recency (`Hybrid SPW + LTR + Recency`) surpasses Alkhazi `[TF-IDF Pool]` in 5-fold CV MRR on Mozilla Core (`0.3440` vs. `0.3199`, `p_strat < 0.0001`) and Thunderbird (`0.3405` vs. `0.3194`, `p_strat = 0.0286`).
- **SPW Ablation & Controls**: Under strict timestamp isolation (`t(h) < t(B_new)`), Category B bug–developer interactions drive the primary LTR ranking gains (`p_holm < 0.0001` on Eclipse, Firefox, and Core), while SPW exhibits `4.70×` above-null TreeSHAP interaction strength on Mozilla Core yet remains statistically neutral against `w/o SPW`, `PCA-6`, and `RandProj-6` in 5-fold CV on Eclipse, Core, and Thunderbird (and slightly trails on Firefox); raw prototype similarities $R_1\text{--}R_6$ outperform severity-weighted $W_1\text{--}W_6$ on Eclipse (`p_holm = 0.0100`).
- **CPU-Only Inference Latency (`K = 20`)**: End-to-end mean latency per bug is `33.66 ms` (Thunderbird), `56.70 ms` (Mozilla Firefox), `56.04 ms` (Eclipse IDE), and `168.88 ms` (Mozilla Core).

---

## Reproducing the Paper

### 1. Install Dependencies & Prepare Offline Model Cache

Install dependencies using either the flexible specification (`requirements.txt`) or the complete transitive environment lock file (`requirements-lock.txt`, pinning all 104 tested direct and transitive packages for Python 3.13.7 CPU-only):

```bash
pip install -r requirements-lock.txt
```

Pre-populate the local HuggingFace cache with the exact model revisions enforced in code (`src/models/assigner.py` and `src/models/transformer_classifier.py` pass these commit SHAs with `local_files_only=True` and raise `FileNotFoundError` rather than silently downloading weights):

```bash
huggingface-cli download sentence-transformers/all-MiniLM-L6-v2 --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
huggingface-cli download distilroberta-base --revision fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b
```

To run the unit, temporal-isolation, pinned-revision, checkpoint-provenance, and Eclipse LTR accuracy test suite in a fresh clone (`test_model.py` always trains an isolated temporary strictly-prior LTR model in `tempfile.TemporaryDirectory()` and never loads stale local `models/ltr_ranker.json`; `TransformerBugClassifier` validates full `schema_version=2` checkpoint provenance before reusing any fine-tuned cache):

```bash
python test_model.py --unit-only   # Fast offline unit, pinned-revision, cache-provenance & temporal-isolation checks
python test_model.py --quick       # Includes isolated 200-bug Eclipse LTR evaluation
python test_model.py               # Includes isolated full 1,912-bug Eclipse LTR evaluation
```

For full 4-dataset computational reproduction details, machine-readable comparison evidence (`19,173` leaves), and SHA-256 checksums from a fresh public clone (`0af7aba`), see [`final_revised_submission/Full_Computational_Reproduction_Report.md`](final_revised_submission/Full_Computational_Reproduction_Report.md) and [`final_revised_submission/Reproducibility_Audit_Report.md`](final_revised_submission/Reproducibility_Audit_Report.md). *(Note: GitHub Actions Linux CI checks imports, pinned revisions, metadata validation, `--unit-only`, and `--public-clone-only` artifact parity; it does not run the 8.75-hour 4-dataset benchmark.)*

### 2. Run the Canonical Benchmark Suite

Run the full 4-repository experiment suite (writes `results/canonical_results.json` with `seed=42`):

```bash
python -u scripts/run_all_experiments.py
```

For a fast smoke test on Thunderbird without transformer fine-tuning:

```bash
python -u scripts/run_all_experiments.py --datasets thunderbird --skip-transformer
```

### 3. Regenerate Manuscript Tables & Figures

```bash
python scripts/generate_latex_artifacts.py
```

### 4. Verify Consistency & Artifacts

In a public repository clone (checks `results/canonical_results.json` vs. `tables/*.tex`, `figures/*.pdf`, `README.md`, tracked `final_revised_submission/*.pdf`, and Python model source imports; explicitly marks private response letters and untracked local LaTeX sources as `SKIPPED`):

```bash
python scripts/verify_consistency.py --public-clone-only --report-path final_revised_submission/Public_Clone_Verification_Report.md
```

In a full local submission workspace containing `final_resubmission/` and private `Response_to_Reviewers.docx`/`.pdf`:

```bash
python scripts/verify_consistency.py --submission-dir final_revised_submission --source-dir final_resubmission --response-docx final_revised_submission/Response_to_Reviewers.docx --response-pdf final_revised_submission/Response_to_Reviewers.pdf --report-path final_revised_submission/Automated_Verification_Report.md
```

> *Note on Pretrained Model Weights:* `BugAssigner` (`all-MiniLM-L6-v2`) and `TransformerBugClassifier` (`distilroberta-base`) load pretrained weights with `local_files_only=True` to avoid silent network downloads during offline benchmark runs. Pre-populate your local HuggingFace cache before running full training, or pass `--skip-transformer` to `scripts/run_all_experiments.py` to skip DistilRoBERTa fine-tuning.

---

## Tested Environment & Hardware

- **CPU**: Intel(R) Core(TM) Ultra 5 125U (12 physical / 14 logical cores)
- **RAM**: 15.45 GiB (16.59 GB decimal)
- **OS**: Windows 11 (`Windows-11-10.0.26300-SP0`, `CPU-only`, `pytorch_cuda_available: false`)
- **Software**: `Python 3.13.7`, `PyTorch 2.13.0+cpu`, `XGBoost 2.1.4`, `scikit-learn 1.8.0`, `transformers 4.57.6`, `sentence-transformers 2.7.0`
- **Random Seed**: `42`

---

## Citation

```bibtex
@article{srivastava2026hybrid,
  author  = {Srivastava, Suyash and K., Muthukumaran},
  title   = {Hybrid Semantic Prototype Weighting and Learning-to-Rank for Automated Bug Assignment},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Manuscript ID: Access-2026-58588}
}
```

---

## License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
