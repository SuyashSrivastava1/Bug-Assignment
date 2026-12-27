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
3. **Strictly-Prior Feature Engineering (19-dim)**: Constructs strictly chronological developer-profile, bug-developer interaction, severity, and SPW features using only bugs resolved prior to the query timestamp (Eclipse: `Changed`-time proxy).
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

The three Mozilla repositories are derived from the **MSR 2013 Bugzilla Mining Challenge** dataset (Lamkanfi et al., MSR 2013) using `scripts/parse_msr2013.py`. Eclipse IDE is a separate Bugzilla export, capped at 10,000 records, that contains bugs opened up to 2016-08-26 and includes enhancement requests. For all four repositories, records are filtered strictly to **`Resolution == FIXED`** and scrubbed of non-human/placeholder accounts (`"None"`, `*.bugs`, `inbox`, etc.).

| Repository | Eligible Bugs | Train / Test (Single Split) | Developers | Components | Singleton Dev % | Top-10 Dev Share | Stage-1 R@20 | In-Train UB | Date Range |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Eclipse IDE** | 9,562 | 9,362 / 200 | 187 | 23 | 22.99% | 66.94% | 45.50% | 78.50% | 2001-10-10 to 2016-08-26 |
| **Mozilla Firefox** | 12,273 | 12,073 / 200 | 1,047 | 64 | 41.26% | 21.39% | 58.50% | 96.00% | 2002-08-08 to 2012-12-29 |
| **Mozilla Core** | 44,046 | 43,846 / 200 | 1,808 | 295 | 34.07% | 16.07% | 50.00% | 96.50% | 1997-03-28 to 2012-12-30 |
| **Thunderbird** | 2,773 | 2,573 / 200 | 346 | 23 | 48.84% | 52.61% | 59.50% | 89.00% | 2003-07-27 to 2012-12-19 |

---

## Canonical Benchmark Results

All metrics below are taken verbatim from [`results/canonical_results.json`](results/canonical_results.json) (`seed = 42`).

### 1. Single-Split Chronological Holdout (200 Test Bugs)

| Model | Eclipse IDE (Top-1 / MRR) | Mozilla Firefox (Top-1 / MRR) | Mozilla Core (Top-1 / MRR) | Thunderbird (Top-1 / MRR) |
| :--- | :---: | :---: | :---: | :---: |
| **Hybrid SPW + LTR (Proposed)** | **22.00% / 0.3119** | **24.50% / 0.3795** | **22.00% / 0.3139** | **35.50% / 0.4465** |
| Hybrid SPW + LTR + Recency (22-dim) | 26.50% / 0.3435 | 35.00% / 0.4455 | 30.50% / 0.3778 | 34.00% / 0.4422 |
| WSM-SPW | 4.50% / 0.1703 | 13.00% / 0.2506 | 16.50% / 0.2592 | 24.00% / 0.3712 |
| kNN Majority Voting | 18.00% / 0.2542 | 25.00% / 0.3580 | 21.00% / 0.2988 | 24.50% / 0.3513 |
| SVM (Candidate Space) | 19.50% / 0.2623 | 21.50% / 0.3258 | 22.00% / 0.2906 | 25.00% / 0.3417 |
| DistilRoBERTa (Dipongkor 2023, Cand. Space) | 16.50% / 0.2565 | 19.50% / 0.3022 | 17.00% / 0.2614 | 21.50% / 0.3127 |
| Alkhazi et al. (2020) [TF-IDF Pool] | 30.00% / 0.3702 | 37.00% / 0.4459 | 30.00% / 0.3596 | 39.50% / 0.4745 |
| Alkhazi et al. (2020) [Hybrid Pool] | 27.50% / 0.3483 | 37.50% / 0.4537 | 34.00% / 0.3957 | 39.50% / 0.4728 |

### 2. 5-Fold Expanding-Window Temporal Cross-Validation (Mean ± Std)

| Model | Eclipse IDE (Top-1 / MRR) | Mozilla Firefox (Top-1 / MRR) | Mozilla Core (Top-1 / MRR) | Thunderbird (Top-1 / MRR) |
| :--- | :---: | :---: | :---: | :---: |
| **Hybrid SPW + LTR (Proposed)** | **32.43±10.13% / 0.4254±0.0836** | **13.84±3.88% / 0.2160±0.0536** | **16.16±4.32% / 0.2334±0.0467** | **20.15±9.18% / 0.2787±0.0974** |
| Hybrid SPW + LTR + Recency (22-dim) | 31.46±3.04% / 0.4230±0.0360 | 17.72±5.44% / 0.2517±0.0594 | 19.80±4.92% / 0.2648±0.0497 | 21.59±8.00% / 0.2942±0.0892 |
| WSM-SPW | 15.35±8.92% / 0.2852±0.0868 | 8.48±2.60% / 0.1662±0.0298 | 9.72±2.78% / 0.1730±0.0379 | 17.10±5.88% / 0.2461±0.0712 |
| kNN Majority Voting | 25.19±6.78% / 0.3591±0.0699 | 11.88±4.58% / 0.1896±0.0549 | 13.56±3.97% / 0.2017±0.0480 | 16.52±6.32% / 0.2359±0.0674 |
| SVM (Candidate Space) | 23.77±4.31% / 0.3413±0.0558 | 8.68±3.30% / 0.1511±0.0468 | 12.84±4.87% / 0.1938±0.0545 | 15.65±6.77% / 0.2199±0.0651 |
| Alkhazi et al. (2020) [TF-IDF Pool] | 37.32±6.54% / 0.4614±0.0565 | 17.04±4.22% / 0.2367±0.0447 | 19.60±4.35% / 0.2502±0.0484 | 22.17±4.27% / 0.2922±0.0625 |
| Alkhazi et al. (2020) [Hybrid Pool] | 37.20±7.71% / 0.4606±0.0645 | 17.96±4.96% / 0.2549±0.0567 | 21.00±4.80% / 0.2719±0.0500 | 23.91±4.74% / 0.3059±0.0658 |

### Key Empirical Findings

- **Leakage correction**: results were regenerated after removing completion-time leakage (C-1) and post-triage field leakage (C-2). They are lower than earlier versions of this repository; the earlier results are archived in `results/original_canonical_results_pre_c1_c2.json`. Eclipse IDE lacks opening-time histories and is evaluated only with a conservative `Changed`-time proxy.
- **Baselines**: in 5-fold temporal CV, `Hybrid SPW + LTR` has significantly higher MRR than WSM, Popularity, kNN and SVM baselines on all four repositories (`p_holm <= 0.0032`).
- **Comparison with Alkhazi et al. (2020)**: the recency-aware baseline outperforms recency-free `Hybrid SPW + LTR` on all four repositories. `Hybrid SPW + LTR + Recency` surpasses Alkhazi `[TF-IDF Pool]` in CV MRR on Firefox (`p_strat = 0.0052`) and Core (`p_strat = 0.0111`); Alkhazi `[Hybrid Pool]` remains the strongest model overall.
- **SPW ablation**: Category B bug-developer interaction features drive the LTR gains (`p_holm = 0.0008` on Eclipse, Firefox and Core). SPW gives no statistically significant standalone CV MRR gain over `w/o SPW` or `PCA-6`, and trails `w/o SPW` on Eclipse (`p_holm = 0.0120`).
- **CPU-only latency (`K = 20`)**: mean end-to-end latency per bug is `38.51 ms` (Thunderbird), `62.25 ms` (Eclipse IDE), `81.22 ms` (Firefox) and `183.21 ms` (Core).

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

To confirm that every finding of the scientific integrity audit is resolved or disclosed in the current version:

```bash
python scripts/verify_corrected_state.py
```

`scripts/verify_scientific_integrity_audit.py` is kept as the historical record of the original defects. It passes only on the pre-correction snapshot (commit `909b395`), where CI runs it.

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
