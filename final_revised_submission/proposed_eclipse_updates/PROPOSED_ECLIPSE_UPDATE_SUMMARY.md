# Proposed Eclipse IDE DistilRoBERTa Table & Claim Updates (Review Only — Official Artifacts Untouched)

**Status:** Proposed replacement artifacts for author review. **No** tracked files in `results/canonical_results.json`, `tables/*.tex`, `figures/*.pdf`, `Main_Manuscript.pdf`, or `Highlighted_Manuscript.pdf` have been modified.

---

## 1. Root-Cause Verification (Confirmed via Original Checkpoint Metadata)

- **Historical Checkpoint (`final_revised_submission/repro_evidence_0af7aba/historical_eclipse_meta.json`, originally `models/transformer_clf_eclipse/meta.json`):**
  - `epochs: 5`, **`batch_size: 32`**, `lr: 5e-5`, `seed: 42`, `data_hash: "e6fddaaea959"` (no `schema_version`, `max_length`, or `revision` recorded; trained earlier by `scripts/run_baselines.py` at `max_length=64` and `batch_size=32`, then reused by the former `data_hash`-only shortcut in `scripts/run_all_experiments.py`).
  - `epoch_losses`: `[3.2559, 2.1669, 1.9255, 1.7692, 1.6637]` (`train_time_s: 4359.88`).
- **Freshly Reproduced Checkpoint (`final_revised_submission/repro_evidence_0af7aba/reproduced_eclipse_meta.json`, commit `0af7aba`):**
  - `schema_version: 2`, `revision: "fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b"`, `epochs: 5`, **`batch_size: 64`**, **`max_length: 48`**, `lr: 5e-5`, `seed: 42`, `data_hash: "e6fddaaea959"`.
  - `epoch_losses`: `[3.5425, 2.3207, 2.0592, 1.9132, 1.8262]` (`train_time_s: 3180.62`).
- **Control Confirmation on Mozilla Firefox:** On Firefox, both the original workspace and the isolated clone trained at `epochs=3, batch_size=64, max_length=48` and produced **identical** epoch losses (`[5.6877, 4.6315, 4.3885]`) and **identical** test metrics (`26.50% / 0.3610` Cand. Space; `28.00% / 0.3536` Full Pool).

---

## 2. Exact Metric & Significance Changes (Eclipse IDE, `N=200`)

| Metric | Published (`canonical_results.json`) | Reproduced (`0af7aba`) | Diff |
| :--- | :---: | :---: | :---: |
| DistilRoBERTa (Cand. Space) Top-1 / Top-3 / Top-5 / MRR | `17.50% / 32.50% / 43.50% / 0.2705` | `18.00% / 34.50% / 43.00% / 0.2783` | `+0.50 pp / +2.00 pp / -0.50 pp / +0.0078` |
| DistilRoBERTa (Full Pool) Top-1 / Top-3 / Top-5 / MRR | `16.00% / 26.50% / 36.00% / 0.2617` | `15.50% / 28.50% / 35.00% / 0.2645` | `-0.50 pp / +2.00 pp / -1.00 pp / +0.0028` |
| Cand. Space Cond. Stage-2 Top-1 / Top-3 / Top-5 / MRR | `35.71% / 66.33% / 88.78% / 0.5519` | `36.73% / 70.41% / 87.76% / 0.5680` | `+1.02 pp / +4.08 pp / -1.02 pp / +0.0161` |
| Cand. Space $\Delta\text{Top-1}$ (pp) [95% CI] | `+6.00 [+0.50, +11.50]` | `+5.50 [+0.50, +11.00]` | `-0.50 pp` |
| Cand. Space Top-1 $p_{\text{raw}}$ / $p_{\text{holm}}$ / McNemar $p$ | `0.0414 / 0.1656 / 0.0501 (22/10)` | `0.0480 / 0.1920 / 0.0614 (20/9)` | `+0.0066 / +0.0264 / +0.0113` |
| **Cand. Space $\Delta\text{MRR}$ [95% CI]** | **`+0.0635 [+0.0274, +0.1004]`** | **`+0.0556 [+0.0224, +0.0905]`** | **`-0.0079`** |
| **Cand. Space MRR $p_{\text{raw}}$ / $p_{\text{holm}}$** | **`0.0006 / 0.0036` ($\dagger$, $<0.01$)** | **`0.0019 / 0.0114` ($*$, $<0.05$)** | **`+0.0013 / +0.0078`** |
| Full Pool $\Delta\text{Top-1}$ (pp) / $p_{\text{raw}}$ / $p_{\text{holm}}$ / McNemar $p$ | `+7.50 / 0.0164 / 0.1160 / 0.0201` | `+8.00 / 0.0063 / 0.0504 / 0.0090` | `+0.50 / -0.0101 / -0.0656 / -0.0111` |
| Full Pool $\Delta\text{MRR}$ / $p_{\text{raw}}$ / $p_{\text{holm}}$ | `+0.0723 / 0.0027 / 0.0135` ($*$) | `+0.0695 / 0.0031 / 0.0155` ($*$) | `-0.0028 / +0.0004 / +0.0020` |

### Why Candidate-Space MRR $p_{\text{holm}}$ Changed from `0.0036` to `0.0114`
In the 13-comparison Holm-Bonferroni family (`single_split_significance`), 7 baselines (`WSM-SPW`, `WSM-Uniform`, `Popularity`, `BM25`, `SBERT`, `kNN`, `TF-IDF`) have raw MRR $p \le 0.0001$, leaving `DistilRoBERTa (Cand. Space)` at rank 8 with Holm step-down multiplier $13 - 7 = 6$. Thus, the small raw bootstrap shift (`0.0006` → `0.0019`) scales by `6×` (`0.0036` → `0.0114`), moving the Eclipse Candidate-Space marker in `tab_baselines.tex` from `^{\dagger\uparrow}` ($p_{\text{adj}} < 0.01$) to `^{*\uparrow}` ($p_{\text{adj}} < 0.05$). (Cascading step-down updates also adjust 3 non-significant Top-1 $p_{\text{holm}}$ values for `TF-IDF`, `kNN`, and `Alkhazi [TF-IDF]`.)

---

## 3. Impact on Manuscript Claims & Qualitative Conclusions

- **Proposed Replacement Tables & Diffs Included Here:**
  - `tab_baselines.tex` and `tab_baselines.tex.diff` (`4` lines changed)
  - `tab_single_split_significance.tex` and `tab_single_split_significance.tex.diff` (`10` lines changed)
- **Manuscript Prose Affected if Adopted:**
  - Section V-B ("Fair Evaluation of SVM and Fine-Tuned DistilRoBERTa"): Candidate-Space DistilRoBERTa Top-1 gain on Eclipse becomes `+5.5 pp` (range across 4 repos becomes `+5.0 to +9.5 pp` unchanged, since Firefox is `+5.0 pp` and Thunderbird is `+9.5 pp`), and Holm-adjusted MRR significance becomes `$p_{\mathrm{adj}} < 0.01$` on **Firefox and Thunderbird** and `$p_{\mathrm{adj}} < 0.05$` on **Eclipse and Mozilla Core** (instead of `< 0.01` on Eclipse).
- **Do Qualitative Conclusions Change?** **No.** Hybrid SPW + LTR still outperforms DistilRoBERTa (both Candidate-Space and Full-Pool) in Top-1, Top-3, Top-5, and MRR on all four repositories, with statistically significant MRR gains ($p_{\text{holm}} < 0.05$) on all four repositories.
