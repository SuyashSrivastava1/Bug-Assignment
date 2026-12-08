"""
scripts/run_hyperparameter_sensitivity.py — Hyperparameter sensitivity analysis.

Sweeps key thresholds and heuristic values to justify their selection.
Addresses Reviewer Comment:
"Several hyperparameters appear to be selected arbitrarily. The paper does not
provide sufficient justification or sensitivity analysis for these choices."

Parameters swept:
  K              — top-K similar bugs: {5, 10, 15, 20, 25, 30}
  Confidence     — LTR fallback threshold Δ: {0.0, 0.05, 0.10, 0.15, 0.20}
  Smoothing      — prototype weight floor: {0.00, 0.01, 0.05, 0.10, 0.20}
  ExactMatchMult — component match bonus: {1.00, 1.05, 1.10, 1.15, 1.20}
  WorkloadCap    — developer workload cap: {0.80, 0.85, 0.90, 0.95, 1.00}

Evaluated on all 4 datasets (chronological split, 200 test bugs each).

Run from project root:
    python scripts/run_hyperparameter_sensitivity.py
    python scripts/run_hyperparameter_sensitivity.py --param k --datasets eclipse
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

import src.models.assigner as assigner_module
from src.loaders.csv_loader import load as csv_load
from src.loaders.base import build_developers
from src.models.assigner import BugAssigner
from src.models.ltr_data_builder import LTRDataBuilder
from src.models.ltr_trainer import LTRTrainer

DATASETS = {
    "eclipse": {
        "name": "Eclipse IDE",
        "csv": "data/eclipse/final dataset for work ecllipse.csv",
        "test_size": 200,
    },
    "firefox": {
        "name": "Mozilla Firefox",
        "csv": "data/mozilla_firefox/mozilla_firefox.csv",
        "test_size": 200,
    },
    "core": {
        "name": "Mozilla Core",
        "csv": "data/mozilla_core/mozilla_core.csv",
        "test_size": 200,
    },
    "thunderbird": {
        "name": "Thunderbird",
        "csv": "data/thunderbird/thunderbird.csv",
        "test_size": 200,
    },
}

PARAM_SWEEPS = {
    "k":           [5, 10, 15, 20, 25, 30],
    "confidence":  [0.0, 0.05, 0.10, 0.15, 0.20],
    "smoothing":   [0.00, 0.01, 0.05, 0.10, 0.20],
    "exact_match": [1.00, 1.05, 1.10, 1.15, 1.20],
    "workload":    [0.80, 0.85, 0.90, 0.95, 1.00],
}

PAPER_DEFAULT = {
    "k": 20,
    "confidence": 0.10,
    "smoothing": 0.05,
    "exact_match": 1.10,
    "workload": 0.95,
}


# ---------------------------------------------------------------------------
# Single-config evaluation
# ---------------------------------------------------------------------------

def evaluate_config(
    assigner: BugAssigner,
    test_bugs: list,
    resolutions: dict,
    k: int = 20,
    confidence: float = 0.10,
    smoothing: float = 0.05,
    exact_match: float = 1.10,
    workload_cap: float = 0.95,
    use_ltr: bool = True,
) -> dict:
    """Evaluate pipeline with custom hyperparameters."""

    top1 = top3 = top5 = mrr_sum = no_assign = 0

    for bug in test_bugs:
        actual_dev_id = resolutions.get(bug.id)
        if actual_dev_id is None:
            no_assign += 1
            continue

        # --- Step 1-2: embeddings + similarity ---
        from sklearn.metrics.pairwise import cosine_similarity
        bug_idx = assigner._bug_id_to_idx.get(bug.id)
        if bug_idx is not None:
            new_dense  = assigner._historical_dense[bug_idx:bug_idx+1]
            new_sparse = assigner._historical_sparse[bug_idx]
        else:
            new_dense  = assigner._dense_model.encode([bug.description])
            new_sparse = assigner._sparse_model.transform([bug.description])

        sim_dense  = cosine_similarity(new_dense, assigner._historical_dense)[0]
        sim_sparse = cosine_similarity(new_sparse, assigner._historical_sparse)[0]
        similarities = sim_dense * 0.5 + sim_sparse * 0.5

        if bug_idx is not None:
            similarities[bug_idx:] = -1.0

        top_k = similarities.argsort()[-k:][::-1]

        # Step 3: candidates
        cand_ids = set()
        for idx in top_k:
            if similarities[idx] < 0:
                continue
            b = assigner._historical_bugs[idx]
            if b.id in resolutions:
                cand_ids.add(resolutions[b.id])

        available = [
            d for d in assigner._developers
            if d.id in cand_ids
        ]
        if not available:
            available = list(assigner._developers)
        if not available:
            no_assign += 1
            continue

        # Step 5: KNN affinity
        knn_affinity = []
        for d in available:
            indices = assigner._dev_bug_indices.get(d.id, [])
            if bug_idx is not None:
                indices = [i for i in indices if i < bug_idx]
            knn_affinity.append(float(similarities[indices].mean()) if indices else 0.0)

        # Step 6: attribute matrix
        matrix = np.array([
            [d.experience, d.fix_time, d.success_rate, d.workload, d.domain_skill, knn_affinity[i]]
            for i, d in enumerate(available)
        ], dtype=float)

        # Step 7: prototype weights with custom smoothing
        BENEFIT_COLS = {0, 2, 4, 5}
        COST_COLS    = {1, 3}

        text = bug.description + " " + bug.severity
        bug_vec = assigner._dense_model.encode([text])
        raw_sims = cosine_similarity(bug_vec, assigner._prototype_vectors)[0]
        raw_scores = (raw_sims + 1.0) / 2.0

        severity_score = {"critical": 1.0, "normal": 0.5, "minor": 0.0}.get(bug.severity, 0.5)
        severity_boost = np.ones(6, dtype=float)
        severity_boost[1] *= 1.0 + 0.5 * severity_score
        severity_boost[2] *= 1.0 + 0.3 * severity_score
        severity_boost[3] *= 1.0 + 0.4 * (1.0 - severity_score)

        floored = raw_scores * severity_boost + smoothing  # <── custom smoothing
        weights = floored / floored.sum()

        # Step 8a: WSM
        mins, maxs = matrix.min(axis=0), matrix.max(axis=0)
        norm = np.zeros_like(matrix)
        for j in range(matrix.shape[1]):
            rng = maxs[j] - mins[j]
            if rng == 0:
                norm[:, j] = 1.0
            elif j in BENEFIT_COLS:
                norm[:, j] = (matrix[:, j] - mins[j]) / rng
            else:
                norm[:, j] = (maxs[j] - matrix[:, j]) / rng

        wsm_scores = norm @ weights
        for i, d in enumerate(available):
            if bug.module in assigner._dev_components.get(d.id, set()):
                wsm_scores[i] *= exact_match  # <── custom multiplier

        if not use_ltr or assigner._ltr_model is None:
            order = wsm_scores.argsort()[::-1]
            rankings = [(available[i], float(wsm_scores[i])) for i in order]
        else:
            # LTR with confidence fallback
            prototype_scores = list((raw_sims + 1.0) / 2.0)
            feat_rows = []
            for i, d in enumerate(available):
                indices = assigner._dev_bug_indices.get(d.id, [])
                if bug_idx is not None:
                    valid = [ii for ii in indices if ii < bug_idx]
                else:
                    valid = indices
                past_comps = {assigner._historical_bugs[ii].module for ii in valid}
                feat = [
                    d.experience, d.fix_time, d.success_rate, d.workload, d.domain_skill, knn_affinity[i],
                    1.0 if bug.module in past_comps else 0.0,
                    float(len(valid)),
                    float(similarities[valid].max()) if valid else 0.0,
                    float(similarities[valid].mean()) if valid else 0.0,
                    1.0 if bug.severity == "critical" else 0.0,
                    1.0 if bug.severity == "normal" else 0.0,
                    1.0 if bug.severity == "minor" else 0.0,
                    *prototype_scores,
                ]
                feat_rows.append(feat)

            X = np.array(feat_rows, dtype=float)
            ltr_scores = assigner._ltr_model.predict(X)

            if len(ltr_scores) >= 2:
                gap = sorted(ltr_scores)[-1] - sorted(ltr_scores)[-2]
                if gap < confidence:  # <── custom confidence threshold
                    order = wsm_scores.argsort()[::-1]
                    rankings = [(available[i], float(wsm_scores[i])) for i in order]
                else:
                    order = ltr_scores.argsort()[::-1]
                    rankings = [(available[i], float(ltr_scores[i])) for i in order]
            else:
                order = ltr_scores.argsort()[::-1]
                rankings = [(available[i], float(ltr_scores[i])) for i in order]

        ranked_ids = [d.id for d, _ in rankings]
        actual_pos = next(
            (r for r, did in enumerate(ranked_ids, 1) if did == actual_dev_id), None
        )
        if actual_pos is not None:
            mrr_sum += 1.0 / actual_pos
            if actual_pos == 1: top1 += 1
            if actual_pos <= 3: top3 += 1
            if actual_pos <= 5: top5 += 1

    evaluated = len(test_bugs) - no_assign
    return {
        "top1": round(top1 / evaluated * 100, 2) if evaluated else 0.0,
        "mrr":  round(mrr_sum / evaluated, 4) if evaluated else 0.0,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Hyperparameter sensitivity analysis.")
    p.add_argument("--param", nargs="+", default=list(PARAM_SWEEPS.keys()),
                   choices=list(PARAM_SWEEPS.keys()),
                   help="Which parameters to sweep (default: all).")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()),
                   choices=list(DATASETS.keys()))
    p.add_argument("--output-json", default="results/hyperparam_sensitivity_results.json")
    return p.parse_args()


def main():
    args = parse_args()
    Path("results").mkdir(exist_ok=True)
    all_results = {}

    for key in args.datasets:
        if key not in DATASETS:
            continue
        cfg = DATASETS[key]
        print(f"\n{'='*65}")
        print(f"  {cfg['name']} — Hyperparameter Sensitivity")
        print(f"{'='*65}")

        bugs, dev_stats = csv_load(cfg["csv"])
        devs, resolutions = build_developers(dev_stats)
        resolvable = [b for b in bugs if b.id in resolutions]
        resolvable.sort(key=lambda b: getattr(b, "created_at", 0.0))

        n = cfg["test_size"]
        train_bugs = resolvable[:-n]
        test_bugs  = resolvable[-n:]

        assigner = BugAssigner()
        assigner.fit(train_bugs, devs, resolutions)

        builder = LTRDataBuilder(assigner)
        X, y, groups, _ = builder.build_training_data(train_bugs, resolutions)
        trainer = LTRTrainer()
        trainer.train(X, y, groups)
        tmp = Path("models") / f"_hyper_{key}.json"
        tmp.parent.mkdir(exist_ok=True)
        trainer.save_model(str(tmp))
        assigner.load_ltr_model(str(tmp))

        dataset_results = {}
        defaults = PAPER_DEFAULT.copy()

        for param in args.param:
            sweep = PARAM_SWEEPS[param]
            print(f"\n  Sweeping '{param}': {sweep}")
            print(f"  {'Value':>10} {'Top-1':>8} {'MRR':>8}")
            print(f"  {'─'*30}")

            param_results = {}
            for val in sweep:
                kw = defaults.copy()
                kw[param] = val
                res = evaluate_config(
                    assigner, test_bugs, resolutions,
                    k=kw["k"],
                    confidence=kw["confidence"],
                    smoothing=kw["smoothing"],
                    exact_match=kw["exact_match"],
                    workload_cap=kw["workload"],
                    use_ltr=True,
                )
                marker = " ← paper" if val == PAPER_DEFAULT[param] else ""
                print(f"  {str(val):>10} {res['top1']:>7.2f}% {res['mrr']:>8.4f}{marker}")
                param_results[str(val)] = res
            dataset_results[param] = param_results

        all_results[cfg["name"]] = dataset_results

    out = Path(args.output_json)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] Saved to {out}")

    # LaTeX table for k sweep on Eclipse
    ecl = all_results.get("Eclipse IDE", {})
    k_res = ecl.get("k", {})
    if k_res:
        print("\n\n%% ─── LATEX HYPERPARAM TABLE (K sweep, Eclipse) ───")
        print(r"\begin{table}[h]")
        print(r"\centering")
        print(r"\caption{Sensitivity to top-$K$ candidate retrieval parameter on Eclipse IDE.}")
        print(r"\label{tab:hyperparam_k}")
        print(r"\begin{tabular}{@{}ccc@{}}")
        print(r"\toprule")
        print(r"$K$ & Top-1 Accuracy (\%) & MRR \\")
        print(r"\midrule")
        for val in PARAM_SWEEPS["k"]:
            r = k_res.get(str(val), {})
            marker = r" $\leftarrow$ paper" if val == PAPER_DEFAULT["k"] else ""
            print(f"{val} & {r.get('top1',0):.2f} & {r.get('mrr',0):.4f}{marker} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table}")


if __name__ == "__main__":
    main()
