"""
scripts/run_prototype_sensitivity.py — Prototype sentence sensitivity analysis.

Tests whether the pipeline's performance is robust to alternative formulations
of the six semantic prototype sentences. Addresses Reviewer Comment:
"The paper does not explain why these particular prototype sentences were
selected or whether alternative formulations would affect performance."

Three sentence sets are tested:
  SET A — Original (as in the paper)
  SET B — Concise (shorter, keyword-focused)
  SET C — Paraphrased (synonyms and different phrasing)

Run from project root:
    python scripts/run_prototype_sensitivity.py
    python scripts/run_prototype_sensitivity.py --datasets eclipse thunderbird
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.loaders.csv_loader import load as csv_load
from src.loaders.base import build_developers
from src.models.assigner import BugAssigner, PROTOTYPE_SENTENCES
from src.models.ltr_data_builder import LTRDataBuilder
from src.models.ltr_trainer import LTRTrainer

# ---------------------------------------------------------------------------
# Alternative prototype sentence sets
# ---------------------------------------------------------------------------

# SET B — Concise / keyword-focused
PROTOTYPE_SET_B = [
    # 0 — Experience
    "Senior developer, veteran, long-term project familiarity, legacy knowledge.",
    # 1 — Fix Time (urgency)
    "Urgent fix, P0 blocker, production down, emergency patch, immediate.",
    # 2 — Success Rate
    "High accuracy, zero defects, mission-critical, reliable, quality fix.",
    # 3 — Workload (capacity)
    "Low priority, minor, any developer, free capacity, non-urgent.",
    # 4 — Domain Skill
    "Specific module expert, specialised knowledge, domain authority.",
    # 5 — KNN Affinity
    "Similar past bugs, repeat pattern, familiar issue, known root cause.",
]

# SET C — Paraphrased / stylistically different
PROTOTYPE_SET_C = [
    # 0 — Experience
    (
        "An engineer who has been contributing to this project for years and "
        "understands its history, architecture, and technical debt is best suited."
    ),
    # 1 — Fix Time (urgency)
    (
        "The service is completely broken and causing immediate customer impact. "
        "A patch must go out within hours. Time-to-resolve is the primary concern."
    ),
    # 2 — Success Rate
    (
        "The consequences of a botched fix are severe. We need a developer with "
        "an impeccable history of delivering correct, regression-free patches."
    ),
    # 3 — Workload (capacity)
    (
        "This enhancement can wait. Route it to whoever has bandwidth right now. "
        "No deep expertise is needed — just a free developer."
    ),
    # 4 — Domain Skill
    (
        "Only a specialist in this exact subsystem or library can efficiently "
        "trace and resolve this failure."
    ),
    # 5 — KNN Affinity
    (
        "We have seen this type of defect many times before. The ideal assignee "
        "is the person who handled the most similar historical tickets."
    ),
]

PROTOTYPE_SETS = {
    "Original (Set A)": PROTOTYPE_SENTENCES,
    "Concise (Set B)":  PROTOTYPE_SET_B,
    "Paraphrased (Set C)": PROTOTYPE_SET_C,
}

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


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def evaluate_with_prototypes(
    assigner: BugAssigner,
    test_bugs: list,
    resolutions: dict,
    prototype_sentences: list[str],
    use_ltr: bool = True,
) -> dict:
    """
    Temporarily replace the assigner's prototype vectors with those computed
    from the given prototype_sentences, evaluate, then restore originals.
    """
    # Save original vectors
    original_vectors = assigner._prototype_vectors.copy()

    # Re-encode with new prototypes
    new_vectors = assigner._dense_model.encode(
        prototype_sentences, show_progress_bar=False
    )
    assigner._prototype_vectors = new_vectors

    # Evaluate
    assigner._use_ltr = use_ltr
    top1 = top3 = top5 = mrr_sum = no_assign = 0
    t0 = time.time()

    for bug in test_bugs:
        actual_dev_id = resolutions.get(bug.id)
        if actual_dev_id is None:
            no_assign += 1
            continue

        best, rankings, _, _ = assigner.assign(bug, k=20)
        if best is None:
            no_assign += 1
            continue

        ranked_ids = [d.id for d, _ in rankings]
        actual_pos = next(
            (r for r, did in enumerate(ranked_ids, 1) if did == actual_dev_id), None
        )
        if actual_pos is not None:
            mrr_sum += 1.0 / actual_pos
            if actual_pos == 1: top1 += 1
            if actual_pos <= 3: top3 += 1
            if actual_pos <= 5: top5 += 1

    # Restore original vectors
    assigner._prototype_vectors = original_vectors

    elapsed = time.time() - t0
    evaluated = len(test_bugs) - no_assign
    return {
        "top1": round(top1 / evaluated * 100, 2) if evaluated else 0.0,
        "top3": round(top3 / evaluated * 100, 2) if evaluated else 0.0,
        "top5": round(top5 / evaluated * 100, 2) if evaluated else 0.0,
        "mrr":  round(mrr_sum / evaluated, 4) if evaluated else 0.0,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Prototype sensitivity analysis.")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()),
                   choices=list(DATASETS.keys()))
    p.add_argument("--output-json", default="results/prototype_sensitivity_results.json")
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
        print(f"  {cfg['name']}")
        print(f"{'='*65}")

        bugs, dev_stats = csv_load(cfg["csv"])
        devs, resolutions = build_developers(dev_stats)
        resolvable = [b for b in bugs if b.id in resolutions]
        resolvable.sort(key=lambda b: getattr(b, "created_at", 0.0))

        n = cfg["test_size"]
        train_bugs = resolvable[:-n]
        test_bugs  = resolvable[-n:]

        print(f"  Train: {len(train_bugs):,} | Test: {n}")
        assigner = BugAssigner()
        assigner.fit(train_bugs, devs, resolutions)

        # Train LTR on original prototypes
        builder = LTRDataBuilder(assigner)
        X, y, groups, _ = builder.build_training_data(train_bugs, resolutions)
        trainer = LTRTrainer()
        trainer.train(X, y, groups)
        tmp = Path("models") / f"_protos_{key}.json"
        tmp.parent.mkdir(exist_ok=True)
        trainer.save_model(str(tmp))
        assigner.load_ltr_model(str(tmp))

        dataset_results = {}
        print(f"\n  {'Prototype Set':<26} {'Top-1':>7} {'Top-3':>7} {'Top-5':>7} {'MRR':>8}")
        print(f"  {'─'*58}")

        for set_name, sentences in PROTOTYPE_SETS.items():
            res = evaluate_with_prototypes(
                assigner, test_bugs, resolutions,
                prototype_sentences=sentences,
                use_ltr=True,
            )
            dataset_results[set_name] = res
            print(
                f"  {set_name:<26} {res['top1']:>6.2f}% {res['top3']:>6.2f}% "
                f"{res['top5']:>6.2f}% {res['mrr']:>8.4f}"
            )

        all_results[cfg["name"]] = dataset_results

    # Save
    out = Path(args.output_json)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] Saved to {out}")

    # LaTeX table
    print("\n\n%% ─── LATEX PROTOTYPE SENSITIVITY TABLE ───")
    ds_available = [cfg["name"] for k, cfg in DATASETS.items() if cfg["name"] in all_results]
    print(r"\begin{table}[h]")
    print(r"\centering")
    print(r"\caption{Prototype sentence sensitivity analysis: Top-1 Accuracy (\%) with three alternative formulations of the six semantic prototype sentences.}")
    print(r"\label{tab:proto_sensitivity}")
    print(r"\renewcommand{\arraystretch}{1.2}")
    print(r"\begin{tabular}{@{}l" + "c" * len(ds_available) + r"@{}}")
    print(r"\toprule")
    print(r"\textbf{Prototype Set} & " + " & ".join(f"\\textbf{{{d}}}" for d in ds_available) + r" \\")
    print(r"\midrule")
    for set_name in PROTOTYPE_SETS.keys():
        vals = []
        for ds in ds_available:
            r = all_results.get(ds, {}).get(set_name, {})
            vals.append(f"{r.get('top1', 0.0):.2f}")
        row = f"{set_name} & " + " & ".join(vals)
        print(row + r" \\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{table}")


if __name__ == "__main__":
    main()
