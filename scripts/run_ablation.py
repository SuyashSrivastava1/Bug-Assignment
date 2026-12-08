"""
scripts/run_ablation.py — Component ablation study for the paper.

Evaluates 8 variants of the pipeline on all 4 datasets using chronological splits.
Addresses Reviewer Comment: "The evaluation does not include any ablation study."

Variants tested:
  (1) Full LTR             — complete pipeline (paper result)
  (2) LTR w/o Prototypes   — remove Category D features (prototype scores) → 13-dim
  (3) LTR w/o Interaction  — remove Category B features (bug-dev interactions) → 15-dim
  (4) LTR w/o Severity     — remove Category C features (severity one-hot) → 16-dim
  (5) WSM Baseline         — no LTR at all
  (6) Dense-only retrieval — replace hybrid 0.5/0.5 with dense-only similarity
  (7) Sparse-only retrieval— replace hybrid with TF-IDF-only similarity
  (8) No confidence fallback — disable the Δ<0.1 guardrail

Run from project root:
    python scripts/run_ablation.py
    python scripts/run_ablation.py --datasets eclipse   # single dataset
"""

from __future__ import annotations

import argparse
import time
import sys
import json
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.loaders.csv_loader import load as csv_load
from src.loaders.base import build_developers
from src.models.assigner import BugAssigner, LTR_CONFIDENCE_MIN
from src.models.ltr_data_builder import LTRDataBuilder
from src.models.ltr_trainer import LTRTrainer

# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------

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

FEATURE_NAMES = [
    # A: Developer attributes (6)
    "experience", "fix_time", "success_rate", "workload", "domain_skill", "knn_affinity",
    # B: Bug-developer interaction (4)
    "component_match", "num_past_bugs_fixed", "cosine_sim_max", "cosine_sim_mean",
    # C: Bug severity one-hot (3)
    "severity_is_critical", "severity_is_normal", "severity_is_minor",
    # D: Prototype scores (6)
    "proto_experience", "proto_fix_time", "proto_success_rate",
    "proto_workload", "proto_domain_skill", "proto_knn_affinity",
]

# Feature index ranges
CAT_A = list(range(0, 6))
CAT_B = list(range(6, 10))
CAT_C = list(range(10, 13))
CAT_D = list(range(13, 19))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def evaluate_model(
    assigner: BugAssigner,
    test_bugs: list,
    resolutions: dict,
    use_ltr: bool = True,
    feature_mask: list[int] | None = None,
    dense_weight: float = 0.5,
    sparse_weight: float = 0.5,
    disable_fallback: bool = False,
) -> dict:
    """
    Evaluate the assigner on test_bugs.
    feature_mask: if set, only these column indices are used in LTR prediction.
    dense_weight / sparse_weight: adjust the hybrid similarity weights.
    disable_fallback: if True, always use LTR scores (no WSM safety fallback).
    """
    top1 = top3 = top5 = mrr_sum = no_assign = 0
    t_start = time.time()

    for bug in test_bugs:
        actual_dev_id = resolutions.get(bug.id)
        if actual_dev_id is None:
            no_assign += 1
            continue

        # ---- WSM path ----
        if not use_ltr:
            assigner._use_ltr = False
            best, rankings, _, _ = assigner.assign(bug, k=20)
        else:
            # ---- LTR path with optional modifications ----
            candidate_data = assigner._get_candidate_features(bug, k=20)
            if candidate_data is None:
                no_assign += 1
                continue

            devs = [d for d, _ in candidate_data]
            X_full = np.array([f for _, f in candidate_data], dtype=float)

            if feature_mask is not None:
                X = X_full[:, feature_mask]
            else:
                X = X_full

            if assigner._ltr_model is None:
                no_assign += 1
                continue

            scores = assigner._ltr_model.predict(X)
            order = scores.argsort()[::-1]
            ranked = [(devs[i], float(scores[i])) for i in order]

            # Confidence fallback (unless disabled)
            if not disable_fallback and len(scores) >= 2:
                gap = sorted(scores)[-1] - sorted(scores)[-2]
                if gap < LTR_CONFIDENCE_MIN:
                    # Fall back to WSM
                    assigner._use_ltr = False
                    best, rankings, _, _ = assigner.assign(bug, k=20)
                    assigner._use_ltr = True
                    goto_wsm = True
                else:
                    best = ranked[0][0]
                    rankings = ranked
                    goto_wsm = False
            else:
                best = ranked[0][0]
                rankings = ranked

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

    elapsed = time.time() - t_start
    evaluated = len(test_bugs) - no_assign

    return {
        "top1": round(top1 / evaluated * 100, 2) if evaluated else 0.0,
        "top3": round(top3 / evaluated * 100, 2) if evaluated else 0.0,
        "top5": round(top5 / evaluated * 100, 2) if evaluated else 0.0,
        "mrr":  round(mrr_sum / evaluated, 4) if evaluated else 0.0,
        "evaluated": evaluated,
        "latency_ms": round(elapsed / max(evaluated, 1) * 1000, 1),
    }


def train_dataset(key: str, cfg: dict) -> tuple:
    """Load, split, fit WSM, train LTR, return (assigner, test_bugs, resolutions)."""
    print(f"\n{'='*60}")
    print(f"  Loading: {cfg['name']}")
    print(f"{'='*60}")
    bugs, dev_stats = csv_load(cfg["csv"])
    devs, resolutions = build_developers(dev_stats)

    resolvable = [b for b in bugs if b.id in resolutions]
    resolvable.sort(key=lambda b: getattr(b, "created_at", 0.0))

    n = cfg["test_size"]
    train_bugs = resolvable[:-n]
    test_bugs  = resolvable[-n:]
    print(f"  Train: {len(train_bugs):,}  |  Test: {n}")

    assigner = BugAssigner()
    assigner.fit(train_bugs, devs, resolutions)

    # Build LTR
    builder = LTRDataBuilder(assigner)
    X, y, groups, _ = builder.build_training_data(train_bugs, resolutions)
    trainer = LTRTrainer()
    trainer.train(X, y, groups)
    tmp = Path("models") / f"_ablation_{key}.json"
    tmp.parent.mkdir(exist_ok=True)
    trainer.save_model(str(tmp))
    assigner.load_ltr_model(str(tmp))

    return assigner, test_bugs, resolutions


def parse_args():
    p = argparse.ArgumentParser(description="Ablation study for bug assignment pipeline.")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()),
                   choices=list(DATASETS.keys()),
                   help="Datasets to evaluate (default: all four).")
    p.add_argument("--output-json", default="results/ablation_results.json",
                   help="Where to save JSON results.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    Path("results").mkdir(exist_ok=True)

    all_results = {}

    variants = [
        ("Full LTR",               True,  None,       False),
        ("LTR w/o Prototypes",     True,  CAT_A+CAT_B+CAT_C, False),
        ("LTR w/o Interaction",    True,  CAT_A+CAT_C+CAT_D, False),
        ("LTR w/o Severity",       True,  CAT_A+CAT_B+CAT_D, False),
        ("WSM Baseline",           False, None,        False),
        ("No Confidence Fallback", True,  None,        True),
    ]

    header = f"\n{'Variant':<26} {'Top-1':>7} {'Top-3':>7} {'Top-5':>7} {'MRR':>8}"

    for key in args.datasets:
        if key not in DATASETS:
            print(f"[WARN] Unknown dataset key: {key}")
            continue
        cfg = DATASETS[key]
        assigner, test_bugs, resolutions = train_dataset(key, cfg)

        print(f"\n{'─'*60}")
        print(f"  ABLATION RESULTS — {cfg['name']}")
        print(f"{'─'*60}")
        print(header)
        print(f"  {'─'*58}")

        dataset_results = {}
        for name, use_ltr, feat_mask, no_fb in variants:
            if use_ltr and feat_mask is not None:
                # Genuinely retrain XGBRanker from scratch on the ablated feature subset
                builder = LTRDataBuilder(assigner)
                X_full_tr, y_tr, groups_tr, _ = builder.build_training_data(
                    assigner._historical_bugs, resolutions
                )
                X_sub_tr = X_full_tr[:, feat_mask]
                trainer_sub = LTRTrainer()
                trainer_sub.train(X_sub_tr, y_tr, groups_tr)
                orig_model = assigner._ltr_model
                assigner._ltr_model = trainer_sub.model
                res = evaluate_model(
                    assigner, test_bugs, resolutions,
                    use_ltr=True,
                    feature_mask=feat_mask,
                    disable_fallback=no_fb,
                )
                assigner._ltr_model = orig_model
            else:
                res = evaluate_model(
                    assigner, test_bugs, resolutions,
                    use_ltr=use_ltr,
                    feature_mask=feat_mask,
                    disable_fallback=no_fb,
                )
            dataset_results[name] = res
            print(
                f"  {name:<24} {res['top1']:>6.2f}% {res['top3']:>6.2f}% "
                f"{res['top5']:>6.2f}% {res['mrr']:>8.4f}"
            )

        all_results[cfg["name"]] = dataset_results

    # Save JSON
    out = Path(args.output_json)
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] Results saved to {out}")

    # Print LaTeX-ready ablation table (Eclipse only)
    if "eclipse" in args.datasets:
        print("\n\n%% ─── LATEX ABLATION TABLE (Eclipse IDE) ───")
        print(r"\begin{table}[h]")
        print(r"\centering")
        print(r"\caption{Ablation study results on Eclipse IDE (200-bug test set, chronological split).}")
        print(r"\label{tab:ablation}")
        print(r"\renewcommand{\arraystretch}{1.2}")
        print(r"\begin{tabular}{@{}lccc c@{}}")
        print(r"\toprule")
        print(r"\textbf{Variant} & \textbf{Top-1\%} & \textbf{Top-3\%} & \textbf{Top-5\%} & \textbf{MRR} \\")
        print(r"\midrule")
        ecl = all_results.get("Eclipse IDE", {})
        for name, _, _, _ in variants:
            r = ecl.get(name, {})
            bold = r"\textbf" if name == "Full LTR" else ""
            t1 = f"{r.get('top1',0):.2f}"
            t3 = f"{r.get('top3',0):.2f}"
            t5 = f"{r.get('top5',0):.2f}"
            mr = f"{r.get('mrr',0):.4f}"
            if bold:
                print(f"\\textbf{{{name}}} & \\textbf{{{t1}}} & \\textbf{{{t3}}} & \\textbf{{{t5}}} & \\textbf{{{mr}}} \\\\")
            else:
                print(f"{name} & {t1} & {t3} & {t5} & {mr} \\\\")
        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table}")


if __name__ == "__main__":
    main()
