"""
scripts/run_temporal_cv.py — 5-fold temporal cross-validation + bootstrap significance test.

Addresses Reviewer Comment:
"The experiments use a single chronological train-test split with only 200 bugs
in the test set. The authors should provide stronger experimental validation,
such as multiple temporal splits or repeated evaluations, and report statistical
significance tests to demonstrate that the improvements are statistically meaningful."

Method:
  - Divide each dataset chronologically into 5 successive temporal folds.
  - For each fold: earlier bugs = train, later bugs = test (no leakage).
  - Train WSM baseline and XGBRanker LTR on each fold's training set.
  - Report mean ± std Top-1, Top-3, Top-5, MRR across folds.
  - Run a paired bootstrap test (10,000 resamples) on per-bug
    reciprocal rank gains: LTR vs WSM.

Run from project root:
    python scripts/run_temporal_cv.py
    python scripts/run_temporal_cv.py --datasets eclipse thunderbird --n-folds 3
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.loaders.csv_loader import load as csv_load
from src.loaders.base import build_developers
from src.models.assigner import BugAssigner
from src.models.ltr_data_builder import LTRDataBuilder
from src.models.ltr_trainer import LTRTrainer

DATASETS = {
    "eclipse": {
        "name": "Eclipse IDE",
        "csv": "data/eclipse/final dataset for work ecllipse.csv",
        "min_test": 150,
    },
    "firefox": {
        "name": "Mozilla Firefox",
        "csv": "data/mozilla_firefox/mozilla_firefox.csv",
        "min_test": 150,
    },
    "core": {
        "name": "Mozilla Core",
        "csv": "data/mozilla_core/mozilla_core.csv",
        "min_test": 200,
    },
    "thunderbird": {
        "name": "Thunderbird",
        "csv": "data/thunderbird/thunderbird.csv",
        "min_test": 100,
    },
}


# ---------------------------------------------------------------------------
# Per-bug evaluation (returns list of reciprocal ranks)
# ---------------------------------------------------------------------------

def evaluate_per_bug(
    assigner: BugAssigner,
    test_bugs: list,
    resolutions: dict,
    use_ltr: bool,
) -> list[float]:
    """Return per-bug reciprocal rank (0 if not ranked)."""
    assigner._use_ltr = use_ltr
    rr_list = []
    for bug in test_bugs:
        actual_dev_id = resolutions.get(bug.id)
        if actual_dev_id is None:
            continue
        best, rankings, _, _ = assigner.assign(bug, k=20)
        if best is None:
            rr_list.append(0.0)
            continue
        ranked_ids = [d.id for d, _ in rankings]
        actual_pos = next(
            (r for r, did in enumerate(ranked_ids, 1) if did == actual_dev_id), None
        )
        rr_list.append(1.0 / actual_pos if actual_pos else 0.0)
    return rr_list


def rr_to_metrics(rr_list: list[float]) -> dict:
    if not rr_list:
        return {"top1": 0.0, "top3": 0.0, "top5": 0.0, "mrr": 0.0}
    arr = np.array(rr_list)
    return {
        "top1": round(float((arr >= 1.0).mean() * 100), 2),
        "top3": round(float((arr >= 1/3).mean() * 100), 2),
        "top5": round(float((arr >= 0.2).mean() * 100), 2),
        "mrr":  round(float(arr.mean()), 4),
    }


# ---------------------------------------------------------------------------
# Bootstrap significance test
# ---------------------------------------------------------------------------

def bootstrap_test(
    rr_wsm: list[float],
    rr_ltr: list[float],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> dict:
    """
    Paired bootstrap test comparing LTR vs WSM using MRR as the test statistic.
    H0: mean(LTR gains) = 0   (no improvement over WSM)
    Returns p-value (one-tailed: P(bootstrap_diff >= observed_diff | H0)).
    """
    rng = np.random.RandomState(seed)
    n = min(len(rr_wsm), len(rr_ltr))
    wsm = np.array(rr_wsm[:n])
    ltr = np.array(rr_ltr[:n])
    gains = ltr - wsm

    observed_diff = gains.mean()

    # Centre the gains under H0 (subtract observed mean)
    centred = gains - observed_diff
    count = 0
    for _ in range(n_resamples):
        sample = rng.choice(centred, size=n, replace=True)
        if sample.mean() >= observed_diff:
            count += 1

    p_value = count / n_resamples
    return {
        "observed_mrr_gain": round(float(observed_diff), 4),
        "p_value": round(p_value, 4),
        "n_bugs": n,
        "n_resamples": n_resamples,
        "significant_at_0.05": p_value < 0.05,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Temporal 5-fold cross-validation.")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()),
                   choices=list(DATASETS.keys()))
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    p.add_argument("--output-json", default="results/temporal_cv_results.json")
    return p.parse_args()


def main():
    args = parse_args()
    Path("results").mkdir(exist_ok=True)
    all_results = {}

    # ----- TIME ESTIMATE UPFRONT -----
    print("=" * 70)
    print("  Temporal 5-Fold Cross-Validation — Time Estimate")
    print("=" * 70)
    print("  Per-fold cost = embed_cache_hit + ltr_train + 200-bug_eval")
    print("  Embedding encoding is CACHED — only LTR training + eval vary.")
    print()
    estimate_table = [
        ("Eclipse IDE",     "9,800", "~10s/fold",  "~1–2 min total"),
        ("Mozilla Firefox", "15,190","~20s/fold",  "~2–3 min total"),
        ("Mozilla Core",   "85,344","~5–8 min/fold","~30–40 min total (largest)"),
        ("Thunderbird",     "5,028", "~5s/fold",   "~1 min total"),
    ]
    print(f"  {'Dataset':<20} {'Train size':>12} {'Per fold':>14} {'All 5 folds':>16}")
    print(f"  {'─'*66}")
    for ds, sz, per, total in estimate_table:
        print(f"  {ds:<20} {sz:>12} {per:>14} {total:>16}")
    print()
    print("  NOTE: Mozilla Core is the bottleneck (~30–40 min). Please ensure")
    print("  caches exist in models/ (run run_all_experiments.py first).")
    print("=" * 70)
    print()

    for key in args.datasets:
        if key not in DATASETS:
            continue
        cfg = DATASETS[key]
        print(f"\n{'='*70}")
        print(f"  {cfg['name']} — {args.n_folds}-Fold Temporal CV")
        print(f"{'='*70}")

        bugs, dev_stats = csv_load(cfg["csv"])
        devs, resolutions = build_developers(dev_stats)
        resolvable = [b for b in bugs if b.id in resolutions]
        resolvable.sort(key=lambda b: getattr(b, "created_at", 0.0))  # chronological

        total_bugs = len(resolvable)
        fold_size = total_bugs // args.n_folds
        min_test = cfg["min_test"]
        test_per_fold = max(min_test, fold_size // (args.n_folds - 1))
        test_per_fold = min(test_per_fold, fold_size)

        print(f"  Total resolvable bugs: {total_bugs:,}")
        print(f"  Fold size: ~{fold_size:,} | Test per fold: {test_per_fold}")

        wsm_fold_metrics = []
        ltr_fold_metrics = []
        all_rr_wsm = []
        all_rr_ltr = []

        for fold in range(1, args.n_folds + 1):
            # Temporal split: fold F uses bugs[0..fold_end-test] as train,
            # bugs[fold_end-test..fold_end] as test
            fold_end   = fold * fold_size
            fold_start = max(0, fold_end - test_per_fold)
            test_bugs  = resolvable[fold_start:fold_end]
            train_bugs = resolvable[:fold_start]

            if len(train_bugs) < 50 or len(test_bugs) < 10:
                print(f"  Fold {fold}: insufficient data, skipping.")
                continue

            t0 = time.time()
            print(f"\n  Fold {fold}/{args.n_folds}: train={len(train_bugs):,}, test={len(test_bugs):,}")

            # Fit assigner
            assigner = BugAssigner()
            assigner.fit(train_bugs, devs, resolutions)

            # Train LTR
            builder = LTRDataBuilder(assigner)
            X, y, groups, _ = builder.build_training_data(train_bugs, resolutions)
            if len(X) == 0:
                print(f"  Fold {fold}: empty LTR feature matrix, skipping.")
                continue
            trainer = LTRTrainer()
            trainer.train(X, y, groups)
            tmp = Path("models") / f"_tcv_{key}_fold{fold}.json"
            tmp.parent.mkdir(exist_ok=True)
            trainer.save_model(str(tmp))
            assigner.load_ltr_model(str(tmp))

            # Evaluate WSM
            rr_wsm = evaluate_per_bug(assigner, test_bugs, resolutions, use_ltr=False)
            wsm_m = rr_to_metrics(rr_wsm)

            # Evaluate LTR
            rr_ltr = evaluate_per_bug(assigner, test_bugs, resolutions, use_ltr=True)
            ltr_m = rr_to_metrics(rr_ltr)

            all_rr_wsm.extend(rr_wsm)
            all_rr_ltr.extend(rr_ltr)

            elapsed = time.time() - t0
            wsm_fold_metrics.append(wsm_m)
            ltr_fold_metrics.append(ltr_m)

            print(
                f"    WSM:  Top-1={wsm_m['top1']:.2f}%  Top-3={wsm_m['top3']:.2f}%  "
                f"MRR={wsm_m['mrr']:.4f}"
            )
            print(
                f"    LTR:  Top-1={ltr_m['top1']:.2f}%  Top-3={ltr_m['top3']:.2f}%  "
                f"MRR={ltr_m['mrr']:.4f}   [{elapsed:.0f}s]"
            )

            # Clean up temp model
            tmp.unlink(missing_ok=True)
            (tmp.with_suffix(".meta.json")).unlink(missing_ok=True)

        if not wsm_fold_metrics:
            print("  No valid folds completed.")
            continue

        # Aggregate stats
        def agg(metrics_list, key_):
            vals = [m[key_] for m in metrics_list]
            return round(np.mean(vals), 2), round(np.std(vals), 2)

        wsm_t1_m, wsm_t1_s = agg(wsm_fold_metrics, "top1")
        ltr_t1_m, ltr_t1_s = agg(ltr_fold_metrics, "top1")
        wsm_t3_m, wsm_t3_s = agg(wsm_fold_metrics, "top3")
        ltr_t3_m, ltr_t3_s = agg(ltr_fold_metrics, "top3")
        wsm_mrr_m, wsm_mrr_s = agg(wsm_fold_metrics, "mrr")
        ltr_mrr_m, ltr_mrr_s = agg(ltr_fold_metrics, "mrr")

        # Bootstrap significance test
        bootstrap = bootstrap_test(all_rr_wsm, all_rr_ltr, n_resamples=args.n_bootstrap)

        print(f"\n  ── Aggregated ({args.n_folds}-fold) ──────────────────────────────")
        print(f"  {'':4} {'Top-1':>14} {'Top-3':>14} {'MRR':>14}")
        print(f"  WSM   {wsm_t1_m:>6.2f}±{wsm_t1_s:>4.2f}%  {wsm_t3_m:>6.2f}±{wsm_t3_s:>4.2f}%  {wsm_mrr_m:>6.4f}±{wsm_mrr_s:>6.4f}")
        print(f"  LTR   {ltr_t1_m:>6.2f}±{ltr_t1_s:>4.2f}%  {ltr_t3_m:>6.2f}±{ltr_t3_s:>4.2f}%  {ltr_mrr_m:>6.4f}±{ltr_mrr_s:>6.4f}")
        print(f"\n  Bootstrap test (n={args.n_bootstrap:,}):")
        print(f"    MRR gain = {bootstrap['observed_mrr_gain']:+.4f}")
        print(f"    p-value  = {bootstrap['p_value']:.4f}  {'✓ Significant (p<0.05)' if bootstrap['significant_at_0.05'] else '✗ Not significant at p<0.05'}")

        dataset_result = {
            "n_folds": args.n_folds,
            "wsm": {
                "top1_mean": wsm_t1_m, "top1_std": wsm_t1_s,
                "top3_mean": wsm_t3_m, "top3_std": wsm_t3_s,
                "mrr_mean":  wsm_mrr_m, "mrr_std": wsm_mrr_s,
            },
            "ltr": {
                "top1_mean": ltr_t1_m, "top1_std": ltr_t1_s,
                "top3_mean": ltr_t3_m, "top3_std": ltr_t3_s,
                "mrr_mean":  ltr_mrr_m, "mrr_std": ltr_mrr_s,
            },
            "bootstrap": bootstrap,
            "fold_details": {
                "wsm": wsm_fold_metrics,
                "ltr": ltr_fold_metrics,
            },
        }
        all_results[cfg["name"]] = dataset_result

    # Save JSON
    out = Path(args.output_json)
    with open(out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] Saved to {out}")

    # Print LaTeX table
    if all_results:
        print("\n\n%% ─── LATEX TEMPORAL CV TABLE ───")
        print(r"\begin{table*}[t]")
        print(r"\centering")
        print(r"\caption{%s-fold temporal cross-validation results (mean\,$\pm$\,std across folds). $p$-values from paired bootstrap test ($n=10{,}000$ resamples).}" % args.n_folds)
        print(r"\label{tab:temporal_cv}")
        print(r"\renewcommand{\arraystretch}{1.2}")
        print(r"\begin{tabular}{@{}ll ccc c@{}}")
        print(r"\toprule")
        print(r"\textbf{Dataset} & \textbf{Model} & \textbf{Top-1 (\%)} & \textbf{Top-3 (\%)} & \textbf{MRR} & \textbf{$p$-value} \\")
        print(r"\midrule")
        for ds_name, res in all_results.items():
            w = res["wsm"]
            l = res["ltr"]
            bp = res["bootstrap"]
            print(f"\\multirow{{2}}{{*}}{{{ds_name}}}")
            print(f"  & WSM & {w['top1_mean']:.2f}$\\pm${w['top1_std']:.2f} & {w['top3_mean']:.2f}$\\pm${w['top3_std']:.2f} & {w['mrr_mean']:.4f}$\\pm${w['mrr_std']:.4f} & \\multirow{{2}}{{*}}{{{bp['p_value']:.4f}}} \\\\")
            print(f"  & \\textbf{{LTR}} & \\textbf{{{l['top1_mean']:.2f}$\\pm${l['top1_std']:.2f}}} & \\textbf{{{l['top3_mean']:.2f}$\\pm${l['top3_std']:.2f}}} & \\textbf{{{l['mrr_mean']:.4f}$\\pm${l['mrr_std']:.4f}}} & \\\\")
            print(r"\midrule")
        print(r"\bottomrule")
        print(r"\end{tabular}")
        print(r"\end{table*}")


if __name__ == "__main__":
    main()
