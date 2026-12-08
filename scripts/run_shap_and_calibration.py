"""
scripts/run_shap_and_calibration.py

Addresses Reviewers 1, 3, and 4:
1. Calculates SHAP interaction values and feature importances for XGBRanker:
   Empirically proves that query-level Semantic Prototype Weighting (SPW) features (proto_*)
   interact with candidate developer attributes (domain_skill, experience, fix_time, etc.)
   in pairwise ranking.
2. Calibrates the Delta fallback threshold on a strictly held-out temporal validation split
   (the final 200 bugs of the training split, prior to the held-out test split).
   Computes:
   - Fallback rate (% of queries with margin < Delta)
   - Conditional accuracy of LTR on fallback queries
   - Conditional accuracy of WSM on fallback queries
   - Overall validation Top-1 accuracy and MRR across Delta in [0.00, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20].
"""

import sys
import json
import time
import numpy as np
import xgboost as xgb
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.loaders.csv_loader import load as csv_load
from src.loaders.base import build_developers
from src.models.assigner import BugAssigner
from src.models.ltr_data_builder import LTRDataBuilder

PROJECTS = [
    {
        "name": "Eclipse IDE",
        "csv": "data/eclipse/final dataset for work ecllipse.csv",
        "model": "models/ltr_ranker_eclipse.json",
        "test_size": 200,
        "val_size": 200,
    },
    {
        "name": "Mozilla Firefox",
        "csv": "data/mozilla_firefox/mozilla_firefox.csv",
        "model": "models/ltr_ranker_firefox.json",
        "test_size": 200,
        "val_size": 200,
    },
    {
        "name": "Mozilla Core",
        "csv": "data/mozilla_core/mozilla_core.csv",
        "model": "models/ltr_ranker_core.json",
        "test_size": 200,
        "val_size": 200,
    },
    {
        "name": "Thunderbird",
        "csv": "data/thunderbird/thunderbird.csv",
        "model": "models/ltr_ranker_thunderbird.json",
        "test_size": 200,
        "val_size": 200,
    },
]

def run_project_analysis(proj: dict):
    name = proj["name"]
    csv_path = Path(proj["csv"])
    model_path = Path(proj["model"])
    test_size = proj["test_size"]
    val_size = proj["val_size"]

    print("=" * 70)
    print(f"Analyzing {name}")
    print("=" * 70)

    # 1. Load data
    bugs, dev_stats = csv_load(csv_path)
    devs, resolutions = build_developers(dev_stats)

    resolvable = [b for b in bugs if b.id in resolutions]
    resolvable.sort(key=lambda b: getattr(b, "created_at", 0.0))

    # Chronological partition:
    # [Train (0 : -(test_size + val_size))] -> [Val (-(test_size + val_size) : -test_size)] -> [Test (-test_size : )]
    total_bugs = len(resolvable)
    split_train = total_bugs - (test_size + val_size)
    split_val = total_bugs - test_size

    train_bugs = resolvable[:split_train]
    val_bugs = resolvable[split_train:split_val]
    test_bugs = resolvable[split_val:]

    print(f"Total resolvable bugs: {total_bugs} | Train: {len(train_bugs)} | Val: {len(val_bugs)} | Test (held out): {len(test_bugs)}")

    # Fit assigner strictly on train_bugs
    assigner = BugAssigner()
    assigner.fit(train_bugs, devs, resolutions)

    # 2. Build training data and train/load XGBRanker
    builder = LTRDataBuilder(assigner)
    X_train, y_train, groups_train, feature_names = builder.build_training_data(
        train_bugs, resolutions, k=20
    )

    ranker = xgb.XGBRanker(
        objective="rank:ndcg",
        eval_metric="ndcg@5",
        tree_method="hist",
        n_estimators=150,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
    )
    ranker.fit(X_train, y_train, group=groups_train, verbose=False)
    booster = ranker.get_booster()

    # -------------------------------------------------------------------------
    # PART 1: SHAP INTERACTION ANALYSIS
    # -------------------------------------------------------------------------
    print("\n--- [Part 1] Computing SHAP Interaction Values on Training Set ---")
    sample_size = min(len(X_train), 5000)
    indices = np.random.RandomState(42).choice(len(X_train), sample_size, replace=False)
    dtrain_sample = xgb.DMatrix(X_train[indices], feature_names=feature_names)
    
    t0 = time.time()
    shap_interactions = booster.predict(dtrain_sample, pred_interactions=True)
    print(f"Computed SHAP interactions for {sample_size} candidates in {time.time()-t0:.2f}s")
    
    # Calculate mean absolute interaction across instances
    M = len(feature_names)
    mean_abs_inter = np.mean(np.abs(shap_interactions[:, :M, :M]), axis=0)

    # Identify SPW prototype feature indices vs developer attribute indices
    proto_indices = [i for i, f in enumerate(feature_names) if f.startswith("proto_")]
    dev_indices = [i for i, f in enumerate(feature_names) if not f.startswith("proto_") and not f.startswith("severity_")]

    print("\nTop Feature Interactions between Semantic Prototypes and Developer Attributes:")
    spw_interactions = []
    for pi in proto_indices:
        proto_name = feature_names[pi]
        for di in dev_indices:
            dev_name = feature_names[di]
            inter_val = mean_abs_inter[pi, di]
            spw_interactions.append({
                "proto": proto_name,
                "dev_attr": dev_name,
                "interaction_strength": float(inter_val),
            })

    # Sort interactions by strength descending
    spw_interactions.sort(key=lambda x: x["interaction_strength"], reverse=True)
    for inter in spw_interactions[:12]:
        print(f"  {inter['proto']:<22} <---> {inter['dev_attr']:<20} : {inter['interaction_strength']:.6f}")

    # Top overall interaction pairs across all features
    all_pairs = []
    for i in range(M):
        for j in range(i + 1, M):
            all_pairs.append({
                "feat1": feature_names[i],
                "feat2": feature_names[j],
                "interaction": float(mean_abs_inter[i, j]),
            })
    all_pairs.sort(key=lambda x: x["interaction"], reverse=True)

    # -------------------------------------------------------------------------
    # PART 2: CALIBRATION OF DELTA FALLBACK ON TEMPORAL VALIDATION SPLIT
    # -------------------------------------------------------------------------
    print("\n--- [Part 2] Calibrating Fallback Threshold Delta on Validation Split ---")
    val_queries = []
    
    for bug in val_bugs:
        actual_dev_id = resolutions.get(bug.id)
        if not actual_dev_id:
            continue

        # Extract candidates and features
        candidate_data = assigner._get_candidate_features(bug, k=20)
        if not candidate_data:
            continue

        devs_cand = [d for d, _ in candidate_data]
        X_cand = np.array([f for _, f in candidate_data], dtype=float)
        
        # XGBRanker scores
        ltr_scores = ranker.predict(X_cand)
        ltr_order = ltr_scores.argsort()[::-1]
        ranked_ltr = [devs_cand[i].id for i in ltr_order]
        ltr_gap = float(ltr_scores[ltr_order[0]] - ltr_scores[ltr_order[1]]) if len(ltr_scores) >= 2 else 999.0

        # WSM scores
        assigner._use_ltr = False
        _, wsm_rankings, _, _ = assigner.assign(bug, k=20)
        ranked_wsm = [d.id for d, _ in wsm_rankings] if wsm_rankings else []

        val_queries.append({
            "bug_id": bug.id,
            "actual_dev_id": actual_dev_id,
            "ltr_top1": ranked_ltr[0],
            "wsm_top1": ranked_wsm[0] if ranked_wsm else None,
            "ltr_rankings": ranked_ltr,
            "wsm_rankings": ranked_wsm,
            "gap": ltr_gap,
            "ltr_correct": (ranked_ltr[0] == actual_dev_id),
            "wsm_correct": (ranked_wsm[0] == actual_dev_id) if ranked_wsm else False,
        })

    n_val = len(val_queries)
    print(f"Evaluated {n_val} valid queries on temporal validation split.")

    # Sweep Delta
    thresholds = [0.00, 0.02, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30]
    calibration_results = []

    for delta in thresholds:
        fallback_queries = [q for q in val_queries if q["gap"] < delta]
        n_fb = len(fallback_queries)
        fb_rate = (n_fb / n_val * 100) if n_val else 0.0

        # Conditional accuracy on fallback subset
        ltr_fb_correct = sum(1 for q in fallback_queries if q["ltr_correct"])
        wsm_fb_correct = sum(1 for q in fallback_queries if q["wsm_correct"])
        cond_acc_ltr = (ltr_fb_correct / n_fb * 100) if n_fb else 0.0
        cond_acc_wsm = (wsm_fb_correct / n_fb * 100) if n_fb else 0.0

        # Overall accuracy under policy Delta (use WSM if gap < delta else LTR)
        overall_correct = 0
        mrr_sum = 0.0
        for q in val_queries:
            if q["gap"] < delta:
                # Fallback to WSM
                rankings = q["wsm_rankings"]
            else:
                rankings = q["ltr_rankings"]
            
            if rankings and rankings[0] == q["actual_dev_id"]:
                overall_correct += 1
            if q["actual_dev_id"] in rankings:
                pos = rankings.index(q["actual_dev_id"]) + 1
                mrr_sum += 1.0 / pos

        overall_top1 = (overall_correct / n_val * 100) if n_val else 0.0
        overall_mrr = (mrr_sum / n_val) if n_val else 0.0

        calibration_results.append({
            "delta": delta,
            "fallback_count": n_fb,
            "fallback_rate_pct": round(fb_rate, 2),
            "cond_acc_ltr_pct": round(cond_acc_ltr, 2),
            "cond_acc_wsm_pct": round(cond_acc_wsm, 2),
            "overall_top1_pct": round(overall_top1, 2),
            "overall_mrr": round(overall_mrr, 4),
        })

    print("\nCalibration Results Table:")
    print(f"{'Delta':<8} | {'Fallback %':<12} | {'LTR Cond Acc %':<16} | {'WSM Cond Acc %':<16} | {'Overall Top-1 %':<16} | {'Overall MRR':<12}")
    print("-" * 88)
    for res in calibration_results:
        print(f"{res['delta']:<8.2f} | {res['fallback_rate_pct']:<12.2f} | {res['cond_acc_ltr_pct']:<16.2f} | {res['cond_acc_wsm_pct']:<16.2f} | {res['overall_top1_pct']:<16.2f} | {res['overall_mrr']:<12.4f}")

    return {
        "project": name,
        "n_val": n_val,
        "spw_top_interactions": spw_interactions[:15],
        "all_top_interactions": all_pairs[:15],
        "calibration": calibration_results,
    }

if __name__ == "__main__":
    all_project_data = {}
    for p in PROJECTS:
        res = run_project_analysis(p)
        all_project_data[p["name"]] = res

    out_file = Path("results/shap_and_calibration_results.json")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_project_data, f, indent=2)
    print(f"\nSaved full results to {out_file}")
