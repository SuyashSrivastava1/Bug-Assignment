"""
scripts/run_stage1_diagnostics.py

Stage-1 Retrieval & Prototype Orthogonality Diagnostics:
1. 6x6 pairwise cosine similarity matrix between the 6 semantic prototype embeddings
   (verbatim PROTOTYPE_SENTENCES used in code & harmonized Table 2, plus legacy Table 2).
2. Stage-1 Recall@K for K in {5, 10, 15, 20, 25, 30} comparing:
   - Dense-only (SBERT, alpha=1.0)
   - Sparse-only (TF-IDF, alpha=0.0)
   - Hybrid (alpha=0.50)
3. Hybrid weight alpha in {0.0, 0.25, 0.50, 0.75, 1.0} sweep strictly on the
   held-out temporal validation split (never touching the test split).

Run from project root:
    python scripts/run_stage1_diagnostics.py --datasets eclipse
    python scripts/run_stage1_diagnostics.py --datasets eclipse thunderbird firefox core
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.dataset_utils import (
    DATASETS,
    load_canonical_split,
    compute_ranking_metrics,
)
from src.models.assigner import BugAssigner, PROTOTYPE_SENTENCES, PROTOTYPE_NAMES
from src.models.ltr_data_builder import LTRDataBuilder
from src.models.ltr_trainer import LTRTrainer


LEGACY_TABLE2_PARAPHRASES = [
    "Resolving this bug requires deep expertise and extensive prior experience.",
    "This is an urgent, production-blocking issue that must be fixed immediately.",
    "A high degree of precision and a flawless fix record are essential here.",
    "This is a low-priority improvement suitable for a developer with spare capacity.",
    "The fix requires specialist knowledge of a specific system component.",
    "The bug is closely related to previous similar issues resolved by a developer.",
]


def compute_prototype_similarity_matrix(sentences: list[str]) -> dict:
    from src.models.assigner import load_offline_sentence_transformer
    model = load_offline_sentence_transformer("all-MiniLM-L6-v2")
    emb = model.encode(sentences, show_progress_bar=False)
    sim = cosine_similarity(emb)
    off_mask = ~np.eye(6, dtype=bool)
    off_vals = sim[off_mask]
    return {
        "prototype_names": PROTOTYPE_NAMES,
        "matrix": [[round(float(sim[i, j]), 4) for j in range(6)] for i in range(6)],
        "off_diagonal_mean": round(float(off_vals.mean()), 4),
        "off_diagonal_std": round(float(off_vals.std()), 4),
        "off_diagonal_min": round(float(off_vals.min()), 4),
        "off_diagonal_max": round(float(off_vals.max()), 4),
    }


def compute_recall_at_k(
    assigner: BugAssigner,
    query_bugs: list,
    resolutions: dict,
    k_values: list[int],
    alpha: float,
) -> dict:
    q_texts = [b.description for b in query_bugs]
    q_dense = assigner._dense_model.encode(q_texts, show_progress_bar=False)
    q_sparse = assigner._sparse_model.transform(q_texts)

    sims_dense = cosine_similarity(q_dense, assigner._historical_dense)
    sims_sparse = cosine_similarity(q_sparse, assigner._historical_sparse)
    sims = (sims_dense * alpha) + (sims_sparse * (1.0 - alpha))

    dev_set = {d.id for d in assigner._active_developers}
    tctx = getattr(assigner, "_temporal_ctx", None)
    has_ts = getattr(assigner, "_has_timestamps", False)
    in_train_hits = sum(1 for b in query_bugs if resolutions[b.id] in dev_set)
    in_train_pct = round(in_train_hits / len(query_bugs) * 100, 2) if query_bugs else 0.0

    # Pre-resolve strict C-1 state once per query bug
    resolved_per_bug = [
        tctx.resolve_at(float(bug.created_at)) if (tctx is not None and has_ts and getattr(bug, "created_at", 0.0) > 0.0) else None
        for bug in query_bugs
    ]

    out = {"in_train_upper_bound_pct": in_train_pct, "by_k": {}}
    for k in k_values:
        hits = 0
        pool_sizes = []
        for i, bug in enumerate(query_bugs):
            actual = resolutions[bug.id]
            s = sims[i].copy()
            rstate = resolved_per_bug[i]
            if rstate is not None:
                obs_dev_ids, eff_elig, _, _ = rstate
                s[~eff_elig] = -1.0
            else:
                obs_dev_ids = None
            top_k = s.argsort()[-k:][::-1]
            cands = set()
            for idx in top_k:
                if s[idx] < 0:
                    continue
                if obs_dev_ids is not None:
                    did = int(obs_dev_ids[idx])
                    if did > 0 and did in dev_set:
                        cands.add(did)
                else:
                    did = resolutions.get(assigner._historical_bugs[idx].id)
                    if did is not None and did in dev_set:
                        cands.add(did)
            pool_sizes.append(len(cands) if cands else len(dev_set))
            if actual in cands:
                hits += 1
        out["by_k"][str(k)] = {
            "recall_pct": round(hits / len(query_bugs) * 100, 2) if query_bugs else 0.0,
            "hits": hits,
            "total": len(query_bugs),
            "avg_unique_candidates": round(float(np.mean(pool_sizes)), 2),
        }
    return out


def parse_args():
    p = argparse.ArgumentParser(description="Stage-1 retrieval & prototype orthogonality diagnostics.")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()), choices=list(DATASETS.keys()))
    p.add_argument("--output-json", default="results/stage1_diagnostics.json")
    return p.parse_args()


def main():
    args = parse_args()
    Path("results").mkdir(exist_ok=True)

    print("\n=== Prototype Orthogonality Matrix (6x6 Cosine Similarity) ===")
    proto_diag = {
        "verbatim_code_prototypes": compute_prototype_similarity_matrix(PROTOTYPE_SENTENCES),
        "legacy_table2_paraphrases": compute_prototype_similarity_matrix(LEGACY_TABLE2_PARAPHRASES),
    }
    mat = proto_diag["verbatim_code_prototypes"]["matrix"]
    print("             " + " ".join(f"{n[:8]:>8}" for n in PROTOTYPE_NAMES))
    for i, n in enumerate(PROTOTYPE_NAMES):
        print(f"{n:<12} " + " ".join(f"{mat[i][j]:8.4f}" for j in range(6)))
    print(f"Off-diag mean={proto_diag['verbatim_code_prototypes']['off_diagonal_mean']:.4f}, "
          f"min={proto_diag['verbatim_code_prototypes']['off_diagonal_min']:.4f}, "
          f"max={proto_diag['verbatim_code_prototypes']['off_diagonal_max']:.4f}")

    k_values = [5, 10, 15, 20, 25, 30]
    alphas = [0.0, 0.25, 0.50, 0.75, 1.0]
    dataset_results = {}

    for key in args.datasets:
        split = load_canonical_split(key)
        train_bugs = split["train_bugs"]
        test_bugs = split["test_bugs"]
        val_bugs = split["val_bugs"]
        train_sub_bugs = split["train_sub_bugs"]
        resolutions = split["resolutions"]

        print(f"\n{'='*74}\n  Stage-1 Diagnostics: {split['name']}\n{'='*74}")

        # 1. Test-split Recall@K comparison: Dense-only, Sparse-only, Hybrid (alpha=0.50)
        assigner_full = BugAssigner(alpha=0.5)
        assigner_full.fit(
            train_bugs,
            split["train_devs"],
            resolutions,
            temporal_context=split["temporal_context_train"],
        )

        recall_k = {
            "Dense-only (alpha=1.0)": compute_recall_at_k(assigner_full, test_bugs, resolutions, k_values, alpha=1.0),
            "Sparse-only (alpha=0.0)": compute_recall_at_k(assigner_full, test_bugs, resolutions, k_values, alpha=0.0),
            "Hybrid (alpha=0.50)": compute_recall_at_k(assigner_full, test_bugs, resolutions, k_values, alpha=0.50),
        }
        print("  Test Stage-1 Recall@K:")
        print(f"  {'Retriever':<26} " + " ".join(f"R@{k:<4}" for k in k_values))
        for rname, rdata in recall_k.items():
            vals = " ".join(f"{rdata['by_k'][str(k)]['recall_pct']:5.1f}%" for k in k_values)
            print(f"  {rname:<26} {vals}")

        # 2. Alpha sweep strictly on Temporal Validation Split (train_sub -> val_bugs)
        assigner_val = BugAssigner(alpha=0.5)
        assigner_val.fit(
            train_sub_bugs,
            split["train_sub_devs"],
            resolutions,
            temporal_context=split["temporal_context_train_sub"],
        )

        alpha_sweep = {}
        print("\n  Validation-Split Alpha Sweep (never touches test_bugs):")
        print(f"  {'Alpha':<8} {'Val R@20':>9} {'WSM Top-1':>10} {'LTR Top-1':>10} {'LTR MRR':>9}")
        for a in alphas:
            assigner_val.alpha = a
            val_rec = compute_recall_at_k(assigner_val, val_bugs, resolutions, k_values, alpha=a)

            # WSM-SPW on val
            assigner_val._use_ltr = False
            wsm_r = []
            for b in val_bugs:
                _, ranked, _, _ = assigner_val.assign(b, k=20, alpha=a)
                wsm_r.append([d.id for d, _ in ranked] if ranked else [])
            wsm_m = compute_ranking_metrics(wsm_r, val_bugs, resolutions)

            # LTR on val (trained strictly on train_sub_bugs with alpha=a)
            builder = LTRDataBuilder(assigner_val)
            X_v, y_v, g_v, _ = builder.build_training_data(train_sub_bugs, resolutions, k=20)
            tr_v = LTRTrainer()
            tr_v.train(X_v, y_v, g_v)
            assigner_val._ltr_model = tr_v.model
            assigner_val._use_ltr = True

            ltr_r = []
            for b in val_bugs:
                _, ranked, _, _ = assigner_val.assign(b, k=20, alpha=a)
                ltr_r.append([d.id for d, _ in ranked] if ranked else [])
            ltr_m = compute_ranking_metrics(ltr_r, val_bugs, resolutions)

            alpha_sweep[f"{a:.2f}"] = {
                "val_recall_at_k": val_rec["by_k"],
                "val_wsm": {k_: v for k_, v in wsm_m.items() if k_ != "rr_list"},
                "val_ltr": {k_: v for k_, v in ltr_m.items() if k_ != "rr_list"},
            }
            print(
                f"  {a:<8.2f} {val_rec['by_k']['20']['recall_pct']:>8.2f}% "
                f"{wsm_m['top1']:>9.2f}% {ltr_m['top1']:>9.2f}% {ltr_m['mrr']:>9.4f}"
            )

        dataset_results[split["name"]] = {
            "recall_at_k_test": recall_k,
            "alpha_sweep_validation": alpha_sweep,
        }

    out = Path(args.output_json)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"prototype_orthogonality": proto_diag, "datasets": dataset_results}, f, indent=2)
    print(f"\n[OK] Saved to {out}")


if __name__ == "__main__":
    main()
