"""
scripts/run_spw_controls.py

Mandatory Semantic Prototype Weighting (SPW) Controls:
1. WSM Standalone Controls:
   - WSM-Uniform (fixed uniform weights W_j = 1/6)
   - WSM-SPW (dynamic Semantic Prototype Weighting)
2. LTR Query-Level 6-D Controls (all trained genuinely from scratch on identical splits & pools):
   - LTR w/o Cat D (13-dim: no 6-D query-level dense signal)
   - LTR + PCA-6 (19-dim: 6 principal components fit strictly on training SBERT embeddings)
   - LTR + RandProj-6 (19-dim: 6 fixed unit-normalized Gaussian random projections, seed=42 + 5-seed mean/std)
   - LTR + SPW (19-dim: Proposed Semantic Prototype Weighting R_1..R_6)
3. Paired Bootstrap Significance Tests (10,000 resamples on per-bug reciprocal ranks).

Run from project root:
    python scripts/run_spw_controls.py --datasets eclipse
    python scripts/run_spw_controls.py --datasets eclipse thunderbird firefox core
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.dataset_utils import (
    DATASETS,
    load_canonical_split,
    compute_ranking_metrics,
    paired_bootstrap_test,
)
from src.models.assigner import BugAssigner
from src.models.ltr_trainer import LTRTrainer


def build_ltr_matrices_with_embeddings(
    assigner: BugAssigner,
    bugs: list,
    resolutions: dict,
    k: int = 20,
) -> tuple[np.ndarray, np.ndarray, list[int], np.ndarray]:
    """
    Build (X_19, y, groups, E_query_rows) for `train_bugs` where E_query_rows
    holds the 384-dim SBERT embedding of each row's query bug.
    """
    all_features = []
    all_labels = []
    all_embs = []
    groups = []

    for bug in bugs:
        actual = resolutions.get(bug.id)
        if actual is None:
            continue
        cand_data, bug_dense = assigner._get_candidate_features_with_embedding(bug, k=k)
        if not cand_data:
            continue

        bug_feats = []
        bug_lbls = []
        for dev, feat in cand_data:
            bug_feats.append(feat)
            bug_lbls.append(1.0 if dev.id == actual else 0.0)

        if sum(bug_lbls) == 0:
            continue

        emb_1d = bug_dense[0]
        all_features.extend(bug_feats)
        all_labels.extend(bug_lbls)
        all_embs.extend([emb_1d] * len(bug_feats))
        groups.append(len(bug_feats))

    return (
        np.array(all_features, dtype=float),
        np.array(all_labels, dtype=float),
        groups,
        np.array(all_embs, dtype=float),
    )


def extract_test_candidate_data(
    assigner: BugAssigner,
    test_bugs: list,
    k: int = 20,
) -> list[dict]:
    """Pre-extract candidate features and 384-dim query embedding for each test bug."""
    extracted = []
    for bug in test_bugs:
        cand_data, bug_dense = assigner._get_candidate_features_with_embedding(bug, k=k)
        if not cand_data:
            extracted.append({"devs": [], "X": None, "emb": None})
        else:
            extracted.append({
                "devs": [d.id for d, _ in cand_data],
                "X": np.array([f for _, f in cand_data], dtype=float),
                "emb": bug_dense[0],
            })
    return extracted


def evaluate_ltr_variant(
    model,
    test_extracted: list[dict],
    test_bugs: list,
    resolutions: dict,
    transform_fn=None,
) -> dict:
    """Rank test candidates using `model` and optional feature transform `transform_fn(X, emb)`."""
    rankings = []
    for item in test_extracted:
        if item["X"] is None:
            rankings.append([])
            continue
        X_in = item["X"] if transform_fn is None else transform_fn(item["X"], item["emb"])
        scores = model.predict(X_in)
        order = scores.argsort()[::-1]
        rankings.append([item["devs"][i] for i in order])
    return compute_ranking_metrics(rankings, test_bugs, resolutions)


def evaluate_wsm_control(
    assigner: BugAssigner,
    test_bugs: list,
    resolutions: dict,
    uniform_wsm: bool,
) -> dict:
    assigner._use_ltr = False
    rankings = []
    for bug in test_bugs:
        _, ranked, _, _ = assigner.assign(bug, k=20, uniform_wsm=uniform_wsm)
        rankings.append([d.id for d, _ in ranked] if ranked else [])
    return compute_ranking_metrics(rankings, test_bugs, resolutions)


def parse_args():
    p = argparse.ArgumentParser(description="Mandatory SPW controls (WSM-Uniform, PCA-6, RandProj-6).")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()), choices=list(DATASETS.keys()))
    p.add_argument("--output-json", default="results/spw_controls_results.json")
    return p.parse_args()


def main():
    args = parse_args()
    Path("results").mkdir(exist_ok=True)
    all_results = {}

    for key in args.datasets:
        split = load_canonical_split(key)
        train_bugs = split["train_bugs"]
        test_bugs = split["test_bugs"]
        resolutions = split["resolutions"]
        train_devs = split["train_devs"]

        print(f"\n{'='*74}\n  SPW Controls: {split['name']} (hash={split['data_hash']})\n{'='*74}")

        assigner = BugAssigner()
        assigner.fit(train_bugs, train_devs, resolutions)

        # 1. WSM Standalone Controls
        print("  [1/2] Evaluating WSM-Uniform vs WSM-SPW...")
        wsm_uni = evaluate_wsm_control(assigner, test_bugs, resolutions, uniform_wsm=True)
        wsm_spw = evaluate_wsm_control(assigner, test_bugs, resolutions, uniform_wsm=False)
        boot_wsm = paired_bootstrap_test(wsm_uni["rr_list"], wsm_spw["rr_list"])

        # 2. LTR Query-Level 6-D Controls
        print("  [2/2] Building LTR matrices & training 4 variants from scratch...")
        X_tr, y_tr, groups_tr, E_tr = build_ltr_matrices_with_embeddings(assigner, train_bugs, resolutions, k=20)
        test_ext = extract_test_candidate_data(assigner, test_bugs, k=20)

        # (a) LTR w/o Cat D (13-dim)
        trainer_no_d = LTRTrainer()
        trainer_no_d.train(X_tr[:, :13], y_tr, groups_tr)
        m_no_d = evaluate_ltr_variant(
            trainer_no_d.model, test_ext, test_bugs, resolutions,
            transform_fn=lambda X, emb: X[:, :13],
        )

        # (b) LTR + PCA-6 (fit strictly on training SBERT embeddings)
        pca = PCA(n_components=6, random_state=42)
        pca.fit(assigner._historical_dense)
        pca_tr = pca.transform(E_tr)
        X_tr_pca = np.hstack([X_tr[:, :13], pca_tr])
        trainer_pca = LTRTrainer()
        trainer_pca.train(X_tr_pca, y_tr, groups_tr)
        m_pca = evaluate_ltr_variant(
            trainer_pca.model, test_ext, test_bugs, resolutions,
            transform_fn=lambda X, emb: np.hstack([X[:, :13], np.repeat(pca.transform(emb.reshape(1, -1)), len(X), axis=0)]),
        )

        # (c) LTR + RandProj-6 (seed=42 primary + 5-seed summary)
        rand_seeds = [42, 100, 200, 300, 400]
        rand_seed_metrics = {}
        m_rand_primary = None
        for sd in rand_seeds:
            rng = np.random.RandomState(sd)
            proj = rng.normal(0.0, 1.0, size=(E_tr.shape[1], 6))
            proj /= np.maximum(np.linalg.norm(proj, axis=0, keepdims=True), 1e-9)
            X_tr_rp = np.hstack([X_tr[:, :13], E_tr @ proj])
            tr_rp = LTRTrainer()
            tr_rp.train(X_tr_rp, y_tr, groups_tr)
            m_rp = evaluate_ltr_variant(
                tr_rp.model, test_ext, test_bugs, resolutions,
                transform_fn=lambda X, emb, P=proj: np.hstack([X[:, :13], np.repeat((emb @ P).reshape(1, -1), len(X), axis=0)]),
            )
            rand_seed_metrics[str(sd)] = {k_: v for k_, v in m_rp.items() if k_ != "rr_list"}
            if sd == 42:
                m_rand_primary = m_rp

        # (d) LTR + SPW (Proposed 19-dim)
        trainer_spw = LTRTrainer()
        trainer_spw.train(X_tr, y_tr, groups_tr)
        m_spw = evaluate_ltr_variant(trainer_spw.model, test_ext, test_bugs, resolutions)

        # Bootstrap tests vs SPW
        boot_vs_no_d = paired_bootstrap_test(m_no_d["rr_list"], m_spw["rr_list"])
        boot_vs_pca = paired_bootstrap_test(m_pca["rr_list"], m_spw["rr_list"])
        boot_vs_rp = paired_bootstrap_test(m_rand_primary["rr_list"], m_spw["rr_list"])

        rp_t1 = [rand_seed_metrics[str(s)]["top1"] for s in rand_seeds]
        rp_mrr = [rand_seed_metrics[str(s)]["mrr"] for s in rand_seeds]

        def strip_rr(d: dict) -> dict:
            return {k_: v for k_, v in d.items() if k_ != "rr_list"}

        ds_res = {
            "wsm_controls": {
                "WSM-Uniform": strip_rr(wsm_uni),
                "WSM-SPW": strip_rr(wsm_spw),
                "bootstrap_spw_vs_uniform": boot_wsm,
            },
            "ltr_controls": {
                "LTR w/o Cat D (13-dim)": strip_rr(m_no_d),
                "LTR + PCA-6": strip_rr(m_pca),
                "LTR + RandProj-6 (seed=42)": strip_rr(m_rand_primary),
                "LTR + RandProj-6 (5-seed summary)": {
                    "top1_mean": round(float(np.mean(rp_t1)), 2),
                    "top1_std": round(float(np.std(rp_t1)), 2),
                    "mrr_mean": round(float(np.mean(rp_mrr)), 4),
                    "mrr_std": round(float(np.std(rp_mrr)), 4),
                    "per_seed": rand_seed_metrics,
                },
                "LTR + SPW (Proposed)": strip_rr(m_spw),
            },
            "pca_explained_variance_ratio": [round(float(x), 4) for x in pca.explained_variance_ratio_],
            "bootstrap_tests": {
                "SPW_vs_NoCatD": boot_vs_no_d,
                "SPW_vs_PCA6": boot_vs_pca,
                "SPW_vs_RandProj6": boot_vs_rp,
            },
        }
        all_results[split["name"]] = ds_res

        print(f"\n  {'Variant':<32} {'Top-1':>7} {'Top-3':>7} {'Top-5':>7} {'MRR':>8}")
        print(f"  {'-'*65}")
        for name, m in [
            ("WSM-Uniform", wsm_uni),
            ("WSM-SPW", wsm_spw),
            ("LTR w/o Cat D (13-dim)", m_no_d),
            ("LTR + PCA-6", m_pca),
            ("LTR + RandProj-6 (seed=42)", m_rand_primary),
            ("LTR + SPW (Proposed)", m_spw),
        ]:
            print(f"  {name:<32} {m['top1']:>6.2f}% {m['top3']:>6.2f}% {m['top5']:>6.2f}% {m['mrr']:>8.4f}")
        print(f"  Bootstrap WSM-SPW vs Uniform : diff={boot_wsm['observed_mrr_diff']:+.4f}, p={boot_wsm['p_value_two_tailed']:.4f}")
        print(f"  Bootstrap LTR-SPW vs NoCatD  : diff={boot_vs_no_d['observed_mrr_diff']:+.4f}, p={boot_vs_no_d['p_value_two_tailed']:.4f}")
        print(f"  Bootstrap LTR-SPW vs PCA-6   : diff={boot_vs_pca['observed_mrr_diff']:+.4f}, p={boot_vs_pca['p_value_two_tailed']:.4f}")
        print(f"  Bootstrap LTR-SPW vs RandProj: diff={boot_vs_rp['observed_mrr_diff']:+.4f}, p={boot_vs_rp['p_value_two_tailed']:.4f}")

    out = Path(args.output_json)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] Saved to {out}")


if __name__ == "__main__":
    main()
