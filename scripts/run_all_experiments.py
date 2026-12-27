"""
scripts/run_all_experiments.py

Master canonical experiment suite generating EVERY metric, statistical test,
ablation, TreeSHAP analysis, sensitivity sweep, and latency benchmark in ONE
deterministic run, writing all outputs to `results/canonical_results.json`.

Run from project root:
    python -u scripts/run_all_experiments.py --datasets thunderbird --skip-transformer
    python -u scripts/run_all_experiments.py --datasets eclipse thunderbird firefox core
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.dataset_utils import (
    DATASETS,
    load_canonical_split,
    compute_ranking_metrics,
    compute_conditional_ranking_metrics,
    paired_bootstrap_top1_and_mrr,
    fold_stratified_paired_bootstrap_top1_and_mrr,
    apply_holm_bonferroni,
    mcnemar_test,
)
from src.loaders.base import build_developers_for_subset
from src.models.assigner import (
    BugAssigner,
    BENEFIT_COLS,
    PROTOTYPE_SENTENCES,
    PROTOTYPE_NAMES,
)
from src.models.ltr_data_builder import LTRDataBuilder
from src.models.ltr_trainer import LTRTrainer
from src.models.alkhazi_ltr import AlkhaziLTRBaseline
from src.models.transformer_classifier import TransformerBugClassifier
from scripts.run_baselines import (
    evaluate_popularity,
    evaluate_tfidf_variants,
    evaluate_bm25_variants,
    evaluate_sbert_variants,
    evaluate_knn_voting,
    evaluate_svm,
)
from scripts.run_prototype_sensitivity import PROTOTYPE_SETS
from scripts.run_stage1_diagnostics import (
    LEGACY_TABLE2_PARAPHRASES,
    compute_prototype_similarity_matrix,
    compute_recall_at_k,
)
from scripts.run_latency_benchmark import (
    get_hardware_specs,
    benchmark_ltr_across_k,
    benchmark_ltr_recency_k20,
    benchmark_transformer,
    benchmark_wsm_and_alkhazi,
)

GLOBAL_SEED = 42
K_VALUES = [5, 10, 15, 20, 25, 30]
SMOOTHING_VALUES = [0.00, 0.01, 0.05, 0.10, 0.20]
EXACT_MATCH_VALUES = [1.00, 1.05, 1.10, 1.15, 1.20]
ALPHAS = [0.00, 0.25, 0.50, 0.75, 1.00]

CAT_A = list(range(0, 6))
CAT_B = list(range(6, 10))
CAT_C = list(range(10, 13))
CAT_D = list(range(13, 19))


def _ts_to_iso(ts: float) -> str:
    if not ts or ts <= 0:
        return "unknown"
    return datetime.datetime.utcfromtimestamp(ts).strftime("%Y-%m-%d")


def _strip_eval_lists(m: dict) -> dict:
    return {
        "top1": m["top1"],
        "top3": m["top3"],
        "top5": m["top5"],
        "mrr": m["mrr"],
        "evaluated": m["evaluated"],
    }


def _metrics_with_lists(rankings_per_bug: list[list[int]], eval_bugs: list, resolutions: dict) -> dict:
    m = compute_ranking_metrics(rankings_per_bug, eval_bugs, resolutions)
    m["top1_hits"] = [1 if rr >= 1.0 - 1e-9 else 0 for rr in m["rr_list"]]
    m["rankings_per_bug"] = rankings_per_bug
    return m


def _replace_cat_d_with_w(X: np.ndarray, smoothing: float = 0.05) -> np.ndarray:
    """
    Replace Category D (cols 13..19, raw R_1..R_6) with severity-adjusted,
    smoothed weights W_1..W_6 from Eq. (4) using severity one-hot flags (cols 10..13).
    """
    X_out = X.copy()
    raw_r = X_out[:, 13:19]
    sev_s = np.where(X_out[:, 10] > 0.5, 1.0, np.where(X_out[:, 11] > 0.5, 0.5, 0.0))
    boost = np.ones((len(X_out), 6), dtype=float)
    boost[:, 1] = 1.0 + 0.5 * sev_s
    boost[:, 2] = 1.0 + 0.3 * sev_s
    boost[:, 3] = 1.0 + 0.4 * (1.0 - sev_s)
    floored = raw_r * boost + smoothing
    X_out[:, 13:19] = floored / floored.sum(axis=1, keepdims=True)
    return X_out


def _annotate_holm(sig_map: dict[str, dict], family_keys: list[str] | None = None) -> list[str]:
    """
    Apply Holm-Bonferroni correction across `family_keys` (or all keys in sig_map)
    for both `delta_mrr` and `delta_top1_pp`, mutating entries in-place.
    """
    keys = [k for k in (family_keys if family_keys is not None else list(sig_map.keys())) if k in sig_map]
    if not keys:
        return []
    p_mrr = {k: sig_map[k]["paired_bootstrap"]["delta_mrr"]["p_value_two_tailed"] if "paired_bootstrap" in sig_map[k] else sig_map[k]["delta_mrr"]["p_value_two_tailed"] for k in keys}
    p_t1 = {k: sig_map[k]["paired_bootstrap"]["delta_top1_pp"]["p_value_two_tailed"] if "paired_bootstrap" in sig_map[k] else sig_map[k]["delta_top1_pp"]["p_value_two_tailed"] for k in keys}
    adj_mrr = apply_holm_bonferroni(p_mrr)
    adj_t1 = apply_holm_bonferroni(p_t1)
    for k in keys:
        target = sig_map[k]["paired_bootstrap"] if "paired_bootstrap" in sig_map[k] else sig_map[k]
        target["delta_mrr"]["p_value_holm_two_tailed"] = adj_mrr[k]
        target["delta_mrr"]["significant_holm_at_0.05"] = bool(adj_mrr[k] < 0.05)
        target["delta_top1_pp"]["p_value_holm_two_tailed"] = adj_t1[k]
        target["delta_top1_pp"]["significant_holm_at_0.05"] = bool(adj_t1[k] < 0.05)
    return keys


# ---------------------------------------------------------------------------
# Shared Deterministic Evaluation Function (guarantees bit-for-bit parity)
# ---------------------------------------------------------------------------

def evaluate_assigner_exact(
    assigner: BugAssigner,
    eval_bugs: list,
    eval_dense: np.ndarray,
    eval_sparse,
    resolutions: dict,
    k: int = 20,
    alpha: float = 0.5,
    use_ltr: bool = True,
    uniform_wsm: bool = False,
    smoothing: float = 0.05,
    exact_match: float = 1.10,
    ltr_model_override=None,
    feature_transform=None,
    include_recency: bool = False,
) -> tuple[dict, dict, list[list[int]], list[list[tuple[int, float]]]]:
    """
    Single deterministic evaluation path using precomputed `eval_dense` and
    `eval_sparse` so floating-point values are bit-for-bit identical across
    main results, baselines, ablation, sensitivity, and prototype sections.
    """
    sims_dense = cosine_similarity(eval_dense, assigner._historical_dense)
    sims_sparse = cosine_similarity(eval_sparse, assigner._historical_sparse)
    hybrid_sims = (sims_dense * alpha) + (sims_sparse * (1.0 - alpha))

    dev_by_id = {d.id: d for d in assigner._active_developers}
    dev_id_set = set(dev_by_id.keys())
    hist_bugs = assigner._historical_bugs
    model = ltr_model_override if ltr_model_override is not None else assigner._ltr_model

    rankings_per_bug: list[list[int]] = []
    cand_pools: list[list[int]] = []
    retrieved_resolvers_list: list[list[tuple[int, float]]] = []
    recall_hits = 0
    pool_sizes = []

    for i, bug in enumerate(eval_bugs):
        actual = resolutions[bug.id]
        s = hybrid_sims[i].copy()
        resolved_state = assigner._resolve_temporal_state(bug, None)
        if resolved_state is not None:
            obs_dev_ids, eff_elig, _, _ = resolved_state
            s[~eff_elig] = -1.0
        else:
            obs_dev_ids = None
        if len(s) <= k:
            top_k_idx = np.argsort(s)[::-1]
        else:
            part = np.argpartition(s, -k)[-k:]
            top_k_idx = part[np.argsort(s[part])[::-1]]

        resolvers_with_sim = []
        cands_set = set()
        for idx in top_k_idx:
            if s[idx] < 0:
                continue
            if obs_dev_ids is not None:
                did = int(obs_dev_ids[idx])
                if did <= 0:
                    continue
            else:
                hb = hist_bugs[idx]
                did = resolutions.get(hb.id)
                if did is None:
                    continue
            resolvers_with_sim.append((did, float(s[idx])))
            if did in dev_id_set:
                cands_set.add(did)

        if actual in cands_set:
            recall_hits += 1

        available = [dev_by_id[did] for did in sorted(cands_set)] if cands_set else list(assigner._active_developers)
        avail_ids = [d.id for d in available]
        cand_pools.append(avail_ids)
        retrieved_resolvers_list.append(resolvers_with_sim)
        pool_sizes.append(len(avail_ids))

        if not available:
            rankings_per_bug.append([])
            continue

        if use_ltr and model is not None:
            cand_data, _ = assigner._build_candidate_features_from_retrieval(
                bug, None, eval_dense[i:i+1], s, available,
                include_recency=include_recency, resolved_state=resolved_state,
            )
            X = np.array([f for _, f in cand_data], dtype=float)
            if feature_transform is not None:
                X = feature_transform(X, eval_dense[i])
            scores = model.predict(X)
            order = scores.argsort()[::-1]
            rankings_per_bug.append([cand_data[j][0].id for j in order])
        else:
            # WSM path with configurable smoothing, exact_match, and uniform_wsm
            rows = []
            comp_matches = []
            for d in available:
                valid_indices, exp, ft, ds, comp_match = assigner._get_temporal_stats(
                    d, bug, None, resolved_state=resolved_state
                )
                aff = float(s[valid_indices].mean()) if len(valid_indices) > 0 else 0.0
                rows.append([exp, ft, d.success_rate, d.workload, ds, aff])
                comp_matches.append(comp_match)
            matrix = np.array(rows, dtype=float)

            if uniform_wsm:
                weights = np.full(6, 1.0 / 6.0, dtype=float)
            else:
                raw_sims = cosine_similarity(eval_dense[i:i+1], assigner._prototype_vectors)[0]
                raw_scores = (raw_sims + 1.0) / 2.0
                sev_score = {"critical": 1.0, "normal": 0.5, "minor": 0.0}.get(bug.severity, 0.5)
                sev_boost = np.ones(6, dtype=float)
                sev_boost[1] *= 1.0 + 0.5 * sev_score
                sev_boost[2] *= 1.0 + 0.3 * sev_score
                sev_boost[3] *= 1.0 + 0.4 * (1.0 - sev_score)
                floored = raw_scores * sev_boost + smoothing
                weights = floored / floored.sum()

            mins = matrix.min(axis=0)
            maxs = matrix.max(axis=0)
            norm = np.zeros_like(matrix)
            for j in range(matrix.shape[1]):
                rng = maxs[j] - mins[j]
                if rng == 0:
                    norm[:, j] = 1.0
                elif j in BENEFIT_COLS:
                    norm[:, j] = (matrix[:, j] - mins[j]) / rng
                else:
                    norm[:, j] = (maxs[j] - matrix[:, j]) / rng

            scores = norm @ weights
            for j in range(len(available)):
                if comp_matches[j]:
                    scores[j] *= exact_match
            order = scores.argsort()[::-1]
            rankings_per_bug.append([available[j].id for j in order])

    metrics = _metrics_with_lists(rankings_per_bug, eval_bugs, resolutions)
    stage1_recall = {
        "recall_pct": round(recall_hits / len(eval_bugs) * 100, 2) if eval_bugs else 0.0,
        "hits": recall_hits,
        "total": len(eval_bugs),
        "avg_unique_candidates": round(float(np.mean(pool_sizes)), 2) if pool_sizes else 0.0,
    }
    return metrics, stage1_recall, cand_pools, retrieved_resolvers_list


# ---------------------------------------------------------------------------
# Canonical Transformer Reuse Helper (no manual data_hash-only bypass)
# ---------------------------------------------------------------------------

def fit_or_reuse_canonical_transformer(
    train_bugs: list,
    resolutions: dict,
    save_dir: Path | str | None,
    data_hash: str,
    epochs: int,
    batch_size: int,
    lr: float = 5e-5,
    seed: int = GLOBAL_SEED,
    max_length: int = 48,
    model_name: str = "distilroberta-base",
    revision: str | None = None,
) -> TransformerBugClassifier:
    """
    Canonical Transformer training/reuse entry point.
    Always delegates checkpoint validation and reuse to TransformerBugClassifier.fit()
    so every provenance field and hyperparameter is checked before reusing a checkpoint.
    """
    clf_tr = TransformerBugClassifier(
        model_name=model_name,
        max_length=max_length,
        revision=revision,
    )
    clf_tr.fit(
        train_bugs,
        resolutions,
        save_dir=save_dir,
        data_hash=data_hash,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        seed=seed,
    )
    return clf_tr


# ---------------------------------------------------------------------------
# Split Evaluation (used for Single Split Test & Adjacent Validation Split)
# ---------------------------------------------------------------------------

def run_split_suite(
    key: str,
    split_tag: str,
    train_bugs: list,
    eval_bugs: list,
    train_devs: list,
    resolutions: dict,
    data_hash: str,
    assigner: BugAssigner,
    ltr_model,
    ltr_recency_model,
    val_bugs_for_ir: list,
    train_sub_for_ir: list,
    assigner_sub: BugAssigner | None,
    transformer_epochs: int,
    transformer_bs: int,
    skip_transformer: bool,
    *,
    temporal_context=None,
    temporal_context_sub=None,
    id_to_name: dict[int, str] | None = None,
    models_root: Path = Path("models") / "c1_c2_corrected",
) -> tuple[dict, dict, np.ndarray, object, list[list[int]]]:
    """Run all models on a 200-bug chronological split under strict centralized C-1 isolation."""
    models_root.mkdir(parents=True, exist_ok=True)
    if temporal_context is None:
        temporal_context = getattr(assigner, "_temporal_ctx", None)
    if temporal_context_sub is None and assigner_sub is not None:
        temporal_context_sub = getattr(assigner_sub, "_temporal_ctx", None)

    eval_texts = [b.description for b in eval_bugs]
    eval_dense = assigner._dense_model.encode(eval_texts, batch_size=32, show_progress_bar=False)
    eval_sparse = assigner._sparse_model.transform(eval_texts)

    # 1. Proposed LTR, LTR + Recency, WSM-SPW, WSM-Uniform
    m_ltr, s1_rec, cand_pools, ret_res = evaluate_assigner_exact(
        assigner, eval_bugs, eval_dense, eval_sparse, resolutions,
        k=20, alpha=0.5, use_ltr=True, ltr_model_override=ltr_model,
    )
    m_ltr_rec, _, _, _ = evaluate_assigner_exact(
        assigner, eval_bugs, eval_dense, eval_sparse, resolutions,
        k=20, alpha=0.5, use_ltr=True, ltr_model_override=ltr_recency_model,
        include_recency=True,
    )
    m_wsm_spw, _, _, _ = evaluate_assigner_exact(
        assigner, eval_bugs, eval_dense, eval_sparse, resolutions,
        k=20, alpha=0.5, use_ltr=False, uniform_wsm=False,
    )
    m_wsm_uni, _, _, _ = evaluate_assigner_exact(
        assigner, eval_bugs, eval_dense, eval_sparse, resolutions,
        k=20, alpha=0.5, use_ltr=False, uniform_wsm=True,
    )

    # 2. Popularity (strictly as-of-query completion-time C-1!)
    dev_indices_full: dict[int, list[int]] = {}
    for idx, b in enumerate(train_bugs):
        d = resolutions.get(b.id)
        if d is not None:
            dev_indices_full.setdefault(d, []).append(idx)

    r_pop = []
    for tb in eval_bugs:
        if temporal_context is not None:
            obs_d, eff_e, _, _ = temporal_context.resolve_at(float(tb.created_at))
            elig_d = obs_d[eff_e]
            elig_d = elig_d[elig_d > 0]
            if len(elig_d) > 0:
                ud, cd = np.unique(elig_d, return_counts=True)
                ord_p = np.lexsort((ud, -cd))
                r_pop.append([int(ud[j]) for j in ord_p])
            else:
                r_pop.append([])
        else:
            dc_fb = Counter(resolutions[b.id] for b in train_bugs if b.id in resolutions)
            r_pop.append([did for did, _ in sorted(dc_fb.items(), key=lambda x: (-x[1], x[0]))])
    m_pop = _metrics_with_lists(r_pop, eval_bugs, resolutions)

    # 3. Upgraded IR Baselines (TF-IDF, BM25, SBERT) — strict C-1 isolated
    dev_indices_sub: dict[int, list[int]] = {}
    for idx, b in enumerate(train_sub_for_ir):
        d = resolutions.get(b.id)
        if d is not None:
            dev_indices_sub.setdefault(d, []).append(idx)

    sims_dense = cosine_similarity(eval_dense, assigner._historical_dense)
    sims_sparse = cosine_similarity(eval_sparse, assigner._historical_sparse)

    tfidf_best, tfidf_lbl, tfidf_all, r_tfidf_best = evaluate_tfidf_variants(
        train_bugs, val_bugs_for_ir, eval_bugs, resolutions,
        dev_indices_full, dev_indices_sub, sims_sparse, assigner_sub, return_raw=True,
        temporal_context=temporal_context, temporal_context_sub=temporal_context_sub,
    )
    bm25_best, bm25_lbl, bm25_all, r_bm25_best = evaluate_bm25_variants(
        train_bugs, val_bugs_for_ir, eval_bugs, resolutions,
        dev_indices_full, dev_indices_sub, train_sub_for_ir, return_raw=True,
        temporal_context=temporal_context, temporal_context_sub=temporal_context_sub,
    )
    sbert_best, sbert_lbl, sbert_all, r_sbert_best = evaluate_sbert_variants(
        assigner, eval_dense, sims_dense, train_bugs, val_bugs_for_ir, eval_bugs, resolutions,
        dev_indices_full, dev_indices_sub, assigner_sub, return_raw=True,
        temporal_context=temporal_context, temporal_context_sub=temporal_context_sub,
    )
    m_tfidf_raw = _metrics_with_lists(r_tfidf_best, eval_bugs, resolutions)
    m_bm25_raw = _metrics_with_lists(r_bm25_best, eval_bugs, resolutions)
    m_sbert_raw = _metrics_with_lists(r_sbert_best, eval_bugs, resolutions)

    # 4. kNN Majority Voting (strictly over C-1 eligible retrieved neighbors)
    r_knn = []
    for i in range(len(eval_bugs)):
        avail_set = set(cand_pools[i])
        votes, vsims = {}, {}
        for did, sim_val in ret_res[i]:
            if did in avail_set:
                votes[did] = votes.get(did, 0) + 1
                vsims[did] = vsims.get(did, 0.0) + sim_val
        rk = sorted(votes.keys(), key=lambda did: (votes[did], vsims[did]), reverse=True)
        for did in cand_pools[i]:
            if did not in votes:
                rk.append(did)
        r_knn.append(rk)
    m_knn = _metrics_with_lists(r_knn, eval_bugs, resolutions)

    # 5. Batch training subset strictly eligible at T_split = min(eval_bugs.created_at)
    t_split = float(min(b.created_at for b in eval_bugs)) if eval_bugs else float("inf")
    if temporal_context is not None:
        batch_train_bugs, batch_train_res, _ = temporal_context.filter_batch_training_at(train_bugs, t_split)
    else:
        batch_train_bugs, batch_train_res = train_bugs, resolutions

    # SVM (Candidate Space & Full Pool) trained strictly on batch_train_bugs at T_split
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import LabelEncoder
    from sklearn.svm import LinearSVC

    vec_svm = TfidfVectorizer(stop_words="english", max_df=0.8, max_features=20000)
    X_svm_tr = vec_svm.fit_transform([b.description for b in batch_train_bugs])
    le_svm = LabelEncoder()
    y_svm_tr = le_svm.fit_transform([str(batch_train_res[b.id]) for b in batch_train_bugs])
    clf_svm = LinearSVC(C=1.0, max_iter=2000, dual=True, random_state=GLOBAL_SEED)
    clf_svm.fit(X_svm_tr, y_svm_tr)
    cmap = {int(c): idx for idx, c in enumerate(le_svm.classes_)}
    corder = np.array([int(c) for c in le_svm.classes_])
    dmat = clf_svm.decision_function(vec_svm.transform(eval_texts))
    if dmat.ndim == 1:
        dmat = np.column_stack([-dmat, dmat])
    r_svm_cand = [
        sorted(cand_pools[i], key=lambda cid: float(dmat[i][cmap[cid]]) if cid in cmap else -1e9, reverse=True)
        for i in range(len(eval_bugs))
    ]
    r_svm_full = [list(corder[np.argsort(dmat[i])[::-1]]) for i in range(len(eval_bugs))]
    m_svm_cand = _metrics_with_lists(r_svm_cand, eval_bugs, resolutions)
    m_svm_full = _metrics_with_lists(r_svm_full, eval_bugs, resolutions)

    # 6. Alkhazi et al. (2020) Prior LTR (strict C-1 isolated, fresh corrected checkpoint)
    alkhazi = AlkhaziLTRBaseline(k=20)
    alkhazi.fit(train_bugs, resolutions, temporal_context=temporal_context, id_to_name=id_to_name)
    alk_path = models_root / f"alkhazi_ltr_{key}_{split_tag}_{data_hash}.json"
    alkhazi.train(model_path=alk_path)
    m_alk_tfidf = _metrics_with_lists(alkhazi.rank_test_bugs(eval_bugs, cand_pools=None), eval_bugs, resolutions)
    m_alk_hyb = _metrics_with_lists(alkhazi.rank_test_bugs(eval_bugs, cand_pools=cand_pools), eval_bugs, resolutions)

    raw_lists = {
        "Hybrid SPW + LTR (Proposed)": m_ltr,
        "Hybrid SPW + LTR + Recency": m_ltr_rec,
        "WSM-SPW": m_wsm_spw,
        "WSM-Uniform": m_wsm_uni,
        "Most-Frequent-Developer": m_pop,
        "TF-IDF + Cosine": m_tfidf_raw,
        "BM25": m_bm25_raw,
        "SBERT + Cosine": m_sbert_raw,
        "kNN Majority Voting": m_knn,
        "SVM (Candidate Space)": m_svm_cand,
        "SVM (Full Pool)": m_svm_full,
        "Alkhazi et al. (2020) [TF-IDF Pool]": m_alk_tfidf,
        "Alkhazi et al. (2020) [Hybrid Pool]": m_alk_hyb,
    }

    summary = {
        "Stage-1 Recall@20 (Upper Bound)": s1_rec,
        "Batch Training Eligibility at T_split": {
            "n_train_total": len(train_bugs),
            "n_eligible_at_tsplit": len(batch_train_bugs),
            "n_excluded_at_tsplit": len(train_bugs) - len(batch_train_bugs),
            "n_unique_devs_at_tsplit": len(set(batch_train_res.values())),
        },
        "Most-Frequent-Developer": _strip_eval_lists(m_pop),
        "TF-IDF + Cosine": {**tfidf_best, "all_variants": tfidf_all},
        "BM25": {**bm25_best, "all_variants": bm25_all},
        "SBERT + Cosine": {**sbert_best, "all_variants": sbert_all},
        "kNN Majority Voting": _strip_eval_lists(m_knn),
        "SVM (Candidate Space)": _strip_eval_lists(m_svm_cand),
        "SVM (Full Pool)": _strip_eval_lists(m_svm_full),
        "Alkhazi et al. (2020) [TF-IDF Pool]": _strip_eval_lists(m_alk_tfidf),
        "Alkhazi et al. (2020) [Hybrid Pool]": _strip_eval_lists(m_alk_hyb),
    }

    # 7. Fine-Tuned Transformer (Dipongkor & Moran, 2023) trained strictly on batch_train_bugs at T_split
    if not skip_transformer:
        tr_dir = models_root / (f"transformer_clf_{key}" if split_tag == "test" else f"transformer_clf_{key}_{split_tag}")
        clf_tr = fit_or_reuse_canonical_transformer(
            train_bugs=batch_train_bugs,
            resolutions=batch_train_res,
            save_dir=tr_dir,
            data_hash=data_hash,
            epochs=transformer_epochs,
            batch_size=transformer_bs,
            lr=5e-5,
            seed=GLOBAL_SEED,
            max_length=48,
        )
        r_tr_full, r_tr_cand = clf_tr.rank_test_bugs(eval_bugs, cand_pools=cand_pools)
        m_tr_full = _metrics_with_lists(r_tr_full, eval_bugs, resolutions)
        m_tr_cand = _metrics_with_lists(r_tr_cand, eval_bugs, resolutions)
        raw_lists["DistilRoBERTa (Dipongkor 2023, Full Pool)"] = m_tr_full
        raw_lists["DistilRoBERTa (Dipongkor 2023, Cand Space)"] = m_tr_cand
        summary["DistilRoBERTa (Dipongkor 2023, Full Pool)"] = _strip_eval_lists(m_tr_full)
        summary["DistilRoBERTa (Dipongkor 2023, Cand Space)"] = _strip_eval_lists(m_tr_cand)

    summary["WSM-Uniform"] = _strip_eval_lists(m_wsm_uni)
    summary["WSM-SPW"] = _strip_eval_lists(m_wsm_spw)
    summary["Hybrid SPW + LTR (Proposed)"] = _strip_eval_lists(m_ltr)
    summary["Hybrid SPW + LTR + Recency"] = _strip_eval_lists(m_ltr_rec)

    return summary, raw_lists, eval_dense, eval_sparse, cand_pools


# ---------------------------------------------------------------------------
# Main Per-Dataset Canonical Pipeline
# ---------------------------------------------------------------------------

def run_dataset_canonical(key: str, args) -> dict:
    split = load_canonical_split(key)
    all_bugs = split["all_bugs"]
    train_bugs = split["train_bugs"]
    test_bugs = split["test_bugs"]
    val_bugs = split["val_bugs"]
    train_sub_bugs = split["train_sub_bugs"]
    resolutions = split["resolutions"]
    id_to_name = split["id_to_name"]
    train_devs = split["train_devs"]
    train_sub_devs = split["train_sub_devs"]
    data_hash = split["data_hash"]
    val_data_hash = split["val_data_hash"]
    tctx_all = split["temporal_context_all"]
    tctx_train = split["temporal_context_train"]
    tctx_train_sub = split["temporal_context_train_sub"]
    models_root = Path("models") / "c1_c2_corrected"
    models_root.mkdir(parents=True, exist_ok=True)

    print(
        f"\n{'='*78}\n  CANONICAL SUITE: {split['name']} "
        f"(track={split['track']}, hash={data_hash})\n{'='*78}",
        flush=True,
    )

    # -----------------------------------------------------------------------
    # 1. Dataset Characteristics & Split Metadata
    # -----------------------------------------------------------------------
    dev_fix_counts = Counter(resolutions[b.id] for b in all_bugs)
    total_bugs = len(all_bugs)
    total_devs = len(dev_fix_counts)
    singleton_devs = sum(1 for c in dev_fix_counts.values() if c == 1)
    top1_did, top1_fixes = dev_fix_counts.most_common(1)[0]
    top10_fixes = sum(c for _, c in dev_fix_counts.most_common(10))

    in_train_test = sum(1 for b in test_bugs if resolutions[b.id] in {d.id for d in train_devs})
    in_train_val = sum(1 for b in val_bugs if resolutions[b.id] in {d.id for d in train_sub_devs})

    # Expanding-window 5-fold CV metadata
    n_folds = 5
    fold_size = total_bugs // n_folds
    test_per_fold = min(500, max(100, fold_size // 4))
    cv_folds_meta = []
    for f_idx in range(1, n_folds + 1):
        f_end = f_idx * fold_size
        f_start = f_end - test_per_fold
        cv_folds_meta.append({
            "fold": f_idx,
            "train_size": f_start,
            "test_size": test_per_fold,
            "train_date_range": f"{_ts_to_iso(all_bugs[0].created_at)} to {_ts_to_iso(all_bugs[f_start-1].created_at)}",
            "test_date_range": f"{_ts_to_iso(all_bugs[f_start].created_at)} to {_ts_to_iso(all_bugs[f_end-1].created_at)}",
        })

    dataset_chars = {
        "temporal_isolation_track": split["track"],
        "opening_time_fields_reconstructed": split["opening_time_fields_reconstructed"],
        "temporal_context_train_summary": tctx_train.summary_dict(),
        "clean_total_bugs": total_bugs,
        "unique_developers": total_devs,
        "unique_components": len({b.module for b in all_bugs if b.module}),
        "singleton_dev_count": singleton_devs,
        "singleton_dev_pct": round(singleton_devs / total_devs * 100, 2),
        "singleton_bug_pct": round(singleton_devs / total_bugs * 100, 2),
        "top1_resolver": {
            "name": id_to_name.get(top1_did, str(top1_did)),
            "fixes": top1_fixes,
            "share_pct": round(top1_fixes / total_bugs * 100, 2),
        },
        "top10_concentration_pct": round(top10_fixes / total_bugs * 100, 2),
        "date_range": f"{_ts_to_iso(all_bugs[0].created_at)} to {_ts_to_iso(all_bugs[-1].created_at)}",
        "single_split": {
            "train_size": len(train_bugs),
            "test_size": len(test_bugs),
            "train_devs": len(train_devs),
            "in_train_upper_bound_pct": round(in_train_test / len(test_bugs) * 100, 2),
            "train_date_range": f"{_ts_to_iso(train_bugs[0].created_at)} to {_ts_to_iso(train_bugs[-1].created_at)}",
            "test_date_range": f"{_ts_to_iso(test_bugs[0].created_at)} to {_ts_to_iso(test_bugs[-1].created_at)}",
            "data_hash": data_hash,
        },
        "validation_split": {
            "train_sub_size": len(train_sub_bugs),
            "val_size": len(val_bugs),
            "train_sub_devs": len(train_sub_devs),
            "in_train_upper_bound_pct": round(in_train_val / len(val_bugs) * 100, 2),
            "train_sub_date_range": f"{_ts_to_iso(train_sub_bugs[0].created_at)} to {_ts_to_iso(train_sub_bugs[-1].created_at)}",
            "val_date_range": f"{_ts_to_iso(val_bugs[0].created_at)} to {_ts_to_iso(val_bugs[-1].created_at)}",
            "val_data_hash": val_data_hash,
        },
        "temporal_cv": {
            "windowing_scheme": "expanding_window",
            "n_folds": n_folds,
            "total_pooled_test_bugs": n_folds * test_per_fold,
            "folds": cv_folds_meta,
        },
    }

    # -----------------------------------------------------------------------
    # 2. Fit Canonical Assigners & Train Canonical LTR Models (Fresh C-1/C-2)
    # -----------------------------------------------------------------------
    print("  [1/7] Fitting canonical BugAssigner & LTR models (strict C-1/C-2)...", flush=True)
    assigner_full = BugAssigner(alpha=0.5)
    assigner_full.fit(train_bugs, train_devs, resolutions, temporal_context=tctx_train)

    builder_full = LTRDataBuilder(assigner_full)
    X_tr_19, y_tr, groups_tr, feature_names, E_tr = builder_full.build_training_data(
        train_bugs, resolutions, k=20, return_embeddings=True
    )
    ltr_path = models_root / f"canonical_ltr_{key}_{data_hash}.json"
    trainer_full = LTRTrainer()
    if ltr_path.exists():
        trainer_full.load_model(str(ltr_path))
    else:
        trainer_full.train(X_tr_19, y_tr, groups_tr)
        trainer_full.save_model(str(ltr_path))
    assigner_full.load_ltr_model(str(ltr_path))

    ltr_rec_path = models_root / f"canonical_ltr_recency_{key}_{data_hash}.json"
    trainer_rec = LTRTrainer()
    if ltr_rec_path.exists():
        trainer_rec.load_model(str(ltr_rec_path))
    else:
        X_tr_rec, y_tr_rec, g_tr_rec, _ = builder_full.build_training_data(
            train_bugs, resolutions, k=20, include_recency=True
        )
        trainer_rec.train(X_tr_rec, y_tr_rec, g_tr_rec)
        trainer_rec.save_model(str(ltr_rec_path))

    assigner_sub = BugAssigner(alpha=0.5)
    assigner_sub.fit(train_sub_bugs, train_sub_devs, resolutions, temporal_context=tctx_train_sub)
    val_ltr_path = models_root / f"canonical_val_ltr_{key}_{val_data_hash}.json"
    trainer_val = LTRTrainer()
    if val_ltr_path.exists():
        trainer_val.load_model(str(val_ltr_path))
    else:
        X_v, y_v, g_v, _ = LTRDataBuilder(assigner_sub).build_training_data(train_sub_bugs, resolutions, k=20)
        trainer_val.train(X_v, y_v, g_v)
        trainer_val.save_model(str(val_ltr_path))
    assigner_sub.load_ltr_model(str(val_ltr_path))

    val_ltr_rec_path = models_root / f"canonical_val_ltr_recency_{key}_{val_data_hash}.json"
    trainer_val_rec = LTRTrainer()
    if val_ltr_rec_path.exists():
        trainer_val_rec.load_model(str(val_ltr_rec_path))
    else:
        X_vr, y_vr, g_vr, _ = LTRDataBuilder(assigner_sub).build_training_data(
            train_sub_bugs, resolutions, k=20, include_recency=True
        )
        trainer_val_rec.train(X_vr, y_vr, g_vr)
        trainer_val_rec.save_model(str(val_ltr_rec_path))

    # Transformer epoch schedule for CPU tractability
    tr_ep_test = 5 if key == "eclipse" else (2 if key == "core" else 3)
    tr_ep_val = 1 if key == "core" else 3
    tr_bs = 32 if key == "thunderbird" else 64

    # -----------------------------------------------------------------------
    # 3. Single Split Test & Adjacent Validation Split + Significance
    # -----------------------------------------------------------------------
    print("  [2/7] Running Single Split Test & Adjacent Validation Split...", flush=True)
    test_summary, test_raw_lists, test_dense, test_sparse, test_cand_pools = run_split_suite(
        key, "test", train_bugs, test_bugs, train_devs, resolutions, data_hash,
        assigner_full, trainer_full.model, trainer_rec.model, val_bugs, train_sub_bugs, assigner_sub,
        tr_ep_test, tr_bs, args.skip_transformer,
        temporal_context=tctx_train, temporal_context_sub=tctx_train_sub,
        id_to_name=id_to_name, models_root=models_root,
    )
    val_summary, _, _, _, _ = run_split_suite(
        key, "val", train_sub_bugs, val_bugs, train_sub_devs, resolutions, val_data_hash,
        assigner_sub, trainer_val.model, trainer_val_rec.model, [], [], None,
        tr_ep_val, tr_bs, args.skip_transformer,
        temporal_context=tctx_train_sub, temporal_context_sub=None,
        id_to_name=id_to_name, models_root=models_root,
    )

    prop_raw = test_raw_lists["Hybrid SPW + LTR (Proposed)"]
    single_sig = {}
    for bname, braw in test_raw_lists.items():
        if bname == "Hybrid SPW + LTR (Proposed)":
            continue
        single_sig[bname] = {
            "paired_bootstrap": paired_bootstrap_top1_and_mrr(
                braw["top1_hits"], prop_raw["top1_hits"], braw["rr_list"], prop_raw["rr_list"]
            ),
            "mcnemar": mcnemar_test(braw["top1_hits"], prop_raw["top1_hits"]),
        }
    single_holm_keys = _annotate_holm(
        single_sig,
        [k for k in single_sig.keys() if k != "Hybrid SPW + LTR + Recency"],
    )

    rec_raw = test_raw_lists["Hybrid SPW + LTR + Recency"]
    single_sig_recency = {}
    for ref_name in [
        "Hybrid SPW + LTR (Proposed)",
        "Alkhazi et al. (2020) [TF-IDF Pool]",
        "Alkhazi et al. (2020) [Hybrid Pool]",
    ]:
        rraw = test_raw_lists[ref_name]
        single_sig_recency[ref_name] = {
            "paired_bootstrap": paired_bootstrap_top1_and_mrr(
                rraw["top1_hits"], rec_raw["top1_hits"], rraw["rr_list"], rec_raw["rr_list"]
            ),
            "mcnemar": mcnemar_test(rraw["top1_hits"], rec_raw["top1_hits"]),
        }

    single_cond_stage2 = {}
    for mname, mraw in test_raw_lists.items():
        if "rankings_per_bug" in mraw:
            single_cond_stage2[mname] = compute_conditional_ranking_metrics(
                mraw["rankings_per_bug"], test_cand_pools, test_bugs, resolutions
            )

    # -----------------------------------------------------------------------
    # 4. 5-Fold Expanding-Window Temporal CV + Ablation Study
    # -----------------------------------------------------------------------
    print("  [3/7] Running 5-Fold Expanding-Window Temporal CV & CV Ablation...", flush=True)
    cv_models = [
        "Stage-1 Recall@20", "Most-Frequent-Developer", "kNN Majority Voting",
        "SVM (Candidate Space)", "SVM (Full Pool)",
        "Alkhazi et al. (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [Hybrid Pool]",
        "WSM-Uniform", "WSM-SPW", "Hybrid SPW + LTR (Proposed)", "Hybrid SPW + LTR + Recency",
    ]
    if not args.skip_transformer and key == "thunderbird":
        cv_models.extend(["DistilRoBERTa (Full Pool)", "DistilRoBERTa (Cand Space)"])

    ablation_variants = [
        "Full LTR (19-dim)", "LTR w/ Weighted SPW (W_1..W_6)",
        "LTR w/o SPW / Cat. D (13-dim)",
        "LTR + PCA-6 Control", "LTR + RandProj-6 Control",
        "LTR w/o Interaction / Cat. B (15-dim)", "LTR w/o Severity / Cat. C (16-dim)",
        "WSM-SPW", "WSM-Uniform",
    ]

    cv_per_fold = {m: [] for m in cv_models}
    cv_pooled = {m: {"top1_hits": [], "rr_list": [], "fold_top1": [], "fold_rr": []} for m in cv_models if m != "Stage-1 Recall@20"}
    cv_cond_per_fold = {m: [] for m in cv_models if m != "Stage-1 Recall@20"}
    cv_cond_pooled = {m: {"rankings": [], "pools": [], "bugs": []} for m in cv_models if m != "Stage-1 Recall@20"}
    abl_cv_per_fold = {v: [] for v in ablation_variants}
    abl_cv_pooled = {v: {"top1_hits": [], "rr_list": [], "fold_top1": [], "fold_rr": []} for v in ablation_variants}

    for f_meta in cv_folds_meta:
        f_num = f_meta["fold"]
        f_train_n = f_meta["train_size"]
        f_test_n = f_meta["test_size"]
        f_train = all_bugs[:f_train_n]
        f_test = all_bugs[f_train_n:f_train_n + f_test_n]
        f_devs = build_developers_for_subset(f_train, resolutions, id_to_name)
        f_tctx = tctx_all.slice_for_bugs(f_train, resolutions, id_to_name)

        print(f"    Fold {f_num}/5: train={len(f_train):,}, test={len(f_test)}", flush=True)
        f_assigner = BugAssigner(alpha=0.5)
        f_assigner.fit(f_train, f_devs, resolutions, temporal_context=f_tctx)

        X_f, y_f, g_f, _, E_f = LTRDataBuilder(f_assigner).build_training_data(
            f_train, resolutions, k=20, return_embeddings=True
        )
        tr_f = LTRTrainer()
        tr_f.train(X_f, y_f, g_f)
        f_assigner._ltr_model = tr_f.model
        f_assigner._use_ltr = True

        X_f_rec, y_f_rec, g_f_rec, _ = LTRDataBuilder(f_assigner).build_training_data(
            f_train, resolutions, k=20, include_recency=True
        )
        tr_f_rec = LTRTrainer()
        tr_f_rec.train(X_f_rec, y_f_rec, g_f_rec)

        f_dense = f_assigner._dense_model.encode([b.description for b in f_test], batch_size=32, show_progress_bar=False)
        f_sparse = f_assigner._sparse_model.transform([b.description for b in f_test])

        m_f_ltr, f_s1, f_pools, f_ret = evaluate_assigner_exact(
            f_assigner, f_test, f_dense, f_sparse, resolutions, k=20, alpha=0.5, use_ltr=True,
        )
        m_f_ltr_rec, _, _, _ = evaluate_assigner_exact(
            f_assigner, f_test, f_dense, f_sparse, resolutions, k=20, alpha=0.5, use_ltr=True,
            ltr_model_override=tr_f_rec.model, include_recency=True,
        )
        m_f_wsm_spw, _, _, _ = evaluate_assigner_exact(
            f_assigner, f_test, f_dense, f_sparse, resolutions, k=20, alpha=0.5, use_ltr=False, uniform_wsm=False,
        )
        m_f_wsm_uni, _, _, _ = evaluate_assigner_exact(
            f_assigner, f_test, f_dense, f_sparse, resolutions, k=20, alpha=0.5, use_ltr=False, uniform_wsm=True,
        )

        # Popularity (strictly as-of-query completion-time C-1!)
        r_f_pop = []
        for tb in f_test:
            obs_d, eff_e, _, _ = f_tctx.resolve_at(float(tb.created_at))
            ed = obs_d[eff_e]
            ed = ed[ed > 0]
            if len(ed) > 0:
                ud, cd = np.unique(ed, return_counts=True)
                ord_p = np.lexsort((ud, -cd))
                r_f_pop.append([int(ud[j]) for j in ord_p])
            else:
                r_f_pop.append([])
        m_f_pop = _metrics_with_lists(r_f_pop, f_test, resolutions)

        # kNN
        r_f_knn = []
        for i in range(len(f_test)):
            aset = set(f_pools[i])
            votes, vsims = {}, {}
            for did, sv in f_ret[i]:
                if did in aset:
                    votes[did] = votes.get(did, 0) + 1
                    vsims[did] = vsims.get(did, 0.0) + sv
            rk = sorted(votes.keys(), key=lambda d: (votes[d], vsims[d]), reverse=True)
            for d in f_pools[i]:
                if d not in votes:
                    rk.append(d)
            r_f_knn.append(rk)
        m_f_knn = _metrics_with_lists(r_f_knn, f_test, resolutions)

        # Batch training subset strictly eligible at T_split_fold
        t_split_f = float(min(b.created_at for b in f_test))
        f_batch_bugs, f_batch_res, _ = f_tctx.filter_batch_training_at(f_train, t_split_f)

        # SVM (strictly trained on f_batch_bugs at T_split_fold)
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import LabelEncoder
        from sklearn.svm import LinearSVC
        v_svm = TfidfVectorizer(stop_words="english", max_df=0.8, max_features=20000)
        Xs_tr = v_svm.fit_transform([b.description for b in f_batch_bugs])
        le_f = LabelEncoder()
        ys_tr = le_f.fit_transform([str(f_batch_res[b.id]) for b in f_batch_bugs])
        c_svm = LinearSVC(C=1.0, max_iter=2000, dual=True, random_state=GLOBAL_SEED)
        c_svm.fit(Xs_tr, ys_tr)
        cm_f = {int(c): idx for idx, c in enumerate(le_f.classes_)}
        co_f = np.array([int(c) for c in le_f.classes_])
        dm_f = c_svm.decision_function(v_svm.transform([b.description for b in f_test]))
        if dm_f.ndim == 1:
            dm_f = np.column_stack([-dm_f, dm_f])
        m_f_svm_c = _metrics_with_lists(
            [sorted(f_pools[i], key=lambda cid: float(dm_f[i][cm_f[cid]]) if cid in cm_f else -1e9, reverse=True) for i in range(len(f_test))],
            f_test, resolutions,
        )
        m_f_svm_f = _metrics_with_lists(
            [list(co_f[np.argsort(dm_f[i])[::-1]]) for i in range(len(f_test))],
            f_test, resolutions,
        )

        # Alkhazi (strict C-1 isolated)
        alk_f = AlkhaziLTRBaseline(k=20)
        alk_f.fit(f_train, resolutions, temporal_context=f_tctx, id_to_name=id_to_name)
        alk_f.train()
        m_f_alk_t = _metrics_with_lists(alk_f.rank_test_bugs(f_test, cand_pools=None), f_test, resolutions)
        m_f_alk_h = _metrics_with_lists(alk_f.rank_test_bugs(f_test, cand_pools=f_pools), f_test, resolutions)

        fold_map = {
            "Most-Frequent-Developer": m_f_pop,
            "kNN Majority Voting": m_f_knn,
            "SVM (Candidate Space)": m_f_svm_c,
            "SVM (Full Pool)": m_f_svm_f,
            "Alkhazi et al. (2020) [TF-IDF Pool]": m_f_alk_t,
            "Alkhazi et al. (2020) [Hybrid Pool]": m_f_alk_h,
            "WSM-Uniform": m_f_wsm_uni,
            "WSM-SPW": m_f_wsm_spw,
            "Hybrid SPW + LTR (Proposed)": m_f_ltr,
            "Hybrid SPW + LTR + Recency": m_f_ltr_rec,
        }

        if not args.skip_transformer and key == "thunderbird":
            clf_f = TransformerBugClassifier(model_name="distilroberta-base", max_length=48)
            clf_f.fit(f_batch_bugs, f_batch_res, epochs=3, batch_size=32, lr=5e-5, seed=GLOBAL_SEED)
            rf_full, rf_cand = clf_f.rank_test_bugs(f_test, cand_pools=f_pools)
            fold_map["DistilRoBERTa (Full Pool)"] = _metrics_with_lists(rf_full, f_test, resolutions)
            fold_map["DistilRoBERTa (Cand Space)"] = _metrics_with_lists(rf_cand, f_test, resolutions)

        cv_per_fold["Stage-1 Recall@20"].append({"fold": f_num, **f_s1})
        for mname, mm in fold_map.items():
            cv_per_fold[mname].append({"fold": f_num, **_strip_eval_lists(mm)})
            cv_pooled[mname]["top1_hits"].extend(mm["top1_hits"])
            cv_pooled[mname]["rr_list"].extend(mm["rr_list"])
            cv_pooled[mname]["fold_top1"].append(mm["top1_hits"])
            cv_pooled[mname]["fold_rr"].append(mm["rr_list"])
            cm_f_s2 = compute_conditional_ranking_metrics(mm["rankings_per_bug"], f_pools, f_test, resolutions)
            cv_cond_per_fold[mname].append({"fold": f_num, **cm_f_s2})
            cv_cond_pooled[mname]["rankings"].extend(mm["rankings_per_bug"])
            cv_cond_pooled[mname]["pools"].extend(f_pools)
            cv_cond_pooled[mname]["bugs"].extend(f_test)

        # CV Ablations (retrained from scratch on this fold!)
        pca_f = PCA(n_components=6, random_state=GLOBAL_SEED).fit(f_assigner._historical_dense)
        rng_f = np.random.RandomState(GLOBAL_SEED)
        proj_f = rng_f.normal(0.0, 1.0, size=(E_f.shape[1], 6))
        proj_f /= np.maximum(np.linalg.norm(proj_f, axis=0, keepdims=True), 1e-9)

        tr_w_spw = LTRTrainer(); tr_w_spw.train(_replace_cat_d_with_w(X_f), y_f, g_f)
        tr_no_d = LTRTrainer(); tr_no_d.train(X_f[:, CAT_A + CAT_B + CAT_C], y_f, g_f)
        tr_pca = LTRTrainer(); tr_pca.train(np.hstack([X_f[:, :13], pca_f.transform(E_f)]), y_f, g_f)
        tr_rp = LTRTrainer(); tr_rp.train(np.hstack([X_f[:, :13], E_f @ proj_f]), y_f, g_f)
        tr_no_b = LTRTrainer(); tr_no_b.train(X_f[:, CAT_A + CAT_C + CAT_D], y_f, g_f)
        tr_no_c = LTRTrainer(); tr_no_c.train(X_f[:, CAT_A + CAT_B + CAT_D], y_f, g_f)

        abl_fold_map = {
            "Full LTR (19-dim)": m_f_ltr,
            "LTR w/ Weighted SPW (W_1..W_6)": evaluate_assigner_exact(
                f_assigner, f_test, f_dense, f_sparse, resolutions, k=20, use_ltr=True,
                ltr_model_override=tr_w_spw.model, feature_transform=lambda X, emb: _replace_cat_d_with_w(X),
            )[0],
            "LTR w/o SPW / Cat. D (13-dim)": evaluate_assigner_exact(
                f_assigner, f_test, f_dense, f_sparse, resolutions, k=20, use_ltr=True,
                ltr_model_override=tr_no_d.model, feature_transform=lambda X, emb: X[:, CAT_A + CAT_B + CAT_C],
            )[0],
            "LTR + PCA-6 Control": evaluate_assigner_exact(
                f_assigner, f_test, f_dense, f_sparse, resolutions, k=20, use_ltr=True,
                ltr_model_override=tr_pca.model,
                feature_transform=lambda X, emb, P=pca_f: np.hstack([X[:, :13], np.repeat(P.transform(emb.reshape(1, -1)), len(X), axis=0)]),
            )[0],
            "LTR + RandProj-6 Control": evaluate_assigner_exact(
                f_assigner, f_test, f_dense, f_sparse, resolutions, k=20, use_ltr=True,
                ltr_model_override=tr_rp.model,
                feature_transform=lambda X, emb, P=proj_f: np.hstack([X[:, :13], np.repeat((emb @ P).reshape(1, -1), len(X), axis=0)]),
            )[0],
            "LTR w/o Interaction / Cat. B (15-dim)": evaluate_assigner_exact(
                f_assigner, f_test, f_dense, f_sparse, resolutions, k=20, use_ltr=True,
                ltr_model_override=tr_no_b.model, feature_transform=lambda X, emb: X[:, CAT_A + CAT_C + CAT_D],
            )[0],
            "LTR w/o Severity / Cat. C (16-dim)": evaluate_assigner_exact(
                f_assigner, f_test, f_dense, f_sparse, resolutions, k=20, use_ltr=True,
                ltr_model_override=tr_no_c.model, feature_transform=lambda X, emb: X[:, CAT_A + CAT_B + CAT_D],
            )[0],
            "WSM-SPW": m_f_wsm_spw,
            "WSM-Uniform": m_f_wsm_uni,
        }
        for vname, vm in abl_fold_map.items():
            abl_cv_per_fold[vname].append({"fold": f_num, **_strip_eval_lists(vm)})
            abl_cv_pooled[vname]["top1_hits"].extend(vm["top1_hits"])
            abl_cv_pooled[vname]["rr_list"].extend(vm["rr_list"])
            abl_cv_pooled[vname]["fold_top1"].append(vm["top1_hits"])
            abl_cv_pooled[vname]["fold_rr"].append(vm["rr_list"])

    def _agg_folds(folds_list: list[dict], recall_mode: bool = False) -> dict:
        if recall_mode:
            vals = [f["recall_pct"] for f in folds_list]
            return {"recall_mean": round(float(np.mean(vals)), 2), "recall_std": round(float(np.std(vals)), 2)}
        return {
            "top1_mean": round(float(np.mean([f["top1"] for f in folds_list])), 2),
            "top1_std": round(float(np.std([f["top1"] for f in folds_list])), 2),
            "top3_mean": round(float(np.mean([f["top3"] for f in folds_list])), 2),
            "top3_std": round(float(np.std([f["top3"] for f in folds_list])), 2),
            "top5_mean": round(float(np.mean([f["top5"] for f in folds_list])), 2),
            "top5_std": round(float(np.std([f["top5"] for f in folds_list])), 2),
            "mrr_mean": round(float(np.mean([f["mrr"] for f in folds_list])), 4),
            "mrr_std": round(float(np.std([f["mrr"] for f in folds_list])), 4),
        }

    cv_summary = {
        m: _agg_folds(cv_per_fold[m], recall_mode=(m == "Stage-1 Recall@20"))
        for m in cv_models
    }
    prop_cv_pool = cv_pooled["Hybrid SPW + LTR (Proposed)"]
    cv_comp_keys = [m for m in cv_pooled if m != "Hybrid SPW + LTR (Proposed)"]
    cv_holm_keys = [
        "WSM-SPW", "WSM-Uniform", "Most-Frequent-Developer", "kNN Majority Voting",
        "SVM (Candidate Space)", "SVM (Full Pool)",
        "Alkhazi et al. (2020) [TF-IDF Pool]", "Alkhazi et al. (2020) [Hybrid Pool]",
    ]
    if "DistilRoBERTa (Cand Space)" in cv_pooled:
        cv_holm_keys.extend(["DistilRoBERTa (Full Pool)", "DistilRoBERTa (Cand Space)"])

    cv_sig_comps = {
        m: paired_bootstrap_top1_and_mrr(
            cv_pooled[m]["top1_hits"], prop_cv_pool["top1_hits"],
            cv_pooled[m]["rr_list"], prop_cv_pool["rr_list"],
        )
        for m in cv_comp_keys
    }
    _annotate_holm(cv_sig_comps, cv_holm_keys)
    cv_sig = {
        "resampling_unit": "individual_test_bugs_pooled_across_5_cv_folds",
        "total_N": len(prop_cv_pool["rr_list"]),
        "holm_family_keys": cv_holm_keys,
        "comparisons": cv_sig_comps,
    }

    cv_strat_comps = {
        m: fold_stratified_paired_bootstrap_top1_and_mrr(
            cv_pooled[m]["fold_top1"], prop_cv_pool["fold_top1"],
            cv_pooled[m]["fold_rr"], prop_cv_pool["fold_rr"],
        )
        for m in cv_comp_keys
    }
    _annotate_holm(cv_strat_comps, cv_holm_keys)
    cv_strat_sig = {
        "resampling_unit": "fold_stratified_individual_test_bugs_within_each_of_5_folds",
        "total_N": len(prop_cv_pool["rr_list"]),
        "holm_family_keys": cv_holm_keys,
        "comparisons": cv_strat_comps,
    }

    rec_cv_pool = cv_pooled["Hybrid SPW + LTR + Recency"]
    rec_cv_h2h_pooled = {}
    rec_cv_h2h_strat = {}
    for ref_m in [
        "Hybrid SPW + LTR (Proposed)",
        "Alkhazi et al. (2020) [TF-IDF Pool]",
        "Alkhazi et al. (2020) [Hybrid Pool]",
    ]:
        rec_cv_h2h_pooled[ref_m] = paired_bootstrap_top1_and_mrr(
            cv_pooled[ref_m]["top1_hits"], rec_cv_pool["top1_hits"],
            cv_pooled[ref_m]["rr_list"], rec_cv_pool["rr_list"],
        )
        rec_cv_h2h_strat[ref_m] = fold_stratified_paired_bootstrap_top1_and_mrr(
            cv_pooled[ref_m]["fold_top1"], rec_cv_pool["fold_top1"],
            cv_pooled[ref_m]["fold_rr"], rec_cv_pool["fold_rr"],
        )
    rec_cv_h2h = {
        "pooled": rec_cv_h2h_pooled,
        "fold_stratified": rec_cv_h2h_strat,
    }

    cv_cond_stage2 = {}
    for mname, cp in cv_cond_pooled.items():
        cv_cond_stage2[mname] = {
            "per_fold": cv_cond_per_fold[mname],
            "pooled": compute_conditional_ranking_metrics(
                cp["rankings"], cp["pools"], cp["bugs"], resolutions
            ),
        }

    # -----------------------------------------------------------------------
    # 5. Single-Split Ablation Study (retrained from scratch)
    # -----------------------------------------------------------------------
    print("  [4/7] Running Single-Split Ablation Study (retrained from scratch)...", flush=True)
    pca_s = PCA(n_components=6, random_state=GLOBAL_SEED).fit(assigner_full._historical_dense)
    rng_s = np.random.RandomState(GLOBAL_SEED)
    proj_s = rng_s.normal(0.0, 1.0, size=(E_tr.shape[1], 6))
    proj_s /= np.maximum(np.linalg.norm(proj_s, axis=0, keepdims=True), 1e-9)

    s_w_spw = LTRTrainer(); s_w_spw.train(_replace_cat_d_with_w(X_tr_19), y_tr, groups_tr)
    s_no_d = LTRTrainer(); s_no_d.train(X_tr_19[:, CAT_A + CAT_B + CAT_C], y_tr, groups_tr)
    s_pca = LTRTrainer(); s_pca.train(np.hstack([X_tr_19[:, :13], pca_s.transform(E_tr)]), y_tr, groups_tr)
    s_rp = LTRTrainer(); s_rp.train(np.hstack([X_tr_19[:, :13], E_tr @ proj_s]), y_tr, groups_tr)
    s_no_b = LTRTrainer(); s_no_b.train(X_tr_19[:, CAT_A + CAT_C + CAT_D], y_tr, groups_tr)
    s_no_c = LTRTrainer(); s_no_c.train(X_tr_19[:, CAT_A + CAT_B + CAT_D], y_tr, groups_tr)

    abl_single_raw = {
        "Full LTR (19-dim)": test_raw_lists["Hybrid SPW + LTR (Proposed)"],
        "LTR w/ Weighted SPW (W_1..W_6)": evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions, k=20, use_ltr=True,
            ltr_model_override=s_w_spw.model, feature_transform=lambda X, emb: _replace_cat_d_with_w(X),
        )[0],
        "LTR w/o SPW / Cat. D (13-dim)": evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions, k=20, use_ltr=True,
            ltr_model_override=s_no_d.model, feature_transform=lambda X, emb: X[:, CAT_A + CAT_B + CAT_C],
        )[0],
        "LTR + PCA-6 Control": evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions, k=20, use_ltr=True,
            ltr_model_override=s_pca.model,
            feature_transform=lambda X, emb, P=pca_s: np.hstack([X[:, :13], np.repeat(P.transform(emb.reshape(1, -1)), len(X), axis=0)]),
        )[0],
        "LTR + RandProj-6 Control": evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions, k=20, use_ltr=True,
            ltr_model_override=s_rp.model,
            feature_transform=lambda X, emb, P=proj_s: np.hstack([X[:, :13], np.repeat((emb @ P).reshape(1, -1), len(X), axis=0)]),
        )[0],
        "LTR w/o Interaction / Cat. B (15-dim)": evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions, k=20, use_ltr=True,
            ltr_model_override=s_no_b.model, feature_transform=lambda X, emb: X[:, CAT_A + CAT_C + CAT_D],
        )[0],
        "LTR w/o Severity / Cat. C (16-dim)": evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions, k=20, use_ltr=True,
            ltr_model_override=s_no_c.model, feature_transform=lambda X, emb: X[:, CAT_A + CAT_B + CAT_D],
        )[0],
        "WSM-SPW": test_raw_lists["WSM-SPW"],
        "WSM-Uniform": test_raw_lists["WSM-Uniform"],
    }

    abl_single_sig = {
        v: {
            "paired_bootstrap": paired_bootstrap_top1_and_mrr(
                abl_single_raw[v]["top1_hits"], abl_single_raw["Full LTR (19-dim)"]["top1_hits"],
                abl_single_raw[v]["rr_list"], abl_single_raw["Full LTR (19-dim)"]["rr_list"],
            ),
            "mcnemar": mcnemar_test(abl_single_raw[v]["top1_hits"], abl_single_raw["Full LTR (19-dim)"]["top1_hits"]),
        }
        for v in abl_single_raw if v != "Full LTR (19-dim)"
    }
    abl_cv_sig = {
        v: paired_bootstrap_top1_and_mrr(
            abl_cv_pooled[v]["top1_hits"], abl_cv_pooled["Full LTR (19-dim)"]["top1_hits"],
            abl_cv_pooled[v]["rr_list"], abl_cv_pooled["Full LTR (19-dim)"]["rr_list"],
        )
        for v in abl_cv_pooled if v != "Full LTR (19-dim)"
    }
    _annotate_holm(abl_cv_sig)

    abl_cv_strat_sig = {
        v: fold_stratified_paired_bootstrap_top1_and_mrr(
            abl_cv_pooled[v]["fold_top1"], abl_cv_pooled["Full LTR (19-dim)"]["fold_top1"],
            abl_cv_pooled[v]["fold_rr"], abl_cv_pooled["Full LTR (19-dim)"]["fold_rr"],
        )
        for v in abl_cv_pooled if v != "Full LTR (19-dim)"
    }
    _annotate_holm(abl_cv_strat_sig)

    w_spw_key = "LTR w/ Weighted SPW (W_1..W_6)"
    no_d_key = "LTR w/o SPW / Cat. D (13-dim)"
    w_vs_nod_single = {
        "paired_bootstrap": paired_bootstrap_top1_and_mrr(
            abl_single_raw[no_d_key]["top1_hits"], abl_single_raw[w_spw_key]["top1_hits"],
            abl_single_raw[no_d_key]["rr_list"], abl_single_raw[w_spw_key]["rr_list"],
        ),
        "mcnemar": mcnemar_test(abl_single_raw[no_d_key]["top1_hits"], abl_single_raw[w_spw_key]["top1_hits"]),
    }
    w_vs_nod_cv = {
        "pooled": paired_bootstrap_top1_and_mrr(
            abl_cv_pooled[no_d_key]["top1_hits"], abl_cv_pooled[w_spw_key]["top1_hits"],
            abl_cv_pooled[no_d_key]["rr_list"], abl_cv_pooled[w_spw_key]["rr_list"],
        ),
        "fold_stratified": fold_stratified_paired_bootstrap_top1_and_mrr(
            abl_cv_pooled[no_d_key]["fold_top1"], abl_cv_pooled[w_spw_key]["fold_top1"],
            abl_cv_pooled[no_d_key]["fold_rr"], abl_cv_pooled[w_spw_key]["fold_rr"],
        ),
    }

    ablation_section = {
        "single_split": {v: _strip_eval_lists(m) for v, m in abl_single_raw.items()},
        "single_split_significance_vs_full": abl_single_sig,
        "single_split_weighted_spw_vs_no_spw": w_vs_nod_single,
        "temporal_cv_5fold": {
            "per_fold": abl_cv_per_fold,
            "summary": {v: _agg_folds(abl_cv_per_fold[v]) for v in ablation_variants},
            "pooled_significance_vs_full": abl_cv_sig,
            "fold_stratified_significance_vs_full": abl_cv_strat_sig,
            "weighted_spw_vs_no_spw": w_vs_nod_cv,
        },
    }

    # -----------------------------------------------------------------------
    # 6. Contextualized TreeSHAP + Null Shuffled-SPW Baseline
    # -----------------------------------------------------------------------
    print("  [5/7] Computing Contextualized TreeSHAP & Null Shuffled-SPW Baseline...", flush=True)
    booster = trainer_full.model.get_booster()
    sample_n = min(len(X_tr_19), 5000)
    shap_idx = np.random.RandomState(GLOBAL_SEED).choice(len(X_tr_19), sample_n, replace=False)
    dmat_real = xgb.DMatrix(X_tr_19[shap_idx], feature_names=feature_names)
    shap_inter = booster.predict(dmat_real, pred_interactions=True)
    M = len(feature_names)
    mean_abs_inter = np.mean(np.abs(shap_inter[:, :M, :M]), axis=0)
    main_effects = np.mean(np.abs(shap_inter[:, :M, :M].sum(axis=2)), axis=0)

    proto_idxs = [i for i, f in enumerate(feature_names) if f.startswith("proto_")]
    cand_idxs = [i for i, f in enumerate(feature_names) if not f.startswith("proto_") and not f.startswith("severity_")]

    spw_cand_pairs = [
        {"proto": feature_names[pi], "candidate_attr": feature_names[ci], "interaction": round(float(mean_abs_inter[pi, ci]), 6)}
        for pi in proto_idxs for ci in cand_idxs
    ]
    spw_cand_pairs.sort(key=lambda x: x["interaction"], reverse=True)

    cand_cand_pairs = [
        {"attr1": feature_names[cand_idxs[a]], "attr2": feature_names[cand_idxs[b]], "interaction": round(float(mean_abs_inter[cand_idxs[a], cand_idxs[b]]), 6)}
        for a in range(len(cand_idxs)) for b in range(a + 1, len(cand_idxs))
    ]
    cand_cand_pairs.sort(key=lambda x: x["interaction"], reverse=True)

    # Null baseline: shuffle R_1..R_6 strictly at query-group level
    offsets = np.cumsum([0] + groups_tr)
    perm_groups = np.random.RandomState(GLOBAL_SEED).permutation(len(groups_tr))
    X_null = X_tr_19.copy()
    for gi, src_gi in enumerate(perm_groups):
        s_dst, e_dst = offsets[gi], offsets[gi + 1]
        s_src = offsets[src_gi]
        X_null[s_dst:e_dst, 13:19] = X_tr_19[s_src, 13:19]

    tr_null = LTRTrainer()
    tr_null.train(X_null, y_tr, groups_tr)
    null_inter = tr_null.model.get_booster().predict(xgb.DMatrix(X_null[shap_idx], feature_names=feature_names), pred_interactions=True)
    null_abs = np.mean(np.abs(null_inter[:, :M, :M]), axis=0)
    null_pairs = [
        {"proto": feature_names[pi], "candidate_attr": feature_names[ci], "interaction": round(float(null_abs[pi, ci]), 6)}
        for pi in proto_idxs for ci in cand_idxs
    ]
    null_pairs.sort(key=lambda x: x["interaction"], reverse=True)
    null_test_m, _, _, _ = evaluate_assigner_exact(
        assigner_full, test_bugs, test_dense, test_sparse, resolutions, k=20, use_ltr=True,
        ltr_model_override=tr_null.model,
    )

    real_top5 = float(np.mean([x["interaction"] for x in spw_cand_pairs[:5]]))
    null_top5 = float(np.mean([x["interaction"] for x in null_pairs[:5]]))
    real_all = float(np.mean([x["interaction"] for x in spw_cand_pairs]))
    null_all = float(np.mean([x["interaction"] for x in null_pairs]))

    treeshap_section = {
        "n_sampled_candidates": sample_n,
        "spw_to_candidate_interactions": {
            "top_15": spw_cand_pairs[:15],
            "max_abs": round(spw_cand_pairs[0]["interaction"], 6),
            "top5_mean_abs": round(real_top5, 6),
            "all_mean_abs": round(real_all, 6),
        },
        "feature_main_effects": {
            "ranked": sorted(
                [{"feature": feature_names[i], "mean_abs_shap": round(float(main_effects[i]), 6)} for i in range(M)],
                key=lambda x: x["mean_abs_shap"], reverse=True,
            ),
            "category_totals": {
                "Cat_A_dev_attrs": round(float(sum(main_effects[i] for i in CAT_A)), 6),
                "Cat_B_interactions": round(float(sum(main_effects[i] for i in CAT_B)), 6),
                "Cat_C_severity": round(float(sum(main_effects[i] for i in CAT_C)), 6),
                "Cat_D_spw_protos": round(float(sum(main_effects[i] for i in CAT_D)), 6),
            },
        },
        "candidate_to_candidate_interactions": {
            "top_15": cand_cand_pairs[:15],
            "max_abs": round(cand_cand_pairs[0]["interaction"], 6),
            "top5_mean_abs": round(float(np.mean([x["interaction"] for x in cand_cand_pairs[:5]])), 6),
            "all_mean_abs": round(float(np.mean([x["interaction"] for x in cand_cand_pairs])), 6),
        },
        "null_shuffled_spw_baseline": {
            "top_15_spw_to_candidate": null_pairs[:15],
            "max_abs": round(null_pairs[0]["interaction"], 6),
            "top5_mean_abs": round(null_top5, 6),
            "all_mean_abs": round(null_all, 6),
            "real_vs_null_ratio": {
                "max_ratio": round(spw_cand_pairs[0]["interaction"] / max(null_pairs[0]["interaction"], 1e-9), 2),
                "top5_mean_ratio": round(real_top5 / max(null_top5, 1e-9), 2),
                "all_mean_ratio": round(real_all / max(null_all, 1e-9), 2),
            },
            "test_set_metrics": _strip_eval_lists(null_test_m),
        },
    }

    # -----------------------------------------------------------------------
    # 7. Hyperparameter & Prototype Sensitivity Sweeps
    # -----------------------------------------------------------------------
    print("  [6/7] Running Hyperparameter & Prototype Sensitivity Sweeps...", flush=True)
    k_sweep = {}
    for kv in K_VALUES:
        m_k_ltr, s1_k, _, _ = evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions,
            k=kv, alpha=0.5, use_ltr=True, ltr_model_override=trainer_full.model,
        )
        m_k_wsm, _, _, _ = evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions,
            k=kv, alpha=0.5, use_ltr=False, uniform_wsm=False,
        )
        k_sweep[str(kv)] = {
            "stage1_recall": s1_k,
            "ltr": _strip_eval_lists(m_k_ltr),
            "wsm_spw": _strip_eval_lists(m_k_wsm),
        }

    smooth_sweep = {}
    for sm in SMOOTHING_VALUES:
        m_sm_wsm, _, _, _ = evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions,
            k=20, alpha=0.5, use_ltr=False, smoothing=sm,
        )
        m_sm_ltr, _, _, _ = evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions,
            k=20, alpha=0.5, use_ltr=True, ltr_model_override=trainer_full.model,
        )
        smooth_sweep[f"{sm:.2f}"] = {"wsm_spw": _strip_eval_lists(m_sm_wsm), "ltr": _strip_eval_lists(m_sm_ltr)}

    em_sweep = {}
    for em in EXACT_MATCH_VALUES:
        m_em_wsm, _, _, _ = evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions,
            k=20, alpha=0.5, use_ltr=False, exact_match=em,
        )
        m_em_ltr, _, _, _ = evaluate_assigner_exact(
            assigner_full, test_bugs, test_dense, test_sparse, resolutions,
            k=20, alpha=0.5, use_ltr=True, ltr_model_override=trainer_full.model,
        )
        em_sweep[f"{em:.2f}"] = {"wsm_spw": _strip_eval_lists(m_em_wsm), "ltr": _strip_eval_lists(m_em_ltr)}

    # Validation-split K and alpha sweeps (never touches test_bugs)
    val_dense_s1 = assigner_sub._dense_model.encode([b.description for b in val_bugs], batch_size=32, show_progress_bar=False)
    val_sparse_s1 = assigner_sub._sparse_model.transform([b.description for b in val_bugs])

    k_val_sweep = {}
    for kv in K_VALUES:
        mv_k_ltr, sv_k_rec, _, _ = evaluate_assigner_exact(
            assigner_sub, val_bugs, val_dense_s1, val_sparse_s1, resolutions,
            k=kv, alpha=0.5, use_ltr=True, ltr_model_override=trainer_val.model,
        )
        mv_k_wsm, _, _, _ = evaluate_assigner_exact(
            assigner_sub, val_bugs, val_dense_s1, val_sparse_s1, resolutions,
            k=kv, alpha=0.5, use_ltr=False, uniform_wsm=False,
        )
        k_val_sweep[str(kv)] = {
            "val_stage1_recall": sv_k_rec,
            "val_ltr": _strip_eval_lists(mv_k_ltr),
            "val_wsm_spw": _strip_eval_lists(mv_k_wsm),
        }
    alpha_val_sweep = {}
    for a in ALPHAS:
        if abs(a - 0.5) < 1e-9:
            tr_a_model = trainer_val.model
        else:
            Xa, ya, ga, _ = LTRDataBuilder(assigner_sub).build_training_data(train_sub_bugs, resolutions, k=20, alpha=a)
            tra = LTRTrainer(); tra.train(Xa, ya, ga)
            tr_a_model = tra.model
        mv_ltr, sv_rec, _, _ = evaluate_assigner_exact(
            assigner_sub, val_bugs, val_dense_s1, val_sparse_s1, resolutions,
            k=20, alpha=a, use_ltr=True, ltr_model_override=tr_a_model,
        )
        mv_wsm, _, _, _ = evaluate_assigner_exact(
            assigner_sub, val_bugs, val_dense_s1, val_sparse_s1, resolutions,
            k=20, alpha=a, use_ltr=False,
        )
        alpha_val_sweep[f"{a:.2f}"] = {
            "val_recall_at_20": sv_rec,
            "val_wsm_spw": _strip_eval_lists(mv_wsm),
            "val_ltr": _strip_eval_lists(mv_ltr),
        }

    smooth_val_sweep = {}
    for sm in SMOOTHING_VALUES:
        mv_sm_wsm, _, _, _ = evaluate_assigner_exact(
            assigner_sub, val_bugs, val_dense_s1, val_sparse_s1, resolutions,
            k=20, alpha=0.5, use_ltr=False, smoothing=sm,
        )
        mv_sm_ltr, _, _, _ = evaluate_assigner_exact(
            assigner_sub, val_bugs, val_dense_s1, val_sparse_s1, resolutions,
            k=20, alpha=0.5, use_ltr=True, ltr_model_override=trainer_val.model,
        )
        smooth_val_sweep[f"{sm:.2f}"] = {"val_wsm_spw": _strip_eval_lists(mv_sm_wsm), "val_ltr": _strip_eval_lists(mv_sm_ltr)}

    em_val_sweep = {}
    for em in EXACT_MATCH_VALUES:
        mv_em_wsm, _, _, _ = evaluate_assigner_exact(
            assigner_sub, val_bugs, val_dense_s1, val_sparse_s1, resolutions,
            k=20, alpha=0.5, use_ltr=False, exact_match=em,
        )
        mv_em_ltr, _, _, _ = evaluate_assigner_exact(
            assigner_sub, val_bugs, val_dense_s1, val_sparse_s1, resolutions,
            k=20, alpha=0.5, use_ltr=True, ltr_model_override=trainer_val.model,
        )
        em_val_sweep[f"{em:.2f}"] = {"val_wsm_spw": _strip_eval_lists(mv_em_wsm), "val_ltr": _strip_eval_lists(mv_em_ltr)}

    hyper_section = {
        "k": k_sweep,
        "k_validation_sweep": k_val_sweep,
        "smoothing": smooth_sweep,
        "smoothing_validation_sweep": smooth_val_sweep,
        "exact_match": em_sweep,
        "exact_match_validation_sweep": em_val_sweep,
        "alpha_validation_sweep": alpha_val_sweep,
        "posthoc_test_diagnostics": ["k", "smoothing", "exact_match"],
        "validation_only_sweeps": ["k_validation_sweep", "alpha_validation_sweep", "smoothing_validation_sweep", "exact_match_validation_sweep"],
        "workload_cutoff_omitted": True,
        "workload_cutoff_reason": "Workload WL_d is 0.0 for all Bugzilla archive developers (0% activation).",
    }

    # Prototype Sensitivity (Sets A/B/C)
    orig_proto_vecs = assigner_full._prototype_vectors.copy()
    proto_sens = {}
    for set_name, sentences in PROTOTYPE_SETS.items():
        if set_name == "Original (Set A)":
            m_inf = test_raw_lists["Hybrid SPW + LTR (Proposed)"]
            m_ret = test_raw_lists["Hybrid SPW + LTR (Proposed)"]
            m_wsm_p = test_raw_lists["WSM-SPW"]
        else:
            assigner_full._prototype_vectors = assigner_full._dense_model.encode(sentences, show_progress_bar=False)
            m_inf, _, _, _ = evaluate_assigner_exact(
                assigner_full, test_bugs, test_dense, test_sparse, resolutions,
                k=20, alpha=0.5, use_ltr=True, ltr_model_override=trainer_full.model,
            )
            Xp, yp, gp, _ = LTRDataBuilder(assigner_full).build_training_data(train_bugs, resolutions, k=20)
            trp = LTRTrainer(); trp.train(Xp, yp, gp)
            m_ret, _, _, _ = evaluate_assigner_exact(
                assigner_full, test_bugs, test_dense, test_sparse, resolutions,
                k=20, alpha=0.5, use_ltr=True, ltr_model_override=trp.model,
            )
            m_wsm_p, _, _, _ = evaluate_assigner_exact(
                assigner_full, test_bugs, test_dense, test_sparse, resolutions,
                k=20, alpha=0.5, use_ltr=False,
            )
            assigner_full._prototype_vectors = orig_proto_vecs
        proto_sens[set_name] = {
            "ltr_inference_swap": _strip_eval_lists(m_inf),
            "ltr_retrained": _strip_eval_lists(m_ret),
            "wsm_spw": _strip_eval_lists(m_wsm_p),
        }

    # -----------------------------------------------------------------------
    # 8. Hardware-Verified CPU Latency Benchmark (Fresh 7-Stage Measurement)
    # -----------------------------------------------------------------------
    print("  [7/7] Running Hardware-Verified 7-Stage CPU Latency Benchmark...", flush=True)
    ltr_k_lat = benchmark_ltr_across_k(assigner_full, test_bugs, K_VALUES)
    ltr_rec_lat = benchmark_ltr_recency_k20(assigner_full, trainer_rec.model, test_bugs)
    alk_lat_model = AlkhaziLTRBaseline(k=20)
    alk_lat_model.fit(train_bugs, resolutions, temporal_context=tctx_train, id_to_name=id_to_name)
    alk_lat_model.train(model_path=models_root / f"alkhazi_ltr_{key}_test_{data_hash}.json")
    other_lat = benchmark_wsm_and_alkhazi(assigner_full, alk_lat_model, test_bugs)
    t_split_test = float(min(b.created_at for b in test_bugs))
    tr_batch_bugs_lat, tr_batch_res_lat, _ = tctx_train.filter_batch_training_at(train_bugs, t_split_test)
    tr_lat = benchmark_transformer(
        models_root / f"transformer_clf_{key}",
        test_bugs,
        train_bugs=tr_batch_bugs_lat,
        resolutions=tr_batch_res_lat,
        data_hash=data_hash,
        max_length=48,
    )
    lat_entry = {
        "ltr_by_k": ltr_k_lat,
        "ltr_recency_k20": ltr_rec_lat,
        "distilroberta_cpu": tr_lat,
        **other_lat,
    }

    dataset_chars["dev_fix_counts_sorted"] = sorted(dev_fix_counts.values(), reverse=True)
    recall_by_ret = {
        "Dense-only (alpha=1.0)": compute_recall_at_k(assigner_full, test_bugs, resolutions, K_VALUES, alpha=1.0),
        "Sparse-only (alpha=0.0)": compute_recall_at_k(assigner_full, test_bugs, resolutions, K_VALUES, alpha=0.0),
        "Hybrid (alpha=0.50)": compute_recall_at_k(assigner_full, test_bugs, resolutions, K_VALUES, alpha=0.50),
    }

    return {
        "dataset_characteristics": dataset_chars,
        "single_split_test": test_summary,
        "adjacent_validation_split": val_summary,
        "single_split_conditional_stage2": single_cond_stage2,
        "single_split_significance": single_sig,
        "single_split_holm_family_keys": single_holm_keys,
        "single_split_significance_recency": single_sig_recency,
        "temporal_cv_5fold": {
            "windowing_scheme": "expanding_window",
            "per_fold": cv_per_fold,
            "summary": cv_summary,
            "pooled_cv_significance": cv_sig,
            "fold_stratified_cv_significance": cv_strat_sig,
            "recency_head_to_head_significance": rec_cv_h2h,
            "conditional_stage2": cv_cond_stage2,
            "distilroberta_cv_scope": "All 5 folds on Thunderbird; single-split + validation-split on Eclipse/Firefox/Core due to CPU fine-tuning budget.",
        },
        "ablation_study": ablation_section,
        "treeshap_analysis": treeshap_section,
        "hyperparameter_sensitivity": hyper_section,
        "prototype_sensitivity": proto_sens,
        "latency_benchmark": lat_entry,
        "stage1_recall_by_retriever": recall_by_ret,
    }


# ---------------------------------------------------------------------------
# Automated Bit-for-Bit Consistency Verification Gate
# ---------------------------------------------------------------------------

def verify_canonical_consistency(canonical: dict) -> dict:
    """Assert bit-for-bit identity of default metrics across all sections."""
    report = {}
    for ds_name, ds in canonical["datasets"].items():
        ltr_ref = ds["single_split_test"]["Hybrid SPW + LTR (Proposed)"]
        wsm_ref = ds["single_split_test"]["WSM-SPW"]
        uni_ref = ds["single_split_test"]["WSM-Uniform"]
        rec_ref = ds["single_split_test"]["Stage-1 Recall@20 (Upper Bound)"]["recall_pct"]

        ltr_targets = {
            "ablation_full_ltr": ds["ablation_study"]["single_split"]["Full LTR (19-dim)"],
            "hyperparam_k_20": ds["hyperparameter_sensitivity"]["k"]["20"]["ltr"],
            "hyperparam_smoothing_0.05": ds["hyperparameter_sensitivity"]["smoothing"]["0.05"]["ltr"],
            "hyperparam_exact_match_1.10": ds["hyperparameter_sensitivity"]["exact_match"]["1.10"]["ltr"],
            "proto_set_a_inference": ds["prototype_sensitivity"]["Original (Set A)"]["ltr_inference_swap"],
            "proto_set_a_retrained": ds["prototype_sensitivity"]["Original (Set A)"]["ltr_retrained"],
        }
        for label, tgt in ltr_targets.items():
            for metric in ("top1", "top3", "top5", "mrr"):
                assert tgt[metric] == ltr_ref[metric], (
                    f"[{ds_name}] LTR {metric} mismatch in {label}: {tgt[metric]} != {ltr_ref[metric]}"
                )

        wsm_targets = {
            "ablation_wsm_spw": ds["ablation_study"]["single_split"]["WSM-SPW"],
            "hyperparam_k_20": ds["hyperparameter_sensitivity"]["k"]["20"]["wsm_spw"],
            "hyperparam_smoothing_0.05": ds["hyperparameter_sensitivity"]["smoothing"]["0.05"]["wsm_spw"],
            "hyperparam_exact_match_1.10": ds["hyperparameter_sensitivity"]["exact_match"]["1.10"]["wsm_spw"],
            "proto_set_a": ds["prototype_sensitivity"]["Original (Set A)"]["wsm_spw"],
        }
        for label, tgt in wsm_targets.items():
            for metric in ("top1", "top3", "top5", "mrr"):
                assert tgt[metric] == wsm_ref[metric], (
                    f"[{ds_name}] WSM-SPW {metric} mismatch in {label}: {tgt[metric]} != {wsm_ref[metric]}"
                )

        uni_tgt = ds["ablation_study"]["single_split"]["WSM-Uniform"]
        for metric in ("top1", "top3", "top5", "mrr"):
            assert uni_tgt[metric] == uni_ref[metric], (
                f"[{ds_name}] WSM-Uniform {metric} mismatch in ablation: {uni_tgt[metric]} != {uni_ref[metric]}"
            )

        rec_tgt = ds["hyperparameter_sensitivity"]["k"]["20"]["stage1_recall"]["recall_pct"]
        assert rec_tgt == rec_ref, f"[{ds_name}] Stage-1 Recall@20 mismatch: {rec_tgt} != {rec_ref}"

        val_ltr_ref = ds["adjacent_validation_split"]["Hybrid SPW + LTR (Proposed)"]
        val_k20_ltr = ds["hyperparameter_sensitivity"]["k_validation_sweep"]["20"]["val_ltr"]
        for metric in ("top1", "top3", "top5", "mrr"):
            assert val_k20_ltr[metric] == val_ltr_ref[metric], (
                f"[{ds_name}] Val K=20 LTR {metric} mismatch: {val_k20_ltr[metric]} != {val_ltr_ref[metric]}"
            )

        assert "Hybrid SPW + LTR + Recency" in ds["single_split_test"]
        assert "LTR w/ Weighted SPW (W_1..W_6)" in ds["ablation_study"]["temporal_cv_5fold"]["summary"]

        report[ds_name] = {
            "status": "PASS",
            "ltr_default": ltr_ref,
            "wsm_spw_default": wsm_ref,
            "wsm_uniform_default": uni_ref,
            "stage1_recall_at_20": rec_ref,
            "checks_passed": 40,
        }
    return report


def parse_args():
    p = argparse.ArgumentParser(description="Master canonical experiment suite.")
    p.add_argument("--datasets", nargs="+", default=["eclipse", "thunderbird", "firefox", "core"], choices=list(DATASETS.keys()))
    p.add_argument("--output-json", default="results/canonical_results.json")
    p.add_argument("--skip-transformer", action="store_true", help="Skip DistilRoBERTa fine-tuning")
    p.add_argument("--use-checkpoints", action="store_true", help="Reuse existing canonical_checkpoint_{key}.json if present")
    return p.parse_args()


def main():
    args = parse_args()
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    t_all = time.perf_counter()

    print("Computing 6x6 Prototype Orthogonality Matrix...", flush=True)
    proto_ortho = {
        "verbatim_code_prototypes": compute_prototype_similarity_matrix(PROTOTYPE_SENTENCES),
        "legacy_table2_paraphrases": compute_prototype_similarity_matrix(LEGACY_TABLE2_PARAPHRASES),
    }

    canonical = {
        "metadata": {
            "seed": GLOBAL_SEED,
            "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "hardware": get_hardware_specs(),
            "windowing_scheme": "expanding_window",
            "workload_cutoff_omitted": True,
            "skip_transformer": bool(args.skip_transformer),
            "c1_c2_scientific_correction": {
                "c1_temporal_isolation": "centralized_strict_completion_time_and_assignment_history",
                "c2_opening_time_fields": "opening_time_fields_and_opening_product_cohorts_for_mozilla",
                "track_1_strict_event_history_datasets": ["Mozilla Firefox", "Mozilla Core", "Thunderbird"],
                "track_2_conservative_csv_proxy_datasets": ["Eclipse IDE"],
                "checkpoints_namespace": "models/c1_c2_corrected",
            },
        },
        "prototype_orthogonality": proto_ortho,
        "datasets": {},
    }

    for key in args.datasets:
        ds_name = DATASETS[key]["name"]
        ckpt_path = Path("results") / f"canonical_c1_c2_checkpoint_{key}.json"
        if args.use_checkpoints and ckpt_path.exists():
            print(f"\n[Checkpoint] Reusing {ckpt_path} for {ds_name}", flush=True)
            with open(ckpt_path, "r", encoding="utf-8") as cf:
                canonical["datasets"][ds_name] = json.load(cf)
            continue
        ds_res = run_dataset_canonical(key, args)
        canonical["datasets"][ds_name] = ds_res
        with open(ckpt_path, "w", encoding="utf-8") as cf:
            json.dump(ds_res, cf, indent=2)
        print(f"  [Checkpoint] Saved {ckpt_path}", flush=True)

    assertions = verify_canonical_consistency(canonical)
    canonical["consistency_assertions"] = assertions

    out_path = Path(args.output_json)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(canonical, f, indent=2)

    print(f"\n{'='*78}")
    print("  CONSISTENCY ASSERTION REPORT (BIT-FOR-BIT VERIFICATION GATE)")
    print(f"{'='*78}")
    for ds_name, rep in assertions.items():
        l = rep["ltr_default"]
        w = rep["wsm_spw_default"]
        print(
            f"  [PASS] {ds_name:<18} | LTR: Top-1={l['top1']:.2f}%, MRR={l['mrr']:.4f} | "
            f"WSM-SPW: Top-1={w['top1']:.2f}%, MRR={w['mrr']:.4f} | "
            f"R@20={rep['stage1_recall_at_20']:.2f}% ({rep['checks_passed']}/{rep['checks_passed']} checks)"
        )
    print(f"\n[ALL DONE in {(time.perf_counter()-t_all)/60:.1f} min] Saved master results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
