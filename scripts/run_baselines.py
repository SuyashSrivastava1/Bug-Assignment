"""
scripts/run_baselines.py — State-of-the-art baseline comparison.

Evaluates all baselines under identical cleaned chronological splits,
zero-leakage developer pools, and zero availability filtering:
  (0) Candidate-Generation Recall@20 & In-Train Upper Bound
  (1) Most-Frequent-Developer (Popularity)
  (2) TF-IDF + Cosine (Max, Top-5 Sum, Concatenated Profile -> strongest on val)
  (3) BM25 Sparse Retrieval (Max, Top-5 Sum, Concatenated Profile -> strongest on val)
  (4) SBERT + Cosine (Max, Top-5 Sum, Centroid Profile, Concatenated Profile -> strongest on val)
  (5) kNN Majority Voting (over top-20 hybrid retrieved historical bugs)
  (6) SVM Classifier (LinearSVC, Candidate Space & Full Pool)
  (7) Alkhazi et al. (2020) Prior LTR (TF-IDF Pool & Hybrid Pool)
  (8) Fine-Tuned Transformer Classifier (Dipongkor & Moran, 2023: distilroberta-base)
  (9) Proposed WSM (WSM-SPW)
  (10) Proposed LTR (Hybrid SPW + Pairwise XGBRanker)

Run from project root:
    python scripts/run_baselines.py --datasets eclipse
    python scripts/run_baselines.py --datasets eclipse thunderbird firefox core
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.evaluation.dataset_utils import (
    DATASETS,
    load_canonical_split,
    compute_ranking_metrics,
)
from src.models.assigner import BugAssigner
from src.models.ltr_data_builder import LTRDataBuilder
from src.models.ltr_trainer import LTRTrainer
from src.models.alkhazi_ltr import AlkhaziLTRBaseline
from src.models.transformer_classifier import TransformerBugClassifier


# ---------------------------------------------------------------------------
# Candidate-Generation Extraction & Recall Metric
# ---------------------------------------------------------------------------

def extract_candidates_and_recall(
    assigner: BugAssigner,
    test_bugs: list,
    resolutions: dict,
    devs: list,
    k: int = 20,
    alpha: float = 0.5,
):
    """Extract Stage-1 top-K candidate pools under strict C-1 temporal isolation."""
    test_texts = [b.description for b in test_bugs]
    test_dense = assigner._dense_model.encode(test_texts, show_progress_bar=False)
    test_sparse = assigner._sparse_model.transform(test_texts)

    sims_dense = cosine_similarity(test_dense, assigner._historical_dense)
    sims_sparse = cosine_similarity(test_sparse, assigner._historical_sparse)
    hybrid_sims = (sims_dense * alpha) + (sims_sparse * (1.0 - alpha))

    dev_id_set = {d.id for d in devs}
    tctx = getattr(assigner, "_temporal_ctx", None)
    has_ts = getattr(assigner, "_has_timestamps", False)
    cand_pools = []
    retrieved_resolvers_list = []
    recall_hits = 0

    for i, bug in enumerate(test_bugs):
        actual = resolutions[bug.id]
        s = hybrid_sims[i].copy()
        if tctx is not None and has_ts and getattr(bug, "created_at", 0.0) > 0.0:
            obs_dev_ids, eff_elig, _, _ = tctx.resolve_at(float(bug.created_at))
            s[~eff_elig] = -1.0
        else:
            obs_dev_ids = None
        top_k_idx = s.argsort()[-k:][::-1]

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
                hb = assigner._historical_bugs[idx]
                did = resolutions.get(hb.id)
                if did is None:
                    continue
            resolvers_with_sim.append((did, float(s[idx])))
            if did in dev_id_set:
                cands_set.add(did)

        avail_ids = sorted(cands_set) if cands_set else sorted(d.id for d in devs)
        cand_pools.append(avail_ids)
        retrieved_resolvers_list.append(resolvers_with_sim)

        if actual in cands_set:
            recall_hits += 1

    recall_pct = round(recall_hits / len(test_bugs) * 100, 2) if test_bugs else 0.0
    return cand_pools, retrieved_resolvers_list, recall_pct, recall_hits, test_dense, sims_dense, sims_sparse


# ---------------------------------------------------------------------------
# Strong Retrieval Variants (TF-IDF, BM25, SBERT) — Strict C-1 Isolated
# ---------------------------------------------------------------------------

def _score_bug_aggregation(
    sims_matrix: np.ndarray,
    dev_indices: dict[int, list[int]],
    mode: str,
    *,
    eval_bugs: list | None = None,
    temporal_context=None,
) -> list[list[int]]:
    """Aggregate per-bug similarity scores into developer rankings ('max' or 'top5_sum') under C-1."""
    if temporal_context is not None and eval_bugs is not None:
        all_dev_ids = sorted(temporal_context.dev_idx_arr.keys())
        rankings = []
        for i, tb in enumerate(eval_bugs):
            qts = float(getattr(tb, "created_at", 0.0))
            obs_dev_ids, eff_elig, _, _ = temporal_context.resolve_at(qts)
            s = sims_matrix[i]
            scored: list[tuple[float, int]] = []
            for did in all_dev_ids:
                idx_arr = temporal_context.dev_idx_arr[did]
                v_idx = idx_arr[obs_dev_ids[idx_arr] == did]
                if len(v_idx) == 0:
                    continue
                vals = s[v_idx]
                if mode == "max":
                    sc = float(vals.max())
                elif mode == "top5_sum":
                    sc = float(vals.sum()) if len(vals) <= 5 else float(np.partition(vals, -5)[-5:].sum())
                else:
                    raise ValueError(f"Unknown mode: {mode}")
                scored.append((sc, did))
            scored.sort(key=lambda x: (-x[0], x[1]))
            rankings.append([did for _, did in scored])
        return rankings

    dev_ids = list(dev_indices.keys())
    idx_arrays = [np.array(dev_indices[did], dtype=np.int32) for did in dev_ids]
    rankings = []

    for i in range(sims_matrix.shape[0]):
        s = sims_matrix[i]
        scores = np.empty(len(dev_ids), dtype=float)
        for j, arr in enumerate(idx_arrays):
            vals = s[arr]
            if mode == "max":
                scores[j] = float(vals.max())
            elif mode == "top5_sum":
                if len(vals) <= 5:
                    scores[j] = float(vals.sum())
                else:
                    scores[j] = float(np.partition(vals, -5)[-5:].sum())
            else:
                raise ValueError(f"Unknown mode: {mode}")
        order = np.argsort(scores)[::-1]
        rankings.append([dev_ids[j] for j in order])
    return rankings


def _dev_indices_at_tsplit(
    train_bugs: list,
    dev_indices_fallback: dict[int, list[int]],
    eval_bugs: list,
    temporal_context=None,
) -> dict[int, list[int]]:
    """Build developer -> eligible train bug index map strictly at T_split = min(eval_bugs.created_at)."""
    if temporal_context is None or not eval_bugs:
        return dev_indices_fallback
    t_split = float(min(getattr(b, "created_at", 0.0) for b in eval_bugs))
    obs_dev_ids, eff_elig, _, _ = temporal_context.resolve_at(t_split)
    dev_map: dict[int, list[int]] = {}
    for idx in np.where(eff_elig)[0]:
        did = int(obs_dev_ids[idx])
        if did > 0:
            dev_map.setdefault(did, []).append(int(idx))
    return dev_map if dev_map else dev_indices_fallback


def _build_dev_profile_docs(train_bugs: list, dev_indices: dict[int, list[int]]) -> tuple[list[int], list[str]]:
    dev_ids = sorted(dev_indices.keys())
    docs = [" ".join(train_bugs[idx].description for idx in dev_indices[did]) for did in dev_ids]
    return dev_ids, docs


def evaluate_tfidf_variants(
    train_bugs: list,
    val_bugs: list,
    test_bugs: list,
    resolutions: dict,
    dev_indices_full: dict[int, list[int]],
    dev_indices_sub: dict[int, list[int]],
    sims_sparse_test: np.ndarray,
    assigner_sub: BugAssigner | None = None,
    return_raw: bool = False,
    temporal_context=None,
    temporal_context_sub=None,
) -> tuple:
    """Evaluate TF-IDF Max, Top-5 Sum, and Concatenated Profile under strict C-1; select strongest on val."""
    t0 = time.perf_counter()
    variants_test = {}
    variants_val_mrr = {}
    rankings_by_label: dict[str, list[list[int]]] = {}

    if temporal_context_sub is None and assigner_sub is not None:
        temporal_context_sub = getattr(assigner_sub, "_temporal_ctx", None)

    for mode, label in [("max", "Max"), ("top5_sum", "Top-5 Sum")]:
        r_test = _score_bug_aggregation(
            sims_sparse_test, dev_indices_full, mode, eval_bugs=test_bugs, temporal_context=temporal_context
        )
        rankings_by_label[label] = r_test
        m_test = compute_ranking_metrics(r_test, test_bugs, resolutions)
        m_test.pop("rr_list", None)
        variants_test[label] = m_test

    dev_idx_test_elig = _dev_indices_at_tsplit(train_bugs, dev_indices_full, test_bugs, temporal_context)
    dev_ids, profile_docs = _build_dev_profile_docs(train_bugs, dev_idx_test_elig)
    prof_vec = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2), sublinear_tf=True)
    X_prof = prof_vec.fit_transform(profile_docs)
    X_q = prof_vec.transform([b.description for b in test_bugs])
    sims_prof = cosine_similarity(X_q, X_prof)
    r_prof = [[dev_ids[j] for j in np.argsort(sims_prof[i])[::-1]] for i in range(len(test_bugs))]
    rankings_by_label["Concatenated Profile"] = r_prof
    m_prof = compute_ranking_metrics(r_prof, test_bugs, resolutions)
    m_prof.pop("rr_list", None)
    variants_test["Concatenated Profile"] = m_prof
    elapsed_ms = round((time.perf_counter() - t0) / max(len(test_bugs), 1) * 1000, 1)

    if assigner_sub is not None and val_bugs:
        q_val_sparse = assigner_sub._sparse_model.transform([b.description for b in val_bugs])
        sims_val_sparse = cosine_similarity(q_val_sparse, assigner_sub._historical_sparse)
        for mode, label in [("max", "Max"), ("top5_sum", "Top-5 Sum")]:
            rv = _score_bug_aggregation(
                sims_val_sparse, dev_indices_sub, mode, eval_bugs=val_bugs, temporal_context=temporal_context_sub
            )
            variants_val_mrr[label] = compute_ranking_metrics(rv, val_bugs, resolutions)["mrr"]

        sub_bugs = assigner_sub._historical_bugs
        dev_idx_val_elig = _dev_indices_at_tsplit(sub_bugs, dev_indices_sub, val_bugs, temporal_context_sub)
        s_ids, s_docs = _build_dev_profile_docs(sub_bugs, dev_idx_val_elig)
        pv_sub = TfidfVectorizer(stop_words="english", max_df=0.8, min_df=1, ngram_range=(1, 2), sublinear_tf=True)
        Xp_sub = pv_sub.fit_transform(s_docs)
        Xq_sub = pv_sub.transform([b.description for b in val_bugs])
        sp_sub = cosine_similarity(Xq_sub, Xp_sub)
        rv_prof = [[s_ids[j] for j in np.argsort(sp_sub[i])[::-1]] for i in range(len(val_bugs))]
        variants_val_mrr["Concatenated Profile"] = compute_ranking_metrics(rv_prof, val_bugs, resolutions)["mrr"]
        best_label = max(variants_val_mrr.keys(), key=lambda k: variants_val_mrr[k])
    else:
        best_label = max(variants_test.keys(), key=lambda k: variants_test[k]["mrr"])

    best_metrics = dict(variants_test[best_label])
    best_metrics["selected_variant"] = best_label
    best_metrics["latency_ms"] = elapsed_ms
    if return_raw:
        return best_metrics, best_label, variants_test, rankings_by_label[best_label]
    return best_metrics, best_label, variants_test


def _compute_bm25_scores(train_texts: list[str], query_texts: list[str]) -> np.ndarray:
    """Fast CSC-indexed Okapi BM25 scoring matrix of shape (n_queries, n_docs)."""
    vec = CountVectorizer(stop_words="english", max_df=0.8, min_df=1)
    X_train = vec.fit_transform(train_texts).tocsc()
    X_test = vec.transform(query_texts)

    n_docs = X_train.shape[0]
    doc_lens = np.asarray(X_train.sum(axis=1)).ravel()
    avgdl = float(doc_lens.mean()) if n_docs > 0 else 1.0
    df = np.diff(X_train.indptr)
    idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
    k1, b_param = 1.5, 0.75
    doc_len_norm = k1 * (1.0 - b_param + b_param * (doc_lens / max(avgdl, 1e-9)))

    scores = np.zeros((len(query_texts), n_docs), dtype=np.float32)
    for i in range(len(query_texts)):
        q_row = X_test.getrow(i)
        doc_scores = np.zeros(n_docs, dtype=np.float32)
        for term_idx in q_row.indices:
            start, end = X_train.indptr[term_idx], X_train.indptr[term_idx + 1]
            if start == end:
                continue
            rows = X_train.indices[start:end]
            tf = X_train.data[start:end].astype(np.float32)
            doc_scores[rows] += idf[term_idx] * (tf * (k1 + 1.0)) / (tf + doc_len_norm[rows] + 1e-9)
        scores[i] = doc_scores
    return scores


def evaluate_bm25_variants(
    train_bugs: list,
    val_bugs: list,
    test_bugs: list,
    resolutions: dict,
    dev_indices_full: dict[int, list[int]],
    dev_indices_sub: dict[int, list[int]],
    train_sub_bugs: list,
    return_raw: bool = False,
    temporal_context=None,
    temporal_context_sub=None,
) -> tuple:
    """Evaluate BM25 Max, Top-5 Sum, and Concatenated Profile under strict C-1; select strongest on val."""
    t0 = time.perf_counter()
    train_texts = [b.description for b in train_bugs]
    test_texts = [b.description for b in test_bugs]
    bm25_test = _compute_bm25_scores(train_texts, test_texts)

    variants_test = {}
    rankings_by_label: dict[str, list[list[int]]] = {}
    for mode, label in [("max", "Max"), ("top5_sum", "Top-5 Sum")]:
        r_test = _score_bug_aggregation(
            bm25_test, dev_indices_full, mode, eval_bugs=test_bugs, temporal_context=temporal_context
        )
        rankings_by_label[label] = r_test
        m_test = compute_ranking_metrics(r_test, test_bugs, resolutions)
        m_test.pop("rr_list", None)
        variants_test[label] = m_test

    dev_idx_test_elig = _dev_indices_at_tsplit(train_bugs, dev_indices_full, test_bugs, temporal_context)
    dev_ids, prof_docs = _build_dev_profile_docs(train_bugs, dev_idx_test_elig)
    bm25_prof = _compute_bm25_scores(prof_docs, test_texts)
    r_prof = [[dev_ids[j] for j in np.argsort(bm25_prof[i])[::-1]] for i in range(len(test_bugs))]
    rankings_by_label["Concatenated Profile"] = r_prof
    m_prof = compute_ranking_metrics(r_prof, test_bugs, resolutions)
    m_prof.pop("rr_list", None)
    variants_test["Concatenated Profile"] = m_prof
    elapsed_ms = round((time.perf_counter() - t0) / max(len(test_bugs), 1) * 1000, 1)

    if train_sub_bugs and val_bugs:
        sub_texts = [b.description for b in train_sub_bugs]
        val_texts = [b.description for b in val_bugs]
        bm25_val = _compute_bm25_scores(sub_texts, val_texts)
        val_mrr = {}
        for mode, label in [("max", "Max"), ("top5_sum", "Top-5 Sum")]:
            rv = _score_bug_aggregation(
                bm25_val, dev_indices_sub, mode, eval_bugs=val_bugs, temporal_context=temporal_context_sub
            )
            val_mrr[label] = compute_ranking_metrics(rv, val_bugs, resolutions)["mrr"]

        dev_idx_val_elig = _dev_indices_at_tsplit(train_sub_bugs, dev_indices_sub, val_bugs, temporal_context_sub)
        s_ids, s_docs = _build_dev_profile_docs(train_sub_bugs, dev_idx_val_elig)
        bm25_val_prof = _compute_bm25_scores(s_docs, val_texts)
        rv_prof = [[s_ids[j] for j in np.argsort(bm25_val_prof[i])[::-1]] for i in range(len(val_bugs))]
        val_mrr["Concatenated Profile"] = compute_ranking_metrics(rv_prof, val_bugs, resolutions)["mrr"]
        best_label = max(val_mrr.keys(), key=lambda k: val_mrr[k])
    else:
        best_label = max(variants_test.keys(), key=lambda k: variants_test[k]["mrr"])

    best_metrics = dict(variants_test[best_label])
    best_metrics["selected_variant"] = best_label
    best_metrics["latency_ms"] = elapsed_ms
    if return_raw:
        return best_metrics, best_label, variants_test, rankings_by_label[best_label]
    return best_metrics, best_label, variants_test


def evaluate_sbert_variants(
    assigner_full: BugAssigner,
    test_dense: np.ndarray,
    sims_dense_test: np.ndarray,
    train_bugs: list,
    val_bugs: list,
    test_bugs: list,
    resolutions: dict,
    dev_indices_full: dict[int, list[int]],
    dev_indices_sub: dict[int, list[int]],
    assigner_sub: BugAssigner | None = None,
    return_raw: bool = False,
    temporal_context=None,
    temporal_context_sub=None,
) -> tuple:
    """Evaluate SBERT Max, Top-5 Sum, Centroid Profile, and Concatenated Profile under strict C-1."""
    t0 = time.perf_counter()
    variants_test = {}
    rankings_by_label: dict[str, list[list[int]]] = {}

    if temporal_context is None:
        temporal_context = getattr(assigner_full, "_temporal_ctx", None)
    if temporal_context_sub is None and assigner_sub is not None:
        temporal_context_sub = getattr(assigner_sub, "_temporal_ctx", None)

    for mode, label in [("max", "Max"), ("top5_sum", "Top-5 Sum")]:
        r_test = _score_bug_aggregation(
            sims_dense_test, dev_indices_full, mode, eval_bugs=test_bugs, temporal_context=temporal_context
        )
        rankings_by_label[label] = r_test
        m_test = compute_ranking_metrics(r_test, test_bugs, resolutions)
        m_test.pop("rr_list", None)
        variants_test[label] = m_test

    dev_idx_test_elig = _dev_indices_at_tsplit(train_bugs, dev_indices_full, test_bugs, temporal_context)
    dev_ids = sorted(dev_idx_test_elig.keys())
    hist_dense = assigner_full._historical_dense
    norms = np.linalg.norm(hist_dense, axis=1, keepdims=True)
    hist_normed = hist_dense / np.maximum(norms, 1e-9)
    centroids = []
    for did in dev_ids:
        c = hist_normed[dev_idx_test_elig[did]].mean(axis=0)
        c_norm = np.linalg.norm(c)
        centroids.append(c / max(c_norm, 1e-9))
    centroids_mat = np.vstack(centroids)
    sims_cent = cosine_similarity(test_dense, centroids_mat)
    r_cent = [[dev_ids[j] for j in np.argsort(sims_cent[i])[::-1]] for i in range(len(test_bugs))]
    rankings_by_label["Centroid Profile"] = r_cent
    m_cent = compute_ranking_metrics(r_cent, test_bugs, resolutions)
    m_cent.pop("rr_list", None)
    variants_test["Centroid Profile"] = m_cent

    concat_docs = [
        " ".join(train_bugs[idx].description for idx in dev_idx_test_elig[did][-20:])
        for did in dev_ids
    ]
    prof_emb = assigner_full._dense_model.encode(concat_docs, show_progress_bar=False)
    sims_concat = cosine_similarity(test_dense, prof_emb)
    r_concat = [[dev_ids[j] for j in np.argsort(sims_concat[i])[::-1]] for i in range(len(test_bugs))]
    rankings_by_label["Concatenated Profile"] = r_concat
    m_concat = compute_ranking_metrics(r_concat, test_bugs, resolutions)
    m_concat.pop("rr_list", None)
    variants_test["Concatenated Profile"] = m_concat
    elapsed_ms = round((time.perf_counter() - t0) / max(len(test_bugs), 1) * 1000, 1)

    if assigner_sub is not None and val_bugs:
        val_dense = assigner_sub._dense_model.encode([b.description for b in val_bugs], show_progress_bar=False)
        sims_val_dense = cosine_similarity(val_dense, assigner_sub._historical_dense)
        val_mrr = {}
        for mode, label in [("max", "Max"), ("top5_sum", "Top-5 Sum")]:
            rv = _score_bug_aggregation(
                sims_val_dense, dev_indices_sub, mode, eval_bugs=val_bugs, temporal_context=temporal_context_sub
            )
            val_mrr[label] = compute_ranking_metrics(rv, val_bugs, resolutions)["mrr"]

        sub_bugs = assigner_sub._historical_bugs
        dev_idx_val_elig = _dev_indices_at_tsplit(sub_bugs, dev_indices_sub, val_bugs, temporal_context_sub)
        s_ids = sorted(dev_idx_val_elig.keys())
        hd_sub = assigner_sub._historical_dense
        hn_sub = hd_sub / np.maximum(np.linalg.norm(hd_sub, axis=1, keepdims=True), 1e-9)
        cent_sub = np.vstack([
            (hn_sub[dev_idx_val_elig[did]].mean(axis=0)) / max(np.linalg.norm(hn_sub[dev_idx_val_elig[did]].mean(axis=0)), 1e-9)
            for did in s_ids
        ])
        sc_sub = cosine_similarity(val_dense, cent_sub)
        rv_cent = [[s_ids[j] for j in np.argsort(sc_sub[i])[::-1]] for i in range(len(val_bugs))]
        val_mrr["Centroid Profile"] = compute_ranking_metrics(rv_cent, val_bugs, resolutions)["mrr"]

        s_concat = [" ".join(sub_bugs[idx].description for idx in dev_idx_val_elig[did][-20:]) for did in s_ids]
        pe_sub = assigner_sub._dense_model.encode(s_concat, show_progress_bar=False)
        scon_sub = cosine_similarity(val_dense, pe_sub)
        rv_concat = [[s_ids[j] for j in np.argsort(scon_sub[i])[::-1]] for i in range(len(val_bugs))]
        val_mrr["Concatenated Profile"] = compute_ranking_metrics(rv_concat, val_bugs, resolutions)["mrr"]
        best_label = max(val_mrr.keys(), key=lambda k: val_mrr[k])
    else:
        best_label = max(variants_test.keys(), key=lambda k: variants_test[k]["mrr"])

    best_metrics = dict(variants_test[best_label])
    best_metrics["selected_variant"] = best_label
    best_metrics["latency_ms"] = elapsed_ms
    if return_raw:
        return best_metrics, best_label, variants_test, rankings_by_label[best_label]
    return best_metrics, best_label, variants_test


# ---------------------------------------------------------------------------
# Other Baselines & Proposed Methods
# ---------------------------------------------------------------------------

def evaluate_popularity(train_bugs, test_bugs, resolutions, temporal_context=None) -> dict:
    if temporal_context is not None and test_bugs:
        rankings = []
        for tb in test_bugs:
            obs_dev_ids, eff_elig, _, _ = temporal_context.resolve_at(float(getattr(tb, "created_at", 0.0)))
            elig_devs = obs_dev_ids[eff_elig]
            elig_devs = elig_devs[elig_devs > 0]
            if len(elig_devs) > 0:
                uniq_d, cnts_d = np.unique(elig_devs, return_counts=True)
                ord_p = np.lexsort((uniq_d, -cnts_d))
                rankings.append([int(uniq_d[j]) for j in ord_p])
            else:
                rankings.append([])
        m = compute_ranking_metrics(rankings, test_bugs, resolutions)
        m.pop("rr_list", None)
        return m

    dev_counts: dict[int, int] = {}
    for bug in train_bugs:
        did = resolutions.get(bug.id)
        if did is not None:
            dev_counts[did] = dev_counts.get(did, 0) + 1
    sorted_pop = sorted(dev_counts.keys(), key=lambda did: (-dev_counts[did], did))
    rankings = [sorted_pop for _ in test_bugs]
    m = compute_ranking_metrics(rankings, test_bugs, resolutions)
    m.pop("rr_list", None)
    return m


def evaluate_knn_voting(cand_pools, retrieved_resolvers_list, test_bugs, resolutions) -> dict:
    rankings = []
    for i, _ in enumerate(test_bugs):
        avail_ids_set = set(cand_pools[i])
        votes: dict[int, int] = {}
        vote_sims: dict[int, float] = {}
        for did, sim_val in retrieved_resolvers_list[i]:
            if did in avail_ids_set:
                votes[did] = votes.get(did, 0) + 1
                vote_sims[did] = vote_sims.get(did, 0.0) + sim_val
        ranked_k = sorted(votes.keys(), key=lambda did: (votes[did], vote_sims[did]), reverse=True)
        for did in cand_pools[i]:
            if did not in votes:
                ranked_k.append(did)
        rankings.append(ranked_k)
    m = compute_ranking_metrics(rankings, test_bugs, resolutions)
    m.pop("rr_list", None)
    return m


def evaluate_svm(train_bugs, test_bugs, resolutions, cand_pools, temporal_context=None) -> dict:
    t0 = time.perf_counter()
    if temporal_context is not None and test_bugs:
        t_split = float(min(getattr(b, "created_at", 0.0) for b in test_bugs))
        fit_bugs, fit_res, _ = temporal_context.filter_batch_training_at(train_bugs, t_split)
    else:
        fit_bugs = train_bugs
        fit_res = resolutions

    vec = TfidfVectorizer(stop_words="english", max_df=0.8, max_features=20000)
    X_train = vec.fit_transform([b.description for b in fit_bugs])
    le = LabelEncoder()
    y_train = le.fit_transform([str(fit_res[b.id]) for b in fit_bugs])

    clf = LinearSVC(C=1.0, max_iter=2000, dual=True, random_state=42)
    clf.fit(X_train, y_train)

    class_map = {int(c): idx for idx, c in enumerate(le.classes_)}
    class_order = np.array([int(c) for c in le.classes_])

    X_test = vec.transform([b.description for b in test_bugs])
    decision_matrix = clf.decision_function(X_test)
    if decision_matrix.ndim == 1:
        decision_matrix = np.column_stack([-decision_matrix, decision_matrix])

    rankings_cand = []
    for i in range(len(test_bugs)):
        cand_ids = cand_pools[i]
        d_scores = decision_matrix[i]
        cand_scores = {
            cid: float(d_scores[class_map[cid]]) if cid in class_map else -1e9
            for cid in cand_ids
        }
        rankings_cand.append(sorted(cand_scores.keys(), key=lambda cid: cand_scores[cid], reverse=True))

    metrics_cand = compute_ranking_metrics(rankings_cand, test_bugs, resolutions)
    metrics_cand.pop("rr_list", None)
    metrics_cand["latency_ms"] = round((time.perf_counter() - t0) / max(len(test_bugs), 1) * 1000, 1)

    rankings_full = [list(class_order[np.argsort(decision_matrix[i])[::-1]]) for i in range(len(test_bugs))]
    metrics_full = compute_ranking_metrics(rankings_full, test_bugs, resolutions)
    metrics_full.pop("rr_list", None)

    return {"candidate_space": metrics_cand, "full_pool": metrics_full}


def evaluate_proposed(assigner: BugAssigner, test_bugs, resolutions: dict, use_ltr: bool) -> dict:
    assigner._use_ltr = use_ltr
    t0 = time.perf_counter()
    rankings = []
    for bug in test_bugs:
        _, r, _, _ = assigner.assign(bug, k=20)
        rankings.append([d.id for d, _ in r] if r else [])
    metrics = compute_ranking_metrics(rankings, test_bugs, resolutions)
    metrics.pop("rr_list", None)
    metrics["latency_ms"] = round((time.perf_counter() - t0) / max(len(test_bugs), 1) * 1000, 1)
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Comprehensive baseline comparison.")
    p.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()), choices=list(DATASETS.keys()))
    p.add_argument("--output-json", default="results/baseline_results.json")
    p.add_argument("--skip-transformer", action="store_true", help="Skip fine-tuning DistilRoBERTa")
    p.add_argument("--transformer-epochs", type=int, default=5)
    return p.parse_args()


def main():
    args = parse_args()
    Path("results").mkdir(exist_ok=True)
    Path("models").mkdir(exist_ok=True)
    all_results = {}

    for key in args.datasets:
        split = load_canonical_split(key)
        train_bugs = split["train_bugs"]
        test_bugs = split["test_bugs"]
        val_bugs = split["val_bugs"]
        train_sub_bugs = split["train_sub_bugs"]
        resolutions = split["resolutions"]
        train_devs = split["train_devs"]
        train_sub_devs = split["train_sub_devs"]
        data_hash = split["data_hash"]

        print(f"\n{'='*74}\n  {split['name']} (hash={data_hash})\n{'='*74}")
        print(f"  Train: {len(train_bugs):,} | Val: {len(val_bugs)} | Test: {len(test_bugs)} | Train Devs: {len(train_devs):,}")

        train_dev_set = {d.id for d in train_devs}
        in_train_hits = sum(1 for b in test_bugs if resolutions[b.id] in train_dev_set)
        in_train_pct = round(in_train_hits / len(test_bugs) * 100, 2)

        assigner = BugAssigner()
        assigner.fit(
            train_bugs,
            train_devs,
            resolutions,
            temporal_context=split["temporal_context_train"],
        )

        # Validation assigner for retrieval variant selection (no test peeking)
        assigner_sub = BugAssigner()
        assigner_sub.fit(
            train_sub_bugs,
            train_sub_devs,
            resolutions,
            temporal_context=split["temporal_context_train_sub"],
        )

        # Train or load canonical LTR model keyed by content-and-policy data_hash
        ltr_path = Path("models") / "c1_c2_corrected" / f"canonical_ltr_{key}_{data_hash}.json"
        if not ltr_path.exists():
            builder = LTRDataBuilder(assigner)
            X, y, groups, _ = builder.build_training_data(train_bugs, resolutions, k=20)
            trainer = LTRTrainer()
            trainer.train(X, y, groups)
            trainer.save_model(str(ltr_path))
        assigner.load_ltr_model(str(ltr_path))

        dev_indices_full: dict[int, list[int]] = {}
        for idx, bug in enumerate(train_bugs):
            d = resolutions.get(bug.id)
            if d is not None:
                dev_indices_full.setdefault(d, []).append(idx)

        dev_indices_sub: dict[int, list[int]] = {}
        for idx, bug in enumerate(train_sub_bugs):
            d = resolutions.get(bug.id)
            if d is not None:
                dev_indices_sub.setdefault(d, []).append(idx)

        cand_pools, retrieved_resolvers, cand_recall, recall_hits, test_dense, sims_dense, sims_sparse = (
            extract_candidates_and_recall(assigner, test_bugs, resolutions, train_devs, k=20, alpha=0.5)
        )
        print(f"  In-Train Upper Bound: {in_train_pct:.2f}% ({in_train_hits}/{len(test_bugs)})")
        print(f"  Candidate-Generation Recall@20: {cand_recall:.2f}% ({recall_hits}/{len(test_bugs)})")

        results = {
            "Dataset Stats": {
                "clean_total_bugs": len(split["all_bugs"]),
                "train_bugs": len(train_bugs),
                "test_bugs": len(test_bugs),
                "train_devs": len(train_devs),
                "all_devs": len(split["all_devs"]),
                "in_train_upper_bound_pct": in_train_pct,
                "data_hash": data_hash,
            },
            "Candidate-Generation Recall": {
                "recall_pct": cand_recall,
                "hits": recall_hits,
                "total": len(test_bugs),
            },
        }

        tctx_tr = split["temporal_context_train"]
        tctx_sub = split["temporal_context_train_sub"]

        print("  [1/9] Most-Frequent-Developer (Popularity)...")
        results["Most-Frequent-Developer"] = evaluate_popularity(
            train_bugs, test_bugs, resolutions, temporal_context=tctx_tr
        )

        print("  [2/9] TF-IDF + Cosine (strong retrieval variants)...")
        tfidf_best, tfidf_label, tfidf_all = evaluate_tfidf_variants(
            train_bugs, val_bugs, test_bugs, resolutions,
            dev_indices_full, dev_indices_sub, sims_sparse, assigner_sub,
            temporal_context=tctx_tr, temporal_context_sub=tctx_sub,
        )
        results[f"TF-IDF + Cosine ({tfidf_label})"] = tfidf_best
        results["TF-IDF Variants"] = tfidf_all

        print("  [3/9] BM25 Sparse Retrieval (strong retrieval variants)...")
        bm25_best, bm25_label, bm25_all = evaluate_bm25_variants(
            train_bugs, val_bugs, test_bugs, resolutions,
            dev_indices_full, dev_indices_sub, train_sub_bugs,
            temporal_context=tctx_tr, temporal_context_sub=tctx_sub,
        )
        results[f"BM25 ({bm25_label})"] = bm25_best
        results["BM25 Variants"] = bm25_all

        print("  [4/9] SBERT + Cosine (strong retrieval variants)...")
        sbert_best, sbert_label, sbert_all = evaluate_sbert_variants(
            assigner, test_dense, sims_dense, train_bugs, val_bugs, test_bugs, resolutions,
            dev_indices_full, dev_indices_sub, assigner_sub,
            temporal_context=tctx_tr, temporal_context_sub=tctx_sub,
        )
        results[f"SBERT + Cosine ({sbert_label})"] = sbert_best
        results["SBERT Variants"] = sbert_all

        print("  [5/9] kNN Majority Voting...")
        results["kNN Majority Voting"] = evaluate_knn_voting(cand_pools, retrieved_resolvers, test_bugs, resolutions)

        print("  [6/9] SVM Classifier (LinearSVC)...")
        svm_res = evaluate_svm(train_bugs, test_bugs, resolutions, cand_pools, temporal_context=tctx_tr)
        results["SVM (Candidate Space)"] = svm_res["candidate_space"]
        results["SVM (Full Pool)"] = svm_res["full_pool"]

        print("  [7/9] Alkhazi et al. (2020) Prior LTR...")
        alkhazi = AlkhaziLTRBaseline(k=20)
        alkhazi.fit(train_bugs, resolutions, temporal_context=tctx_tr, id_to_name=split["id_to_name"])
        alkhazi_path = Path("models") / "c1_c2_corrected" / f"alkhazi_ltr_{key}_{data_hash}.json"
        alkhazi.train(model_path=alkhazi_path)
        r_alk_tfidf = alkhazi.rank_test_bugs(test_bugs, cand_pools=None)
        m_alk_tfidf = compute_ranking_metrics(r_alk_tfidf, test_bugs, resolutions)
        m_alk_tfidf.pop("rr_list", None)
        results["Alkhazi et al. (2020) [TF-IDF Pool]"] = m_alk_tfidf

        r_alk_hyb = alkhazi.rank_test_bugs(test_bugs, cand_pools=cand_pools)
        m_alk_hyb = compute_ranking_metrics(r_alk_hyb, test_bugs, resolutions)
        m_alk_hyb.pop("rr_list", None)
        results["Alkhazi et al. (2020) [Hybrid Pool]"] = m_alk_hyb

        if not args.skip_transformer:
            print(f"  [8/9] Fine-Tuned DistilRoBERTa (Dipongkor & Moran, 2023; epochs={args.transformer_epochs})...")
            t_split = float(min(b.created_at for b in test_bugs))
            tr_batch_bugs, tr_batch_res, _ = tctx_tr.filter_batch_training_at(train_bugs, t_split)
            clf = TransformerBugClassifier(model_name="distilroberta-base", max_length=64)
            clf.fit(
                tr_batch_bugs,
                tr_batch_res,
                save_dir=Path("models") / "c1_c2_corrected" / f"transformer_clf_{key}",
                data_hash=data_hash,
                epochs=args.transformer_epochs,
                batch_size=32,
                lr=5e-5,
                seed=42,
            )
            r_tr_full, r_tr_cand = clf.rank_test_bugs(test_bugs, cand_pools=cand_pools)
            m_tr_full = compute_ranking_metrics(r_tr_full, test_bugs, resolutions)
            m_tr_full.pop("rr_list", None)
            m_tr_cand = compute_ranking_metrics(r_tr_cand, test_bugs, resolutions)
            m_tr_cand.pop("rr_list", None)
            results["DistilRoBERTa (Dipongkor 2023, Full Pool)"] = m_tr_full
            results["DistilRoBERTa (Dipongkor 2023, Cand Space)"] = m_tr_cand

        print("  [9/9] Proposed WSM-SPW & Proposed LTR...")
        results["Proposed WSM (WSM-SPW)"] = evaluate_proposed(assigner, test_bugs, resolutions, use_ltr=False)
        results["Proposed LTR (Ours)"] = evaluate_proposed(assigner, test_bugs, resolutions, use_ltr=True)

        all_results[split["name"]] = results

        print(f"\n  {'Method':<44} {'Top-1':>7} {'Top-3':>7} {'Top-5':>7} {'MRR':>8}")
        print(f"  {'-'*77}")
        for method, r in results.items():
            if method in {"Dataset Stats", "Candidate-Generation Recall", "TF-IDF Variants", "BM25 Variants", "SBERT Variants"}:
                continue
            print(
                f"  {method:<44} {r['top1']:>6.2f}% {r['top3']:>6.2f}% "
                f"{r['top5']:>6.2f}% {r['mrr']:>8.4f}"
            )

    out = Path(args.output_json)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[OK] Saved to {out}")


if __name__ == "__main__":
    main()
