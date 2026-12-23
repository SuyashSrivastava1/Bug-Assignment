"""
src/models/alkhazi_ltr.py

Reimplementation of Alkhazi et al. (2020) Prior LTR Baseline:
LambdaMART (XGBRanker) with standard handcrafted bug/developer features
(TF-IDF similarity, component/product match, developer activity/recency/experience)
without Semantic Prototype Weighting (SPW) or dense neural embeddings.

Enforces strict temporal isolation: all features for query bug B_i are
computed exclusively from historical bugs with created_at < B_i.created_at
(and closed_at < B_i.created_at for fix-time calculations).
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.models.ltr_trainer import LTRTrainer


ALKHAZI_FEATURE_NAMES = [
    "tfidf_sim_max",
    "tfidf_sim_mean",
    "tfidf_sim_top5_mean",
    "tfidf_topk_freq",
    "tfidf_topk_sim_sum",
    "component_match",
    "component_fix_count",
    "component_fix_ratio",
    "product_match",
    "product_fix_count",
    "experience",
    "recent_activity_30d",
    "recent_activity_90d",
    "recency_days",
    "mean_fix_time",
]


class AlkhaziLTRBaseline:
    """Prior LTR baseline (Alkhazi et al., 2020) using handcrafted TF-IDF & activity features."""

    def __init__(self, k: int = 20) -> None:
        self.k = k
        self.tfidf = TfidfVectorizer(
            stop_words="english",
            max_df=0.8,
            min_df=1,
            ngram_range=(1, 2),
        )
        self.model: xgb.XGBRanker | None = None
        self._train_bugs: list = []
        self._train_tfidf = None
        self._resolutions: dict = {}
        self._bug_id_to_idx: dict = {}
        self._has_timestamps: bool = False
        self._train_created_arr: np.ndarray = np.empty(0, dtype=np.float64)
        self._default_fix_time: float = 24.0

        # Per-developer sorted temporal indices
        self._dev_ids: list[int] = []
        self._dev_idx_arr: dict[int, np.ndarray] = {}
        self._dev_created_arr: dict[int, np.ndarray] = {}
        self._dev_closed_ts_sorted: dict[int, np.ndarray] = {}
        self._dev_closed_ft_cumsum: dict[int, np.ndarray] = {}
        self._dev_comp_idx_arr: dict[int, dict[str, np.ndarray]] = {}
        self._dev_prod_idx_arr: dict[int, dict[str, np.ndarray]] = {}
        self._dev_comp_ts_arr: dict[int, dict[str, np.ndarray]] = {}
        self._dev_prod_ts_arr: dict[int, dict[str, np.ndarray]] = {}

    def fit(self, train_bugs: list, resolutions: dict) -> None:
        """Fit TF-IDF and build zero-leakage temporal developer indices strictly on train_bugs."""
        self._train_bugs = train_bugs
        self._resolutions = resolutions
        self._bug_id_to_idx = {b.id: idx for idx, b in enumerate(train_bugs)}
        self._train_tfidf = self.tfidf.fit_transform([b.description for b in train_bugs])
        self._has_timestamps = any(getattr(b, "created_at", 0.0) > 0.0 for b in train_bugs)
        self._train_created_arr = np.array(
            [float(getattr(b, "created_at", 0.0)) for b in train_bugs],
            dtype=np.float64,
        )

        valid_fts = [
            getattr(b, "fix_time_hours", 24.0)
            for b in train_bugs
            if getattr(b, "fix_time_hours", 0.0) > 0.0
        ]
        self._default_fix_time = float(np.median(valid_fts)) if valid_fts else 24.0

        dev_indices: dict[int, list[int]] = {}
        for idx, b in enumerate(train_bugs):
            did = resolutions.get(b.id)
            if did is not None:
                dev_indices.setdefault(did, []).append(idx)

        self._dev_ids = sorted(dev_indices.keys())
        self._dev_idx_arr = {}
        self._dev_created_arr = {}
        self._dev_closed_ts_sorted = {}
        self._dev_closed_ft_cumsum = {}
        self._dev_comp_idx_arr = {}
        self._dev_prod_idx_arr = {}
        self._dev_comp_ts_arr = {}
        self._dev_prod_ts_arr = {}

        for did, idxs in dev_indices.items():
            if self._has_timestamps:
                ordered_pairs = sorted(
                    (float(getattr(train_bugs[i], "created_at", 0.0)), i)
                    for i in idxs
                )
                self._dev_created_arr[did] = np.array([p[0] for p in ordered_pairs], dtype=np.float64)
                self._dev_idx_arr[did] = np.array([p[1] for p in ordered_pairs], dtype=np.int32)
            else:
                self._dev_idx_arr[did] = np.array(idxs, dtype=np.int32)
                self._dev_created_arr[did] = np.zeros(len(idxs), dtype=np.float64)
            closed_pairs = sorted(
                (float(getattr(train_bugs[i], "closed_at", 0.0)), float(getattr(train_bugs[i], "fix_time_hours", 24.0)))
                for i in idxs
            )
            self._dev_closed_ts_sorted[did] = np.array([p[0] for p in closed_pairs], dtype=np.float64)
            fts = np.array([p[1] for p in closed_pairs], dtype=np.float64)
            csum = np.zeros(len(fts) + 1, dtype=np.float64)
            csum[1:] = np.cumsum(fts)
            self._dev_closed_ft_cumsum[did] = csum

            comp_map: dict[str, list[int]] = {}
            prod_map: dict[str, list[int]] = {}
            comp_ts_map: dict[str, list[float]] = {}
            prod_ts_map: dict[str, list[float]] = {}
            for i in idxs:
                ts_i = float(getattr(train_bugs[i], "created_at", 0.0))
                comp_map.setdefault(train_bugs[i].module, []).append(i)
                prod_map.setdefault(getattr(train_bugs[i], "product", ""), []).append(i)
                comp_ts_map.setdefault(train_bugs[i].module, []).append(ts_i)
                prod_ts_map.setdefault(getattr(train_bugs[i], "product", ""), []).append(ts_i)
            self._dev_comp_idx_arr[did] = {c: np.array(sorted(v), dtype=np.int32) for c, v in comp_map.items()}
            self._dev_prod_idx_arr[did] = {p: np.array(sorted(v), dtype=np.int32) for p, v in prod_map.items()}
            self._dev_comp_ts_arr[did] = {c: np.array(sorted(v), dtype=np.float64) for c, v in comp_ts_map.items()}
            self._dev_prod_ts_arr[did] = {p: np.array(sorted(v), dtype=np.float64) for p, v in prod_ts_map.items()}

    def _extract_features_for_bug(
        self,
        bug,
        bug_idx: int | None,
        sims: np.ndarray,
        top_k_indices: np.ndarray,
        cand_ids: list[int],
    ) -> np.ndarray:
        """Extract 15-dim handcrafted feature matrix for `cand_ids`."""
        topk_freq: dict[int, int] = {}
        topk_sim_sum: dict[int, float] = {}
        for idx in top_k_indices:
            s_val = float(sims[idx])
            if s_val < 0:
                continue
            did = self._resolutions.get(self._train_bugs[idx].id)
            if did is not None:
                topk_freq[did] = topk_freq.get(did, 0) + 1
                topk_sim_sum[did] = topk_sim_sum.get(did, 0.0) + s_val

        query_ts = float(getattr(bug, "created_at", 0.0))
        use_strict_ts = self._has_timestamps and query_ts > 0.0
        if not use_strict_ts and bug_idx is None:
            query_ts = float("inf")

        rows = []
        for did in cand_ids:
            idx_arr = self._dev_idx_arr.get(did)
            if idx_arr is None or len(idx_arr) == 0:
                rows.append([0.0] * 14 + [self._default_fix_time])
                continue

            if use_strict_ts:
                cut = int(np.searchsorted(self._dev_created_arr[did], query_ts, side="left"))
                cutoff_pos = None
            elif bug_idx is not None:
                cut = int(np.searchsorted(idx_arr, bug_idx, side="left"))
                cutoff_pos = bug_idx
            else:
                cut = len(idx_arr)
                cutoff_pos = len(self._train_bugs)

            valid = idx_arr[:cut]
            exp = float(cut)

            if cut > 0:
                dev_sims = sims[valid]
                sim_max = float(dev_sims.max())
                sim_mean = float(dev_sims.mean())
                if len(dev_sims) <= 5:
                    sim_top5_mean = sim_mean
                else:
                    sim_top5_mean = float(np.partition(dev_sims, -5)[-5:].mean())

                created_valid = self._dev_created_arr[did][:cut]
                if query_ts < float("inf"):
                    c30 = cut - int(np.searchsorted(created_valid, query_ts - 30.0 * 86400.0, side="left"))
                    c90 = cut - int(np.searchsorted(created_valid, query_ts - 90.0 * 86400.0, side="left"))
                    recency_days = max(0.0, (query_ts - float(created_valid[-1])) / 86400.0)
                else:
                    c30 = exp
                    c90 = exp
                    recency_days = 0.0
            else:
                sim_max = 0.0
                sim_mean = 0.0
                sim_top5_mean = 0.0
                c30 = 0.0
                c90 = 0.0
                recency_days = 3650.0

            if use_strict_ts:
                comp_ts_arr = self._dev_comp_ts_arr[did].get(bug.module)
                comp_cnt = float(np.searchsorted(comp_ts_arr, query_ts, side="left")) if comp_ts_arr is not None else 0.0
                prod_ts_arr = self._dev_prod_ts_arr[did].get(getattr(bug, "product", ""))
                prod_cnt = float(np.searchsorted(prod_ts_arr, query_ts, side="left")) if prod_ts_arr is not None else 0.0
            else:
                comp_arr = self._dev_comp_idx_arr[did].get(bug.module)
                comp_cnt = float(np.searchsorted(comp_arr, cutoff_pos, side="left")) if comp_arr is not None else 0.0
                prod_arr = self._dev_prod_idx_arr[did].get(getattr(bug, "product", ""))
                prod_cnt = float(np.searchsorted(prod_arr, cutoff_pos, side="left")) if prod_arr is not None else 0.0
            comp_match = 1.0 if comp_cnt > 0 else 0.0
            comp_ratio = comp_cnt / max(exp, 1.0)
            prod_match = 1.0 if prod_cnt > 0 else 0.0

            c_closed = int(np.searchsorted(self._dev_closed_ts_sorted[did], query_ts, side="left"))
            mean_ft = float(self._dev_closed_ft_cumsum[did][c_closed] / c_closed) if c_closed > 0 else self._default_fix_time

            rows.append([
                sim_max,
                sim_mean,
                sim_top5_mean,
                float(topk_freq.get(did, 0)),
                float(topk_sim_sum.get(did, 0.0)),
                comp_match,
                comp_cnt,
                comp_ratio,
                prod_match,
                prod_cnt,
                exp,
                float(c30),
                float(c90),
                recency_days,
                mean_ft,
            ])

        return np.array(rows, dtype=float)

    def train(self, model_path: str | Path | None = None) -> None:
        """Build training data via TF-IDF Stage-1 retrieval and train LambdaMART (XGBRanker)."""
        if model_path is not None and Path(model_path).exists():
            self.model = xgb.XGBRanker(**LTRTrainer.DEFAULT_PARAMS)
            self.model.load_model(str(model_path))
            return

        all_X = []
        all_y = []
        groups = []

        # Batch cosine similarity in chunks to keep memory bounded on Core
        n_train = len(self._train_bugs)
        batch_size = 512
        for start in range(0, n_train, batch_size):
            end = min(n_train, start + batch_size)
            sims_batch = (self._train_tfidf[start:end] @ self._train_tfidf.T).toarray().astype(np.float32)
            for offset, bug_idx in enumerate(range(start, end)):
                bug = self._train_bugs[bug_idx]
                actual = self._resolutions.get(bug.id)
                if actual is None:
                    continue
                sims = sims_batch[offset]
                if self._has_timestamps and getattr(bug, "created_at", 0.0) > 0.0:
                    sims[self._train_created_arr >= bug.created_at] = -1.0
                    sims[bug_idx] = -1.0
                else:
                    sims[bug_idx:] = -1.0
                if len(sims) <= self.k:
                    top_k_idx = np.argsort(sims)[::-1]
                else:
                    part = np.argpartition(sims, -self.k)[-self.k:]
                    top_k_idx = part[np.argsort(sims[part])[::-1]]

                cand_ids = []
                seen = set()
                for idx in top_k_idx:
                    if sims[idx] < 0:
                        continue
                    did = self._resolutions.get(self._train_bugs[idx].id)
                    if did is not None and did not in seen:
                        seen.add(did)
                        cand_ids.append(did)

                if actual not in seen or not cand_ids:
                    continue

                X_bug = self._extract_features_for_bug(bug, bug_idx, sims, top_k_idx, cand_ids)
                y_bug = [1.0 if did == actual else 0.0 for did in cand_ids]
                all_X.append(X_bug)
                all_y.extend(y_bug)
                groups.append(len(cand_ids))

        X = np.vstack(all_X)
        y = np.array(all_y, dtype=float)
        self.model = xgb.XGBRanker(**LTRTrainer.DEFAULT_PARAMS)
        self.model.fit(X, y, group=groups, verbose=False)

        if model_path is not None:
            Path(model_path).parent.mkdir(parents=True, exist_ok=True)
            self.model.save_model(str(model_path))

    def rank_test_bugs(self, test_bugs: list, cand_pools: list[list[int]] | None = None) -> list[list[int]]:
        """Rank candidate developers for each test bug using either TF-IDF pool or provided `cand_pools`."""
        if self.model is None:
            raise RuntimeError("AlkhaziLTRBaseline model not trained/loaded.")

        X_test_tfidf = self.tfidf.transform([b.description for b in test_bugs])
        sims_all = cosine_similarity(X_test_tfidf, self._train_tfidf)

        rankings: list[list[int]] = []
        for i, bug in enumerate(test_bugs):
            sims = sims_all[i]
            if self._has_timestamps and getattr(bug, "created_at", 0.0) > 0.0:
                sims = sims.copy()
                sims[self._train_created_arr >= bug.created_at] = -1.0
            top_k_idx = sims.argsort()[-self.k:][::-1]

            if cand_pools is not None:
                cands = cand_pools[i]
            else:
                cands = []
                seen = set()
                for idx in top_k_idx:
                    if sims[idx] < 0:
                        continue
                    did = self._resolutions.get(self._train_bugs[idx].id)
                    if did is not None and did not in seen:
                        seen.add(did)
                        cands.append(did)
                if not cands:
                    cands = list(self._dev_ids)

            X_bug = self._extract_features_for_bug(bug, None, sims, top_k_idx, cands)
            scores = self.model.predict(X_bug)
            order = scores.argsort()[::-1]
            rankings.append([cands[j] for j in order])

        return rankings
