"""
src/models/alkhazi_ltr.py

Reimplementation of Alkhazi et al. (2020) Prior LTR Baseline:
LambdaMART (XGBRanker) with standard handcrafted bug/developer features
(TF-IDF similarity, component/product match, developer activity/recency/experience)
without Semantic Prototype Weighting (SPW) or dense neural embeddings.

Enforces centralized C-1 strict completion-time temporal isolation via
`TemporalEligibilityContext` across Stage-1 TF-IDF retrieval, candidate developer
attribution, experience, component/product counts, 30d/90d recency, and mean fix time.
"""

from __future__ import annotations

import numpy as np
import xgboost as xgb
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.evaluation.temporal_eligibility import TemporalEligibilityContext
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
        self._temporal_ctx: TemporalEligibilityContext | None = None
        self._current_resolved_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None

        # Untimestamped fallback structures
        self._dev_ids: list[int] = []
        self._dev_idx_arr: dict[int, np.ndarray] = {}
        self._dev_comp_idx_arr: dict[int, dict[str, np.ndarray]] = {}
        self._dev_prod_idx_arr: dict[int, dict[str, np.ndarray]] = {}

    def fit(
        self,
        train_bugs: list,
        resolutions: dict,
        temporal_context: TemporalEligibilityContext | None = None,
        id_to_name: dict[int, str] | None = None,
    ) -> None:
        """Fit TF-IDF and attach centralized strict temporal eligibility context on train_bugs."""
        self._train_bugs = train_bugs
        self._resolutions = resolutions
        self._bug_id_to_idx = {b.id: idx for idx, b in enumerate(train_bugs)}
        self._train_tfidf = self.tfidf.fit_transform([b.description for b in train_bugs])
        self._has_timestamps = any(getattr(b, "created_at", 0.0) > 0.0 for b in train_bugs)
        self._train_created_arr = np.array(
            [float(getattr(b, "created_at", 0.0)) for b in train_bugs],
            dtype=np.float64,
        )

        if temporal_context is not None:
            if temporal_context.n_bugs != len(train_bugs):
                raise ValueError(
                    f"TemporalEligibilityContext length ({temporal_context.n_bugs}) "
                    f"does not match train_bugs ({len(train_bugs)})."
                )
            self._temporal_ctx = temporal_context
            self._has_timestamps = True
            self._default_fix_time = temporal_context.default_fix_time_hours
        elif self._has_timestamps:
            self._temporal_ctx = TemporalEligibilityContext.from_conservative_closure_proxy(
                "inline", train_bugs, resolutions, id_to_name
            )
            self._default_fix_time = self._temporal_ctx.default_fix_time_hours
        else:
            self._temporal_ctx = None
            self._default_fix_time = 24.0

        dev_indices: dict[int, list[int]] = {}
        for idx, b in enumerate(train_bugs):
            did = resolutions.get(b.id)
            if did is not None:
                dev_indices.setdefault(did, []).append(idx)

        self._dev_ids = sorted(dev_indices.keys())
        self._dev_idx_arr = {}
        self._dev_comp_idx_arr = {}
        self._dev_prod_idx_arr = {}

        for did, idxs in dev_indices.items():
            self._dev_idx_arr[did] = np.array(idxs, dtype=np.int32)
            comp_map: dict[str, list[int]] = {}
            prod_map: dict[str, list[int]] = {}
            for i in idxs:
                if train_bugs[i].module:
                    comp_map.setdefault(train_bugs[i].module, []).append(i)
                p = getattr(train_bugs[i], "product", "")
                if p:
                    prod_map.setdefault(p, []).append(i)
            self._dev_comp_idx_arr[did] = {c: np.array(sorted(v), dtype=np.int32) for c, v in comp_map.items()}
            self._dev_prod_idx_arr[did] = {p: np.array(sorted(v), dtype=np.int32) for p, v in prod_map.items()}

    def _resolve_state(
        self,
        bug,
        bug_idx: int | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        if self._temporal_ctx is None or not self._has_timestamps:
            return None
        query_ts = float(getattr(bug, "created_at", 0.0))
        if query_ts > 0.0:
            return self._temporal_ctx.resolve_at(query_ts, exclude_idx=bug_idx)
        if bug_idx is not None:
            return self._temporal_ctx.resolve_at(0.0, exclude_idx=bug_idx)
        return self._temporal_ctx.resolve_at(float("inf"), exclude_idx=None)

    def _extract_features_for_bug(
        self,
        bug,
        bug_idx: int | None,
        sims: np.ndarray,
        top_k_indices: np.ndarray,
        cand_ids: list[int],
    ) -> np.ndarray:
        """Extract 15-dim handcrafted feature matrix for `cand_ids` under strict C-1 isolation."""
        state = self._current_resolved_state
        if state is None and self._temporal_ctx is not None and self._has_timestamps:
            state = self._resolve_state(bug, bug_idx)

        obs_dev_ids = state[0] if state is not None else None
        ft_valid = state[2] if state is not None else None
        ft_hours = state[3] if state is not None else None

        topk_freq: dict[int, int] = {}
        topk_sim_sum: dict[int, float] = {}
        for idx in top_k_indices:
            s_val = float(sims[idx])
            if s_val < 0:
                continue
            if obs_dev_ids is not None:
                did = int(obs_dev_ids[idx])
                if did <= 0:
                    continue
            else:
                did = self._resolutions.get(self._train_bugs[idx].id)
                if did is None:
                    continue
            topk_freq[did] = topk_freq.get(did, 0) + 1
            topk_sim_sum[did] = topk_sim_sum.get(did, 0.0) + s_val

        query_ts = float(getattr(bug, "created_at", 0.0))
        if state is not None and query_ts <= 0.0 and bug_idx is None:
            query_ts = float("inf")

        rows = []
        if state is not None and self._temporal_ctx is not None:
            q_comp = getattr(bug, "module", "")
            q_prod = getattr(bug, "product", "")
            for did in cand_ids:
                valid, exp, mean_ft, _, comp_m, comp_cnt, prod_cnt, c30, c90, recency_days = (
                    self._temporal_ctx.get_dev_stats(
                        did, q_comp, q_prod, query_ts, obs_dev_ids, ft_valid, ft_hours
                    )
                )
                if len(valid) > 0:
                    dev_sims = sims[valid]
                    sim_max = float(dev_sims.max())
                    sim_mean = float(dev_sims.mean())
                    if len(dev_sims) <= 5:
                        sim_top5_mean = sim_mean
                    else:
                        sim_top5_mean = float(np.partition(dev_sims, -5)[-5:].mean())
                else:
                    sim_max = 0.0
                    sim_mean = 0.0
                    sim_top5_mean = 0.0

                comp_match = 1.0 if comp_m else 0.0
                comp_ratio = (comp_cnt / exp) if exp > 0.0 else 0.0
                prod_match = 1.0 if prod_cnt > 0.0 else 0.0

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
                    float(recency_days),
                    float(mean_ft),
                ])
            return np.array(rows, dtype=float)

        # Untimestamped synthetic fallback
        cutoff_pos = bug_idx if bug_idx is not None else len(self._train_bugs)
        for did in cand_ids:
            idx_arr = self._dev_idx_arr.get(did)
            if idx_arr is None or len(idx_arr) == 0:
                rows.append([0.0] * 14 + [self._default_fix_time])
                continue
            cut = int(np.searchsorted(idx_arr, cutoff_pos, side="left")) if bug_idx is not None else len(idx_arr)
            valid = idx_arr[:cut]
            exp = float(cut)
            if cut > 0:
                dev_sims = sims[valid]
                sim_max = float(dev_sims.max())
                sim_mean = float(dev_sims.mean())
                sim_top5_mean = sim_mean if len(dev_sims) <= 5 else float(np.partition(dev_sims, -5)[-5:].mean())
                c30 = exp
                c90 = exp
                recency_days = 0.0
            else:
                sim_max = sim_mean = sim_top5_mean = 0.0
                c30 = c90 = 0.0
                recency_days = 3650.0
            comp_arr = self._dev_comp_idx_arr[did].get(bug.module)
            comp_cnt = float(np.searchsorted(comp_arr, cutoff_pos, side="left")) if comp_arr is not None else 0.0
            prod_arr = self._dev_prod_idx_arr[did].get(getattr(bug, "product", ""))
            prod_cnt = float(np.searchsorted(prod_arr, cutoff_pos, side="left")) if prod_arr is not None else 0.0
            rows.append([
                sim_max, sim_mean, sim_top5_mean,
                float(topk_freq.get(did, 0)), float(topk_sim_sum.get(did, 0.0)),
                1.0 if comp_cnt > 0 else 0.0, comp_cnt, comp_cnt / max(exp, 1.0),
                1.0 if prod_cnt > 0 else 0.0, prod_cnt,
                exp, c30, c90, recency_days, self._default_fix_time,
            ])

        return np.array(rows, dtype=float)

    def train(self, model_path: str | Path | None = None) -> None:
        """Build training data via strict C-1 TF-IDF Stage-1 retrieval and train LambdaMART (XGBRanker)."""
        if model_path is not None and Path(model_path).exists():
            self.model = xgb.XGBRanker(**LTRTrainer.DEFAULT_PARAMS)
            self.model.load_model(str(model_path))
            return

        all_X = []
        all_y = []
        groups = []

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
                if self._temporal_ctx is not None and self._has_timestamps and not self._temporal_ctx.is_target_valid(bug_idx):
                    continue

                sims = sims_batch[offset].copy()
                resolved_state = self._resolve_state(bug, bug_idx)
                if resolved_state is not None:
                    obs_dev_ids, eff_elig, _, _ = resolved_state
                    sims[~eff_elig] = -1.0
                    sims[bug_idx] = -1.0
                else:
                    obs_dev_ids = None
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
                    if obs_dev_ids is not None:
                        did = int(obs_dev_ids[idx])
                        if did <= 0:
                            continue
                    else:
                        did = self._resolutions.get(self._train_bugs[idx].id)
                        if did is None:
                            continue
                    if did not in seen:
                        seen.add(did)
                        cand_ids.append(did)

                if actual not in seen or not cand_ids:
                    continue

                self._current_resolved_state = resolved_state
                try:
                    X_bug = self._extract_features_for_bug(bug, bug_idx, sims, top_k_idx, cand_ids)
                finally:
                    self._current_resolved_state = None
                y_bug = [1.0 if did == actual else 0.0 for did in cand_ids]
                all_X.append(X_bug)
                all_y.extend(y_bug)
                groups.append(len(cand_ids))

        X = np.vstack(all_X) if all_X else np.empty((0, len(ALKHAZI_FEATURE_NAMES)), dtype=float)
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
            sims = sims_all[i].copy()
            resolved_state = self._resolve_state(bug, None)
            if resolved_state is not None:
                obs_dev_ids, eff_elig, _, _ = resolved_state
                sims[~eff_elig] = -1.0
            else:
                obs_dev_ids = None

            top_k_idx = sims.argsort()[-self.k:][::-1]

            if cand_pools is not None:
                cands = cand_pools[i]
            else:
                cands = []
                seen = set()
                for idx in top_k_idx:
                    if sims[idx] < 0:
                        continue
                    if obs_dev_ids is not None:
                        did = int(obs_dev_ids[idx])
                        if did <= 0:
                            continue
                    else:
                        did = self._resolutions.get(self._train_bugs[idx].id)
                        if did is None:
                            continue
                    if did not in seen:
                        seen.add(did)
                        cands.append(did)
                if not cands:
                    cands = list(self._dev_ids)

            self._current_resolved_state = resolved_state
            try:
                X_bug = self._extract_features_for_bug(bug, None, sims, top_k_idx, cands)
            finally:
                self._current_resolved_state = None
            scores = self.model.predict(X_bug)
            order = scores.argsort()[::-1]
            rankings.append([cands[j] for j in order])

        return rankings
