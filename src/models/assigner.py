"""
src/models/assigner.py

The core Bug-to-Developer Assignment algorithm.

Pipeline (7 steps):
  1. Feature Extraction     — Hybrid embeddings: dense (SentenceTransformers) + sparse (TF-IDF).
  2. Similarity Search      — Hybrid KNN cosine similarity against all historical bugs (K=20).
  3. Candidate Extraction   — Identify developers who fixed the top-K similar bugs.
  4. KNN Affinity           — Per-developer topical expertise score: mean cosine similarity
                              between the new bug and every prior bug that developer has fixed.
  5. Attribute Matrix       — Build a matrix of 6 performance metrics per candidate.
  6. Semantic Prototype Weighting — Unique per-bug weights computed by measuring cosine
                              similarity of the bug description to 6 prototype sentences,
                              one per attribute dimension. No hardcoded keyword lists.
  7. WSM / LTR Ranking      — Rank candidates via Weighted Sum Model (with Component Match
                              Bonus) or trained Pairwise XGBRanker.

Accuracy Improvements (v4 — Semantic Prototype Weighting)
----------------------------------------------------------
Step 7 now uses the same SentenceTransformer model to drive weight computation.
Six prototype sentences define the "ideal bug" for each attribute dimension.
The bug's embedding is compared to each prototype via cosine similarity, and the
normalised similarity scores become the weight vector.

Advantages over keyword heuristics:
  • No hardcoded keyword lists to maintain.
  • Understands synonyms: "segfault" → urgency, even without "crash" in the text.
  • The weight tuning interface is plain English: rewrite a prototype sentence to
    change how that attribute is weighted.
  • Severity is still blended in as a multiplicative signal on the relevant prototypes.
"""

from __future__ import annotations

import hashlib
import os
import logging
import pickle
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os

from src.models.bug import Bug
from src.models.developer import Developer
from src.evaluation.temporal_eligibility import TemporalEligibilityContext

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Named constants — tune these rather than searching for magic numbers
# ---------------------------------------------------------------------------

# Score gap threshold (fallback disabled; LTR ranks candidates directly)
LTR_CONFIDENCE_MIN: float = 0.0

# Additive floor applied to every prototype weight before normalisation,
# ensuring no attribute dimension can ever collapse to zero weight
PROTOTYPE_WEIGHT_FLOOR: float = 0.05

# Number of nearest-neighbour historical bugs retrieved per query
DEFAULT_KNN_K: int = 20


# ---------------------------------------------------------------------------
# Semantic Prototype Sentences  (one per attribute column)
# ---------------------------------------------------------------------------
# To tune how an attribute is weighted, simply rewrite its prototype sentence
# in plain English. No code formulas need to change.
#
# Column order: [Experience, Fix Time, Success Rate, Workload, Domain Skill, KNN Affinity]

PROTOTYPE_SENTENCES = [
    # 0 — Experience
    (
        "This bug requires a senior engineer with deep historical knowledge of the codebase. "
        "It involves legacy systems, architectural decisions, or complex subsystems that only "
        "an experienced developer who has worked on this project for a long time can understand. "
        "Requires principal-level expertise, code ownership, and long-term project familiarity."
    ),
    # 1 — Fix Time  (high similarity → speed matters → lower fix time preferred)
    (
        "This is an emergency requiring an immediate hotfix. The system is down in production, "
        "customers are impacted, and the fix must be deployed as fast as possible. "
        "Speed is the top priority. Urgent outage, critical regression, blocker, showstopper, "
        "rapid turnaround needed, P0 or P1 severity, cannot wait."
    ),
    # 2 — Success Rate
    (
        "This is a high-stakes bug in mission-critical code with zero tolerance for errors. "
        "The fix must be correct the first time — a wrong fix could cause data loss or a "
        "security breach. Needs a developer with a strong track record of successful, "
        "reliable, and thoroughly tested resolutions. Quality over speed."
    ),
    # 3 — Workload  (high similarity → anyone free can handle it)
    (
        "This is a trivial, low-priority, non-blocking bug that any available developer can "
        "handle. It is a simple cosmetic fix, minor wording change, or a one-line tweak. "
        "Assign to whoever has the most free capacity. No special skill needed."
    ),
    # 4 — Domain Skill
    (
        "This bug is isolated to a very specific feature module or technical domain. "
        "It requires specialised knowledge of that particular component, API, or subsystem. "
        "Only a developer who is an expert in this specific area of the codebase can "
        "diagnose and resolve it efficiently."
    ),
    # 5 — KNN Affinity
    (
        "This bug closely resembles previously reported issues and follows a well-known "
        "pattern seen in past bug reports. Assign to the developer who has historically "
        "resolved the most similar bugs, as they already understand the root cause pattern "
        "and will have the relevant context from past fixes."
    ),
]

# Column indices in the 6-column attribute matrix
# [Experience, Fix Time, Success Rate, Workload, Domain Skill, KNN Affinity]
BENEFIT_COLS = {0, 2, 4, 5}   # Experience, Success Rate, Domain Skill, KNN Affinity
COST_COLS    = {1, 3}          # Fix Time, Workload

PROTOTYPE_NAMES = [
    "experience", "fix_time", "success_rate", "workload", "domain_skill", "knn_affinity"
]


# ---------------------------------------------------------------------------
# BugAssigner
# ---------------------------------------------------------------------------

PINNED_SENTENCE_TRANSFORMER_REVISIONS: dict[str, str] = {
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
}


def load_offline_sentence_transformer(
    model_name: str = "all-MiniLM-L6-v2",
    revision: str | None = None,
) -> SentenceTransformer:
    """
    Load a SentenceTransformer strictly from the local HuggingFace cache at the
    pinned commit revision with zero network access (compatible with
    sentence-transformers 2.7.x and 3.x+).
    """
    from pathlib import Path
    from huggingface_hub import snapshot_download

    local_path = Path(model_name)
    if local_path.is_dir():
        return SentenceTransformer(str(local_path))

    repo_id = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
    resolved_revision = (
        revision if revision is not None else PINNED_SENTENCE_TRANSFORMER_REVISIONS.get(repo_id)
    )
    try:
        snapshot_dir = snapshot_download(
            repo_id=repo_id,
            revision=resolved_revision,
            local_files_only=True,
        )
    except Exception as exc:
        rev_flag = f" --revision {resolved_revision}" if resolved_revision else ""
        raise FileNotFoundError(
            f"Pretrained SentenceTransformer weights for '{repo_id}' (revision={resolved_revision!r}) "
            f"were not found in the local HuggingFace cache (local_files_only=True). "
            f"Pre-populate the cache before running offline experiments, e.g.:\n"
            f"  huggingface-cli download {repo_id}{rev_flag}"
        ) from exc
    return SentenceTransformer(snapshot_dir)


class BugAssigner:
    """
    Trains on historical bug-resolution data and assigns new bugs to developers.

    Usage
    -----
    assigner = BugAssigner()
    assigner.fit(historical_bugs, developers, resolutions)
    best_dev, rankings, weights, signals = assigner.assign(new_bug, k=20)
    """

    def __init__(
        self,
        alpha: float = 0.5,
        model_name: str = "all-MiniLM-L6-v2",
        revision: str | None = None,
    ):
        self.alpha: float = float(alpha)
        self.model_name: str = model_name
        repo_id = model_name if "/" in model_name else f"sentence-transformers/{model_name}"
        self.model_revision: str | None = (
            revision if revision is not None else PINNED_SENTENCE_TRANSFORMER_REVISIONS.get(repo_id)
        )
        # Strict offline loading via pinned local HuggingFace snapshot (zero network fallback)
        self._dense_model = load_offline_sentence_transformer(
            self.model_name, revision=self.model_revision
        )
        self._sparse_model = TfidfVectorizer(
            stop_words="english",
            max_df=0.8,
            min_df=1,
            ngram_range=(1, 2)
        )
        self._historical_bugs: list[Bug] = []
        self._historical_dense = None            # dense numpy array
        self._historical_sparse = None           # sparse CSR matrix
        self._developers: list[Developer] = []
        self._active_developers: list[Developer] = []
        self._resolutions: dict = {}             # bug_id -> developer_id

        # Per-developer lookup tables built at fit() time
        self._dev_bug_indices: dict[int, list[int]] = {}  # dev_id -> [hist indices]
        self._dev_components: dict[int, set[str]]   = {}  # dev_id -> {module, ...}
        self._bug_id_to_idx: dict[int | str, int]   = {}  # bug_id -> hist index

        # Centralized strict C-1 temporal eligibility context (when timestamps exist)
        self._temporal_ctx: TemporalEligibilityContext | None = None
        self._active_dev_id_set: set[int] = set()

        # Vectorized temporal index arrays (retained for untimestamped fallback only)
        self._has_timestamps: bool = False
        self._default_fix_time: float = 24.0
        self._hist_created_arr: np.ndarray = np.empty(0, dtype=np.float64)
        self._dev_idx_arr: dict[int, np.ndarray] = {}
        self._dev_created_arr: dict[int, np.ndarray] = {}
        self._dev_closed_ts_sorted: dict[int, np.ndarray] = {}
        self._dev_closed_ft_cumsum: dict[int, np.ndarray] = {}
        self._dev_comp_first_idx: dict[int, dict[str, int]] = {}
        self._dev_first_comp_idx_sorted: dict[int, np.ndarray] = {}
        self._dev_comp_first_ts: dict[int, dict[str, float]] = {}
        self._dev_first_comp_ts_sorted: dict[int, np.ndarray] = {}

        # Pre-encode the 6 prototype sentences once at init time.
        # Shape: (6, embedding_dim) — reused for every assign() call.
        self._prototype_vectors = self._dense_model.encode(
            PROTOTYPE_SENTENCES, show_progress_bar=False
        )
        
        # LTR specific state
        self._ltr_model = None       # XGBRanker, loaded if available
        self._use_ltr: bool = False  # A/B switch: False = WSM, True = LTR

    def load_ltr_model(self, path: str) -> None:
        """Load a pre-trained XGBRanker model. Must be called after fit()."""
        import xgboost as xgb
        self._ltr_model = xgb.XGBRanker()
        self._ltr_model.load_model(path)
        self._use_ltr = True
        logger.info("LTR model loaded from %s", path)
        print(f"[LTR] Model loaded from {path}")

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def fit(
        self,
        historical_bugs: list[Bug],
        developers: list[Developer],
        resolutions: dict,
        n_context: int = 0,
        temporal_context: TemporalEligibilityContext | None = None,
    ) -> None:
        """
        Fit the TF-IDF model and build per-developer lookup tables.

        Parameters
        ----------
        historical_bugs  : All Bug objects (NLP context + project bugs) for the vectoriser.
        developers       : Candidate Developer objects (project-specific pool).
        resolutions      : dict mapping bug.id -> developer.id (who fixed what).
        n_context        : Number of leading bugs in historical_bugs that are offline
                           NLP context (Eclipse + Bugzilla).
        temporal_context : Optional centralized TemporalEligibilityContext enforcing strict
                           as-of-query completion-time and developer-identity isolation (C-1).
                           When omitted on timestamped datasets, automatically defaults to
                           fail-closed conservative completion-time isolation
                           (`created_at < query_ts AND closed_at < query_ts`).
        """
        self._historical_bugs = historical_bugs
        self._developers      = developers
        self._resolutions     = resolutions

        # Build per-developer bug-index and component maps.
        self._dev_bug_indices = {}
        self._dev_components  = {}
        self._bug_id_to_idx   = {}
        for idx, bug in enumerate(historical_bugs):
            self._bug_id_to_idx[bug.id] = idx
            dev_id = resolutions.get(bug.id)
            if dev_id is None:
                continue
            if dev_id not in self._dev_bug_indices:
                self._dev_bug_indices[dev_id] = []
                self._dev_components[dev_id]  = set()
            self._dev_bug_indices[dev_id].append(idx)
            if bug.module:
                self._dev_components[dev_id].add(bug.module)

        self._has_timestamps = any(getattr(b, "created_at", 0.0) > 0.0 for b in historical_bugs)
        self._hist_created_arr = np.array(
            [getattr(b, "created_at", 0.0) for b in historical_bugs],
            dtype=np.float64,
        )

        # Attach or build centralized strict temporal eligibility context (C-1)
        if temporal_context is not None:
            if temporal_context.n_bugs != len(historical_bugs):
                raise ValueError(
                    f"TemporalEligibilityContext length ({temporal_context.n_bugs}) "
                    f"does not match historical_bugs ({len(historical_bugs)})."
                )
            self._temporal_ctx = temporal_context
            self._has_timestamps = True
            self._default_fix_time = temporal_context.default_fix_time_hours
        elif self._has_timestamps:
            id_to_name = {d.id: d.name for d in developers}
            self._temporal_ctx = TemporalEligibilityContext.from_conservative_closure_proxy(
                "inline", historical_bugs, resolutions, id_to_name
            )
            self._default_fix_time = self._temporal_ctx.default_fix_time_hours
        else:
            self._temporal_ctx = None
            self._default_fix_time = 24.0

        # Untimestamped index lookup fallback
        self._dev_idx_arr = {
            dev_id: np.array(indices, dtype=np.int32)
            for dev_id, indices in self._dev_bug_indices.items()
        }
        self._dev_created_arr = {
            dev_id: np.zeros(len(indices), dtype=np.float64)
            for dev_id, indices in self._dev_bug_indices.items()
        }
        self._dev_closed_ts_sorted = {}
        self._dev_closed_ft_cumsum = {}
        self._dev_comp_first_idx = {}
        self._dev_first_comp_idx_sorted = {}
        self._dev_comp_first_ts = {}
        self._dev_first_comp_ts_sorted = {}

        if self._dev_bug_indices:
            self._active_developers = sorted(
                [d for d in developers if d.id in self._dev_bug_indices],
                key=lambda d: d.id,
            )
        else:
            self._active_developers = sorted(list(developers), key=lambda d: d.id)
        self._active_dev_id_set = {d.id for d in self._active_developers}

        texts = [b.description for b in self._historical_bugs]

        # ------------------------------------------------------------------
        # Split-cache strategy
        # ------------------------------------------------------------------
        # Offline context bugs (Eclipse + Bugzilla) are stable across runs —
        # cache their embeddings keyed on n_context so we never re-encode them.
        # Project bugs (GitHub issues / CSV rows) are tiny and encoded fresh.
        # ------------------------------------------------------------------
        os.makedirs("models", exist_ok=True)

        if n_context > 0 and n_context <= len(texts):
            context_texts = texts[:n_context]
            project_texts = texts[n_context:]

            ctx_cache_path = os.path.join("models", f"embeddings_cache_context_{n_context}.pkl")

            if os.path.exists(ctx_cache_path):
                print(f"[Cache] Loading offline context embeddings from {ctx_cache_path} ...")
                with open(ctx_cache_path, "rb") as f:
                    ctx_data = pickle.load(f)
                ctx_dense  = ctx_data["dense"]
                ctx_sparse_matrix = ctx_data["sparse"]
                # Fit vocabulary on context texts so the vectoriser is initialised
                self._sparse_model.fit(context_texts)
            else:
                print(f"[Cache] No context cache found — encoding {len(context_texts):,} offline bugs ...")
                ctx_dense = self._dense_model.encode(context_texts, show_progress_bar=True)
                print("Dense encoding complete. Fitting TF-IDF on context...")
                ctx_sparse_matrix = self._sparse_model.fit_transform(context_texts)
                with open(ctx_cache_path, "wb") as f:
                    pickle.dump({"dense": ctx_dense, "sparse": ctx_sparse_matrix}, f)
                print(f"[Cache] Saved context embeddings to {ctx_cache_path}")

            # Encode only the project-specific bugs (usually < 200 rows — near instant)
            if project_texts:
                print(f"[Cache] Encoding {len(project_texts)} project bug(s) (no cache needed)...")
                proj_dense  = self._dense_model.encode(project_texts, show_progress_bar=False)
                proj_sparse = self._sparse_model.transform(project_texts)
                import scipy.sparse as sp
                self._historical_dense  = np.vstack([ctx_dense, proj_dense])
                self._historical_sparse = sp.vstack([ctx_sparse_matrix, proj_sparse])
            else:
                self._historical_dense  = ctx_dense
                self._historical_sparse = ctx_sparse_matrix

        else:
            # Content-and-ID hashed cache key prevents stale pre-C2 summary collisions
            content_hash = hashlib.sha256(
                "\n".join(f"{b.id}\t{b.description}" for b in self._historical_bugs).encode("utf-8")
            ).hexdigest()[:12]
            cache_path = os.path.join("models", f"embeddings_cache_v2_{len(texts)}_{content_hash}.pkl")
            if len(texts) >= 100 and os.path.exists(cache_path):
                print(f"[Cache] Loading cached embeddings from {cache_path} ...")
                with open(cache_path, "rb") as f:
                    cache_data = pickle.load(f)
                self._historical_dense  = cache_data["dense"]
                self._historical_sparse = cache_data["sparse"]
                self._sparse_model.fit(texts)
            else:
                print(f"Encoding {len(texts):,} sentences with SentenceTransformer...")
                self._historical_dense  = self._dense_model.encode(texts, show_progress_bar=len(texts) >= 100)
                print("Dense encoding complete. Fitting TF-IDF...")
                self._historical_sparse = self._sparse_model.fit_transform(texts)
                if len(texts) >= 100:
                    try:
                        with open(cache_path, "wb") as f:
                            pickle.dump({"dense": self._historical_dense, "sparse": self._historical_sparse}, f)
                        print(f"[Cache] Saved embeddings to {cache_path}")
                    except OSError as exc:
                        logger.warning("Could not write embedding cache %s: %s", cache_path, exc)

    # ------------------------------------------------------------------
    # Centralized C-1 Temporal Resolution & LTR Utilities
    # ------------------------------------------------------------------

    def _resolve_temporal_state(
        self,
        bug: Bug,
        bug_idx: int | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Resolve centralized as-of-query temporal state strictly `< created_at(bug)`."""
        if self._temporal_ctx is None or not self._has_timestamps:
            return None
        query_ts = float(getattr(bug, "created_at", 0.0))
        if query_ts > 0.0:
            return self._temporal_ctx.resolve_at(query_ts, exclude_idx=bug_idx)
        if bug_idx is not None:
            return self._temporal_ctx.resolve_at(0.0, exclude_idx=bug_idx)
        return self._temporal_ctx.resolve_at(float("inf"), exclude_idx=None)

    def _get_temporal_stats(
        self,
        dev: Developer,
        bug: Bug,
        bug_idx: int | None,
        resolved_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, float, float, float, bool]:
        """
        Compute strict completion-time developer stats exclusively from bugs
        resolved and unambiguously assigned to `dev` strictly before `bug.created_at`.
        Returns (valid_indices_arr, experience, fix_time, domain_skill, comp_match).
        """
        if self._temporal_ctx is not None and self._has_timestamps:
            state = resolved_state if resolved_state is not None else self._resolve_temporal_state(bug, bug_idx)
            obs_dev_ids, _eff_elig, ft_valid, ft_hours = state
            query_ts = float(getattr(bug, "created_at", 0.0))
            if query_ts <= 0.0 and bug_idx is None:
                query_ts = float("inf")
            valid_indices, exp, ft, ds, comp_match, _, _, _, _, _ = self._temporal_ctx.get_dev_stats(
                dev.id,
                bug.module,
                getattr(bug, "product", ""),
                query_ts,
                obs_dev_ids,
                ft_valid,
                ft_hours,
            )
            return valid_indices, exp, ft, ds, comp_match

        # Untimestamped synthetic smoke-test fallback
        idx_arr = self._dev_idx_arr.get(dev.id)
        if idx_arr is None or len(idx_arr) == 0:
            return np.empty(0, dtype=np.int32), float(dev.experience), float(dev.fix_time), float(dev.domain_skill), False
        if bug_idx is not None:
            cut = int(np.searchsorted(idx_arr, bug_idx, side="left"))
            valid_indices = idx_arr[:cut]
        else:
            valid_indices = idx_arr
        comp_match = bool(bug.module) and (bug.module in self._dev_components.get(dev.id, set()))
        return valid_indices, float(dev.experience), float(dev.fix_time), float(dev.domain_skill), comp_match

    def _get_recency_features(
        self,
        dev_id: int,
        bug: Bug,
        bug_idx: int | None,
        resolved_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[float, float, float]:
        """
        Compute strict completion-time developer recency and recent-window activity
        features matching AlkhaziLTRBaseline:
        (recent_activity_30d, recent_activity_90d, recency_days).
        """
        if self._temporal_ctx is not None and self._has_timestamps:
            state = resolved_state if resolved_state is not None else self._resolve_temporal_state(bug, bug_idx)
            obs_dev_ids, _eff_elig, ft_valid, ft_hours = state
            query_ts = float(getattr(bug, "created_at", 0.0))
            if query_ts <= 0.0 and bug_idx is None:
                query_ts = float("inf")
            _, _, _, _, _, _, _, c30, c90, recency_days = self._temporal_ctx.get_dev_stats(
                dev_id,
                bug.module,
                getattr(bug, "product", ""),
                query_ts,
                obs_dev_ids,
                ft_valid,
                ft_hours,
            )
            return float(c30), float(c90), float(recency_days)

        idx_arr = self._dev_idx_arr.get(dev_id)
        if idx_arr is None or len(idx_arr) == 0:
            return 0.0, 0.0, 3650.0
        cut = int(np.searchsorted(idx_arr, bug_idx, side="left")) if bug_idx is not None else len(idx_arr)
        if cut <= 0:
            return 0.0, 0.0, 3650.0
        return float(cut), float(cut), 0.0

    def _build_candidate_features_from_retrieval(
        self,
        bug: Bug,
        bug_idx: int | None,
        new_dense: np.ndarray,
        similarities: np.ndarray,
        available: list[Developer],
        include_recency: bool = False,
        resolved_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> tuple[list[tuple[Developer, list[float]]], np.ndarray]:
        """Build 19-dim (or 22-dim with recency) LTR feature vectors from precomputed retrieval state."""
        raw_sims = cosine_similarity(new_dense, self._prototype_vectors)[0]
        prototype_scores = list((raw_sims + 1.0) / 2.0)

        state = resolved_state if resolved_state is not None else self._resolve_temporal_state(bug, bug_idx)

        result = []
        for dev in available:
            valid_indices, exp, ft, ds, comp_match = self._get_temporal_stats(
                dev, bug, bug_idx, resolved_state=state
            )
            if len(valid_indices) > 0:
                sims_dev = similarities[valid_indices]
                knn_aff = float(sims_dev.mean())
                sim_max = float(sims_dev.max())
            else:
                knn_aff = 0.0
                sim_max = 0.0

            features = [
                # Category A: Developer attributes (6)
                exp,
                ft,
                dev.success_rate,
                dev.workload,
                ds,
                knn_aff,

                # Category B: Bug-Developer interaction (4)
                1.0 if comp_match else 0.0,
                float(len(valid_indices)),
                sim_max,
                knn_aff,

                # Category C: Bug context (3)
                1.0 if bug.severity == "critical" else 0.0,
                1.0 if bug.severity == "normal" else 0.0,
                1.0 if bug.severity == "minor" else 0.0,

                # Category D: Prototype scores (6)
                *prototype_scores,
            ]
            if include_recency:
                features.extend(self._get_recency_features(dev.id, bug, bug_idx, resolved_state=state))
            result.append((dev, features))

        return result, raw_sims

    def _get_candidate_features_with_embedding(
        self,
        bug: Bug,
        k: int = 20,
        alpha: float | None = None,
    ) -> tuple[list | None, np.ndarray | None]:
        """Run retrieval and return (candidate_features, new_dense_embedding)."""
        if self._historical_dense is None:
            raise RuntimeError("BugAssigner not trained. Call fit() first.")

        w_dense = self.alpha if alpha is None else float(alpha)
        w_sparse = 1.0 - w_dense

        bug_idx = self._bug_id_to_idx.get(bug.id)
        if bug_idx is not None:
            new_dense = self._historical_dense[bug_idx:bug_idx+1]
            new_sparse = self._historical_sparse[bug_idx]
        else:
            new_dense = self._dense_model.encode([bug.description], show_progress_bar=False)
            new_sparse = self._sparse_model.transform([bug.description])

        sim_dense = cosine_similarity(new_dense, self._historical_dense)[0]
        sim_sparse = cosine_similarity(new_sparse, self._historical_sparse)[0]
        similarities = (sim_dense * w_dense) + (sim_sparse * w_sparse)

        resolved_state = self._resolve_temporal_state(bug, bug_idx)
        if resolved_state is not None:
            obs_dev_ids, eff_elig, _, _ = resolved_state
            similarities = similarities.copy()
            similarities[~eff_elig] = -1.0
            if bug_idx is not None:
                similarities[bug_idx] = -1.0
        elif bug_idx is not None:
            obs_dev_ids = None
            similarities = similarities.copy()
            similarities[bug_idx:] = -1.0  # Fallback when timestamps are unavailable
        else:
            obs_dev_ids = None

        top_k_indices = similarities.argsort()[-k:][::-1]

        candidate_ids = set()
        for idx in top_k_indices:
            if similarities[idx] < 0:
                continue
            if obs_dev_ids is not None:
                did = int(obs_dev_ids[idx])
                if did > 0:
                    candidate_ids.add(did)
            else:
                b = self._historical_bugs[idx]
                if b.id in self._resolutions:
                    candidate_ids.add(self._resolutions[b.id])

        available = [d for d in self._active_developers if d.id in candidate_ids]
        if not available:
            return None, new_dense

        result, _ = self._build_candidate_features_from_retrieval(
            bug, bug_idx, new_dense, similarities, available, resolved_state=resolved_state
        )
        return result, new_dense

    def _get_candidate_features(
        self,
        bug: Bug,
        k: int = 20,
        alpha: float | None = None,
    ) -> list | None:
        """
        Run Steps 1-6 of the pipeline and return raw feature vectors
        per candidate developer. Used by LTR training and inference.
        """
        result, _ = self._get_candidate_features_with_embedding(bug, k=k, alpha=alpha)
        return result
        
    def _assign_ltr(self, bug, bug_idx, new_dense, available, similarities, resolved_state=None):
        """Score candidates using the trained LTR model without redundant encoding."""
        candidate_data, raw_sims = self._build_candidate_features_from_retrieval(
            bug, bug_idx, new_dense, similarities, available, resolved_state=resolved_state
        )
        if not candidate_data:
            return None, [], None, {}

        devs = [d for d, _ in candidate_data]
        X = np.array([f for _, f in candidate_data], dtype=float)

        # LTR prediction
        scores = self._ltr_model.predict(X)

        # Rank by LTR scores directly (confidence fallback removed based on empirical calibration)
        order = scores.argsort()[::-1]
        ranked = [(devs[i], float(scores[i])) for i in order]

        # Signals for debugging/display from already-computed raw_sims
        raw_scores = (raw_sims + 1.0) / 2.0
        severity_score = {"critical": 1.0, "normal": 0.5, "minor": 0.0}.get(bug.severity, 0.5)
        severity_boost = np.ones(6, dtype=float)
        severity_boost[1] *= 1.0 + 0.5 * severity_score
        severity_boost[2] *= 1.0 + 0.3 * severity_score
        severity_boost[3] *= 1.0 + 0.4 * (1.0 - severity_score)
        floored = raw_scores * severity_boost + PROTOTYPE_WEIGHT_FLOOR
        weights = floored / floored.sum()

        signals = {name: round(float(raw_sims[i]), 4) for i, name in enumerate(PROTOTYPE_NAMES)}
        signals["severity_score"] = round(severity_score, 3)
        signals["weight_vector"] = [round(float(w), 4) for w in weights]
        signals["ranking_method"] = "ltr"
        score_gap = float(scores[order[0]] - scores[order[1]]) if len(order) >= 2 else None
        signals["ltr_score_margin"] = round(score_gap, 4) if score_gap is not None else None

        return ranked[0][0], ranked, weights, signals
        
    def _assign_wsm_fallback(self, bug, available, similarities):
        # We need the matrix to call WSM
        knn_affinity = []
        for d in available:
            indices = self._dev_bug_indices.get(d.id, [])
            if indices:
                knn_affinity.append(float(similarities[indices].mean()))
            else:
                knn_affinity.append(0.0)

        matrix = np.array(
            [
                [d.experience, d.fix_time, d.success_rate, d.workload, d.domain_skill, knn_affinity[i]]
                for i, d in enumerate(available)
            ],
            dtype=float,
        )
        return self._assign_wsm(bug, available, similarities, matrix, 20)

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _assign_wsm(self, new_bug, available, matrix, comp_matches, uniform_wsm: bool = False):
        # Step 7 — Semantic Prototype Weight Computation (or uniform 1/6 control)
        if uniform_wsm:
            weights = np.full(6, 1.0 / 6.0, dtype=float)
            signals = {
                "ranking_method": "wsm_uniform",
                "weight_vector": [round(float(w), 4) for w in weights],
            }
        else:
            weights, signals = self._compute_semantic_weights(new_bug)

        # Step 8a — Min-Max Normalisation + Weighted Sum Model (WSM)
        mins = matrix.min(axis=0)
        maxs = matrix.max(axis=0)
        norm = np.zeros_like(matrix)

        for j in range(matrix.shape[1]):
            rng = maxs[j] - mins[j]
            if rng == 0:
                norm[:, j] = 1.0   # all equal -> full score for everyone
            elif j in BENEFIT_COLS:
                norm[:, j] = (matrix[:, j] - mins[j]) / rng
            else:                  # cost column: invert so lower is better
                norm[:, j] = (maxs[j] - matrix[:, j]) / rng

        scores = norm @ weights

        # Step 8b — Component Match Bonus
        for i in range(len(available)):
            if comp_matches[i]:
                scores[i] *= 1.1

        order  = scores.argsort()[::-1]
        ranked = [(available[i], float(scores[i])) for i in order]

        return ranked[0][0], ranked, weights, signals


    def assign(
        self,
        new_bug: Bug,
        k: int = 20,
        alpha: float | None = None,
        uniform_wsm: bool = False,
    ) -> tuple:
        """
        Assign a new bug to the most suitable developer.
        """
        if self._historical_dense is None or self._historical_sparse is None:
            raise RuntimeError("BugAssigner has not been trained yet. Call fit() first.")

        use_ltr = self._use_ltr and os.environ.get("DISABLE_LTR") != "1"
        w_dense = self.alpha if alpha is None else float(alpha)
        w_sparse = 1.0 - w_dense

        # Step 1 — Feature Extraction (dense semantic + sparse lexical)
        bug_idx = self._bug_id_to_idx.get(new_bug.id)
        if bug_idx is not None:
            new_dense = self._historical_dense[bug_idx:bug_idx+1]
            new_sparse = self._historical_sparse[bug_idx]
        else:
            new_dense = self._dense_model.encode([new_bug.description], show_progress_bar=False)
            new_sparse = self._sparse_model.transform([new_bug.description])

        # Step 2 — Hybrid Similarity Search (strict C-1 completion-time isolation)
        sim_dense = cosine_similarity(new_dense, self._historical_dense)[0]
        sim_sparse = cosine_similarity(new_sparse, self._historical_sparse)[0]
        similarities = (sim_dense * w_dense) + (sim_sparse * w_sparse)

        resolved_state = self._resolve_temporal_state(new_bug, bug_idx)
        if resolved_state is not None:
            obs_dev_ids, eff_elig, _, _ = resolved_state
            similarities = similarities.copy()
            similarities[~eff_elig] = -1.0
            if bug_idx is not None:
                similarities[bug_idx] = -1.0
        elif bug_idx is not None:
            obs_dev_ids = None
            similarities = similarities.copy()
            similarities[bug_idx:] = -1.0  # Fallback when timestamps are unavailable
        else:
            obs_dev_ids = None

        top_k_indices = similarities.argsort()[-k:][::-1]

        # Step 3 — Candidate Extraction from the top-K strictly eligible similar bugs
        candidate_ids: set[int] = set()
        for idx in top_k_indices:
            if similarities[idx] < 0:
                continue
            if obs_dev_ids is not None:
                did = int(obs_dev_ids[idx])
                if did > 0:
                    candidate_ids.add(did)
            else:
                bug = self._historical_bugs[idx]
                if bug.id in self._resolutions:
                    candidate_ids.add(self._resolutions[bug.id])

        available = [d for d in self._active_developers if d.id in candidate_ids]
        if not available:
            available = list(self._active_developers)

        if not available:
            return None, [], None, {}

        if use_ltr and self._ltr_model is not None:
            return self._assign_ltr(
                new_bug, bug_idx, new_dense, available, similarities, resolved_state=resolved_state
            )

        # ---- WSM PATH (strict C-1 temporal stats) ----
        rows = []
        comp_matches = []
        for d in available:
            valid_indices, exp, ft, ds, comp_match = self._get_temporal_stats(
                d, new_bug, bug_idx, resolved_state=resolved_state
            )
            aff = float(similarities[valid_indices].mean()) if len(valid_indices) > 0 else 0.0
            rows.append([exp, ft, d.success_rate, d.workload, ds, aff])
            comp_matches.append(comp_match)

        matrix = np.array(rows, dtype=float)
        return self._assign_wsm(new_bug, available, matrix, comp_matches, uniform_wsm=uniform_wsm)


    # ------------------------------------------------------------------
    # Semantic Prototype Weighting
    # ------------------------------------------------------------------

    def _compute_semantic_weights(self, bug: Bug) -> tuple:
        """
        Compute a unique 6-element weight vector by measuring cosine similarity
        between the bug description and each of the 6 prototype sentences.

        The prototype sentences act as "ideal bug descriptions" for each attribute.
        A bug that is semantically close to the Fix Time prototype (urgent, fast, P0)
        will receive a high weight on the Fix Time attribute — no keyword lists needed.

        Severity acts as a multiplicative booster on the most relevant prototypes:
          critical  → boosts Fix Time (1) and Success Rate (2)
          minor     → boosts Workload (3)  (assign to whoever is free)

        Returns
        -------
        (weights, signals)
        weights : np.ndarray — 6 elements, normalised to sum exactly to 1.0
        signals : dict       — similarity scores and severity for display / debugging
        """
        # Encode the bug using just the dense model (prototype comparison is semantic)
        text = bug.description + " " + bug.severity
        bug_vec = self._dense_model.encode([text])  # shape (1, dim)

        # Cosine similarity to each of the 6 prototypes → raw scores in [-1, 1]
        # Shift to [0, 1] by applying (score + 1) / 2 so negatives don't cause issues
        raw_sims = cosine_similarity(bug_vec, self._prototype_vectors)[0]  # shape (6,)
        raw_scores = (raw_sims + 1.0) / 2.0   # map [-1,1] -> [0,1]

        # Severity multiplier: amplifies the prototypes most relevant to severity
        severity_score = {"critical": 1.0, "normal": 0.5, "minor": 0.0}.get(bug.severity, 0.5)

        # critical bugs → boost Fix Time (1) and Success Rate (2)
        # minor bugs    → boost Workload (3) so they go to the freest person
        severity_boost = np.ones(6, dtype=float)
        severity_boost[1] *= 1.0 + 0.5 * severity_score          # Fix Time
        severity_boost[2] *= 1.0 + 0.3 * severity_score          # Success Rate
        severity_boost[3] *= 1.0 + 0.4 * (1.0 - severity_score)  # Workload (minor)

        boosted = raw_scores * severity_boost

        # Add a floor so no attribute weight ever collapses to zero
        floored = boosted + PROTOTYPE_WEIGHT_FLOOR

        # Normalise to sum exactly to 1.0
        weights = floored / floored.sum()

        signals = {
            name: round(float(raw_sims[i]), 4)
            for i, name in enumerate(PROTOTYPE_NAMES)
        }
        signals["severity_score"] = round(severity_score, 3)
        signals["weight_vector"] = [round(float(w), 4) for w in weights]

        return weights, signals
