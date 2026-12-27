"""
src/models/ltr_data_builder.py

Builds training data for the Learning-to-Rank model by replaying the
assignment pipeline on historical bugs with known resolutions.

Feature Vector (19 dimensions)
-------------------------------
Category A — Developer static attributes (6):
    experience, fix_time, success_rate, workload, domain_skill, knn_affinity

Category B — Bug-developer interaction (4):
    component_match, num_past_bugs_fixed, cosine_sim_max, cosine_sim_mean

Category C — Bug severity flags (3):
    severity_is_critical, severity_is_normal, severity_is_minor

Category D — Semantic prototype similarity scores (6):
    proto_experience, proto_fix_time, proto_success_rate,
    proto_workload, proto_domain_skill, proto_knn_affinity
"""

from __future__ import annotations

import numpy as np
from src.models.bug import Bug
from src.models.developer import Developer


class LTRDataBuilder:
    """
    Replays the candidate extraction pipeline for each training bug
    and builds (features, labels, groups) suitable for XGBRanker.
    """

    def __init__(self, assigner) -> None:
        """
        Parameters
        ----------
        assigner : BugAssigner (already fit)
            The trained assigner whose pipeline we replay.
        """
        self.assigner = assigner

    def build_training_data(
        self,
        train_bugs: list,
        resolutions: dict,
        k: int = 20,
        alpha: float | None = None,
        return_embeddings: bool = False,
        batch_size: int = 512,
        include_recency: bool = False,
    ) -> tuple:
        """
        Replay the pipeline for each bug and collect feature rows using fast
        batched similarity computation (zero approximation, zero temporal leakage).
        """
        from sklearn.metrics.pairwise import cosine_similarity

        all_features = []
        all_labels = []
        all_embs = []
        groups = []
        skipped = 0

        n_train = len(train_bugs)
        if n_train == 0:
            n_cols = 22 if include_recency else 19
            X = np.empty((0, n_cols), dtype=float)
            y = np.empty(0, dtype=float)
            fnames = self._get_feature_names(include_recency=include_recency)
            if return_embeddings:
                return X, y, groups, fnames, np.empty((0, 384), dtype=float)
            return X, y, groups, fnames

        H_dense = self.assigner._historical_dense.astype(np.float32, copy=False)
        H_dense_norm = H_dense / np.maximum(np.linalg.norm(H_dense, axis=1, keepdims=True), 1e-9)
        H_sparse = self.assigner._historical_sparse
        all_proto_scores = ((cosine_similarity(H_dense, self.assigner._prototype_vectors) + 1.0) / 2.0).astype(np.float64)

        w_dense = self.assigner.alpha if alpha is None else float(alpha)
        w_sparse = 1.0 - w_dense

        dev_by_id = {d.id: d for d in self.assigner._active_developers}
        hist_bugs = self.assigner._historical_bugs
        has_ts = getattr(self.assigner, "_has_timestamps", False)
        temporal_ctx = getattr(self.assigner, "_temporal_ctx", None)

        for start in range(0, n_train, batch_size):
            end = min(n_train, start + batch_size)
            sim_d = H_dense_norm[start:end] @ H_dense_norm.T
            sim_s = (H_sparse[start:end] @ H_sparse.T).toarray().astype(np.float32)
            sims_batch = (sim_d * w_dense) + (sim_s * w_sparse)

            for offset, bug_idx in enumerate(range(start, end)):
                bug = train_bugs[bug_idx]
                actual_dev_id = resolutions.get(bug.id)
                if actual_dev_id is None:
                    skipped += 1
                    continue

                if temporal_ctx is not None and has_ts and not temporal_ctx.is_target_valid(bug_idx):
                    skipped += 1
                    continue

                sims = sims_batch[offset].copy()
                if temporal_ctx is not None and has_ts and getattr(bug, "created_at", 0.0) > 0.0:
                    resolved_state = temporal_ctx.resolve_at(float(bug.created_at), exclude_idx=bug_idx)
                    obs_dev_ids, eff_elig, _, _ = resolved_state
                    sims[~eff_elig] = -1.0
                    sims[bug_idx] = -1.0
                else:
                    resolved_state = None
                    obs_dev_ids = None
                    sims[bug_idx:] = -1.0  # Fallback when timestamps are unavailable

                if len(sims) <= k:
                    top_k_indices = np.argsort(sims)[::-1]
                else:
                    part = np.argpartition(sims, -k)[-k:]
                    top_k_indices = part[np.argsort(sims[part])[::-1]]

                candidate_ids = set()
                for idx in top_k_indices:
                    if sims[idx] < 0:
                        continue
                    if obs_dev_ids is not None:
                        did = int(obs_dev_ids[idx])
                        if did > 0:
                            candidate_ids.add(did)
                    else:
                        b = hist_bugs[idx]
                        if b.id in resolutions:
                            candidate_ids.add(resolutions[b.id])

                if actual_dev_id not in candidate_ids or actual_dev_id not in dev_by_id:
                    skipped += 1
                    continue

                available = [dev_by_id[did] for did in sorted(candidate_ids) if did in dev_by_id]
                if not available:
                    skipped += 1
                    continue

                proto_scores = list(all_proto_scores[bug_idx])
                sev_crit = 1.0 if bug.severity == "critical" else 0.0
                sev_norm = 1.0 if bug.severity == "normal" else 0.0
                sev_min = 1.0 if bug.severity == "minor" else 0.0

                bug_features = []
                bug_labels = []
                for dev in available:
                    valid_indices, exp, ft, ds, comp_match = self.assigner._get_temporal_stats(
                        dev, bug, bug_idx, resolved_state=resolved_state
                    )
                    if len(valid_indices) > 0:
                        sims_dev = sims[valid_indices]
                        knn_aff = float(sims_dev.mean())
                        sim_max = float(sims_dev.max())
                    else:
                        knn_aff = 0.0
                        sim_max = 0.0

                    feat = [
                        exp, ft, dev.success_rate, dev.workload, ds, knn_aff,
                        1.0 if comp_match else 0.0, float(len(valid_indices)), sim_max, knn_aff,
                        sev_crit, sev_norm, sev_min,
                        *proto_scores,
                    ]
                    if include_recency:
                        feat.extend(
                            self.assigner._get_recency_features(
                                dev.id, bug, bug_idx, resolved_state=resolved_state
                            )
                        )
                    bug_features.append(feat)
                    bug_labels.append(1.0 if dev.id == actual_dev_id else 0.0)

                all_features.extend(bug_features)
                all_labels.extend(bug_labels)
                groups.append(len(bug_features))
                if return_embeddings:
                    emb_1d = H_dense[bug_idx]
                    all_embs.extend([emb_1d] * len(bug_features))

        print(f"[LTR Data] Built {len(all_features)} rows from "
              f"{len(groups)} bugs (skipped {skipped})", flush=True)

        X = np.array(all_features, dtype=float)
        y = np.array(all_labels, dtype=float)
        feature_names = self._get_feature_names(include_recency=include_recency)

        if return_embeddings:
            return X, y, groups, feature_names, np.array(all_embs, dtype=float)
        return X, y, groups, feature_names

    def _get_feature_names(self, include_recency: bool = False) -> list[str]:
        """Return the ordered feature column names matching the 19-dim (or 22-dim) feature vector."""
        names = [
            # Category A: Developer static attributes (6)
            "experience",
            "fix_time",
            "success_rate",
            "workload",
            "domain_skill",
            "knn_affinity",
            # Category B: Bug-developer interaction (4)
            "component_match",
            "num_past_bugs_fixed",
            "cosine_sim_max",
            "cosine_sim_mean",
            # Category C: Bug severity one-hot flags (3)
            "severity_is_critical",
            "severity_is_normal",
            "severity_is_minor",
            # Category D: Semantic prototype similarity scores (6)
            "proto_experience",
            "proto_fix_time",
            "proto_success_rate",
            "proto_workload",
            "proto_domain_skill",
            "proto_knn_affinity",
        ]
        if include_recency:
            names.extend(["recent_activity_30d", "recent_activity_90d", "recency_days"])
        return names
