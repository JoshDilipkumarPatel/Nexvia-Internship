from __future__ import annotations

from collections import deque
import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    import numpy as np

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

from pydantic import ValidationError

from recommender.contracts import FeatureStatsContract, RankingPolicyContract
from recommender.ranking_features import hydrate_candidate_features

logger = logging.getLogger(__name__)


class TwoStageRecommender:
    """Loads immutable artifacts once; degrades to a deterministic popularity list."""

    def __init__(self, artifacts: Path):
        self.artifacts = artifacts
        self.item_ids: list[str] = []
        self.item_embeddings: np.ndarray | None = None
        self.item_to_idx: dict[str, int] = {}
        self.known_users: set[str] = set()
        self.seen_items: dict[str, set[str]] = {}
        self.item_categories: dict[str, set[str]] = {}
        self.index = None
        self.user_fn = None
        self.ranker_fn = None
        self.wide_and_deep_fn = None
        self._tf = None
        self.ranking_policy: dict = {"status": "shadow"}
        self.last_shadow_predictions: dict[str, Any] | None = None
        self.ranker_stats: dict = {
            "user_counts": {},
            "item_counts": {},
            "item_last_timestamp": {},
            "reference_timestamp": 0.0,
        }
        self._load()

    def _load(self) -> None:
        try:
            import faiss
            import numpy as np
            import tensorflow as tf

            self._tf = tf
            index_dir = self.artifacts / "index"
            self.index = faiss.read_index(str(index_dir / "items.faiss"))
            self.item_ids = json.loads((index_dir / "item_ids.json").read_text(encoding="utf-8"))
            embeddings_path = index_dir / "item_embeddings.npy"
            if embeddings_path.exists():
                self.item_embeddings = np.load(str(embeddings_path)).astype("float32")
                self.item_to_idx = {item_id: idx for idx, item_id in enumerate(self.item_ids)}
            elif self.index is not None and hasattr(self.index, "reconstruct"):
                try:
                    self.item_embeddings = np.vstack(
                        [self.index.reconstruct(i) for i in range(len(self.item_ids))]
                    ).astype("float32")
                    self.item_to_idx = {item_id: idx for idx, item_id in enumerate(self.item_ids)}
                except Exception:
                    self.item_embeddings = None
                    self.item_to_idx = {}
            else:
                self.item_embeddings = None
                self.item_to_idx = {}
            self.known_users = set(
                json.loads((self.artifacts / "retrieval" / "vocabularies.json").read_text(encoding="utf-8"))["users"]
            )
            seen_path = self.artifacts / "retrieval" / "seen_items.json"
            if seen_path.exists():
                self.seen_items = {
                    user_id: set(item_ids)
                    for user_id, item_ids in json.loads(seen_path.read_text(encoding="utf-8")).items()
                }
            metadata = index_dir / "item_metadata.json"
            if metadata.exists():
                self.item_categories = {
                    str(row["movieId"]): set(row.get("categories", []))
                    for row in json.loads(metadata.read_text(encoding="utf-8"))
                }
            loaded_user = tf.saved_model.load(str(self.artifacts / "retrieval" / "user_tower"))
            self.user_fn = getattr(loaded_user, "serve", None) or loaded_user.signatures["serve"]
            warmup_vec = self.user_fn(tf.constant(["__warmup__"]))["embedding"].numpy().astype("float32")
            if self.index.ntotal > 0:
                _ = self.index.search(warmup_vec, min(200, self.index.ntotal))

            ranker_dir = self.artifacts / "ranker" / "dcn_ranker"
            if ranker_dir.exists():
                loaded_ranker = tf.saved_model.load(str(ranker_dir))
                self.ranker_fn = getattr(loaded_ranker, "serve", None) or loaded_ranker.signatures["serve"]
                for batch in (2, 100, 200):
                    _ = self.ranker_fn(tf.constant(np.zeros((batch, 4), dtype="float32")))["click_probability"].numpy()
                stats_path = self.artifacts / "ranker" / "feature_stats.json"
                if stats_path.exists():
                    loaded_stats = FeatureStatsContract.model_validate(
                        json.loads(stats_path.read_text(encoding="utf-8"))
                    )
                    self.ranker_stats = loaded_stats.model_dump()
                policy_path = self.artifacts / "ranker" / "ranking_policy.json"
                if policy_path.exists():
                    loaded_policy = RankingPolicyContract.model_validate(
                        json.loads(policy_path.read_text(encoding="utf-8"))
                    )
                    self.ranking_policy = loaded_policy.model_dump()

            wide_and_deep_dir = self.artifacts / "ranker" / "wide_and_deep_ranker"
            if wide_and_deep_dir.exists():
                loaded_wd = tf.saved_model.load(str(wide_and_deep_dir))
                self.wide_and_deep_fn = getattr(loaded_wd, "serve", None) or loaded_wd.signatures["serve"]
                for batch in (2, 100, 200):
                    _ = self.wide_and_deep_fn(tf.constant(np.zeros((batch, 4), dtype="float32")))["click_probability"].numpy()
        except (FileNotFoundError, OSError, ValueError, RuntimeError, KeyError, ValidationError) as exc:
            # Startup must stay available during first training or artifact rollout.
            logger.warning("Failed to load artifacts from %s (%s); falling back to degraded mode.", self.artifacts, exc)
            self.index = None
            self.user_fn = None
            self.ranker_fn = None
            self.wide_and_deep_fn = None
            self.known_users = set()
            self.seen_items = {}
            self.item_categories = {}
            self.item_embeddings = None
            self.item_to_idx = {}
            self.ranking_policy = {"status": "shadow"}
            self.last_shadow_predictions = None
            self.ranker_stats = {
                "user_counts": {},
                "item_counts": {},
                "item_last_timestamp": {},
                "reference_timestamp": 0.0,
            }
            self.item_ids = [str(item) for item in range(1, 501)]

    def popularity_candidates(self, count: int, categories: set[str] | None = None) -> list[tuple[str, float]]:
        if count <= 0:
            return []
        items = self.item_ids
        if categories and self.item_categories:
            matched: list[str] = []
            seen: set[str] = set()
            sorted_cats = sorted(categories)
            cat_queues = [
                deque(item for item in items if cat in self.item_categories.get(item, set()))
                for cat in sorted_cats
            ]
            target = min(count, len(items))
            while any(cat_queues) and len(matched) < target:
                for queue in cat_queues:
                    while queue:
                        cand = queue.popleft()
                        if cand not in seen:
                            seen.add(cand)
                            matched.append(cand)
                            break
                    if len(matched) >= target:
                        break
            items = matched or items
        return [(item, 1.0 / (position + 1)) for position, item in enumerate(items[:count])]

    def candidates(
        self,
        user_id: str,
        count: int = 20,
        recent_clicks: Sequence[str] | None = None,
    ) -> list[tuple[str, float]]:
        if count <= 0:
            return []
        is_cold = (
            self.index is None
            or self.user_fn is None
            or str(user_id) not in self.known_users
            or (bool(self.seen_items) and len(self.seen_items.get(str(user_id), set())) == 0)
        )

        valid_clicks: list[str] = []
        if recent_clicks and self.item_embeddings is not None and self.item_to_idx:
            valid_clicks = [str(c) for c in recent_clicks if str(c) in self.item_to_idx][-5:]

        has_active_clicks = len(valid_clicks) > 0 and self.index is not None and self.index.ntotal > 0

        if is_cold and not has_active_clicks:
            base_cands = self.popularity_candidates(count + (len(recent_clicks) if recent_clicks else 0))
            if recent_clicks:
                clicked_set = {str(c) for c in recent_clicks}
                base_cands = [c for c in base_cands if c[0] not in clicked_set]
            return base_cands[:count]

        if self.index is None or self.index.ntotal == 0 or not self.item_ids:
            return []

        v_seq_norm = None
        if has_active_clicks:
            import numpy as np

            m = len(valid_clicks)
            gamma = 0.85
            weights = np.array([gamma ** (m - 1 - k) for k in range(m)], dtype="float32")
            vectors = np.array([self.item_embeddings[self.item_to_idx[c]] for c in valid_clicks], dtype="float32")
            v_seq = np.sum(weights[:, None] * vectors, axis=0) / float(weights.sum())
            seq_norm = float(np.linalg.norm(v_seq))
            v_seq_norm = (v_seq / seq_norm) if seq_norm > 1e-12 else v_seq

        if is_cold:
            query_vector = v_seq_norm.reshape(1, -1).astype("float32")
        else:
            tf = self._tf
            if tf is None:
                import tensorflow as tf  # pragma: no cover

                self._tf = tf
            u_static = self.user_fn(tf.constant([str(user_id)]))["embedding"].numpy().astype("float32")[0]
            if v_seq_norm is not None:
                import numpy as np

                beta = 0.50
                v_blended = (1.0 - beta) * u_static + beta * v_seq_norm
                blended_norm = float(np.linalg.norm(v_blended))
                v_query = (v_blended / blended_norm) if blended_norm > 1e-12 else v_blended
                query_vector = v_query.reshape(1, -1).astype("float32")
            else:
                query_vector = u_static.reshape(1, -1).astype("float32")

        seen = self.seen_items.get(str(user_id), set())
        excluded = set(seen)
        if recent_clicks:
            excluded.update(str(c) for c in recent_clicks)

        search_k = min(count + len(excluded), len(self.item_ids), self.index.ntotal)
        if search_k <= 0:
            return []
        scores, positions = self.index.search(query_vector, search_k)
        filtered = [
            (self.item_ids[position], float(score))
            for position, score in zip(positions[0], scores[0])
            if 0 <= position < len(self.item_ids) and self.item_ids[position] not in excluded
        ]
        return filtered[:count]

    def rerank_diversity(
        self,
        ranked_items: list[dict[str, Any]],
        limit: int = 10,
        diversity_lambda: float = 0.75,
    ) -> list[dict[str, Any]]:
        """Applies Maximal Marginal Relevance (MMR) diversity reranking."""
        from recommender.diversity import maximal_marginal_relevance

        return maximal_marginal_relevance(
            candidates=ranked_items,
            limit=limit,
            diversity_lambda=diversity_lambda,
            embeddings=self.item_embeddings,
            item_to_idx=self.item_to_idx,
            item_categories=self.item_categories,
        )

    def rank(
        self,
        user_id: str,
        candidates: list[tuple[str, float]],
        variant: str,
        request_timestamp: float | None = None,
        force_ranker: bool = False,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        # Treatment uses DCN-v2; control uses Wide & Deep when promoted/forced, else retrieval order.
        ranker_is_promoted = self.ranking_policy.get("status") == "promoted"
        target_fn = None
        if variant == "treatment" and self.ranker_fn is not None:
            target_fn = self.ranker_fn
        elif variant == "control" and self.wide_and_deep_fn is not None:
            target_fn = self.wide_and_deep_fn

        active_fn = target_fn if (ranker_is_promoted or force_ranker) else None
        shadow_fn = target_fn if (not ranker_is_promoted and not force_ranker) else None

        if active_fn is not None:
            tf = self._tf
            if tf is None:
                import tensorflow as tf  # pragma: no cover

                self._tf = tf
            reference_timestamp = request_timestamp if request_timestamp is not None else time.time()
            reference_timestamp = max(float(self.ranker_stats.get("reference_timestamp", 0.0)), reference_timestamp)
            features = hydrate_candidate_features(self.ranker_stats, str(user_id), candidates, reference_timestamp)
            values = active_fn(tf.constant(features))["click_probability"].numpy().reshape(-1)
            scored = sorted(zip(candidates, values), key=lambda pair: pair[1], reverse=True)
            return [{"item_id": item, "score": round(float(score), 6)} for ((item, _), score) in scored]

        if shadow_fn is not None:
            try:
                tf = self._tf
                if tf is None:
                    import tensorflow as tf  # pragma: no cover

                    self._tf = tf
                reference_timestamp = request_timestamp if request_timestamp is not None else time.time()
                reference_timestamp = max(float(self.ranker_stats.get("reference_timestamp", 0.0)), reference_timestamp)
                features = hydrate_candidate_features(self.ranker_stats, str(user_id), candidates, reference_timestamp)
                shadow_values = shadow_fn(tf.constant(features))["click_probability"].numpy().reshape(-1)
                shadow_scored = sorted(zip(candidates, shadow_values), key=lambda pair: pair[1], reverse=True)
                self.last_shadow_predictions = {
                    "user_id": str(user_id),
                    "variant": variant,
                    "items": [{"item_id": item, "score": round(float(score), 6)} for ((item, _), score) in shadow_scored],
                }
                logger.debug(
                    "Shadow ranker evaluated %d candidates for user=%s variant=%s",
                    len(candidates),
                    user_id,
                    variant,
                )
            except Exception as exc:  # pragma: no cover - shadow telemetry must never break retrieval order
                logger.debug("Shadow ranker evaluation skipped (%s)", exc)

        return [{"item_id": item, "score": round(float(score), 6)} for item, score in candidates]
