"""Build ranking examples from the retrieval candidate pool at event time."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import tensorflow as tf

from recommender.ranking_features import FeatureState, candidate_features, update_state


class CandidateScorer:
    def __init__(self, artifacts: Path):
        self.user_fn = tf.saved_model.load(str(artifacts / "retrieval" / "user_tower")).signatures["serve"]
        self.item_fn = tf.saved_model.load(str(artifacts / "retrieval" / "item_tower")).signatures["serve"]
        self.index = faiss.read_index(str(artifacts / "index" / "items.faiss"))
        self.item_ids = json.loads((artifacts / "index" / "item_ids.json").read_text())

    def candidates(self, user_id: str, count: int) -> list[tuple[str, float]]:
        user_vector = self.user_fn(tf.constant([user_id]))["embedding"].numpy().astype("float32")
        scores, positions = self.index.search(user_vector, min(count, len(self.item_ids)))
        return [
            (self.item_ids[position], float(score))
            for position, score in zip(positions[0], scores[0])
            if position >= 0
        ]

def candidate_ranking_examples(
    ratings: pd.DataFrame,
    scorer: CandidateScorer,
    hard_negatives: int,
    state: FeatureState | None = None,
) -> tuple[np.ndarray, np.ndarray, FeatureState, dict[str, float | int]]:
    """Build examples only where the positive was actually eligible to be ranked.

    Adding a target that FAISS did not retrieve creates a training/serving lie: the
    ranker learns to favour an item it will never be asked to score.  We therefore
    retain only unseen positives found in the candidate pool, and expose the
    resulting candidate recall to the trainer.
    """
    if hard_negatives < 1:
        raise ValueError("hard_negatives must be at least 1")
    state = state or FeatureState()
    rng = np.random.default_rng(7)
    ordered = ratings.sort_values("timestamp", kind="stable").reset_index(drop=True)
    rows: list[list[float]] = []
    labels: list[float] = []
    eligible_positives = 0
    retrieved_positives = 0
    current_timestamp: float | None = None
    pending_updates: list[tuple[str, str, float]] = []
    for event in ordered.itertuples(index=False):
        user_id, movie_id, timestamp = str(event.userId), str(event.movieId), float(event.timestamp)
        if current_timestamp is not None and timestamp != current_timestamp:
            for u_id, m_id, ts in pending_updates:
                update_state(state, u_id, m_id, ts)
            pending_updates.clear()
        current_timestamp = timestamp
        seen = state.user_seen_items.get(user_id, set())
        if event.rating >= 4 and movie_id not in seen:
            eligible_positives += 1
            query_count = max(hard_negatives * 12, 200) + len(seen)
            retrieved = scorer.candidates(user_id, query_count)
            unseen = [(item, score) for item, score in retrieved if item not in seen]
            target_score = next((score for item, score in unseen if item == movie_id), None)
            if target_score is not None:
                retrieved_positives += 1
                negatives_pool = [(item, score) for item, score in unseen if item != movie_id]
                if len(negatives_pool) <= hard_negatives:
                    sampled_negatives = negatives_pool
                else:
                    bounds = np.linspace(0, len(negatives_pool), hard_negatives + 1, dtype=int)
                    sampled_negatives = [
                        negatives_pool[int(rng.integers(bounds[i], bounds[i + 1]))]
                        for i in range(hard_negatives)
                    ]
                candidates = [(movie_id, target_score), *sampled_negatives]
                for candidate_id, score in candidates:
                    rows.append(candidate_features(state, user_id, candidate_id, score, timestamp))
                    labels.append(float(candidate_id == movie_id))
        pending_updates.append((user_id, movie_id, timestamp))
    for u_id, m_id, ts in pending_updates:
        update_state(state, u_id, m_id, ts)
    diagnostics = {
        "eligible_positives": eligible_positives,
        "retrieved_positives": retrieved_positives,
        "candidate_recall": retrieved_positives / eligible_positives if eligible_positives else 0.0,
    }
    if not rows:
        return np.empty((0, 4), dtype="float32"), np.empty((0,), dtype="float32"), state, diagnostics
    return np.asarray(rows, dtype="float32"), np.asarray(labels, dtype="float32"), state, diagnostics
