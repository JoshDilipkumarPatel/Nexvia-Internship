"""Point-in-time ranker features with no access to future interactions."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from recommender.contracts import FeatureStatsContract, RankerFeatureVector

RECENCY_HALF_LIFE_SECONDS = 30 * 24 * 60 * 60


@dataclass
class FeatureState:
    user_counts: dict[str, int] = field(default_factory=dict)
    item_counts: dict[str, int] = field(default_factory=dict)
    item_last_timestamp: dict[str, float] = field(default_factory=dict)
    user_seen_items: dict[str, set[str]] = field(default_factory=dict)


def candidate_features(
    state: FeatureState, user_id: str, item_id: str, retrieval_score: float, timestamp: float
) -> list[float]:
    """Feature vector for one candidate before the request event is applied."""
    user_count = state.user_counts.get(user_id, 0)
    item_count = state.item_counts.get(item_id, 0)
    item_last = state.item_last_timestamp.get(item_id)
    age = max(0.0, timestamp - item_last) if item_last is not None else RECENCY_HALF_LIFE_SECONDS * 10
    return [
        math.log1p(user_count),
        math.log1p(item_count),
        math.exp(-age / RECENCY_HALF_LIFE_SECONDS),
        float(retrieval_score),
    ]


def update_state(state: FeatureState, user_id: str, item_id: str, timestamp: float) -> None:
    state.user_counts[user_id] = state.user_counts.get(user_id, 0) + 1
    state.item_counts[item_id] = state.item_counts.get(item_id, 0) + 1
    state.item_last_timestamp[item_id] = timestamp
    state.user_seen_items.setdefault(user_id, set()).add(item_id)


def point_in_time_examples(
    ratings: pd.DataFrame, retrieval_scores: np.ndarray, state: FeatureState | None = None
) -> tuple[np.ndarray, np.ndarray, FeatureState]:
    """Build rows using state strictly before each event, then update state."""
    if len(ratings) != len(retrieval_scores):
        raise ValueError("Each rating needs one retrieval score")
    state = state or FeatureState()
    if len(ratings) == 0:
        return np.empty((0, 4), dtype="float32"), np.empty((0,), dtype="float32"), state

    ordered = ratings.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if not np.array_equal(ordered.timestamp.to_numpy(), ratings.timestamp.to_numpy()):
        raise ValueError("ratings must be sorted chronologically with retrieval scores aligned")

    rows: list[list[float]] = []
    labels: list[float] = []
    current_timestamp: float | None = None
    pending_updates: list[tuple[str, str, float]] = []

    for row, retrieval_score in zip(ordered.itertuples(index=False), retrieval_scores):
        user_id, movie_id, timestamp = str(row.userId), str(row.movieId), float(row.timestamp)
        if current_timestamp is not None and timestamp != current_timestamp:
            for u_id, m_id, ts in pending_updates:
                update_state(state, u_id, m_id, ts)
            pending_updates.clear()
        current_timestamp = timestamp
        rows.append(candidate_features(state, user_id, movie_id, float(retrieval_score), timestamp))
        labels.append(float(row.rating >= 4))
        pending_updates.append((user_id, movie_id, timestamp))

    for u_id, m_id, ts in pending_updates:
        update_state(state, u_id, m_id, ts)

    if not rows:
        return np.empty((0, 4), dtype="float32"), np.empty((0,), dtype="float32"), state

    return np.asarray(rows, dtype="float32"), np.asarray(labels, dtype="float32"), state


def validate_feature_vector(values: Sequence[float]) -> RankerFeatureVector:
    """Validate a 4-element ranker feature vector against RankerFeatureVector."""
    return RankerFeatureVector.from_sequence(values)


def serving_stats(state: FeatureState, reference_timestamp: float) -> dict:
    """Persist only values available at the training cutoff for online scoring."""
    contract = FeatureStatsContract(
        user_counts=state.user_counts,
        item_counts=state.item_counts,
        item_last_timestamp=state.item_last_timestamp,
        reference_timestamp=reference_timestamp,
    )
    return contract.model_dump()


def hydrate_candidate_features(
    stats: dict[str, Any],
    user_id: str,
    candidates: list[tuple[str, float]],
    reference_timestamp: float,
) -> np.ndarray:
    """Hydrate ranker feature matrix (N, 4) from serving stats with training-parity recency defaults."""
    if not candidates:
        return np.empty((0, 4), dtype="float32")
    user_counts = stats.get("user_counts", {})
    item_counts = stats.get("item_counts", {})
    item_last_timestamp = stats.get("item_last_timestamp", {})
    user_history_log = math.log1p(float(user_counts.get(str(user_id), 0.0)))
    ref_ts = float(reference_timestamp)
    rows: list[list[float]] = []
    for item, retrieval_score in candidates:
        item_key = str(item)
        item_count = float(item_counts.get(item_key, 0.0))
        item_last = item_last_timestamp.get(item_key)
        age = max(0.0, ref_ts - float(item_last)) if item_last is not None else RECENCY_HALF_LIFE_SECONDS * 10
        rows.append([
            user_history_log,
            math.log1p(item_count),
            math.exp(-age / RECENCY_HALF_LIFE_SECONDS),
            float(retrieval_score),
        ])
    arr = np.asarray(rows, dtype="float32")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Hydrated candidate features contain non-finite values")
    return arr
