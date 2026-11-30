"""Portable data utilities; Spark owns production-scale transformations."""
from __future__ import annotations

import bisect
import numpy as np
import pandas as pd

from recommender.contracts import InteractionRecord

REQUIRED_INTERACTION_COLUMNS = ("userId", "movieId", "rating", "timestamp")


def validate_interactions(ratings: pd.DataFrame) -> pd.DataFrame:
    """Validate interaction DataFrame schema, finiteness, and value ranges against InteractionRecord."""
    if ratings is None:
        raise ValueError("ratings DataFrame cannot be None")
    missing = [col for col in REQUIRED_INTERACTION_COLUMNS if col not in ratings.columns]
    if missing:
        raise ValueError(f"ratings DataFrame missing required columns: {', '.join(missing)}")
    if len(ratings) == 0:
        return ratings

    if ratings[list(REQUIRED_INTERACTION_COLUMNS)].isna().any().any():
        raise ValueError("ratings DataFrame contains null values in required columns")

    rating_vals = pd.to_numeric(ratings["rating"], errors="raise").to_numpy(dtype=np.float64)
    ts_vals = pd.to_numeric(ratings["timestamp"], errors="raise").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(rating_vals)) or np.any(rating_vals < 0.5) or np.any(rating_vals > 5.0):
        raise ValueError("ratings must be finite and within [0.5, 5.0]")
    if not np.all(np.isfinite(ts_vals)) or np.any(ts_vals < 0.0):
        raise ValueError("timestamps must be finite and non-negative")

    if len(ratings) <= 10_000:
        for row in ratings.itertuples(index=False):
            InteractionRecord(
                userId=row.userId,
                movieId=row.movieId,
                rating=float(row.rating),
                timestamp=float(row.timestamp),
            )
    return ratings


def chronological_split(
    ratings: pd.DataFrame, validation_fraction: float = 0.1, test_fraction: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return train/validation/test by global event time with no future leakage."""
    if not 0 < validation_fraction < 1 or not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
        raise ValueError("fractions must be positive and total less than one")
    if ratings is None or len(ratings) == 0:
        raise ValueError("Chronological split resulted in an empty partition; check dataset size or fractions.")
    validate_interactions(ratings)

    ordered = ratings.sort_values("timestamp", kind="stable").reset_index(drop=True)
    validation_start = int(len(ordered) * (1 - validation_fraction - test_fraction))
    test_start = int(len(ordered) * (1 - test_fraction))

    train = ordered.iloc[:validation_start]
    val = ordered.iloc[validation_start:test_start]
    test = ordered.iloc[test_start:]

    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise ValueError("Chronological split resulted in an empty partition; check dataset size or fractions.")

    if train["timestamp"].iloc[-1] == val["timestamp"].iloc[0] or val["timestamp"].iloc[-1] == test["timestamp"].iloc[0]:
        ts = ordered["timestamp"].to_numpy()
        valid_splits = [i for i in range(1, len(ts)) if ts[i - 1] < ts[i]]
        if len(valid_splits) < 2:
            raise ValueError("Cannot split chronologically without crossing identical timestamp boundaries.")

        idx_v = bisect.bisect_left(valid_splits, validation_start)
        idx_t = bisect.bisect_left(valid_splits, test_start)

        v_cands = valid_splits[max(0, idx_v - 10) : min(len(valid_splits), idx_v + 11)]
        t_cands = valid_splits[max(0, idx_t - 10) : min(len(valid_splits), idx_t + 11)]

        best_pair = None
        best_cost = float("inf")
        for v in v_cands:
            for t in t_cands:
                if v < t:
                    cost = abs(v - validation_start) + abs(t - test_start)
                    if cost < best_cost:
                        best_cost = cost
                        best_pair = (v, t)

        if best_pair is None:
            for i, v in enumerate(valid_splits):
                for t in valid_splits[i + 1 :]:
                    cost = abs(v - validation_start) + abs(t - test_start)
                    if cost < best_cost:
                        best_cost = cost
                        best_pair = (v, t)

        if best_pair is None:
            raise ValueError("Cannot split chronologically without crossing identical timestamp boundaries.")

        v_idx, t_idx = best_pair
        train = ordered.iloc[:v_idx]
        val = ordered.iloc[v_idx:t_idx]
        test = ordered.iloc[t_idx:]

    return train, val, test


def implicit_positive(ratings: pd.DataFrame, minimum_rating: float = 4.0) -> pd.DataFrame:
    return ratings.loc[ratings["rating"] >= minimum_rating].copy()
