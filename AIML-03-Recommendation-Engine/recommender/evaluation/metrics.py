from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
from scipy.stats import rankdata


def recall_at_k(recommended: Iterable[str], relevant: set[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    return len(set(list(recommended)[:k]) & relevant) / len(relevant)


def ndcg_at_k(recommended: Iterable[str], relevant: set[str], k: int) -> float:
    if not relevant or k <= 0:
        return 0.0
    dcg = sum(1 / math.log2(rank + 2) for rank, item in enumerate(list(recommended)[:k]) if item in relevant)
    ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def ctr(clicks: int, exposures: int) -> float:
    return clicks / exposures if exposures else 0.0


def auc_roc(y_true: Sequence[float] | np.ndarray, y_score: Sequence[float] | np.ndarray) -> float:
    labels = np.asarray(y_true, dtype=np.float64).reshape(-1)
    scores = np.asarray(y_score, dtype=np.float64).reshape(-1)
    if len(labels) != len(scores):
        raise ValueError("y_true and y_score must have the same length")
    if len(labels) == 0:
        return 0.0
    pos_mask = labels >= 0.5
    n_pos = int(np.sum(pos_mask))
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.0
    ranks = rankdata(scores, method="average")
    pos_rank_sum = float(np.sum(ranks[pos_mask]))
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def expected_calibration_error(
    y_true: Sequence[float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> float:
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    labels = np.asarray(y_true, dtype=np.float64).reshape(-1)
    probs = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if len(labels) != len(probs):
        raise ValueError("y_true and y_prob must have the same length")
    if len(labels) == 0:
        return 0.0
    probs = np.clip(probs, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = float(len(labels))
    ece_val = 0.0
    for idx in range(n_bins):
        low, high = edges[idx], edges[idx + 1]
        if idx == 0:
            mask = (probs >= low) & (probs <= high)
        else:
            mask = (probs > low) & (probs <= high)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(probs[mask]))
            avg_acc = float(np.mean(labels[mask]))
            ece_val += (count / total) * abs(avg_acc - avg_conf)
    return float(ece_val)


ece = expected_calibration_error


def log_loss(
    y_true: Sequence[float] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    eps: float = 1e-15,
) -> float:
    labels = np.asarray(y_true, dtype=np.float64).reshape(-1)
    probs = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    if len(labels) != len(probs):
        raise ValueError("y_true and y_prob must have the same length")
    if len(labels) == 0:
        return 0.0
    clipped = np.clip(probs, eps, 1.0 - eps)
    return float(-np.mean(labels * np.log(clipped) + (1.0 - labels) * np.log(1.0 - clipped)))
