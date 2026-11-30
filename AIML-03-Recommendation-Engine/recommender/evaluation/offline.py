from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recommender.contracts import OfflinePredictionRow
from recommender.data import chronological_split, implicit_positive
from .metrics import auc_roc, expected_calibration_error, log_loss, ndcg_at_k, recall_at_k


def evaluate_predictions(predictions_path: Path, k: int = 10) -> dict[str, float]:
    raw_rows = [json.loads(line) for line in predictions_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not raw_rows:
        raise ValueError(f"No predictions found in {predictions_path}")
    rows = [OfflinePredictionRow.model_validate(r) for r in raw_rows]
    recall = sum(recall_at_k(r.recommended, set(r.relevant), k) for r in rows) / len(rows)
    ndcg = sum(ndcg_at_k(r.recommended, set(r.relevant), k) for r in rows) / len(rows)
    result: dict[str, float] = {
        "users": len(rows),
        f"recall@{k}": recall,
        f"ndcg@{k}": ndcg,
    }
    if all(r.scores is not None for r in rows):
        y_true: list[float] = []
        y_score: list[float] = []
        for r in rows:
            rel_set = set(r.relevant)
            for item, score in zip(r.recommended, r.scores or []):
                y_true.append(1.0 if item in rel_set else 0.0)
                y_score.append(float(score))
        if y_true:
            y_arr = np.asarray(y_true, dtype=np.float64)
            s_arr = np.asarray(y_score, dtype=np.float64)
            result["auc_roc"] = auc_roc(y_arr, s_arr)
            if np.all((s_arr >= 0.0) & (s_arr <= 1.0)):
                result["ece"] = expected_calibration_error(y_arr, s_arr)
                result["log_loss"] = log_loss(y_arr, s_arr)
    return result


def category_stratified_popularity_baseline(
    ratings_path: Path,
    movies_path: Path,
    k: int = 10,
    include_seen: bool = False,
) -> dict[str, float]:
    """Evaluate a leak-free Category-Stratified Popularity Baseline on the chronological test split."""
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path, usecols=["movieId", "genres"])
    train_all, _, test_all = chronological_split(ratings)
    test = implicit_positive(test_all)

    item_genres: dict[str, list[str]] = {}
    items_by_genre: dict[str, list[str]] = defaultdict(list)
    all_items: list[str] = []
    for row in movies.itertuples(index=False):
        mid = str(row.movieId)
        genres = [g for g in str(row.genres).split("|") if g and g != "(no genres listed)"]
        item_genres[mid] = genres
        all_items.append(mid)
        for g in genres:
            items_by_genre[g].append(mid)

    # Strictly compute popularity and user category affinity from train_all only (no future leakage).
    train_pop: Counter[str] = Counter(train_all["movieId"].astype(str).tolist())
    user_seen: dict[str, set[str]] = defaultdict(set)
    user_genre_affinity: dict[str, Counter[str]] = defaultdict(Counter)
    for row in train_all.itertuples(index=False):
        uid = str(row.userId)
        mid = str(row.movieId)
        user_seen[uid].add(mid)
        weight = 2 if float(row.rating) >= 4.0 else 1
        for g in item_genres.get(mid, []):
            user_genre_affinity[uid][g] += weight

    global_pop_ranked = sorted(all_items, key=lambda m: (-train_pop.get(m, 0), int(m) if m.isdigit() else m))
    genre_pop_ranked = {
        g: sorted(items, key=lambda m: (-train_pop.get(m, 0), int(m) if m.isdigit() else m))
        for g, items in items_by_genre.items()
    }

    recalls: list[float] = []
    ndcgs: list[float] = []
    y_true: list[float] = []
    y_score: list[float] = []

    for user_id, interactions in test.groupby("userId", sort=False):
        uid = str(user_id)
        seen = set() if include_seen else user_seen.get(uid, set())
        relevant = {item for item in interactions.movieId.astype(str).unique().tolist() if item not in seen}
        if not relevant:
            continue

        # Order categories by user affinity in train, then fill with remaining catalog popularity.
        ranked: list[str] = []
        added: set[str] = set()
        for genre, _ in user_genre_affinity.get(uid, Counter()).most_common():
            for mid in genre_pop_ranked.get(genre, []):
                if mid not in seen and mid not in added:
                    ranked.append(mid)
                    added.add(mid)
        for mid in global_pop_ranked:
            if mid not in seen and mid not in added:
                ranked.append(mid)
                added.add(mid)

        recalls.append(recall_at_k(ranked, relevant, k))
        ndcgs.append(ndcg_at_k(ranked, relevant, k))

        pool = ranked[:200]
        n_pool = len(pool)
        for pos, mid in enumerate(pool):
            y_true.append(1.0 if mid in relevant else 0.0)
            y_score.append((n_pool - pos) / max(n_pool, 1))

    if not recalls:
        raise ValueError("No eligible test users for Category-Stratified Popularity Baseline")

    return {
        "users": len(recalls),
        f"recall@{k}": float(sum(recalls) / len(recalls)),
        f"ndcg@{k}": float(sum(ndcgs) / len(ndcgs)),
        "auc_roc": auc_roc(y_true, y_score) if y_true else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, help="JSONL: {recommended: [], relevant: []}")
    parser.add_argument("--control", type=Path, help="Control (Wide & Deep) predictions JSONL")
    parser.add_argument("--treatment", type=Path, help="Treatment (DCN-v2) predictions JSONL")
    parser.add_argument("--retrieval", type=Path, help="Optional raw retrieval predictions JSONL")
    parser.add_argument("--ratings", type=Path, help="Ratings CSV for Category-Stratified Popularity Baseline")
    parser.add_argument("--movies", type=Path, help="Movies CSV for Category-Stratified Popularity Baseline")
    parser.add_argument("--ranker-metrics", type=Path, help="Optional artifacts/ranker/metrics.json")
    parser.add_argument("--k", type=int, default=10)
    args = parser.parse_args()

    if args.predictions and not (args.control or args.treatment):
        try:
            report = evaluate_predictions(args.predictions, args.k)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        if args.ratings and args.movies:
            report["category_stratified_popularity_baseline"] = category_stratified_popularity_baseline(
                args.ratings, args.movies, args.k
            )
        print(json.dumps(report, indent=2))
        return

    comparison: dict[str, object] = {}
    if args.ratings and args.movies:
        comparison["category_stratified_popularity_baseline"] = category_stratified_popularity_baseline(
            args.ratings, args.movies, args.k
        )
    if args.retrieval:
        comparison["retrieval"] = evaluate_predictions(args.retrieval, args.k)
    if args.control:
        comparison["wide_and_deep"] = evaluate_predictions(args.control, args.k)
    if args.treatment:
        comparison["dcn_v2"] = evaluate_predictions(args.treatment, args.k)
    if args.ranker_metrics and args.ranker_metrics.exists():
        comparison["validation_calibration_metrics"] = json.loads(args.ranker_metrics.read_text(encoding="utf-8"))

    if not comparison:
        raise SystemExit("Provide --predictions or --control/--treatment/--ratings/--movies")

    ndcg_key = f"ndcg@{args.k}"
    if "dcn_v2" in comparison and "category_stratified_popularity_baseline" in comparison:
        dcn_ndcg = comparison["dcn_v2"][ndcg_key]
        base_ndcg = comparison["category_stratified_popularity_baseline"][ndcg_key]
        comparison["dcn_vs_baseline_ndcg_delta"] = dcn_ndcg - base_ndcg
    if "dcn_v2" in comparison and "wide_and_deep" in comparison:
        comparison["dcn_vs_wide_and_deep_ndcg_delta"] = (
            comparison["dcn_v2"][ndcg_key] - comparison["wide_and_deep"][ndcg_key]
        )

    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
