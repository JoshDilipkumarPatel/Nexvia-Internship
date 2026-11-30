"""Generate chronological held-out predictions from a trained artifact bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from recommender.data import chronological_split, implicit_positive
from recommender.service.recommender import TwoStageRecommender


def generate_predictions(
    ratings_path: Path,
    artifacts_dir: Path,
    output_path: Path,
    variant: str = "treatment",
    force_ranker: bool = False,
    candidates_count: int = 200,
    include_seen: bool = False,
) -> dict[str, str | int]:
    train_all, _, test_all = chronological_split(pd.read_csv(ratings_path))
    test = implicit_positive(test_all)
    engine = TwoStageRecommender(artifacts_dir)
    train_seen = (
        {
            str(uid): {str(mid) for mid in group.movieId}
            for uid, group in train_all.groupby("userId")
        }
        if not engine.seen_items
        else engine.seen_items
    )

    rows = []
    for user_id, interactions in test.groupby("userId", sort=False):
        uid = str(user_id)
        seen = set() if include_seen else train_seen.get(uid, set())
        relevant = [item for item in interactions.movieId.astype(str).unique().tolist() if item not in seen]
        if not relevant:
            continue
        candidates = engine.candidates(uid, candidates_count)
        if variant == "retrieval":
            recommendations = [{"item_id": item, "score": round(float(score), 6)} for item, score in candidates]
        else:
            recommendations = engine.rank(
                uid,
                candidates,
                variant,
                request_timestamp=float(interactions.timestamp.min()),
                force_ranker=force_ranker,
            )
        rows.append({
            "user_id": uid,
            "recommended": [row["item_id"] for row in recommendations],
            "relevant": relevant,
            "scores": [float(row["score"]) for row in recommendations],
        })

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return {"users": len(rows), "output": str(output_path), "variant": variant}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=["control", "treatment", "retrieval"], default="treatment")
    parser.add_argument("--force-ranker", action="store_true", help="evaluate a shadow ranker without making it deployable")
    parser.add_argument("--candidates", type=int, default=200)
    parser.add_argument("--include-seen", action="store_true", help="include items seen in train inside relevant set")
    args = parser.parse_args()
    summary = generate_predictions(
        ratings_path=args.ratings,
        artifacts_dir=args.artifacts,
        output_path=args.output,
        variant=args.variant,
        force_ranker=args.force_ranker,
        candidates_count=args.candidates,
        include_seen=args.include_seen,
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
