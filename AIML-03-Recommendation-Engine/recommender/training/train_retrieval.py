from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pandas as pd

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import tensorflow as tf

from recommender.data import chronological_split, implicit_positive
from recommender.models.retrieval import ItemTower, RetrievalModel, UserTower
from recommender.serving_artifacts import export_tower


def train_and_export(
    ratings_path: Path,
    output_dir: Path,
    movies_path: Path | None = None,
    epochs: int = 5,
    batch_size: int = 1024,
    embedding_dim: int = 64,
    learning_rate: float = 0.1,
    min_validation_recall: float = 0.40,
) -> dict[str, float]:
    ratings = pd.read_csv(ratings_path)
    train_all, validation_all, test_all = chronological_split(ratings)
    train = implicit_positive(train_all)
    validation = implicit_positive(validation_all)

    users = sorted(train.userId.astype(str).unique().tolist())
    # Ensure item vocabulary covers all seen items and movie catalog
    item_set = set(train_all.movieId.astype(str).unique())
    item_genres: dict[str, str] = {}
    if movies_path and Path(movies_path).exists():
        movies = pd.read_csv(movies_path, usecols=["movieId", "genres"])
        item_set.update(movies.movieId.astype(str).unique())
        item_genres = {
            str(row.movieId): next((g for g in str(row.genres).split("|") if g and g != "(no genres listed)"), "unknown")
            for row in movies.itertuples(index=False)
        }
    items = sorted(item_set)
    for item in items:
        if item not in item_genres:
            item_genres[item] = "unknown"

    train_ds = tf.data.Dataset.from_tensor_slices({
        "userId": train.userId.astype(str).values,
        "movieId": train.movieId.astype(str).values,
    }).shuffle(len(train), seed=7).batch(batch_size)

    val_ds = tf.data.Dataset.from_tensor_slices({
        "userId": validation.userId.astype(str).values,
        "movieId": validation.movieId.astype(str).values,
    }).batch(batch_size)

    item_ds = tf.data.Dataset.from_tensor_slices(tf.constant(items))
    user_tower = UserTower(users, embedding_dim=embedding_dim)
    item_tower = ItemTower(items, item_genres, embedding_dim=embedding_dim)

    model = RetrievalModel(user_tower, item_tower, item_ds, ks=[10, 50, 100])
    model.compile(optimizer=tf.keras.optimizers.Adagrad(learning_rate))
    model.fit(train_ds, epochs=epochs, verbose=2)

    # Evaluate on train and validation data
    train_metrics = model.evaluate(train_ds, return_dict=True, verbose=0)
    val_metrics = model.evaluate(val_ds, return_dict=True, verbose=0)

    val_recall_100 = float(val_metrics.get("factorized_top_k/top_100_categorical_accuracy", 0.0))
    print(f"Validation Recall@100: {val_recall_100:.4f}")

    if val_recall_100 < min_validation_recall:
        raise ValueError(
            f"Validation Recall@100 ({val_recall_100:.4f}) does not meet the minimum threshold of {min_validation_recall:.2f}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    export_tower(user_tower, output_dir / "user_tower")
    export_tower(item_tower, output_dir / "item_tower")

    (output_dir / "vocabularies.json").write_text(
        json.dumps({"users": users, "items": items, "genres": item_genres}, indent=2)
    )

    seen_items = {
        str(user_id): sorted({str(movie_id) for movie_id in group.movieId})
        for user_id, group in train_all.groupby("userId")
    }
    (output_dir / "seen_items.json").write_text(json.dumps(seen_items, indent=2))

    (output_dir / "split_manifest.json").write_text(json.dumps({
        "train_end_timestamp": int(train_all.timestamp.max()),
        "validation_end_timestamp": int(validation_all.timestamp.max()),
        "test_start_timestamp": int(test_all.timestamp.min()),
        "train_interactions": len(train_all),
        "validation_interactions": len(validation_all),
        "test_interactions": len(test_all),
    }, indent=2))

    metrics_payload = {
        "train_loss": float(train_metrics.get("loss", 0.0)),
        "train_recall_at_10": float(train_metrics.get("factorized_top_k/top_10_categorical_accuracy", 0.0)),
        "train_recall_at_50": float(train_metrics.get("factorized_top_k/top_50_categorical_accuracy", 0.0)),
        "train_recall_at_100": float(train_metrics.get("factorized_top_k/top_100_categorical_accuracy", 0.0)),
        "validation_loss": float(val_metrics.get("loss", 0.0)),
        "validation_recall_at_10": float(val_metrics.get("factorized_top_k/top_10_categorical_accuracy", 0.0)),
        "validation_recall_at_50": float(val_metrics.get("factorized_top_k/top_50_categorical_accuracy", 0.0)),
        "validation_recall_at_100": val_recall_100,
        "retrieval_recall_at_100": val_recall_100,
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2))

    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TFRS two-tower retrieval model")
    parser.add_argument("--ratings", type=Path, required=True, help="ratings.csv path")
    parser.add_argument("--movies", type=Path, help="MovieLens movies.csv, used for category embeddings")
    parser.add_argument("--output", type=Path, required=True, help="output artifact directory")
    parser.add_argument("--epochs", type=int, default=5, help="training epochs")
    parser.add_argument("--batch-size", type=int, default=1024, help="batch size")
    parser.add_argument("--embedding-dim", type=int, default=64, help="embedding dimension")
    parser.add_argument("--learning-rate", type=float, default=0.1, help="Adagrad learning rate")
    args = parser.parse_args()

    train_and_export(
        ratings_path=args.ratings,
        output_dir=args.output,
        movies_path=args.movies,
        epochs=args.epochs,
        batch_size=args.batch_size,
        embedding_dim=args.embedding_dim,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()
