"""Create the compact category artifact used by the online cold-start fallback."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd


def build_metadata(
    movies_path: Path,
    item_ids_path: Path,
    output_path: Path,
) -> list[dict]:
    item_ids = json.loads(item_ids_path.read_text())
    item_ids_set = {str(item) for item in item_ids}
    movies = pd.read_csv(movies_path, usecols=["movieId", "genres"])
    rows = [
        {
            "movieId": str(row.movieId),
            "categories": [genre for genre in str(row.genres).split("|") if genre and genre != "(no genres listed)"],
        }
        for row in movies.itertuples(index=False)
        if str(row.movieId) in item_ids_set
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(rows, separators=(",", ":")))
    print(f"Wrote metadata for {len(rows)} items")

    # Verify embeddings if present in the target index folder
    embeddings_path = output_path.parent / "item_embeddings.npy"
    if embeddings_path.exists():
        embeddings = np.load(embeddings_path)
        if embeddings.dtype != np.float32:
            raise ValueError(f"Exported item embeddings must be float32, got {embeddings.dtype}")
        norms = np.linalg.norm(embeddings, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-5):
            raise ValueError(f"Exported item embeddings not L2-normalized: min={norms.min()}, max={norms.max()}")
        print(f"Verified {len(embeddings)} item embeddings: float32, L2-normalized (all norms within atol=1e-5 of 1.0)")

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact item metadata for cold-start")
    parser.add_argument("--movies", type=Path, required=True)
    parser.add_argument("--item-ids", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    build_metadata(
        movies_path=args.movies,
        item_ids_path=args.item_ids,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
