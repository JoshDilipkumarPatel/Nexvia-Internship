"""Synchronize trained TensorFlow SavedModels into the Triton model repository."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

from recommender.serving_artifacts import sync_triton_repository


def main() -> None:
    parser = argparse.ArgumentParser(description="Sync trained retrieval and ranker SavedModels to Triton repository")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--triton-repo", type=Path, default=Path("triton/model_repository"))
    parser.add_argument("--version", type=str, default="1")
    args = parser.parse_args()

    synced = sync_triton_repository(args.artifacts, args.triton_repo, version=args.version)
    print(json.dumps({name: str(path) for name, path in synced.items()}, indent=2))


if __name__ == "__main__":
    main()
