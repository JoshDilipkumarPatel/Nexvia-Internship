from __future__ import annotations

import json
import os
from pathlib import Path
import time

import faiss
import numpy as np
import pandas as pd
import pytest

# Ensure legacy keras is configured before tensorflow imports
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tensorflow as tf

from recommender.models.retrieval import ItemTower, RetrievalModel, UserTower
from recommender.training.train_retrieval import train_and_export
from recommender.indexing.build_faiss import build_faiss_index
from recommender.indexing.build_metadata import build_metadata
from recommender.serving_artifacts import export_tower


def test_user_tower_shape_dtype_and_l2_normalization():
    """FEAT-RETR-01: Verifies UserTower generates 64-dim float32 L2-normalized embeddings."""
    user_vocab = ["user_10", "user_20", "user_30"]
    tower = UserTower(user_vocabulary=user_vocab, embedding_dim=64)

    # Test batch input
    batch_input = tf.constant(["user_10", "user_20", "user_30"])
    embeddings = tower(batch_input)

    assert embeddings.shape == (3, 64)
    assert embeddings.dtype == tf.float32

    norms = np.linalg.norm(embeddings.numpy(), axis=1)
    np.testing.assert_allclose(norms, [1.0, 1.0, 1.0], atol=1e-5)


def test_user_tower_out_of_vocabulary_handling():
    """FEAT-RETR-01: Verifies UserTower handles unseen users gracefully with valid normalized embedding."""
    user_vocab = ["user_1", "user_2"]
    tower = UserTower(user_vocabulary=user_vocab, embedding_dim=64)

    unseen_input = tf.constant(["unseen_user_9999"])
    embeddings = tower(unseen_input)

    assert embeddings.shape == (1, 64)
    assert embeddings.dtype == tf.float32
    norm = np.linalg.norm(embeddings.numpy()[0])
    assert norm == pytest.approx(1.0, abs=1e-5)


def test_item_tower_shape_dtype_and_l2_normalization():
    """FEAT-RETR-01: Verifies ItemTower integrates item ID and genres into 64-dim float32 normalized vector."""
    items = ["101", "102", "103"]
    genres = {"101": "Action", "102": "Comedy", "103": "Drama"}
    tower = ItemTower(item_vocabulary=items, item_genres=genres, embedding_dim=64)

    batch_input = tf.constant(["101", "102"])
    embeddings = tower(batch_input)

    assert embeddings.shape == (2, 64)
    assert embeddings.dtype == tf.float32

    norms = np.linalg.norm(embeddings.numpy(), axis=1)
    np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-5)


def test_item_tower_out_of_vocabulary_handling():
    """FEAT-RETR-01: Verifies ItemTower handles unseen item IDs gracefully with valid normalized embedding."""
    items = ["1", "2"]
    genres = {"1": "Action", "2": "Drama"}
    tower = ItemTower(item_vocabulary=items, item_genres=genres, embedding_dim=64)

    unseen_input = tf.constant(["999999"])
    embeddings = tower(unseen_input)

    assert embeddings.shape == (1, 64)
    assert embeddings.dtype == tf.float32
    norm = np.linalg.norm(embeddings.numpy()[0])
    assert norm == pytest.approx(1.0, abs=1e-5)


def test_tower_saved_model_export_serve_signatures(tmp_path: Path):
    """FEAT-RETR-02: Verifies SavedModel export exposes explicit 'serve' signatures returning float32 embeddings."""
    user_tower = UserTower(["u1", "u2"], embedding_dim=64)
    item_tower = ItemTower(["i1", "i2"], {"i1": "Comedy", "i2": "Sci-Fi"}, embedding_dim=64)

    user_export_path = tmp_path / "user_tower"
    item_export_path = tmp_path / "item_tower"
    export_tower(user_tower, user_export_path)
    export_tower(item_tower, item_export_path)

    loaded_user = tf.saved_model.load(str(user_export_path))
    loaded_item = tf.saved_model.load(str(item_export_path))

    assert "serve" in loaded_user.signatures
    assert "serve" in loaded_item.signatures

    u_out = loaded_user.signatures["serve"](ids=tf.constant(["u1"]))
    assert "embedding" in u_out
    assert u_out["embedding"].shape == (1, 64)
    assert u_out["embedding"].dtype == tf.float32

    i_out = loaded_item.signatures["serve"](ids=tf.constant(["i1"]))
    assert "embedding" in i_out
    assert i_out["embedding"].shape == (1, 64)
    assert i_out["embedding"].dtype == tf.float32


def test_retrieval_model_factorized_top_k_evaluation():
    """FEAT-RETR-01: Verifies RetrievalModel evaluates factorized top-K metrics for k in [10, 50, 100]."""
    users = [f"u{i}" for i in range(20)]
    items = [f"i{i}" for i in range(50)]
    genres = {item: "Action" for item in items}

    user_tower = UserTower(users, embedding_dim=64)
    item_tower = ItemTower(items, genres, embedding_dim=64)
    candidate_ds = tf.data.Dataset.from_tensor_slices(tf.constant(items))

    model = RetrievalModel(user_tower, item_tower, candidate_ds, ks=[10, 50, 100])
    model.compile(optimizer=tf.keras.optimizers.Adagrad(0.1))

    ds = tf.data.Dataset.from_tensor_slices({
        "userId": ["u0", "u1", "u2", "u3"],
        "movieId": ["i0", "i1", "i2", "i3"],
    }).batch(4)

    eval_results = model.evaluate(ds, return_dict=True, verbose=0)

    assert "factorized_top_k/top_10_categorical_accuracy" in eval_results
    assert "factorized_top_k/top_50_categorical_accuracy" in eval_results
    assert "factorized_top_k/top_100_categorical_accuracy" in eval_results
    assert "loss" in eval_results


def test_train_retrieval_full_pipeline_and_recall_threshold(tmp_path: Path):
    """FEAT-RETR-01: Verifies end-to-end retrieval training, validation Recall@100 >= 0.40, and artifact export."""
    ratings_path = Path("data/raw/demo_ratings.csv")
    movies_path = Path("data/raw/demo_movies.csv")
    output_dir = tmp_path / "artifacts" / "retrieval"

    metrics = train_and_export(
        ratings_path=ratings_path,
        output_dir=output_dir,
        movies_path=movies_path,
        epochs=3,
        min_validation_recall=0.40,
    )

    # Verify metrics
    assert "validation_recall_at_100" in metrics
    assert metrics["validation_recall_at_100"] >= 0.40
    assert metrics["retrieval_recall_at_100"] == metrics["validation_recall_at_100"]

    # Verify created files
    assert (output_dir / "user_tower").exists()
    assert (output_dir / "item_tower").exists()
    assert (output_dir / "vocabularies.json").exists()
    assert (output_dir / "seen_items.json").exists()
    assert (output_dir / "split_manifest.json").exists()
    assert (output_dir / "metrics.json").exists()

    # Verify split manifest integrity
    manifest = json.loads((output_dir / "split_manifest.json").read_text())
    assert manifest["train_end_timestamp"] < manifest["validation_end_timestamp"] <= manifest["test_start_timestamp"]
    assert manifest["train_interactions"] > 0
    assert manifest["validation_interactions"] > 0
    assert manifest["test_interactions"] > 0


def test_train_retrieval_threshold_failure_raises_value_error(tmp_path: Path):
    """FEAT-RETR-01: Verifies that failing to meet the minimum validation recall threshold raises ValueError."""
    ratings_path = Path("data/raw/demo_ratings.csv")
    movies_path = Path("data/raw/demo_movies.csv")
    output_dir = tmp_path / "artifacts" / "retrieval_fail"

    with pytest.raises(ValueError, match="does not meet the minimum threshold"):
        train_and_export(
            ratings_path=ratings_path,
            output_dir=output_dir,
            movies_path=movies_path,
            epochs=1,
            min_validation_recall=1.01,  # Impossible threshold
        )


def test_faiss_index_build_and_search_accuracy(tmp_path: Path):
    """FEAT-RETR-03: Verifies FAISS IndexFlatIP construction, cosine similarity match, and score monotonicity."""
    index_dir = tmp_path / "index"
    index_dir.mkdir(parents=True, exist_ok=True)

    dim = 64
    count = 200
    rng = np.random.default_rng(42)
    raw_vecs = rng.standard_normal((count, dim)).astype("float32")
    normalized = raw_vecs / np.linalg.norm(raw_vecs, axis=1, keepdims=True)

    index = faiss.IndexFlatIP(dim)
    index.add(normalized)
    assert index.ntotal == count

    # Query with the exact first vector
    query = normalized[0:1]
    scores, indices = index.search(query, 50)

    # Top match must be itself (index 0) with score ~ 1.0
    assert indices[0, 0] == 0
    assert scores[0, 0] == pytest.approx(1.0, abs=1e-5)

    # Verify score monotonicity (scores non-increasing)
    for i in range(len(scores[0]) - 1):
        assert scores[0, i] >= scores[0, i + 1]


def test_faiss_query_latency_strictly_under_5ms():
    """FEAT-RETR-03: Verifies FAISS top-100 candidate retrieval satisfies the < 5ms latency SLA."""
    index_file = Path("artifacts/index/items.faiss")
    if not index_file.exists():
        pytest.skip("artifacts/index/items.faiss not yet built")

    index = faiss.read_index(str(index_file))
    dim = index.d
    k = min(100, index.ntotal)

    rng = np.random.default_rng(123)
    trials = 150
    test_queries = rng.standard_normal((trials, dim), dtype="float32")
    test_queries /= np.linalg.norm(test_queries, axis=1, keepdims=True)

    latencies = []
    for i in range(trials):
        q = test_queries[i : i + 1]
        t0 = time.perf_counter()
        index.search(q, k)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    p99 = float(np.percentile(latencies, 99))

    assert p99 < 5.0, f"FAISS p99 latency {p99:.3f}ms exceeded 5.0ms SLA"
    assert p50 < 1.0, f"FAISS p50 latency {p50:.3f}ms suspiciously high"


def test_build_metadata_and_embedding_verification(tmp_path: Path):
    """FEAT-RETR-02: Verifies metadata generation matches item IDs and validates item embeddings."""
    movies_path = Path("data/raw/demo_movies.csv")
    item_ids = ["1", "2", "3", "5"]
    item_ids_path = tmp_path / "item_ids.json"
    item_ids_path.write_text(json.dumps(item_ids))
    output_path = tmp_path / "item_metadata.json"

    # Also create a dummy normalized float32 embeddings file to verify validation
    dummy_embeddings = np.ones((len(item_ids), 64), dtype="float32")
    dummy_embeddings /= np.linalg.norm(dummy_embeddings, axis=1, keepdims=True)
    np.save(tmp_path / "item_embeddings.npy", dummy_embeddings)

    rows = build_metadata(movies_path, item_ids_path, output_path)

    assert output_path.exists()
    assert len(rows) > 0
    row_ids = {r["movieId"] for r in rows}
    assert row_ids.issubset(set(item_ids))

    for r in rows:
        assert "movieId" in r
        assert "categories" in r
        assert isinstance(r["categories"], list)


def test_build_faiss_index_empty_catalog_raises_value_error(tmp_path: Path):
    """FEAT-RETR-03: Verifies build_faiss_index rejects empty item vocabulary with ValueError."""
    model_dir = tmp_path / "retrieval"
    model_dir.mkdir(parents=True, exist_ok=True)
    item_tower = ItemTower(["i1"], {"i1": "Action"}, embedding_dim=64)
    export_tower(item_tower, model_dir / "item_tower")
    (model_dir / "vocabularies.json").write_text(
        json.dumps({"users": ["u1"], "items": [], "genres": {}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="item vocabulary is empty"):
        build_faiss_index(model_dir=model_dir, output_dir=tmp_path / "index", trials=5)


@pytest.mark.parametrize("invalid_trials", [0, -1])
def test_build_faiss_index_non_positive_trials_raises_value_error(tmp_path: Path, invalid_trials: int):
    """FEAT-RETR-03: Verifies build_faiss_index rejects non-positive trials with ValueError."""
    model_dir = tmp_path / "retrieval"
    model_dir.mkdir(parents=True, exist_ok=True)
    item_tower = ItemTower(["i1"], {"i1": "Action"}, embedding_dim=64)
    export_tower(item_tower, model_dir / "item_tower")
    (model_dir / "vocabularies.json").write_text(
        json.dumps({"users": ["u1"], "items": ["i1"], "genres": {"i1": "Action"}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="trials must be at least 1"):
        build_faiss_index(model_dir=model_dir, output_dir=tmp_path / "index", trials=invalid_trials)
