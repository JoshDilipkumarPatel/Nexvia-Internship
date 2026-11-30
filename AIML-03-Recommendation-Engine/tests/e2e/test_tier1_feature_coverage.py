"""Tier 1: Feature Coverage (35 isolated tests, 5 per requirement area R1 through R7)."""
from __future__ import annotations

import importlib
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
from fastapi.testclient import TestClient
from pydantic import ValidationError

from recommender.data import chronological_split, implicit_positive
from recommender.evaluation.compare_variants import evaluate
from recommender.evaluation.metrics import ctr, ndcg_at_k, recall_at_k
from recommender.models.ranker import build_dcn
from recommender.models.retrieval import ItemTower, UserTower
from recommender.ranking_features import FeatureState, candidate_features, point_in_time_examples
from recommender.service.app import Event, RecommendationResponse, app
import recommender.service.app as app_module
from recommender.service.cache import RecommendationCache
from recommender.service.experiment import assign_variant
from recommender.service.recommender import TwoStageRecommender
from recommender.serving_artifacts import export_tower
from recommender.training.candidate_examples import CandidateScorer, candidate_ranking_examples


# ===========================================================================
# Requirement Area R1: Data Pipeline and Feature Engineering (5 Tests)
# ===========================================================================

def test_r1_feat01_dataset_ingestion_schema(demo_ratings_df: pd.DataFrame):
    """FEAT-DATA-01: Verifies dataset schema, columns, non-null values, and data types."""
    required_columns = {"userId", "movieId", "rating", "timestamp"}
    assert required_columns.issubset(set(demo_ratings_df.columns)), f"Missing columns: {required_columns - set(demo_ratings_df.columns)}"
    assert len(demo_ratings_df) > 0, "Dataset must not be empty"
    assert demo_ratings_df["userId"].notnull().all(), "userId contains nulls"
    assert demo_ratings_df["movieId"].notnull().all(), "movieId contains nulls"
    assert demo_ratings_df["rating"].between(0.5, 5.0).all(), "Ratings out of expected range [0.5, 5.0]"
    assert (demo_ratings_df["timestamp"] > 0).all(), "Timestamps must be positive"


def test_r1_feat02_chronological_split_strict_ordering():
    """FEAT-DATA-02: Verifies chronological split partitions strictly by time with zero leakage."""
    n = 100
    df = pd.DataFrame({
        "userId": np.random.randint(1, 10, n),
        "movieId": np.random.randint(1, 20, n),
        "rating": [4.0] * n,
        "timestamp": np.arange(1000, 1000 + n),
    })
    train, val, test = chronological_split(df, validation_fraction=0.1, test_fraction=0.2)
    assert len(train) == 70
    assert len(val) == 10
    assert len(test) == 20
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()


def test_r1_feat02_split_manifest_generation(tmp_path: Path):
    """FEAT-DATA-02: Verifies train_and_export writes split_manifest.json matching chronological_split."""
    from recommender.training.train_retrieval import train_and_export

    n = 60
    df = pd.DataFrame({
        "userId": np.tile(np.arange(1, 7), 10),
        "movieId": np.tile(np.arange(1, 13), 5),
        "rating": [5.0] * n,
        "timestamp": np.arange(1000, 1000 + n),
    })
    movies = pd.DataFrame({
        "movieId": np.arange(1, 13),
        "genres": ["Action" if i % 2 == 0 else "Drama" for i in range(1, 13)],
    })
    ratings_csv = tmp_path / "ratings.csv"
    movies_csv = tmp_path / "movies.csv"
    out_dir = tmp_path / "retrieval"
    df.to_csv(ratings_csv, index=False)
    movies.to_csv(movies_csv, index=False)

    train_and_export(
        ratings_path=ratings_csv,
        output_dir=out_dir,
        movies_path=movies_csv,
        epochs=1,
        batch_size=16,
        embedding_dim=16,
        min_validation_recall=0.0,
    )
    manifest_path = out_dir / "split_manifest.json"
    assert manifest_path.exists()
    loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
    train, val, test = chronological_split(df, validation_fraction=0.1, test_fraction=0.2)

    assert loaded["train_end_timestamp"] == int(train["timestamp"].max())
    assert loaded["validation_end_timestamp"] == int(val["timestamp"].max())
    assert loaded["test_start_timestamp"] == int(test["timestamp"].min())
    assert loaded["train_end_timestamp"] < loaded["validation_end_timestamp"] <= loaded["test_start_timestamp"]
    assert loaded["train_interactions"] == len(train)
    assert loaded["validation_interactions"] == len(val)
    assert loaded["test_interactions"] == len(test)


def test_r1_feat03_point_in_time_feature_no_future_leakage():
    """FEAT-DATA-03: Verifies feature counts evaluate strictly before event time."""
    ratings = pd.DataFrame({
        "userId": [1, 1, 1],
        "movieId": [10, 20, 30],
        "rating": [5.0, 5.0, 5.0],
        "timestamp": [100, 200, 300],
    })
    scores = np.array([0.5, 0.6, 0.7], dtype="float32")
    features, labels, state = point_in_time_examples(ratings, scores)
    # Event 0: user count prior = 0 -> log1p(0) == 0.0
    assert features[0, 0] == pytest.approx(0.0)
    # Event 1: user count prior = 1 -> log1p(1) == math.log(2)
    assert features[1, 0] == pytest.approx(math.log1p(1.0))
    # Event 2: user count prior = 2 -> log1p(2) == math.log(3)
    assert features[2, 0] == pytest.approx(math.log1p(2.0))


def test_r1_implicit_positive_thresholding():
    """FEAT-DATA-01: Verifies implicit positive filter excludes interactions below minimum rating."""
    df = pd.DataFrame({
        "userId": [1, 1, 2, 2, 3],
        "movieId": [10, 20, 10, 30, 40],
        "rating": [1.0, 3.5, 4.0, 4.5, 5.0],
        "timestamp": [1, 2, 3, 4, 5],
    })
    positives = implicit_positive(df, minimum_rating=4.0)
    assert len(positives) == 3
    assert set(positives["movieId"]) == {10, 30, 40}
    assert (positives["rating"] >= 4.0).all()


# ===========================================================================
# Requirement Area R2: Two-Tower Retrieval and Vector Indexing (5 Tests)
# ===========================================================================

def test_r2_feat01_user_tower_embedding_shape_and_norm():
    """FEAT-RETR-01: Verifies UserTower produces 64-dim float32 L2-normalized embeddings."""
    users = ["user_1", "user_2", "user_3"]
    user_tower = UserTower(users, embedding_dim=64)
    embeddings = user_tower(tf.constant(["user_1", "user_2"]))
    assert embeddings.shape == (2, 64)
    assert embeddings.dtype == tf.float32
    norms = tf.norm(embeddings, axis=1).numpy()
    np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-5)


def test_r2_feat01_item_tower_with_genre_embedding():
    """FEAT-RETR-01: Verifies ItemTower integrates item ID and category signals into normalized 64-dim vector."""
    items = ["10", "20", "30"]
    genres = {"10": "Action", "20": "Comedy", "30": "Drama"}
    item_tower = ItemTower(items, genres, embedding_dim=64)
    embeddings = item_tower(tf.constant(["10", "20"]))
    assert embeddings.shape == (2, 64)
    norms = tf.norm(embeddings, axis=1).numpy()
    np.testing.assert_allclose(norms, [1.0, 1.0], atol=1e-5)


def test_r2_feat02_item_embedding_export_contract(tmp_path: Path):
    """FEAT-RETR-02: Verifies SavedModel export wrapper provides explicit 'serve' signature."""
    items = ["1", "2"]
    tower = ItemTower(items, {"1": "Action", "2": "Action"})
    export_path = tmp_path / "item_tower_export"
    export_tower(tower, export_path)
    loaded = tf.saved_model.load(str(export_path))
    assert "serve" in loaded.signatures
    out = loaded.signatures["serve"](ids=tf.constant(["1"]))
    assert "embedding" in out
    assert out["embedding"].shape == (1, 64)


def test_r2_feat03_faiss_index_build_and_query_latency(session_artifacts: Path, tmp_path: Path):
    """FEAT-RETR-03: Verifies build_faiss_index exports IndexFlatIP, embeddings, and passes < 5ms latency."""
    from recommender.indexing.build_faiss import build_faiss_index

    index_out = tmp_path / "index"
    stats = build_faiss_index(
        model_dir=session_artifacts / "retrieval",
        output_dir=index_out,
        trials=20,
        max_latency_ms=5.0,
    )
    assert (index_out / "items.faiss").exists()
    assert (index_out / "item_ids.json").exists()
    assert (index_out / "item_embeddings.npy").exists()
    assert (index_out / "latency_benchmark.json").exists()
    assert stats["ntotal"] == 50
    assert stats["dim"] == 64
    assert stats["p99_ms"] < 5.0

    index = faiss.read_index(str(index_out / "items.faiss"))
    embeddings = np.load(index_out / "item_embeddings.npy")
    norms = np.linalg.norm(embeddings, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    scores, indices = index.search(embeddings[0:1], 50)
    assert indices[0, 0] == 0
    assert scores[0, 0] == pytest.approx(1.0, abs=1e-4)


def test_r2_seen_item_exclusion_from_candidates(session_artifacts: Path):
    """FEAT-RETR-03: Verifies that items in user training history are strictly excluded from candidates."""
    engine = TwoStageRecommender(session_artifacts)
    user_id = "1"
    seen = engine.seen_items.get(user_id, set())
    assert len(seen) > 0, "Test fixture requires at least one seen item for user 1"
    candidates = engine.candidates(user_id, count=20)
    candidate_ids = {item_id for item_id, _ in candidates}
    assert candidate_ids.isdisjoint(seen), f"Seen items {candidate_ids & seen} leaked into candidate recommendations"


# ===========================================================================
# Requirement Area R3: Deep Ranking Model (5 Tests)
# ===========================================================================

def test_r3_feat01_candidate_ranking_negative_sampling(session_artifacts: Path):
    """FEAT-RANK-01: Verifies candidate ranking example generation with hard negative sampling."""
    scorer = CandidateScorer(session_artifacts)
    ratings = pd.DataFrame({
        "userId": ["1", "1"],
        "movieId": ["4", "5"],
        "rating": [5.0, 5.0],
        "timestamp": [1700000001, 1700000002],
    })
    x, y, state, diag = candidate_ranking_examples(ratings, scorer, hard_negatives=7)
    assert x.shape == (16, 4)
    assert len(y) == 16
    assert int((y == 1.0).sum()) == 2
    assert int((y == 0.0).sum()) == 14
    assert diag["eligible_positives"] == 2
    assert diag["retrieved_positives"] == 2
    assert diag["candidate_recall"] == pytest.approx(1.0)


def test_r3_feat01_candidate_recall_diagnostics(session_artifacts: Path):
    """FEAT-RANK-01: Verifies candidate_ranking_examples recall calculation, seen-item filtering, and ratios."""
    scorer = CandidateScorer(session_artifacts)

    # 1. Retrieved positive + duplicate already-seen positive excluded
    df_hit = pd.DataFrame({
        "userId": ["1", "1"],
        "movieId": ["4", "4"],
        "rating": [5.0, 5.0],
        "timestamp": [1700000001, 1700000002],
    })
    _, _, _, diag_hit = candidate_ranking_examples(df_hit, scorer, hard_negatives=7)
    assert diag_hit["eligible_positives"] == 1
    assert diag_hit["retrieved_positives"] == 1
    assert diag_hit["candidate_recall"] == pytest.approx(1.0)

    # 2. Rating < 4.0 yields 0 eligible positives and 0.0 recall
    df_neg = pd.DataFrame({
        "userId": ["1"],
        "movieId": ["5"],
        "rating": [2.0],
        "timestamp": [1700000001],
    })
    _, _, _, diag_neg = candidate_ranking_examples(df_neg, scorer, hard_negatives=7)
    assert diag_neg["eligible_positives"] == 0
    assert diag_neg["retrieved_positives"] == 0
    assert diag_neg["candidate_recall"] == pytest.approx(0.0)

    # 3. Partial retrieval (8 of 50 items) preserves exact retrieved/eligible ratio
    df_multi = pd.DataFrame({
        "userId": ["1"] * 5,
        "movieId": ["4", "5", "6", "7", "8"],
        "rating": [5.0] * 5,
        "timestamp": [1700000001, 1700000002, 1700000003, 1700000004, 1700000005],
    })
    _, _, _, diag_partial = candidate_ranking_examples(df_multi, scorer, hard_negatives=1)
    assert diag_partial["eligible_positives"] == 5
    assert 0 <= diag_partial["retrieved_positives"] <= 5
    assert diag_partial["candidate_recall"] == pytest.approx(
        diag_partial["retrieved_positives"] / diag_partial["eligible_positives"]
    )


def test_r3_feat02_dcn_v2_architecture_and_probability():
    """FEAT-RANK-02: Verifies DCN-v2 model produces calibrated probabilities in [0.0, 1.0]."""
    dcn = build_dcn(feature_count=4)
    dummy_input = tf.constant([
        [0.0, 0.0, 0.5, 0.8],
        [1.5, 2.3, 0.9, -0.2],
        [3.0, 5.0, 0.1, 0.95],
    ], dtype=tf.float32)
    preds = dcn(dummy_input).numpy()
    assert preds.shape == (3, 1)
    assert (preds >= 0.0).all() and (preds <= 1.0).all()


def test_r3_feat04_candidate_rescoring_ordering(session_artifacts: Path):
    """FEAT-RANK-04: Verifies candidate re-scoring re-orders candidate list by click probability."""
    engine = TwoStageRecommender(session_artifacts)
    candidates = [("10", 0.4), ("20", 0.8), ("30", 0.1), ("40", 0.9)]
    ranked = engine.rank("1", candidates, variant="treatment", force_ranker=True)
    assert len(ranked) == 4
    scores = [item["score"] for item in ranked]
    # Verify strictly descending order
    assert scores == sorted(scores, reverse=True)


def test_r3_shadow_ranker_policy_preserves_control(session_artifacts: Path, tmp_path: Path):
    """FEAT-RANK-04: Verifies unpromoted (shadow) ranker preserves original retrieval ordering."""
    shadow_dir = tmp_path / "shadow_bundle"
    shutil.copytree(session_artifacts, shadow_dir)
    (shadow_dir / "ranker" / "ranking_policy.json").write_text(
        json.dumps({"status": "shadow", "reason": "Shadow mode verification"})
    )
    engine = TwoStageRecommender(shadow_dir)
    assert engine.ranking_policy.get("status") == "shadow"
    candidates = [("10", 0.9), ("20", 0.8), ("30", 0.5)]
    ranked = engine.rank("1", candidates, variant="treatment", force_ranker=False)
    # Must preserve initial retrieval candidate order
    assert [item["item_id"] for item in ranked] == ["10", "20", "30"]


# ===========================================================================
# Requirement Area R4: Cold-Start Handling and Caching (5 Tests)
# ===========================================================================

def test_r4_feat01_cold_start_popularity_fallback_for_unknown_user(test_client: TestClient):
    """FEAT-COLD-01: Verifies unknown user receives popularity fallback with monotonic scores."""
    response = test_client.get("/v1/recommendations/unknown_user_99999?limit=5")
    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "popularity_fallback"
    assert len(payload["items"]) == 5
    scores = [item["score"] for item in payload["items"]]
    assert scores == [1.0, 0.5, 0.333333, 0.25, 0.2]


def test_r4_feat02_cold_start_content_genre_fallback(test_client: TestClient, session_artifacts: Path, monkeypatch: pytest.MonkeyPatch):
    """FEAT-COLD-02: Verifies cold start with category preference returns content fallback matching genre."""
    test_engine = TwoStageRecommender(session_artifacts)
    monkeypatch.setattr(app_module, "engine", test_engine)
    response = test_client.get("/v1/recommendations/unknown_user_99999?limit=5&categories=Comedy")
    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "content_fallback"
    for item in payload["items"]:
        item_id = item["item_id"]
        assert "Comedy" in test_engine.item_categories.get(item_id, set())


def test_r4_feat03_cache_set_and_get_hit(local_ttl_cache: RecommendationCache):
    """FEAT-CASH-01: Verifies cache stores and retrieves recommendation payload in < 2ms."""
    key = "rec:test:user123:5"
    payload = {"user_id": "user123", "items": [{"item_id": "1", "score": 0.9}]}
    local_ttl_cache.set(key, payload)

    start = time.perf_counter()
    retrieved = local_ttl_cache.get(key)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert elapsed_ms < 2.0
    assert retrieved == payload


def test_r4_feat03_cache_ttl_expiration():
    """FEAT-CASH-01: Verifies cache entry evicts after TTL expires."""
    cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=1)
    cache.set("ephemeral_key", {"data": 123})
    assert cache.get("ephemeral_key") == {"data": 123}
    time.sleep(1.05)
    assert cache.get("ephemeral_key") is None


def test_r4_feat04_circuit_breaker_resilient_fallback(
    test_client: TestClient, session_artifacts: Path, monkeypatch: pytest.MonkeyPatch
):
    """FEAT-CASH-02: Verifies circuit breaker trips on slow inference (>30ms/40ms) and serves fallback_used=True."""
    cb_mod = importlib.import_module("recommender.service.circuit_breaker")
    assert cb_mod is not None

    test_engine = TwoStageRecommender(session_artifacts)
    orig_candidates = test_engine.candidates
    call_count = 0

    def slow_candidates(user_id: str, count: int):
        nonlocal call_count
        call_count += 1
        time.sleep(0.05)  # 50ms > 30ms/40ms circuit breaker latency budget
        return orig_candidates(user_id, count)

    monkeypatch.setattr(test_engine, "candidates", slow_candidates)
    monkeypatch.setattr(app_module, "engine", test_engine)

    # 1. Slow inference trips the circuit breaker and returns resilient fallback
    res1 = test_client.get("/v1/recommendations/1?limit=5")
    assert res1.status_code == 200
    payload1 = res1.json()
    assert payload1.get("fallback_used") is True
    assert payload1["source"] in {"popularity_fallback", "content_fallback"}

    # 2. Subsequent uncached request fast-fails without re-invoking slow candidates()
    calls_after_trip = call_count
    start = time.perf_counter()
    res2 = test_client.get("/v1/recommendations/2?limit=5")
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert res2.status_code == 200
    payload2 = res2.json()
    assert payload2.get("fallback_used") is True
    assert elapsed_ms < 10.0
    assert call_count == calls_after_trip


# ===========================================================================
# Requirement Area R5: Model Serving, Orchestration, and A/B Testing (5 Tests)
# ===========================================================================

def test_r5_feat01_triton_config_contract_validation():
    """FEAT-SERV-01: Verifies Triton config.pbtxt and exported SavedModel 'serve' signatures match."""
    user_config_path = Path("triton/model_repository/retrieval_user/config.pbtxt")
    ranker_config_path = Path("triton/model_repository/dcn_ranker/config.pbtxt")

    assert user_config_path.exists()
    assert ranker_config_path.exists()

    user_cfg = user_config_path.read_text(encoding="utf-8")
    assert 'name: "ids"' in user_cfg and "TYPE_STRING" in user_cfg
    assert 'name: "embedding"' in user_cfg and "TYPE_FP32" in user_cfg and "dims: [ 64 ]" in user_cfg

    ranker_cfg = ranker_config_path.read_text(encoding="utf-8")
    assert 'name: "features"' in ranker_cfg and "TYPE_FP32" in ranker_cfg and "dims: [ 4 ]" in ranker_cfg
    assert 'name: "click_probability"' in ranker_cfg and "TYPE_FP32" in ranker_cfg and "dims: [ 1 ]" in ranker_cfg

    user_saved = tf.saved_model.load("triton/model_repository/retrieval_user/1/model.savedmodel")
    assert "serve" in user_saved.signatures
    user_fn = user_saved.signatures["serve"]
    user_in = user_fn.structured_input_signature[1]
    assert "ids" in user_in and user_in["ids"].dtype == tf.string and user_in["ids"].shape.as_list() == [None]
    assert "embedding" in user_fn.structured_outputs
    assert user_fn.structured_outputs["embedding"].dtype == tf.float32
    assert user_fn.structured_outputs["embedding"].shape.as_list() == [None, 64]
    user_out = user_fn(ids=tf.constant(["1"]))
    assert user_out["embedding"].shape == (1, 64)

    ranker_saved = tf.saved_model.load("triton/model_repository/dcn_ranker/1/model.savedmodel")
    assert "serve" in ranker_saved.signatures
    ranker_fn = ranker_saved.signatures["serve"]
    ranker_in = ranker_fn.structured_input_signature[1]
    assert "features" in ranker_in and ranker_in["features"].dtype == tf.float32 and ranker_in["features"].shape.as_list() == [None, 4]
    assert "click_probability" in ranker_fn.structured_outputs
    assert ranker_fn.structured_outputs["click_probability"].dtype == tf.float32
    assert ranker_fn.structured_outputs["click_probability"].shape.as_list() == [None, 1]
    ranker_out = ranker_fn(features=tf.constant([[0.5, 1.0, 0.9, 0.8]], dtype=tf.float32))
    assert ranker_out["click_probability"].shape == (1, 1)


def test_r5_feat02_api_healthz_endpoint(test_client: TestClient):
    """FEAT-SERV-02: Verifies /healthz endpoint schema and status."""
    res = test_client.get("/healthz")
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert "model_version" in data
    assert "faiss_loaded" in data
    assert "ranker_status" in data


def test_r5_feat02_api_recommendation_response_contract(
    test_client: TestClient, session_artifacts: Path, monkeypatch: pytest.MonkeyPatch
):
    """FEAT-SERV-02: Verifies recommendation endpoint returns complete RecommendationResponse schema."""
    monkeypatch.setattr(app_module, "engine", TwoStageRecommender(session_artifacts))
    res = test_client.get("/v1/recommendations/1?limit=10")
    assert res.status_code == 200
    payload = res.json()
    assert "request_id" in payload
    assert payload["user_id"] == "1"
    assert payload["variant"] in {"control", "treatment"}
    assert payload["source"] in {"model", "popularity_fallback", "content_fallback"}
    assert len(payload["items"]) == 10
    assert all("item_id" in item and "score" in item for item in payload["items"])


def test_r5_feat03_airflow_dag_integrity():
    """FEAT-ORCH-01: Verifies Airflow retraining DAG loads with correct task dependencies and 9 tasks."""
    from airflow.dags.recommender_retraining import dag

    assert dag.dag_id == "recommender_retraining"
    assert len(dag.tasks) == 9
    task_ids = {t.task_id for t in dag.tasks}
    expected = {
        "build_features", "train_retrieval", "build_faiss_index", "build_content_metadata",
        "train_ranker", "verify_artifacts", "score_control", "score_treatment", "promotion_gate",
    }
    assert task_ids == expected


def test_r5_feat04_ab_traffic_router_distribution():
    """FEAT-ABTS-01: Verifies deterministic SHA-256 A/B router splits users ~50/50."""
    n_users = 1000
    variants = [assign_variant(f"user_{i}") for i in range(n_users)]
    treatment_count = sum(1 for v in variants if v == "treatment")
    control_count = sum(1 for v in variants if v == "control")

    assert treatment_count + control_count == n_users
    # Expect between 45% and 55% treatment
    assert 450 <= treatment_count <= 550, f"Unbalanced A/B split: {treatment_count}/{n_users}"


# ===========================================================================
# Requirement Area R6: Production MLE Quality & Promotion Gates (5 Tests)
# ===========================================================================

def test_r6_feat01_data_and_prediction_contracts_pydantic():
    """FEAT-MLEQ-01: Verifies Pydantic strict validation of RecommendationResponse and Event."""
    # Valid RecommendationResponse
    valid_resp = RecommendationResponse(
        request_id="abc-123",
        user_id="u1",
        variant="treatment",
        model_version="v1",
        source="model",
        items=[{"item_id": "10", "score": 0.95}],
    )
    assert valid_resp.variant == "treatment"

    # Invalid variant raises ValidationError
    with pytest.raises(ValidationError):
        RecommendationResponse(
            request_id="abc-123",
            user_id="u1",
            variant="invalid_variant",  # type: ignore
            model_version="v1",
            source="model",
            items=[],
        )


def test_r6_feat02_compare_variants_promotion_success(tmp_path: Path):
    """FEAT-MLEQ-02: Verifies compare_variants CLI promotes ranking_policy.json when treatment outperforms control."""
    control_file = tmp_path / "control.jsonl"
    treatment_file = tmp_path / "treatment.jsonl"
    policy_file = tmp_path / "ranking_policy.json"

    control_file.write_text(json.dumps({"recommended": ["2", "3"], "relevant": ["1", "2"]}) + "\n")
    treatment_file.write_text(json.dumps({"recommended": ["1", "2"], "relevant": ["1", "2"]}) + "\n")
    policy_file.write_text(json.dumps({"status": "shadow"}))

    proc = subprocess.run(
        [
            sys.executable, "-m", "recommender.evaluation.compare_variants",
            "--control", str(control_file),
            "--treatment", str(treatment_file),
            "--k", "2",
            "--policy", str(policy_file),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"compare_variants failed unexpectedly: {proc.stderr}"
    report = json.loads(proc.stdout)
    assert report["promotion_passed"] is True
    assert report["deltas"]["recall_delta"] > 0.0
    policy = json.loads(policy_file.read_text(encoding="utf-8"))
    assert policy["status"] == "promoted"


def test_r6_feat02_compare_variants_promotion_failure_on_regression(tmp_path: Path):
    """FEAT-MLEQ-02: Verifies compare_variants CLI exits non-zero and preserves shadow policy on regression."""
    control_file = tmp_path / "control.jsonl"
    treatment_file = tmp_path / "treatment.jsonl"
    policy_file = tmp_path / "ranking_policy.json"

    control_file.write_text(json.dumps({"recommended": ["1", "2"], "relevant": ["1"]}) + "\n")
    treatment_file.write_text(json.dumps({"recommended": ["2", "3"], "relevant": ["1"]}) + "\n")
    policy_file.write_text(json.dumps({"status": "shadow"}))

    proc = subprocess.run(
        [
            sys.executable, "-m", "recommender.evaluation.compare_variants",
            "--control", str(control_file),
            "--treatment", str(treatment_file),
            "--k", "2",
            "--policy", str(policy_file),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Treatment failed offline promotion gate" in proc.stderr
    report = json.loads(proc.stdout)
    assert report["promotion_passed"] is False
    assert report["deltas"]["ndcg_delta"] < 0.0
    policy = json.loads(policy_file.read_text(encoding="utf-8"))
    assert policy["status"] == "shadow"


def test_r6_feat02_verify_artifacts_pass_on_complete_bundle(session_artifacts: Path):
    """FEAT-MLEQ-01: Verifies scripts/verify_artifacts.py passes (exit code 0) on complete bundle."""
    proc = subprocess.run(
        [sys.executable, "scripts/verify_artifacts.py", "--artifacts", str(session_artifacts)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Artifact verification failed: {proc.stderr}"
    output = json.loads(proc.stdout)
    assert output["status"] == "valid"
    assert output["ranker_status"] == "promoted"


def test_r6_feat03_drift_observability_psi_and_distribution():
    """FEAT-MLEQ-03: Verifies PSI drift detection distinguishes stable (<0.1) vs shifted (>=0.25) distributions."""
    drift_mod = importlib.import_module("recommender.evaluation.drift")
    rng = np.random.default_rng(7)
    reference_scores = rng.uniform(0.1, 0.9, size=500)
    stable_scores = rng.uniform(0.1, 0.9, size=500)
    shifted_scores = np.clip(rng.normal(0.88, 0.05, size=500), 0.0, 1.0)

    psi_stable = drift_mod.population_stability_index(reference_scores, stable_scores)
    psi_shifted = drift_mod.population_stability_index(reference_scores, shifted_scores)
    assert psi_stable < 0.1
    assert psi_shifted >= 0.25


# ===========================================================================
# Requirement Area R7: Submission Deliverables (5 Tests)
# ===========================================================================

def test_r7_feat01_web_landing_page_served(test_client: TestClient):
    """FEAT-DELV-01: Verifies interactive web demo landing page is served with HTTP 200."""
    res = test_client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    assert "Two stage recommendation engine" in res.text


def test_r7_feat01_web_static_assets_mounted(test_client: TestClient):
    """FEAT-DELV-01: Verifies CSS and JS demo assets are mounted and accessible."""
    css_res = test_client.get("/static/styles.css")
    assert css_res.status_code == 200

    js_res = test_client.get("/static/app.js")
    assert js_res.status_code == 200


def test_r7_feat02_documentation_files_exist_and_non_empty():
    """FEAT-DELV-02: Verifies all required engineering documentation files exist and are non-empty."""
    required_docs = [
        "README.md",
        "docs/architecture.md",
        "docs/api.md",
        "docs/data.md",
        "docs/experiments.md",
        "docs/results.md",
        "docs/demo_runbook.md",
        "docs/final_presentation.md",
        "docs/ml_adoption_report.md",
    ]
    for doc in required_docs:
        p = Path(doc)
        assert p.exists(), f"Missing doc: {doc}"
        assert p.stat().st_size > 100, f"Doc {doc} too small or empty"

    adoption_report = Path("docs/ml_adoption_report.md").read_text(encoding="utf-8")
    assert "Category-Stratified Popularity Baseline" in adoption_report
    assert "Recall@100" in adoption_report
    assert "45 ms" in adoption_report


def test_r7_feat03_presentation_slides_deliverable_exists():
    """FEAT-DELV-03: Verifies final 10-minute presentation deck deliverable exists and has valid size."""
    pptx_path = Path("deliverables/Recommendation_Engine_Final_Presentation_v3.pptx")
    assert pptx_path.exists(), f"Missing presentation deliverable: {pptx_path}"
    assert pptx_path.stat().st_size > 50_000, f"Presentation file suspiciously small: {pptx_path.stat().st_size} bytes"


def test_r7_feat03_reflection_template_exists():
    """FEAT-DELV-03: Verifies reflection write-up template exists with required reflection prompts."""
    path = Path("docs/reflection_template.md")
    assert path.exists()
    content = path.read_text(encoding="utf-8")
    assert "lessons learned" in content.lower() or "ownership" in content.lower() or "architecture" in content.lower()
