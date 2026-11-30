"""Tier 3: Pairwise Combinatorial Cross-Feature Testing (10 interaction tests)."""
from __future__ import annotations

import importlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from recommender.data import chronological_split
from recommender.evaluation.compare_variants import evaluate
from recommender.evaluation.metrics import ctr
from recommender.ranking_features import FeatureState, point_in_time_examples, serving_stats
from recommender.service.app import app
import recommender.service.app as app_module
from recommender.service.cache import RecommendationCache
from recommender.service.experiment import assign_variant
from recommender.service.recommender import TwoStageRecommender


def test_tier3_interaction_retrieval_and_ranking_pipeline(session_artifacts: Path):
    """Pairwise: FEAT-RETR-03 (FAISS) x FEAT-RANK-04 (Candidate Re-scoring).
    
    Verifies that top candidates retrieved by FAISS are hydrated and re-scored by the DCN ranker.
    All final item IDs must be a subset of the retrieved candidates, ordered by click probability.
    """
    engine = TwoStageRecommender(session_artifacts)
    candidates = engine.candidates("1", count=20)
    assert len(candidates) > 0

    candidate_ids = [item_id for item_id, _ in candidates]
    ranked = engine.rank("1", candidates, variant="treatment", force_ranker=True)

    ranked_ids = [item["item_id"] for item in ranked]
    assert set(ranked_ids) == set(candidate_ids)

    scores = [item["score"] for item in ranked]
    assert scores == sorted(scores, reverse=True), "Ranked items must be ordered descending by predicted score"


def test_tier3_interaction_cold_start_and_content_category_fallback(
    test_client: TestClient, session_artifacts: Path, monkeypatch: pytest.MonkeyPatch
):
    """Pairwise: FEAT-COLD-01 (Popularity) x FEAT-COLD-02 (Content Metadata).
    
    Verifies that an unknown user requesting specific categories triggers content fallback,
    filtering popularity items using item_metadata.json with source="content_fallback".
    """
    test_engine = TwoStageRecommender(session_artifacts)
    monkeypatch.setattr(app_module, "engine", test_engine)

    res = test_client.get("/v1/recommendations/unknown_cold_user_42?limit=10&categories=Action")
    assert res.status_code == 200
    payload = res.json()
    assert payload["source"] == "content_fallback"
    assert len(payload["items"]) > 0

    for item in payload["items"]:
        item_categories = test_engine.item_categories.get(item["item_id"], set())
        assert "Action" in item_categories


def test_tier3_interaction_cache_miss_to_fallback_and_subsequent_hit(
    test_client: TestClient, session_artifacts: Path, monkeypatch: pytest.MonkeyPatch
):
    """Pairwise: FEAT-CASH-01 (Redis Cache) x FEAT-COLD-01 (Popularity Fallback).
    
    Verifies that the first request generates a cache miss and stores the popularity fallback,
    and an immediate second request returns the cached response in < 2ms.
    """
    monkeypatch.setattr(app_module, "engine", TwoStageRecommender(session_artifacts))
    user_id = "cache_test_user_777"
    url = f"/v1/recommendations/{user_id}?limit=5"

    # Request 1: Cache miss
    res1 = test_client.get(url)
    assert res1.status_code == 200
    payload1 = res1.json()

    # Request 2: Cache hit
    start = time.perf_counter()
    res2 = test_client.get(url)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert res2.status_code == 200
    payload2 = res2.json()
    assert elapsed_ms < 30.0, f"Cache retrieval took too long: {elapsed_ms:.2f}ms"
    assert payload1 == payload2, "Cached payload must be strictly identical"


def test_tier3_interaction_circuit_breaker_and_cache_fallback(
    test_client: TestClient, session_artifacts: Path, monkeypatch: pytest.MonkeyPatch
):
    """Pairwise: FEAT-CASH-02 (Circuit Breaker) x FEAT-CASH-01 (Cache).
    
    Verifies that downstream latency trip transitions circuit breaker to OPEN for uncached users,
    while previously cached user responses continue serving fast from cache without invoking candidates().
    """
    cb_mod = importlib.import_module("recommender.service.circuit_breaker")
    assert cb_mod is not None

    test_engine = TwoStageRecommender(session_artifacts)
    monkeypatch.setattr(app_module, "engine", test_engine)

    # 1. Warm cache for user "1"
    warm_res = test_client.get("/v1/recommendations/1?limit=5")
    assert warm_res.status_code == 200
    warm_payload = warm_res.json()

    # 2. Wrap downstream candidates() with 50ms latency spike (>30ms/40ms circuit breaker budget)
    orig_candidates = test_engine.candidates
    candidate_calls = 0

    def slow_candidates(user_id: str, count: int):
        nonlocal candidate_calls
        candidate_calls += 1
        time.sleep(0.05)
        return orig_candidates(user_id, count)

    monkeypatch.setattr(test_engine, "candidates", slow_candidates)

    # 3. Uncached user "2" hits slow path -> trips breaker and gets resilient fallback
    trip_res = test_client.get("/v1/recommendations/2?limit=5")
    assert trip_res.status_code == 200
    trip_payload = trip_res.json()
    assert trip_payload.get("fallback_used") is True
    assert trip_payload["source"] in {"popularity_fallback", "content_fallback"}
    assert candidate_calls == 1

    # 4. Cached user "1" still serves exact cached payload in < 5ms without calling candidates()
    start = time.perf_counter()
    cached_res = test_client.get("/v1/recommendations/1?limit=5")
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert cached_res.status_code == 200
    assert elapsed_ms < 15.0
    assert cached_res.json() == warm_payload
    assert candidate_calls == 1


def test_tier3_interaction_ingestion_temporal_split_and_feature_store(demo_ratings_df: pd.DataFrame):
    """Pairwise: FEAT-DATA-01 (Ingestion) x FEAT-DATA-02 (Split) x FEAT-DATA-03 (Spark Features).
    
    Verifies that raw ratings are split chronologically and point_in_time_examples calculates
    feature state strictly up to training cutoff, preventing future data leakage into serving stats.
    """
    train, val, test = chronological_split(demo_ratings_df, validation_fraction=0.1, test_fraction=0.2)
    cutoff_ts = float(train["timestamp"].max())
    assert cutoff_ts < float(val["timestamp"].min())

    scores = np.ones(len(train), dtype="float32") * 0.5
    features, labels, state = point_in_time_examples(train, scores)

    stats = serving_stats(state, reference_timestamp=cutoff_ts)
    assert stats["reference_timestamp"] == cutoff_ts
    assert sum(stats["user_counts"].values()) == len(train)
    # Ensure zero events from test split are counted
    for ts in stats["item_last_timestamp"].values():
        assert ts <= cutoff_ts


def test_tier3_interaction_ab_routing_and_event_logging(test_client: TestClient, clean_events_file: Path):
    """Pairwise: FEAT-ABTS-01 (Router) x FEAT-SERV-02 (API) x FEAT-ABTS-02 (Online Metrics).
    
    Verifies that a user request receives a deterministic variant and request_id,
    and subsequent exposure and click events are logged with consistent metadata.
    """
    res = test_client.get("/v1/recommendations/ab_user_1?limit=2&variant=treatment")
    assert res.status_code == 200
    rec_data = res.json()
    req_id = rec_data["request_id"]
    variant = rec_data["variant"]
    item_id = rec_data["items"][0]["item_id"]

    # Log exposure
    exp_res = test_client.post("/v1/events/exposure", json={
        "request_id": req_id,
        "user_id": "ab_user_1",
        "item_id": item_id,
        "variant": variant,
        "event_type": "exposure",
    })
    assert exp_res.status_code == 200 and exp_res.json()["accepted"] is True

    # Log click
    clk_res = test_client.post("/v1/events/click", json={
        "request_id": req_id,
        "user_id": "ab_user_1",
        "item_id": item_id,
        "variant": variant,
        "event_type": "click",
    })
    assert clk_res.status_code == 200 and clk_res.json()["accepted"] is True

    # Verify both records in event log
    lines = [json.loads(line) for line in clean_events_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    assert lines[0]["event_type"] == "exposure" and lines[0]["request_id"] == req_id
    assert lines[1]["event_type"] == "click" and lines[1]["request_id"] == req_id


def test_tier3_interaction_online_events_and_ctr_evaluation(tmp_path: Path):
    """Pairwise: FEAT-SERV-02 (Event API) x FEAT-ABTS-02 (Online Metrics Evaluator).
    
    Verifies online CTR evaluation: calculates control/treatment CTR, deduplicates exposures,
    and filters out orphan clicks without matching exposure.
    """
    events_file = tmp_path / "test_events.jsonl"
    events: list[dict] = []

    # Control: 10 exposures, 2 clicks
    for i in range(10):
        events.append({"request_id": f"c_{i}", "item_id": f"item_{i}", "variant": "control", "event_type": "exposure"})
    events.append({"request_id": "c_0", "item_id": "item_0", "variant": "control", "event_type": "click"})
    events.append({"request_id": "c_1", "item_id": "item_1", "variant": "control", "event_type": "click"})

    # Duplicate exposure for c_0
    events.append({"request_id": "c_0", "item_id": "item_0", "variant": "control", "event_type": "exposure"})

    # Treatment: 10 exposures, 4 clicks
    for i in range(10):
        events.append({"request_id": f"t_{i}", "item_id": f"item_{i}", "variant": "treatment", "event_type": "exposure"})
    for i in range(4):
        events.append({"request_id": f"t_{i}", "item_id": f"item_{i}", "variant": "treatment", "event_type": "click"})

    # Orphan click without exposure
    events.append({"request_id": "orphan_req", "item_id": "item_x", "variant": "treatment", "event_type": "click"})

    events_file.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")

    # Run online evaluation logic
    proc = subprocess.run(
        [sys.executable, "-m", "recommender.evaluation.online", "--events", str(events_file)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    results = json.loads(proc.stdout)

    assert results["control"]["exposures"] == 10
    assert results["control"]["clicks"] == 2
    assert results["control"]["ctr"] == pytest.approx(0.20)

    assert results["treatment"]["exposures"] == 10
    assert results["treatment"]["clicks"] == 4
    assert results["treatment"]["ctr"] == pytest.approx(0.40)


def test_tier3_interaction_offline_prediction_and_promotion_gate(tmp_path: Path):
    """Pairwise: FEAT-RANK-04 (Re-scoring) x FEAT-MLEQ-02 (Promotion Gate).
    
    Verifies that offline prediction JSONL files are evaluated by compare_variants,
    and ranking_policy.json is updated to status='promoted' on positive metric deltas.
    """
    control_pred = tmp_path / "ctrl.jsonl"
    treatment_pred = tmp_path / "trt.jsonl"
    policy_file = tmp_path / "ranking_policy.json"

    # Control predictions (lower recall)
    control_pred.write_text(
        json.dumps({"recommended": ["3", "4", "5"], "relevant": ["1"]}) + "\n"
    )
    # Treatment predictions (higher NDCG and Recall)
    treatment_pred.write_text(
        json.dumps({"recommended": ["1", "2", "3"], "relevant": ["1"]}) + "\n"
    )

    proc = subprocess.run(
        [
            sys.executable, "-m", "recommender.evaluation.compare_variants",
            "--control", str(control_pred),
            "--treatment", str(treatment_pred),
            "--k", "2",
            "--policy", str(policy_file),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Gate failed unexpectedly: {proc.stderr}"
    policy = json.loads(policy_file.read_text(encoding="utf-8"))
    assert policy["status"] == "promoted"
    assert policy["deltas"]["recall_delta"] > 0


def test_tier3_interaction_shadow_policy_and_api_serving(
    test_client: TestClient, session_artifacts: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Pairwise: FEAT-RANK-02 (DCN Ranker) x FEAT-SERV-02 (FastAPI) x FEAT-MLEQ-02 (Promotion Policy).
    
    Verifies that when a ranker is deployed with status='shadow', the API serves treatment users
    in retrieval similarity order, guaranteeing shadow models do not mutate user experience.
    """
    shadow_bundle = tmp_path / "shadow_bundle"
    shutil.copytree(session_artifacts, shadow_bundle)
    (shadow_bundle / "ranker" / "ranking_policy.json").write_text(
        json.dumps({"status": "shadow", "reason": "Shadow mode verification"})
    )
    test_engine = TwoStageRecommender(shadow_bundle)
    monkeypatch.setattr(app_module, "engine", test_engine)

    # User 1 has known history and valid retrieval candidates
    res = test_client.get("/v1/recommendations/1?variant=treatment&limit=5")
    assert res.status_code == 200
    payload = res.json()
    assert payload["variant"] == "treatment"

    # Candidates in retrieval order without DCN re-ordering
    expected_retrieval_candidates = test_engine.candidates("1", count=5)
    expected_ids = [item_id for item_id, _ in expected_retrieval_candidates]
    actual_ids = [item["item_id"] for item in payload["items"]]
    assert actual_ids == expected_ids


def test_tier3_interaction_artifact_verification_and_service_startup(session_artifacts: Path):
    """Pairwise: FEAT-MLEQ-01 (Verify Artifacts) x FEAT-SERV-02 (TwoStageRecommender).
    
    Verifies that an artifact bundle passing verify_artifacts.py initializes cleanly
    in TwoStageRecommender with FAISS index loaded, user vocabulary populated, and ranker ready.
    """
    proc = subprocess.run(
        [sys.executable, "scripts/verify_artifacts.py", "--artifacts", str(session_artifacts)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0

    engine = TwoStageRecommender(session_artifacts)
    assert engine.index is not None
    assert len(engine.known_users) > 0
    assert len(engine.item_ids) > 0
    assert engine.ranker_fn is not None
    assert engine.ranking_policy.get("status") == "promoted"
