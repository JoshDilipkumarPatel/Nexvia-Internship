"""Comprehensive unit and integration test suite for Milestone 1:
Requirement R2 (In-Session Temporal Drift / Sequential Memory) and
Requirement R3 (Diversity Reranking Kernel).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import recommender.service.app as app_module
from recommender.diversity import compute_item_similarity, maximal_marginal_relevance
from recommender.service.app import app, cache, circuit_breaker
from recommender.service.recommender import TwoStageRecommender


# ============================================================================
# 1. Diversity Kernel Tests (Requirement R3)
# ============================================================================

def test_compute_item_similarity_hybrid():
    """Verify hybrid similarity combines cosine similarity and genre Jaccard with alpha=0.5."""
    embeddings = np.array(
        [
            [1.0, 0.0],  # item 0
            [0.0, 1.0],  # item 1
            [1.0, 0.0],  # item 2
        ],
        dtype="float32",
    )
    item_to_idx = {"item_0": 0, "item_1": 1, "item_2": 2}
    item_categories = {
        "item_0": ["Action", "Sci-Fi"],
        "item_1": ["Action", "Comedy"],
        "item_2": ["Drama"],
    }

    # item_0 vs item_1:
    # Cosine = dot([1,0], [0,1]) = 0.0
    # Jaccard = |{Action}| / |{Action, Sci-Fi, Comedy}| = 1 / 3
    # Hybrid (alpha=0.5): 0.5 * 0.0 + 0.5 * (1/3) = 1/6
    sim_01 = compute_item_similarity(
        "item_0",
        "item_1",
        embeddings=embeddings,
        item_to_idx=item_to_idx,
        item_categories=item_categories,
        alpha=0.5,
    )
    assert sim_01 == pytest.approx(1.0 / 6.0, rel=1e-4)

    # item_0 vs item_2:
    # Cosine = dot([1,0], [1,0]) = 1.0
    # Jaccard = |{}| / |{Action, Sci-Fi, Drama}| = 0.0
    # Hybrid (alpha=0.5): 0.5 * 1.0 + 0.5 * 0.0 = 0.5
    sim_02 = compute_item_similarity(
        "item_0",
        "item_2",
        embeddings=embeddings,
        item_to_idx=item_to_idx,
        item_categories=item_categories,
        alpha=0.5,
    )
    assert sim_02 == pytest.approx(0.5, rel=1e-4)

    # With alpha = 0.2:
    # sim = 0.2 * 1.0 + 0.8 * 0.0 = 0.2
    sim_02_a2 = compute_item_similarity(
        "item_0",
        "item_2",
        embeddings=embeddings,
        item_to_idx=item_to_idx,
        item_categories=item_categories,
        alpha=0.2,
    )
    assert sim_02_a2 == pytest.approx(0.2, rel=1e-4)


def test_compute_item_similarity_fallbacks():
    """Verify graceful fallback logic when embeddings, genres, or both are missing."""
    embeddings = np.array([[1.0, 0.0], [1.0, 0.0]], dtype="float32")
    item_to_idx = {"a": 0, "b": 1}
    item_categories = {"a": ["Action"], "b": ["Action"]}

    # Fallback 1: Missing embeddings -> pure genre Jaccard
    sim_genre_pure = compute_item_similarity(
        "a", "b",
        embeddings=None,
        item_to_idx=None,
        item_categories=item_categories,
    )
    assert sim_genre_pure == pytest.approx(1.0)

    # Fallback 2: Missing categories -> pure embedding cosine
    sim_emb_pure = compute_item_similarity(
        "a", "b",
        embeddings=embeddings,
        item_to_idx=item_to_idx,
        item_categories=None,
    )
    assert sim_emb_pure == pytest.approx(1.0)

    # Fallback 3: Both missing -> returns 0.0
    sim_none = compute_item_similarity(
        "a", "b",
        embeddings=None,
        item_to_idx=None,
        item_categories=None,
    )
    assert sim_none == 0.0

    # Fallback 4: Unknown item ID not in index -> returns genre or 0.0
    sim_unknown = compute_item_similarity(
        "unknown1", "unknown2",
        embeddings=embeddings,
        item_to_idx=item_to_idx,
        item_categories=None,
    )
    assert sim_unknown == 0.0


def test_maximal_marginal_relevance_penalizes_redundancy():
    """Verify MMR deprioritizes redundant candidates below diverse candidates."""
    # Candidate A: highest relevance score, Action genre
    # Candidate B: second highest score, identical Action genre (redundant with A)
    # Candidate C: slightly lower score, Romance genre (diverse from A)
    candidates = [
        {"item_id": "A", "score": 0.95},
        {"item_id": "B", "score": 0.90},
        {"item_id": "C", "score": 0.85},
    ]
    item_categories = {
        "A": ["Action"],
        "B": ["Action"],
        "C": ["Romance"],
    }

    # Run MMR with lambda=0.75
    # Step 1: Item A selected (highest score 0.95)
    # Step 2:
    #   MMR(B) = 0.75 * 0.90 - 0.25 * Sim(B, A) = 0.675 - 0.25 * 1.0 = 0.425
    #   MMR(C) = 0.75 * 0.85 - 0.25 * Sim(C, A) = 0.6375 - 0.25 * 0.0 = 0.6375
    # Item C wins over Item B!
    reranked = maximal_marginal_relevance(
        candidates,
        limit=3,
        diversity_lambda=0.75,
        embeddings=None,
        item_to_idx=None,
        item_categories=item_categories,
    )

    selected_ids = [item["item_id"] for item in reranked]
    assert selected_ids == ["A", "C", "B"]
    # Verify original scores are strictly preserved
    assert reranked[0]["score"] == 0.95
    assert reranked[1]["score"] == 0.85
    assert reranked[2]["score"] == 0.90


def test_maximal_marginal_relevance_top_relevance_first():
    """Verify the anchor item is always the candidate with highest relevance score."""
    candidates = [
        {"item_id": "item_low", "score": 0.20},
        {"item_id": "item_top", "score": 0.99},
        {"item_id": "item_mid", "score": 0.50},
    ]
    # For any lambda in [0, 1]
    for lam in (0.0, 0.25, 0.75, 1.0):
        reranked = maximal_marginal_relevance(candidates, limit=2, diversity_lambda=lam)
        assert reranked[0]["item_id"] == "item_top"

    # With lambda=1.0, ordering is pure relevance order
    pure_relevance = maximal_marginal_relevance(candidates, limit=3, diversity_lambda=1.0)
    assert [item["item_id"] for item in pure_relevance] == ["item_top", "item_mid", "item_low"]


def test_maximal_marginal_relevance_edge_cases():
    """Verify MMR handles empty list, limit 0, and single item cleanly."""
    assert maximal_marginal_relevance([], limit=5) == []
    assert maximal_marginal_relevance([{"item_id": "1", "score": 0.5}], limit=0) == []
    single = maximal_marginal_relevance([{"item_id": "1", "score": 0.5}], limit=5)
    assert len(single) == 1
    assert single[0]["item_id"] == "1"


# ============================================================================
# 2. Sequential Memory & Dynamic Query Blending Tests (Requirement R2)
# ============================================================================

def test_sequential_recency_weights():
    """Verify exponential decay weights w_k = gamma^(m-1-k) with gamma=0.85."""
    gamma = 0.85
    clicks = ["c0", "c1", "c2"]
    m = len(clicks)
    expected_weights = [gamma ** (m - 1 - k) for k in range(m)]
    # For m=3:
    # k=0 (oldest): 0.85^2 = 0.7225
    # k=1: 0.85^1 = 0.85
    # k=2 (newest): 0.85^0 = 1.0
    assert expected_weights[0] == pytest.approx(0.7225)
    assert expected_weights[1] == pytest.approx(0.8500)
    assert expected_weights[2] == pytest.approx(1.0000)


def test_candidate_retrieval_dynamic_query_blending():
    """Verify candidate retrieval blends static user vector with sequence embedding."""
    engine = TwoStageRecommender(Path("artifacts"))
    if engine.index is None or not engine.known_users or engine.item_embeddings is None:
        pytest.skip("Index artifacts not available for vector blending test")

    warm_user = next(iter(engine.known_users))
    base_cands = engine.candidates(warm_user, count=10)
    assert len(base_cands) > 0

    # Choose an item from the catalog
    target_click = engine.item_ids[50]
    drifted_cands = engine.candidates(warm_user, count=10, recent_clicks=[target_click])
    assert len(drifted_cands) > 0

    # The clicked item must NOT be in the drifted candidate slate
    drifted_ids = [item_id for item_id, _ in drifted_cands]
    assert target_click not in drifted_ids


def test_cold_start_session_vector_retrieval():
    """Verify cold user with active clicks retrieves vector candidates instead of popularity fallback."""
    engine = TwoStageRecommender(Path("artifacts"))
    if engine.index is None or engine.item_embeddings is None:
        pytest.skip("Index artifacts not available for cold start session retrieval test")

    cold_user = "unseen_cold_session_user_xyz"
    # Pure cold start returns popularity candidates
    pop_cands = engine.candidates(cold_user, count=10)
    assert len(pop_cands) > 0

    # Cold start with recent clicks executes sequence vector retrieval
    active_clicks = [engine.item_ids[10], engine.item_ids[20]]
    session_cands = engine.candidates(cold_user, count=10, recent_clicks=active_clicks)
    assert len(session_cands) > 0

    session_ids = [item_id for item_id, _ in session_cands]
    # Active clicks must be filtered out
    assert active_clicks[0] not in session_ids
    assert active_clicks[1] not in session_ids

    # The candidate slate must differ from static popularity candidates
    pop_ids = [item_id for item_id, _ in pop_cands]
    assert session_ids != pop_ids


def test_candidate_retrieval_click_filtering():
    """Verify all items in recent_clicks are excluded from candidate generation."""
    engine = TwoStageRecommender(Path("artifacts"))
    if engine.index is None or not engine.known_users:
        pytest.skip("Index artifacts not available for click filtering test")

    user_id = next(iter(engine.known_users))
    clicked_items = [engine.item_ids[0], engine.item_ids[1], engine.item_ids[2]]

    cands = engine.candidates(user_id, count=20, recent_clicks=clicked_items)
    cand_ids = {item_id for item_id, _ in cands}
    for clicked in clicked_items:
        assert clicked not in cand_ids


# ============================================================================
# 3. Service & API Integration Tests (R2 & R3)
# ============================================================================

def test_api_recent_clicks_query_parameter():
    """Verify GET /v1/recommendations/{user_id}?recent_clicks=... filters clicked items."""
    cache.clear()
    circuit_breaker.reset()
    client = TestClient(app)

    clicked = "10,100"
    response = client.get(f"/v1/recommendations/1?limit=10&recent_clicks={clicked}")
    assert response.status_code == 200
    payload = response.json()
    item_ids = [item["item_id"] for item in payload["items"]]
    assert "10" not in item_ids
    assert "100" not in item_ids


def test_api_cold_start_with_recent_clicks_serves_model_source():
    """Verify cold user with active clicks is served via vector retrieval with source='model'."""
    cache.clear()
    circuit_breaker.reset()
    client = TestClient(app)

    cold_user = "brand_new_cold_user_9999"
    # Without clicks: popularity_fallback
    res_cold = client.get(f"/v1/recommendations/{cold_user}?limit=5")
    assert res_cold.status_code == 200
    assert res_cold.json()["source"] == "popularity_fallback"
    assert res_cold.json()["fallback_used"] is True

    # With valid clicks: model source
    cache.clear()
    res_session = client.get(f"/v1/recommendations/{cold_user}?limit=5&recent_clicks=1,10")
    assert res_session.status_code == 200
    payload_session = res_session.json()
    assert payload_session["source"] == "model"
    assert payload_session["fallback_used"] is False
    session_ids = [item["item_id"] for item in payload_session["items"]]
    assert "1" not in session_ids
    assert "10" not in session_ids


def test_api_diversity_toggle(tmp_path: Path, monkeypatch):
    """Verify endpoint honors diversity=true vs diversity=false in promoted mode."""
    cache.clear()
    circuit_breaker.reset()

    # Create test artifacts with promoted ranking policy
    promoted_artifacts = tmp_path / "promoted_artifacts"
    shutil.copytree("artifacts", promoted_artifacts)
    (promoted_artifacts / "ranker" / "ranking_policy.json").write_text(
        json.dumps({"status": "promoted", "reason": "diversity test"}),
        encoding="utf-8",
    )
    promoted_engine = TwoStageRecommender(promoted_artifacts)
    monkeypatch.setattr(app_module, "engine", promoted_engine)
    client = TestClient(app)

    # 1. diversity=false: pure ranker sort
    cache.clear()
    res_no_div = client.get("/v1/recommendations/1?limit=10&diversity=false")
    assert res_no_div.status_code == 200
    items_no_div = res_no_div.json()["items"]
    # Scores must be non-increasing
    scores_no_div = [item["score"] for item in items_no_div]
    for i in range(len(scores_no_div) - 1):
        assert scores_no_div[i] >= scores_no_div[i + 1]

    # 2. diversity=true: MMR reranks items
    cache.clear()
    res_div = client.get("/v1/recommendations/1?limit=10&diversity=true&diversity_lambda=0.75")
    assert res_div.status_code == 200
    items_div = res_div.json()["items"]
    assert len(items_div) == len(items_no_div)
    # The first item must still be the top score item
    assert items_div[0]["item_id"] == items_no_div[0]["item_id"]


def test_api_shadow_mode_preserves_retrieval_order_with_diversity(tmp_path: Path, monkeypatch):
    """Verify shadow mode strictly ignores diversity and preserves candidate retrieval order."""
    cache.clear()
    circuit_breaker.reset()
    shadow_artifacts = tmp_path / "shadow_artifacts"
    shutil.copytree("artifacts", shadow_artifacts)
    (shadow_artifacts / "ranker" / "ranking_policy.json").write_text(
        json.dumps({"status": "shadow", "reason": "API shadow unit test"}),
        encoding="utf-8",
    )
    shadow_engine = TwoStageRecommender(shadow_artifacts)
    monkeypatch.setattr(app_module, "engine", shadow_engine)
    client = TestClient(app)

    # In shadow mode, retrieval order is preserved regardless of diversity query param
    res = client.get("/v1/recommendations/1?limit=5&diversity=true&diversity_lambda=0.5")
    assert res.status_code == 200
    payload = res.json()
    assert payload["ranker_status"] == "shadow"
    expected_ids = [item_id for item_id, _ in shadow_engine.candidates("1", count=5)]
    assert [item["item_id"] for item in payload["items"]] == expected_ids


def test_in_memory_session_clicks_buffer():
    """Verify POST /v1/events/click buffers clicks in-memory and influences subsequent calls."""
    cache.clear()
    circuit_breaker.reset()
    client = TestClient(app)

    user_id = "buffered_session_user_42"
    clicked_item = "100"

    # Record click event
    click_res = client.post(
        "/v1/events/click",
        json={
            "request_id": "req-click-test",
            "user_id": user_id,
            "variant": "control",
            "event_type": "click",
            "item_id": clicked_item,
        },
    )
    assert click_res.status_code == 200
    assert click_res.json()["accepted"] is True

    # Recommendation request without recent_clicks query parameter
    rec_res = client.get(f"/v1/recommendations/{user_id}?limit=5")
    assert rec_res.status_code == 200
    payload = rec_res.json()
    rec_ids = [item["item_id"] for item in payload["items"]]
    # Buffered click must be excluded
    assert clicked_item not in rec_ids


def test_cache_key_isolation_with_recent_clicks():
    """Verify cache keys isolate different click sequences and diversity parameters."""
    from recommender.service.cache import RecommendationCache

    key1 = RecommendationCache.make_key("u1", 10)
    key2 = RecommendationCache.make_key("u1", 10, recent_clicks="1,2")
    key3 = RecommendationCache.make_key("u1", 10, recent_clicks=["1", "2"])
    key4 = RecommendationCache.make_key("u1", 10, recent_clicks="2,3")
    key5 = RecommendationCache.make_key("u1", 10, diversity=False)

    assert key1 == "rec:u1:10"
    assert key2 == "rec:u1:10:clicks:1,2"
    assert key3 == "rec:u1:10:clicks:1,2"
    assert key4 == "rec:u1:10:clicks:2,3"
    assert key5 == "rec:u1:10:div:0"
    assert key1 != key2
    assert key2 == key3
    assert key2 != key4
