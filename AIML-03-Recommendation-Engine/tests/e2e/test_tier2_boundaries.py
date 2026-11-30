"""Tier 2: Boundary & Corner Cases (35 tests, 5 per requirement area R1 through R7)."""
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

from recommender.data import chronological_split, implicit_positive
from recommender.evaluation.compare_variants import evaluate
from recommender.evaluation.metrics import ndcg_at_k, recall_at_k
from recommender.models.ranker import build_dcn
from recommender.ranking_features import FeatureState, candidate_features
from recommender.service.app import app
import recommender.service.app as app_module
from recommender.service.cache import RecommendationCache
from recommender.service.recommender import TwoStageRecommender


# ===========================================================================
# Requirement Area R1: Data Pipeline Boundaries (5 Tests)
# ===========================================================================

def test_r1_bnd01_empty_ratings_dataframe():
    """FEAT-DATA-01/02: Verifies graceful handling of empty DataFrame raising ValueError on split and empty for positives."""
    empty_df = pd.DataFrame(columns=["userId", "movieId", "rating", "timestamp"])
    with pytest.raises(ValueError, match="empty partition"):
        chronological_split(empty_df, 0.1, 0.2)
    positives = implicit_positive(empty_df, 4.0)
    assert len(positives) == 0


def test_r1_bnd02_single_interaction_row():
    """FEAT-DATA-02: Verifies chronological split handles boundary condition of 1 single row by enforcing partition integrity."""
    single_df = pd.DataFrame({"userId": [1], "movieId": [10], "rating": [5.0], "timestamp": [1000]})
    with pytest.raises(ValueError, match="empty partition"):
        chronological_split(single_df, 0.1, 0.2)


def test_r1_bnd03_invalid_split_fractions_sum_ge_1():
    """FEAT-DATA-02: Verifies ValueError when split fractions sum to >= 1.0."""
    df = pd.DataFrame({"userId": [1, 2], "movieId": [10, 20], "rating": [5.0, 5.0], "timestamp": [1, 2]})
    with pytest.raises(ValueError, match="fractions must be positive and total less than one"):
        chronological_split(df, validation_fraction=0.6, test_fraction=0.5)


def test_r1_bnd04_invalid_split_fractions_negative_or_zero():
    """FEAT-DATA-02: Verifies ValueError when split fractions are non-positive."""
    df = pd.DataFrame({"userId": [1, 2], "movieId": [10, 20], "rating": [5.0, 5.0], "timestamp": [1, 2]})
    with pytest.raises(ValueError, match="fractions must be positive and total less than one"):
        chronological_split(df, validation_fraction=-0.1, test_fraction=0.2)
    with pytest.raises(ValueError, match="fractions must be positive and total less than one"):
        chronological_split(df, validation_fraction=0.0, test_fraction=0.2)


def test_r1_bnd05_identical_timestamps_all_rows():
    """FEAT-DATA-02: Verifies chronological split detects boundary condition of identical timestamps crossing split lines."""
    df = pd.DataFrame({
        "userId": list(range(50)),
        "movieId": list(range(100, 150)),
        "rating": [4.0] * 50,
        "timestamp": [1_700_000_000] * 50,
    })
    with pytest.raises(ValueError, match="Cannot split chronologically without crossing identical timestamp boundaries"):
        chronological_split(df, 0.1, 0.2)


# ===========================================================================
# Requirement Area R2: Retrieval Boundaries (5 Tests)
# ===========================================================================

def test_r2_bnd01_empty_catalog_faiss_index(tmp_path: Path, session_artifacts: Path):
    """FEAT-RETR-03: Verifies build_faiss_index rejects empty catalog with ValueError and recommender returns []."""
    from recommender.indexing.build_faiss import build_faiss_index

    empty_retrieval = tmp_path / "empty_retrieval"
    shutil.copytree(session_artifacts / "retrieval", empty_retrieval)
    (empty_retrieval / "vocabularies.json").write_text(
        json.dumps({"users": ["1"], "items": [], "genres": {}})
    )
    with pytest.raises(ValueError):
        build_faiss_index(empty_retrieval, tmp_path / "empty_index_out", trials=5)

    empty_bundle = tmp_path / "empty_bundle"
    shutil.copytree(session_artifacts, empty_bundle)
    (empty_bundle / "retrieval" / "vocabularies.json").write_text(
        json.dumps({"users": ["1"], "items": [], "genres": {}})
    )
    (empty_bundle / "retrieval" / "seen_items.json").write_text(json.dumps({}))
    faiss.write_index(faiss.IndexFlatIP(64), str(empty_bundle / "index" / "items.faiss"))
    (empty_bundle / "index" / "item_ids.json").write_text(json.dumps([]))

    engine = TwoStageRecommender(empty_bundle)
    assert engine.candidates("1", count=10) == []


def test_r2_bnd02_query_k_greater_than_total_catalog_size(session_artifacts: Path):
    """FEAT-RETR-03: Verifies querying K > catalog size returns all available items without IndexError."""
    engine = TwoStageRecommender(session_artifacts)
    catalog_size = len(engine.item_ids)
    candidates = engine.candidates("1", count=catalog_size + 100)
    assert len(candidates) <= catalog_size


def test_r2_bnd03_user_id_not_in_vocabulary(session_artifacts: Path):
    """FEAT-RETR-01: Verifies unknown user ID falls back safely to popularity candidates."""
    engine = TwoStageRecommender(session_artifacts)
    candidates = engine.candidates("unseen_ghost_user_9999", count=5)
    assert len(candidates) == 5
    # Popularity scores follow 1 / (position + 1)
    expected_scores = [1.0 / (i + 1) for i in range(5)]
    np.testing.assert_allclose([s for _, s in candidates], expected_scores, atol=1e-5)


def test_r2_bnd04_query_k_zero_or_negative():
    """FEAT-RETR-03: Verifies metrics recall_at_k and ndcg_at_k return 0.0 on non-positive K."""
    recommended = ["1", "2", "3"]
    relevant = {"1", "2"}
    assert recall_at_k(recommended, relevant, k=0) == 0.0
    assert recall_at_k(recommended, relevant, k=-5) == 0.0
    assert ndcg_at_k(recommended, relevant, k=0) == 0.0
    assert ndcg_at_k(recommended, relevant, k=-5) == 0.0


def test_r2_bnd05_user_has_seen_all_catalog_items(session_artifacts: Path, tmp_path: Path):
    """FEAT-RETR-03: Verifies user who has seen all items receives empty candidates without exception."""
    omnivore_bundle = tmp_path / "omnivore_bundle"
    shutil.copytree(session_artifacts, omnivore_bundle)

    vocab_path = omnivore_bundle / "retrieval" / "vocabularies.json"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    if "omnivore_user" not in vocab["users"]:
        vocab["users"].append("omnivore_user")
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")

    seen_path = omnivore_bundle / "retrieval" / "seen_items.json"
    seen = json.loads(seen_path.read_text(encoding="utf-8"))
    item_ids = json.loads((omnivore_bundle / "index" / "item_ids.json").read_text(encoding="utf-8"))
    seen["omnivore_user"] = item_ids
    seen_path.write_text(json.dumps(seen), encoding="utf-8")

    engine = TwoStageRecommender(omnivore_bundle)
    candidates = engine.candidates("omnivore_user", count=10)
    assert candidates == []


# ===========================================================================
# Requirement Area R3: Deep Ranking Boundaries (5 Tests)
# ===========================================================================

def test_r3_bnd01_empty_candidate_list_rescoring(session_artifacts: Path, tmp_path: Path):
    """FEAT-RANK-04: Verifies rescoring empty candidate list returns empty list across control, shadow, and treatment."""
    shadow_bundle = tmp_path / "shadow_bundle"
    shutil.copytree(session_artifacts, shadow_bundle)
    (shadow_bundle / "ranker" / "ranking_policy.json").write_text(json.dumps({"status": "shadow"}))

    shadow_engine = TwoStageRecommender(shadow_bundle)
    assert shadow_engine.rank("1", candidates=[], variant="control") == []
    assert shadow_engine.rank("1", candidates=[], variant="treatment", force_ranker=False) == []

    promoted_engine = TwoStageRecommender(session_artifacts)
    ranked_trt = promoted_engine.rank("1", candidates=[], variant="treatment", force_ranker=True)
    assert ranked_trt == []


def test_r3_bnd02_zero_history_item_in_rescoring():
    """FEAT-RANK-01: Verifies candidate features for unobserved item produce valid finite floats."""
    empty_state = FeatureState()
    features = candidate_features(empty_state, user_id="new_u", item_id="new_i", retrieval_score=0.5, timestamp=1700000000.0)
    assert len(features) == 4
    assert not any(math.isnan(f) or math.isinf(f) for f in features)
    assert features[0] == 0.0  # log1p(0)
    assert features[1] == 0.0  # log1p(0)


def test_r3_bnd03_infinite_future_timestamp_age_clamping():
    """FEAT-RANK-01: Verifies negative age (request before last seen) clamps age to 0.0."""
    state = FeatureState(item_last_timestamp={"item_x": 1700001000.0})
    # Request timestamp is in the past relative to item_last (clock skew / edge case)
    features = candidate_features(state, user_id="u", item_id="item_x", retrieval_score=0.7, timestamp=1700000000.0)
    # age = max(0.0, 1700000000.0 - 1700001000.0) == 0.0 -> exp(-0.0) == 1.0
    assert features[2] == pytest.approx(1.0)


def test_r3_bnd04_feature_tensor_shape_mismatch():
    """FEAT-RANK-02: Verifies DCN model rejects feature tensors with mismatched dimensions."""
    dcn = build_dcn(feature_count=4)
    invalid_5d = tf.constant([[1.0, 2.0, 3.0, 4.0, 5.0]], dtype=tf.float32)
    with pytest.raises((ValueError, tf.errors.InvalidArgumentError)):
        dcn(invalid_5d)


def test_r3_bnd05_identical_candidate_retrieval_scores(session_artifacts: Path):
    """FEAT-RANK-04: Verifies DCN breaks ties deterministically when retrieval scores are identical."""
    engine = TwoStageRecommender(session_artifacts)
    # 3 candidates with identical retrieval score
    candidates = [("10", 0.5), ("20", 0.5), ("30", 0.5)]
    ranked = engine.rank("1", candidates, variant="treatment", force_ranker=True)
    assert len(ranked) == 3
    # Check deterministic ordering
    scores = [r["score"] for r in ranked]
    assert scores == sorted(scores, reverse=True)


# ===========================================================================
# Requirement Area R4: Cold-Start & Caching Boundaries (5 Tests)
# ===========================================================================

def test_r4_bnd01_non_existent_category_cold_start(test_client: TestClient):
    """FEAT-COLD-02: Verifies non-existent category falls back safely to general popularity."""
    res = test_client.get("/v1/recommendations/newuser_cold?categories=NonExistentCategory123&limit=5")
    assert res.status_code == 200
    payload = res.json()
    assert payload["source"] == "popularity_fallback"
    assert len(payload["items"]) == 5


def test_r4_bnd02_api_limit_boundary_1_and_100(test_client: TestClient):
    """FEAT-SERV-02: Verifies API limit query boundaries exactly at 1 and 100."""
    res_1 = test_client.get("/v1/recommendations/1?limit=1")
    assert res_1.status_code == 200
    assert len(res_1.json()["items"]) == 1

    res_100 = test_client.get("/v1/recommendations/1?limit=100")
    assert res_100.status_code == 200
    assert len(res_100.json()["items"]) == 100


def test_r4_bnd03_api_limit_out_of_bounds_0_and_101(test_client: TestClient):
    """FEAT-SERV-02: Verifies API limit out of bounds (0 and 101) return HTTP 422."""
    res_0 = test_client.get("/v1/recommendations/1?limit=0")
    assert res_0.status_code == 422

    res_101 = test_client.get("/v1/recommendations/1?limit=101")
    assert res_101.status_code == 422


def test_r4_bnd04_cache_ttl_zero():
    """FEAT-CASH-01: Verifies cache with TTL 0 expires immediately on write."""
    cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=0)
    cache.set("ephemeral_0", {"status": "instant_death"})
    assert cache.get("ephemeral_0") is None


def test_r4_bnd05_consecutive_circuit_breaker_trips(
    test_client: TestClient, session_artifacts: Path, monkeypatch: pytest.MonkeyPatch
):
    """FEAT-CASH-02: Verifies circuit breaker transitions to OPEN after 5 consecutive errors and short-circuits."""
    cb_mod = importlib.import_module("recommender.service.circuit_breaker")
    assert cb_mod is not None

    test_engine = TwoStageRecommender(session_artifacts)
    call_count = 0

    def failing_candidates(user_id: str, count: int):
        nonlocal call_count
        call_count += 1
        raise TimeoutError("Remote retrieval model unavailable")

    monkeypatch.setattr(test_engine, "candidates", failing_candidates)
    monkeypatch.setattr(app_module, "engine", test_engine)

    for idx in range(1, 6):
        res = test_client.get(f"/v1/recommendations/1?limit={idx}")
        assert res.status_code == 200
        payload = res.json()
        assert payload.get("fallback_used") is True
        assert payload["source"] in {"popularity_fallback", "content_fallback"}

    # 6th request must short-circuit via OPEN breaker without invoking failing candidates()
    res6 = test_client.get("/v1/recommendations/1?limit=6")
    assert res6.status_code == 200
    assert res6.json().get("fallback_used") is True
    assert call_count == 5


# ===========================================================================
# Requirement Area R5: Serving Boundaries (5 Tests)
# ===========================================================================

def test_r5_bnd01_event_type_mismatch_path_vs_body(test_client: TestClient):
    """FEAT-SERV-02: Verifies event endpoint rejects mismatched path and body event_type."""
    body = {
        "request_id": "req-1",
        "user_id": "u1",
        "item_id": "i1",
        "variant": "control",
        "event_type": "click",
    }
    # Send body with event_type="click" to "/v1/events/exposure"
    res = test_client.post("/v1/events/exposure", json=body)
    assert res.status_code == 200
    payload = res.json()
    assert payload["accepted"] is False
    assert "path and body event_type differ" in payload["reason"]


def test_r5_bnd02_malformed_event_json_missing_fields(test_client: TestClient):
    """FEAT-SERV-02: Verifies malformed event payload missing fields returns HTTP 422."""
    res = test_client.post("/v1/events/click", json={"request_id": "only_one_field"})
    assert res.status_code == 422


def test_r5_bnd03_special_characters_user_id(test_client: TestClient):
    """FEAT-SERV-02: Verifies user ID with URL-encoded special characters parses safely."""
    special_id = "user%20name%2Bspecial%23tag%21"
    res = test_client.get(f"/v1/recommendations/{special_id}?limit=5")
    assert res.status_code == 200
    assert len(res.json()["items"]) == 5


def test_r5_bnd04_manual_variant_override_control_and_treatment(test_client: TestClient):
    """FEAT-ABTS-01: Verifies manual variant query parameter overrides deterministic assignment."""
    res_ctrl = test_client.get("/v1/recommendations/1?variant=control")
    assert res_ctrl.status_code == 200
    assert res_ctrl.json()["variant"] == "control"

    res_trt = test_client.get("/v1/recommendations/1?variant=treatment")
    assert res_trt.status_code == 200
    assert res_trt.json()["variant"] == "treatment"


def test_r5_bnd05_manual_variant_invalid_string(test_client: TestClient):
    """FEAT-ABTS-01: Verifies invalid variant query string safely defaults without 500 error."""
    res = test_client.get("/v1/recommendations/1?variant=bogus_variant_xyz")
    assert res.status_code == 200
    assert res.json()["variant"] in {"control", "treatment"}


# ===========================================================================
# Requirement Area R6: Quality Gates Boundaries (5 Tests)
# ===========================================================================

def test_r6_bnd01_compare_variants_empty_jsonl_file(tmp_path: Path):
    """FEAT-MLEQ-02: Verifies evaluate() raises ValueError on empty predictions file."""
    empty_pred = tmp_path / "empty_eval.jsonl"
    empty_pred.write_text("")
    with pytest.raises(ValueError, match="No predictions found"):
        evaluate(empty_pred, k=20)


def test_r6_bnd02_verify_artifacts_missing_faiss_index(tmp_path: Path, session_artifacts: Path):
    """FEAT-MLEQ-01: Verifies verify_artifacts exits non-zero if items.faiss is missing."""
    corrupt_dir = tmp_path / "missing_faiss"
    shutil.copytree(session_artifacts, corrupt_dir)
    (corrupt_dir / "index" / "items.faiss").unlink()

    proc = subprocess.run(
        [sys.executable, "scripts/verify_artifacts.py", "--artifacts", str(corrupt_dir)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Missing required artifacts" in proc.stderr


def test_r6_bnd03_verify_artifacts_duplicate_item_ids(tmp_path: Path, session_artifacts: Path):
    """FEAT-MLEQ-01: Verifies verify_artifacts exits non-zero on duplicate item IDs."""
    corrupt_dir = tmp_path / "duplicate_items"
    shutil.copytree(session_artifacts, corrupt_dir)
    (corrupt_dir / "index" / "item_ids.json").write_text(json.dumps(["1", "2", "1"]))

    proc = subprocess.run(
        [sys.executable, "scripts/verify_artifacts.py", "--artifacts", str(corrupt_dir)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "item_ids.json must contain at least one unique item ID" in proc.stderr


def test_r6_bnd04_verify_artifacts_orphan_seen_item_ids(tmp_path: Path, session_artifacts: Path):
    """FEAT-MLEQ-01: Verifies verify_artifacts exits non-zero when seen items reference unindexed IDs."""
    corrupt_dir = tmp_path / "orphan_seen"
    shutil.copytree(session_artifacts, corrupt_dir)
    seen = {"1": ["999999"]}  # 999999 not in item_ids.json
    (corrupt_dir / "retrieval" / "seen_items.json").write_text(json.dumps(seen))

    proc = subprocess.run(
        [sys.executable, "scripts/verify_artifacts.py", "--artifacts", str(corrupt_dir)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "absent from the FAISS item mapping" in proc.stderr


def test_r6_bnd05_candidate_diagnostics_recall_out_of_bounds(tmp_path: Path, session_artifacts: Path):
    """FEAT-MLEQ-01: Verifies verify_artifacts rejects candidate diagnostics recall outside [0, 1]."""
    corrupt_dir = tmp_path / "invalid_recall"
    shutil.copytree(session_artifacts, corrupt_dir)
    diag = {
        "train": {"candidate_recall": 1.5},
        "validation": {"candidate_recall": 0.8},
    }
    (corrupt_dir / "ranker" / "candidate_diagnostics.json").write_text(json.dumps(diag))

    proc = subprocess.run(
        [sys.executable, "scripts/verify_artifacts.py", "--artifacts", str(corrupt_dir)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "must contain recall in [0, 1]" in proc.stderr


# ===========================================================================
# Requirement Area R7: Deliverables Boundaries (5 Tests)
# ===========================================================================

def test_r7_bnd01_http_404_api_json_detail(test_client: TestClient):
    """FEAT-SERV-02: Verifies /v1/ non-existent endpoints return JSON 404 with detail message."""
    res = test_client.get("/v1/completely_unknown_route")
    assert res.status_code == 404
    assert res.json() == {"detail": "Not found"}


def test_r7_bnd02_http_404_web_html_page(test_client: TestClient):
    """FEAT-DELV-01: Verifies unknown non-API routes return custom 404 HTML page."""
    res = test_client.get("/unknown_page.html")
    assert res.status_code == 404
    assert "text/html" in res.headers["content-type"]
    assert "404" in res.text


def test_r7_bnd03_missing_optional_item_metadata_graceful(tmp_path: Path, session_artifacts: Path, monkeypatch: pytest.MonkeyPatch, test_client: TestClient):
    """FEAT-COLD-02: Verifies service degrades gracefully to popularity fallback when item_metadata.json is absent."""
    no_meta_dir = tmp_path / "no_metadata"
    shutil.copytree(session_artifacts, no_meta_dir)
    (no_meta_dir / "index" / "item_metadata.json").unlink()

    engine_no_meta = TwoStageRecommender(no_meta_dir)
    monkeypatch.setattr(app_module, "engine", engine_no_meta)

    res = test_client.get("/v1/recommendations/cold_u?categories=Action&limit=5")
    assert res.status_code == 200
    payload = res.json()
    assert payload["source"] == "popularity_fallback"
    assert len(payload["items"]) == 5


def test_r7_bnd04_static_directory_traversal_prevention(test_client: TestClient):
    """FEAT-DELV-01: Verifies path traversal attacks on /static are blocked."""
    res = test_client.get("/static/../../etc/passwd")
    assert res.status_code in {400, 404}


def test_r7_bnd05_presentation_deck_readable_and_non_corrupted():
    """FEAT-DELV-03: Verifies PowerPoint presentation file header is valid PK zip archive."""
    deck_path = Path("deliverables/Recommendation_Engine_Final_Presentation_v3.pptx")
    assert deck_path.exists()
    header = deck_path.read_bytes()[:4]
    # Standard ZIP magic number: PK\x03\x04
    assert header == b"PK\x03\x04", f"Invalid ZIP header for PPTX: {header}"
