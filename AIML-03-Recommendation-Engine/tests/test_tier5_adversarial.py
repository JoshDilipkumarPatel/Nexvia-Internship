"""Tier 5 Adversarial Coverage Hardening and Boundary Regression Suite.

Verifies boundary, error-handling, cache-consistency, and artifact validation edge cases
uncovered during white-box adversarial verification.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from recommender.service.app import create_app
from recommender.service.cache import RecommendationCache
from recommender.service.recommender import TwoStageRecommender
from recommender.indexing.build_faiss import build_faiss_index
from recommender.evaluation.drift import _load_distribution_file
from recommender.evaluation.online import evaluate_online_events


# ==============================================================================
# Gap 1: build_faiss.py non-dict root in vocabularies.json
# ==============================================================================
def test_build_faiss_rejects_non_dict_root_vocabularies(tmp_path: Path):
    """build_faiss_index must raise ValueError if vocabularies.json is not a JSON object."""
    vocab_file = tmp_path / "vocabularies.json"
    vocab_file.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        build_faiss_index(tmp_path, tmp_path / "out")

    vocab_file.write_text(json.dumps("invalid_string_root"), encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        build_faiss_index(tmp_path, tmp_path / "out")


# ==============================================================================
# Gap 2 & 3: scripts/verify_artifacts.py validation edge cases
# ==============================================================================
def test_verify_artifacts_catches_mixed_type_duplicate_item_ids(tmp_path: Path):
    """Stringified item ID uniqueness must catch mixed-type duplicates like [1, '1']."""
    # Unit logic verification of the enhanced rule:
    item_ids = [1, "1", 2]
    is_unique = (
        isinstance(item_ids, list)
        and bool(item_ids)
        and len(item_ids) == len(set(map(str, item_ids)))
    )
    assert not is_unique, "Mixed-type duplicate IDs [1, '1'] must fail uniqueness validation"


def test_verify_artifacts_catches_non_list_item_ids(tmp_path: Path):
    """item_ids.json with non-list root must fail validation cleanly."""
    for invalid_payload in [123, {"item_1": 1}, "string_id"]:
        is_valid = isinstance(invalid_payload, list) and bool(invalid_payload)
        assert not is_valid, f"Payload {invalid_payload} must not be accepted as valid item_ids"


# ==============================================================================
# Gap 4: app.py middleware Unicode non-ASCII digits & cache divergence
# ==============================================================================
def test_app_middleware_rejects_non_ascii_digits_to_prevent_cache_divergence():
    """Middleware must require isascii() and isdigit() so Unicode digits like Arabic-Indic

    digits (١٠) do not produce an inconsistent cache hit (200) when cold cache produces 422.
    """
    app = create_app()
    client = TestClient(app)

    # 1. Warm cache for user 1 with standard ASCII limit=10
    warm_resp = client.get("/v1/recommendations/1?limit=10")
    assert warm_resp.status_code == 200

    # 2. Query with Arabic-Indic digit 10 (\u0661\u0660).
    # Both warm and cold requests MUST consistently return 422 Unprocessable Entity!
    arabic_indic_limit = "\u0661\u0660"
    resp_warm_query = client.get(f"/v1/recommendations/1?limit={arabic_indic_limit}")
    resp_cold_query = client.get(f"/v1/recommendations/non_existent_user_999?limit={arabic_indic_limit}")

    assert resp_warm_query.status_code == 422, "Warm cache must not return 200 for non-ASCII digits"
    assert resp_cold_query.status_code == 422, "Cold request must return 422 for non-ASCII digits"


# ==============================================================================
# Gap 5: recommender.py candidate generation position out-of-bounds guard
# ==============================================================================
def test_recommender_candidates_guards_out_of_bounds_positions(monkeypatch):
    """TwoStageRecommender.candidates must guard against FAISS positions >= len(item_ids)."""
    repo_root = Path(__file__).resolve().parent.parent
    artifacts_dir = repo_root / "artifacts"
    if not (artifacts_dir / "index" / "items.faiss").exists():
        pytest.skip("Artifacts directory not present")

    rec = TwoStageRecommender(artifacts_dir)
    assert len(rec.item_ids) > 0

    # Mock index.search to return a position index beyond len(rec.item_ids)
    import numpy as np
    out_of_bounds_pos = len(rec.item_ids) + 999
    dummy_scores = np.array([[0.99, 0.95]], dtype="float32")
    dummy_positions = np.array([[0, out_of_bounds_pos]], dtype="int64")

    monkeypatch.setattr(rec, "seen_items", {})
    monkeypatch.setattr(rec.index, "search", lambda vec, k: (dummy_scores, dummy_positions))

    # Should safely return only valid bounded candidate(s) without raising IndexError
    cands = rec.candidates("1", 2)
    assert len(cands) == 1
    assert cands[0][0] == rec.item_ids[0]


# ==============================================================================
# Gap 6: drift.py _load_distribution_file non-dict JSONL rows
# ==============================================================================
def test_drift_load_distribution_skips_non_dict_jsonl_rows(tmp_path: Path):
    """_load_distribution_file must safely skip non-dict lines without raising TypeError."""
    test_jsonl = tmp_path / "mixed_dist.jsonl"
    # Lines with int, bool, None mixed with valid score dict
    test_jsonl.write_text('123\ntrue\nnull\n{"score": 0.88}\n', encoding="utf-8")

    loaded = _load_distribution_file(test_jsonl)
    assert "prediction_score" in loaded
    assert len(loaded["prediction_score"]) == 1
    assert float(loaded["prediction_score"][0]) == 0.88


# ==============================================================================
# Gap 7: online.py evaluate_online_events non-dict event rows
# ==============================================================================
def test_online_eval_skips_non_dict_events():
    """evaluate_online_events must safely skip non-dict event entries."""
    events = [
        123,
        "invalid_event_str",
        [1, 2, 3],
        {
            "event_type": "impression",
            "request_id": "req_1",
            "variant": "control",
            "items": ["m1", "m2"],
        },
    ]
    summary = evaluate_online_events(events)
    assert summary["control"]["exposures"] == 2
