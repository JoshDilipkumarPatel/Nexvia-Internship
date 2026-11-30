from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil

import pandas as pd
import pytest
from pydantic import ValidationError

from recommender.config import Settings
from recommender.contracts import (
    DriftFeatureResult,
    DriftReportContract,
    FeatureStatsContract,
    InteractionRecord,
    ItemFeatureRecord,
    OfflinePredictionRow,
    RankerFeatureVector,
    RankingPolicyContract,
    RecommendedItem,
    SettingsContract,
    UserFeatureRecord,
)
from recommender.data import chronological_split, implicit_positive, validate_interactions
from recommender.ranking_features import FeatureState, serving_stats, validate_feature_vector
from recommender.service.app import Event, RecommendationResponse
from recommender.service.recommender import TwoStageRecommender


def test_interaction_record_and_dataframe_validation():
    rec = InteractionRecord(userId=1, movieId="42", rating=4.5, timestamp=1700000000)
    assert rec.rating == 4.5

    with pytest.raises(ValidationError):
        InteractionRecord(userId="", movieId="42", rating=4.5, timestamp=10.0)
    with pytest.raises(ValidationError):
        InteractionRecord(userId=True, movieId="42", rating=4.5, timestamp=10.0)
    with pytest.raises(ValidationError):
        InteractionRecord(userId=1, movieId="42", rating=5.5, timestamp=10.0)
    with pytest.raises(ValidationError):
        InteractionRecord(userId=1, movieId="42", rating=4.0, timestamp=-1.0)

    bad_cols = pd.DataFrame({"userId": [1], "movieId": [2], "rating": [4.0]})
    with pytest.raises(ValueError, match="missing required columns"):
        validate_interactions(bad_cols)

    bad_rating = pd.DataFrame({"userId": [1, 2], "movieId": [10, 20], "rating": [6.0, 4.0], "timestamp": [1, 2]})
    with pytest.raises(ValueError, match="within \\[0.5, 5.0\\]"):
        chronological_split(bad_rating)

    # implicit_positive must stay compatible with 2-column DataFrames
    partial = pd.DataFrame({"rating": [2.0, 4.5], "movieId": [1, 2]})
    pos = implicit_positive(partial, minimum_rating=4.0)
    assert pos["movieId"].tolist() == [2]


def test_user_and_item_feature_contracts():
    user = UserFeatureRecord(userId="10", history_length=5, mean_rating=4.2, last_interaction_ts=1700000100.0)
    assert user.history_length == 5
    with pytest.raises(ValidationError):
        UserFeatureRecord(userId="10", history_length=-1, mean_rating=4.2, last_interaction_ts=100.0)

    item = ItemFeatureRecord(
        movieId=25,
        interaction_count=12,
        mean_rating=3.8,
        last_interaction_ts=1700000200.0,
        categories=["Action", "Sci-Fi"],
    )
    assert item.categories == ["Action", "Sci-Fi"]
    with pytest.raises(ValidationError):
        ItemFeatureRecord(movieId=25, interaction_count=12, mean_rating=0.0, last_interaction_ts=100.0)


def test_ranker_feature_vector_and_feature_stats_temporal_leakage():
    vec = validate_feature_vector([1.2, 2.3, 0.85, -0.15])
    assert isinstance(vec, RankerFeatureVector)
    assert vec.retrieval_similarity == -0.15

    with pytest.raises(ValueError, match="Expected 4"):
        RankerFeatureVector.from_sequence([1.0, 2.0])
    with pytest.raises(ValidationError):
        RankerFeatureVector(
            user_history_log=-0.1,
            item_popularity_log=1.0,
            item_recency_decay=0.5,
            retrieval_similarity=0.3,
        )
    with pytest.raises(ValidationError):
        RankerFeatureVector(
            user_history_log=1.0,
            item_popularity_log=1.0,
            item_recency_decay=1.5,
            retrieval_similarity=0.3,
        )
    with pytest.raises(ValidationError):
        RankerFeatureVector(
            user_history_log=1.0,
            item_popularity_log=1.0,
            item_recency_decay=0.5,
            retrieval_similarity=float("nan"),
        )

    # FeatureStatsContract rejects item_last_timestamp > reference_timestamp
    with pytest.raises(ValidationError, match="Temporal leakage detected"):
        FeatureStatsContract(
            user_counts={"1": 2},
            item_counts={"10": 3},
            item_last_timestamp={"10": 200.0},
            reference_timestamp=100.0,
        )

    state = FeatureState(user_counts={"1": 2}, item_counts={"10": 3}, item_last_timestamp={"10": 150.0})
    with pytest.raises(ValidationError):
        serving_stats(state, reference_timestamp=100.0)


def test_recommendation_response_item_coercion_and_event_contracts():
    resp = RecommendationResponse(
        request_id="req-1",
        user_id="u1",
        variant="treatment",
        model_version="v1",
        source="model",
        items=[{"item_id": "10", "score": 0.95}, {"item_id": "20", "score": -0.1}],
    )
    assert isinstance(resp.items[0], RecommendedItem)
    assert resp.items[1].score == -0.1

    empty_resp = RecommendationResponse(
        request_id="req-2",
        user_id="u1",
        variant="control",
        model_version="v1",
        source="popularity_fallback",
        items=[],
        fallback_used=True,
    )
    assert empty_resp.items == []

    with pytest.raises(ValidationError):
        RecommendedItem(item_id="10", score=float("nan"))
    with pytest.raises(ValidationError):
        RecommendationResponse(
            request_id="   ",
            user_id="u1",
            variant="control",
            model_version="v1",
            source="model",
            items=[],
        )
    with pytest.raises(ValidationError):
        Event(
            request_id="req-1",
            user_id="u1",
            item_id="10",
            variant="control",
            event_type="click",
            timestamp=-5.0,
        )


def test_offline_prediction_row_and_policy_and_drift_contracts():
    row = OfflinePredictionRow(user_id="1", recommended=["10", "20"], relevant=["10"], scores=[0.9, 0.2])
    assert row.recommended == ["10", "20"]

    with pytest.raises(ValidationError, match="scores length"):
        OfflinePredictionRow(recommended=["10", "20"], relevant=["10"], scores=[0.9])
    with pytest.raises(ValidationError):
        OfflinePredictionRow(recommended=["10"], relevant=["10"], scores=[float("inf")])

    policy = RankingPolicyContract(status="shadow", reason="initial")
    assert policy.status == "shadow"
    with pytest.raises(ValidationError):
        RankingPolicyContract(status="invalid")  # type: ignore[arg-type]

    feat_res = DriftFeatureResult(
        psi=0.05,
        status="stable",
        reference={"mean": 0.5},
        current={"mean": 0.51},
    )
    with pytest.raises(ValidationError):
        DriftReportContract(
            bins=10,
            moderate_threshold=0.3,
            significant_threshold=0.2,
            max_psi=0.05,
            overall_status="stable",
            drift_detected=False,
            drifted_features=[],
            significant_features=[],
            features={"score": feat_res},
        )


def test_settings_validation_and_dataclass_replace_compatibility():
    base = Settings(
        artifacts=Path("artifacts"),
        redis_url="redis://localhost:6379/0",
        model_version="v1",
        cache_ttl_seconds=300,
        candidate_count=200,
        experiment_enabled=False,
    )
    updated = replace(base, experiment_enabled=True, candidate_count=100)
    assert updated.experiment_enabled is True
    assert updated.candidate_count == 100

    with pytest.raises(ValidationError):
        replace(base, candidate_count=0)
    with pytest.raises(ValidationError):
        SettingsContract(
            artifacts=Path("artifacts"),
            redis_url=" ",
            model_version="v1",
            cache_ttl_seconds=300,
            candidate_count=200,
            experiment_enabled=False,
        )


def test_recommender_degrades_gracefully_on_corrupt_contract_artifacts(tmp_path: Path):
    bad_artifacts = tmp_path / "bad_artifacts"
    shutil.copytree("artifacts", bad_artifacts)
    (bad_artifacts / "ranker" / "feature_stats.json").write_text(
        json.dumps(
            {
                "user_counts": {"1": 1},
                "item_counts": {"1": 1},
                "item_last_timestamp": {"1": 500.0},
                "reference_timestamp": 100.0,
            }
        ),
        encoding="utf-8",
    )
    rec = TwoStageRecommender(bad_artifacts)
    assert rec.index is None
    assert rec.ranker_fn is None


def test_recommender_partial_load_failure_resets_metadata_and_policy(tmp_path: Path):
    partial_artifacts = tmp_path / "partial_bad_artifacts"
    shutil.copytree("artifacts", partial_artifacts)
    # Force promoted policy before wide_and_deep_ranker fails to load
    (partial_artifacts / "ranker" / "ranking_policy.json").write_text(
        json.dumps({"status": "promoted", "reason": "pre-failure promoted"}),
        encoding="utf-8",
    )
    wd_pb = partial_artifacts / "ranker" / "wide_and_deep_ranker" / "saved_model.pb"
    if wd_pb.exists():
        wd_pb.write_bytes(b"corrupt protobuf")
    else:
        (partial_artifacts / "ranker" / "feature_stats.json").write_text("{bad json", encoding="utf-8")

    rec = TwoStageRecommender(partial_artifacts)
    assert rec.index is None
    assert rec.user_fn is None
    assert rec.ranker_fn is None
    assert rec.wide_and_deep_fn is None
    assert rec.known_users == set()
    assert rec.seen_items == {}
    assert rec.item_categories == {}
    assert rec.ranking_policy == {"status": "shadow"}
    assert rec.ranker_stats == {
        "user_counts": {},
        "item_counts": {},
        "item_last_timestamp": {},
        "reference_timestamp": 0.0,
    }
    assert rec.item_ids == [str(item) for item in range(1, 501)]
