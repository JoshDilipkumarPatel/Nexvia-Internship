import copy
import numpy as np
import pandas as pd
import pytest

from recommender.ranking_features import (
    FeatureState,
    hydrate_candidate_features,
    point_in_time_examples,
    serving_stats,
)


def test_features_only_use_events_before_the_current_event():
    ratings = pd.DataFrame({"userId": [1, 1], "movieId": [10, 10], "rating": [5.0, 3.0], "timestamp": [1, 2]})
    features, labels, _ = point_in_time_examples(ratings, retrieval_scores=np.array([0.2, 0.42], dtype="float32"))
    assert features[0, 0] == 0
    assert features[0, 1] == 0
    assert features[1, 0] > 0
    assert features[1, 1] > 0
    np.testing.assert_allclose(features[:, 3], [0.2, 0.42])
    assert labels.tolist() == [1.0, 0.0]


def test_point_in_time_state_tracks_all_seen_items():
    ratings = pd.DataFrame({"userId": [1, 1], "movieId": [10, 11], "rating": [2.0, 5.0], "timestamp": [1, 2]})
    _, _, state = point_in_time_examples(ratings, retrieval_scores=np.array([0.1, 0.2], dtype="float32"))
    assert state.user_seen_items["1"] == {"10", "11"}


def test_point_in_time_mismatched_scores_length_raises_error():
    ratings = pd.DataFrame({"userId": [1, 1], "movieId": [10, 11], "rating": [2.0, 5.0], "timestamp": [1, 2]})
    with pytest.raises(ValueError, match="Each rating needs one retrieval score"):
        point_in_time_examples(ratings, retrieval_scores=np.array([0.1], dtype="float32"))


def test_point_in_time_unsorted_ratings_raises_error():
    ratings = pd.DataFrame({"userId": [1, 1], "movieId": [10, 11], "rating": [2.0, 5.0], "timestamp": [2, 1]})
    with pytest.raises(ValueError, match="ratings must be sorted chronologically"):
        point_in_time_examples(ratings, retrieval_scores=np.array([0.1, 0.2], dtype="float32"))


def test_serving_stats_captures_cutoff_snapshot():
    state = FeatureState(
        user_counts={"u1": 5},
        item_counts={"m1": 10},
        item_last_timestamp={"m1": 1700000000.0},
    )
    stats = serving_stats(state, reference_timestamp=1700000500.0)
    assert stats["user_counts"] == {"u1": 5}
    assert stats["item_counts"] == {"m1": 10}
    assert stats["item_last_timestamp"] == {"m1": 1700000000.0}
    assert stats["reference_timestamp"] == 1700000500.0


def test_simultaneous_events_do_not_leak_into_same_timestamp_features():
    df = pd.DataFrame({
        "userId": ["u1", "u1", "u1"],
        "movieId": ["m1", "m2", "m3"],
        "rating": [5.0, 5.0, 5.0],
        "timestamp": [100.0, 100.0, 200.0],
    })
    features, _, state = point_in_time_examples(df, retrieval_scores=np.array([0.5, 0.5, 0.5], dtype="float32"))
    # Event 0 at t=100 sees user_count = 0
    assert features[0, 0] == 0.0
    # Event 1 at t=100 also sees user_count = 0 (no leakage from Event 0 at same timestamp)
    assert features[1, 0] == 0.0
    # Event 2 at t=200 sees user_count = 2 (sees both events from t=100)
    assert np.expm1(features[2, 0]) == pytest.approx(2.0)
    # State after completion has all 3 events
    assert state.user_counts["u1"] == 3


def test_point_in_time_examples_empty_dataframe_returns_correct_shape():
    empty_df = pd.DataFrame(columns=["userId", "movieId", "rating", "timestamp"])
    empty_scores = np.empty((0,), dtype="float32")
    features, labels, state = point_in_time_examples(empty_df, empty_scores)
    assert features.shape == (0, 4)
    assert labels.shape == (0,)
    assert features.dtype == np.float32
    assert labels.dtype == np.float32


def test_serving_state_deepcopy_protects_against_validation_leakage():
    train_df = pd.DataFrame({
        "userId": ["u1", "u2"],
        "movieId": ["m1", "m2"],
        "rating": [5.0, 5.0],
        "timestamp": [100.0, 200.0],
    })
    _, _, state = point_in_time_examples(train_df, np.array([0.5, 0.5], dtype="float32"))
    serving_state = copy.deepcopy(state)

    val_df = pd.DataFrame({
        "userId": ["u1", "u3"],
        "movieId": ["m1", "m3"],
        "rating": [5.0, 5.0],
        "timestamp": [300.0, 400.0],
    })
    _, _, mutated_state = point_in_time_examples(val_df, np.array([0.5, 0.5], dtype="float32"), state=state)

    stats = serving_stats(serving_state, reference_timestamp=200.0)
    assert "u3" not in stats["user_counts"]
    assert stats["user_counts"]["u1"] == 1
    assert stats["item_counts"]["m1"] == 1
    assert stats["item_last_timestamp"]["m1"] == 100.0
    assert mutated_state.user_counts["u1"] == 2
    assert mutated_state.user_counts["u3"] == 1


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf")])
def test_hydrate_candidate_features_non_finite_score_raises_value_error(bad_score: float):
    stats = {
        "user_counts": {"u1": 2},
        "item_counts": {"m1": 3},
        "item_last_timestamp": {"m1": 100.0},
    }
    with pytest.raises(ValueError, match="non-finite"):
        hydrate_candidate_features(
            stats=stats,
            user_id="u1",
            candidates=[("m1", bad_score)],
            reference_timestamp=200.0,
        )


def test_hydrate_candidate_features_clamps_negative_age_to_zero():
    stats = {
        "user_counts": {"u1": 1},
        "item_counts": {"m1": 1},
        "item_last_timestamp": {"m1": 500.0},
    }
    features = hydrate_candidate_features(
        stats=stats,
        user_id="u1",
        candidates=[("m1", 0.75)],
        reference_timestamp=100.0,
    )
    assert features.shape == (1, 4)
    assert features.dtype == np.float32
    assert features[0, 2] == pytest.approx(1.0)
    assert features[0, 3] == pytest.approx(0.75)
