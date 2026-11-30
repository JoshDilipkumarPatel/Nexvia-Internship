import pandas as pd
import pytest

from recommender.data import chronological_split, implicit_positive


def test_chronological_split_has_no_future_leakage():
    ratings = pd.DataFrame(
        {"timestamp": range(100), "userId": range(100), "movieId": range(100), "rating": [5.0] * 100}
    )
    train, validation, test = chronological_split(ratings)
    assert train.timestamp.max() < validation.timestamp.min() < test.timestamp.min()
    assert (len(train), len(validation), len(test)) == (70, 10, 20)


def test_chronological_split_invalid_fractions_raises_value_error():
    ratings = pd.DataFrame({"timestamp": range(10), "userId": range(10), "movieId": range(10), "rating": [5.0] * 10})
    with pytest.raises(ValueError, match="fractions must be positive"):
        chronological_split(ratings, validation_fraction=0.6, test_fraction=0.5)


def test_implicit_positive_filters_ratings_below_threshold():
    ratings = pd.DataFrame({"rating": [1.0, 3.5, 4.0, 5.0], "movieId": [1, 2, 3, 4]})
    positives = implicit_positive(ratings, minimum_rating=4.0)
    assert len(positives) == 2
    assert set(positives["movieId"]) == {3, 4}


def test_chronological_split_on_demo_data():
    ratings = pd.read_csv("data/raw/demo_ratings.csv")
    train, val, test = chronological_split(ratings, validation_fraction=0.1, test_fraction=0.2)
    assert len(train) == 2800
    assert len(val) == 400
    assert len(test) == 800
    assert train.timestamp.max() < val.timestamp.min()
    assert val.timestamp.max() < test.timestamp.min()


def test_chronological_split_empty_dataset_raises_value_error():
    empty_df = pd.DataFrame(columns=["userId", "movieId", "rating", "timestamp"])
    with pytest.raises(ValueError, match="Chronological split resulted in an empty partition"):
        chronological_split(empty_df, validation_fraction=0.1, test_fraction=0.2)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_chronological_split_small_dataset_empty_partition_raises_value_error(n: int):
    df = pd.DataFrame({
        "timestamp": list(range(n)),
        "userId": list(range(n)),
        "movieId": list(range(n)),
        "rating": [4.0] * n,
    })
    with pytest.raises(ValueError, match="Chronological split resulted in an empty partition"):
        chronological_split(df, validation_fraction=0.1, test_fraction=0.2)


def test_chronological_split_boundary_timestamp_ties_grouped_strictly():
    ts_boundary_val = [10, 20, 30, 40, 50, 50, 50, 60, 70, 80]
    df = pd.DataFrame({
        "userId": range(10),
        "movieId": range(10),
        "rating": [4.0] * 10,
        "timestamp": ts_boundary_val,
    })
    train, val, test = chronological_split(df, validation_fraction=0.2, test_fraction=0.2)
    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    assert train.timestamp.max() < val.timestamp.min() <= val.timestamp.max() < test.timestamp.min()
    assert len(set(train.timestamp).intersection(set(val.timestamp))) == 0
    assert len(set(val.timestamp).intersection(set(test.timestamp))) == 0


def test_chronological_split_boundary_test_tie_grouped_strictly():
    ts_boundary_test = [10, 20, 30, 40, 50, 60, 70, 70, 70, 80]
    df = pd.DataFrame({
        "userId": range(10),
        "movieId": range(10),
        "rating": [4.0] * 10,
        "timestamp": ts_boundary_test,
    })
    train, val, test = chronological_split(df, validation_fraction=0.2, test_fraction=0.2)
    assert len(train) > 0 and len(val) > 0 and len(test) > 0
    assert train.timestamp.max() < val.timestamp.min() <= val.timestamp.max() < test.timestamp.min()
    assert len(set(train.timestamp).intersection(set(val.timestamp))) == 0
    assert len(set(val.timestamp).intersection(set(test.timestamp))) == 0


def test_chronological_split_insufficient_unique_timestamps_raises_value_error():
    df_all_same = pd.DataFrame({
        "userId": range(10),
        "movieId": range(10),
        "rating": [4.0] * 10,
        "timestamp": [50] * 10,
    })
    with pytest.raises(ValueError, match="Cannot split chronologically without crossing identical timestamp boundaries"):
        chronological_split(df_all_same, validation_fraction=0.2, test_fraction=0.2)

    df_two_unique = pd.DataFrame({
        "userId": range(6),
        "movieId": range(6),
        "rating": [4.0] * 6,
        "timestamp": [10, 10, 10, 20, 20, 20],
    })
    with pytest.raises(ValueError, match="Cannot split chronologically without crossing identical timestamp boundaries"):
        chronological_split(df_two_unique, validation_fraction=0.2, test_fraction=0.2)


def test_implicit_positive_empty_dataframe_returns_empty_with_columns():
    empty_df = pd.DataFrame(columns=["userId", "movieId", "rating", "timestamp"])
    positives = implicit_positive(empty_df, minimum_rating=4.0)
    assert positives.empty
    assert list(positives.columns) == ["userId", "movieId", "rating", "timestamp"]


def test_chronological_split_none_raises_value_error():
    with pytest.raises(ValueError, match="empty partition"):
        chronological_split(None)
