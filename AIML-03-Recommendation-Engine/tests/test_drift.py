from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from recommender.evaluation.drift import (
    classify_psi,
    distribution_summary,
    evaluate_feature_drift,
    evaluate_prediction_drift,
    population_stability_index,
)


def test_psi_identical_distributions_returns_exact_zero():
    arr = np.linspace(0.0, 1.0, 200)
    assert population_stability_index(arr, arr) == 0.0

    const_arr = np.full(100, 3.14)
    assert population_stability_index(const_arr, const_arr) == 0.0


def test_psi_distinguishes_stable_moderate_and_significant_drift():
    rng = np.random.default_rng(7)
    ref = rng.uniform(0.1, 0.9, size=500)
    stable = rng.uniform(0.1, 0.9, size=500)
    moderate = rng.beta(1.5, 1.0, size=500) * 0.8 + 0.1
    shifted = np.clip(rng.normal(0.88, 0.05, size=500), 0.0, 1.0)

    psi_stable = population_stability_index(ref, stable)
    psi_moderate = population_stability_index(ref, moderate)
    psi_shifted = population_stability_index(ref, shifted)

    assert psi_stable < 0.1
    assert classify_psi(psi_stable) == "stable"
    assert 0.1 <= psi_moderate < 0.25
    assert classify_psi(psi_moderate) == "moderate_drift"
    assert psi_shifted >= 0.25
    assert classify_psi(psi_shifted) == "significant_drift"


def test_psi_constant_expected_and_zero_count_bins():
    expected_const = np.full(100, 5.0)
    shifted = np.full(100, 6.0)
    psi = population_stability_index(expected_const, shifted)
    assert np.isfinite(psi)
    assert psi >= 0.25

    # Expected spans [0, 1], actual concentrated in upper tail leaving zero-count bins
    ref = np.linspace(0.0, 1.0, 100)
    act = np.full(50, 1.5)
    psi_tail = population_stability_index(ref, act, bins=10)
    assert np.isfinite(psi_tail)
    assert psi_tail >= 0.25


def test_psi_and_summary_reject_invalid_inputs():
    with pytest.raises(ValueError, match="non-empty"):
        population_stability_index([], [1.0, 2.0])
    with pytest.raises(ValueError, match="non-empty"):
        population_stability_index([1.0, 2.0], [])
    with pytest.raises(ValueError, match="finite"):
        population_stability_index([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(ValueError, match="finite"):
        population_stability_index([1.0, 2.0], [1.0, np.inf])
    with pytest.raises(ValueError, match="bins"):
        population_stability_index([1.0, 2.0], [1.0, 2.0], bins=0)
    with pytest.raises(ValueError, match="eps"):
        population_stability_index([1.0, 2.0], [1.0, 2.0], eps=0.0)
    with pytest.raises(ValueError, match="non-empty"):
        distribution_summary([])


def test_feature_and_prediction_drift_reports():
    rng = np.random.default_rng(42)
    ref_df = pd.DataFrame({
        "user_history_log": rng.uniform(0.0, 3.0, 200),
        "item_popularity_log": rng.uniform(0.5, 4.0, 200),
        "item_recency_decay": rng.uniform(0.2, 1.0, 200),
        "retrieval_similarity": rng.uniform(0.1, 0.9, 200),
    })
    cur_df = pd.DataFrame({
        "user_history_log": rng.uniform(0.0, 3.0, 200),
        "item_popularity_log": rng.uniform(0.5, 4.0, 200),
        "item_recency_decay": rng.uniform(0.2, 1.0, 200),
        "retrieval_similarity": np.clip(rng.normal(0.95, 0.02, 200), 0.0, 1.0),
    })
    report = evaluate_feature_drift(ref_df, cur_df)
    assert report["overall_status"] == "significant_drift"
    assert report["drift_detected"] is True
    assert "retrieval_similarity" in report["significant_features"]
    assert set(report["features"].keys()) == set(ref_df.columns)

    pred_report = evaluate_prediction_drift(ref_df["retrieval_similarity"], ref_df["retrieval_similarity"])
    assert pred_report["max_psi"] == 0.0
    assert pred_report["overall_status"] == "stable"

    with pytest.raises(ValueError, match="missing reference feature"):
        evaluate_feature_drift({"a": [1.0, 2.0], "b": [3.0, 4.0]}, {"a": [1.0, 2.0]})


def test_drift_cli_reports_json_and_fail_on_drift(tmp_path: Path):
    ref_file = tmp_path / "ref.jsonl"
    cur_same = tmp_path / "cur_same.jsonl"
    cur_shifted = tmp_path / "cur_shifted.jsonl"

    ref_scores = np.linspace(0.05, 0.95, 200).tolist()
    shifted_scores = [0.99] * 200

    ref_file.write_text(json.dumps({"recommended": ["1"], "relevant": ["1"], "scores": ref_scores}) + "\n")
    cur_same.write_text(json.dumps({"recommended": ["1"], "relevant": ["1"], "scores": ref_scores}) + "\n")
    cur_shifted.write_text(json.dumps({"recommended": ["1"], "relevant": ["1"], "scores": shifted_scores}) + "\n")

    ok_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "recommender.evaluation.drift",
            "--reference",
            str(ref_file),
            "--current",
            str(cur_same),
            "--fail-on-drift",
        ],
        capture_output=True,
        text=True,
    )
    assert ok_proc.returncode == 0, ok_proc.stderr
    ok_payload = json.loads(ok_proc.stdout)
    assert ok_payload["max_psi"] == 0.0
    assert ok_payload["drift_detected"] is False

    fail_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "recommender.evaluation.drift",
            "--reference",
            str(ref_file),
            "--current",
            str(cur_shifted),
            "--fail-on-drift",
        ],
        capture_output=True,
        text=True,
    )
    assert fail_proc.returncode != 0
    assert "Drift threshold exceeded" in fail_proc.stderr
    fail_payload = json.loads(fail_proc.stdout)
    assert fail_payload["drift_detected"] is True
    assert fail_payload["overall_status"] == "significant_drift"
