from __future__ import annotations

import json
import os
import time
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import tensorflow as tf

from recommender.evaluation.compare_variants import evaluate
from recommender.evaluation.metrics import log_loss as calc_log_loss
from recommender.evaluation.offline import (
    category_stratified_popularity_baseline,
    evaluate_predictions,
)
from recommender.models.ranker import (
    PlattCalibrationLayer,
    build_dcn,
    build_wide_and_deep,
    calibrate_ranker_model,
    fit_platt_calibration,
)
from recommender.service.recommender import TwoStageRecommender

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")


# ============================================================================
# 1. DCN-v2 Architecture & Forward Pass
# ============================================================================


def test_dcn_v2_model_architecture():
    feature_count = 4
    model = build_dcn(feature_count=feature_count)

    assert model.name == "dcn_ranker"
    assert model.input_shape == (None, feature_count)
    assert model.output_shape == (None, 1)

    layer_names = [layer.name for layer in model.layers]
    # Verify input layer, concatenate layer, and output sigmoid layer exist
    assert any("features" in name or "input" in name for name in layer_names)
    assert any("concatenate" in name for name in layer_names)
    assert "click_probability" in layer_names

    output_layer = model.get_layer("click_probability")
    assert output_layer.activation.__name__ == "sigmoid"


def test_dcn_v2_forward_pass_output_shape_and_range():
    feature_count = 4
    model = build_dcn(feature_count=feature_count)

    for batch_size in [1, 7, 32, 100]:
        dummy_inputs = tf.random.normal(shape=(batch_size, feature_count), dtype=tf.float32)
        outputs = model(dummy_inputs, training=False)

        assert outputs.shape == (batch_size, 1)
        assert outputs.dtype == tf.float32

        vals = outputs.numpy().reshape(-1)
        assert np.all(vals >= 0.0)
        assert np.all(vals <= 1.0)
        assert np.all(np.isfinite(vals))


def test_dcn_v2_with_normalizer_layer():
    feature_count = 4
    normalizer = tf.keras.layers.Normalization(axis=-1)
    sample_data = np.random.uniform(0.0, 10.0, size=(64, feature_count)).astype(np.float32)
    normalizer.adapt(sample_data)

    model = build_dcn(feature_count=feature_count, normalizer=normalizer)
    test_batch = tf.constant(sample_data[:5])
    preds = model(test_batch, training=False)

    assert preds.shape == (5, 1)
    assert np.all((preds.numpy() >= 0.0) & (preds.numpy() <= 1.0))


def test_dcn_v2_gradient_flow_through_cross_and_deep_branches():
    feature_count = 4
    model = build_dcn(feature_count=feature_count)
    loss_fn = tf.keras.losses.BinaryCrossentropy()

    x = tf.random.normal((16, feature_count), dtype=tf.float32)
    y = tf.constant([[1.0], [0.0]] * 8, dtype=tf.float32)

    with tf.GradientTape() as tape:
        preds = model(x, training=True)
        loss = loss_fn(y, preds)

    grads = tape.gradient(loss, model.trainable_variables)
    assert grads is not None
    assert len(grads) == len(model.trainable_variables)
    for grad, var in zip(grads, model.trainable_variables):
        assert grad is not None, f"Gradient for {var.name} is None"
        grad_norm = tf.norm(grad).numpy()
        assert np.isfinite(grad_norm)
        assert grad_norm > 0.0, f"Gradient for {var.name} is zero"


# ============================================================================
# 2. Wide & Deep Baseline Architecture & Forward Pass
# ============================================================================


def test_wide_and_deep_architecture():
    feature_count = 4
    model = build_wide_and_deep(feature_count=feature_count)

    assert model.name == "wide_and_deep_ranker"
    assert model.input_shape == (None, feature_count)
    assert model.output_shape == (None, 1)

    layer_names = [layer.name for layer in model.layers]
    # Linear wide branch
    assert "wide_linear" in layer_names
    # Deep branch logits
    assert "deep_logits" in layer_names
    # Summation and final activation
    assert "wide_deep_logits" in layer_names
    assert "click_probability" in layer_names

    wide_layer = model.get_layer("wide_linear")
    assert wide_layer.units == 1
    assert wide_layer.use_bias is True

    deep_logits = model.get_layer("deep_logits")
    assert deep_logits.units == 1
    assert deep_logits.use_bias is False

    final_act = model.get_layer("click_probability")
    assert "sigmoid" in final_act.name or final_act.activation.__name__ == "sigmoid"


def test_wide_and_deep_forward_pass_output_shape_and_range():
    feature_count = 4
    model = build_wide_and_deep(feature_count=feature_count)

    for batch_size in [1, 5, 25, 100]:
        dummy_inputs = tf.random.uniform((batch_size, feature_count), minval=-2.0, maxval=2.0, dtype=tf.float32)
        outputs = model(dummy_inputs, training=False)

        assert outputs.shape == (batch_size, 1)
        assert outputs.dtype == tf.float32

        vals = outputs.numpy().reshape(-1)
        assert np.all(vals >= 0.0)
        assert np.all(vals <= 1.0)
        assert np.all(np.isfinite(vals))


def test_wide_and_deep_gradient_flow_to_wide_and_deep_branches():
    feature_count = 4
    model = build_wide_and_deep(feature_count=feature_count)
    loss_fn = tf.keras.losses.BinaryCrossentropy()

    x = tf.random.normal((16, feature_count), dtype=tf.float32)
    y = tf.constant([[1.0], [0.0]] * 8, dtype=tf.float32)

    with tf.GradientTape() as tape:
        preds = model(x, training=True)
        loss = loss_fn(y, preds)

    grads = tape.gradient(loss, model.trainable_variables)
    assert len(grads) == len(model.trainable_variables)
    for grad, var in zip(grads, model.trainable_variables):
        assert grad is not None, f"Gradient for {var.name} is None"
        norm = tf.norm(grad).numpy()
        assert np.isfinite(norm)
        assert norm > 0.0, f"Gradient for {var.name} is zero"


# ============================================================================
# 3. PlattCalibrationLayer & fit_platt_calibration
# ============================================================================


def test_platt_calibration_layer_config_and_serialization():
    layer = PlattCalibrationLayer(scale=1.45, bias=-0.35)
    assert layer.scale == 1.45
    assert layer.bias == -0.35

    config = layer.get_config()
    assert config["scale"] == 1.45
    assert config["bias"] == -0.35

    reconstructed = PlattCalibrationLayer.from_config(config)
    assert reconstructed.scale == 1.45
    assert reconstructed.bias == -0.35


def test_platt_calibration_monotonicity():
    # Positive scale ensures strictly monotonic transformation of probabilities
    layer = PlattCalibrationLayer(scale=1.2, bias=0.1)

    raw_probs = tf.constant(np.linspace(0.01, 0.99, 100, dtype=np.float32)[:, None])
    calibrated = layer(raw_probs).numpy().reshape(-1)

    # Strictly monotonically increasing
    diffs = np.diff(calibrated)
    assert np.all(diffs > 0), "Platt calibration with positive scale must preserve probability ordering"


def test_platt_calibration_boundary_clipping_safety():
    # Boundary values 0.0 and 1.0 must not produce NaN or Inf logits
    layer = PlattCalibrationLayer(scale=2.0, bias=0.0)
    boundary_inputs = tf.constant([[0.0], [1.0], [-10.0], [10.0], [1e-8], [1.0 - 1e-8]], dtype=tf.float32)
    outputs = layer(boundary_inputs).numpy().reshape(-1)

    assert np.all(np.isfinite(outputs))
    assert np.all(outputs >= 0.0)
    assert np.all(outputs <= 1.0)


def test_fit_platt_calibration_minimizes_log_loss():
    np.random.seed(42)
    # Generate systematically overconfident raw probabilities
    n = 1000
    z = np.random.normal(0, 1.0, size=n)
    true_p = 1.0 / (1.0 + np.exp(-z))
    y = (np.random.uniform(0, 1, size=n) < true_p).astype(np.float64)

    # Distorted/overconfident raw model probabilities
    distorted_probs = np.clip(true_p ** 0.5, 1e-4, 1.0 - 1e-4)

    scale, bias = fit_platt_calibration(distorted_probs, y)

    # Positive slope constraint
    assert scale > 0.0
    assert np.isfinite(scale)
    assert np.isfinite(bias)

    # Verify log-loss minimization
    raw_loss = calc_log_loss(y, distorted_probs)

    calibrated_layer = PlattCalibrationLayer(scale=scale, bias=bias)
    calibrated_probs = calibrated_layer(tf.constant(distorted_probs[:, None], dtype=tf.float32)).numpy().reshape(-1)
    calibrated_loss = calc_log_loss(y, calibrated_probs)

    assert calibrated_loss <= raw_loss + 1e-6, f"Calibrated loss {calibrated_loss} > raw loss {raw_loss}"


def test_fit_platt_calibration_edge_cases():
    # Empty inputs
    scale, bias = fit_platt_calibration(np.array([]), np.array([]))
    assert scale == 1.0 and bias == 0.0

    # Single-class degenerate labels (all 0s or all 1s)
    scale0, bias0 = fit_platt_calibration(np.array([0.2, 0.4, 0.6]), np.array([0.0, 0.0, 0.0]))
    assert scale0 == 1.0 and bias0 == 0.0

    scale1, bias1 = fit_platt_calibration(np.array([0.2, 0.4, 0.6]), np.array([1.0, 1.0, 1.0]))
    assert scale1 == 1.0 and bias1 == 0.0


def test_calibrate_ranker_model_wrapper():
    feature_count = 4
    model = build_dcn(feature_count=feature_count)

    x_val = np.random.normal(0, 1, size=(200, feature_count)).astype(np.float32)
    y_val = (np.random.uniform(0, 1, size=200) > 0.5).astype(np.float64)

    calibrated_model, params = calibrate_ranker_model(model, x_val, y_val, feature_count=feature_count)

    assert calibrated_model.name == f"{model.name}_calibrated"
    assert "scale" in params and "bias" in params
    assert params["scale"] > 0

    cal_preds = calibrated_model(x_val[:10], training=False).numpy().reshape(-1)
    assert len(cal_preds) == 10
    assert np.all((cal_preds >= 0.0) & (cal_preds <= 1.0))


# ============================================================================
# 4. Candidate Re-scoring Engine & Latency (< 15ms)
# ============================================================================


def test_recommender_rank_latency_under_15ms():
    artifacts_dir = Path("artifacts")
    rec = TwoStageRecommender(artifacts=artifacts_dir)

    # 100 realistic candidates
    candidates_100 = [(str(i), float(1.0 / (i + 1))) for i in range(1, 101)]

    # Warmup
    for _ in range(3):
        rec.rank("1", candidates_100, variant="treatment")

    latencies_ms: list[float] = []
    for _ in range(30):
        t0 = time.perf_counter()
        _ = rec.rank("1", candidates_100, variant="treatment")
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    p95_latency = float(np.percentile(latencies_ms, 95))
    p50_latency = float(np.percentile(latencies_ms, 50))

    assert p95_latency < 15.0, f"P95 rank latency {p95_latency:.2f}ms exceeds 15ms threshold"
    assert p50_latency < 10.0, f"P50 rank latency {p50_latency:.2f}ms exceeds 10ms"


def test_recommender_rank_scoring_and_descending_sort():
    artifacts_dir = Path("artifacts")
    rec = TwoStageRecommender(artifacts=artifacts_dir)

    candidates_100 = [(str(i), float(1.0 / (i + 1))) for i in range(1, 101)]

    for variant in ["treatment", "control"]:
        ranked = rec.rank("1", candidates_100, variant=variant)

        assert len(ranked) == 100
        for item in ranked:
            assert "item_id" in item
            assert "score" in item
            assert 0.0 <= item["score"] <= 1.0

        scores = [item["score"] for item in ranked]
        # Descending sort order
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1], f"Variant {variant} scores not sorted descending at index {i}"


def test_recommender_rank_with_force_ranker_and_explicit_timestamp():
    artifacts_dir = Path("artifacts")
    rec = TwoStageRecommender(artifacts=artifacts_dir)

    candidates = [("10", 0.8), ("20", 0.6), ("30", 0.4)]
    ranked = rec.rank("1", candidates, variant="treatment", request_timestamp=1700000000.0, force_ranker=True)

    assert len(ranked) == 3
    assert all("item_id" in r and "score" in r for r in ranked)


# ============================================================================
# 5. Empty Candidate List Handling
# ============================================================================


def test_empty_candidate_list_returns_empty_without_shape_mismatch():
    artifacts_dir = Path("artifacts")
    rec = TwoStageRecommender(artifacts=artifacts_dir)

    for variant in ["treatment", "control", "unknown_variant"]:
        for user in ["1", "99999", "cold_user"]:
            res = rec.rank(user, [], variant=variant)
            assert res == [], f"Expected empty list for variant={variant}, user={user}, got {res}"


# ============================================================================
# 6. Empty Catalog Handling
# ============================================================================


def test_empty_catalog_handling_guarded_without_faiss_crash():
    artifacts_dir = Path("artifacts")
    rec = TwoStageRecommender(artifacts=artifacts_dir)

    # Simulate empty catalog in recommender
    rec.item_ids = []
    assert rec.candidates("1", count=10) == []
    assert rec.popularity_candidates(count=10) == []
    assert rec.candidates("1", count=0) == []
    assert rec.rank("1", [], variant="treatment") == []


def test_empty_faiss_index_handling():
    artifacts_dir = Path("artifacts")
    rec = TwoStageRecommender(artifacts=artifacts_dir)

    mock_index = MagicMock()
    mock_index.ntotal = 0
    rec.index = mock_index

    # Must return empty list cleanly without invoking mock_index.search
    res = rec.candidates("1", count=10)
    assert res == []
    mock_index.search.assert_not_called()


# ============================================================================
# 7. Offline Variant Comparison Gate
# ============================================================================


def test_offline_variant_comparison_gate_metrics():
    control_path = Path("artifacts/eval/control.jsonl")
    treatment_path = Path("artifacts/eval/treatment.jsonl")

    assert control_path.exists(), "Control predictions file missing"
    assert treatment_path.exists(), "Treatment predictions file missing"

    control_metrics = evaluate(control_path, k=10)
    treatment_metrics = evaluate(treatment_path, k=10)

    # Treatment (DCN-v2) must beat Control (Wide & Deep) on NDCG@10 and Recall@10
    recall_delta = treatment_metrics["recall@10"] - control_metrics["recall@10"]
    ndcg_delta = treatment_metrics["ndcg@10"] - control_metrics["ndcg@10"]

    assert recall_delta > 0.0, f"Treatment recall@10 delta {recall_delta} not positive"
    assert ndcg_delta > 0.0, f"Treatment ndcg@10 delta {ndcg_delta} not positive"


def test_ranking_policy_json_status_promoted():
    policy_path = Path("artifacts/ranker/ranking_policy.json")
    assert policy_path.exists(), "ranking_policy.json missing"

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    assert policy.get("status") == "promoted"
    assert "Passed chronological offline promotion gate" in policy.get("reason", "")
    assert "deltas" in policy
    assert policy["deltas"]["ndcg_delta"] > 0


def test_gate_rejects_treatment_regression(tmp_path):
    control_file = tmp_path / "control.jsonl"
    treatment_file = tmp_path / "treatment.jsonl"

    # Control has high relevance at rank 1, treatment has low relevance
    control_file.write_text(json.dumps({"recommended": ["1", "2"], "relevant": ["1"]}) + "\n")
    treatment_file.write_text(json.dumps({"recommended": ["2", "1"], "relevant": ["1"]}) + "\n")

    ctrl = evaluate(control_file, k=2)
    treat = evaluate(treatment_file, k=2)

    ndcg_delta = treat["ndcg@2"] - ctrl["ndcg@2"]
    assert ndcg_delta < 0, "Synthetic test case should show regression"


# ============================================================================
# 8. Category-Stratified Popularity Baseline Benchmark Comparison
# ============================================================================


def test_category_stratified_popularity_baseline_benchmark_comparison():
    ratings_path = Path("data/raw/demo_ratings.csv")
    movies_path = Path("data/raw/demo_movies.csv")
    treatment_path = Path("artifacts/eval/treatment.jsonl")
    control_path = Path("artifacts/eval/control.jsonl")

    assert ratings_path.exists() and movies_path.exists()
    assert treatment_path.exists() and control_path.exists()

    baseline = category_stratified_popularity_baseline(ratings_path, movies_path, k=10)
    treatment = evaluate_predictions(treatment_path, k=10)
    control = evaluate_predictions(control_path, k=10)

    # Verify DCN-v2 treatment beats category-stratified popularity baseline on NDCG@10
    delta_vs_baseline = treatment["ndcg@10"] - baseline["ndcg@10"]
    delta_vs_control = treatment["ndcg@10"] - control["ndcg@10"]

    assert delta_vs_baseline > 0.0, (
        f"DCN-v2 treatment NDCG@10 ({treatment['ndcg@10']:.4f}) failed to beat "
        f"Category-Stratified Popularity Baseline ({baseline['ndcg@10']:.4f})"
    )
    assert delta_vs_control > 0.0, (
        f"DCN-v2 treatment NDCG@10 ({treatment['ndcg@10']:.4f}) failed to beat "
        f"Wide & Deep Control ({control['ndcg@10']:.4f})"
    )
    assert treatment["recall@10"] >= baseline["recall@10"]
    assert treatment["recall@10"] > control["recall@10"]


# ============================================================================
# 9. SavedModel Export Signatures
# ============================================================================


def test_savedmodel_signatures_for_dcn_and_wide_and_deep():
    dcn_dir = Path("artifacts/ranker/dcn_ranker")
    wd_dir = Path("artifacts/ranker/wide_and_deep_ranker")

    assert dcn_dir.exists() and wd_dir.exists()

    dcn_loaded = tf.saved_model.load(str(dcn_dir))
    assert "serve" in dcn_loaded.signatures
    dcn_serve = dcn_loaded.signatures["serve"]

    wd_loaded = tf.saved_model.load(str(wd_dir))
    assert "serve" in wd_loaded.signatures
    wd_serve = wd_loaded.signatures["serve"]

    test_feat = tf.zeros((3, 4), dtype=tf.float32)
    dcn_out = dcn_serve(features=test_feat)["click_probability"]
    wd_out = wd_serve(features=test_feat)["click_probability"]

    assert dcn_out.shape == (3, 1)
    assert wd_out.shape == (3, 1)
    assert np.all((dcn_out.numpy() >= 0.0) & (dcn_out.numpy() <= 1.0))
    assert np.all((wd_out.numpy() >= 0.0) & (wd_out.numpy() <= 1.0))
