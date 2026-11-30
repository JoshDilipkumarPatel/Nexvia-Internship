from __future__ import annotations

import os

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
from scipy.optimize import minimize
import tensorflow as tf


class PlattCalibrationLayer(tf.keras.layers.Layer):
    """Monotonic post-hoc Platt calibration operating on probabilities."""

    def __init__(self, scale: float = 1.0, bias: float = 0.0, **kwargs):
        super().__init__(**kwargs)
        self.scale = float(scale)
        self.bias = float(bias)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        clipped = tf.clip_by_value(inputs, 1e-6, 1.0 - 1e-6)
        logits = tf.math.log(clipped / (1.0 - clipped))
        return tf.math.sigmoid(self.scale * logits + self.bias)

    def get_config(self) -> dict:
        config = super().get_config()
        config.update({"scale": self.scale, "bias": self.bias})
        return config


def build_dcn(feature_count: int, normalizer: tf.keras.layers.Layer | None = None) -> tf.keras.Model:
    """A compact Deep & Cross Network for candidate re-ranking."""
    inputs = tf.keras.Input(shape=(feature_count,), dtype=tf.float32, name="features")
    normalized = normalizer(inputs) if normalizer is not None else inputs
    cross = normalized
    for _ in range(2):
        projection = tf.keras.layers.Dense(feature_count, use_bias=True)(cross)
        cross = normalized * projection + cross
    deep = tf.keras.layers.Dense(128, activation="relu")(normalized)
    deep = tf.keras.layers.Dropout(0.1)(deep)
    deep = tf.keras.layers.Dense(64, activation="relu")(deep)
    merged = tf.keras.layers.Concatenate()([cross, deep])
    output = tf.keras.layers.Dense(1, activation="sigmoid", name="click_probability")(merged)
    model = tf.keras.Model(inputs, output, name="dcn_ranker")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(2e-3),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )
    return model


def build_wide_and_deep(feature_count: int, normalizer: tf.keras.layers.Layer | None = None) -> tf.keras.Model:
    """Wide & Deep baseline model combining linear and deep branches before sigmoid output."""
    inputs = tf.keras.Input(shape=(feature_count,), dtype=tf.float32, name="features")
    normalized = normalizer(inputs) if normalizer is not None else inputs
    wide_logits = tf.keras.layers.Dense(1, use_bias=True, name="wide_linear")(normalized)
    deep = tf.keras.layers.Dense(64, activation="relu")(normalized)
    deep = tf.keras.layers.Dropout(0.2)(deep)
    deep = tf.keras.layers.Dense(32, activation="relu")(deep)
    deep_logits = tf.keras.layers.Dense(1, use_bias=False, name="deep_logits")(deep)
    summed_logits = tf.keras.layers.Add(name="wide_deep_logits")([wide_logits, deep_logits])
    output = tf.keras.layers.Activation("sigmoid", name="click_probability")(summed_logits)
    model = tf.keras.Model(inputs, output, name="wide_and_deep_ranker")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(name="auc")],
    )
    return model


def fit_platt_calibration(probabilities: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Fit positive-slope Platt scaling (scale, bias) minimizing validation log-loss."""
    probs = np.clip(np.asarray(probabilities, dtype=np.float64).reshape(-1), 1e-6, 1.0 - 1e-6)
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if len(probs) == 0 or len(np.unique(y)) < 2:
        return 1.0, 0.0
    logits = np.log(probs / (1.0 - probs))

    def objective(params: np.ndarray) -> float:
        scale, bias = float(params[0]), float(params[1])
        z = np.clip(scale * logits + bias, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    result = minimize(
        objective,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        bounds=[(1e-3, 20.0), (-10.0, 10.0)],
    )
    if not result.success and not np.isfinite(result.fun):
        return 1.0, 0.0
    return float(result.x[0]), float(result.x[1])


def calibrate_ranker_model(
    model: tf.keras.Model,
    x_val: np.ndarray,
    y_val: np.ndarray,
    feature_count: int,
) -> tuple[tf.keras.Model, dict[str, float]]:
    """Wrap a trained ranker model with post-hoc Platt calibration fitted on validation data."""
    raw_probs = model.predict(x_val, batch_size=1024, verbose=0).reshape(-1)
    scale, bias = fit_platt_calibration(raw_probs, y_val)
    inputs = tf.keras.Input(shape=(feature_count,), dtype=tf.float32, name="features")
    raw_out = model(inputs, training=False)
    calibrated_out = PlattCalibrationLayer(scale=scale, bias=bias, name="click_probability")(raw_out)
    calibrated_model = tf.keras.Model(inputs, calibrated_out, name=f"{model.name}_calibrated")
    return calibrated_model, {"scale": scale, "bias": bias}
