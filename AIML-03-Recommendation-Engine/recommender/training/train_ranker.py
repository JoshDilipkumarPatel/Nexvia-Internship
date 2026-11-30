from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

import numpy as np
import pandas as pd
import tensorflow as tf

from recommender.data import chronological_split
from recommender.evaluation.metrics import auc_roc, expected_calibration_error, log_loss
from recommender.models.ranker import build_dcn, build_wide_and_deep, calibrate_ranker_model
from recommender.ranking_features import serving_stats
from recommender.serving_artifacts import export_ranker
from recommender.training.candidate_examples import CandidateScorer, candidate_ranking_examples


def _evaluate_validation(
    raw_model: tf.keras.Model,
    calibrated_model: tf.keras.Model,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    calibration_params: dict[str, float],
) -> dict[str, float | dict[str, float]]:
    raw_probs = raw_model.predict(x_validation, batch_size=1024, verbose=0).reshape(-1)
    cal_probs = calibrated_model.predict(x_validation, batch_size=1024, verbose=0).reshape(-1)
    return {
        "val_auc": auc_roc(y_validation, cal_probs),
        "val_ece": expected_calibration_error(y_validation, cal_probs),
        "val_logloss": log_loss(y_validation, cal_probs),
        "raw_val_ece": expected_calibration_error(y_validation, raw_probs),
        "raw_val_logloss": log_loss(y_validation, raw_probs),
        "calibration": calibration_params,
    }


def train_and_export_rankers(
    ratings_path: Path,
    output_dir: Path,
    artifacts_dir: Path,
    epochs: int = 12,
    hard_negatives: int = 4,
    batch_size: int = 256,
    seed: int = 7,
) -> dict:
    train, validation, _ = chronological_split(pd.read_csv(ratings_path))
    scorer = CandidateScorer(artifacts_dir)
    x_train, y_train, state, train_diagnostics = candidate_ranking_examples(train, scorer, hard_negatives)
    serving_state = copy.deepcopy(state)
    x_validation, y_validation, _, validation_diagnostics = candidate_ranking_examples(
        validation, scorer, hard_negatives, state
    )
    if not len(x_train) or not len(x_validation):
        raise ValueError("Ranker requires positive events in both chronological train and validation windows")

    feature_count = x_train.shape[1]
    tf.keras.utils.set_random_seed(seed)

    dcn_normalizer = tf.keras.layers.Normalization()
    dcn_normalizer.adapt(x_train)
    dcn_model = build_dcn(feature_count, dcn_normalizer)
    dcn_model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
    )
    dcn_calibrated, dcn_cal_params = calibrate_ranker_model(dcn_model, x_validation, y_validation, feature_count)

    wd_normalizer = tf.keras.layers.Normalization()
    wd_normalizer.adapt(x_train)
    wd_model = build_wide_and_deep(feature_count, wd_normalizer)
    wd_model.fit(
        x_train,
        y_train,
        validation_data=(x_validation, y_validation),
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
    )
    wd_calibrated, wd_cal_params = calibrate_ranker_model(wd_model, x_validation, y_validation, feature_count)

    output_dir.mkdir(parents=True, exist_ok=True)
    export_ranker(dcn_calibrated, feature_count, output_dir / "dcn_ranker")
    export_ranker(wd_calibrated, feature_count, output_dir / "wide_and_deep_ranker")

    dcn_metrics = _evaluate_validation(dcn_model, dcn_calibrated, x_validation, y_validation, dcn_cal_params)
    wd_metrics = _evaluate_validation(wd_model, wd_calibrated, x_validation, y_validation, wd_cal_params)
    metrics_payload = {
        "dcn_ranker": dcn_metrics,
        "wide_and_deep_ranker": wd_metrics,
        "val_auc": dcn_metrics["val_auc"],
        "val_ece": dcn_metrics["val_ece"],
        "val_logloss": dcn_metrics["val_logloss"],
        "train_examples": int(len(x_train)),
        "validation_examples": int(len(x_validation)),
    }
    (output_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (output_dir / "candidate_diagnostics.json").write_text(
        json.dumps({"train": train_diagnostics, "validation": validation_diagnostics}, indent=2),
        encoding="utf-8",
    )
    # A freshly-trained ranker is observational only. The offline gate is the
    # sole component allowed to mark it deployable.
    (output_dir / "ranking_policy.json").write_text(
        json.dumps({"status": "shadow", "reason": "Awaiting chronological offline promotion gate"}, indent=2),
        encoding="utf-8",
    )
    (output_dir / "feature_schema.json").write_text(
        json.dumps(
            {"features": ["user_history_log", "item_popularity_log", "item_recency_decay", "retrieval_similarity"]},
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "feature_stats.json").write_text(
        json.dumps(serving_stats(serving_state, float(train.timestamp.max()))),
        encoding="utf-8",
    )
    return metrics_payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True, help="root containing retrieval/user_tower and item_tower")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--hard-negatives", type=int, default=4)
    args = parser.parse_args()
    metrics = train_and_export_rankers(
        ratings_path=args.ratings,
        output_dir=args.output,
        artifacts_dir=args.artifacts,
        epochs=args.epochs,
        hard_negatives=args.hard_negatives,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
