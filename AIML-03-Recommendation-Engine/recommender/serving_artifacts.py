"""Stable SavedModel contracts shared by training, FAISS, and serving.

Keras export behavior differs between TensorFlow releases. These wrappers make
the public signatures explicit so a trained artifact works with both the API
and Triton without relying on auto-generated tensor names.
"""
from __future__ import annotations

import shutil
import uuid
from pathlib import Path
import tensorflow as tf


class TowerExport(tf.Module):
    def __init__(self, tower: tf.keras.Model):
        super().__init__()
        self.tower = tower

    @tf.function(input_signature=[tf.TensorSpec(shape=[None], dtype=tf.string, name="ids")])
    def serve(self, ids: tf.Tensor) -> dict[str, tf.Tensor]:
        return {"embedding": self.tower(ids)}


class RankerExport(tf.Module):
    def __init__(self, model: tf.keras.Model, feature_count: int):
        super().__init__()
        self.model = model
        self.feature_count = feature_count
        self.serve = tf.function(
            self._serve,
            input_signature=[tf.TensorSpec(shape=[None, feature_count], dtype=tf.float32, name="features")],
        )

    def _serve(self, features: tf.Tensor) -> dict[str, tf.Tensor]:
        return {"click_probability": self.model(features, training=False)}


def export_tower(tower: tf.keras.Model, output: Path) -> None:
    module = TowerExport(tower)
    signatures = {"serve": module.serve, "serving_default": module.serve}
    tf.saved_model.save(module, str(output), signatures=signatures)


def export_ranker(model: tf.keras.Model, feature_count: int, output: Path) -> None:
    module = RankerExport(model, feature_count)
    signatures = {"serve": module.serve, "serving_default": module.serve}
    tf.saved_model.save(module, str(output), signatures=signatures)


def _sync_savedmodel_dir(src: Path, dst: Path) -> Path:
    if not src.exists() or not (src / "saved_model.pb").exists():
        raise FileNotFoundError(f"Expected SavedModel at {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging = dst.parent / f".tmp_{dst.name}_{uuid.uuid4().hex[:8]}"
    shutil.copytree(src, staging)
    if dst.exists():
        shutil.rmtree(dst)
    staging.rename(dst)
    return dst


def sync_triton_repository(artifacts_dir: Path, triton_repo_dir: Path, version: str = "1") -> dict[str, Path]:
    """Synchronize trained retrieval and ranker SavedModels into a Triton model repository."""
    mapping = {
        "retrieval_user": artifacts_dir / "retrieval" / "user_tower",
        "dcn_ranker": artifacts_dir / "ranker" / "dcn_ranker",
    }
    synced: dict[str, Path] = {}
    for model_name, src_dir in mapping.items():
        dst_dir = triton_repo_dir / model_name / version / "model.savedmodel"
        synced[model_name] = _sync_savedmodel_dir(src_dir, dst_dir)
    return synced
