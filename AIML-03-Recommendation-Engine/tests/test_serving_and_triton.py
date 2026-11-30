from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
import tensorflow as tf

from recommender.models.ranker import build_dcn
from recommender.models.retrieval import UserTower
from recommender.serving_artifacts import export_ranker, export_tower, sync_triton_repository


def test_export_tower_and_ranker_expose_serve_and_serving_default(tmp_path: Path):
    user_tower = UserTower(["1", "2", "3"], embedding_dim=64)
    tower_dir = tmp_path / "user_tower"
    export_tower(user_tower, tower_dir)

    loaded_tower = tf.saved_model.load(str(tower_dir))
    assert "serve" in loaded_tower.signatures
    assert "serving_default" in loaded_tower.signatures

    ids = tf.constant(["1", "2"])
    out_serve = loaded_tower.signatures["serve"](ids=ids)["embedding"].numpy()
    out_default = loaded_tower.signatures["serving_default"](ids=ids)["embedding"].numpy()
    assert out_serve.shape == (2, 64)
    np.testing.assert_allclose(out_serve, out_default, atol=1e-6)

    dcn = build_dcn(4)
    ranker_dir = tmp_path / "dcn_ranker"
    export_ranker(dcn, 4, ranker_dir)

    loaded_ranker = tf.saved_model.load(str(ranker_dir))
    assert "serve" in loaded_ranker.signatures
    assert "serving_default" in loaded_ranker.signatures

    feats = tf.constant([[0.0, 0.0, 0.0, 0.0], [1.5, 2.0, 0.8, 0.9]], dtype=tf.float32)
    r_serve = loaded_ranker.signatures["serve"](features=feats)["click_probability"].numpy()
    r_default = loaded_ranker.signatures["serving_default"](features=feats)["click_probability"].numpy()
    assert r_serve.shape == (2, 1)
    np.testing.assert_allclose(r_serve, r_default, atol=1e-6)


def test_triton_config_pbtxt_contracts():
    user_cfg = Path("triton/model_repository/retrieval_user/config.pbtxt").read_text(encoding="utf-8")
    for token in [
        'name: "retrieval_user"',
        'platform: "tensorflow_savedmodel"',
        "max_batch_size: 1024",
        'name: "ids"',
        "TYPE_STRING",
        "dims: [ 1 ]",
        "reshape: { shape: [ ] }",
        'name: "embedding"',
        "TYPE_FP32",
        "dims: [ 64 ]",
        "TF_SIGNATURE_DEF",
        "dynamic_batching",
    ]:
        assert token in user_cfg, f"retrieval_user config missing {token}"

    ranker_cfg = Path("triton/model_repository/dcn_ranker/config.pbtxt").read_text(encoding="utf-8")
    for token in [
        'name: "dcn_ranker"',
        'platform: "tensorflow_savedmodel"',
        "max_batch_size: 1024",
        'name: "features"',
        "TYPE_FP32",
        "dims: [ 4 ]",
        'name: "click_probability"',
        "dims: [ 1 ]",
        "TF_SIGNATURE_DEF",
        "dynamic_batching",
    ]:
        assert token in ranker_cfg, f"dcn_ranker config missing {token}"


def test_synced_triton_savedmodels_match_calibrated_artifacts():
    sample_ids = tf.constant(["1", "2", "unknown"])
    probe = tf.constant(
        [[0.0, 0.0, 0.0, 0.0], [0.5, 1.0, 0.9, 0.8], [2.0, 3.0, 0.9, 0.95]],
        dtype=tf.float32,
    )

    # Verify all checked-in tower SavedModels expose both "serve" and "serving_default" with identical outputs
    tower_outputs: dict[str, np.ndarray] = {}
    for label, model_path in [
        ("triton_user", "triton/model_repository/retrieval_user/1/model.savedmodel"),
        ("art_user", "artifacts/retrieval/user_tower"),
        ("art_item", "artifacts/retrieval/item_tower"),
    ]:
        loaded = tf.saved_model.load(model_path)
        assert "serve" in loaded.signatures, f"{model_path} missing 'serve'"
        assert "serving_default" in loaded.signatures, f"{model_path} missing 'serving_default'"
        out_serve = loaded.signatures["serve"](ids=sample_ids)["embedding"].numpy()
        out_default = loaded.signatures["serving_default"](ids=sample_ids)["embedding"].numpy()
        assert out_serve.shape == (3, 64)
        np.testing.assert_allclose(out_serve, out_default, atol=1e-6)
        tower_outputs[label] = out_serve
    np.testing.assert_allclose(tower_outputs["triton_user"], tower_outputs["art_user"], atol=1e-6)

    # Verify all checked-in ranker SavedModels expose both "serve" and "serving_default" with identical outputs
    ranker_outputs: dict[str, np.ndarray] = {}
    for label, model_path in [
        ("triton_dcn", "triton/model_repository/dcn_ranker/1/model.savedmodel"),
        ("art_dcn", "artifacts/ranker/dcn_ranker"),
        ("art_wd", "artifacts/ranker/wide_and_deep_ranker"),
    ]:
        loaded = tf.saved_model.load(model_path)
        assert "serve" in loaded.signatures, f"{model_path} missing 'serve'"
        assert "serving_default" in loaded.signatures, f"{model_path} missing 'serving_default'"
        p_serve = loaded.signatures["serve"](features=probe)["click_probability"].numpy().reshape(-1)
        p_default = loaded.signatures["serving_default"](features=probe)["click_probability"].numpy().reshape(-1)
        np.testing.assert_allclose(p_serve, p_default, atol=1e-6)
        ranker_outputs[label] = p_serve
    np.testing.assert_allclose(ranker_outputs["triton_dcn"], ranker_outputs["art_dcn"], atol=1e-6)
    assert np.all((ranker_outputs["triton_dcn"] > 0.0) & (ranker_outputs["triton_dcn"] < 1.0))
    assert float(np.ptp(ranker_outputs["triton_dcn"])) > 1e-3, (
        f"Expected non-degenerate calibrated probabilities, got {ranker_outputs['triton_dcn']}"
    )


def test_sync_triton_repository_helper(tmp_path: Path):
    target_repo = tmp_path / "triton_repo"
    synced = sync_triton_repository(Path("artifacts"), target_repo)
    assert set(synced.keys()) == {"retrieval_user", "dcn_ranker"}
    assert (target_repo / "retrieval_user" / "1" / "model.savedmodel" / "saved_model.pb").exists()
    assert (target_repo / "dcn_ranker" / "1" / "model.savedmodel" / "saved_model.pb").exists()


def test_verify_artifacts_with_triton_repo_and_rejects_degenerate_model(tmp_path: Path):
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/verify_artifacts.py",
            "--artifacts",
            "artifacts",
            "--triton-repo",
            "triton/model_repository",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"verify_artifacts failed: {proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["status"] == "valid"
    assert payload["faiss_dim"] == 64
    assert payload["triton_verified"] is True

    # Verify a degenerate constant ranker in Triton repo is rejected
    bad_repo = tmp_path / "bad_triton_repo"
    shutil.copytree("triton/model_repository", bad_repo)

    class ConstantRanker(tf.keras.Model):
        def call(self, inputs, training=False):
            batch = tf.shape(inputs)[0]
            return tf.ones((batch, 1), dtype=tf.float32)

    export_ranker(ConstantRanker(), 4, bad_repo / "dcn_ranker" / "1" / "model.savedmodel")
    bad_proc = subprocess.run(
        [
            sys.executable,
            "scripts/verify_artifacts.py",
            "--artifacts",
            "artifacts",
            "--triton-repo",
            str(bad_repo),
        ],
        capture_output=True,
        text=True,
    )
    assert bad_proc.returncode != 0
    assert "degenerate" in bad_proc.stderr.lower()


def test_verify_artifacts_rejects_missing_serving_default_signature(tmp_path: Path):
    bad_repo = tmp_path / "missing_sig_triton_repo"
    shutil.copytree("triton/model_repository", bad_repo)
    user_model_dir = bad_repo / "retrieval_user" / "1" / "model.savedmodel"
    loaded = tf.saved_model.load(str(user_model_dir))
    single_sig_dir = tmp_path / "single_sig_user"
    tf.saved_model.save(loaded, str(single_sig_dir), signatures={"serve": loaded.signatures["serve"]})
    del loaded
    shutil.rmtree(user_model_dir)
    shutil.copytree(single_sig_dir, user_model_dir)

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/verify_artifacts.py",
            "--artifacts",
            "artifacts",
            "--triton-repo",
            str(bad_repo),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "serving_default" in proc.stderr
