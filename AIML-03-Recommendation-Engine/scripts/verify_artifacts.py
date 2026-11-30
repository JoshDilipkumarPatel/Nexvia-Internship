"""Fail a deployment before a mismatched model/index bundle reaches traffic."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")

EXPECTED_RANKER_FEATURES = [
    "user_history_log",
    "item_popularity_log",
    "item_recency_decay",
    "retrieval_similarity",
]


def _verify_tower_savedmodel(model_dir: Path, expected_dim: int = 64) -> None:
    import numpy as np
    import tensorflow as tf

    loaded = tf.saved_model.load(str(model_dir))
    required_sigs = ("serve", "serving_default")
    missing_sigs = [sig for sig in required_sigs if sig not in loaded.signatures]
    if missing_sigs:
        raise SystemExit(f"{model_dir.name} SavedModel missing signature(s): {', '.join(missing_sigs)}")

    samples: dict[str, np.ndarray] = {}
    probe_ids = tf.constant(["1", "2"])
    for sig_name in required_sigs:
        sig_fn = loaded.signatures[sig_name]
        inputs = sig_fn.structured_input_signature[1]
        if "ids" not in inputs:
            raise SystemExit(f"{model_dir.name} SavedModel '{sig_name}' signature missing 'ids' input")
        ids_spec = inputs["ids"]
        if ids_spec.dtype != tf.string or ids_spec.shape.as_list() != [None]:
            raise SystemExit(
                f"{model_dir.name} '{sig_name}' input 'ids' contract mismatch: got dtype={ids_spec.dtype}, shape={ids_spec.shape.as_list()}"
            )
        outputs = sig_fn.structured_outputs
        if "embedding" not in outputs:
            raise SystemExit(f"{model_dir.name} SavedModel '{sig_name}' signature missing 'embedding' output")
        emb_spec = outputs["embedding"]
        if emb_spec.dtype != tf.float32 or emb_spec.shape.as_list() != [None, expected_dim]:
            raise SystemExit(
                f"{model_dir.name} '{sig_name}' output 'embedding' contract mismatch: got dtype={emb_spec.dtype}, shape={emb_spec.shape.as_list()}"
            )
        sample = sig_fn(ids=probe_ids)["embedding"].numpy()
        if sample.shape != (2, expected_dim) or not np.all(np.isfinite(sample)):
            raise SystemExit(f"{model_dir.name} '{sig_name}' produced invalid or non-finite embeddings of shape {sample.shape}")
        norms = np.linalg.norm(sample, axis=1)
        if np.any(norms <= 0.0):
            raise SystemExit(f"{model_dir.name} '{sig_name}' produced zero-norm embeddings")
        samples[sig_name] = sample

    if not np.allclose(samples["serve"], samples["serving_default"], atol=1e-6):
        raise SystemExit(f"{model_dir.name} 'serve' and 'serving_default' outputs diverged")


def _verify_ranker_savedmodel(model_dir: Path, expected_feature_count: int, check_non_degenerate: bool = False) -> None:
    import numpy as np
    import tensorflow as tf

    loaded = tf.saved_model.load(str(model_dir))
    required_sigs = ("serve", "serving_default")
    missing_sigs = [sig for sig in required_sigs if sig not in loaded.signatures]
    if missing_sigs:
        raise SystemExit(f"{model_dir.name} SavedModel missing signature(s): {', '.join(missing_sigs)}")

    probe = tf.constant([[0.0, 0.0, 0.0, 0.0], [2.0, 3.0, 0.9, 0.95]], dtype=tf.float32)
    preds_by_sig: dict[str, np.ndarray] = {}
    for sig_name in required_sigs:
        sig_fn = loaded.signatures[sig_name]
        inputs = sig_fn.structured_input_signature[1]
        if "features" not in inputs:
            raise SystemExit(f"{model_dir.name} SavedModel '{sig_name}' signature missing 'features' input")
        feat_spec = inputs["features"]
        if feat_spec.dtype != tf.float32 or feat_spec.shape.as_list() != [None, expected_feature_count]:
            raise SystemExit(
                f"{model_dir.name} '{sig_name}' input 'features' contract mismatch: got dtype={feat_spec.dtype}, shape={feat_spec.shape.as_list()}"
            )
        outputs = sig_fn.structured_outputs
        if "click_probability" not in outputs:
            raise SystemExit(f"{model_dir.name} SavedModel '{sig_name}' signature missing 'click_probability' output")
        out_spec = outputs["click_probability"]
        if out_spec.dtype != tf.float32 or out_spec.shape.as_list() != [None, 1]:
            raise SystemExit(
                f"{model_dir.name} '{sig_name}' output 'click_probability' contract mismatch: got dtype={out_spec.dtype}, shape={out_spec.shape.as_list()}"
            )
        preds = sig_fn(features=probe)["click_probability"].numpy().reshape(-1)
        if not np.all(np.isfinite(preds)) or np.any(preds < 0.0) or np.any(preds > 1.0):
            raise SystemExit(f"{model_dir.name} '{sig_name}' produced invalid click_probability values: {preds.tolist()}")
        preds_by_sig[sig_name] = preds

    if not np.allclose(preds_by_sig["serve"], preds_by_sig["serving_default"], atol=1e-6):
        raise SystemExit(f"{model_dir.name} 'serve' and 'serving_default' outputs diverged")

    if check_non_degenerate and float(np.ptp(preds_by_sig["serve"])) <= 1e-6:
        raise SystemExit(f"{model_dir.name} produced degenerate constant predictions: {preds_by_sig['serve'].tolist()}")


def _verify_triton_repository(triton_repo: Path, expected_dim: int = 64, expected_features: int = 4) -> None:
    required_configs = {
        "retrieval_user": [
            'name: "retrieval_user"',
            'platform: "tensorflow_savedmodel"',
            'name: "ids"',
            "TYPE_STRING",
            "dims: [ 1 ]",
            "reshape: { shape: [ ] }",
            'name: "embedding"',
            "TYPE_FP32",
            f"dims: [ {expected_dim} ]",
            "TF_SIGNATURE_DEF",
            "dynamic_batching",
        ],
        "dcn_ranker": [
            'name: "dcn_ranker"',
            'platform: "tensorflow_savedmodel"',
            'name: "features"',
            "TYPE_FP32",
            f"dims: [ {expected_features} ]",
            'name: "click_probability"',
            "dims: [ 1 ]",
            "TF_SIGNATURE_DEF",
            "dynamic_batching",
        ],
    }
    for model_name, tokens in required_configs.items():
        cfg_path = triton_repo / model_name / "config.pbtxt"
        if not cfg_path.exists():
            raise SystemExit(f"Missing Triton config: {cfg_path}")
        cfg_text = cfg_path.read_text(encoding="utf-8")
        missing_tokens = [tok for tok in tokens if tok not in cfg_text]
        if missing_tokens:
            raise SystemExit(f"Triton config {cfg_path} missing contract tokens: {', '.join(missing_tokens)}")
        model_dir = triton_repo / model_name / "1" / "model.savedmodel"
        if not model_dir.exists():
            raise SystemExit(f"Missing Triton SavedModel directory: {model_dir}")

    _verify_tower_savedmodel(triton_repo / "retrieval_user" / "1" / "model.savedmodel", expected_dim=expected_dim)
    _verify_ranker_savedmodel(
        triton_repo / "dcn_ranker" / "1" / "model.savedmodel",
        expected_feature_count=expected_features,
        check_non_degenerate=True,
    )


def main() -> None:
    import faiss

    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--triton-repo", type=Path, default=None)
    args = parser.parse_args()
    index_dir = args.artifacts / "index"
    retrieval_dir = args.artifacts / "retrieval"
    required = [
        index_dir / "items.faiss",
        index_dir / "item_ids.json",
        retrieval_dir / "user_tower",
        retrieval_dir / "item_tower",
        retrieval_dir / "seen_items.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise SystemExit(f"Missing required artifacts: {', '.join(missing)}")
    item_ids = json.loads((index_dir / "item_ids.json").read_text(encoding="utf-8"))
    if not isinstance(item_ids, list) or not item_ids or len(item_ids) != len(set(map(str, item_ids))):
        raise SystemExit("item_ids.json must contain at least one unique item ID")
    faiss_index = faiss.read_index(str(index_dir / "items.faiss"))
    if faiss_index.d != 64:
        raise SystemExit(f"FAISS index dimension mismatch: expected 64, got {faiss_index.d}")
    if faiss_index.ntotal != len(item_ids):
        raise SystemExit(f"FAISS index count mismatch: ntotal={faiss_index.ntotal} != len(item_ids)={len(item_ids)}")
    _verify_tower_savedmodel(retrieval_dir / "user_tower", expected_dim=64)
    _verify_tower_savedmodel(retrieval_dir / "item_tower", expected_dim=64)
    seen_items = json.loads((retrieval_dir / "seen_items.json").read_text(encoding="utf-8"))
    unknown_seen = {item for items in seen_items.values() for item in items} - set(map(str, item_ids))
    if unknown_seen:
        raise SystemExit(f"Seen history contains {len(unknown_seen)} IDs absent from the FAISS item mapping")
    metadata = index_dir / "item_metadata.json"
    if metadata.exists():
        known = {str(row["movieId"]) for row in json.loads(metadata.read_text(encoding="utf-8"))}
        unknown = known - set(map(str, item_ids))
        if unknown:
            raise SystemExit(f"Metadata contains {len(unknown)} IDs absent from the FAISS item mapping")

    ranker_dir = args.artifacts / "ranker"
    ranker_status = "not_present"
    has_wide_and_deep = False
    if ranker_dir.exists():
        required_ranker = [
            ranker_dir / "dcn_ranker",
            ranker_dir / "feature_schema.json",
            ranker_dir / "feature_stats.json",
            ranker_dir / "candidate_diagnostics.json",
            ranker_dir / "ranking_policy.json",
        ]
        missing_ranker = [str(path) for path in required_ranker if not path.exists()]
        if missing_ranker:
            raise SystemExit(f"Incomplete ranker bundle: {', '.join(missing_ranker)}")

        schema = json.loads((ranker_dir / "feature_schema.json").read_text(encoding="utf-8"))
        features = schema.get("features")
        if features != EXPECTED_RANKER_FEATURES:
            raise SystemExit(
                f"feature_schema.json mismatch: expected {EXPECTED_RANKER_FEATURES}, got {features}"
            )

        stats = json.loads((ranker_dir / "feature_stats.json").read_text(encoding="utf-8"))
        required_stats_keys = {"user_counts", "item_counts", "item_last_timestamp", "reference_timestamp"}
        missing_stats = required_stats_keys - set(stats.keys())
        if missing_stats:
            raise SystemExit(f"feature_stats.json missing required keys: {', '.join(sorted(missing_stats))}")

        ref_ts = float(stats["reference_timestamp"])
        last_timestamps = [float(ts) for ts in stats["item_last_timestamp"].values()]
        if last_timestamps and max(last_timestamps) > ref_ts:
            raise SystemExit(
                f"Temporal leakage detected: max(item_last_timestamp)={max(last_timestamps)} > reference_timestamp={ref_ts}"
            )
        split_manifest_path = retrieval_dir / "split_manifest.json"
        if split_manifest_path.exists():
            split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
            train_end = split_manifest.get("train_end_timestamp")
            if train_end is not None and ref_ts > float(train_end):
                raise SystemExit(
                    f"Temporal leakage detected: feature_stats reference_timestamp={ref_ts} > train_end_timestamp={train_end}"
                )

        policy = json.loads((ranker_dir / "ranking_policy.json").read_text(encoding="utf-8"))
        ranker_status = policy.get("status")
        if ranker_status not in {"shadow", "promoted"}:
            raise SystemExit("ranking_policy.json must set status to shadow or promoted")
        diagnostics = json.loads((ranker_dir / "candidate_diagnostics.json").read_text(encoding="utf-8"))
        if not isinstance(diagnostics, dict):
            raise SystemExit("candidate_diagnostics.json must be a JSON object")
        for split in ("train", "validation"):
            split_diag = diagnostics.get(split)
            if not isinstance(split_diag, dict):
                raise SystemExit(f"candidate diagnostics for {split} must be a JSON object")
            coverage = split_diag.get("candidate_recall")
            if coverage is None or not 0 <= coverage <= 1:
                raise SystemExit(f"candidate diagnostics for {split} must contain recall in [0, 1]")

        _verify_ranker_savedmodel(ranker_dir / "dcn_ranker", len(EXPECTED_RANKER_FEATURES))
        wide_and_deep_dir = ranker_dir / "wide_and_deep_ranker"
        if wide_and_deep_dir.exists():
            _verify_ranker_savedmodel(wide_and_deep_dir, len(EXPECTED_RANKER_FEATURES))
            has_wide_and_deep = True

    triton_verified = False
    if args.triton_repo is not None:
        _verify_triton_repository(args.triton_repo, expected_dim=64, expected_features=len(EXPECTED_RANKER_FEATURES))
        triton_verified = True

    print(
        json.dumps(
            {
                "status": "valid",
                "items": len(item_ids),
                "faiss_dim": int(faiss_index.d),
                "content_metadata": metadata.exists(),
                "ranker_status": ranker_status,
                "wide_and_deep": has_wide_and_deep,
                "triton_verified": triton_verified,
            }
        )
    )


if __name__ == "__main__":
    main()
