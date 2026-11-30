# Triton model repository

The checked-in `config.pbtxt` files define the Triton Inference Server contracts for TensorFlow SavedModel serving:

- `retrieval_user`: `platform: "tensorflow_savedmodel"`, `max_batch_size: 1024`, input `ids` (`TYPE_STRING`, `dims: [ 1 ]` with `reshape: { shape: [ ] }` to align Triton `[B, 1]` batches with rank-1 `TowerExport.serve` `[None]`), output `embedding` (`TYPE_FP32`, `dims: [ 64 ]`), `TF_SIGNATURE_DEF = "serve"`, and `dynamic_batching`.
- `dcn_ranker`: `platform: "tensorflow_savedmodel"`, `max_batch_size: 1024`, input `features` (`TYPE_FP32`, `dims: [ 4 ]`), output `click_probability` (`TYPE_FP32`, `dims: [ 1 ]`), `TF_SIGNATURE_DEF = "serve"`, and `dynamic_batching`.

`recommender/serving_artifacts.py` exports both `"serve"` and `"serving_default"` signatures on `TowerExport` and `RankerExport`.

## Syncing trained SavedModels into Triton

After training retrieval and ranker models, synchronize `artifacts/` into the versioned Triton layout:

```bash
python scripts/sync_triton_models.py --artifacts artifacts --triton-repo triton/model_repository
```

This populates:

```
triton/model_repository/retrieval_user/1/model.savedmodel/
triton/model_repository/dcn_ranker/1/model.savedmodel/
```

## Verifying contracts and starting Triton

Validate both the artifact bundle and the synced Triton repository before starting serving:

```bash
python scripts/verify_artifacts.py --artifacts artifacts --triton-repo triton/model_repository
tritonserver --model-repository=triton/model_repository
```
