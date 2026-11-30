# Architecture and Operations

## 1. System Architecture & Decoupling Boundaries

The engine implements a decoupled two-stage retrieval-and-ranking pipeline built around strict runtime contracts (`recommender/contracts.py`) and an API boundary (`/v1/recommendations/{user_id}`) that isolates ML training dependencies from product callers:

```text
[Web / Client]
      |
      v
[FastAPI Gateway] <--- Cache Hit (<2ms) ---> [RecommendationCacheMiddleware (Redis / TTL)]
      |
      | (Cache Miss, protected by 3-state CircuitBreaker: 30ms timeout / 5 failures)
      +---> Cold Start? ---> [Content Fallback (genre round-robin) / Popularity Fallback]
      |
      v (Known User)
[Stage 1: Two-Tower User Tower] ---> [FAISS IndexFlatIP (Top-200, <0.1ms)] ---> Filter Seen
      |
      v
[Stage 2: Point-in-Time Hydration] ---> [Wide & Deep (Control) | DCN-v2 (Treatment)]
      |                                 (Platt-calibrated probabilities, shadow/promoted policy)
      v
[Log Exposure/Click Telemetry] ---> [Online A/B & PSI Drift Observability]
```

## 2. Stage 1: Candidate Retrieval & FAISS Indexing

* **Two-Tower Model (`recommender/models/retrieval.py`):** Encodes user IDs and movie IDs + primary genres into a shared `64`-dimensional L2-normalized embedding space using TensorFlow Recommenders (`tfrs.tasks.Retrieval`).
* **Vector Search (`recommender/indexing/build_faiss.py`):** Indexes normalized item vectors in FAISS `IndexFlatIP` (exact cosine similarity for unit-norm embeddings) and removes `seen_items` before ranking. Current demo benchmark: `p95 = 0.0382 ms` (`k=100`, `ntotal=300`), `validation_recall_at_100 = 0.9660`.

## 3. Stage 2: Deep Ranking, Calibration & Point-in-Time Parity

* **Dual Ranker Architectures (`recommender/models/ranker.py`):**
  * **Treatment (`dcn_ranker`):** Deep & Cross Network (DCN-v2) with explicit feature cross layers + deep MLP + `Normalization` + `PlattCalibrationLayer`.
  * **Control (`wide_and_deep_ranker`):** Wide & Deep linear + MLP baseline with Platt calibration, providing a fair neural control baseline once promoted.
* **Point-in-Time Feature Contract (`recommender/ranking_features.py`):** Both training (`point_in_time_examples`) and serving (`hydrate_candidate_features`) compute the identical 4-feature vector (`user_history_log`, `item_popularity_log`, `item_recency_decay`, `retrieval_similarity`) from `feature_stats.json` frozen at `train.timestamp.max()`.

## 4. Cold-Start Fallbacks, Caching & Circuit Breaker Resilience

1. **Tier 1 (Normal Execution):** `RecommendationCacheMiddleware` checks Redis (with transparent in-memory TTL fallback, `CACHE_TTL_SECONDS=300`) using keys scoped by `model_version`, `variant`, `user_id`, `limit`, and `categories`. On cache miss, retrieval + ranking executes under `CircuitBreaker`.
2. **Tier 2 (Cold-Start Fallback):** Unknown users or users with zero seen items receive `content_fallback` (round-robin genre-matched popularity from `item_metadata.json` when `categories` are provided) or `popularity_fallback`.
3. **Tier 3 (Circuit Breaker Protection):** `recommender/service/circuit_breaker.py` maintains a thread-safe 3-state machine (`CLOSED -> OPEN -> HALF-OPEN`) tripping on `5` consecutive errors or latency `> 0.030 s` (`30 ms`, `reset_timeout=5.0 s`). While `OPEN`, requests fast-fail in `< 2 ms` to category/popularity fallback with `"fallback_used": true`.

## 5. Triton Serving, Airflow Orchestration & Quality Gates

* **Triton Dual-Signature Contracts (`recommender/serving_artifacts.py`, `scripts/sync_triton_models.py`):** `TowerExport` and `RankerExport` export explicit `serve` and `serving_default` signatures (`retrieval_user` with `ids: TYPE_STRING, reshape: { shape: [ ] } -> embedding: TYPE_FP32[64]`; `dcn_ranker` with `features: TYPE_FP32[4] -> click_probability: TYPE_FP32[1]`), validated by `scripts/verify_artifacts.py --triton-repo`.
* **Airflow Weekly Retraining (`airflow/dags/recommender_retraining.py`):** 9-task DAG (`build_features -> train_retrieval -> build_faiss_index -> build_content_metadata -> train_ranker -> verify_artifacts -> [score_control, score_treatment] -> promotion_gate`).
* **Shadow-by-Default & R6 Promotion Gates (`recommender/evaluation/compare_variants.py`):** Freshly trained rankers start with `status: "shadow"`. Promotion requires `Recall@100 >= 0.40`, `NDCG@20 >= 0.35`, `AUC-ROC >= 0.72`, `ECE <= 0.05`, `p95 <= 45.0 ms`, and non-negative recall/NDCG deltas vs control.
* **PSI Drift Observability (`recommender/evaluation/drift.py`):** Monitors Population Stability Index across features and prediction scores (`< 0.1` stable, `0.1–0.25` moderate drift, `>= 0.25` significant drift) with `--fail-on-drift` CLI gating.
* **Rollback:** Set `MODEL_VERSION` / `RECOMMENDER_ARTIFACTS` to the prior immutable artifact bundle or revert `ranking_policy.json` to `"shadow"`.
