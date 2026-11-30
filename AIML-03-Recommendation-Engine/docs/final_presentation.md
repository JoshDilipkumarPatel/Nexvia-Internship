# 10-Minute Final Presentation Script & Slide Guide

**Deck:** `deliverables/Recommendation_Engine_Final_Presentation_v3.pptx` (10 slides, ~1 minute per slide)

---

### Slide 1 — Title & Scope (0:00 – 0:45)
* **Visual:** Two-Stage Personalized Recommendation Engine (Spark, TFRS, FAISS, Redis, Airflow, Triton).
* **Talking Points:**
  * Present the objective: deliver personalized, low-latency recommendations from a large catalog (`<= 45 ms` p95) with production-grade MLE quality gates, drift monitoring, and resilience.
  * Highlight the dual execution model: runnable end-to-end on a single laptop with deterministic demo data, and wired with production adapters for PySpark, Triton, Redis, and Airflow.

### Slide 2 — Problem, Mistake Budget & Success Criteria (0:45 – 1:45)
* **Visual:** Large catalog constraint vs personal relevance vs reliable delivery.
* **Talking Points:**
  * Scoring every item with a deep neural network per request is impossible at scale; two-stage retrieval + ranking focuses compute on the top 200 candidates.
  * Per our **ML Adoption Report**, we anchor on a **Category-Stratified Popularity Baseline**, enforce a strict mistake budget (zero already-seen recommendations, no >50 ms stalls, no unindexed IDs), and measure Recall@100, NDCG@K, AUC-ROC, ECE, online CTR, and p95 latency.

### Slide 3 — Data Pipeline & Zero-Leakage Policy (1:45 – 2:45)
* **Visual:** Chronological split (`70%` train / `10%` validation / `20%` test) & Spark point-in-time aggregates.
* **Talking Points:**
  * Random splits leak future user preferences into training. `recommender.data.chronological_split` and `spark/jobs/build_features.py` partition strictly by timestamp (`T_train < T_val <= T_test`) and shift timestamp ties cleanly across boundaries.
  * Point-in-time ranker features (`user_history_log`, `item_popularity_log`, `item_recency_decay`, `retrieval_similarity`) update strictly *after* emitting each timestamp group's row, and `feature_stats.json` freezes at `reference_timestamp <= train_end_timestamp`.
  * `recommender/contracts.py` enforces strict Pydantic v2 contracts across interactions, feature tables, stats, API payloads, and configs.

### Slide 4 — End-to-End Architecture & Decoupling (2:45 – 3:45)
* **Visual:** Batch preparation -> FAISS + Rankers -> FastAPI + Circuit Breaker + Redis -> Triton & Airflow.
* **Talking Points:**
  * Non-ML clients interact strictly through `/v1/recommendations/{user_id}`—never importing TensorFlow or training modules.
  * Immutable, versioned artifact bundles (`artifacts/` + `triton/model_repository/`) enable atomic rollouts and instant rollback without rebuilding the index in the request path.

### Slide 5 — Stage 1: Two-Tower Retrieval & FAISS Indexing (3:45 – 4:45)
* **Visual:** User Tower + Item Tower (ID + genre) -> 64-dim L2-normalized embeddings -> FAISS `IndexFlatIP`.
* **Talking Points:**
  * Two-tower retrieval optimizes candidate recall, not final rank order.
  * L2 normalization converts FAISS inner product into exact cosine similarity.
  * Verified demo performance: **`validation_recall_at_100 = 0.9660`** (target `>= 0.40`), FAISS query **`p95 = 0.0382 ms`** (`ntotal=300`, `k=100`, target `<= 5.0 ms`), and validation candidate coverage `98.06%`.

### Slide 6 — Stage 2: Deep Ranking & Platt Calibration (4:45 – 5:45)
* **Visual:** Top-200 FAISS candidates -> 4-feature hydration -> Wide & Deep (Control) & DCN-v2 (Treatment) + Platt scaling.
* **Talking Points:**
  * Training uses FAISS-mined unseen hard negatives so the ranker learns to separate relevant items *within* the retrieval slate rather than over-weighting raw popularity.
  * Control runs **Wide & Deep** (`val_auc = 0.9555`, `val_ece = 0.0071`) and Treatment runs **DCN-v2** (`val_auc = 0.9547`). Platt calibration reduces DCN-v2 validation ECE from `0.0132` raw to **`0.0044`** (`<= 0.05` target).

### Slide 7 — Cold Start, Caching & Circuit Breaker Resilience (5:45 – 6:45)
* **Visual:** 3-tier execution hierarchy (Cache/Model -> Cold-Start Content/Popularity -> 30 ms Circuit Breaker).
* **Talking Points:**
  * `RecommendationCacheMiddleware` serves warm hits from Redis (or in-memory TTL fallback) in `< 2 ms`, keyed by `model_version`, `variant`, `user_id`, `limit`, and `categories`.
  * New users receive `content_fallback` (round-robin genre interleaving) or `popularity_fallback`.
  * A thread-safe 3-state `CircuitBreaker` (`CLOSED / OPEN / HALF-OPEN`) trips at `5` errors or `> 30 ms` latency to preserve the `<= 45 ms` p95 SLA with `"fallback_used": true`.

### Slide 8 — MLOps, Promotion Gates & PSI Drift Monitoring (6:45 – 7:45)
* **Visual:** 9-task Airflow DAG, Triton dual-signature SavedModels, R6 Promotion Gate, and PSI Drift Monitor.
* **Talking Points:**
  * Weekly Airflow DAG (`build_features -> train_retrieval -> build_faiss_index -> build_content_metadata -> train_ranker -> verify_artifacts -> [score_control, score_treatment] -> promotion_gate`).
  * Triton SavedModels expose identical `serve` and `serving_default` signatures (`sync_triton_models.py` + `verify_artifacts.py --triton-repo`).
  * Newly trained rankers default to `"shadow"`. `compare_variants` promotes only if `Recall@100 >= 0.40`, `NDCG@20 >= 0.35`, `AUC >= 0.72`, `ECE <= 0.05`, `p95 <= 45.0 ms`, and deltas `>= 0`.
  * `recommender.evaluation.drift` tracks Population Stability Index (`PSI < 0.1` stable, `0.1–0.25` moderate, `>= 0.25` significant drift) with `--fail-on-drift`.

### Slide 9 — Verified Results, Challenges & Test Coverage (7:45 – 9:00)
* **Visual:** Offline `@10`/`@20` metrics vs Category-Stratified Popularity Baseline, Online A/B CTR, and `250` tests.
* **Talking Points:**
  * **Key Challenge Resolved:** Early rankers trained without FAISS hard negatives collapsed to `Recall@20 = 0.0090` (2026-11-07); the promotion gate caught the regression and kept it in `shadow` mode until hard negatives + Platt calibration resolved it.
  * **Offline Test (92 users):** DCN-v2 achieves `Recall@20 = 0.8864`, `NDCG@20 = 0.4378` (vs Wide & Deep `0.8828` / `0.4352`, Popularity Baseline `0.8937` / `0.4347`) and `Recall@10 = 0.4986`, `NDCG@10 = 0.3059` (`+0.0722` recall and `+0.0235` NDCG over Wide & Deep; `+0.0090` NDCG over Popularity Baseline).
  * **Online Telemetry (`online_events.jsonl`):** Control CTR `0.098` (`49/500`) vs Treatment CTR `0.120` (`60/500`, `+22.45%` relative lift, `p = 0.3102`).
  * **Verification:** `165` unit/integration tests + `85` opaque-box E2E tests (`250` total, `100%` pass) and `PSI = 0.1479` (below `0.25` alert threshold).

### Slide 10 — Live Demo Walkthrough & Next Steps (9:00 – 10:00)
* **Visual:** 6-step live demo checklist + MovieLens 25M production roadmap.
* **Talking Points:**
  * Walk through the live demo: verify artifacts & Triton, run R6 promotion gate + PSI drift CLI, query `http://127.0.0.1:8000/` for user `1` (model) and `9999` (content/popularity fallback), click items to fire `/v1/events/click`, and run `recommender.evaluation.online`.
  * **Next Steps:** Execute the full MovieLens 25M Spark + training run, add sliding-window session features in Redis, enable live Triton gRPC routing under load tests, and run a pre-registered online A/B test to `alpha = 0.05` significance.
