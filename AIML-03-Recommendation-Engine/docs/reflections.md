# Engineering Reflections — Two-Stage Recommendation Engine

This document captures individual subsystem reflection write-ups covering **ownership areas**, key **architectural decisions**, production failure modes uncovered during development, and **lessons learned** across Milestones 1–6.

---

## 1. Data Pipeline & Point-in-Time Feature Engineering

* **Ownership:** `recommender/data.py`, `recommender/ranking_features.py`, `spark/jobs/build_features.py`, `scripts/make_demo_data.py`
* **What Was Built:** Strict chronological time-splitting (`70% / 10% / 20%`) with timestamp-tie grouping, PySpark point-in-time feature aggregation restricted to the training partition, and a shared point-in-time ranker feature builder (`user_history_log`, `item_popularity_log`, `item_recency_decay`, `retrieval_similarity`) with `FeatureStatsContract` cutoff persistence.
* **Technical Decision & Why:** Instead of splitting interactions randomly or computing global item popularity across the full dataset, all aggregates update strictly *after* emitting each timestamp group's feature row, and serving stats freeze at `train.timestamp.max()`. This guarantees train/serve parity and zero lookahead bias.
* **What Failed or Surprised Us:** Early prototype ranker runs had high offline AUC (`0.8556`) on observed positives yet failed catastrophically when re-ranking unseen FAISS candidates (`Recall@20 = 0.0090` in the 2026-11-07 run) because training lacked FAISS hard negatives and allowed popularity scale mismatch. Switching to `candidate_ranking_examples` with FAISS-mined unseen negatives and identical point-in-time hydration fixed the train/serve distribution skew.
* **Lessons Learned:** Random splits and post-hoc global feature joins silently inflate offline metrics while destroying online ranking quality. Enforcing temporal cutoffs in both code and `verify_artifacts.py` (`max(item_last_timestamp) <= reference_timestamp <= train_end_timestamp`) prevents regression before serving.
* **Next Improvement:** Replace single-cutoff in-memory stats with an online/offline feature store (e.g., Feast + Redis) supporting real-time sliding-window session counts.

---

## 2. Two-Tower Candidate Retrieval & FAISS Vector Indexing

* **Ownership:** `recommender/models/retrieval.py`, `recommender/training/train_retrieval.py`, `recommender/indexing/build_faiss.py`, `recommender/indexing/build_metadata.py`
* **What Was Built:** TensorFlow Recommenders (TFRS) dual-tower architecture with 64-dimensional L2-normalized embeddings, category-enriched item tower, `IndexFlatIP` FAISS index builder, latency benchmarking, and genre metadata indexer.
* **Technical Decision & Why:** L2-normalizing user and item embeddings turns FAISS `IndexFlatIP` inner product into exact cosine similarity with sub-millisecond query latency (`p95 = 0.038 ms` on 300 items, budget `<= 5.0 ms`) and eliminates normalization drift between training and serving.
* **What Failed or Surprised Us:** TensorFlow/Keras export signatures vary across versions when saving custom `tf.keras.Model` subclasses, which broke downstream Triton and `TwoStageRecommender` calls expecting explicit tensor names. Introducing `TowerExport` in `recommender/serving_artifacts.py` with dual `serve` and `serving_default` signatures (`ids -> embedding`) eliminated signature drift.
* **Lessons Learned:** Retrieval is a recall-and-candidate-coverage problem (`Recall@100 = 0.9660` vs target `>= 0.40`), not a final ordering problem. Exporting explicit TensorSpec contracts is mandatory for reliable SavedModel serving.
* **Next Improvement:** Benchmark `IndexIVFFlat` / `HNSW` quantization at MovieLens 25M catalog scale (`62k+` items) while keeping recall `@100 >= 0.90`.

---

## 3. Deep Ranking, Calibration & A/B Baseline Architecture

* **Ownership:** `recommender/models/ranker.py`, `recommender/training/train_ranker.py`, `recommender/training/candidate_examples.py`
* **What Was Built:** Deep & Cross Network (DCN-v2) treatment model, Wide & Deep control baseline, `Normalization` input adaptation, and `PlattCalibrationLayer` optimizing post-hoc calibration log-loss on validation data.
* **Technical Decision & Why:** Using a Wide & Deep baseline for Control (when promoted) instead of raw retrieval similarity gives a fair neural-vs-neural A/B comparison, while Platt calibration (`val_ece` improved from `0.0132` raw to `0.0044` calibrated, `val_auc = 0.9547`) makes predicted click probabilities trustworthy for thresholded downstream decisions.
* **What Failed or Surprised Us:** On the 4,000-row demo dataset, `NDCG@10` (`0.3059`) sits below the production `0.42` MovieLens 25M benchmark whereas `NDCG@20` (`0.4378`) exceeds both `0.35` and `0.42`, and `DCN-v2` beats both `Wide & Deep` (`+0.0026` at `@20`, `+0.0235` at `@10`) and the `Category-Stratified Popularity Baseline` (`0.2969` at `@10`, `0.4347` at `@20`). Reporting both `@10` and `@20` transparently prevented misinterpreting synthetic demo scale as production scale.
* **Lessons Learned:** Probability calibration (`ECE <= 0.05`) and comparison against a strong heuristic baseline (`Category-Stratified Popularity Baseline`) are just as critical as ranking AUC.
* **Next Improvement:** Add multi-task objectives (click + high-rating `>= 4.0`) and user-item cross-category features on MovieLens 25M.

---

## 4. Cold-Start Fallbacks, Caching & Circuit Breaker Resilience

* **Ownership:** `recommender/service/cache.py`, `recommender/service/circuit_breaker.py`, `recommender/service/app.py`, `recommender/service/recommender.py`
* **What Was Built:** Multi-tier cold-start fallback (`content_fallback` round-robin genre interleaving + `popularity_fallback`), Redis cache with transparent in-memory TTL fallback and `RecommendationCacheMiddleware`, and a 3-state `CircuitBreaker` (`CLOSED -> OPEN -> HALF-OPEN` on `5` failures or `> 30 ms` latency).
* **Technical Decision & Why:** Enforcing the `30 ms` circuit-breaker latency trip inside the FastAPI request path guarantees the overall `<= 45 ms` p95 SLA even if downstream TensorFlow/FAISS calls stall, and isolating cache keys by `model_version` and `variant` ensures a newly promoted model never serves stale rankings.
* **What Failed or Surprised Us:** Early ASGI tests showed `TestClient` thread-portal churn on Windows and edge cases where invalid query parameters (`/v1/recommendations/u?limit=abc`) could interact with cache middleware if path/query validation wasn't mirrored. Mirroring `1 <= limit <= 100` in `RecommendationCacheMiddleware` and returning HTTP `422` cleanly resolved the mismatch.
* **Lessons Learned:** Resilience paths must be tested with real latency faults (`time.sleep(0.035)`), missing optional artifacts (`item_metadata.json`), and corrupt contracts—not mocked away with facades.
* **Next Improvement:** Pre-warm Redis genre-popularity lists asynchronously via an Airflow post-promotion hook.

---

## 5. Serving Contracts, Triton, Airflow & Online Experimentation

* **Ownership:** `triton/model_repository/`, `scripts/sync_triton_models.py`, `airflow/dags/recommender_retraining.py`, `recommender/service/experiment.py`, `recommender/evaluation/online.py`, `web/`
* **What Was Built:** Versioned Triton `config.pbtxt` contracts with `dynamic_batching`, atomic SavedModel sync (`sync_triton_models.py`), 9-task weekly Airflow DAG (`build_features -> ... -> promotion_gate`), SHA-256 A/B traffic router, online CTR + Chi-Square evaluator, and interactive Web UI with exposure and click telemetry.
* **Technical Decision & Why:** Keeping `ranking_policy.json` `"shadow"` by default decouples model training from traffic exposure: Airflow can retrain models every week, score shadow predictions, and only promote when every automated gate passes.
* **What Failed or Surprised Us:** Out-of-order and duplicate telemetry events (multiple exposures per request, orphan clicks, or cross-variant clicks) can easily skew online CTR. Deferred click matching after indexing all `(request_id, item_id)` exposures made `online.py` invariant to log ordering.
* **Lessons Learned:** In production ML, serving and telemetry bugs corrupt experiment conclusions faster than model bugs.
* **Next Improvement:** Wire live Triton gRPC/HTTP KServe v2 client pooling behind a feature flag (`TRITON_URL`) alongside the in-process SavedModel path.

---

## 6. Production MLE Quality Gates, Contracts & Drift Observability

* **Ownership:** `recommender/contracts.py`, `recommender/evaluation/drift.py`, `recommender/evaluation/compare_variants.py`, `scripts/verify_artifacts.py`, `docs/ml_adoption_report.md`
* **What Was Built:** Strict Pydantic v2 contracts across raw interactions, Spark/ranker features, cutoff stats, API responses, evaluation rows, policies, and settings (`SettingsContract` preserving `@dataclass(frozen=True)` compatibility); automated promotion gates enforcing `--min-retrieval-recall`, `--min-ndcg`, `--min-auc`, `--max-ece`, and `--max-p95-latency-ms`; and Population Stability Index (`PSI`) drift monitoring (`< 0.1` stable, `0.1–0.25` moderate, `>= 0.25` significant).
* **Technical Decision & Why:** Validating `Settings` via `SettingsContract` inside `__post_init__` preserved `dataclasses.replace()` compatibility required by existing tests while giving strict runtime bounds checking. Similarly, quantile binning with `(-inf, +inf)` outer bounds and symmetric zero-bin smoothing in `drift.py` ensures identical distributions return exact `0.0` while shifted out-of-range predictions trigger `>= 0.25` drift alerts.
* **What Failed or Surprised Us:** Checking `docs/ml_adoption_report.md` against the implemented system uncovered subtle configuration drift (`0.9633` vs `0.9660` retrieval recall, `40 ms` vs `30 ms` breaker threshold, 6-task vs 9-task DAG, missing `--max-p95-latency-ms` flag). Auditing docs against live artifacts and tests closed every gap.
* **Lessons Learned:** Contracts, promotion gates, and drift checks must be executable code—not prose checklists—so regressions fail closed in CI and Airflow.
* **Next Improvement:** Persist weekly PSI baselines in artifact storage so Airflow automatically compares production score logs against the training-holdout reference distribution.
