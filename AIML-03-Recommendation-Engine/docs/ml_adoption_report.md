# Machine Learning (ML) Adoption Report

**Project:** Two-Stage Personalized Recommendation Engine (Retrieval + Deep Ranking)  
**Audience:** Recommendation System Engineering Team & Project Orchestrator  
**Framework:** ML Adoption Playbook (`ecc:ml-adoption-playbook`) & Production MLE Workflow (`ecc:mle-workflow`)

---

## Executive Summary

This report establishes the organizational and technical adoption framework for transitioning our two-stage recommendation engine from experimental prototype to a reliable, scalable production system. It governs how the system is decoupled, evaluated, deployed, and monitored.

---

## 1. Problem Framing & Mistake Economics

### 1.1 The Heuristic Baseline
Before serving any deep model to users, the platform establishes a **Category-Stratified Popularity Baseline** (`recommender/evaluation/offline.py`):
- Any learned candidate retriever or ranker must demonstrate lift over this heuristic on chronological holdouts.
- If a model regresses against the popularity baseline in offline or online metrics, the system automatically abstains and reverts to the heuristic or `shadow` mode.

### 1.2 Target Metrics & Measured Demo Baseline
- **Candidate Retrieval (Stage 1):** Recall@100 >= 0.40 (Current achieved: **0.9660**).
- **Deep Ranking (Stage 2):** Production target NDCG@10 >= 0.42 (Promotion gate floor: >= 0.35), AUC-ROC >= 0.72 (production target >= 0.78, current val AUC: **0.9547**), Calibration ECE <= 0.05 (current val ECE: **0.0044**).
  - *Demo-scale transparency:* On the 4,000-row synthetic demo dataset (92 evaluated holdout users), DCN-v2 achieves `NDCG@20 = 0.4378` (Recall@20 `0.8864`) and `NDCG@10 = 0.3059` (Recall@10 `0.4986`), outperforming both Wide & Deep Control (`0.2824` `@10` / `0.4352` `@20`) and the Category-Stratified Popularity Baseline (`0.2969` `@10` / `0.4347` `@20`).
- **Online Telemetry:** Click-Through Rate (CTR) lift >= +5.0% over control (demo telemetry `events/online_events.jsonl`: `+22.45%` relative lift, `0.098 -> 0.120`, awaiting production sample size for `p < 0.05`).
- **Latency Budget:** End-to-end p95 <= 45 ms (Retrieval <= 15 ms, FAISS p95 **0.0382 ms**, Ranking <= 25 ms, Redis fetch <= 5 ms).

### 1.3 Mistake Budget & Risk Tolerance
- **Strictly Unacceptable:** Recommending already-consumed items; latency timeouts > 50 ms; invalid/un-indexable item IDs; temporal data leakage across splits or serving stats.
- **Acceptable for Exploration:** Moderate-confidence items placed in slots 4–10 to prevent feedback-loop filter bubbles.

---

## 2. Data Readiness & Zero-Leakage Policy

### 2.1 Chronological Split Invariant
- **Policy:** Strictly chronological partitioning based on event timestamp T:
  `T_train < T_val <= T_test` (with identical timestamp ties shifted cleanly across boundaries in `recommender/data.py`).
- **Prohibition:** Random k-fold cross-validation or random 80/20 train/test splitting is strictly forbidden because it introduces future-data lookahead leakage.

### 2.2 Point-in-Time Feature Store & Pydantic Contracts
- Spark feature tables (`spark/jobs/build_features.py`) and online hydration (`recommender/ranking_features.py`) compute user interaction counts, item popularity, and recency decay strictly prior to interaction event time `t`, freezing `feature_stats.json` at `reference_timestamp <= train_end_timestamp`.
- Strict Pydantic v2 contracts (`recommender/contracts.py`) enforce schemas across interactions, feature records, `FeatureStatsContract` leakage bounds, API `RecommendationResponse` / `RecommendedItem`, `OfflinePredictionRow`, `RankingPolicyContract`, `DriftReportContract`, and `SettingsContract`.

---

## 3. Architecture Decoupling & Serving Boundaries

```
[Web/Client UI]
       |
       v
 [FastAPI Gateway] <--- Cache Hit (<2ms) ---> [Redis / TTL Cache Middleware]
   |            | (Cache Miss, protected by 30ms CircuitBreaker)
   |            +------------------------------------+
   v (Stage 1: Retrieval)                            v (Stage 2: Ranking)
[Triton: User Tower]                          [Triton: DCN-v2 / Wide & Deep]
  -> Get 64-dim embedding                       -> Score Top-200 candidates
  -> FAISS Index Search (0.038 ms p95)          -> Sort & Return Top-K
  -> Return Top-200 Candidate IDs                     |
                                                [Log Telemetry & Cache]
```

### 3.1 Strict API Boundary
- Non-ML services interact exclusively through the typed REST API (`/v1/recommendations/{user_id}`).
- Application code never directly imports training pipelines.

### 3.2 Multi-Tier Resilience & Fallback Hierarchy
1. **Tier 1 (Normal Execution):** ASGI cache middleware check -> FAISS Top-200 lookup -> DCN-v2 / Wide & Deep re-ranking -> Redis/TTL caching.
2. **Tier 2 (Cold-Start User):** If `interaction_count == 0` or user is unknown, serve category-filtered `content_fallback` or `popularity_fallback`.
3. **Tier 3 (Circuit Breaker):** A 3-state `CircuitBreaker` (`CLOSED -> OPEN -> HALF-OPEN`) trips if inference exceeds **30 ms** (`0.030 s`) or `5` consecutive errors, immediately returning popularity/content fallback lists with `"fallback_used": true`.

### 3.3 Shadow Deployment & Feature Flags
- New ranking models default to `status: "shadow"` in `artifacts/ranker/ranking_policy.json`.
- They score traffic silently (`last_shadow_predictions`) without altering retrieval order and are flipped to `"promoted"` only when verified by the automated promotion gate.

---

## 4. Verification, Automated Promotion Gates & Drift Observability

### 4.1 Automated Promotion Gate Criteria
The CI and Airflow pipelines enforce an automated fail-closed promotion check (`recommender.evaluation.compare_variants`):
```json
{
  "gate_rules": {
    "min_recall_delta": 0.00,
    "min_ndcg_delta": 0.00,
    "min_retrieval_recall_at_100": 0.40,
    "min_ndcg_at_20": 0.35,
    "min_auc_roc": 0.72,
    "max_ece": 0.05,
    "max_p95_latency_ms": 45.0
  }
}
```
*Rule: If any metric regresses or violates thresholds on held-out chronological test sets, `compare_variants` exits non-zero (`"Treatment failed offline promotion gate"`), halts deployment, and preserves `status: "shadow"`.*

### 4.2 Drift Observability (PSI)
- `recommender/evaluation/drift.py` monitors Population Stability Index (`population_stability_index`) across feature and prediction score distributions (`< 0.1` stable, `0.1–0.25` moderate drift, `>= 0.25` significant drift) with `--fail-on-drift` CLI support.

### 4.3 Multi-Tier Test Suite
- **250 automated tests passing (100% pass rate):**
  - **165** unit & integration tests (`tests/ --ignore=tests/e2e`) covering data splits, point-in-time features, retrieval/FAISS, DCN-v2/Wide & Deep/Platt calibration, caching, 3-state circuit breaker, Triton dual-signature sync, 9-task Airflow DAG, Pydantic contracts, promotion gates, PSI drift, and 7 Tier 5 adversarial boundary hardening tests.
  - **85** independent opaque-box E2E tests (`tests/e2e/`):
    - Tier 1: 35 individual feature contracts.
    - Tier 2: 35 boundary conditions and cold-start/gate/drift transitions.
    - Tier 3: 10 service-level interaction contracts (TFRS <-> FAISS <-> Redis <-> Breaker).
    - Tier 4: 5 end-to-end user journeys, A/B lifecycle, and Airflow DAG graph validation.

---

## 5. Continuous Operations & Retraining

### 5.1 Weekly Airflow Retraining DAG
- Defined in `airflow/dags/recommender_retraining.py` (9 tasks):
  `build_features` -> `train_retrieval` -> `build_faiss_index` -> `build_content_metadata` -> `train_ranker` (with Triton sync) -> `verify_artifacts` -> `[score_control, score_treatment]` -> `promotion_gate`.

### 5.2 Triton Model Repository Standards
- Versioned directory layout: `triton/model_repository/<model_name>/1/model.savedmodel/`
- Dual-signature SavedModels (`serve` and `serving_default`) matching standardized tensor contracts defined in `config.pbtxt`.

### 5.3 Live A/B Telemetry
- Real-time logging of impressions and clicks via `/v1/events/exposure`, `/v1/events/impression`, and `/v1/events/click`.
- Online evaluation script (`recommender.evaluation.online`) computes deduplicated CTR, NDCG@10, Recall@K, and Chi-Square statistical significance by experimental cohort.
