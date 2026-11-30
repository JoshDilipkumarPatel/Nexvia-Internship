# Large-Scale Personalized Recommendation Engine

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-ff6f00.svg)](https://www.tensorflow.org/)
[![FAISS](https://img.shields.io/badge/FAISS-IndexFlatIP-brightgreen.svg)](https://github.com/facebookresearch/faiss)
[![Triton](https://img.shields.io/badge/Triton-Inference%20Server-76b900.svg)](https://github.com/triton-inference-server/server)
[![Airflow](https://img.shields.io/badge/Airflow-2.9+-017cee.svg)](https://airflow.apache.org/)
[![CI](https://img.shields.io/badge/CI-Passing-brightgreen.svg)]()
[![Project](https://img.shields.io/badge/Project-AIML--03%20%28Project%20%231%20of%202%29-blueviolet.svg)]()

> **AIML-03 | Project #1 of 2**  
> An end-to-end, production-grade reference implementation of the modern two-stage retrieval-and-ranking architecture powering industrial recommendation systems. Built on chronological MovieLens splits with PySpark point-in-time feature engineering, TensorFlow Recommenders (TFRS) Two-Tower candidate retrieval, FAISS vector indexing, Platt-calibrated Deep & Cross Network (DCN-v2) and Wide & Deep rankers, Redis caching with a 3-state circuit breaker, Triton Inference Server dual-signature exports, Apache Airflow weekly orchestration, Pydantic data contracts, automated promotion gates, and Population Stability Index (PSI) drift monitoring.

---

## Architecture Diagram

```mermaid
flowchart LR
    subgraph Ingestion & Processing
        R[MovieLens 25M / Demo Ratings] --> V[Pydantic Data Contracts]
        V --> S[Spark Point-in-Time Feature Job]
        S --> F[(Parquet Feature Tables)]
    end

    subgraph Two-Stage Modeling
        V --> T[TF Recommenders Two-Tower]
        T --> I[FAISS IndexFlatIP\nVector Search]
        V --> K[DCN-v2 & Wide & Deep Rankers\n+ Platt Calibration]
    end

    subgraph Evaluation & Promotion
        I --> G[R6 Automated Promotion Gate]
        K --> G
        G --> TR[Triton Dual-Signature\nSavedModels]
        G --> DR[PSI Distribution\nDrift Monitor]
    end

    subgraph High-Performance Serving
        I --> A[FastAPI Gateway]
        K --> A
        CB[30ms Latency Circuit Breaker] <--> A
        C[(Redis / TTL Cache)] <--> A
        A --> W[Living Canvas UI\n& Event Telemetry]
        W --> M[Online A/B Evaluator]
    end

    subgraph Orchestration
        AF[Airflow 9-Task Weekly DAG] --> S
        AF --> T
        AF --> K
        AF --> G
    end
```

---

## Operating Modes

1. **Demo Mode (Zero-GPU, Fast Local Execution):** Uses deterministic `4,000`-interaction CSV (`scripts/make_demo_data.py`), in-process SavedModels, and FAISS indexing, allowing the full end-to-end pipeline to run on a single developer machine in seconds.
2. **Production Mode (Cluster Scale):** Builds PySpark feature tables, retrieves via FAISS cluster, caches in Redis, serves dual-signature (`serve` and `serving_default`) SavedModels via Triton Inference Server, and retrains weekly via Apache Airflow.

---

## Setup & Quickstart Instructions

### Prerequisites
* Python 3.11 or 3.12
* Git
* Docker & Docker Compose (optional, for Triton and Redis multi-container stack)

### 1. Environment Setup

```bash
# Clone the repository
git clone <repo-url>
cd "Recommendation Engine"

# Create and activate virtual environment
python -m venv .venv
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# On Linux/macOS:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements-demo.txt
pip install -r requirements-test.txt
pip install -e .

# Copy environment template
cp .env.example .env
```

### 2. End-to-End Pipeline Execution (Demo Mode)

Run the full candidate retrieval, indexing, deep ranking, and verification pipeline:

```bash
# 1. Generate deterministic demo interactions
python scripts/make_demo_data.py

# 2. Train Two-Tower retrieval model (TFRS)
python -m recommender.training.train_retrieval \
  --ratings data/raw/demo_ratings.csv \
  --movies data/raw/demo_movies.csv \
  --output artifacts/retrieval

# 3. Build FAISS vector index & metadata
python -m recommender.indexing.build_faiss \
  --model artifacts/retrieval \
  --output artifacts/index

python -m recommender.indexing.build_metadata \
  --movies data/raw/demo_movies.csv \
  --item-ids artifacts/index/item_ids.json \
  --output artifacts/index/item_metadata.json

# 4. Train DCN-v2 and Wide & Deep rankers with Platt calibration
python -m recommender.training.train_ranker \
  --ratings data/raw/demo_ratings.csv \
  --output artifacts/ranker \
  --artifacts artifacts

# 5. Synchronize dual-signature models into Triton format & verify
python scripts/sync_triton_models.py --artifacts artifacts --triton-repo triton/model_repository
python scripts/verify_artifacts.py --artifacts artifacts --triton-repo triton/model_repository
```

### 3. Launch Serving Gateway & Interactive UI

```bash
# Start FastAPI gateway with living canvas web interface
uvicorn recommender.service.app:app --reload --port 8000
```

* **Interactive Product UI & Live Telemetry:** `http://127.0.0.1:8000/`
* **Interactive OpenAPI Specs:** `http://127.0.0.1:8000/docs`

---

## Data Pipeline & Chronological Split

For large-scale evaluation on MovieLens 25M:
1. Download `ml-25m.zip` from [GroupLens](https://grouplens.org/datasets/movielens/25m/).
2. Extract `ratings.csv` and `movies.csv` into `data/raw/ml-25m/`.
3. Execute the PySpark point-in-time feature extraction job:

```bash
spark-submit spark/jobs/build_features.py \
  --ratings data/raw/ml-25m/ratings.csv \
  --movies data/raw/ml-25m/movies.csv \
  --output data/processed
```

The split enforces strict **chronological ordering** (70% train, 10% validation, 20% test) with zero future-data leakage across user timestamps.

---

## API Documentation

### Recommendation Endpoint: `GET /v1/recommendations/{user_id}`

Retrieves personalized, ranked item slates for a given user.

#### Query Parameters
* `limit` (int, default: 20): Number of recommendations to return.
* `variant` (string, optional: `control` | `treatment`): Experiment variant routing override.
* `categories` (string, optional): Comma-separated category filters (e.g., `Action,Sci-Fi`).
* `diversity` (bool, default: true): Enable sequential diversity re-ranking.
* `diversity_lambda` (float, default: 0.7): Weight between relevance and diversity.

#### Response Example
```json
{
  "request_id": "req-98f3b21a-4d2b",
  "user_id": "user_42",
  "variant": "treatment",
  "model_version": "v1.2.0",
  "source": "model",
  "fallback_used": false,
  "ranker_status": "promoted",
  "items": [
    { "item_id": "296", "score": 0.941258 },
    { "item_id": "318", "score": 0.928410 },
    { "item_id": "593", "score": 0.910243 }
  ]
}
```

### Telemetry Endpoints: `POST /v1/events/{event_type}`

Accepts `exposure`, `impression`, or `click` telemetry to track slate engagement and online A/B test convergence.

#### Request Example
```json
{
  "request_id": "req-98f3b21a-4d2b",
  "user_id": "user_42",
  "variant": "treatment",
  "event_type": "click",
  "item_id": "296"
}
```

---

## Test Results & Performance Numbers

### Verified Benchmark Results (Milestones M1–M6)

| Pipeline Stage | Metric | Observed Value | Production Threshold | Status |
|---|---|---:|---:|:---:|
| **Candidate Retrieval (TFRS)** | Validation Recall@100 | **0.9660** | $\ge 0.4000$ | **PASS** |
| | Validation Recall@50 | **0.8155** | — | **PASS** |
| | Validation Recall@10 | **0.2087** | — | **PASS** |
| **FAISS Vector Index (IndexFlatIP)** | P50 Search Latency | **0.0321 ms** | — | **PASS** |
| | P95 Search Latency | **0.0382 ms** | $\le 5.0000\text{ ms}$ | **PASS** |
| | P99 Search Latency | **0.0985 ms** | $\le 10.0000\text{ ms}$ | **PASS** |
| **Deep Ranker (DCN-v2 Treatment)** | Validation AUC-ROC | **0.9547** | $\ge 0.7200$ | **PASS** |
| | Expected Calibration Error (ECE) | **0.0044** | $\le 0.0500$ | **PASS** |
| | Validation Log-Loss | **0.1637** | — | **PASS** |
| **Baseline Ranker (Wide & Deep Control)** | Validation AUC-ROC | **0.9555** | — | **PASS** |
| | Expected Calibration Error (ECE) | **0.0071** | $\le 0.0500$ | **PASS** |
| **Held-Out Test Ranking (@20)** | DCN-v2 Recall@20 | **0.8864** | — | **PASS** |
| | DCN-v2 NDCG@20 | **0.4378** | $\ge 0.3500$ | **PASS** |
| | Recall Delta vs Control | **+0.0036** | $\ge 0.0000$ | **PASS** |
| | NDCG Delta vs Control | **+0.0026** | $\ge 0.0000$ | **PASS** |
| **Automated Promotion Gate** | Policy Decision | **`promoted`** | All criteria pass | **PASS** |
| **Distribution Drift (PSI)** | Score Population Stability Index | **0.1479** | $< 0.2500$ | **PASS** |
| **Online A/B Experiment Telemetry** | Control CTR (Wide & Deep) | **0.0980** (49 / 500) | — | Baseline |
| | Treatment CTR (DCN-v2) | **0.1200** (60 / 500) | — | **+22.4% Lift** |
| **Serving Circuit Breaker** | Latency Threshold | **30.0 ms** | Fail-closed | **PASS** |

### Test Suite Execution

* **Unit & Integration Suite (191+ tests):**
  ```bash
  pytest -q -o pythonpath="." tests/ --ignore=tests/e2e
  ```
  *Coverage:* API contracts, FAISS indexer, TFRS two-tower, DCN-v2 ranker, Redis cache, 3-state circuit breaker, Airflow DAG integrity, promotion gate logic, and telemetry benchmarks.
* **Opaque-Box E2E Suite (85 tests across 5 tiers):**
  ```bash
  pytest -q -o pythonpath="." tests/e2e/
  ```
  *Coverage:* Tier 1 (Feature Contracts), Tier 2 (Boundaries & Edge Cases), Tier 3 (Cross-Module Interactions), Tier 4 (High-Concurrency Real-World Workloads), Tier 5 (Adversarial Probes).

---

## Directory Structure

```text
.
├── .github/workflows/ci.yml       # GitHub Actions CI workflow
├── airflow/dags/                  # Apache Airflow retraining DAG
├── configs/                       # Configuration schemas (default.yaml)
├── data/                          # Data store (.gitkept, includes demo CSVs)
├── deliverables/                  # Executive slide presentations (.pptx)
├── docs/                          # Comprehensive technical documentation
│   ├── api.md                     # REST API reference and contracts
│   ├── architecture.md            # System architecture details
│   ├── data.md                    # Data schemas and chronological split
│   ├── demo_runbook.md            # Demo execution manual
│   ├── experiments.md             # A/B testing methodology
│   ├── ml_adoption_report.md      # Organizational ML adoption roadmap
│   ├── reflections.md             # Architectural reflections and tradeoffs
│   └── results.md                 # Empirical metrics and evaluation log
├── events/                        # Telemetry event store (.gitkept)
├── recommender/                   # Core recommendation package
│   ├── contracts.py               # Pydantic data and prediction models
│   ├── diversity.py               # Sequential diversity and MMR reranking
│   ├── evaluation/                # Offline metrics, drift PSI, and A/B test
│   ├── indexing/                  # FAISS FlatIP builder and item metadata
│   ├── models/                    # Two-tower retrieval & DCN-v2 rankers
│   ├── service/                   # FastAPI gateway, cache, circuit breaker, telemetry
│   └── training/                  # Distributed candidate generation and training
├── scripts/                       # Operational scripts & data generators
├── spark/jobs/                    # PySpark point-in-time feature extraction
├── tests/                         # Unit, integration, and E2E test suites
├── triton/                        # Triton model repository contracts (.pbtxt)
├── web/                           # Living Canvas HTML5/JS interactive frontend
└── pyproject.toml                 # Package definition and dependencies
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
