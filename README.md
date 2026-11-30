# Nexvia AI/ML Engineering Internship Portfolio

[![CI](https://github.com/JoshDilipkumarPatel/Nexvia-Internship/actions/workflows/ci.yml/badge.svg)](https://github.com/JoshDilipkumarPatel/Nexvia-Internship/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-ff6f00.svg)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1+-eb5424.svg)](https://xgboost.readthedocs.io/)
[![FAISS](https://img.shields.io/badge/FAISS-IndexFlatIP-brightgreen.svg)](https://github.com/facebookresearch/faiss)
[![Triton](https://img.shields.io/badge/Triton-Inference%20Server-76b900.svg)](https://github.com/triton-inference-server/server)
[![Apache Airflow](https://img.shields.io/badge/Airflow-2.9+-017cee.svg)](https://airflow.apache.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ed.svg)](https://www.docker.com/)

> **Comprehensive Repository of AI/ML Engineering Initiatives developed during the Nexvia Internship.**  
> This monorepo consolidates two end-to-end, production-grade enterprise machine learning platforms designed, engineered, benchmarked, and containerized:
> 1. **Project #1 (`AIML-03`): Large-Scale Personalized Recommendation Engine**
> 2. **Project #2 (`AIML-01`): Real-Time Financial Fraud Detection Platform**

---

## Executive Portfolio Overview

| Attribute | Project #1: Recommendation Engine (`AIML-03`) | Project #2: Fraud Detection Platform (`AIML-01`) |
|---|---|---|
| **Domain** | Personalized Content & Product Discovery | Real-Time Financial Crime & Risk Scoring |
| **Primary Architecture** | Two-Stage Industrial Retrieval & Deep Ranking | Blended Tabular Gradient Boosting & Graph Ring Detection |
| **Core Models** | Two-Tower Retrieval (TFRS), DCN-v2 & Wide & Deep Rankers | Class-Weighted XGBoost (`scale_pos_weight`) & PyG GraphSAGE |
| **Vector & Feature Store** | FAISS `IndexFlatIP` (64-dim) & PySpark Feature Store | Feast Feature Registry (`feature_repo.py`) |
| **Serving & Inference** | FastAPI Gateway + Triton Inference Server (Dual Signature) | FastAPI Real-Time Scoring (`POST /v1/score`) |
| **Reliability & Protection** | 30ms Fail-Closed Circuit Breaker & Redis Cache | P95 Latency < 15ms & SQLite Analyst Queue |
| **Orchestration & MLOps** | Apache Airflow 9-Task Weekly DAG + Automated Promotion Gate | Kafka Streaming Replay + Evidently AI Drift Monitoring |
| **Interactive UI** | HTML5/JS "Living Canvas" Product Showcase with Telemetry | Streamlit Analyst Desk with Feedback Labeling |
| **Primary Benchmark** | **NDCG@20: 0.4378**, **Validation Recall@100: 0.9660** | **PR-AUC: 0.2146** (**456x above random baseline**) |
| **Inference Latency** | **FAISS P95: 0.0382 ms** | **End-to-End P95: < 15.0 ms** |
| **Test Coverage** | 191+ Unit/Integration Tests + 85 Opaque-Box E2E Tests | 2 Unit/Integration Test Suites + Feast Compatibility |

---

## Project #1 (`AIML-03`): Large-Scale Personalized Recommendation Engine

📁 **Source Code Directory:** [`AIML-03-Recommendation-Engine/`](./AIML-03-Recommendation-Engine)

### Architecture Overview

```mermaid
flowchart LR
    subgraph Data & Feature Engineering
        D[MovieLens 25M / Demo Data] --> V[Pydantic Data Contracts]
        V --> S[Spark Point-in-Time Job]
        S --> F[(Parquet Feature Tables)]
    end

    subgraph Two-Stage Modeling
        V --> T[TF Recommenders Two-Tower]
        T --> I[FAISS IndexFlatIP\nVector Search]
        V --> K[DCN-v2 & Wide & Deep\n+ Platt Calibration]
    end

    subgraph Evaluation & Promotion
        I --> G[Automated Promotion Gate]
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

### Key Highlights & Technical Accomplishments

1. **Two-Stage Retrieval & Deep Ranking:**
   * **Stage 1 (Candidate Retrieval):** TensorFlow Recommenders (TFRS) Two-Tower architecture mapping users and items into a shared 64-dimensional latent embedding space, indexed via FAISS `IndexFlatIP`.
   * **Stage 2 (Fine-Grained Ranking):** Deep & Cross Network (DCN-v2) with explicit feature interactions, paired with Wide & Deep architecture as a baseline, calibrated via Platt scaling (sigmoid calibration).
2. **Resilient Serving Infrastructure:**
   * FastAPI async gateway protected by an active 3-state circuit breaker (Closed, Open, Half-Open) tripping on latency exceeding 30ms or consecutive errors, falling back safely to content-stratified popularity.
   * Model export contracts supporting dual signatures (`serve` and `serving_default`) for direct deployment to Triton Inference Server.
3. **Automated Promotion Gates & Governance:**
   * 6-step promotion gate validating minimum retrieval recall ($\ge 0.40$), ranking NDCG ($\ge 0.35$), ROC-AUC ($\ge 0.72$), ECE ($\le 0.05$), latency ($\le 45\text{ ms}$), and non-negative delta over control before promoting candidate models.
   * Continuous monitoring of score distribution drift using the Population Stability Index (PSI).
4. **Airflow Orchestration:**
   * 9-task weekly DAG automating the end-to-end retraining lifecycle: feature extraction, model retraining, FAISS index construction, artifact verification, candidate scoring, and promotion gating.

### Empirical Performance Metrics

| Evaluation Dimension | Metric | Observed Value | Production Threshold | Status |
|---|---|---:|---:|:---:|
| **Candidate Retrieval** | Validation Recall@100 | **0.9660** | $\ge 0.4000$ | **PASS** |
| | Validation Recall@50 | **0.8155** | — | **PASS** |
| **Vector Search** | FAISS P50 Search Latency | **0.0321 ms** | — | **PASS** |
| | FAISS P95 Search Latency | **0.0382 ms** | $\le 5.0000\text{ ms}$ | **PASS** |
| | FAISS P99 Search Latency | **0.0985 ms** | $\le 10.0000\text{ ms}$ | **PASS** |
| **Deep Ranker (DCN-v2)** | Validation ROC-AUC | **0.9547** | $\ge 0.7200$ | **PASS** |
| | Expected Calibration Error (ECE) | **0.0044** | $\le 0.0500$ | **PASS** |
| | Held-Out Test NDCG@20 | **0.4378** | $\ge 0.3500$ | **PASS** |
| | Recall Delta vs Control | **+0.0036** | $\ge 0.0000$ | **PASS** |
| **Drift Monitoring** | Score Population Stability Index (PSI) | **0.1479** | $< 0.2500$ | **PASS** |
| **Online A/B Experiment** | Treatment CTR vs Control CTR | **0.1200 vs 0.0980** | — | **+22.4% Lift** |
| **Reliability** | Latency Circuit Breaker Threshold | **30.0 ms** | Fail-Closed | **PASS** |

---

## Project #2 (`AIML-01`): Real-Time Financial Fraud Detection Platform

📁 **Source Code Directory:** [`AIML-01-Fraud-Detection/`](./AIML-01-Fraud-Detection)

### Architecture Overview

```mermaid
flowchart LR
    subgraph Ingestion & Event Streaming
        D[PaySim Dataset / Event Generator] --> P[Kafka Producer]
        P --> K[(Kafka 'transactions')]
        K --> C[Kafka Consumer]
    end

    subgraph Feature & Risk Engines
        C --> A[FastAPI Scoring Engine]
        F[(Feast Feature Store)] --> A
        A --> X[XGBoost Classifier\nscale_pos_weight]
        A --> G[NetworkX / PyG Graph\nIdentity Risk Engine]
    end

    subgraph Decisioning & Human Review
        A --> B[Risk Blender\n78% Tabular + 22% Graph]
        B --> Q[(SQLite Case Queue)]
        Q --> UI[Streamlit Analyst Desk]
        UI -->|Analyst Feedback Labels| T[Retraining Feedback Loop]
    end

    subgraph Drift & Governance
        D --> ML[MLflow Tracking]
        D --> EV[Evidently Drift Monitor]
        EV -->|>= 30% Drift Threshold| RT[Retraining Trigger]
    end
```

### Key Highlights & Technical Accomplishments

1. **Extreme Class-Imbalance Handling:**
   * Evaluated on 500,000 time-ordered PaySim mobile transactions containing only 233 fraudulent events (0.047% positive prevalence).
   * Utilized `scale_pos_weight` inside XGBoost combined with Precision-Recall AUC (PR-AUC) optimization to prevent deceptive high accuracy.
2. **Hybrid Tabular & Graph Risk Blending:**
   * Blends 78% tabular behavioral risk (velocity spikes, balance anomalies, device novelty) with 22% identity-graph ring risk (shared devices, IPs, and confirmed fraud neighbor degrees) calculated via NetworkX and PyTorch Geometric GraphSAGE.
3. **Real-Time Scoring API:**
   * Sub-15ms FastAPI endpoint returning calibrated fraud scores, component risk breakdowns, transaction decisions (`APPROVE`, `FLAG`, `DECLINE`), and human-interpretable reason codes.
4. **Analyst Desk & Triage Queue:**
   * Streamlit interactive review workspace allowing financial analysts to inspect flagged alerts, visualize identity networks, and submit feedback labels that flow into subsequent retraining splits.
5. **Data Drift & Retraining Control:**
   * Integrated Evidently AI to track feature distribution drift (Wasserstein distance & Kolmogorov-Smirnov test). Emits automated `RETRAIN_TRIGGERED` alerts when drift exceeds 30% of feature space.

### Empirical Performance Metrics

| Metric | Random Baseline | Sentinel Platform | Production Target / Significance |
|---|---:|---:|---|
| **Evaluation Set Size** | 100,000 txns | 100,000 txns | 47 observed fraud transactions |
| **Precision-Recall AUC (PR-AUC)** | 0.00047 | **0.2146** | **456x lift above random prevalence** |
| **ROC-AUC** | 0.5000 | **0.9984** | Robust rank-order discrimination |
| **Precision (at Selected Cut)** | 0.047% | **1.000** | Zero false positives at primary threshold |
| **Recall (at Selected Cut)** | 100.0% | **0.170** | Calibrated against human analyst capacity |
| **P95 Scoring Latency** | — | **< 15.0 ms** | Real-time payment gateway compliant |

---

## Monorepo Directory Layout

```text
Nexvia-Internship/
├── .github/
│   └── workflows/
│       └── ci.yml                          # Unified GitHub Actions test runner
├── .gitattributes                          # Normalizes line endings across platforms
├── .gitignore                              # Comprehensive enterprise ignore policy
├── README.md                               # Master portfolio overview
│
├── AIML-01-Fraud-Detection/                # Project #2: Financial Fraud Detection Platform
│   ├── app/                                # FastAPI scoring backend & services
│   │   ├── main.py                         # API lifecycle & endpoints
│   │   ├── config.py                       # Pydantic Settings
│   │   ├── schemas.py                      # Transaction & score schemas
│   │   └── services/                       # Tabular, graph, case, & feature logic
│   ├── dashboard.py                        # Streamlit analyst review desk
│   ├── docs/                               # Architecture and PaySim results
│   ├── k8s/                                # Kubernetes / Minikube manifests
│   ├── scripts/                            # Data prep, training, replay, & drift
│   ├── tests/                              # Pytest test suite
│   ├── docker-compose.yml                  # Kafka & service compose stack
│   ├── Dockerfile                          # Multi-stage production container
│   ├── pyproject.toml                      # Package build metadata
│   └── requirements.txt                    # Python dependencies
│
└── AIML-03-Recommendation-Engine/          # Project #1: Large-Scale Recommendation Engine
    ├── airflow/dags/                       # 9-task weekly retraining DAG
    ├── configs/                            # System configurations (default.yaml)
    ├── data/raw/                           # Demo data (demo_movies.csv, demo_ratings.csv)
    ├── deliverables/                       # Project presentation slide decks (.pptx)
    ├── docs/                               # In-depth API, architecture, and results
    ├── recommender/                        # Core recommendation package
    │   ├── contracts.py                    # Pydantic schemas & contracts
    │   ├── diversity.py                    # MMR & sequential diversity reranker
    │   ├── evaluation/                     # Offline metrics, PSI drift, & A/B testing
    │   ├── indexing/                       # FAISS FlatIP indexer & metadata
    │   ├── models/                         # Two-Tower & DCN-v2 models
    │   ├── service/                        # FastAPI gateway, cache, & circuit breaker
    │   └── training/                       # Candidate generation & training routines
    ├── scripts/                            # Pipeline executors & model verification
    ├── spark/jobs/                         # PySpark point-in-time feature extractors
    ├── tests/                              # 191+ unit/integration & 85 E2E tests
    ├── triton/                             # Triton Inference Server contracts (.pbtxt)
    ├── web/                                # Living Canvas HTML5/JS frontend
    ├── docker-compose.yml                  # Redis, Triton, & API compose stack
    └── pyproject.toml                      # Package dependencies & configuration
```

---

## Quickstart & Replication Instructions

### Prerequisites
* Python 3.11 or 3.12
* Git
* Docker & Docker Compose (optional for streaming/serving stacks)

### 1. Clone the Portfolio

```bash
git clone https://github.com/JoshDilipkumarPatel/Nexvia-Internship.git
cd Nexvia-Internship
```

### 2. Run Project #1: Recommendation Engine (`AIML-03`)

```bash
cd AIML-03-Recommendation-Engine
python -m venv .venv
# Activate virtual environment:
# Windows: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements-demo.txt
pip install -r requirements-test.txt
pip install -e .

# Run deterministic training and indexing pipeline:
python scripts/make_demo_data.py
python -m recommender.training.train_retrieval --ratings data/raw/demo_ratings.csv --movies data/raw/demo_movies.csv --output artifacts/retrieval
python -m recommender.indexing.build_faiss --model artifacts/retrieval --output artifacts/index
python -m recommender.indexing.build_metadata --movies data/raw/demo_movies.csv --item-ids artifacts/index/item_ids.json --output artifacts/index/item_metadata.json
python -m recommender.training.train_ranker --ratings data/raw/demo_ratings.csv --output artifacts/ranker --artifacts artifacts

# Launch interactive UI and API gateway:
uvicorn recommender.service.app:app --reload --port 8000
```
* **Living Canvas UI:** `http://127.0.0.1:8000/`
* **Interactive OpenAPI Specs:** `http://127.0.0.1:8000/docs`

### 3. Run Project #2: Fraud Detection Platform (`AIML-01`)

```bash
cd ../AIML-01-Fraud-Detection
python -m venv .venv
# Activate virtual environment:
# Windows: .\.venv\Scripts\Activate.ps1 | Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e .

# Prepare data and train model:
python scripts/prepare_data.py
python scripts/train_tabular.py

# Launch scoring API (Terminal 1):
uvicorn app.main:app --reload --port 8001

# Launch Analyst Desk UI (Terminal 2):
streamlit run dashboard.py --server.port 8501

# Replay streaming transactions (Terminal 3):
python scripts/replay_transactions.py --limit 500 --rate 20
```
* **Analyst Desk Dashboard:** `http://localhost:8501`
* **Scoring API Specs:** `http://localhost:8001/docs`

---

## Testing & Quality Assurance

Both projects include comprehensive automated test suites executed on every pull request via GitHub Actions:

```bash
# Run Recommendation Engine tests:
cd AIML-03-Recommendation-Engine
pytest -q -o pythonpath="." tests/ --ignore=tests/e2e

# Run Fraud Detection tests:
cd ../AIML-01-Fraud-Detection
pytest -q
```

---

## Author & Internship Attribution

* **Author:** Josh Dilipkumar Patel
* **GitHub:** [@JoshDilipkumarPatel](https://github.com/JoshDilipkumarPatel)
* **Organization:** Nexvia
* **Track:** AI/ML Engineering Internship
