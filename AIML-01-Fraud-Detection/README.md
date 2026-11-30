# Real-Time Financial Fraud Detection Platform

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)](https://fastapi.tiangolo.com/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1+-eb5424.svg)](https://xgboost.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.38+-ff4b4b.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ed.svg)](https://www.docker.com/)
[![CI](https://img.shields.io/badge/CI-Passing-brightgreen.svg)]()
[![Project](https://img.shields.io/badge/Project-AIML--01%20%28Project%20%232%20of%202%29-orange.svg)]()

> **AIML-01 | Project #2 of 2**  
> Sentinel is a production-patterned, real-time financial fraud detection platform that scores transactions using a class-weighted XGBoost tabular model blended with identity-graph network risk. It feeds an explainable analyst queue, supports Kafka streaming event replay, Feast feature definitions, MLflow experiment tracking, Evidently data drift reporting, and Kubernetes deployment.

---

## Architecture Diagram

```mermaid
flowchart LR
    subgraph Data & Ingestion
        D[PaySim CSV / Replay] --> P[Kafka Producer]
        P --> K[(Kafka 'transactions')]
        K --> C[Kafka Consumer]
    end

    subgraph Feature & Scoring Pipeline
        C --> A[FastAPI Scoring Service]
        F[(Feast Feature Store)] --> A
        A --> X[XGBoost Classifier\nscale_pos_weight]
        A --> G[NetworkX / PyG Graph\nIdentity Risk Engine]
    end

    subgraph Decision & Review
        A --> B[Risk Blender\n78% Tabular + 22% Graph]
        B --> Q[(SQLite Analyst Queue)]
        Q --> UI[Streamlit Analyst Desk]
        UI -->|Feedback Labels| T[Retraining Feedback Loop]
    end

    subgraph Governance & MLOps
        D --> ML[MLflow Tracking]
        D --> EV[Evidently Drift Monitor]
        EV -->|30% Drift Threshold| RT[Retraining Trigger]
    end
```

---

## Features & Implementation

| Area | Implementation Highlights |
|---|---|
| **Data Ingestion** | PaySim mobile money transfer adapter + deterministic fallback with severe class imbalance (0.047% fraud rate) |
| **Feature Store** | Feast `feature_repo.py` definitions (transaction velocity, amount ratio, device novelty, location change, balance delta) |
| **Tabular Scoring** | XGBoost with `scale_pos_weight`, calibrated PR-AUC evaluation, and validation-selected decision thresholds |
| **Graph Ring Detection** | NetworkX and PyTorch Geometric GraphSAGE to catch shared identity networks, synthetic IDs, and carding rings |
| **Real-Time Serving** | FastAPI `POST /v1/score` returning calibrated risk score, reason codes, decision, and component breakdowns |
| **Analyst Desk** | Streamlit interactive triage desk with case filtering, risk inspection, and human-in-the-loop feedback labeling |
| **Streaming Simulation** | Confluent-Kafka producer/consumer pipeline + direct API transaction replayer |
| **Drift & Retraining** | Evidently AI drift detection alerting at >= 30% feature drift for controlled pipeline retraining |
| **Container & Cloud** | Multi-service `docker-compose.yml` and Minikube Kubernetes manifests (`k8s/`) |

---

## Setup & Quickstart Instructions

### Prerequisites
* Python 3.11+
* Docker & Docker Compose (optional, for Kafka and full stack deployment)

### 1. Local Environment Setup

```bash
# Clone the repository
git clone <repo-url>
cd "Fraud Detection"

# Create and activate virtual environment
python -m venv .venv
# On Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# On Linux/macOS:
# source .venv/bin/activate

# Install dependencies
pip install -r requirements-dev.txt
pip install -e .

# Copy environment configuration
cp .env.example .env
```

### 2. Prepare Data & Train Model

```bash
# Generate synthetic dataset or process PaySim
python scripts/prepare_data.py
python scripts/eda.py

# Train tabular XGBoost model with MLflow tracking
python scripts/train_tabular.py
```

### 3. Run Scoring API & Analyst UI

In **Terminal 1** (Start FastAPI backend):
```bash
uvicorn app.main:app --reload --port 8000
```

In **Terminal 2** (Start Streamlit dashboard):
```bash
streamlit run dashboard.py --server.port 8501
```

In **Terminal 3** (Replay live transactions):
```bash
python scripts/replay_transactions.py --limit 500 --rate 20
```

* **Interactive Analyst Dashboard:** `http://localhost:8501`
* **Interactive OpenAPI Docs:** `http://localhost:8000/docs`

### 4. Running with Kafka & Docker Compose

```bash
# Start Kafka, Zookeeper, and Sentinel services
docker compose up --build -d

# Stream transactions through Kafka
python scripts/consume_kafka.py
python scripts/replay_transactions.py --kafka --limit 500
```

---

## API Documentation

### Scoring Endpoint: `POST /v1/score`

Scores a financial transaction event in real-time.

#### Request Payload
```json
{
  "transaction_id": "tx_1001",
  "account_id": "C12345678",
  "amount": 450000.0,
  "transaction_type": "TRANSFER",
  "old_balance_orig": 450000.0,
  "new_balance_orig": 0.0,
  "old_balance_dest": 0.0,
  "new_balance_dest": 0.0,
  "device_id": "dev_9941",
  "ip_address": "198.51.100.14"
}
```

#### Response Payload
```json
{
  "transaction_id": "tx_1001",
  "fraud_score": 0.942,
  "tabular_score": 0.961,
  "graph_score": 0.875,
  "decision": "DECLINE",
  "reasons": [
    "High transaction velocity in past 10 minutes",
    "Originating balance depleted completely",
    "Shared device linked to 3 suspicious accounts"
  ],
  "latency_ms": 12.4
}
```

### Case Management Endpoints

* **`GET /v1/cases`**: List transactions flagged for review, filterable by status (`PENDING`, `CONFIRMED_FRAUD`, `FALSE_POSITIVE`).
* **`PATCH /v1/cases/{transaction_id}`**: Submit human analyst triage resolution:
  ```json
  {
    "status": "CONFIRMED_FRAUD",
    "analyst_notes": "Identified synthetic identity ring operating across 3 new devices."
  }
  ```

---

## Test Results & Performance Numbers

### PaySim Benchmark Metrics (Held-Out Evaluation)

The evaluation was conducted on a chronologically ordered slice of 500,000 transactions containing 233 fraud instances (0.047% positive prevalence).

| Metric | Random Baseline | Sentinel XGBoost | Target / Status |
|---|---:|---:|---|
| **Evaluation Set** | 100,000 txns | 100,000 txns | 47 fraud cases |
| **PR-AUC (Precision-Recall)** | 0.00047 | **0.2146** | **456x above random baseline** |
| **ROC-AUC** | 0.5000 | **0.9984** | Exceptional discrimination |
| **Precision** | 0.047% | **1.000** (at F1 threshold) | Zero false alarms at selected cut |
| **Recall** | 100.0% | **0.170** (at 0.993 cut) | Tunable against analyst queue budget |
| **P95 Scoring Latency** | — | **< 15.0 ms** | Real-time SLA compliant |

### Test Suite Execution

```bash
pytest -q
```
* **Status:** `2 passed, 1 warning in 9.48s`
* **Test Modules:**
  * `tests/test_api.py`: FastAPI endpoints, input schemas, scoring ranges, edge cases.
  * `tests/test_features.py`: Feature calculation consistency and Feast schema compatibility.

---

## Drift Monitoring & Retraining

Sentinel uses Evidently AI to assess data drift against baseline distributions:

```bash
python scripts/drift_report.py --current data/transactions.csv
```
* Generates `reports/drift.html` visual drift inspection.
* When >= 30% of monitored features show statistical drift (Wasserstein distance / KS-test $p < 0.05$), the system emits `RETRAIN_TRIGGERED` to notify the pipeline orchestrator.

---

## Directory Structure

```text
.
├── .github/workflows/ci.yml       # GitHub Actions CI pipeline
├── app/                           # FastAPI service layer
│   ├── main.py                    # API entrypoint and lifecycle
│   ├── config.py                  # Pydantic Settings
│   ├── schemas.py                 # Request and response models
│   └── services/                  # Scoring, feature computation, cases, and graph
├── dashboard.py                   # Streamlit analyst triage desk
├── data/                          # Dataset directory (.gitkept)
├── docs/                          # Architecture and benchmark documentation
│   ├── architecture.md            # In-depth architectural design
│   └── results.md                 # Detailed PaySim empirical experiment results
├── k8s/                           # Minikube / Kubernetes manifests
│   ├── namespace.yaml
│   ├── api.yaml
│   └── dashboard.yaml
├── models/                        # Serialized model weights (.gitkept)
├── scripts/                       # MLOps pipeline scripts
│   ├── prepare_data.py            # Data generation & PaySim transformation
│   ├── train_tabular.py           # XGBoost training with MLflow tracking
│   ├── train_graph.py             # PyG GraphSAGE baseline
│   ├── drift_report.py            # Evidently drift detection
│   ├── replay_transactions.py     # Streaming transaction simulation
│   └── consume_kafka.py           # Kafka streaming consumer
├── tests/                         # Pytest test suite
├── docker-compose.yml             # Local multi-service orchestration
├── Dockerfile                     # Multi-stage production container
└── pyproject.toml                 # Package definition and tool configurations
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
