# Sentinel architecture

```mermaid
flowchart LR
    D[PaySim or replay source] --> P[Kafka producer]
    P --> K[(Kafka transactions topic)]
    K --> C[Consumer]
    C --> A[FastAPI scoring service]
    A --> F[Feast online features]
    A --> X[XGBoost model]
    A --> G[Graph risk or PyG GNN]
    A --> Q[(Analyst cases)]
    Q --> UI[Streamlit analyst desk]
    D --> T[Feature engineering and training]
    T --> M[MLflow]
    D --> E[Evidently drift report]
    E --> R[Retraining trigger]
```

The FastAPI endpoint blends 78 percent tabular risk and 22 percent graph risk.
The online demo feature store has the same feature names as `feature_repo.py`; in a deployed setup, apply that repository to a Feast registry and replace the in memory accessor with `get_online_features`.

## API contract

`POST /v1/score` accepts a transaction event and returns a score from zero to one, individual component scores, a decision, reasons, and the calculated feature vector. Scores above the configured threshold enter the analyst queue.

`GET /v1/cases` lists open and historical alerts. `PATCH /v1/cases/{transaction_id}` records a case status and an analyst feedback label. Confirmed labels should be joined into the next training run.
