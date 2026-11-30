# Demo Runbook

This runbook demonstrates the complete two-stage recommendation, quality-gate, drift-monitoring, and online A/B telemetry path on MovieLens-shaped demo data. The synthetic generator creates five latent taste groups so the two-tower and deep ranking models learn real ranking signals quickly on one machine; it does not replace MovieLens 25M evaluation.

## 1. Environment & Artifact Build

1. Create and activate a Python 3.10 to 3.12 virtual environment.
2. Install demo dependencies: `pip install -r requirements-demo.txt`.
3. Generate deterministic demo data (`4,000` ratings, `100` users, `300` items):
   ```bash
   python scripts/make_demo_data.py
   ```
4. Train retrieval, build FAISS index, generate item content metadata, train calibrated rankers (DCN-v2 + Wide & Deep), and sync Triton SavedModels:
   ```bash
   python -m recommender.training.train_retrieval --ratings data/raw/demo_ratings.csv --movies data/raw/demo_movies.csv --output artifacts/retrieval
   python -m recommender.indexing.build_faiss --model artifacts/retrieval --output artifacts/index
   python -m recommender.indexing.build_metadata --movies data/raw/demo_movies.csv --item-ids artifacts/index/item_ids.json --output artifacts/index/item_metadata.json
   python -m recommender.training.train_ranker --ratings data/raw/demo_ratings.csv --output artifacts/ranker --artifacts artifacts
   python scripts/sync_triton_models.py --artifacts artifacts --triton-repo triton/model_repository
   ```
5. Validate the complete artifact and Triton bundle:
   ```bash
   python scripts/verify_artifacts.py --artifacts artifacts --triton-repo triton/model_repository
   ```

## 2. Offline Promotion Gate & PSI Drift Verification

6. Generate held-out chronological predictions for control and treatment and run the automated promotion gate (`Recall@100 >= 0.40`, `NDCG@20 >= 0.35`, `AUC >= 0.72`, `ECE <= 0.05`, `p95 <= 45.0 ms`):
   ```bash
   python -m recommender.evaluation.generate_offline_predictions --ratings data/raw/demo_ratings.csv --artifacts artifacts --variant control --output artifacts/eval/control.jsonl
   python -m recommender.evaluation.generate_offline_predictions --ratings data/raw/demo_ratings.csv --artifacts artifacts --variant treatment --force-ranker --output artifacts/eval/treatment.jsonl
   python -m recommender.evaluation.compare_variants --control artifacts/eval/control.jsonl --treatment artifacts/eval/treatment.jsonl --k 20 --metrics artifacts/ranker/metrics.json --retrieval-metrics artifacts/retrieval/metrics.json --latency-report artifacts/index/latency_benchmark.json --min-retrieval-recall 0.40 --min-ndcg 0.35 --min-auc 0.72 --max-ece 0.05 --max-p95-latency-ms 45.0 --policy artifacts/ranker/ranking_policy.json
   ```
7. Inspect prediction distribution drift via Population Stability Index (PSI):
   ```bash
   python -m recommender.evaluation.drift --reference artifacts/eval/control.jsonl --current artifacts/eval/treatment.jsonl
   ```

## 3. Interactive Web UI & Online Telemetry Demo

8. Start the FastAPI serving gateway:
   ```bash
   uvicorn recommender.service.app:app --reload
   ```
9. Open the interactive web demo at `http://127.0.0.1:8000/` (and Swagger docs at `http://127.0.0.1:8000/docs`):
   - Request user `1` with `Treatment (DCN-v2)` to inspect model-backed two-stage ranking (`source: "model"`, `ranker_status: "promoted"`).
   - Click **Log click** on one or more recommended items to send `POST /v1/events/click` alongside automatic `POST /v1/events/exposure` telemetry.
   - Request unknown user `9999` with category `Action, Comedy` to verify `content_fallback` (and without categories for `popularity_fallback`).
10. Summarize live online A/B telemetry (deduplicated exposures, click-through rate, NDCG@10, Recall@10, and Chi-Square significance):
   ```bash
   python -m recommender.evaluation.online --events events/online_events.jsonl
   ```

## 4. Recording Checkpoints & Production Scale Transition

Show these checkpoints during a live walkthrough or screen recording:
- Artifact & Triton validation (`verify_artifacts.py`) exits `0` with `ranker_status: "promoted"`.
- Promotion gate (`compare_variants`) and PSI drift monitor (`drift`) report passing thresholds.
- Web UI (`http://127.0.0.1:8000/`) returns model-backed items for user `1`, records exposure and click events, and safely degrades for cold-start user `9999`.
- Online A/B evaluator (`recommender.evaluation.online`) deduplicates events and reports CTR + significance.

Before production deployment, download MovieLens 25M under its GroupLens license, run the PySpark point-in-time feature job (`spark/jobs/build_features.py`), rerun the pipeline, and record `Recall@100`, `Recall@10/20`, `NDCG@10/20`, `AUC-ROC`, `ECE`, and `p95` latency in `docs/results.md`.
