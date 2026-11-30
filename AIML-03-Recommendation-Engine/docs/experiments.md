# A/B Experiment Design & Evaluation

## 1. Variant Assignment & Traffic Routing

* **Control (`control`)**: Uses the **Wide & Deep** ranker (`wide_and_deep_ranker`, Platt-calibrated) over the top-200 FAISS candidates when `ranking_policy.json` has `status: "promoted"` (or when `--force-ranker` is used offline). In `shadow` mode, `control` safely serves raw retrieval similarity order.
* **Treatment (`treatment`)**: Uses the **Deep & Cross Network (DCN-v2)** ranker (`dcn_ranker`, Platt-calibrated) over the identical top-200 FAISS candidate pool when `status: "promoted"`.
* **Deterministic Assignment (`recommender/service/experiment.py`)**: `assign_variant(user_id, salt="rec_v1")` hashes `f"{salt}:{user_id}"` via SHA-256 and routes `< 50%` to `"control"` and `>= 50%` to `"treatment"`, ensuring sticky per-user variant assignment across sessions.
* **Shadow-by-Default & Safety Flags**: `EXPERIMENT_ENABLED` defaults to `false` (all organic traffic routes to `"control"` unless enabled for a pre-registered test), while callers can pass `?variant=control` or `?variant=treatment` for QA. Invalid `variant` query values fall back silently to deterministic routing / `"control"`.

## 2. Offline Promotion Gates (`recommender/evaluation/compare_variants.py`)

Before a newly trained ranker flips from `"shadow"` to `"promoted"`, the chronological holdout comparison and automated promotion gate require:
* Non-negative deltas vs Control (`--min-recall-delta 0.0`, `--min-ndcg-delta 0.0`) and beating the **Category-Stratified Popularity Baseline** (`recommender/evaluation/offline.py`).
* Stage 1 Retrieval Recall@100 `>= 0.40` (`--retrieval-metrics artifacts/retrieval/metrics.json --min-retrieval-recall 0.40`).
* Stage 2 Ranking NDCG@20 `>= 0.35` (`--k 20 --min-ndcg 0.35`), validation AUC-ROC `>= 0.72` (`--min-auc 0.72`), and calibration ECE `<= 0.05` (`--max-ece 0.05`).
* Latency budget p95 `<= 45.0 ms` (`--latency-report artifacts/index/latency_benchmark.json --max-p95-latency-ms 45.0`).
* On any gate violation, `compare_variants` emits `"Treatment failed offline promotion gate"`, exits non-zero, and preserves `ranking_policy.json` as `"shadow"`.

## 3. Online A/B Telemetry & Statistical Significance (`recommender/evaluation/online.py`)

* **Primary Metric**: `CTR = clicks / exposures`.
* **Ranking & Guardrail Metrics**: `ndcg@10`, `recall@K`, p95 latency, fallback rate, and distribution drift (PSI via `recommender.evaluation.drift`).
* **Event Hygiene**: `evaluate_online_events` deduplicates `(request_id, item_id)` exposures, handles batch impressions (`items: [...]`), ignores orphan clicks without a matching prior exposure, rejects cross-variant click contamination, and handles out-of-order log lines via deferred click matching.
* **Significance Testing**: Computes a 2x2 Pearson Chi-Square contingency test (`scipy.stats.chi2_contingency`) at `alpha = 0.05` (`chi2_statistic`, `p_value`, `significant`).

### Checked-in Demo Telemetry (`events/online_events.jsonl`)
Run `python -m recommender.evaluation.online --events events/online_events.jsonl`:
* **Control**: `49 / 500` clicks (`CTR = 0.0980`), `ndcg@10 = 0.4845`, `recall@10 = 0.6800`
* **Treatment**: `60 / 500` clicks (`CTR = 0.1200`), `ndcg@10 = 0.6092`, `recall@10 = 0.7600`
* **Lift & Significance**: `+0.0220` absolute (`+22.45%` relative CTR lift), `chi2 = 1.0297`, `p = 0.3102` (`significant: false` — illustrates why sample size must not be stopped early on small counts).
