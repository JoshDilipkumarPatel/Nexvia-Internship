# Results Log

Record real pipeline runs here; do not present synthetic demo results as production performance. For every run, record run date, dataset/version, retrieval recall, FAISS latency, ranking Recall@K/NDCG@K/AUC/ECE, Category-Stratified Popularity Baseline comparison, promotion gate status, and online A/B telemetry.

---

## Current Verified Run — 2026-11-22 (Milestones M1–M6)

* **Dataset:** Generated latent-preference demo (`scripts/make_demo_data.py`, `seed=7`), `4,000` ratings, `100` users, `300` items, `5` genres (`Action`, `Comedy`, `Drama`, `Sci-Fi`, `Thriller`).
* **Chronological Split (`artifacts/retrieval/split_manifest.json`):** `train=2,800` (`<= 1705038200`), `validation=400` (`<= 1705758200`), `test=800` (`>= 1705760000`), zero timestamp overlap.
* **Candidate Retrieval (`artifacts/retrieval/metrics.json`):**
  * `train_recall_at_100 = 0.9899` (`0.989899`)
  * `validation_recall_at_100 = 0.9660` (`0.966019`, target `>= 0.40`)
  * `validation_recall_at_50 = 0.8155` (`0.815534`), `validation_recall_at_10 = 0.2087` (`0.208738`)
* **FAISS Index (`artifacts/index/latency_benchmark.json`):** `IndexFlatIP`, `ntotal=300`, `dim=64`, `trials=100`, `k=100`, `p50=0.0321 ms`, `p95=0.0382 ms` (target `<= 5.0 ms`), `p99=0.0985 ms`.
* **Candidate Pool Diagnostics (`artifacts/ranker/candidate_diagnostics.json`):** Train coverage `1777/1782 = 0.9972`; Validation coverage `202/206 = 0.9806`.
* **Deep Ranking Validation & Platt Calibration (`artifacts/ranker/metrics.json`):**
  * `train_examples = 8,885`, `validation_examples = 1,010` (FAISS unseen hard negatives + positives).
  * **DCN-v2 (`dcn_ranker`, Treatment):** `val_auc = 0.9547`, `val_ece = 0.0044` (raw ECE `0.0132`), `val_logloss = 0.1637`.
  * **Wide & Deep (`wide_and_deep_ranker`, Control):** `val_auc = 0.9555`, `val_ece = 0.0071` (raw ECE `0.0203`), `val_logloss = 0.1673`.

### Offline Held-Out Test Comparison (`92` Eligible Chronological Test Users)

| Model / Variant | Recall@10 | NDCG@10 | Recall@20 | NDCG@20 | Slate AUC-ROC |
|---|---:|---:|---:|---:|---:|
| **Category-Stratified Popularity Baseline** | 0.4925 | 0.2969 | 0.8937 | 0.4347 | 0.9306 |
| **Raw Retrieval (`retrieval.jsonl`)** | 0.3238 | 0.2332 | 0.5603 | 0.3117 | 0.8923 |
| **Wide & Deep Control (`control.jsonl`)** | 0.4264 | 0.2824 | 0.8828 | 0.4352 | 0.9322 |
| **DCN-v2 Treatment (`treatment.jsonl`)** | **0.4986** | **0.3059** | **0.8864** | **0.4378** | 0.9272 |

* **Deltas (DCN-v2 vs Wide & Deep Control):** `@10`: `recall_delta = +0.0722`, `ndcg_delta = +0.0235`; `@20`: `recall_delta = +0.0036`, `ndcg_delta = +0.0026`.
* **Deltas (DCN-v2 vs Category-Stratified Popularity Baseline):** `@10`: `recall_delta = +0.0061`, `ndcg_delta = +0.0090`; `@20`: `recall_delta = -0.0072`, `ndcg_delta = +0.0030`.
* **Note on Demo vs Production NDCG@10:** On this `4,000`-row synthetic dataset, DCN-v2 achieves `NDCG@20 = 0.4378` (`>= 0.42`) and `NDCG@10 = 0.3059` (beating both Wide & Deep and the popularity baseline). Production MovieLens 25M qualification (`NDCG@10 >= 0.42`) remains gated on running the 25M dataset.

### Automated Promotion Gate & Drift Check (`R6`)

* **Promotion Gate (`recommender.evaluation.compare_variants --k 20`):**
  * `min_retrieval_recall >= 0.40`: **PASS** (`0.9660`)
  * `min_ndcg >= 0.35`: **PASS** (`0.4378`)
  * `min_auc >= 0.72`: **PASS** (`0.9547`)
  * `max_ece <= 0.05`: **PASS** (`0.0044`)
  * `max_p95_latency_ms <= 45.0`: **PASS** (`0.0382 ms` FAISS benchmark)
  * `recall_delta >= 0.0` (`+0.0036`) & `ndcg_delta >= 0.0` (`+0.0026`): **PASS**
  * **Policy Decision (`artifacts/ranker/ranking_policy.json`):** **`promoted`**.
* **Prediction Drift (`recommender.evaluation.drift` — Control vs Treatment scores):** `PSI = 0.1479` (`moderate_drift`, `< 0.25` alert threshold).

### Online A/B Telemetry (`events/online_events.jsonl`)

* **Control:** `49 / 500` clicks (`CTR = 0.0980`), `ndcg@10 = 0.4845`, `recall@10 = 0.6800`
* **Treatment:** `60 / 500` clicks (`CTR = 0.1200`), `ndcg@10 = 0.6092`, `recall@10 = 0.7600`
* **Lift & Significance:** `+0.0220` absolute CTR (`+22.45%` relative lift), `chi2 = 1.0297`, `p = 0.3102` (`significant = false` at `alpha = 0.05` due to `500`-exposure sample size).

### Automated Test Suite Coverage (`250` Total Tests)

* **Unit & Integration (`tests/ --ignore=tests/e2e`):** `165` tests passing (`100%`, including `7` Tier 5 adversarial coverage hardening tests in `tests/test_tier5_adversarial.py`).
* **Independent E2E Suite (`tests/e2e/`):** `85` opaque-box tests across Tiers 1–4 (`35` Tier 1 feature coverage, `35` Tier 2 boundaries, `10` Tier 3 service interactions, `5` Tier 4 end-to-end scenarios).

---

## Historical Runs (Provenance Only)

* **2026-11-06 (Superseded):** Earlier observed-interaction ranker objective (`100` users, Control `Recall@20 0.3024`, Treatment `0.3191`, `val_auc 0.8556`). Superseded by point-in-time hard-negative training and Platt calibration.
* **2026-11-07 (Rejected):** `12` DCN epochs with `8` FAISS hard negatives without current calibration/balance (`val_auc 0.6757`, raw DCN `Recall@20 0.0090`). Safely blocked by the promotion gate (`status: "shadow"`).

No MovieLens 25M training run has been performed in this checkout.
