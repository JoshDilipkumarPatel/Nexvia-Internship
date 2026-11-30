# Data Dictionary & Contracts

## 1. Raw Interaction & Catalog Inputs

* **MovieLens / Demo Ratings (`ratings.csv` / `data/raw/demo_ratings.csv`)**: `userId` (`str | int`), `movieId` (`str | int`), `rating` (`float` in `[0.5, 5.0]`), `timestamp` (`float >= 0`). Ratings `>= 4.0` define implicit positives (`recommender.data.implicit_positive`).
* **Movie Catalog (`movies.csv` / `data/raw/demo_movies.csv`)**: `movieId`, `title`, and pipe-delimited `genres` (e.g., `Action|Sci-Fi`).
* **Demo Dataset (`scripts/make_demo_data.py`)**: Deterministically generates `4,000` ratings across `100` users, `300` items, and `5` latent genre groups (`Action`, `Comedy`, `Drama`, `Sci-Fi`, `Thriller`, `seed=7`).

## 2. Chronological Splitting & Temporal Leakage Prevention

* **`recommender.data.chronological_split`**: Validates inputs via `validate_interactions()` and sorts interactions by event `timestamp` (`70%` train, `10%` validation, `20%` test). Boundary ties are shifted cleanly so `max(train.timestamp) < min(val.timestamp) <= max(val.timestamp) < min(test.timestamp)` (no future-data lookahead leakage).
* **`artifacts/retrieval/split_manifest.json`**: Persists exact boundary timestamps and row counts (`train_interactions=2800`, `validation_interactions=400`, `test_interactions=800` on demo data; `1705038200 < 1705758200 < 1705760000`).

## 3. Spark & Point-in-Time Feature Tables

* **Spark Feature Job (`spark/jobs/build_features.py`)**: Computes 70th/80th timestamp quantiles (`approxQuantile`) and derives aggregates strictly from `split = 'train'`:
  * `interactions`: Raw interaction rows partitioned by `split` (`train`, `validation`, `test`).
  * `user_features`: `userId`, `history_length`, `mean_rating`, `last_interaction_ts`.
  * `item_features`: `movieId`, `interaction_count`, `mean_rating`, `last_interaction_ts`, `categories`.
* **Point-in-Time Ranker Features (`recommender/ranking_features.py` & `feature_schema.json`)**:
  1. `user_history_log`: `log1p(prior_user_interactions)`
  2. `item_popularity_log`: `log1p(prior_item_interactions)`
  3. `item_recency_decay`: `exp(-age_seconds / 2592000)` (30-day half-life; cold default `10 * half_life`)
  4. `retrieval_similarity`: Live inner-product score from the Two-Tower + FAISS stage
* **`artifacts/ranker/feature_stats.json`**: Captures training-cutoff `user_counts`, `item_counts`, `item_last_timestamp`, and `reference_timestamp`. Enforces `max(item_last_timestamp) <= reference_timestamp <= train_end_timestamp`.

## 4. Strict Pydantic v2 Data & Prediction Contracts (`recommender/contracts.py`)

* `InteractionRecord`: Enforces non-empty IDs, finite `rating` in `[0.5, 5.0]`, and finite `timestamp >= 0`.
* `UserFeatureRecord` & `ItemFeatureRecord`: Typed schemas matching Spark batch feature outputs.
* `RankerFeatureVector`: Enforces 4 finite floats with `user_history_log >= 0`, `item_popularity_log >= 0`, and `item_recency_decay in [0, 1]`.
* `FeatureStatsContract`: Validates non-negative counts and rejects temporal leakage (`item_last_timestamp > reference_timestamp`).
* `RecommendedItem` & `RecommendationResponse`: Requires non-empty `request_id`/`user_id`/`item_id` and finite scores.
* `OfflinePredictionRow`, `RankingPolicyContract`, `DriftFeatureResult`, `DriftReportContract`, and `SettingsContract`: Enforce evaluation, promotion policy, PSI drift, and configuration invariants at load and runtime boundaries.
