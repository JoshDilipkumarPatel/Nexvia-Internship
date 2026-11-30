# API

## Interactive Web Demo & Static Assets

* `GET /`: Serves the interactive demo UI (`web/index.html`).
* `GET /static/*`: Serves static assets (`styles.css`, `app.js`, `favicon.svg`, `privacy.html`, `terms.html`) with directory traversal protection.
* **404 Handling**: Unknown `/v1/*` and `/healthz` paths return `404` JSON `{"detail": "Not found"}`; unknown web paths return `404` HTML (`web/404.html`).

## Health Check

`GET /healthz`

Returns service readiness (`ok`), active `model_version`, `faiss_loaded`, and current `ranker_status` (`"shadow"` or `"promoted"`).

## Recommendations

`GET /v1/recommendations/{user_id}?limit=20&variant=control&categories=Action,Comedy`

* `limit`: integer in `[1, 100]` (default `20`). Non-integer, blank, or out-of-range values return HTTP `422`.
* `variant`: optional QA override (`"control"` or `"treatment"`). Omit in client traffic: when `EXPERIMENT_ENABLED=true`, users are deterministically routed 50/50 via SHA-256 (`assign_variant`); when `EXPERIMENT_ENABLED=false` (default), traffic routes to `"control"`. Invalid query values safely fall back to deterministic assignment / `"control"`.
* `categories`: optional comma-separated genre preferences used by content-based cold-start or circuit-breaker fallback.
* **Caching & Resilience**: `RecommendationCacheMiddleware` intercepts valid `/v1/recommendations/{user_id}` requests for sub-2ms cache hits keyed by `model_version`, `variant`, `user_id`, `limit`, and `categories` (`CACHE_TTL_SECONDS=300` via Redis with in-memory TTL fallback). Non-cold-start inference is protected by a 3-state `CircuitBreaker` (`failure_threshold=5`, `latency_threshold=0.030s`, `reset_timeout=5.0s`).
* **Shadow deployment**: When `ranking_policy.json` has `status: "shadow"`, `ranker_status` is `"shadow"` and the deep ranker evaluates candidates silently without altering retrieval order. Only after passing the offline promotion gate (`status: "promoted"`) does the ranker reorder live traffic.
* **Response Contract (`RecommendationResponse`)**: Returns `request_id`, `user_id`, `variant`, `model_version`, `source` (`"model"`, `"popularity_fallback"`, `"content_fallback"`), `items` (`list[RecommendedItem]` with non-empty `item_id` and finite `score`), `fallback_used`, and `ranker_status`.

## Online A/B Telemetry Events

`POST /v1/events/exposure`, `POST /v1/events/impression`, and `POST /v1/events/click` accept single-item payloads:

```json
{"request_id":"...","user_id":"42","item_id":"17","variant":"control","event_type":"exposure"}
```

`POST /v1/events/exposure` and `POST /v1/events/impression` also accept batch ordered item lists:

```json
{"request_id":"...","user_id":"42","items":["17","24","55"],"variant":"treatment","event_type":"impression"}
```

The `event_type` in the body must match the endpoint path (`{"accepted": false, "reason": "path and body event_type differ"}` on mismatch), and `Event` validates non-blank `request_id`/`user_id` and finite non-negative `timestamp`. Events are persisted thread-safely as JSONL records to `events/online_events.jsonl` and evaluated via `python -m recommender.evaluation.online`.
