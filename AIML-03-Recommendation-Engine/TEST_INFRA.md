# E2E Test Infra: Two-Stage Personalized Movie Recommendation Engine Enhancements

## Test Philosophy
- **Requirement-Driven & Opaque-Box**: Derived strictly from `ORIGINAL_REQUEST.md` and public architectural interfaces (`PROJECT.md`). Tests exercise public endpoints (`TestClient(app)`), web static assets (`web/index.html`, `web/styles.css`, `web/app.js`), and edge inference CLI scripts (`scripts/benchmark_edge_inference.py`), with zero coupling to internal private methods.
- **Methodology**: Systematic 4-tier design combining Category-Partition, Boundary Value Analysis (BVA), Pairwise Combinatorial Interaction Testing, and Real-World Workload Testing.
- **Zero Regression Principle**: Guaranteed preservation of all 250 pre-existing tests and exact landing page contract (`"Two stage recommendation engine"`).

---

## Feature Inventory
| # | Feature | Source (Requirement) | Tier 1 (Coverage) | Tier 2 (Boundary) | Tier 3 (Cross-Feature) | Tier 4 (Real-World) |
|---|---------|---------------------|:-----------------:|:-----------------:|:---------------------:|:-------------------:|
| 1 | **R1**: Kinetic Immersion & Living Canvas UI | ORIGINAL_REQUEST §R1 | 5 tests | 5 tests | Pairwise (R1xR2, R1xR3, R1xR4) | Visual & Motion Journey |
| 2 | **R2**: In-Session Sequential Memory | ORIGINAL_REQUEST §R2 | 5 tests | 5 tests | Pairwise (R1xR2, R2xR3, R2xR4) | Session Drift & Exploration |
| 3 | **R3**: Diversity vs. Popularity Vortex (MMR $\lambda=0.75$) | ORIGINAL_REQUEST §R3 | 5 tests | 5 tests | Pairwise (R1xR3, R2xR3, R3xR4) | Diversity Shift & Monotony Break |
| 4 | **R4**: Microsecond Telemetry & Edge Inference Benchmark | ORIGINAL_REQUEST §R4 | 5 tests | 5 tests | Pairwise (R1xR4, R2xR4, R3xR4) | High-Concurrency SLA Stress |

---

## Test Architecture
- **Location**: `tests/e2e/test_enhancements_e2e.py`
- **Test Runner**: Pytest (`.\.venv\Scripts\pytest.exe tests/e2e/test_enhancements_e2e.py -v`)
- **Execution Modes**:
  - Full enhancement suite: `pytest tests/e2e/test_enhancements_e2e.py`
  - Modular tier execution: `pytest tests/e2e/test_enhancements_e2e.py -k "tier1"` (or `tier2`, `tier3`, `tier4`)
  - Modular feature execution: `pytest tests/e2e/test_enhancements_e2e.py -k "r1"` (or `r2`, `r3`, `r4`)
- **Shared Fixtures** (from `tests/e2e/conftest.py`):
  - `test_client`: Isolated FastAPI `TestClient` instance with in-memory cache and temporary event logging.
  - `clean_events_file`: Monkeypatched clean JSONL event log file path in temporary directory.
  - `session_artifacts`: Session-scoped trained artifacts bundle (FAISS index, user/item towers, DCN ranker, metadata).
- **Public Interface Contracts**:
  - `GET /v1/recommendations/{user_id}`:
    - Query parameters: `limit: int = 10`, `recent_clicks: str | None = None`, `diversity: bool = True`, `diversity_lambda: float = 0.75`, `variant: str | None = None`.
    - Response schema: `RecommendationResponse` (`items: list[RecommendedItem]`, `source: str`, `variant: str`, `ranker_status: str`).
  - `POST /v1/events/{event_type}`:
    - Path parameter: `event_type` (`"exposure"`, `"impression"`, `"click"`).
    - Response schema: `{"accepted": bool}`. Non-blocking asynchronous buffering.
  - Static Web Assets:
    - `GET /`: Serves `web/index.html`. Contains `<p class="eyebrow">Two stage recommendation engine</p>` and `<div id="ambient-backdrop">`.
    - `GET /static/styles.css`: Contains `scale(1.18)`, `translateY(-8px)`, `cubic-bezier(0.16, 1, 0.3, 1)`, `--card-glow`, `45ms`, `blur(12px)` to `blur(0px)`, and `@media (prefers-reduced-motion: reduce)`.
    - `GET /static/app.js`: Renders `.result-item` with staggered cascade delays, click event logging, and dynamic backdrop palette shifts.
  - CLI Benchmark:
    - `scripts/benchmark_edge_inference.py`: Accepts `--rounds`, `--output`. Emits JSON summary with P50/P90/P95/P99 latency percentiles for retrieval, ranking, diversity, and telemetry.

---

## Detailed Test Matrix (50 Test Cases)

### Tier 1: Feature Coverage (20 Tests)
- **R1 Kinetic UI**:
  - `test_tier1_r1_01_poster_bloom_hover_spring_physics`: CSS verifies `scale(1.18)`, `translateY(-8px)`, `cubic-bezier(0.16, 1, 0.3, 1)`, and `--card-glow`.
  - `test_tier1_r1_02_staggered_45ms_entry_cascade`: CSS/JS verifies 45ms cascade animation gliding 24px with `blur(12px)` to `blur(0px)` transition.
  - `test_tier1_r1_03_ambient_dynamic_backdrop_palettes`: HTML/CSS/JS verifies `#ambient-backdrop` and genre color palettes (Action, Comedy, Drama, Sci-Fi, Thriller).
  - `test_tier1_r1_04_reduced_motion_accessibility_compliance`: CSS verifies `@media (prefers-reduced-motion: reduce)` disables transforms and animations.
  - `test_tier1_r1_05_landing_page_contract_preservation`: HTTP GET `/` verifies status 200, `"Two stage recommendation engine"` exact text, and script/style links.
- **R2 Sequential Memory**:
  - `test_tier1_r2_01_recent_clicks_parameter_acceptance`: `GET /v1/recommendations/{user_id}?recent_clicks=1,2,3` returns 200 with valid schema.
  - `test_tier1_r2_02_clicked_items_slate_filtering`: Recommended items strictly omit item IDs provided in `recent_clicks`.
  - `test_tier1_r2_03_cold_start_session_retrieval`: Unknown/cold user with `recent_clicks` returns personalized recommendations matching clicked categories.
  - `test_tier1_r2_04_temporal_drift_toward_clicked_genre`: Passing Sci-Fi clicks shifts slate representation towards Sci-Fi relative to baseline.
  - `test_tier1_r2_05_rolling_window_cap_and_recency`: Supplying $>5$ clicks respects only the most recent 5 items with exponential recency weighting.
- **R3 Diversity Reranking**:
  - `test_tier1_r3_01_diversity_query_parameters_acceptance`: `GET /v1/recommendations/{user_id}?diversity=true&diversity_lambda=0.75` returns 200 with valid schema.
  - `test_tier1_r3_02_mmr_tradeoff_vs_pure_relevance`: Slate with $\lambda=0.75$ exhibits higher or equal unique genre count / entropy than $\lambda=1.0$ baseline.
  - `test_tier1_r3_03_adjacent_slot_redundancy_penalty`: Adjacent item pairs sharing identical primary genres are reduced in diverse slate vs un-reranked slate.
  - `test_tier1_r3_04_pure_score_monotonicity_when_diversity_disabled`: When `diversity=false`, items strictly satisfy descending score monotonicity.
  - `test_tier1_r3_05_shadow_mode_retrieval_order_preservation`: In shadow ranking mode, MMR is bypassed and candidate retrieval order is preserved.
- **R4 Microsecond Telemetry & Edge Inference**:
  - `test_tier1_r4_01_non_blocking_event_response_time`: `POST /v1/events/click` responds in $<10$ms with `{"accepted": True}`.
  - `test_tier1_r4_02_asynchronous_telemetry_persistence_flush`: Events posted to endpoint are completely persisted to disk without loss.
  - `test_tier1_r4_03_concurrent_event_ingestion_integrity`: Multi-threaded event posting (100 events) yields 100% accepted responses with valid uncorrupted JSONL.
  - `test_tier1_r4_04_benchmark_cli_execution`: Subprocess execution of `scripts/benchmark_edge_inference.py` completes with returncode 0.
  - `test_tier1_r4_05_benchmark_json_latency_percentiles`: Output JSON from benchmark contains valid P50, P90, P95, P99 latency metrics $>0.0$.

### Tier 2: Boundary & Corner Cases (20 Tests)
- **R1 Boundaries**:
  - `test_tier2_r1_bnd01_empty_slate_graceful_rendering`: UI elements handle empty recommendation slates without JS errors.
  - `test_tier2_r1_bnd02_unknown_genre_backdrop_fallback`: Movies with novel or missing genres fall back to neutral ambient glow.
  - `test_tier2_r1_bnd03_special_character_title_rendering`: Titles with HTML/Unicode entities render safely without XSS or layout breakage.
  - `test_tier2_r1_bnd04_single_card_hover_isolation`: Hover expansion on single card does not clip or overflow viewport boundaries.
  - `test_tier2_r1_bnd05_high_dpi_viewport_spring_stability`: Stylesheet maintains spring physics transforms under fractional DPI scaling.
- **R2 Boundaries**:
  - `test_tier2_r2_bnd01_empty_and_whitespace_recent_clicks`: Empty string `recent_clicks=""` or whitespace is handled gracefully with 200 response.
  - `test_tier2_r2_bnd02_out_of_vocabulary_recent_clicks`: Unrecognized item IDs in `recent_clicks` do not raise `KeyError` and are ignored.
  - `test_tier2_r2_bnd03_malformed_delimiter_recent_clicks`: Trailing commas and duplicate delimiters (`",,,1,,"`) parse without 500 error.
  - `test_tier2_r2_bnd04_candidate_pool_exhaustion_filtering`: When user has clicked all top candidates, engine fetches deeper pool gracefully.
  - `test_tier2_r2_bnd05_identical_repeated_clicks`: Repeated clicks on the same item (`"10,10,10"`) deduplicate into single historical context.
- **R3 Boundaries**:
  - `test_tier2_r3_bnd01_extreme_lambda_pure_relevance`: `diversity_lambda=1.0` executes pure relevance matching un-reranked score order.
  - `test_tier2_r3_bnd02_extreme_lambda_maximum_diversity`: `diversity_lambda=0.0` executes maximum dispersion without numerical NaN or crashes.
  - `test_tier2_r3_bnd03_out_of_bounds_lambda_validation`: `diversity_lambda=1.5` or `<0.0` returns HTTP 422 Unprocessable Entity.
  - `test_tier2_r3_bnd04_single_item_slate_diversity`: Request with `limit=1&diversity=true` returns the top relevance item without index error.
  - `test_tier2_r3_bnd05_monolithic_genre_candidate_pool`: When all candidates share identical genres, MMR handles zero Jaccard variance gracefully.
- **R4 Boundaries**:
  - `test_tier2_r4_bnd01_burst_telemetry_ingestion_1000_events`: 1,000 rapid event posts buffer without memory exhaustion or socket drop.
  - `test_tier2_r4_bnd02_invalid_non_finite_timestamp_rejection`: Events with `NaN` or negative timestamps return HTTP 422.
  - `test_tier2_r4_bnd03_mismatched_event_type_path_body`: URL path `event_type` mismatching payload `event_type` returns `accepted: False`.
  - `test_tier2_r4_bnd04_benchmark_cli_zero_rounds_validation`: CLI invocation with `--rounds 0` exits with non-zero code or descriptive error.
  - `test_tier2_r4_bnd05_benchmark_cli_missing_output_dir_creation`: Benchmark CLI auto-creates non-existent parent directories for output JSON.

### Tier 3: Cross-Feature Interactions & Pairwise Combinations (6 Tests)
- `test_tier3_pair01_r1_living_canvas_x_r2_sequential_memory`: Card click updates session click sequence, queries API with `recent_clicks`, and renders newly cascaded slate with clicked movie excluded.
- `test_tier3_pair02_r1_living_canvas_x_r3_diversity_reranking`: Diverse slate generated via MMR renders with 45ms cascade and alternating genre glow colors on `#ambient-backdrop`.
- `test_tier3_pair03_r1_living_canvas_x_r4_microsecond_telemetry`: Fluid UI card interactions trigger non-blocking telemetry logging (< 10ms) without UI thread freeze.
- `test_tier3_pair04_r2_sequential_memory_x_r3_diversity_reranking`: Temporal drift toward clicked category combined with MMR ensures diverse recommendations around the drifted topic.
- `test_tier3_pair05_r2_sequential_memory_x_r4_microsecond_telemetry`: Click events logged via telemetry seamlessly propagate into `recent_clicks` for immediate follow-up recommendations.
- `test_tier3_pair06_r3_diversity_reranking_x_r4_edge_benchmark`: Edge benchmark isolates and measures latency distribution of MMR reranking under latency budget.

### Tier 4: Real-World Application Scenarios (4 Tests)
- `test_tier4_scenario01_binge_watcher_session_drift`: Multi-step user journey where an Action-oriented user explores 3 Sci-Fi movies; candidate retrieval blends sequence embeddings, excludes clicked movies, applies MMR, and logs telemetry.
- `test_tier4_scenario02_blockbuster_breaker_diversity_escape`: User stuck in blockbuster popularity vortex enables diversity reranking ($\lambda=0.75$), breaking monotony with genre breadth and alternating positions.
- `test_tier4_scenario03_anonymous_cold_start_onboarding`: Brand-new visitor arrives at landing page, makes immediate in-session clicks, receives personalized recommendations without prior profile, and experiences kinetic UI animations.
- `test_tier4_scenario04_high_concurrency_edge_sla_stress`: 10 simulated concurrent users querying diverse recommendations and firing hundreds of telemetry events; asserts zero 500s, zero data corruption, and P95 latency $<10$ms.

---

## Coverage Thresholds
- **Tier 1 (Feature Coverage)**: 20 tests ($\ge 5$ per feature across all 4 requirements).
- **Tier 2 (Boundary & Corner Cases)**: 20 tests ($\ge 5$ per feature across all 4 requirements).
- **Tier 3 (Cross-Feature Combinations)**: 6 tests (pairwise combinatorial coverage $C(4, 2)$).
- **Tier 4 (Real-World Application Scenarios)**: 4 comprehensive multi-stage end-to-end workflows.
- **Total Enhancement E2E Tests**: **50 tests**.
- **Total Suite Preservation**: All 250 baseline tests pass without regression (Grand Total: 300 tests).
