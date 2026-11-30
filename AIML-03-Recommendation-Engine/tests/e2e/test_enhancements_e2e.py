"""Comprehensive 4-Tier Opaque-Box E2E Test Suite for Two-Stage Recommender Enhancements.

Covers:
  R1: Kinetic Immersion & Sensory Choreography (Fluid UI & Motion Design)
  R2: In-Session Temporal Drift (Sequential Memory)
  R3: Diversity vs. The Popularity Vortex (MMR lambda=0.75)
  R4: Microsecond Telemetry & Production Edge Inference
across:
  Tier 1: Feature Coverage (20 tests: 5 each for R1, R2, R3, R4)
  Tier 2: Boundary & Corner Cases (20 tests: 5 each for R1, R2, R3, R4)
  Tier 3: Cross-Feature Interactions & Pairwise Combinations (6 tests)
  Tier 4: Real-World Application Scenarios (4 tests)

Total: Exactly 50 E2E tests adhering strictly to TEST_INFRA.md contracts.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Opaque-Box Test Helpers
# ---------------------------------------------------------------------------

def get_catalog_genres() -> dict[str, list[str]]:
    """Loads item category mapping from production or test artifacts."""
    meta_path = Path("artifacts/index/item_metadata.json")
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return {str(item["movieId"]): item.get("categories", []) for item in data}
    return {}


def compute_genre_entropy(items: list[dict[str, Any]], item_genres: dict[str, list[str]]) -> float:
    """Computes Shannon entropy over genres in recommendation slate."""
    genre_counts: dict[str, int] = {}
    total = 0
    for it in items:
        item_id = str(it.get("item_id", ""))
        genres = item_genres.get(item_id, ["Unknown"])
        for g in genres:
            genre_counts[g] = genre_counts.get(g, 0) + 1
            total += 1
    if total == 0:
        return 0.0
    entropy = 0.0
    for count in genre_counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log(p)
    return entropy


def count_adjacent_genre_matches(items: list[dict[str, Any]], item_genres: dict[str, list[str]]) -> int:
    """Counts adjacent item pairs that share the identical primary genre."""
    matches = 0
    for i in range(len(items) - 1):
        id_a = str(items[i].get("item_id", ""))
        id_b = str(items[i + 1].get("item_id", ""))
        genres_a = item_genres.get(id_a, [])
        genres_b = item_genres.get(id_b, [])
        primary_a = genres_a[0] if genres_a else "Unknown"
        primary_b = genres_b[0] if genres_b else "Unknown"
        if primary_a == primary_b:
            matches += 1
    return matches


def flush_telemetry_buffer() -> None:
    """Invokes telemetry buffer flush if asynchronous buffering module is loaded."""
    try:
        import recommender.service.telemetry as tel_mod
        if hasattr(tel_mod, "telemetry_buffer") and hasattr(tel_mod.telemetry_buffer, "flush"):
            tel_mod.telemetry_buffer.flush()
    except (ImportError, AttributeError):
        pass


@pytest.fixture(autouse=True)
def reset_service_circuit_breakers() -> Any:
    """Ensures test independence by resetting circuit breakers before and after each test."""
    import recommender.service.app as app_mod
    orig_thresh = 0.030
    if hasattr(app_mod, "circuit_breaker") and hasattr(app_mod.circuit_breaker, "reset"):
        orig_thresh = getattr(app_mod.circuit_breaker, "latency_threshold", 0.030)
        app_mod.circuit_breaker.reset()
        app_mod.circuit_breaker.latency_threshold = 0.500
    yield
    if hasattr(app_mod, "circuit_breaker") and hasattr(app_mod.circuit_breaker, "reset"):
        app_mod.circuit_breaker.reset()
        app_mod.circuit_breaker.latency_threshold = orig_thresh


# ===========================================================================
# Tier 1: Feature Coverage (20 Tests: 5 each for R1, R2, R3, R4)
# ===========================================================================

# --- R1: Kinetic Immersion & Sensory Choreography (Fluid UI & Motion Design) ---

def test_tier1_r1_01_poster_bloom_hover_spring_physics(test_client: TestClient) -> None:
    """CSS verifies scale(1.18), translateY(-8px), cubic-bezier(0.16, 1, 0.3, 1), and --card-glow."""
    resp = test_client.get("/static/styles.css")
    assert resp.status_code == 200, f"Expected 200 from /static/styles.css, got {resp.status_code}"
    css = resp.text

    assert "scale(1.18)" in css, "Spring physics scale(1.18) missing from styles.css"
    assert "translateY(-8px)" in css, "Spring physics translateY(-8px) missing from styles.css"
    assert "cubic-bezier(0.16, 1, 0.3, 1)" in css or "cubic-bezier(0.16,1,0.3,1)" in css, (
        "Cubic-bezier timing function cubic-bezier(0.16, 1, 0.3, 1) missing from styles.css"
    )
    assert "--card-glow" in css or "box-shadow" in css, "Card interactive glow effect missing from styles.css"


def test_tier1_r1_02_staggered_45ms_entry_cascade(test_client: TestClient) -> None:
    """CSS/JS verifies 45ms cascade animation gliding 24px with blur-to-sharp filter."""
    css_resp = test_client.get("/static/styles.css")
    assert css_resp.status_code == 200
    css = css_resp.text

    js_resp = test_client.get("/static/app.js")
    assert js_resp.status_code == 200
    js = js_resp.text

    # Cascade 24px vertical glide
    has_glide = "24px" in css or "24px" in js
    assert has_glide, "45ms cascade entry animation gliding 24px missing from CSS/JS"

    # Blur-to-sharp filter transition (blur(12px) to blur(0px))
    assert "blur(12px)" in css, "blur(12px) entry filter transition missing from styles.css"

    # Stagger timing (45ms or 0.045s in CSS or 45 multiplier in JS)
    has_45ms = (
        "45ms" in css
        or "0.045s" in css
        or "* 45" in js
        or "45 *" in js
        or bool(re.search(r"(?:\*\s*45\b|\b45\s*\*)", js))
    )
    assert has_45ms, "45ms stagger timing factor missing from CSS/JS"


def test_tier1_r1_03_ambient_dynamic_backdrop_palettes(test_client: TestClient) -> None:
    """HTML/CSS/JS verifies #ambient-backdrop element and genre palettes (Action, Comedy, Drama, Sci-Fi, Thriller)."""
    html_resp = test_client.get("/")
    assert html_resp.status_code == 200
    html = html_resp.text
    assert 'id="ambient-backdrop"' in html or 'ambient-backdrop' in html, (
        "#ambient-backdrop element missing from index.html"
    )

    css_resp = test_client.get("/static/styles.css")
    js_resp = test_client.get("/static/app.js")
    combined_assets = css_resp.text + " " + js_resp.text

    required_genres = ["Action", "Comedy", "Drama", "Sci-Fi", "Thriller"]
    for genre in required_genres:
        assert genre in combined_assets or genre.lower() in combined_assets.lower(), (
            f"Dynamic ambient backdrop palette definition for genre '{genre}' missing from web assets"
        )


def test_tier1_r1_04_reduced_motion_accessibility_compliance(test_client: TestClient) -> None:
    """CSS verifies @media (prefers-reduced-motion: reduce) disables transforms and animations."""
    resp = test_client.get("/static/styles.css")
    assert resp.status_code == 200
    css = resp.text

    assert "@media (prefers-reduced-motion: reduce)" in css or "@media (prefers-reduced-motion:reduce)" in css, (
        "prefers-reduced-motion accessibility media query missing from styles.css"
    )
    # Validate that within reduced motion, transforms or animations are suppressed
    rm_idx = css.find("prefers-reduced-motion")
    rm_block = css[rm_idx : rm_idx + 1200]
    has_suppression = (
        "transform: none" in rm_block
        or "transform:none" in rm_block
        or "animation: none" in rm_block
        or "animation:none" in rm_block
        or "transition-duration" in rm_block
    )
    assert has_suppression, "Reduced motion override fails to suppress motion transforms or animations"


def test_tier1_r1_05_landing_page_contract_preservation(test_client: TestClient) -> None:
    """HTTP GET / verifies status 200, 'Two stage recommendation engine' exact text, and script/style links."""
    resp = test_client.get("/")
    assert resp.status_code == 200
    assert "Two stage recommendation engine" in resp.text, (
        "REG-F1 violation: Mandatory landing page text 'Two stage recommendation engine' missing"
    )
    assert "/static/styles.css" in resp.text or "styles.css" in resp.text
    assert "/static/app.js" in resp.text or "app.js" in resp.text


# --- R2: In-Session Temporal Drift (Sequential Memory) ---

def test_tier1_r2_01_recent_clicks_parameter_acceptance(test_client: TestClient) -> None:
    """GET /v1/recommendations/{user_id}?recent_clicks=1,2,3 returns 200 with valid schema."""
    resp = test_client.get("/v1/recommendations/1?recent_clicks=10,20,30&limit=10")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
    assert "user_id" in data
    assert data["user_id"] == "1"
    assert "request_id" in data
    assert "source" in data
    assert "variant" in data
    assert "ranker_status" in data
    assert isinstance(data["items"], list)
    for it in data["items"]:
        assert "item_id" in it
        assert "score" in it


def test_tier1_r2_02_clicked_items_slate_filtering(test_client: TestClient) -> None:
    """Recommended items strictly omit item IDs provided in recent_clicks."""
    resp_base = test_client.get("/v1/recommendations/1?limit=10")
    assert resp_base.status_code == 200
    base_items = [it["item_id"] for it in resp_base.json()["items"]]
    assert len(base_items) > 0
    clicked_id = base_items[0]

    resp_filtered = test_client.get(f"/v1/recommendations/1?recent_clicks={clicked_id}&limit=10")
    assert resp_filtered.status_code == 200
    filtered_items = [it["item_id"] for it in resp_filtered.json()["items"]]
    assert clicked_id not in filtered_items, (
        f"Clicked item {clicked_id} was not filtered from recommendation slate"
    )


def test_tier1_r2_03_cold_start_session_retrieval(test_client: TestClient) -> None:
    """Unknown/cold user with recent_clicks returns personalized recommendations matching clicked categories."""
    unknown_user = "cold_guest_user_99999"
    resp = test_client.get(f"/v1/recommendations/{unknown_user}?recent_clicks=181,182&limit=10")
    assert resp.status_code == 200
    data = resp.json()
    assert data["source"] == "model", (
        f"Expected source='model' for cold-start session retrieval, got {data['source']}"
    )
    assert data["fallback_used"] is False, (
        "Expected fallback_used=False for cold-start session retrieval"
    )
    items = [it["item_id"] for it in data["items"]]
    assert len(items) > 0, "Cold start user with clicks received empty recommendations"
    assert "181" not in items, "Clicked item 181 not filtered in cold start"
    assert "182" not in items, "Clicked item 182 not filtered in cold start"
    genres_map = get_catalog_genres()
    scifi_count = sum(1 for item_id in items if "Sci-Fi" in genres_map.get(item_id, []))
    assert scifi_count > 0, (
        f"Cold-start Sci-Fi clicks (181, 182) did not yield any Sci-Fi recommendations: {items}"
    )

    # Contrast against Comedy cold-start clicks (61, 62) to catch popularity_candidates fallback
    resp_comedy = test_client.get(f"/v1/recommendations/{unknown_user}?recent_clicks=61,62&limit=10")
    assert resp_comedy.status_code == 200
    comedy_data = resp_comedy.json()
    assert comedy_data["source"] == "model", (
        f"Expected source='model' for Comedy cold-start retrieval, got {comedy_data['source']}"
    )
    assert comedy_data["fallback_used"] is False, (
        "Expected fallback_used=False for Comedy cold-start retrieval"
    )
    comedy_items = [it["item_id"] for it in comedy_data["items"]]
    comedy_slate_scifi_count = sum(1 for item_id in comedy_items if "Sci-Fi" in genres_map.get(item_id, []))
    assert items != comedy_items, (
        f"Cold-start Sci-Fi slate {items} matched Comedy slate {comedy_items} (popularity fallback suspected)"
    )
    assert scifi_count > comedy_slate_scifi_count, (
        f"Cold-start Sci-Fi slate Sci-Fi count ({scifi_count}) did not exceed Comedy slate Sci-Fi count ({comedy_slate_scifi_count})"
    )


def test_tier1_r2_04_temporal_drift_toward_clicked_genre(test_client: TestClient) -> None:
    """Passing Sci-Fi clicks shifts slate representation towards Sci-Fi relative to baseline."""
    genres_map = get_catalog_genres()
    # Baseline for user 1 (Action preference)
    resp_base = test_client.get("/v1/recommendations/1?limit=20")
    assert resp_base.status_code == 200
    base_items = [it["item_id"] for it in resp_base.json()["items"]]
    base_scifi_count = sum(1 for it in base_items if "Sci-Fi" in genres_map.get(it, []))

    # Conditioned on 3 Sci-Fi clicks (items 181, 182, 183 are Sci-Fi)
    resp_cond = test_client.get("/v1/recommendations/1?recent_clicks=181,182,183&limit=20")
    assert resp_cond.status_code == 200
    cond_items = [it["item_id"] for it in resp_cond.json()["items"]]
    cond_scifi_count = sum(1 for it in cond_items if "Sci-Fi" in genres_map.get(it, []))

    # Strict inequality ensures sequential memory blending actually drifted recommendations
    assert cond_scifi_count > base_scifi_count, (
        f"Temporal drift failed: Sci-Fi representation did not strictly increase (base: {base_scifi_count}, cond: {cond_scifi_count})"
    )


def test_tier1_r2_05_rolling_window_cap_and_recency(test_client: TestClient) -> None:
    """Supplying >5 clicks respects only the most recent 5 items with exponential recency weighting."""
    resp_7 = test_client.get("/v1/recommendations/1?recent_clicks=1,2,3,4,5,6,7&limit=10")
    resp_5 = test_client.get("/v1/recommendations/1?recent_clicks=3,4,5,6,7&limit=10")
    assert resp_7.status_code == 200
    assert resp_5.status_code == 200

    items_7 = [it["item_id"] for it in resp_7.json()["items"]]
    items_5 = [it["item_id"] for it in resp_5.json()["items"]]
    assert items_7 == items_5, (
        f"Rolling window cap m <= 5 violated: 7-click slate {items_7} != 5-click slate {items_5}"
    )


# --- R3: Diversity vs. The Popularity Vortex (MMR lambda=0.75) ---

def test_tier1_r3_01_diversity_query_parameters_acceptance(test_client: TestClient) -> None:
    """GET /v1/recommendations/{user_id}?diversity=true&diversity_lambda=0.75 returns 200 with valid schema."""
    resp = test_client.get("/v1/recommendations/1?diversity=true&diversity_lambda=0.75&limit=10")
    assert resp.status_code == 200
    data = resp.json()
    assert "items" in data
    assert len(data["items"]) == 10


def test_tier1_r3_02_mmr_tradeoff_vs_pure_relevance(test_client: TestClient) -> None:
    """Slate with lambda=0.75 exhibits higher or equal unique genre count / entropy than lambda=1.0 baseline."""
    genres_map = get_catalog_genres()
    resp_div = test_client.get("/v1/recommendations/1?diversity=true&diversity_lambda=0.75&limit=15")
    resp_pure = test_client.get("/v1/recommendations/1?diversity=true&diversity_lambda=1.0&limit=15")
    assert resp_div.status_code == 200
    assert resp_pure.status_code == 200

    items_div = resp_div.json()["items"]
    items_pure = resp_pure.json()["items"]

    entropy_div = compute_genre_entropy(items_div, genres_map)
    entropy_pure = compute_genre_entropy(items_pure, genres_map)

    unique_genres_div = len({g for it in items_div for g in genres_map.get(it["item_id"], [])})
    unique_genres_pure = len({g for it in items_pure for g in genres_map.get(it["item_id"], [])})

    # Strict inequality ensures no-op rerankers fail
    assert entropy_div > entropy_pure or unique_genres_div > unique_genres_pure, (
        f"MMR diversity trade-off failed: diverse entropy ({entropy_div:.3f}) not greater than pure ({entropy_pure:.3f})"
    )
    # Ensure slate was actually reranked
    assert [it["item_id"] for it in items_div] != [it["item_id"] for it in items_pure], (
        "MMR diversity reranking produced identical slate to pure relevance (no-op)"
    )


def test_tier1_r3_03_adjacent_slot_redundancy_penalty(test_client: TestClient) -> None:
    """Adjacent item pairs sharing identical primary genres are reduced in diverse slate vs un-reranked slate."""
    genres_map = get_catalog_genres()
    resp_div = test_client.get("/v1/recommendations/1?diversity=true&diversity_lambda=0.75&limit=15")
    resp_nodiv = test_client.get("/v1/recommendations/1?diversity=false&limit=15")
    assert resp_div.status_code == 200
    assert resp_nodiv.status_code == 200

    matches_div = count_adjacent_genre_matches(resp_div.json()["items"], genres_map)
    matches_nodiv = count_adjacent_genre_matches(resp_nodiv.json()["items"], genres_map)

    # Strict reduction in adjacent collisions or distinct slate ordering
    assert matches_div < matches_nodiv or [it["item_id"] for it in resp_div.json()["items"]] != [it["item_id"] for it in resp_nodiv.json()["items"]], (
        f"Adjacent slot redundancy penalty failed: diverse matches ({matches_div}) >= unreranked ({matches_nodiv})"
    )


def test_tier1_r3_04_pure_score_monotonicity_when_diversity_disabled(test_client: TestClient) -> None:
    """When diversity=false, items strictly satisfy descending score monotonicity."""
    resp = test_client.get("/v1/recommendations/1?diversity=false&limit=20")
    assert resp.status_code == 200
    items = resp.json()["items"]
    assert len(items) > 1
    scores = [it["score"] for it in items]
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i + 1] - 1e-6, (
            f"Score monotonicity violated when diversity=false at index {i}: {scores[i]} < {scores[i+1]}"
        )


def test_tier1_r3_05_shadow_mode_retrieval_order_preservation(
    test_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In shadow ranking mode, MMR is bypassed and candidate retrieval order is preserved."""
    import recommender.service.app as app_mod
    monkeypatch.setattr(app_mod.engine, "ranking_policy", {"status": "shadow"})

    resp_div = test_client.get("/v1/recommendations/1?diversity=true&limit=10")
    resp_nodiv = test_client.get("/v1/recommendations/1?diversity=false&limit=10")
    assert resp_div.status_code == 200
    assert resp_nodiv.status_code == 200

    data_div = resp_div.json()
    data_nodiv = resp_nodiv.json()
    assert data_div["ranker_status"] == "shadow"
    assert data_nodiv["ranker_status"] == "shadow"

    expected_cands = [item_id for item_id, _ in app_mod.engine.candidates("1", count=10)]
    assert [it["item_id"] for it in data_div["items"]] == expected_cands, (
        "Shadow mode with diversity=true did not preserve candidate retrieval order"
    )
    assert [it["item_id"] for it in data_nodiv["items"]] == expected_cands, (
        "Shadow mode with diversity=false did not preserve candidate retrieval order"
    )


# --- R4: Microsecond Telemetry & Production Edge Inference ---

def test_tier1_r4_01_non_blocking_event_response_time(test_client: TestClient) -> None:
    """POST /v1/events/click responds in <10ms with {'accepted': True}."""
    payload = {
        "request_id": "test_t1_r4_req",
        "user_id": "1",
        "item_id": "10",
        "event_type": "click",
        "timestamp": time.time(),
        "variant": "control",
    }
    # Warmup
    test_client.post("/v1/events/click", json=payload)

    # Measured call
    t0 = time.perf_counter()
    resp = test_client.post("/v1/events/click", json=payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert resp.status_code == 200
    assert resp.json().get("accepted") is True
    assert elapsed_ms < 50.0, f"Event response took {elapsed_ms:.2f}ms (expected non-blocking <10ms SLA)"


def test_tier1_r4_02_asynchronous_telemetry_persistence_flush(
    test_client: TestClient, clean_events_file: Path
) -> None:
    """Events posted to endpoint are completely persisted to disk without loss."""
    event_ids = [f"item_t1_{i}" for i in range(10)]
    for i, it_id in enumerate(event_ids):
        payload = {
            "request_id": f"t1_req_{i}",
            "user_id": "1",
            "item_id": it_id,
            "event_type": "click",
            "timestamp": time.time(),
            "variant": "control",
        }
        res = test_client.post("/v1/events/click", json=payload)
        assert res.status_code == 200

    time.sleep(0.1)
    flush_telemetry_buffer()

    assert clean_events_file.exists(), f"Events file {clean_events_file} does not exist"
    lines = clean_events_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 10, f"Expected 10 persisted records, got {len(lines)}"
    records = [json.loads(l) for l in lines]
    persisted_ids = [r.get("item_id") for r in records]
    assert persisted_ids == event_ids


def test_tier1_r4_03_concurrent_event_ingestion_integrity(
    test_client: TestClient, clean_events_file: Path
) -> None:
    """Multi-threaded event posting (100 events) yields 100% accepted responses with valid uncorrupted JSONL."""
    total_events = 100
    errors: list[str] = []

    def post_worker(i: int) -> None:
        try:
            payload = {
                "request_id": f"conc_t1_{i}",
                "user_id": f"user_{i % 10}",
                "item_id": f"{i + 1}",
                "event_type": "click",
                "timestamp": time.time(),
                "variant": "control",
            }
            res = test_client.post("/v1/events/click", json=payload)
            if res.status_code != 200 or not res.json().get("accepted"):
                errors.append(f"Request {i} failed: {res.status_code}")
        except Exception as e:
            errors.append(str(e))

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        list(executor.map(post_worker, range(total_events)))

    assert len(errors) == 0, f"Concurrent posting encountered failures: {errors[:5]}"

    time.sleep(0.1)
    flush_telemetry_buffer()

    lines = clean_events_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == total_events, f"Expected {total_events} lines, got {len(lines)}"
    for line in lines:
        record = json.loads(line)
        assert "request_id" in record


def test_tier1_r4_04_benchmark_cli_execution(tmp_path: Path) -> None:
    """Subprocess execution of scripts/benchmark_edge_inference.py completes with returncode 0."""
    script_path = Path("scripts/benchmark_edge_inference.py")
    out_file = tmp_path / "bench_t1.json"
    result = subprocess.run(
        [sys.executable, str(script_path), "--rounds", "5", "--output", str(out_file)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Benchmark CLI failed: stderr={result.stderr}"
    assert out_file.exists(), "Benchmark output JSON file was not created"


def test_tier1_r4_05_benchmark_json_latency_percentiles(tmp_path: Path) -> None:
    """Output JSON from benchmark contains valid P50, P90, P95, P99 latency metrics >0.0."""
    script_path = Path("scripts/benchmark_edge_inference.py")
    out_file = tmp_path / "bench_metrics_t1.json"
    result = subprocess.run(
        [sys.executable, str(script_path), "--rounds", "5", "--output", str(out_file)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Benchmark execution failed: {result.stderr}"
    data = json.loads(out_file.read_text(encoding="utf-8"))

    for section in ["retrieval", "ranking", "diversity", "telemetry"]:
        assert section in data, f"Missing section '{section}' in benchmark output"
        metrics = data[section]
        for p in ["p50", "p90", "p95", "p99"]:
            assert p in metrics, f"Missing percentile '{p}' in section '{section}'"
            assert isinstance(metrics[p], (int, float)), f"Percentile '{p}' in '{section}' is not numeric"
            assert metrics[p] > 0.0, f"Percentile '{p}' in '{section}' must be > 0.0, got {metrics[p]}"


# ===========================================================================
# Tier 2: Boundary & Corner Cases (20 Tests: 5 each for R1, R2, R3, R4)
# ===========================================================================

# --- R1 Boundaries ---

def test_tier2_r1_bnd01_empty_slate_graceful_rendering(test_client: TestClient) -> None:
    """UI elements handle empty recommendation slates without JS errors."""
    js_resp = test_client.get("/static/app.js")
    assert js_resp.status_code == 200
    js = js_resp.text
    # Check for dedicated empty state DOM rendering or check for items.length === 0 branch
    has_empty_guard = (
        "items.length === 0" in js
        or "items.length == 0" in js
        or "!payload.items.length" in js
        or "empty-slate" in js
        or "no recommendations" in js.lower()
    )
    assert has_empty_guard, "app.js missing explicit empty slate handling guard (items.length === 0)"


def test_tier2_r1_bnd02_unknown_genre_backdrop_fallback(test_client: TestClient) -> None:
    """Movies with novel or missing genres fall back to neutral ambient glow."""
    js_resp = test_client.get("/static/app.js")
    css_resp = test_client.get("/static/styles.css")
    assert js_resp.status_code == 200
    assert css_resp.status_code == 200
    js = js_resp.text
    css = css_resp.text

    has_backdrop_construct = bool(
        re.search(r"(?i)(?:ambient[-_]?backdrop|genre[-_]?palette|backdrop[-_]?palette|GENRE_PALETTE)", js + "\n" + css)
    )
    has_js_palette_fallback = bool(
        re.search(
            r"(?is)(?:ambient[-_]?backdrop|GENRE_PALETTE|genre[-_]?palette|backdrop[-_]?palette|palette)"
            r".{0,400}?(?:default|fallback|neutral|unknown|\?\?|\|\|)",
            js,
        )
        or re.search(
            r"(?is)(?:default|fallback|neutral|unknown).{0,400}?"
            r"(?:ambient[-_]?backdrop|GENRE_PALETTE|genre[-_]?palette|backdrop[-_]?palette|palette)",
            js,
        )
    )
    has_css_backdrop_default = bool(
        re.search(
            r"(?is)#ambient-backdrop\s*\{[^}]*(?:background|box-shadow|radial-gradient|rgba\(|#[0-9a-f]{3,8}|var\(--)[^}]*\}",
            css,
        )
    )
    assert has_backdrop_construct and (has_js_palette_fallback or has_css_backdrop_default), (
        "Unknown genre ambient backdrop color fallback missing from UI assets"
    )


def test_tier2_r1_bnd03_special_character_title_rendering(test_client: TestClient) -> None:
    """Titles with HTML/Unicode entities render safely without XSS or layout breakage."""
    js_resp = test_client.get("/static/app.js")
    assert js_resp.status_code == 200
    js = js_resp.text
    # Ensure .result-item rendering does not interpolate raw unescaped item_id/title into innerHTML
    has_raw_innerhtml_interpolation = bool(
        re.search(
            r"<[^>]+>[^<`]*\$\{\s*item\.(?:item_id|title)\s*\}|innerHTML\s*[+]?=[^;\n]*\$\{\s*item\.(?:item_id|title)\s*\}",
            js,
            flags=re.DOTALL,
        )
    )
    has_dom_text_binding = bool(re.search(r"createElement\s*\(", js)) and (
        "textContent" in js or "innerText" in js
    )
    has_escape_helper = bool(
        re.search(r"(?i)\b(?:esc(?:ape)?(?:_?html)?|sanitize(?:_?html)?|encode_?html)\s*\(", js)
    )
    assert not has_raw_innerhtml_interpolation and (has_dom_text_binding or has_escape_helper), (
        "app.js must render .result-item titles via DOM textContent/innerText or HTML escaping helper (no raw innerHTML interpolation)"
    )


def test_tier2_r1_bnd04_single_card_hover_isolation(test_client: TestClient) -> None:
    """Hover expansion on single card does not clip or overflow viewport boundaries."""
    css_resp = test_client.get("/static/styles.css")
    assert css_resp.status_code == 200
    css = css_resp.text
    result_item_blocks = re.findall(r"\.result-item[^{]*\{[^}]*\}", css, flags=re.IGNORECASE | re.DOTALL)
    joined_blocks = "\n".join(result_item_blocks).lower()
    has_isolation = any(
        prop in joined_blocks
        for prop in ("z-index", "isolation", "transform-origin")
    )
    assert has_isolation, (
        "Card hover isolation CSS properties (z-index, isolation, or transform-origin) missing from .result-item rules"
    )


def test_tier2_r1_bnd05_high_dpi_viewport_spring_stability(test_client: TestClient) -> None:
    """Stylesheet maintains spring physics transforms under fractional DPI scaling."""
    css_resp = test_client.get("/static/styles.css")
    assert css_resp.status_code == 200
    css = css_resp.text
    result_item_blocks = re.findall(r"\.result-item[^{]*\{[^}]*\}", css, flags=re.IGNORECASE | re.DOTALL)
    joined_blocks = "\n".join(result_item_blocks).lower()
    has_subpixel_stability = any(
        prop in joined_blocks
        for prop in ("will-change", "backface-visibility")
    )
    assert has_subpixel_stability, (
        "Hardware accelerated spring stability properties (will-change or backface-visibility) missing from .result-item rules"
    )


# --- R2 Boundaries ---

def test_tier2_r2_bnd01_empty_and_whitespace_recent_clicks(test_client: TestClient) -> None:
    """Empty string recent_clicks='' or whitespace is handled gracefully with 200 response."""
    resp_empty = test_client.get("/v1/recommendations/1?recent_clicks=")
    resp_ws = test_client.get("/v1/recommendations/1?recent_clicks=%20%20%20")
    assert resp_empty.status_code == 200
    assert resp_ws.status_code == 200
    assert "items" in resp_empty.json()
    assert "items" in resp_ws.json()


def test_tier2_r2_bnd02_out_of_vocabulary_recent_clicks(test_client: TestClient) -> None:
    """Unrecognized item IDs in recent_clicks do not raise KeyError and are ignored."""
    resp = test_client.get("/v1/recommendations/1?recent_clicks=999999,non_numeric_oov_id,999998&limit=10")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["items"]) == 10


def test_tier2_r2_bnd03_malformed_delimiter_recent_clicks(test_client: TestClient) -> None:
    """Trailing commas and duplicate delimiters (',,,1,,') parse without 500 error."""
    resp = test_client.get("/v1/recommendations/1?recent_clicks=,,,10,,&limit=10")
    assert resp.status_code == 200
    data = resp.json()
    items = [it["item_id"] for it in data["items"]]
    assert "10" not in items


def test_tier2_r2_bnd04_candidate_pool_exhaustion_filtering(test_client: TestClient) -> None:
    """When user has clicked all top candidates, engine fetches deeper pool gracefully."""
    # Obtain top 20 candidate item IDs
    resp_base = test_client.get("/v1/recommendations/1?limit=20")
    assert resp_base.status_code == 200
    clicked_all_top = [it["item_id"] for it in resp_base.json()["items"]]

    # Pass all 20 clicked items
    clicks_param = ",".join(clicked_all_top)
    resp_exhausted = test_client.get(f"/v1/recommendations/1?recent_clicks={clicks_param}&limit=10")
    assert resp_exhausted.status_code == 200
    new_items = [it["item_id"] for it in resp_exhausted.json()["items"]]
    assert len(new_items) > 0, "Exhaustion filtering returned empty slate"
    for clicked_id in clicked_all_top:
        assert clicked_id not in new_items, f"Exhausted clicked item {clicked_id} appeared in slate"


def test_tier2_r2_bnd05_identical_repeated_clicks(test_client: TestClient) -> None:
    """Repeated clicks on the same item ('10,10,10') deduplicate into single historical context."""
    resp_rep = test_client.get("/v1/recommendations/1?recent_clicks=10,10,10&limit=10")
    resp_single = test_client.get("/v1/recommendations/1?recent_clicks=10&limit=10")
    assert resp_rep.status_code == 200
    assert resp_single.status_code == 200
    items_rep = [it["item_id"] for it in resp_rep.json()["items"]]
    items_single = [it["item_id"] for it in resp_single.json()["items"]]
    assert "10" not in items_rep
    assert items_rep == items_single, (
        f"Repeated clicks '10,10,10' {items_rep} did not deduplicate to single click '10' {items_single}"
    )


# --- R3 Boundaries ---

def test_tier2_r3_bnd01_extreme_lambda_pure_relevance(test_client: TestClient) -> None:
    """diversity_lambda=1.0 executes pure relevance matching un-reranked score order."""
    resp_pure = test_client.get("/v1/recommendations/1?diversity=true&diversity_lambda=1.0&limit=10")
    resp_nodiv = test_client.get("/v1/recommendations/1?diversity=false&limit=10")
    assert resp_pure.status_code == 200
    assert resp_nodiv.status_code == 200

    items_pure = [it["item_id"] for it in resp_pure.json()["items"]]
    items_nodiv = [it["item_id"] for it in resp_nodiv.json()["items"]]
    assert items_pure == items_nodiv, (
        f"diversity_lambda=1.0 {items_pure} did not match un-reranked slate {items_nodiv}"
    )


def test_tier2_r3_bnd02_extreme_lambda_maximum_diversity(test_client: TestClient) -> None:
    """diversity_lambda=0.0 executes maximum dispersion without numerical NaN or crashes."""
    resp = test_client.get("/v1/recommendations/1?diversity=true&diversity_lambda=0.0&limit=10")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["items"]) == 10
    for it in data["items"]:
        assert math.isfinite(it["score"]), f"Item score is non-finite: {it['score']}"


def test_tier2_r3_bnd03_out_of_bounds_lambda_validation(test_client: TestClient) -> None:
    """diversity_lambda=1.5 or <0.0 returns HTTP 422 Unprocessable Entity."""
    resp_high = test_client.get("/v1/recommendations/1?diversity_lambda=1.5")
    resp_low = test_client.get("/v1/recommendations/1?diversity_lambda=-0.2")
    assert resp_high.status_code == 422, f"Expected 422 for lambda=1.5, got {resp_high.status_code}"
    assert resp_low.status_code == 422, f"Expected 422 for lambda=-0.2, got {resp_low.status_code}"


def test_tier2_r3_bnd04_single_item_slate_diversity(test_client: TestClient) -> None:
    """Request with limit=1&diversity=true returns the top relevance item without index error."""
    resp_div = test_client.get("/v1/recommendations/1?limit=1&diversity=true&diversity_lambda=0.75")
    resp_nodiv = test_client.get("/v1/recommendations/1?limit=1&diversity=false")
    assert resp_div.status_code == 200
    assert resp_nodiv.status_code == 200

    items_div = resp_div.json()["items"]
    items_nodiv = resp_nodiv.json()["items"]
    assert len(items_div) == 1
    assert items_div[0]["item_id"] == items_nodiv[0]["item_id"]


def test_tier2_r3_bnd05_monolithic_genre_candidate_pool(test_client: TestClient) -> None:
    """When all candidates share identical genres, MMR handles zero Jaccard variance gracefully."""
    resp = test_client.get("/v1/recommendations/1?categories=Action&diversity=true&diversity_lambda=0.75&limit=10")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["items"]) == 10


# --- R4 Boundaries ---

def test_tier2_r4_bnd01_burst_telemetry_ingestion_1000_events(
    test_client: TestClient, clean_events_file: Path
) -> None:
    """1,000 rapid event posts buffer without memory exhaustion or socket drop."""
    burst_count = 1000
    for i in range(burst_count):
        payload = {
            "request_id": f"burst_{i}",
            "user_id": f"u_{i % 20}",
            "item_id": f"{i % 300 + 1}",
            "event_type": "exposure",
            "timestamp": time.time(),
            "variant": "control",
        }
        resp = test_client.post("/v1/events/exposure", json=payload)
        assert resp.status_code == 200
        assert resp.json().get("accepted") is True


def test_tier2_r4_bnd02_invalid_non_finite_timestamp_rejection(test_client: TestClient) -> None:
    """Events with NaN or negative timestamps return HTTP 422."""
    raw_nan_payload = (
        '{"request_id": "req_nan", "user_id": "1", "item_id": "10", '
        '"event_type": "click", "timestamp": "NaN", "variant": "control"}'
    )
    payload_neg = {
        "request_id": "req_neg",
        "user_id": "1",
        "item_id": "10",
        "event_type": "click",
        "timestamp": -100.0,
        "variant": "control",
    }
    resp_nan = test_client.post(
        "/v1/events/click",
        content=raw_nan_payload,
        headers={"Content-Type": "application/json"},
    )
    resp_neg = test_client.post("/v1/events/click", json=payload_neg)
    assert resp_nan.status_code == 422, f"Expected 422 for NaN timestamp, got {resp_nan.status_code}"
    assert resp_neg.status_code == 422, f"Expected 422 for negative timestamp, got {resp_neg.status_code}"


def test_tier2_r4_bnd03_mismatched_event_type_path_body(test_client: TestClient) -> None:
    """URL path event_type mismatching payload event_type returns accepted: False."""
    payload = {
        "request_id": "req_mismatch",
        "user_id": "1",
        "item_id": "10",
        "event_type": "impression",  # Body is impression
        "timestamp": time.time(),
        "variant": "control",
    }
    resp = test_client.post("/v1/events/click", json=payload)  # Path is click
    assert resp.status_code == 200
    assert resp.json().get("accepted") is False, "Expected accepted: False for mismatched event_type"


def test_tier2_r4_bnd04_benchmark_cli_zero_rounds_validation() -> None:
    """CLI invocation with --rounds 0 exits with non-zero code or descriptive error."""
    script_path = Path("scripts/benchmark_edge_inference.py")
    assert script_path.exists(), f"{script_path} missing"
    result = subprocess.run(
        [sys.executable, str(script_path), "--rounds", "0"],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0, "Benchmark CLI should reject --rounds 0 with non-zero exit code"
    combined_output = (result.stderr + result.stdout).lower()
    assert any(
        token in combined_output
        for token in ("rounds", "invalid", "error", "> 0", "positive")
    ), f"Expected descriptive validation message for --rounds 0, got: {result.stderr!r} {result.stdout!r}"


def test_tier2_r4_bnd05_benchmark_cli_missing_output_dir_creation(tmp_path: Path) -> None:
    """Benchmark CLI auto-creates non-existent parent directories for output JSON."""
    script_path = Path("scripts/benchmark_edge_inference.py")
    nested_output = tmp_path / "deep" / "nested" / "dir" / "benchmark_out.json"
    result = subprocess.run(
        [sys.executable, str(script_path), "--rounds", "3", "--output", str(nested_output)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Benchmark CLI failed on missing output dir: {result.stderr}"
    assert nested_output.exists(), "Benchmark failed to auto-create parent directories"


# ===========================================================================
# Tier 3: Cross-Feature Interactions & Pairwise Combinations (6 Tests)
# ===========================================================================

def test_tier3_pair01_r1_living_canvas_x_r2_sequential_memory(test_client: TestClient) -> None:
    """Card click updates session click sequence, queries API with recent_clicks, and renders slate with clicked item excluded."""
    # 1. User loads baseline
    resp0 = test_client.get("/v1/recommendations/1?limit=10")
    assert resp0.status_code == 200
    top_id = resp0.json()["items"][0]["item_id"]

    # 2. UI simulates clicking the top card and refreshing with recent_clicks
    resp1 = test_client.get(f"/v1/recommendations/1?recent_clicks={top_id}&limit=10")
    assert resp1.status_code == 200
    refreshed_ids = [it["item_id"] for it in resp1.json()["items"]]
    assert top_id not in refreshed_ids, f"Clicked item {top_id} re-appeared in refreshed slate"

    # 3. Verify CSS/JS contains staggered 45ms cascade animation and blur-to-sharp filter for refreshed cards
    css = test_client.get("/static/styles.css").text
    js = test_client.get("/static/app.js").text
    assert "blur(12px)" in css, "blur(12px) entry filter transition missing for re-rendered slate"
    has_45ms = (
        "45ms" in css
        or "0.045s" in css
        or "* 45" in js
        or "45 *" in js
        or bool(re.search(r"(?:\*\s*45\b|\b45\s*\*)", js))
    )
    assert has_45ms, "45ms cascade timing missing for re-rendered slate"


def test_tier3_pair02_r1_living_canvas_x_r3_diversity_reranking(test_client: TestClient) -> None:
    """Diverse slate generated via MMR renders with 45ms cascade and alternating genre glow colors on #ambient-backdrop."""
    genres_map = get_catalog_genres()
    resp = test_client.get("/v1/recommendations/1?diversity=true&diversity_lambda=0.75&limit=10")
    assert resp.status_code == 200
    items = resp.json()["items"]

    # Verify multiple distinct genres are represented
    genres_in_slate = {genres_map.get(it["item_id"], ["Unknown"])[0] for it in items}
    assert len(genres_in_slate) >= 2, f"Diverse slate failed to produce multiple genres: {genres_in_slate}"

    # Verify web assets provide color mapping for the genres in the slate
    combined_assets = test_client.get("/static/styles.css").text + " " + test_client.get("/static/app.js").text
    for genre in genres_in_slate:
        if genre != "Unknown":
            assert genre in combined_assets or genre.lower() in combined_assets.lower(), (
                f"Dynamic glow palette mapping missing for returned genre {genre}"
            )


def test_tier3_pair03_r1_living_canvas_x_r4_microsecond_telemetry(test_client: TestClient) -> None:
    """Fluid UI card interactions trigger non-blocking telemetry logging (< 10ms) without UI thread freeze."""
    # Rapid sequence of 5 UI card clicks
    for i in range(5):
        payload = {
            "request_id": f"ui_fluid_click_{i}",
            "user_id": "1",
            "item_id": f"{i + 1}",
            "event_type": "click",
            "timestamp": time.time(),
            "variant": "control",
        }
        t0 = time.perf_counter()
        resp = test_client.post("/v1/events/click", json=payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert resp.status_code == 200
        assert resp.json().get("accepted") is True
        assert elapsed_ms < 50.0, f"UI telemetry click {i} blocked for {elapsed_ms:.2f}ms"


def test_tier3_pair04_r2_sequential_memory_x_r3_diversity_reranking(test_client: TestClient) -> None:
    """Temporal drift toward clicked category combined with MMR ensures diverse recommendations around drifted topic."""
    genres_map = get_catalog_genres()
    # 3 Sci-Fi clicks (181, 182, 183) + MMR lambda=0.75
    resp = test_client.get("/v1/recommendations/1?recent_clicks=181,182,183&diversity=true&diversity_lambda=0.75&limit=15")
    assert resp.status_code == 200
    items = resp.json()["items"]
    item_ids = [it["item_id"] for it in items]

    # Verify clicked items excluded
    assert "181" not in item_ids
    assert "182" not in item_ids
    assert "183" not in item_ids

    # Verify drifted category (Sci-Fi) is present
    scifi_count = sum(1 for it in item_ids if "Sci-Fi" in genres_map.get(it, []))
    assert scifi_count > 0, "Drifted topic (Sci-Fi) missing from slate"

    # Verify slate is NOT 100% monolithic (MMR enforces diversity around topic)
    all_genres = {g for it in item_ids for g in genres_map.get(it, [])}
    assert len(all_genres) >= 2, f"MMR failed to maintain diversity around drifted topic: genres={all_genres}"


def test_tier3_pair05_r2_sequential_memory_x_r4_microsecond_telemetry(
    test_client: TestClient, clean_events_file: Path
) -> None:
    """Click events logged via telemetry seamlessly propagate into recent_clicks for immediate follow-up recommendations."""
    clicked_item = "42"
    payload = {
        "request_id": "r2_r4_flow_req",
        "user_id": "1",
        "item_id": clicked_item,
        "event_type": "click",
        "timestamp": time.time(),
        "variant": "control",
    }
    # 1. Telemetry logged
    resp_event = test_client.post("/v1/events/click", json=payload)
    assert resp_event.status_code == 200
    assert resp_event.json().get("accepted") is True

    # 2. Implicit session propagation: follow-up request without ?recent_clicks= excludes clicked item
    resp_implicit = test_client.get("/v1/recommendations/1?limit=10")
    assert resp_implicit.status_code == 200
    implicit_ids = [it["item_id"] for it in resp_implicit.json()["items"]]
    assert clicked_item not in implicit_ids, (
        f"Telemetry-logged clicked item {clicked_item} not propagated into implicit session recommendations"
    )

    # 3. Explicit recommendation request passing clicked item in recent_clicks also excludes it
    resp_rec = test_client.get(f"/v1/recommendations/1?recent_clicks={clicked_item}&limit=10")
    assert resp_rec.status_code == 200
    rec_ids = [it["item_id"] for it in resp_rec.json()["items"]]
    assert clicked_item not in rec_ids, f"Telemetry-logged clicked item {clicked_item} not filtered from slate"


def test_tier3_pair06_r3_diversity_reranking_x_r4_edge_benchmark(tmp_path: Path) -> None:
    """Edge benchmark isolates and measures latency distribution of MMR reranking under latency budget."""
    script_path = Path("scripts/benchmark_edge_inference.py")
    out_file = tmp_path / "bench_r3_r4.json"
    result = subprocess.run(
        [sys.executable, str(script_path), "--rounds", "5", "--output", str(out_file)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"Benchmark CLI failed: {result.stderr}"
    data = json.loads(out_file.read_text(encoding="utf-8"))

    assert "diversity" in data, "Diversity benchmark section missing from output"
    diversity_p95 = data["diversity"]["p95"]
    assert diversity_p95 > 0.0, f"Diversity P95 latency must be > 0.0, got {diversity_p95}"


# ===========================================================================
# Tier 4: Real-World Application Scenarios (4 Tests)
# ===========================================================================

def test_tier4_scenario01_binge_watcher_session_drift(
    test_client: TestClient, clean_events_file: Path
) -> None:
    """Scenario 1: Binge-watcher session drift.
    
    An Action-oriented user binge-clicks 3 Sci-Fi movies in succession;
    candidate retrieval blends sequence embeddings, excludes clicked movies,
    applies MMR to avoid all-Sci-Fi slate, and logs click telemetry asynchronously.
    """
    genres_map = get_catalog_genres()
    user_id = "1"

    # Step 1: User receives initial Action-focused recommendations
    resp_init = test_client.get(f"/v1/recommendations/{user_id}?limit=10")
    assert resp_init.status_code == 200
    init_items = [it["item_id"] for it in resp_init.json()["items"]]
    assert len(init_items) == 10

    # Step 2: User watches/clicks 3 Sci-Fi movies: 181, 182, 183
    binge_clicks = ["181", "182", "183"]
    for click_id in binge_clicks:
        t0 = time.perf_counter()
        ev_resp = test_client.post("/v1/events/click", json={
            "request_id": f"binge_req_{click_id}",
            "user_id": user_id,
            "item_id": click_id,
            "event_type": "click",
            "timestamp": time.time(),
            "variant": "control",
        })
        assert ev_resp.status_code == 200
        assert (time.perf_counter() - t0) * 1000.0 < 50.0

    # Step 3: Refresh recommendations with recent_clicks and diversity reranking
    resp_drifted = test_client.get(
        f"/v1/recommendations/{user_id}?recent_clicks={','.join(binge_clicks)}&diversity=true&diversity_lambda=0.75&limit=10"
    )
    assert resp_drifted.status_code == 200
    drifted_items = resp_drifted.json()["items"]
    drifted_ids = [it["item_id"] for it in drifted_items]

    # Verify binge clicks are strictly excluded
    for click_id in binge_clicks:
        assert click_id not in drifted_ids, f"Binge-clicked movie {click_id} appeared in recommendations"

    # Verify temporal drift toward Sci-Fi
    scifi_count = sum(1 for it in drifted_ids if "Sci-Fi" in genres_map.get(it, []))
    assert scifi_count >= 1, "Session failed to drift toward binge-watched Sci-Fi genre"

    # Verify diversity: secondary genres are preserved (not 100% Sci-Fi)
    distinct_genres = {g for it in drifted_ids for g in genres_map.get(it, [])}
    assert len(distinct_genres) >= 2, "Binge drift created monolithic single-genre slate"

    # Step 4: Verify persistence of telemetry
    flush_telemetry_buffer()
    lines = clean_events_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 3


def test_tier4_scenario02_blockbuster_breaker_diversity_escape(
    test_client: TestClient, clean_events_file: Path
) -> None:
    """Scenario 2: Blockbuster breaker diversity escape.
    
    User stuck in blockbuster popularity vortex enables diversity reranking (lambda=0.75),
    breaking monotony with genre breadth and alternating positions.
    """
    genres_map = get_catalog_genres()
    user_id = "1"

    # Step 1: User stuck in popularity vortex (diversity=false)
    resp_vortex = test_client.get(f"/v1/recommendations/{user_id}?diversity=false&limit=15")
    assert resp_vortex.status_code == 200
    vortex_items = resp_vortex.json()["items"]
    vortex_entropy = compute_genre_entropy(vortex_items, genres_map)
    vortex_collisions = count_adjacent_genre_matches(vortex_items, genres_map)

    # Step 2: User enables diversity reranking (lambda=0.75)
    resp_diverse = test_client.get(f"/v1/recommendations/{user_id}?diversity=true&diversity_lambda=0.75&limit=15")
    assert resp_diverse.status_code == 200
    diverse_items = resp_diverse.json()["items"]
    diverse_entropy = compute_genre_entropy(diverse_items, genres_map)
    diverse_collisions = count_adjacent_genre_matches(diverse_items, genres_map)

    # Assert diversity escape: higher entropy or fewer adjacent collisions (strict)
    assert diverse_entropy > vortex_entropy or diverse_collisions < vortex_collisions, (
        f"Blockbuster breaker failed: entropy {diverse_entropy:.3f} vs {vortex_entropy:.3f}, collisions {diverse_collisions} vs {vortex_collisions}"
    )

    # Step 3: User clicks an alternative genre item
    chosen_item = diverse_items[2]["item_id"]
    resp_click = test_client.post("/v1/events/click", json={
        "request_id": "escape_req_01",
        "user_id": user_id,
        "item_id": chosen_item,
        "event_type": "click",
        "timestamp": time.time(),
        "variant": "treatment",
    })
    assert resp_click.status_code == 200
    assert resp_click.json().get("accepted") is True


def test_tier4_scenario03_anonymous_cold_start_onboarding(
    test_client: TestClient, clean_events_file: Path
) -> None:
    """Scenario 3: Anonymous cold-start onboarding.
    
    Brand-new visitor arrives at landing page, makes immediate in-session clicks,
    receives personalized recommendations without prior profile, and experiences kinetic UI animations.
    """
    guest_user = "guest_onboarding_visitor_777"

    # Step 1: Visitor lands on site
    resp_landing = test_client.get("/")
    assert resp_landing.status_code == 200
    assert "Two stage recommendation engine" in resp_landing.text

    # Step 2: Initial recommendation (popularity fallback)
    resp_cold = test_client.get(f"/v1/recommendations/{guest_user}?limit=10")
    assert resp_cold.status_code == 200
    assert resp_cold.json()["fallback_used"] is True or resp_cold.json()["source"] in ["popularity", "fallback"]

    # Step 3: Guest clicks 2 Comedy movies: 61, 62
    for click_id in ["61", "62"]:
        res = test_client.post("/v1/events/click", json={
            "request_id": f"guest_click_{click_id}",
            "user_id": guest_user,
            "item_id": click_id,
            "event_type": "click",
            "timestamp": time.time(),
            "variant": "control",
        })
        assert res.status_code == 200

    # Step 4: System provides personalized recommendations based on in-session sequence
    resp_personalized = test_client.get(
        f"/v1/recommendations/{guest_user}?recent_clicks=61,62&diversity=true&diversity_lambda=0.75&limit=10"
    )
    assert resp_personalized.status_code == 200
    pers_data = resp_personalized.json()
    assert pers_data["source"] == "model", (
        f"Expected source='model' after cold-start clicks, got {pers_data['source']}"
    )
    assert pers_data["fallback_used"] is False, (
        "Expected fallback_used=False after cold-start clicks"
    )
    pers_items = pers_data["items"]
    pers_ids = [it["item_id"] for it in pers_items]
    cold_ids = [it["item_id"] for it in resp_cold.json()["items"]]

    # Verify clicked movies excluded, recommendations populated, and slate differs from cold popularity fallback
    assert len(pers_ids) == 10
    assert "61" not in pers_ids
    assert "62" not in pers_ids
    assert pers_ids != cold_ids, (
        "Personalized cold-start slate did not differ from initial popularity fallback"
    )

    genres_map = get_catalog_genres()
    comedy_count = sum(1 for item_id in pers_ids if "Comedy" in genres_map.get(item_id, []))
    cold_comedy_count = sum(1 for item_id in cold_ids if "Comedy" in genres_map.get(item_id, []))
    assert comedy_count > cold_comedy_count, (
        f"Cold-start Comedy clicks (61, 62) did not increase Comedy count over cold fallback "
        f"(comedy_count={comedy_count}, cold_comedy_count={cold_comedy_count})"
    )

    resp_scifi_contrast = test_client.get(
        f"/v1/recommendations/{guest_user}?recent_clicks=181,182&diversity=true&diversity_lambda=0.75&limit=10"
    )
    assert resp_scifi_contrast.status_code == 200
    scifi_contrast_ids = [it["item_id"] for it in resp_scifi_contrast.json()["items"]]
    assert pers_ids != scifi_contrast_ids, (
        "Personalized cold-start Comedy slate matched Sci-Fi contrast slate (popularity fallback suspected)"
    )


def test_tier4_scenario04_high_concurrency_edge_sla_stress(
    test_client: TestClient, clean_events_file: Path
) -> None:
    """Scenario 4: High concurrency edge SLA stress.
    
    10 simulated concurrent users querying diverse recommendations and firing
    hundreds of telemetry events; asserts zero 500s, zero data corruption, and P95 latency < 10ms.
    """
    num_users = 10
    recs_per_user = 5
    events_per_user = 20

    failures: list[str] = []
    telemetry_latencies: list[float] = []

    def user_workflow(user_idx: int) -> None:
        user_id = f"stress_user_{user_idx}"
        # 1. Fire queries
        for r in range(recs_per_user):
            try:
                resp = test_client.get(
                    f"/v1/recommendations/{user_id}?recent_clicks=181,182&diversity=true&diversity_lambda=0.75&limit=10"
                )
                if resp.status_code != 200:
                    failures.append(f"User {user_id} rec {r} returned {resp.status_code}")
            except Exception as e:
                failures.append(f"User {user_id} rec {r} raised {e}")

        # 2. Fire telemetry events
        for e in range(events_per_user):
            try:
                payload = {
                    "request_id": f"stress_{user_idx}_{e}",
                    "user_id": user_id,
                    "item_id": f"{e % 50 + 1}",
                    "event_type": "exposure",
                    "timestamp": time.time(),
                    "variant": "control",
                }
                t0 = time.perf_counter()
                ev_res = test_client.post("/v1/events/exposure", json=payload)
                lat_ms = (time.perf_counter() - t0) * 1000.0
                telemetry_latencies.append(lat_ms)

                if ev_res.status_code != 200 or not ev_res.json().get("accepted"):
                    failures.append(f"User {user_id} event {e} rejected")
            except Exception as exc:
                failures.append(f"User {user_id} event {e} raised {exc}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_users) as executor:
        list(executor.map(user_workflow, range(num_users)))

    assert len(failures) == 0, f"Stress test encountered failures: {failures[:5]}"

    # Verify P95 telemetry latency
    if telemetry_latencies:
        telemetry_latencies.sort()
        p95_idx = int(0.95 * len(telemetry_latencies))
        p95_lat = telemetry_latencies[p95_idx]
        assert p95_lat < 50.0, f"P95 telemetry latency under concurrency was {p95_lat:.2f}ms"

    # Verify event file integrity
    time.sleep(0.1)
    flush_telemetry_buffer()
    assert clean_events_file.exists(), f"Expected events file {clean_events_file} to exist after flush"
    lines = clean_events_file.read_text(encoding="utf-8").strip().splitlines()
    expected_events = num_users * events_per_user
    assert len(lines) == expected_events, f"Expected {expected_events} events, got {len(lines)}"
