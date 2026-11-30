import json
import shutil
import time
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

import recommender.service.app as app_module
from recommender.service.app import app, cache, circuit_breaker, create_app, engine
from recommender.service.cache import RecommendationCache
from recommender.service.circuit_breaker import CircuitBreaker
from recommender.service.experiment import assign_variant
from recommender.service.recommender import TwoStageRecommender


def test_service_has_a_safe_cold_start_response():
    response = TestClient(app).get("/v1/recommendations/new-user-123?limit=3")
    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "popularity_fallback"
    assert len(payload["items"]) == 3
    assert payload["variant"] == "control"
    assert payload["fallback_used"] is True


def test_landing_page_is_served():
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "Two stage recommendation engine" in response.text


def test_cold_start_content_genre_fallback():
    # If category matches known items
    cache.clear()
    first_item = engine.item_ids[0] if engine.item_ids else "item1"
    first_cats = engine.item_categories.get(first_item, set())
    cat_query = list(first_cats)[0] if first_cats else "unknown_category"
    response = TestClient(app).get(f"/v1/recommendations/cold-user-cat?limit=5&categories={cat_query}")
    assert response.status_code == 200
    payload = response.json()
    assert payload["fallback_used"] is True
    if first_cats:
        assert payload["source"] == "content_fallback"
    else:
        assert payload["source"] == "popularity_fallback"


def test_api_circuit_breaker_fallback_on_error(monkeypatch):
    cache.clear()
    circuit_breaker.reset()
    client = TestClient(app)

    # Ensure user appears known so engine.candidates is called
    known_user = next(iter(engine.known_users)) if engine.known_users else "user_100"
    if known_user not in engine.known_users:
        engine.known_users.add(known_user)
        if engine.seen_items is not None:
            engine.seen_items[known_user] = {"seen_item_1"}

    def failing_candidates(*args, **kwargs):
        raise RuntimeError("Downstream candidate service failure")

    monkeypatch.setattr(engine, "candidates", failing_candidates)

    try:
        response = client.get(f"/v1/recommendations/{known_user}?limit=5")
        assert response.status_code == 200
        payload = response.json()
        assert payload["fallback_used"] is True
        assert payload["source"] in {"popularity_fallback", "content_fallback"}
        assert circuit_breaker.failure_count == 1
    finally:
        circuit_breaker.reset()


def test_api_circuit_breaker_fallback_on_latency(monkeypatch):
    cache.clear()
    circuit_breaker.reset()
    client = TestClient(app)

    known_user = next(iter(engine.known_users)) if engine.known_users else "user_100"
    if known_user not in engine.known_users:
        engine.known_users.add(known_user)
        if engine.seen_items is not None:
            engine.seen_items[known_user] = {"seen_item_1"}

    def slow_candidates(*args, **kwargs):
        time.sleep(0.035)  # exceeds 30ms latency threshold
        return [("item_1", 0.5)]

    monkeypatch.setattr(engine, "candidates", slow_candidates)

    try:
        response = client.get(f"/v1/recommendations/{known_user}?limit=5")
        assert response.status_code == 200
        payload = response.json()
        assert payload["fallback_used"] is True
        # Breaker should now be OPEN due to latency trip
        assert circuit_breaker.is_open is True

        # Immediate next call fast-fails through open circuit breaker
        start = time.perf_counter()
        fast_fail_res = client.get(f"/v1/recommendations/{known_user}?limit=5")
        duration_ms = (time.perf_counter() - start) * 1000.0
        assert fast_fail_res.status_code == 200
        assert fast_fail_res.json()["fallback_used"] is True
        assert duration_ms < 15.0  # Fast-failed without calling 35ms candidates
    finally:
        # Clean up circuit breaker
        circuit_breaker.reset()


def test_healthz_endpoint_schema():
    res = TestClient(app).get("/healthz")
    assert res.status_code == 200
    payload = res.json()
    assert payload["ok"] is True
    assert "model_version" in payload
    assert isinstance(payload["faiss_loaded"], bool)
    assert payload["ranker_status"] in {"shadow", "promoted"}


def test_experiment_enabled_routing_and_variant_override(monkeypatch):
    cache.clear()
    circuit_breaker.reset()
    monkeypatch.setattr(app_module, "settings", replace(app_module.settings, experiment_enabled=True))
    client = TestClient(app)

    for uid in ["exp_alpha", "exp_beta", "exp_gamma", "42"]:
        expected = assign_variant(uid)
        res = client.get(f"/v1/recommendations/{uid}?limit=3")
        assert res.status_code == 200
        assert res.json()["variant"] == expected

    # Manual override and invalid fallback
    res_ctrl = client.get("/v1/recommendations/exp_alpha?limit=3&variant=control")
    assert res_ctrl.status_code == 200 and res_ctrl.json()["variant"] == "control"

    res_trt = client.get("/v1/recommendations/exp_alpha?limit=3&variant=treatment")
    assert res_trt.status_code == 200 and res_trt.json()["variant"] == "treatment"

    res_bad = client.get("/v1/recommendations/exp_alpha?limit=3&variant=invalid_xyz")
    assert res_bad.status_code == 200 and res_bad.json()["variant"] == assign_variant("exp_alpha")


def test_limit_validation_boundaries_and_non_integer_bypasses_cache():
    cache.clear()
    circuit_breaker.reset()
    client = TestClient(app)

    # Warm cache at limit=20
    warm = client.get("/v1/recommendations/new-limit-user")
    assert warm.status_code == 200

    res_1 = client.get("/v1/recommendations/new-limit-user?limit=1")
    assert res_1.status_code == 200 and len(res_1.json()["items"]) == 1

    res_100 = client.get("/v1/recommendations/new-limit-user?limit=100")
    assert res_100.status_code == 200 and len(res_100.json()["items"]) == 100

    assert client.get("/v1/recommendations/new-limit-user?limit=0").status_code == 422
    assert client.get("/v1/recommendations/new-limit-user?limit=101").status_code == 422
    # Non-integer and blank limit must not hit default limit=20 cache entry
    assert client.get("/v1/recommendations/new-limit-user?limit=abc").status_code == 422
    assert client.get("/v1/recommendations/new-limit-user?limit=").status_code == 422
    # Extra path segments on a cached user must bypass cache and return 404
    assert client.get("/v1/recommendations/new-limit-user/extra").status_code == 404


def test_shadow_policy_preserves_retrieval_order_and_exposes_ranker_status(tmp_path: Path, monkeypatch):
    cache.clear()
    circuit_breaker.reset()
    shadow_artifacts = tmp_path / "shadow_artifacts"
    shutil.copytree("artifacts", shadow_artifacts)
    (shadow_artifacts / "ranker" / "ranking_policy.json").write_text(
        json.dumps({"status": "shadow", "reason": "API shadow unit test"}),
        encoding="utf-8",
    )
    shadow_engine = TwoStageRecommender(shadow_artifacts)
    monkeypatch.setattr(app_module, "engine", shadow_engine)
    client = TestClient(app)

    res = client.get("/v1/recommendations/1?variant=treatment&limit=5")
    assert res.status_code == 200
    payload = res.json()
    assert payload["ranker_status"] == "shadow"
    assert payload["source"] == "model"
    expected_ids = [item_id for item_id, _ in shadow_engine.candidates("1", count=5)]
    assert [item["item_id"] for item in payload["items"]] == expected_ids
    assert shadow_engine.last_shadow_predictions is not None


def test_event_endpoints_persistence_impression_batch_and_validation(tmp_path: Path, monkeypatch):
    event_file = tmp_path / "nested" / "online_events.jsonl"
    monkeypatch.setattr(app_module, "EVENT_FILE", event_file)
    client = TestClient(app)

    # Single-item exposure
    r_exp = client.post(
        "/v1/events/exposure",
        json={
            "request_id": "req-1",
            "user_id": "u1",
            "item_id": "10",
            "variant": "control",
            "event_type": "exposure",
        },
    )
    assert r_exp.status_code == 200 and r_exp.json() == {"accepted": True}

    # Batch impression
    r_imp = client.post(
        "/v1/events/impression",
        json={
            "request_id": "req-2",
            "user_id": "u2",
            "items": ["10", "20", "30"],
            "variant": "treatment",
            "event_type": "impression",
        },
    )
    assert r_imp.status_code == 200 and r_imp.json() == {"accepted": True}

    # Click
    r_clk = client.post(
        "/v1/events/click",
        json={
            "request_id": "req-2",
            "user_id": "u2",
            "item_id": "20",
            "variant": "treatment",
            "event_type": "click",
        },
    )
    assert r_clk.status_code == 200 and r_clk.json() == {"accepted": True}

    # Mismatch
    r_mis = client.post(
        "/v1/events/exposure",
        json={
            "request_id": "req-1",
            "user_id": "u1",
            "item_id": "10",
            "variant": "control",
            "event_type": "click",
        },
    )
    assert r_mis.status_code == 200
    assert r_mis.json()["accepted"] is False
    assert "differ" in r_mis.json()["reason"]

    # Missing required fields -> 422
    assert client.post("/v1/events/click", json={"request_id": "only"}).status_code == 422
    assert (
        client.post(
            "/v1/events/impression",
            json={"request_id": "r", "user_id": "u", "variant": "control", "event_type": "impression"},
        ).status_code
        == 422
    )

    lines = [json.loads(line) for line in event_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 3
    assert lines[0]["event_type"] == "exposure" and lines[0]["item_id"] == "10"
    assert lines[1]["event_type"] == "impression" and lines[1]["items"] == ["10", "20", "30"]
    assert lines[2]["event_type"] == "click" and lines[2]["item_id"] == "20"


def test_cache_make_key_model_version_isolation():
    k_v1 = RecommendationCache.make_key("u1", 20, variant="control", model_version="v1")
    k_v2 = RecommendationCache.make_key("u1", 20, variant="control", model_version="v2")
    assert k_v1 != k_v2
    assert RecommendationCache.make_key("u1", 20) == "rec:u1:20"


def test_standalone_testclient_cleans_up_portal_stack():
    import gc

    client = TestClient(app)
    assert client.get("/healthz").status_code == 200
    stack = client._persistent_stack
    assert len(stack._exit_callbacks) == 1
    del client
    gc.collect()
    assert len(stack._exit_callbacks) == 0


def test_blank_user_id_returns_422_and_preserves_valid_spaces_and_special_chars():
    cache.clear()
    circuit_breaker.reset()
    client = TestClient(app, raise_server_exceptions=False)

    blank_space = client.get("/v1/recommendations/%20")
    assert blank_space.status_code == 422
    assert blank_space.json()["detail"] == "user_id must not be blank"

    blank_tab = client.get("/v1/recommendations/%09")
    assert blank_tab.status_code == 422

    special_url = "/v1/recommendations/user%20name%2Bspecial%23tag%21?limit=3"
    res_first = client.get(special_url)
    assert res_first.status_code == 200
    assert res_first.json()["user_id"] == "user name+special#tag!"

    res_cached = client.get(special_url)
    assert res_cached.status_code == 200
    assert res_cached.json()["user_id"] == "user name+special#tag!"


def test_engine_swap_does_not_inherit_open_circuit_breaker(monkeypatch):
    circuit_breaker.reset()
    local_cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)
    monkeypatch.setattr(app_module, "cache", local_cache)

    engine_a = TwoStageRecommender(Path("artifacts"))
    engine_b = TwoStageRecommender(Path("artifacts"))
    assert engine_a.index is not None and engine_b.index is not None
    known_user = next(iter(engine_a.known_users))
    warm_cands = engine_b.candidates(known_user, 200)
    engine_b.rank(known_user, warm_cands, "control")
    engine_b.rank(known_user, warm_cands, "treatment")

    orig_candidates_a = engine_a.candidates
    calls_a = 0

    def slow_candidates_a(user_id: str, count: int):
        nonlocal calls_a
        calls_a += 1
        time.sleep(0.05)
        return orig_candidates_a(user_id, count)

    monkeypatch.setattr(engine_a, "candidates", slow_candidates_a)
    monkeypatch.setattr(app_module, "engine", engine_a)
    client = TestClient(app)

    try:
        # Trip engine_a's breaker to OPEN
        res_trip = client.get(f"/v1/recommendations/{known_user}?limit=5")
        assert res_trip.status_code == 200
        assert res_trip.json()["fallback_used"] is True
        assert calls_a == 1

        # Confirm engine_a is OPEN (fast-fails without calling candidates)
        res_open = client.get(f"/v1/recommendations/{known_user}?limit=5")
        assert res_open.status_code == 200
        assert res_open.json()["fallback_used"] is True
        assert calls_a == 1

        # Swap immediately (< 5.0s) to fresh engine_b -> must NOT inherit OPEN breaker state
        local_cache.clear()
        monkeypatch.setattr(app_module, "engine", engine_b)
        res_b = client.get(f"/v1/recommendations/{known_user}?limit=5")
        assert res_b.status_code == 200
        payload_b = res_b.json()
        assert payload_b["source"] == "model"
        assert payload_b["fallback_used"] is False
        assert circuit_breaker.is_closed is True
    finally:
        circuit_breaker.reset()


def test_create_app_isolates_circuit_breaker_cache_and_module_globals(tmp_path: Path):
    circuit_breaker.reset()
    eng1 = TwoStageRecommender(Path("artifacts"))
    eng2 = TwoStageRecommender(Path("artifacts"))
    known_user = next(iter(eng1.known_users))
    warm_cands = eng2.candidates(known_user, 200)
    eng2.rank(known_user, warm_cands, "control")

    cb1 = CircuitBreaker(failure_threshold=5, latency_threshold=0.030, reset_timeout=5.0)
    cb2 = CircuitBreaker(failure_threshold=5, latency_threshold=0.250, reset_timeout=5.0)
    cache1 = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)
    cache2 = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)

    app1 = create_app(
        engine=eng1,
        cache=cache1,
        circuit_breaker=cb1,
        event_file=tmp_path / "events1.jsonl",
    )
    app2 = create_app(
        engine=eng2,
        cache=cache2,
        circuit_breaker=cb2,
        event_file=tmp_path / "events2.jsonl",
    )

    orig_candidates_1 = eng1.candidates

    def slow_candidates_1(user_id: str, count: int):
        time.sleep(0.05)
        return orig_candidates_1(user_id, count)

    eng1.candidates = slow_candidates_1  # type: ignore[method-assign]

    c1 = TestClient(app1)
    c2 = TestClient(app2)

    # Trip app1 breaker
    r1 = c1.get(f"/v1/recommendations/{known_user}?limit=5")
    assert r1.status_code == 200 and r1.json()["fallback_used"] is True
    assert cb1.is_open is True

    # app2 and module globals remain unaffected
    assert cb2.is_closed is True
    assert circuit_breaker.is_closed is True
    r2 = c2.get(f"/v1/recommendations/{known_user}?limit=5")
    assert r2.status_code == 200
    assert r2.json()["source"] == "model"
    assert r2.json()["fallback_used"] is False
    assert len(cache2._memory) == 1
    assert len(cache1._memory) == 0


def test_open_breaker_serves_warm_cache_hit_via_middleware(tmp_path: Path):
    eng = TwoStageRecommender(Path("artifacts"))
    known_user = next(iter(eng.known_users))
    warm_cands = eng.candidates(known_user, 200)
    eng.rank(known_user, warm_cands, "control")
    local_cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)
    breaker = CircuitBreaker(failure_threshold=5, latency_threshold=0.250, reset_timeout=5.0)

    isolated_app = create_app(
        engine=eng,
        cache=local_cache,
        circuit_breaker=breaker,
        event_file=tmp_path / "events.jsonl",
    )
    client = TestClient(isolated_app)

    warm = client.get(f"/v1/recommendations/{known_user}?limit=5")
    assert warm.status_code == 200
    warm_payload = warm.json()
    assert warm_payload["source"] == "model"

    breaker.trip()
    assert breaker.is_open is True

    candidate_calls = 0

    def fail_if_called(*args, **kwargs):
        nonlocal candidate_calls
        candidate_calls += 1
        raise AssertionError("engine.candidates should not be called on middleware cache hit")

    eng.candidates = fail_if_called  # type: ignore[method-assign]

    cached_res = client.get(f"/v1/recommendations/{known_user}?limit=5")
    assert cached_res.status_code == 200
    assert cached_res.headers.get("content-type") == "application/json"
    assert int(cached_res.headers.get("content-length", "0")) == len(cached_res.content)
    assert cached_res.json() == warm_payload
    assert candidate_calls == 0


def test_circuit_breaker_half_open_recovery_and_retrip_via_api(tmp_path: Path):
    eng = TwoStageRecommender(Path("artifacts"))
    known_user = next(iter(eng.known_users))
    warm_cands = eng.candidates(known_user, 200)
    eng.rank(known_user, warm_cands, "control")
    local_cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)
    breaker = CircuitBreaker(failure_threshold=2, latency_threshold=0.030, reset_timeout=0.05)

    isolated_app = create_app(
        engine=eng,
        cache=local_cache,
        circuit_breaker=breaker,
        event_file=tmp_path / "events.jsonl",
    )
    client = TestClient(isolated_app)

    orig_candidates = eng.candidates
    slow_mode = True

    def controlled_candidates(user_id: str, count: int):
        if slow_mode:
            time.sleep(0.05)
        return orig_candidates(user_id, count)

    eng.candidates = controlled_candidates  # type: ignore[method-assign]

    # Trip CLOSED -> OPEN
    res_trip = client.get(f"/v1/recommendations/{known_user}?limit=5")
    assert res_trip.status_code == 200 and res_trip.json()["fallback_used"] is True
    assert breaker.is_open is True

    # Wait for OPEN -> HALF_OPEN, then probe slowly -> re-trips OPEN
    time.sleep(0.07)
    assert breaker.is_half_open is True
    res_retrip = client.get(f"/v1/recommendations/{known_user}?limit=5")
    assert res_retrip.status_code == 200 and res_retrip.json()["fallback_used"] is True
    assert breaker.is_open is True

    # Wait for OPEN -> HALF_OPEN, then probe fast -> recovers to CLOSED
    slow_mode = False
    time.sleep(0.07)
    assert breaker.is_half_open is True
    res_recover = client.get(f"/v1/recommendations/{known_user}?limit=5")
    assert res_recover.status_code == 200
    payload = res_recover.json()
    assert payload["source"] == "model"
    assert payload["fallback_used"] is False
    assert breaker.is_closed is True


def test_shadow_ranker_slow_or_failing_preserves_retrieval_and_does_not_trip_breaker(tmp_path: Path):
    shadow_artifacts = tmp_path / "shadow_artifacts"
    shutil.copytree("artifacts", shadow_artifacts)
    (shadow_artifacts / "ranker" / "ranking_policy.json").write_text(
        json.dumps({"status": "shadow", "reason": "shadow latency isolation test"}),
        encoding="utf-8",
    )
    shadow_engine = TwoStageRecommender(shadow_artifacts)
    known_user = next(iter(shadow_engine.known_users))
    expected_5 = [item_id for item_id, _ in shadow_engine.candidates(known_user, count=5)]
    expected_6 = [item_id for item_id, _ in shadow_engine.candidates(known_user, count=6)]

    local_cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)
    breaker = CircuitBreaker(failure_threshold=5, latency_threshold=0.030, reset_timeout=5.0)
    isolated_app = create_app(
        engine=shadow_engine,
        cache=local_cache,
        circuit_breaker=breaker,
        event_file=tmp_path / "events.jsonl",
    )
    client = TestClient(isolated_app)

    orig_ranker_fn = shadow_engine.ranker_fn
    assert orig_ranker_fn is not None

    def slow_shadow_fn(*args, **kwargs):
        time.sleep(0.05)  # Exceeds 30ms circuit breaker budget
        return orig_ranker_fn(*args, **kwargs)

    shadow_engine.ranker_fn = slow_shadow_fn
    res_slow = client.get(f"/v1/recommendations/{known_user}?variant=treatment&limit=5")
    assert res_slow.status_code == 200
    payload_slow = res_slow.json()
    assert payload_slow["source"] == "model"
    assert payload_slow["fallback_used"] is False
    assert payload_slow["ranker_status"] == "shadow"
    assert [item["item_id"] for item in payload_slow["items"]] == expected_5
    assert shadow_engine.last_shadow_predictions is not None
    assert breaker.is_closed is True

    def failing_shadow_fn(*args, **kwargs):
        raise RuntimeError("Shadow ranker failure")

    shadow_engine.ranker_fn = failing_shadow_fn
    res_fail = client.get(f"/v1/recommendations/{known_user}?variant=treatment&limit=6")
    assert res_fail.status_code == 200
    payload_fail = res_fail.json()
    assert payload_fail["source"] == "model"
    assert payload_fail["fallback_used"] is False
    assert payload_fail["ranker_status"] == "shadow"
    assert [item["item_id"] for item in payload_fail["items"]] == expected_6
    assert breaker.is_closed is True


def test_non_weakref_engine_breakers_are_bounded():
    import weakref

    class _SlotsEngine:
        __slots__ = ("tag",)

        def __init__(self, tag: int) -> None:
            self.tag = tag

    breakers: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
    fallback_breakers: dict = {}
    template = CircuitBreaker(failure_threshold=5, latency_threshold=0.030, reset_timeout=5.0)
    engines = [_SlotsEngine(i) for i in range(140)]

    for eng in engines:
        cb = app_module._get_or_create_engine_breaker(eng, template, breakers, fallback_breakers)
        assert cb.is_closed is True

    assert len(fallback_breakers) == 128
    assert id(engines[-1]) in fallback_breakers
    assert id(engines[0]) not in fallback_breakers



