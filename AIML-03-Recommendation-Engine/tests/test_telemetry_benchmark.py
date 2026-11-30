"""Unit and integration tests for Milestone 2 (R4):
AsyncTelemetryBuffer, FastAPI BackgroundTasks event ingestion, and Edge Inference Benchmark CLI.
"""
from __future__ import annotations

import concurrent.futures
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import recommender.service.app as app_module
from recommender.service.app import Event, _session_clicks, _session_clicks_lock, app, create_app
from recommender.service.cache import RecommendationCache
from recommender.service.telemetry import AsyncTelemetryBuffer, telemetry_buffer

# ============================================================================
# 1. AsyncTelemetryBuffer Unit & Concurrency Tests
# ============================================================================


def test_telemetry_buffer_validation_errors() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        AsyncTelemetryBuffer(batch_size=0)
    with pytest.raises(ValueError, match="max_buffer_size"):
        AsyncTelemetryBuffer(max_buffer_size=0)


def test_telemetry_buffer_enqueue_latency_and_chunked_fifo_flush(tmp_path: Path) -> None:
    buf = AsyncTelemetryBuffer(batch_size=32)
    target = tmp_path / "nested" / "events.jsonl"
    latencies_ms: list[float] = []

    for i in range(150):
        t0 = time.perf_counter_ns()
        buf.enqueue(target, {"seq": i, "event_type": "click"})
        latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)

    # Zero disk I/O during enqueue
    assert not target.exists()
    assert buf.pending_count(target) == 150

    sorted_lats = sorted(latencies_ms)
    p95_ms = sorted_lats[int(0.95 * len(sorted_lats))]
    assert p95_ms < 1.0, f"Expected sub-millisecond enqueue P95, got {p95_ms:.4f} ms"

    flushed = buf.flush(target)
    assert flushed == 150
    assert buf.pending_count(target) == 0
    assert buf.flush(target) == 0

    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 150
    assert [json.loads(line)["seq"] for line in lines] == list(range(150))
    assert buf.stats() == {"enqueued": 150, "flushed": 150, "dropped": 0, "pending": 0}


def test_telemetry_buffer_non_blocking_when_flush_lock_held(tmp_path: Path) -> None:
    buf = AsyncTelemetryBuffer()
    target = tmp_path / "events.jsonl"
    flush_entered = threading.Event()
    release_flush = threading.Event()

    def slow_flush() -> None:
        with buf._flush_lock:
            flush_entered.set()
            release_flush.wait(timeout=2.0)

    thread = threading.Thread(target=slow_flush)
    thread.start()
    assert flush_entered.wait(timeout=1.0)

    t0 = time.perf_counter()
    buf.enqueue(target, {"request_id": "non_blocking"})
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    release_flush.set()
    thread.join(timeout=2.0)

    assert elapsed_ms < 10.0, f"enqueue() blocked on _flush_lock for {elapsed_ms:.2f} ms"
    assert buf.flush(target) == 1


def test_telemetry_buffer_per_path_selective_flush_and_str_normalization(tmp_path: Path) -> None:
    buf = AsyncTelemetryBuffer()
    path_a = tmp_path / "a.jsonl"
    path_b = tmp_path / "b.jsonl"

    buf.enqueue(str(path_a), {"src": "a", "idx": 1})
    buf.enqueue(path_b, {"src": "b", "idx": 1})
    buf.enqueue(path_a, {"src": "a", "idx": 2})

    assert buf.pending_count() == 3
    assert buf.pending_count(path_a) == 2
    assert buf.pending_count(str(path_b)) == 1

    # Flush only path_a
    assert buf.flush(str(path_a)) == 2
    assert buf.pending_count(path_a) == 0
    assert buf.pending_count(path_b) == 1
    assert path_a.exists()
    assert not path_b.exists()

    # Flush all remaining queues (path_b)
    assert buf.flush(None) == 1
    assert buf.pending_count() == 0
    assert [json.loads(line)["src"] for line in path_a.read_text(encoding="utf-8").splitlines()] == ["a", "a"]
    assert [json.loads(line)["src"] for line in path_b.read_text(encoding="utf-8").splitlines()] == ["b"]


def test_telemetry_buffer_bounded_overflow_drops_oldest_and_clear(tmp_path: Path) -> None:
    buf = AsyncTelemetryBuffer(batch_size=10, max_buffer_size=5)
    target = tmp_path / "bounded.jsonl"

    for i in range(8):
        buf.enqueue(target, {"seq": i})

    assert buf.pending_count(target) == 5
    assert buf.stats()["dropped"] == 3

    assert buf.flush(target) == 5
    persisted = [json.loads(line)["seq"] for line in target.read_text(encoding="utf-8").splitlines()]
    assert persisted == [3, 4, 5, 6, 7]

    buf.enqueue(target, {"seq": 99})
    buf.clear()
    assert buf.stats() == {"enqueued": 0, "flushed": 0, "dropped": 0, "pending": 0}


def test_telemetry_buffer_write_record_and_concurrent_integrity(tmp_path: Path) -> None:
    buf = AsyncTelemetryBuffer(batch_size=16)
    direct_path = tmp_path / "direct.jsonl"
    buf.write_record(direct_path, {"ok": True})
    assert [json.loads(line)["ok"] for line in direct_path.read_text(encoding="utf-8").splitlines()] == [True]

    concurrent_path = tmp_path / "concurrent.jsonl"
    workers = 8
    per_worker = 100

    def producer(worker_id: int) -> None:
        for i in range(per_worker):
            buf.enqueue(concurrent_path, {"worker": worker_id, "seq": i})
            if i % 25 == 0:
                buf.flush(concurrent_path)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(producer, range(workers)))

    buf.flush(concurrent_path)
    lines = concurrent_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == workers * per_worker
    parsed = [json.loads(line) for line in lines]
    seen_pairs = {(row["worker"], row["seq"]) for row in parsed}
    assert len(seen_pairs) == workers * per_worker


# ============================================================================
# 2. FastAPI BackgroundTasks & Event Validation Tests
# ============================================================================


def test_event_rejects_boolean_and_non_finite_timestamps() -> None:
    with pytest.raises(ValueError, match="boolean"):
        Event(
            request_id="r1",
            user_id="u1",
            item_id="10",
            variant="control",
            event_type="click",
            timestamp=True,  # type: ignore[arg-type]
        )

    for bad_ts in (-1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            Event(
                request_id="r1",
                user_id="u1",
                item_id="10",
                variant="control",
                event_type="click",
                timestamp=bad_ts,
            )


def test_api_event_background_flush_isolation_and_bool_timestamp_422(tmp_path: Path) -> None:
    event_file_a = tmp_path / "app_a" / "events.jsonl"
    event_file_b = tmp_path / "app_b" / "events.jsonl"
    app_a = create_app(
        cache=RecommendationCache("redis://127.0.0.1:1/0", 300),
        event_file=event_file_a,
    )
    app_b = create_app(
        cache=RecommendationCache("redis://127.0.0.1:1/0", 300),
        event_file=event_file_b,
    )
    client_a = TestClient(app_a)
    client_b = TestClient(app_b)

    resp_a = client_a.post(
        "/v1/events/exposure",
        json={
            "request_id": "iso_a",
            "user_id": "u_a",
            "item_id": "10",
            "variant": "control",
            "event_type": "exposure",
        },
    )
    assert resp_a.status_code == 200 and resp_a.json() == {"accepted": True}

    resp_b = client_b.post(
        "/v1/events/click",
        json={
            "request_id": "iso_b",
            "user_id": "u_b",
            "item_id": "20",
            "variant": "treatment",
            "event_type": "click",
        },
    )
    assert resp_b.status_code == 200 and resp_b.json() == {"accepted": True}

    # Boolean timestamp rejected with 422
    resp_bool_true = client_a.post(
        "/v1/events/click",
        content=(
            '{"request_id": "bool_t", "user_id": "u_a", "item_id": "10", '
            '"variant": "control", "event_type": "click", "timestamp": true}'
        ),
        headers={"Content-Type": "application/json"},
    )
    resp_bool_false = client_a.post(
        "/v1/events/click",
        content=(
            '{"request_id": "bool_f", "user_id": "u_a", "item_id": "10", '
            '"variant": "control", "event_type": "click", "timestamp": false}'
        ),
        headers={"Content-Type": "application/json"},
    )
    assert resp_bool_true.status_code == 422
    assert resp_bool_false.status_code == 422

    # Mismatched path vs body event_type
    resp_mis = client_a.post(
        "/v1/events/click",
        json={
            "request_id": "mis_1",
            "user_id": "u_a",
            "item_id": "10",
            "variant": "control",
            "event_type": "impression",
        },
    )
    assert resp_mis.status_code == 200
    assert resp_mis.json() == {"accepted": False, "reason": "path and body event_type differ"}

    assert telemetry_buffer.pending_count(event_file_a) == 0
    assert telemetry_buffer.pending_count(event_file_b) == 0
    lines_a = [json.loads(line) for line in event_file_a.read_text(encoding="utf-8").splitlines()]
    lines_b = [json.loads(line) for line in event_file_b.read_text(encoding="utf-8").splitlines()]
    assert [row["request_id"] for row in lines_a] == ["iso_a"]
    assert [row["request_id"] for row in lines_b] == ["iso_b"]


def test_api_event_monkeypatch_preserves_session_clicks_and_cache_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patched_file = tmp_path / "patched" / "online_events.jsonl"
    isolated_cache = RecommendationCache("redis://127.0.0.1:1/0", 300)
    monkeypatch.setattr(app_module, "EVENT_FILE", patched_file)
    monkeypatch.setattr(app_module, "cache", isolated_cache)

    user_id = "m2_session_user"
    with _session_clicks_lock:
        _session_clicks.pop(user_id, None)

    try:
        client = TestClient(app)
        first = client.get(f"/v1/recommendations/{user_id}?limit=5")
        assert first.status_code == 200
        first_ids = [item["item_id"] for item in first.json()["items"]]
        clicked_item = first_ids[0]

        ev_resp = client.post(
            "/v1/events/click",
            json={
                "request_id": "sess_click_1",
                "user_id": user_id,
                "item_id": clicked_item,
                "variant": "control",
                "event_type": "click",
            },
        )
        assert ev_resp.status_code == 200 and ev_resp.json() == {"accepted": True}

        with _session_clicks_lock:
            assert clicked_item in _session_clicks.get(user_id, [])

        second = client.get(f"/v1/recommendations/{user_id}?limit=5")
        assert second.status_code == 200
        second_ids = [item["item_id"] for item in second.json()["items"]]
        assert clicked_item not in second_ids

        persisted = [json.loads(line) for line in patched_file.read_text(encoding="utf-8").splitlines()]
        assert len(persisted) == 1
        assert persisted[0]["request_id"] == "sess_click_1"
        assert isinstance(persisted[0]["timestamp"], float)
    finally:
        with _session_clicks_lock:
            _session_clicks.pop(user_id, None)


# ============================================================================
# 3. Edge Inference Benchmark CLI Tests
# ============================================================================


def test_benchmark_edge_inference_cli_json_schema_and_nested_dir(tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "bench" / "edge_bench.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_edge_inference.py",
            "--rounds",
            "3",
            "--telemetry-batch",
            "20",
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stderr: {result.stderr}"
    assert out_file.exists()

    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["rounds"] == 3
    for section in ("retrieval", "ranking", "diversity", "telemetry", "end_to_end"):
        assert section in report
        for metric in ("p50", "p90", "p95", "p99", "mean", "min", "max"):
            assert metric in report[section]
            assert isinstance(report[section][metric], (int, float))
            assert report[section][metric] > 0.0
    assert report["telemetry"]["p95_us"] > 0.0
    assert report["telemetry"]["throughput_events_per_sec"] > 0.0
    assert "sla" in report and isinstance(report["sla"]["passed"], bool)


def test_benchmark_edge_inference_trials_alias_and_invalid_args(tmp_path: Path) -> None:
    out_file = tmp_path / "trials_alias.json"
    ok_res = subprocess.run(
        [
            sys.executable,
            "scripts/benchmark_edge_inference.py",
            "--trials",
            "2",
            "--telemetry-batch",
            "10",
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
    )
    assert ok_res.returncode == 0, f"stderr: {ok_res.stderr}"
    assert json.loads(out_file.read_text(encoding="utf-8"))["rounds"] == 2

    for bad_args in (
        ["--rounds", "0"],
        ["--limit", "0"],
        ["--candidate-count", "0"],
        ["--diversity-lambda", "1.5"],
        ["--telemetry-batch", "0"],
    ):
        bad_res = subprocess.run(
            [sys.executable, "scripts/benchmark_edge_inference.py", *bad_args],
            capture_output=True,
            text=True,
        )
        assert bad_res.returncode != 0, f"Expected non-zero exit for args={bad_args}"
