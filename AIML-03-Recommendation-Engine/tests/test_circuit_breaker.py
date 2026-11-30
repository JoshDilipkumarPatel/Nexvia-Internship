import threading
import time
import pytest

from recommender.service.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerError,
    CircuitBreakerOpenError,
    CircuitState,
)


def test_circuit_breaker_initial_state():
    cb = CircuitBreaker(failure_threshold=5, latency_threshold=0.030, reset_timeout=5.0)
    assert cb.state == CircuitState.CLOSED
    assert cb.is_closed is True
    assert cb.is_open is False
    assert cb.is_half_open is False
    assert cb.failure_count == 0
    assert cb.opened_at is None
    assert cb.allow_request() is True


def test_circuit_breaker_record_success_resets_failures():
    cb = CircuitBreaker(failure_threshold=5, latency_threshold=0.030, reset_timeout=5.0)
    cb.record_failure(ValueError("err 1"))
    cb.record_failure(ValueError("err 2"))
    assert cb.failure_count == 2
    assert cb.is_closed is True

    cb.record_success(0.010)
    assert cb.failure_count == 0
    assert cb.is_closed is True


def test_circuit_breaker_failure_threshold_trips_to_open():
    cb = CircuitBreaker(failure_threshold=5, latency_threshold=0.030, reset_timeout=5.0)
    for i in range(4):
        cb.record_failure(RuntimeError(f"err {i}"))
        assert cb.is_closed is True

    cb.record_failure(RuntimeError("err 5"))
    assert cb.state == CircuitState.OPEN
    assert cb.is_open is True
    assert cb.is_closed is False
    assert cb.opened_at is not None


def test_circuit_breaker_fast_fail_under_2ms():
    cb = CircuitBreaker(failure_threshold=3, latency_threshold=0.030, reset_timeout=5.0)
    cb.trip()
    assert cb.is_open is True

    start = time.perf_counter()
    allowed = cb.allow_request()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    assert allowed is False
    assert elapsed_ms < 2.0


def test_circuit_breaker_latency_threshold_trips():
    cb = CircuitBreaker(failure_threshold=5, latency_threshold=0.030, reset_timeout=5.0)
    cb.record_latency(0.025)
    assert cb.is_closed is True

    cb.record_latency(0.035)
    assert cb.is_open is True
    assert cb.opened_at is not None


def test_circuit_breaker_manual_trip_and_reset():
    cb = CircuitBreaker(failure_threshold=5, latency_threshold=0.030, reset_timeout=5.0)
    cb.record_failure()
    assert cb.failure_count == 1

    cb.trip()
    assert cb.is_open is True

    cb.reset()
    assert cb.is_closed is True
    assert cb.failure_count == 0
    assert cb.opened_at is None
    assert cb.allow_request() is True


def test_circuit_breaker_half_open_transition_and_recovery():
    # Short reset timeout for testing
    cb = CircuitBreaker(failure_threshold=2, latency_threshold=0.030, reset_timeout=0.03)
    cb.trip()
    assert cb.is_open is True
    assert cb.allow_request() is False

    # Wait until reset timeout is definitively reached
    opened = cb.opened_at or time.monotonic()
    while time.monotonic() - opened < cb.reset_timeout + 0.01:
        time.sleep(0.01)

    # After reset timeout, allow_request permits trial request and transitions to HALF_OPEN
    assert cb.allow_request() is True
    assert cb.state == CircuitState.HALF_OPEN
    assert cb.is_half_open is True

    # Trial request succeeds within latency threshold -> resets to CLOSED
    cb.record_success(0.010)
    assert cb.state == CircuitState.CLOSED
    assert cb.is_closed is True
    assert cb.failure_count == 0


def test_circuit_breaker_half_open_failure_re_trips():
    cb = CircuitBreaker(failure_threshold=2, latency_threshold=0.030, reset_timeout=0.03)
    cb.trip()
    opened = cb.opened_at or time.monotonic()
    while time.monotonic() - opened < cb.reset_timeout + 0.01:
        time.sleep(0.01)

    assert cb.allow_request() is True
    assert cb.is_half_open is True

    # Trial request fails -> immediately re-trips to OPEN
    cb.record_failure(RuntimeError("trial error"))
    assert cb.state == CircuitState.OPEN
    assert cb.is_open is True


def test_circuit_breaker_half_open_latency_re_trips():
    cb = CircuitBreaker(failure_threshold=2, latency_threshold=0.030, reset_timeout=0.03)
    cb.trip()
    opened = cb.opened_at or time.monotonic()
    while time.monotonic() - opened < cb.reset_timeout + 0.01:
        time.sleep(0.01)

    assert cb.allow_request() is True
    assert cb.is_half_open is True

    # Trial request exceeds latency -> re-trips to OPEN
    cb.record_success(0.050)
    assert cb.state == CircuitState.OPEN
    assert cb.is_open is True


def test_circuit_breaker_call_wrapper():
    cb = CircuitBreaker(failure_threshold=2, latency_threshold=0.030, reset_timeout=5.0)

    # 1. Normal execution
    def add(a, b):
        return a + b

    assert cb.call(add, 2, 3) == 5

    # 2. Open state with fallback
    cb.trip()
    assert cb.call(add, 2, 3, fallback=lambda: 99) == 99

    # 3. Open state without fallback raises CircuitBreakerOpenError
    with pytest.raises(CircuitBreakerOpenError):
        cb.call(add, 2, 3)


def test_circuit_breaker_thread_safety():
    cb = CircuitBreaker(failure_threshold=50, latency_threshold=0.030, reset_timeout=5.0)

    def worker():
        for _ in range(50):
            cb.allow_request()
            cb.record_failure()

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert cb.is_open is True
