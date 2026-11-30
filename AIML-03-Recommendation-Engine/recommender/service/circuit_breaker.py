from __future__ import annotations

import logging
import threading
import time
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger(__name__)


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreakerError(Exception):
    """Base exception for circuit breaker errors."""


class CircuitBreakerOpenError(CircuitBreakerError):
    """Raised when an operation is rejected because the circuit breaker is OPEN."""


class CircuitBreakerTripError(CircuitBreakerError):
    """Raised when the circuit breaker trips due to high latency or consecutive errors."""


class CircuitBreaker:
    """3-state resilient circuit breaker with fast-fail, latency and error thresholding."""

    def __init__(
        self,
        failure_threshold: int = 5,
        latency_threshold: float = 0.030,
        reset_timeout: float = 5.0,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.latency_threshold = latency_threshold
        self.reset_timeout = reset_timeout

        self._state = CircuitState.CLOSED
        self._failure_count = 0
        self._opened_at: float | None = None
        self._trial_in_flight = False
        self._lock = threading.Lock()

    def _check_state(self) -> None:
        """Helper to transition from OPEN to HALF_OPEN when reset_timeout has elapsed."""
        if self._state == CircuitState.OPEN and self._opened_at is not None:
            if time.monotonic() - self._opened_at >= self.reset_timeout:
                logger.info("Circuit breaker reset timeout elapsed; transitioning to HALF_OPEN.")
                self._state = CircuitState.HALF_OPEN
                self._trial_in_flight = False

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._check_state()
            return self._state

    @property
    def failure_count(self) -> int:
        with self._lock:
            return self._failure_count

    @property
    def opened_at(self) -> float | None:
        with self._lock:
            return self._opened_at

    @property
    def is_closed(self) -> bool:
        return self.state == CircuitState.CLOSED

    @property
    def is_open(self) -> bool:
        return self.state == CircuitState.OPEN

    @property
    def is_half_open(self) -> bool:
        return self.state == CircuitState.HALF_OPEN

    def allow_request(self) -> bool:
        """Determines if a request is permitted to proceed downstream. Fast-fails in < 2ms when OPEN."""
        with self._lock:
            self._check_state()
            if self._state == CircuitState.CLOSED:
                return True
            if self._state == CircuitState.HALF_OPEN:
                if not self._trial_in_flight:
                    self._trial_in_flight = True
                    return True
                return False
            # CircuitState.OPEN
            return False

    def record_success(self, duration: float = 0.0) -> None:
        """Records a successful downstream execution."""
        with self._lock:
            self._check_state()
            if self._state == CircuitState.HALF_OPEN:
                if duration <= self.latency_threshold:
                    logger.info("Circuit breaker trial request succeeded (duration=%.4fs); resetting to CLOSED.", duration)
                    self._state = CircuitState.CLOSED
                    self._failure_count = 0
                    self._opened_at = None
                    self._trial_in_flight = False
                else:
                    logger.warning("Circuit breaker trial request exceeded latency (duration=%.4fs); returning to OPEN.", duration)
                    self._state = CircuitState.OPEN
                    self._opened_at = time.monotonic()
                    self._trial_in_flight = False
            elif self._state == CircuitState.CLOSED:
                self._failure_count = 0

    def record_failure(self, exc: Exception | None = None) -> None:
        """Records a downstream failure/exception."""
        with self._lock:
            self._check_state()
            if self._state == CircuitState.HALF_OPEN:
                logger.warning("Circuit breaker trial request failed (%s); returning to OPEN.", exc)
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                self._trial_in_flight = False
            elif self._state == CircuitState.CLOSED:
                self._failure_count += 1
                logger.warning("Circuit breaker recorded failure #%d: %s", self._failure_count, exc)
                if self._failure_count >= self.failure_threshold:
                    logger.error("Circuit breaker failure threshold reached (%d); tripping to OPEN.", self.failure_threshold)
                    self._state = CircuitState.OPEN
                    self._opened_at = time.monotonic()
                    self._trial_in_flight = False

    def record_latency(self, duration: float) -> None:
        """Records downstream latency, tripping to OPEN if exceeding latency_threshold."""
        with self._lock:
            if duration > self.latency_threshold:
                logger.warning(
                    "Circuit breaker latency threshold exceeded (%.4fs > %.4fs); tripping to OPEN.",
                    duration,
                    self.latency_threshold,
                )
                self._state = CircuitState.OPEN
                self._opened_at = time.monotonic()
                self._trial_in_flight = False

    def trip(self) -> None:
        """Manually forces the circuit breaker into OPEN state."""
        with self._lock:
            logger.warning("Circuit breaker manually tripped to OPEN.")
            self._state = CircuitState.OPEN
            self._opened_at = time.monotonic()
            self._trial_in_flight = False

    def reset(self) -> None:
        """Manually resets the circuit breaker to CLOSED state."""
        with self._lock:
            logger.info("Circuit breaker manually reset to CLOSED.")
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._trial_in_flight = False

    def call(self, func: Callable[..., Any], *args: Any, fallback: Any = None, **kwargs: Any) -> Any:
        """Wraps callable invocation with circuit breaker protection and fallback support."""
        if not self.allow_request():
            if fallback is not None:
                return fallback() if callable(fallback) else fallback
            raise CircuitBreakerOpenError("Circuit breaker is OPEN; request rejected.")

        start = time.perf_counter()
        try:
            result = func(*args, **kwargs)
            duration = time.perf_counter() - start
            if duration > self.latency_threshold:
                self.record_latency(duration)
                if fallback is not None:
                    return fallback() if callable(fallback) else fallback
            else:
                self.record_success(duration)
            return result
        except Exception as exc:
            self.record_failure(exc)
            if fallback is not None:
                return fallback() if callable(fallback) else fallback
            raise
