from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Sequence

logger = logging.getLogger(__name__)


class RecommendationCache:
    """Redis recommendation cache with transparent in-memory TTL fallback and fault tolerance."""

    def __init__(self, redis_url: str, ttl_seconds: int = 600) -> None:
        self.ttl_seconds = ttl_seconds
        self._memory: dict[str, tuple[float, dict[str, Any], bytes]] = {}
        self._lock = threading.Lock()
        self._client = None
        try:
            import redis

            self._client = redis.Redis.from_url(redis_url, decode_responses=True, socket_connect_timeout=0.2)
            self._client.ping()
        except Exception as exc:
            logger.warning("Redis initial connection failed (%s); operating in transparent in-memory TTL mode.", exc)
            self._client = None

    @staticmethod
    def make_key(
        user_id: str,
        top_k: int,
        categories: str | None = None,
        variant: str | None = None,
        model_version: str | None = None,
        recent_clicks: str | Sequence[str] | None = None,
        diversity: bool | None = None,
        diversity_lambda: float | None = None,
    ) -> str:
        """Constructs standardized recommendation cache key."""
        parts = ["rec", str(user_id), str(top_k)]
        if model_version:
            parts.append(str(model_version))
        if variant:
            parts.append(str(variant))
        if categories:
            parts.append(str(categories))
        if recent_clicks:
            if isinstance(recent_clicks, str):
                cleaned = ",".join(c.strip() for c in recent_clicks.split(",") if c.strip())
            else:
                cleaned = ",".join(str(c).strip() for c in recent_clicks if str(c).strip())
            if cleaned:
                parts.append(f"clicks:{cleaned}")
        if diversity is False:
            parts.append("div:0")
        elif diversity_lambda is not None and diversity_lambda != 0.75:
            parts.append(f"div_lam:{diversity_lambda}")
        return ":".join(parts)

    def invalidate_user(self, user_id: str) -> None:
        """Evicts all cached recommendation entries for a specific user."""
        prefix = f"rec:{user_id}:"
        with self._lock:
            to_del = [k for k in self._memory if k.startswith(prefix)]
            for k in to_del:
                self._memory.pop(k, None)
        if self._client:
            try:
                keys = self._client.keys(f"{prefix}*")
                if keys:
                    self._client.delete(*keys)
            except Exception as exc:
                logger.warning("Redis invalidate_user error (%s).", exc)

    def get(self, key: str) -> dict[str, Any] | None:
        """Retrieves cached recommendation payload from Redis or in-memory TTL fallback."""
        if self._client:
            try:
                val = self._client.get(key)
                if val:
                    return json.loads(val)
            except Exception as exc:
                logger.warning("Redis get error for key '%s' (%s); falling back to in-memory TTL cache.", key, exc)

        with self._lock:
            entry = self._memory.get(key)
            if entry:
                if entry[0] > time.monotonic():
                    return entry[1]
                self._memory.pop(key, None)
        return None

    def get_raw(self, key: str) -> bytes | None:
        """Retrieves cached raw JSON bytes for ultra-low latency response serving."""
        if self._client:
            try:
                val = self._client.get(key)
                if val:
                    return val.encode("utf-8") if isinstance(val, str) else val
            except Exception as exc:
                logger.warning("Redis get_raw error for key '%s' (%s); falling back to in-memory TTL cache.", key, exc)

        with self._lock:
            entry = self._memory.get(key)
            if entry:
                if entry[0] > time.monotonic():
                    return entry[2]
                self._memory.pop(key, None)
        return None

    def set(self, key: str, value: dict[str, Any], encoded_bytes: bytes | None = None) -> None:
        """Stores recommendation payload with TTL. Dual-writes to in-memory cache for resilience."""
        if self.ttl_seconds <= 0:
            with self._lock:
                self._memory.pop(key, None)
            if self._client:
                try:
                    self._client.delete(key)
                except Exception:
                    pass
            return

        if encoded_bytes is None:
            encoded_str = json.dumps(value)
            encoded_bytes = encoded_str.encode("utf-8")
        else:
            encoded_str = ""

        if self._client:
            try:
                if not encoded_str:
                    encoded_str = encoded_bytes.decode("utf-8")
                self._client.setex(key, self.ttl_seconds, encoded_str)
            except Exception as exc:
                logger.warning("Redis set error for key '%s' (%s); falling back to in-memory TTL cache.", key, exc)

        # Mirror write to in-memory cache with pre-encoded bytes for sub-millisecond serving
        with self._lock:
            self._memory[key] = (time.monotonic() + self.ttl_seconds, value, encoded_bytes)

    def clear(self) -> None:
        """Clears both memory and Redis cache stores."""
        with self._lock:
            self._memory.clear()
        if self._client:
            try:
                self._client.flushdb()
            except Exception as exc:
                logger.warning("Redis flushdb error (%s).", exc)
