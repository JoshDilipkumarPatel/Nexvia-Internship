import time
from unittest.mock import MagicMock

from recommender.service.cache import RecommendationCache


def test_in_memory_cache_set_and_get():
    cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)
    key = RecommendationCache.make_key("user_1", 10)
    cache.set(key, {"items": [{"item_id": "i1", "score": 0.9}]})
    result = cache.get(key)
    assert result is not None
    assert result["items"][0]["item_id"] == "i1"


def test_in_memory_cache_expires():
    cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=1)
    cache.set("key", {"value": 1})
    # Artificially expire the memory entry
    expiry, val, raw = cache._memory["key"]
    cache._memory["key"] = (expiry - 10.0, val, raw)
    assert cache.get("key") is None


def test_cache_ttl_zero_or_negative():
    cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=0)
    cache.set("zero_key", {"value": 100})
    assert cache.get("zero_key") is None

    cache_neg = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=-5)
    cache_neg.set("neg_key", {"value": 200})
    assert cache_neg.get("neg_key") is None


def test_cache_make_key_formats():
    assert RecommendationCache.make_key("u123", 20) == "rec:u123:20"
    assert RecommendationCache.make_key("u123", 20, variant="control") == "rec:u123:20:control"
    assert RecommendationCache.make_key("u123", 20, categories="action", variant="treatment") == "rec:u123:20:treatment:action"
    assert RecommendationCache.make_key("u123", 20, categories="drama") == "rec:u123:20:drama"


def test_cache_resilient_redis_get_exception():
    cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)
    mock_redis = MagicMock()
    mock_redis.get.side_effect = RuntimeError("Redis connection lost")
    cache._client = mock_redis

    cache.set("resilient_key", {"status": "ok"})
    # When redis get fails, it falls back to in-memory TTL cache without raising
    result = cache.get("resilient_key")
    assert result == {"status": "ok"}


def test_cache_resilient_redis_set_exception():
    cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)
    mock_redis = MagicMock()
    mock_redis.setex.side_effect = ConnectionResetError("Redis broken pipe")
    cache._client = mock_redis

    # set should not raise an unhandled exception
    cache.set("pipe_key", {"saved": True})
    # and in-memory fallback should hold the value
    assert cache.get("pipe_key") == {"saved": True}


def test_cache_resilient_redis_clear_exception():
    cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)
    mock_redis = MagicMock()
    mock_redis.flushdb.side_effect = TimeoutError("Redis flush timeout")
    cache._client = mock_redis

    cache.set("temp_key", {"temp": 1})
    cache.clear()
    assert cache.get("temp_key") is None


def test_cache_get_raw():
    cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)
    cache.set("raw_key", {"hello": "world"})
    raw_bytes = cache.get_raw("raw_key")
    assert isinstance(raw_bytes, bytes)
    assert b"hello" in raw_bytes


def test_cache_get_raw_checks_redis_before_memory_and_falls_back_on_error_or_miss():
    cache = RecommendationCache("redis://127.0.0.1:1/0", ttl_seconds=60)
    cache.set("raw_k", {"source": "memory"})

    mock_redis = MagicMock()
    mock_redis.get.return_value = '{"source": "redis"}'
    cache._client = mock_redis

    # Redis hit takes precedence over _memory
    assert cache.get_raw("raw_k") == b'{"source": "redis"}'
    mock_redis.get.assert_called_with("raw_k")

    # Redis miss falls back to _memory
    mock_redis.get.return_value = None
    fallback_miss = cache.get_raw("raw_k")
    assert fallback_miss is not None and b"memory" in fallback_miss

    # Redis exception falls back to _memory without raising
    mock_redis.get.side_effect = RuntimeError("Redis timeout")
    fallback_err = cache.get_raw("raw_k")
    assert fallback_err is not None and b"memory" in fallback_err


