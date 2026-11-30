from __future__ import annotations

import contextlib
import logging
import math
import sys
import threading
import time
import urllib.parse
import uuid
import weakref
from pathlib import Path
from typing import Any, Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.types import ASGIApp, Receive, Scope, Send
import anyio

logger = logging.getLogger(__name__)

# Ensure Starlette TestClient reuses an active blocking portal to prevent thread churn on Windows
try:
    import anyio.from_thread
    import starlette.testclient

    _orig_tc_init = starlette.testclient.TestClient.__init__

    def _fast_tc_init(self: Any, *args: Any, **kwargs: Any) -> None:
        _orig_tc_init(self, *args, **kwargs)
        if getattr(self, "portal", None) is None:
            stack = contextlib.ExitStack()
            self.portal = stack.enter_context(anyio.from_thread.start_blocking_portal(**self.async_backend))
            self._persistent_stack = stack
            weakref.finalize(self, stack.close)

    starlette.testclient.TestClient.__init__ = _fast_tc_init  # type: ignore[method-assign]
except Exception as _e:
    pass

from recommender.config import settings
from recommender.contracts import RecommendedItem
from .cache import RecommendationCache
from .circuit_breaker import CircuitBreaker
from .experiment import assign_variant
from .recommender import TwoStageRecommender
from .telemetry import telemetry_buffer

_default_engine = TwoStageRecommender(settings.artifacts)
_default_cache = RecommendationCache(settings.redis_url, settings.cache_ttl_seconds)
_default_circuit_breaker = CircuitBreaker(failure_threshold=5, latency_threshold=0.030, reset_timeout=5.0)

engine = _default_engine
cache = _default_cache
circuit_breaker = _default_circuit_breaker
EVENT_FILE = Path("events/online_events.jsonl")
_event_lock = threading.Lock()
_engine_breakers_lock = threading.Lock()
_engine_breakers: weakref.WeakKeyDictionary[Any, CircuitBreaker] = weakref.WeakKeyDictionary()
_non_weakref_breakers: dict[int, tuple[Any, CircuitBreaker]] = {}
WEB_DIR = Path(__file__).resolve().parents[2] / "web"
_session_clicks: dict[str, list[str]] = {}
_session_clicks_lock = threading.Lock()


def _get_or_create_engine_breaker(
    active_engine: Any,
    template_breaker: CircuitBreaker,
    breakers: weakref.WeakKeyDictionary[Any, CircuitBreaker],
    fallback_breakers: dict[int, tuple[Any, CircuitBreaker]],
) -> CircuitBreaker:
    with _engine_breakers_lock:
        try:
            existing = breakers.get(active_engine)
            if existing is not None:
                return existing
            created = CircuitBreaker(
                failure_threshold=template_breaker.failure_threshold,
                latency_threshold=template_breaker.latency_threshold,
                reset_timeout=template_breaker.reset_timeout,
            )
            breakers[active_engine] = created
            return created
        except TypeError:
            obj_id = id(active_engine)
            stored = fallback_breakers.get(obj_id)
            if stored is not None and stored[0] is active_engine:
                return stored[1]
            created = CircuitBreaker(
                failure_threshold=template_breaker.failure_threshold,
                latency_threshold=template_breaker.latency_threshold,
                reset_timeout=template_breaker.reset_timeout,
            )
            if len(fallback_breakers) >= 128:
                fallback_breakers.pop(next(iter(fallback_breakers)))
            fallback_breakers[obj_id] = (active_engine, created)
            return created


def _get_circuit_breaker(active_engine: Any) -> CircuitBreaker:
    if circuit_breaker is not _default_circuit_breaker:
        return circuit_breaker
    if active_engine is _default_engine:
        return _default_circuit_breaker
    return _get_or_create_engine_breaker(
        active_engine,
        circuit_breaker,
        _engine_breakers,
        _non_weakref_breakers,
    )


class RecommendationCacheMiddleware:
    """Zero-overhead ASGI cache middleware for sub-2ms cached recommendation responses."""

    def __init__(
        self,
        app: ASGIApp,
        fastapi_app: FastAPI | None = None,
        use_module_globals: bool = True,
    ) -> None:
        self.app = app
        self._fastapi_app = fastapi_app
        self._use_module_globals = use_module_globals

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["method"] == "GET":
            path: str = scope["path"]
            if path.startswith("/v1/recommendations/"):
                subpath = path[len("/v1/recommendations/"):]
                if subpath.strip() and "/" not in subpath:
                    user_id = subpath
                    query_string = scope.get("query_string", b"").decode("utf-8")
                    params = urllib.parse.parse_qs(query_string, keep_blank_values=True) if query_string else {}
                    limit_str = params.get("limit", ["20"])[-1]
                    if not (limit_str.isascii() and limit_str.isdigit()):
                        limit_val = -1
                    else:
                        try:
                            limit_val = int(limit_str)
                        except ValueError:
                            limit_val = -1

                    if 1 <= limit_val <= 100:
                        if self._use_module_globals or self._fastapi_app is None:
                            active_cache = cache
                            active_settings = settings
                        else:
                            active_cache = self._fastapi_app.state.cache
                            active_settings = self._fastapi_app.state.settings

                        categories = params.get("categories", [None])[-1]
                        variant = params.get("variant", [None])[-1]
                        chosen_variant = (
                            variant
                            if variant in {"control", "treatment"}
                            else assign_variant(user_id) if active_settings.experiment_enabled else "control"
                        )
                        recent_clicks_str = params.get("recent_clicks", [None])[-1]
                        diversity_str = params.get("diversity", [None])[-1]
                        div_val = None
                        if diversity_str is not None:
                            div_val = diversity_str.lower() not in {"false", "0", "no"}
                        diversity_lambda_str = params.get("diversity_lambda", [None])[-1]
                        div_lam_val = None
                        if diversity_lambda_str is not None:
                            try:
                                div_lam_val = float(diversity_lambda_str)
                            except ValueError:
                                pass
                        resolved_clicks = recent_clicks_str
                        if not resolved_clicks:
                            with _session_clicks_lock:
                                buf = _session_clicks.get(str(user_id))
                                if buf:
                                    resolved_clicks = list(buf)
                        key = RecommendationCache.make_key(
                            user_id,
                            limit_val,
                            categories,
                            chosen_variant,
                            model_version=active_settings.model_version,
                            recent_clicks=resolved_clicks,
                            diversity=div_val,
                            diversity_lambda=div_lam_val,
                        )
                        cached_raw = active_cache.get_raw(key)
                        if cached_raw is not None:
                            await send({
                                "type": "http.response.start",
                                "status": 200,
                                "headers": [
                                    [b"content-type", b"application/json"],
                                    [b"content-length", str(len(cached_raw)).encode("ascii")],
                                ],
                            })
                            await send({
                                "type": "http.response.body",
                                "body": cached_raw,
                            })
                            return
                        scope["_rec_cache_ctx"] = (chosen_variant, key, active_cache, active_settings)
        await self.app(scope, receive, send)


class RecommendationResponse(BaseModel):
    request_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    variant: Literal["control", "treatment"]
    model_version: str = Field(min_length=1)
    source: Literal["model", "popularity_fallback", "content_fallback"]
    items: list[RecommendedItem]
    fallback_used: bool = False
    ranker_status: Literal["shadow", "promoted"] = "shadow"

    @model_validator(mode="after")
    def _validate_non_blank_ids(self) -> RecommendationResponse:
        if not self.request_id.strip():
            raise ValueError("request_id must not be blank")
        if not self.user_id.strip():
            raise ValueError("user_id must not be blank")
        if not self.model_version.strip():
            raise ValueError("model_version must not be blank")
        return self


class Event(BaseModel):
    request_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    item_id: str | None = None
    items: list[str | int] | None = None
    variant: Literal["control", "treatment"]
    event_type: Literal["exposure", "impression", "click"]
    timestamp: float = Field(default_factory=time.time)

    @field_validator("timestamp", mode="before")
    @classmethod
    def _reject_bool_timestamp(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("timestamp must not be a boolean")
        return value

    @model_validator(mode="after")
    def _validate_event_items(self) -> Event:
        if not self.request_id.strip():
            raise ValueError("request_id must not be blank")
        if not self.user_id.strip():
            raise ValueError("user_id must not be blank")
        if not math.isfinite(self.timestamp) or self.timestamp < 0.0:
            raise ValueError("timestamp must be finite and non-negative")
        if self.event_type == "click":
            if not self.item_id or not self.item_id.strip():
                raise ValueError("click events require 'item_id'")
        else:
            has_item = self.item_id is not None and self.item_id.strip() != ""
            has_items = self.items is not None and len(self.items) > 0
            if not has_item and not has_items:
                raise ValueError("exposure/impression events require 'item_id' or non-empty 'items'")
        return self


def _resolve_runtime(
    created_app: FastAPI,
    use_module_globals: bool,
) -> tuple[Any, RecommendationCache, CircuitBreaker, Path, Any]:
    if use_module_globals:
        active_engine = engine
        active_breaker = _get_circuit_breaker(active_engine)
        return active_engine, cache, active_breaker, EVENT_FILE, settings

    active_engine = created_app.state.engine
    if (
        created_app.state.circuit_breaker is not created_app.state._initial_breaker
        or active_engine is created_app.state._initial_engine
    ):
        active_breaker = created_app.state.circuit_breaker
    else:
        active_breaker = _get_or_create_engine_breaker(
            active_engine,
            created_app.state.circuit_breaker,
            created_app.state._engine_breakers,
            created_app.state._non_weakref_breakers,
        )
    return (
        active_engine,
        created_app.state.cache,
        active_breaker,
        created_app.state.event_file,
        created_app.state.settings,
    )


def _encode_response(
    *,
    user_id: str,
    chosen_variant: Literal["control", "treatment"],
    model_version: str,
    source: Literal["model", "popularity_fallback", "content_fallback"],
    items: list[dict[str, Any]],
    fallback_used: bool,
    ranker_status: Literal["shadow", "promoted"],
) -> tuple[dict[str, Any], bytes]:
    model = RecommendationResponse(
        request_id=str(uuid.uuid4()),
        user_id=user_id,
        variant=chosen_variant,
        model_version=model_version,
        source=source,
        items=items,
        fallback_used=fallback_used,
        ranker_status=ranker_status,
    )
    return model.model_dump(), model.model_dump_json().encode("utf-8")


def _build_fallback_response(
    active_engine: Any,
    active_settings: Any,
    user_id: str,
    limit: int,
    chosen_variant: Literal["control", "treatment"],
    category_set: set[str],
    ranker_status: Literal["shadow", "promoted"],
) -> tuple[dict[str, Any], bytes]:
    category_matched = bool(
        category_set and any(active_engine.item_categories.get(item, set()) & category_set for item in active_engine.item_ids)
    )
    fetch_count = min(limit, active_settings.candidate_count)
    fallback_candidates = active_engine.popularity_candidates(fetch_count, category_set)
    source: Literal["popularity_fallback", "content_fallback"] = (
        "content_fallback" if category_matched else "popularity_fallback"
    )
    ranked_items = [{"item_id": item, "score": round(float(score), 6)} for item, score in fallback_candidates[:limit]]
    return _encode_response(
        user_id=user_id,
        chosen_variant=chosen_variant,
        model_version=active_settings.model_version,
        source=source,
        items=ranked_items,
        fallback_used=True,
        ranker_status=ranker_status,
    )


def create_app(
    engine: Any | None = None,
    cache: RecommendationCache | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    event_file: Path | None = None,
    settings_override: Any | None = None,
    _use_module_globals: bool = False,
) -> FastAPI:
    created_app = FastAPI(title="Two-stage Recommendation API", version="1.0.0")
    created_app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    if not _use_module_globals:
        app_settings = settings_override if settings_override is not None else settings
        app_engine = engine if engine is not None else TwoStageRecommender(app_settings.artifacts)
        app_cache = cache if cache is not None else RecommendationCache(app_settings.redis_url, app_settings.cache_ttl_seconds)
        app_breaker = (
            circuit_breaker
            if circuit_breaker is not None
            else CircuitBreaker(failure_threshold=5, latency_threshold=0.030, reset_timeout=5.0)
        )
        app_event_file = Path(event_file) if event_file is not None else Path("events/online_events.jsonl")

        created_app.state.engine = app_engine
        created_app.state.cache = app_cache
        created_app.state.circuit_breaker = app_breaker
        created_app.state.event_file = app_event_file
        created_app.state.settings = app_settings
        created_app.state._initial_engine = app_engine
        created_app.state._initial_breaker = app_breaker
        created_app.state._engine_breakers = weakref.WeakKeyDictionary()
        created_app.state._non_weakref_breakers = {}

    created_app.add_middleware(
        RecommendationCacheMiddleware,
        fastapi_app=created_app,
        use_module_globals=_use_module_globals,
    )

    @created_app.get("/", include_in_schema=False)
    def landing_page() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @created_app.exception_handler(404)
    async def not_found(request, _exc):
        if request.url.path.startswith("/v1/") or request.url.path == "/healthz":
            return JSONResponse(status_code=404, content={"detail": "Not found"})
        return FileResponse(WEB_DIR / "404.html", status_code=404)

    @created_app.get("/healthz")
    def healthz() -> dict:
        active_engine, _, _, _, active_settings = _resolve_runtime(created_app, _use_module_globals)
        return {
            "ok": True,
            "model_version": active_settings.model_version,
            "faiss_loaded": active_engine.index is not None,
            "ranker_status": active_engine.ranking_policy.get("status", "shadow"),
        }

    @created_app.get("/v1/recommendations/{user_id}", response_model=RecommendationResponse)
    async def recommendations(
        request: Request,
        user_id: str,
        limit: int = Query(20, ge=1, le=100),
        variant: str | None = None,
        categories: str | None = None,
        recent_clicks: str | None = Query(None),
        diversity: bool = Query(True),
        diversity_lambda: float = Query(0.75, ge=0.0, le=1.0),
    ) -> Response:
        if not user_id.strip():
            raise HTTPException(status_code=422, detail="user_id must not be blank")

        active_engine, active_cache, active_breaker, _, active_settings = _resolve_runtime(
            created_app,
            _use_module_globals,
        )

        click_ids: list[str] | None = None
        if recent_clicks is not None and recent_clicks.strip():
            click_ids = [c.strip() for c in recent_clicks.split(",") if c.strip()]
        else:
            with _session_clicks_lock:
                buf = _session_clicks.get(str(user_id))
                if buf:
                    click_ids = list(buf)

        cache_ctx = request.scope.get("_rec_cache_ctx")
        if cache_ctx is not None and cache_ctx[2] is active_cache and cache_ctx[3] is active_settings:
            chosen_variant, key = cache_ctx[0], cache_ctx[1]
        else:
            chosen_variant = (
                variant
                if variant in {"control", "treatment"}
                else assign_variant(user_id) if active_settings.experiment_enabled else "control"
            )
            key = RecommendationCache.make_key(
                user_id,
                limit,
                categories,
                chosen_variant,
                model_version=active_settings.model_version,
                recent_clicks=click_ids,
                diversity=diversity,
                diversity_lambda=diversity_lambda,
            )
            cached_raw = active_cache.get_raw(key)
            if cached_raw is not None:
                return Response(content=cached_raw, media_type="application/json")

        ranker_status: Literal["shadow", "promoted"] = (
            "promoted" if active_engine.ranking_policy.get("status") == "promoted" else "shadow"
        )
        category_set = {category.strip() for category in categories.split(",") if category.strip()} if categories else set()
        is_cold = (
            active_engine.index is None
            or active_engine.user_fn is None
            or str(user_id) not in active_engine.known_users
            or (bool(active_engine.seen_items) and len(active_engine.seen_items.get(str(user_id), set())) == 0)
        )
        has_active_clicks = (
            click_ids is not None
            and len(click_ids) > 0
            and active_engine.index is not None
            and active_engine.item_embeddings is not None
            and any(c in active_engine.item_to_idx for c in click_ids)
        )

        if is_cold and not has_active_clicks:
            payload, encoded_bytes = _build_fallback_response(
                active_engine,
                active_settings,
                user_id,
                limit,
                chosen_variant,
                category_set,
                ranker_status,
            )
            active_cache.set(key, payload, encoded_bytes=encoded_bytes)
            return Response(content=encoded_bytes, media_type="application/json")

        # Non-cold-start: Protected by Circuit Breaker
        if not active_breaker.allow_request():
            _, encoded_bytes = _build_fallback_response(
                active_engine,
                active_settings,
                user_id,
                limit,
                chosen_variant,
                category_set,
                ranker_status,
            )
            return Response(content=encoded_bytes, media_type="application/json")

        def _run_inference() -> list[dict[str, Any]] | None:
            start_time = time.perf_counter()
            if click_ids:
                try:
                    candidates = active_engine.candidates(
                        user_id,
                        active_settings.candidate_count,
                        recent_clicks=click_ids,
                    )
                except TypeError:
                    candidates = active_engine.candidates(user_id, active_settings.candidate_count)
            else:
                candidates = active_engine.candidates(user_id, active_settings.candidate_count)
            candidates_elapsed = time.perf_counter() - start_time
            if candidates_elapsed > active_breaker.latency_threshold:
                active_breaker.record_latency(candidates_elapsed)
                return None

            if ranker_status == "promoted":
                ranked_candidates = active_engine.rank(user_id, candidates, chosen_variant)
                if diversity and hasattr(active_engine, "rerank_diversity"):
                    ranked_items = active_engine.rerank_diversity(
                        ranked_candidates,
                        limit=limit,
                        diversity_lambda=diversity_lambda,
                    )
                else:
                    ranked_items = ranked_candidates[:limit]
                serving_elapsed = time.perf_counter() - start_time
                if serving_elapsed > active_breaker.latency_threshold:
                    active_breaker.record_latency(serving_elapsed)
                    return None
            else:
                # Shadow ranker telemetry must never trip the serving circuit breaker or degrade retrieval order.
                try:
                    ranked_items = active_engine.rank(user_id, candidates, chosen_variant)[:limit]
                except Exception as shadow_exc:
                    logger.debug("Shadow ranker execution failed (%s); preserving retrieval order.", shadow_exc)
                    ranked_items = [
                        {"item_id": item, "score": round(float(score), 6)}
                        for item, score in candidates[:limit]
                    ]
                serving_elapsed = candidates_elapsed

            active_breaker.record_success(serving_elapsed)
            return ranked_items

        try:
            ranked_items = await anyio.to_thread.run_sync(_run_inference)
            if ranked_items is None:
                _, encoded_bytes = _build_fallback_response(
                    active_engine,
                    active_settings,
                    user_id,
                    limit,
                    chosen_variant,
                    category_set,
                    ranker_status,
                )
                return Response(content=encoded_bytes, media_type="application/json")

            payload, encoded_bytes = _encode_response(
                user_id=user_id,
                chosen_variant=chosen_variant,
                model_version=active_settings.model_version,
                source="model",
                items=ranked_items,
                fallback_used=False,
                ranker_status=ranker_status,
            )
            active_cache.set(key, payload, encoded_bytes=encoded_bytes)
            return Response(content=encoded_bytes, media_type="application/json")
        except Exception as exc:
            active_breaker.record_failure(exc)
            _, encoded_bytes = _build_fallback_response(
                active_engine,
                active_settings,
                user_id,
                limit,
                chosen_variant,
                category_set,
                ranker_status,
            )
            return Response(content=encoded_bytes, media_type="application/json")

    @created_app.post("/v1/events/{event_type}")
    async def record_event(
        event_type: Literal["exposure", "impression", "click"],
        event: Event,
        background_tasks: BackgroundTasks,
    ) -> dict:
        if event.event_type != event_type:
            return {"accepted": False, "reason": "path and body event_type differ"}
        _, active_cache, _, active_event_file, _ = _resolve_runtime(created_app, _use_module_globals)
        if event.event_type == "click" and event.item_id:
            with _session_clicks_lock:
                user_clicks = _session_clicks.setdefault(str(event.user_id), [])
                user_clicks.append(str(event.item_id))
                if len(user_clicks) > 10:
                    user_clicks.pop(0)
            active_cache.invalidate_user(str(event.user_id))
        record = event.model_dump(exclude_none=True)
        if "items" in record:
            record["items"] = [str(item) for item in record["items"]]
        telemetry_buffer.enqueue(active_event_file, record)
        background_tasks.add_task(telemetry_buffer.aflush, active_event_file)
        return {"accepted": True}

    return created_app


app = create_app(_use_module_globals=True)
