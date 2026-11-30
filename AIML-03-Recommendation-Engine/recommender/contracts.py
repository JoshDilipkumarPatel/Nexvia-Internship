"""Strict Pydantic v2 data, feature, prediction, policy, drift, and config contracts."""
from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _require_finite(value: float, field_name: str) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite")
    return val


def _require_non_empty_id(value: str | int, field_name: str) -> str | int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean")
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{field_name} must be non-empty")
        return value
    if isinstance(value, int):
        return value
    raise ValueError(f"{field_name} must be str or int")


class InteractionRecord(BaseModel):
    """Contract for a raw user-item rating interaction."""

    model_config = ConfigDict(extra="ignore")

    userId: str | int
    movieId: str | int
    rating: float = Field(ge=0.5, le=5.0)
    timestamp: float = Field(ge=0.0)

    @field_validator("userId", mode="before")
    @classmethod
    def _validate_user_id(cls, value: str | int) -> str | int:
        return _require_non_empty_id(value, "userId")

    @field_validator("movieId", mode="before")
    @classmethod
    def _validate_movie_id(cls, value: str | int) -> str | int:
        return _require_non_empty_id(value, "movieId")

    @field_validator("rating", "timestamp")
    @classmethod
    def _validate_finite(cls, value: float, info: Any) -> float:
        return _require_finite(value, info.field_name)


class UserFeatureRecord(BaseModel):
    """Contract for Spark-computed point-in-time user profile features."""

    model_config = ConfigDict(extra="forbid")

    userId: str | int
    history_length: int = Field(ge=0)
    mean_rating: float = Field(ge=0.5, le=5.0)
    last_interaction_ts: float = Field(ge=0.0)

    @field_validator("userId", mode="before")
    @classmethod
    def _validate_user_id(cls, value: str | int) -> str | int:
        return _require_non_empty_id(value, "userId")

    @field_validator("mean_rating", "last_interaction_ts")
    @classmethod
    def _validate_finite(cls, value: float, info: Any) -> float:
        return _require_finite(value, info.field_name)


class ItemFeatureRecord(BaseModel):
    """Contract for Spark-computed point-in-time item features."""

    model_config = ConfigDict(extra="forbid")

    movieId: str | int
    interaction_count: int = Field(ge=0)
    mean_rating: float = Field(ge=0.5, le=5.0)
    last_interaction_ts: float = Field(ge=0.0)
    categories: list[str] = Field(default_factory=list)

    @field_validator("movieId", mode="before")
    @classmethod
    def _validate_movie_id(cls, value: str | int) -> str | int:
        return _require_non_empty_id(value, "movieId")

    @field_validator("mean_rating", "last_interaction_ts")
    @classmethod
    def _validate_finite(cls, value: float, info: Any) -> float:
        return _require_finite(value, info.field_name)


class RankerFeatureVector(BaseModel):
    """Contract for the 4-feature vector shared between ranker training and online serving."""

    model_config = ConfigDict(extra="forbid")

    user_history_log: float = Field(ge=0.0)
    item_popularity_log: float = Field(ge=0.0)
    item_recency_decay: float = Field(ge=0.0, le=1.0)
    retrieval_similarity: float

    @field_validator(
        "user_history_log",
        "item_popularity_log",
        "item_recency_decay",
        "retrieval_similarity",
    )
    @classmethod
    def _validate_finite(cls, value: float, info: Any) -> float:
        return _require_finite(value, info.field_name)

    @classmethod
    def from_sequence(cls, values: Sequence[float]) -> RankerFeatureVector:
        if len(values) != 4:
            raise ValueError(f"Expected 4 ranker features, got {len(values)}")
        return cls(
            user_history_log=float(values[0]),
            item_popularity_log=float(values[1]),
            item_recency_decay=float(values[2]),
            retrieval_similarity=float(values[3]),
        )


class FeatureStatsContract(BaseModel):
    """Contract for persisted training-cutoff feature stats with zero-leakage invariant."""

    model_config = ConfigDict(extra="ignore")

    user_counts: dict[str, int] = Field(default_factory=dict)
    item_counts: dict[str, int] = Field(default_factory=dict)
    item_last_timestamp: dict[str, float] = Field(default_factory=dict)
    reference_timestamp: float = Field(ge=0.0)

    @model_validator(mode="after")
    def _validate_stats_integrity(self) -> FeatureStatsContract:
        _require_finite(self.reference_timestamp, "reference_timestamp")
        for uid, cnt in self.user_counts.items():
            if cnt < 0:
                raise ValueError(f"user_counts[{uid!r}] must be non-negative")
        for mid, cnt in self.item_counts.items():
            if cnt < 0:
                raise ValueError(f"item_counts[{mid!r}] must be non-negative")
        for mid, ts in self.item_last_timestamp.items():
            ts_val = _require_finite(ts, f"item_last_timestamp[{mid!r}]")
            if ts_val < 0.0:
                raise ValueError(f"item_last_timestamp[{mid!r}] must be non-negative")
            if ts_val > self.reference_timestamp:
                raise ValueError(
                    f"Temporal leakage detected: item_last_timestamp[{mid!r}]={ts_val} > reference_timestamp={self.reference_timestamp}"
                )
        return self


class RecommendedItem(BaseModel):
    """Contract for a single ranked or fallback recommendation item."""

    model_config = ConfigDict(extra="forbid")

    item_id: str = Field(min_length=1)
    score: float

    @field_validator("item_id")
    @classmethod
    def _validate_item_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("item_id must be non-empty")
        return value

    @field_validator("score")
    @classmethod
    def _validate_score(cls, value: float) -> float:
        return _require_finite(value, "score")


class OfflinePredictionRow(BaseModel):
    """Contract for one user's offline evaluation prediction row in JSONL."""

    model_config = ConfigDict(extra="ignore")

    user_id: str | int | None = None
    recommended: list[str]
    relevant: list[str]
    scores: list[float] | None = None

    @field_validator("recommended", "relevant", mode="before")
    @classmethod
    def _coerce_id_list(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("must be a list")
        out: list[str] = []
        for entry in value:
            if entry is None or (isinstance(entry, str) and not entry.strip()):
                raise ValueError("item IDs must be non-empty")
            out.append(str(entry))
        return out

    @model_validator(mode="after")
    def _validate_scores(self) -> OfflinePredictionRow:
        if self.scores is not None:
            if len(self.scores) != len(self.recommended):
                raise ValueError("scores length must match recommended length")
            for idx, score in enumerate(self.scores):
                _require_finite(score, f"scores[{idx}]")
        return self


class RankingPolicyContract(BaseModel):
    """Contract for ranking_policy.json controlling shadow vs promoted serving."""

    model_config = ConfigDict(extra="allow")

    status: Literal["shadow", "promoted"]
    reason: str | None = None
    control: dict[str, Any] | None = None
    treatment: dict[str, Any] | None = None
    deltas: dict[str, float] | None = None
    validation_metrics: dict[str, Any] | None = None
    gate_checks: dict[str, Any] | None = None


class DriftFeatureResult(BaseModel):
    """Contract for a single feature's PSI drift result."""

    model_config = ConfigDict(extra="forbid")

    psi: float = Field(ge=0.0)
    status: Literal["stable", "moderate_drift", "significant_drift"]
    reference: dict[str, float]
    current: dict[str, float]

    @field_validator("psi")
    @classmethod
    def _validate_psi(cls, value: float) -> float:
        return _require_finite(value, "psi")


class DriftReportContract(BaseModel):
    """Contract for a full PSI feature/prediction drift report."""

    model_config = ConfigDict(extra="forbid")

    bins: int = Field(ge=1)
    moderate_threshold: float = Field(gt=0.0)
    significant_threshold: float = Field(gt=0.0)
    max_psi: float = Field(ge=0.0)
    overall_status: Literal["stable", "moderate_drift", "significant_drift"]
    drift_detected: bool
    drifted_features: list[str]
    significant_features: list[str]
    features: dict[str, DriftFeatureResult]
    reference_path: str | None = None
    current_path: str | None = None

    @field_validator("max_psi", "moderate_threshold", "significant_threshold")
    @classmethod
    def _validate_finite(cls, value: float, info: Any) -> float:
        return _require_finite(value, info.field_name)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> DriftReportContract:
        if self.significant_threshold < self.moderate_threshold:
            raise ValueError("significant_threshold must be >= moderate_threshold")
        return self


class SettingsContract(BaseModel):
    """Contract validating Settings runtime bounds while preserving frozen dataclass ergonomics."""

    model_config = ConfigDict(extra="forbid")

    artifacts: Path
    redis_url: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    cache_ttl_seconds: int = Field(ge=0)
    candidate_count: int = Field(ge=1)
    experiment_enabled: bool

    @field_validator("redis_url", "model_version")
    @classmethod
    def _validate_non_blank(cls, value: str, info: Any) -> str:
        if not value.strip():
            raise ValueError(f"{info.field_name} must not be blank")
        return value
