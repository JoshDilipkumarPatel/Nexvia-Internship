from dataclasses import dataclass
from pathlib import Path
import os

from recommender.contracts import SettingsContract


@dataclass(frozen=True)
class Settings:
    artifacts: Path = Path(os.getenv("RECOMMENDER_ARTIFACTS", "artifacts"))
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    model_version: str = os.getenv("MODEL_VERSION", "dev")
    cache_ttl_seconds: int = int(os.getenv("CACHE_TTL_SECONDS", "300"))
    candidate_count: int = int(os.getenv("CANDIDATE_COUNT", "200"))
    experiment_enabled: bool = os.getenv("EXPERIMENT_ENABLED", "false").lower() == "true"

    def __post_init__(self) -> None:
        SettingsContract(
            artifacts=self.artifacts,
            redis_url=self.redis_url,
            model_version=self.model_version,
            cache_ttl_seconds=self.cache_ttl_seconds,
            candidate_count=self.candidate_count,
            experiment_enabled=self.experiment_enabled,
        )


settings = Settings()
