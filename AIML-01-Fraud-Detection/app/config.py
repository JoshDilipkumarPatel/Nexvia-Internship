from functools import lru_cache
from pathlib import Path
import os

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic: str = "transactions"
    mlflow_tracking_uri: str = "http://localhost:5000"
    model_path: Path = Path("models/xgb_fraud.joblib")
    graph_model_path: Path = Path("models/graph_risk.joblib")
    fraud_threshold: float = Field(default=0.72, ge=0, le=1)
    database_url: str = "sqlite:///./sentinel.db"


@lru_cache
def get_settings() -> Settings:
    return Settings()
