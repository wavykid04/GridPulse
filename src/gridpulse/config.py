"""Runtime configuration from environment variables (prefix ``GRIDPULSE_``).

Complex values (lists, dicts) are given as JSON, e.g.
``GRIDPULSE_API_KEYS='["key-1","key-2"]'``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from gridpulse.features.rules import RULE_WEIGHTS


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GRIDPULSE_",
        env_file=".env",
        extra="ignore",
        protected_namespaces=("settings_",),
    )

    # Scoring
    alert_threshold: float = Field(0.7, ge=0, le=1)
    if_weight: float = Field(0.6, ge=0, le=1)
    rule_weight: float = Field(0.4, ge=0, le=1)
    rule_weights: dict[str, float] = Field(default_factory=lambda: dict(RULE_WEIGHTS))

    # Training
    n_estimators: int = Field(200, gt=0)
    contamination: float = Field(0.05, gt=0, le=0.5)
    pca_variance: float = Field(0.95, gt=0, le=1)
    random_state: int = 42
    use_gpu: bool = False

    # Data
    n_meters: int = Field(20, ge=1)
    chunksize: int = Field(200_000, gt=0)
    synthetic_seed: int = 42

    # Paths / storage
    model_dir: Path = Path("models")
    database_url: str = "sqlite:///./gridpulse.db"
    redis_url: str = "redis://localhost:6379/0"
    queue_name: str = "gridpulse"
    queue_sync: bool = False
    job_timeout_s: int = Field(3600, gt=0)
    blob_backend: Literal["local", "s3"] = "local"
    blob_root: Path = Path("var/blobs")
    s3_bucket: str | None = None
    s3_prefix: str = "gridpulse/"
    s3_endpoint_url: str | None = None
    max_alerts_per_job: int = Field(10_000, ge=0)

    # API
    api_keys: list[str] = Field(default_factory=list)
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:8000"])
    max_upload_mb: int = Field(500, gt=0)
    host: str = "0.0.0.0"
    port: int = 8000
    dashboard_dir: Path | None = Path("dashboard")

    # Logging
    log_level: str = "INFO"
    log_json: bool = True

    @field_validator("rule_weights")
    @classmethod
    def _check_rule_weights(cls, v: dict[str, float]) -> dict[str, float]:
        if set(v) != set(RULE_WEIGHTS):
            raise ValueError(f"rule_weights must have exactly the keys {sorted(RULE_WEIGHTS)}")
        if abs(sum(v.values()) - 1.0) > 1e-6:
            raise ValueError("rule_weights must sum to 1")
        return v

    @model_validator(mode="after")
    def _check_blend(self) -> Settings:
        if abs(self.if_weight + self.rule_weight - 1.0) > 1e-6:
            raise ValueError("if_weight + rule_weight must equal 1")
        if self.blob_backend == "s3" and not self.s3_bucket:
            raise ValueError("s3_bucket is required when blob_backend is 's3'")
        return self

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
