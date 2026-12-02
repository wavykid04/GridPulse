"""Pydantic models exposed by the API."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class JobState(StrEnum):
    queued = "queued"
    running = "running"
    done = "done"
    failed = "failed"


class JobCreated(BaseModel):
    job_id: str
    status: JobState


class JobStatus(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    job_id: str = Field(validation_alias="id")
    status: JobState
    progress: int
    message: str | None = None
    error: str | None = None
    source: str
    n_meters: int
    threshold: float
    model_version: str | None = None
    original_filename: str | None = None
    created_at: datetime
    updated_at: datetime


class ScoreDistributionBucket(BaseModel):
    bucket: str
    count: int


class RiskPoint(BaseModel):
    t: str
    score: float


class MeterRisk(BaseModel):
    Meter_ID: int | str
    max_score: float


class Summary(BaseModel):
    total_records: int
    total_flagged: int
    flag_rate_pct: float
    n_high_risk_meters: int
    max_final_score: float
    avg_final_score: float
    threshold: float
    rule_contributions: dict[str, float]
    risk_over_time: list[RiskPoint]
    score_distribution: list[ScoreDistributionBucket]
    meter_risk_table: list[MeterRisk]


class AlertRow(BaseModel):
    """One flagged meter-day; field names match the scored output columns."""

    Timestamp: datetime
    Meter_ID: str
    Detector: str
    Detector_Score: float
    Rule_Score: float
    Final_Risk_Score: float
    Primary_Reason: str
    rules: dict[str, float]

    def flat(self) -> dict[str, Any]:
        data = self.model_dump(exclude={"rules"})
        data.update(self.rules)
        return data


class Health(BaseModel):
    status: str
    checks: dict[str, str] = Field(default_factory=dict)
