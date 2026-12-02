"""HTTP routes. Handlers only read/write the database, blob store and queue."""

from __future__ import annotations

import logging
import tempfile
import uuid
from pathlib import Path
from typing import Annotated, Any

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from gridpulse.api.deps import (
    BlobDep,
    DbDep,
    RedisDep,
    SessionDep,
    SettingsDep,
    require_api_key,
)
from gridpulse.data.sources import sniff_source
from gridpulse.features.rules import RULE_NAMES
from gridpulse.model.registry import ModelNotFoundError, ModelRegistry
from gridpulse.schemas import AlertRow, Health, JobCreated, JobState, JobStatus, Summary
from gridpulse.storage.db import Alert, Job
from gridpulse.worker.tasks import get_queue, run_scoring_job

logger = logging.getLogger(__name__)

CHUNK = 1024 * 1024
SNIFF_BYTES = 4096

ops = APIRouter(tags=["ops"])
api = APIRouter(prefix="/api", dependencies=[Depends(require_api_key)], tags=["jobs"])


def _get_job(session: Session, job_id: str) -> Job:
    job = session.get(Job, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


def _require_done(job: Job) -> None:
    if job.status != JobState.done:
        detail = f"job not complete (status={job.status})"
        if job.status == JobState.failed:
            detail = f"job failed: {job.error}"
        raise HTTPException(status_code=409, detail=detail)


async def _spool_upload(file: UploadFile, dest: Path, max_bytes: int) -> bytes:
    """Copy the upload to ``dest`` in chunks, enforcing ``max_bytes``. Returns the head."""
    size = 0
    head = b""
    with dest.open("wb") as out:
        while chunk := await file.read(CHUNK):
            size += len(chunk)
            if size > max_bytes:
                raise HTTPException(status_code=413, detail=f"file exceeds {max_bytes} bytes")
            if len(head) < SNIFF_BYTES:
                head += chunk[: SNIFF_BYTES - len(head)]
            out.write(chunk)
    if size == 0:
        raise HTTPException(status_code=422, detail="empty file")
    return head


@ops.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok")


@ops.get("/ready", response_model=Health)
def ready(db: DbDep, redis: RedisDep) -> JSONResponse:
    checks: dict[str, str] = {}
    try:
        db.ping()
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {type(exc).__name__}"
    try:
        redis.ping()
        checks["redis"] = "ok"
    except Exception as exc:
        checks["redis"] = f"error: {type(exc).__name__}"
    ok = all(v == "ok" for v in checks.values())
    body = Health(status="ok" if ok else "unavailable", checks=checks)
    return JSONResponse(body.model_dump(), status_code=200 if ok else 503)


@api.post("/jobs", status_code=202, response_model=JobCreated)
async def create_job(
    request: Request,
    settings: SettingsDep,
    db: DbDep,
    blob: BlobDep,
    redis: RedisDep,
    file: Annotated[UploadFile, File(description="UCI .txt or per-meter CSV/Parquet")],
    n_meters: Annotated[int | None, Form(ge=1, le=10_000)] = None,
    threshold: Annotated[float | None, Form(ge=0, le=1)] = None,
    source: Annotated[str | None, Form(pattern="^(uci|meters)$")] = None,
    model_version: Annotated[str | None, Form(max_length=64)] = None,
) -> JobCreated:
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > settings.max_upload_bytes + CHUNK:
        raise HTTPException(status_code=413, detail="request too large")

    job_id = str(uuid.uuid4())
    input_key = f"uploads/{job_id}"
    with tempfile.TemporaryDirectory(prefix="gridpulse-up-") as tmp:
        local = Path(tmp) / "upload"
        head = await _spool_upload(file, local, settings.max_upload_bytes)
        detected = sniff_source(head)
        if detected is None:
            raise HTTPException(
                status_code=415,
                detail="unrecognised file: expected a UCI household power file or a "
                "per-meter CSV/Parquet with meter_id,timestamp,Global_active_power,"
                "Voltage,Global_intensity",
            )
        if source is not None and source != detected:
            raise HTTPException(
                status_code=422,
                detail=f"declared source {source!r} but file looks like {detected!r}",
            )
        blob.put_file(input_key, local)

    with db.session() as s:
        s.add(
            Job(
                id=job_id,
                status=JobState.queued,
                progress=0,
                message="Queued",
                source=detected,
                n_meters=n_meters or settings.n_meters,
                threshold=settings.alert_threshold if threshold is None else threshold,
                original_filename=(file.filename or "")[:255] or None,
                input_key=input_key,
                model_version=model_version,
            )
        )
    try:
        get_queue(settings, redis).enqueue(
            run_scoring_job, job_id, job_id=job_id, job_timeout=settings.job_timeout_s
        )
    except Exception as exc:
        logger.exception("enqueue failed", extra={"job_id": job_id})
        with db.session() as s:
            job = s.get(Job, job_id)
            if job is not None:
                job.status = JobState.failed
                job.error = "could not enqueue job"
        raise HTTPException(status_code=503, detail="job queue unavailable") from exc
    logger.info("job queued", extra={"job_id": job_id, "source": detected})
    return JobCreated(job_id=job_id, status=JobState.queued)


@api.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str, session: SessionDep) -> JobStatus:
    return JobStatus.model_validate(_get_job(session, job_id))


@api.get("/jobs/{job_id}/summary", response_model=Summary)
def get_summary(job_id: str, session: SessionDep) -> dict[str, Any]:
    job = _get_job(session, job_id)
    _require_done(job)
    assert job.summary is not None
    return job.summary


@api.get("/jobs/{job_id}/alerts")
def get_alerts(
    job_id: str,
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=1000)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[dict[str, Any]]:
    """Flagged records, highest risk first, in the scored-output column names."""
    _require_done(_get_job(session, job_id))
    rows = session.scalars(
        select(Alert)
        .where(Alert.job_id == job_id)
        .order_by(Alert.final_risk_score.desc(), Alert.id)
        .offset(offset)
        .limit(limit)
    )
    return [
        AlertRow(
            Timestamp=a.timestamp,
            Meter_ID=a.meter_id,
            Isolation_Forest_Score=a.isolation_forest_score,
            Rule_Score=a.rule_score,
            Final_Risk_Score=a.final_risk_score,
            Primary_Reason=a.primary_reason,
            rules={k: a.rules.get(k, 0.0) for k in RULE_NAMES},
        ).flat()
        for a in rows
    ]


@api.get("/jobs/{job_id}/results.csv")
def export_results(job_id: str, session: SessionDep, blob: BlobDep) -> StreamingResponse:
    """CSV export of the full scored output (stored internally as Parquet)."""
    job = _get_job(session, job_id)
    _require_done(job)
    assert job.result_key is not None
    tmp = tempfile.TemporaryDirectory(prefix="gridpulse-dl-")
    local = Path(tmp.name) / "result.parquet"
    blob.get_file(job.result_key, local)
    df = pd.read_parquet(local)

    def rows() -> Any:
        try:
            yield df.head(0).to_csv(float_format="%.4f")
            for start in range(0, len(df), 50_000):
                yield df.iloc[start : start + 50_000].to_csv(header=False, float_format="%.4f")
        finally:
            tmp.cleanup()

    return StreamingResponse(
        rows(),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="gridpulse_{job_id}.csv"'},
    )


@api.get("/models/active")
def active_model(settings: SettingsDep) -> dict[str, Any]:
    registry = ModelRegistry(settings.model_dir)
    try:
        return registry.metadata(registry.resolve())
    except ModelNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
