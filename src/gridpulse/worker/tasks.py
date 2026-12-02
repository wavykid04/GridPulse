"""RQ tasks. The API only enqueues; all pipeline work happens here."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd
from redis import Redis
from rq import Queue
from sqlalchemy import delete, insert

from gridpulse.config import Settings, get_settings
from gridpulse.data.sources import load_hourly
from gridpulse.features.rules import RULE_NAMES
from gridpulse.model.registry import ModelRegistry
from gridpulse.model.score import score
from gridpulse.schemas import JobState
from gridpulse.scoring.summary import build_summary, flagged_rows
from gridpulse.storage.blob import get_blob_store
from gridpulse.storage.db import Alert, Database, Job, get_database

logger = logging.getLogger(__name__)


def get_redis(settings: Settings) -> Redis:
    return Redis.from_url(settings.redis_url)


def get_queue(settings: Settings, connection: Redis | None = None) -> Queue:
    return Queue(
        settings.queue_name,
        connection=connection or get_redis(settings),
        is_async=not settings.queue_sync,
        default_timeout=settings.job_timeout_s,
    )


def _update(db: Database, job_id: str, **fields: Any) -> None:
    with db.session() as s:
        job = s.get(Job, job_id)
        if job is None:
            raise LookupError(f"job {job_id} not found")
        for k, v in fields.items():
            setattr(job, k, v)


def _alert_rows(job_id: str, result: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    top = flagged_rows(result).head(limit)
    rules = top[RULE_NAMES].astype("float64").round(6).to_dict(orient="records")
    timestamps = pd.to_datetime(top.index).to_pydatetime()
    return [
        {
            "job_id": job_id,
            "timestamp": ts,
            "meter_id": str(meter),
            "isolation_forest_score": float(iso),
            "rule_score": float(rs),
            "final_risk_score": float(fs),
            "primary_reason": str(reason),
            "rules": r,
        }
        for ts, meter, iso, rs, fs, reason, r in zip(
            timestamps,
            top["Meter_ID"],
            top["Isolation_Forest_Score"],
            top["Rule_Score"],
            top["Final_Risk_Score"],
            top["Primary_Reason"],
            rules,
            strict=True,
        )
    ]


def run_scoring_job(job_id: str) -> None:
    """Score the uploaded file of ``job_id`` with the active (or pinned) model."""
    settings = get_settings()
    db = get_database(settings.database_url)
    blob = get_blob_store(settings)
    log_extra = {"job_id": job_id}
    try:
        with db.session() as s:
            job = s.get(Job, job_id)
            if job is None:
                raise LookupError(f"job {job_id} not found")
            input_key, source = job.input_key, job.source
            n_meters, threshold, pinned = job.n_meters, job.threshold, job.model_version
        _update(db, job_id, status=JobState.running, progress=5, message="Loading model")
        version, bundle = ModelRegistry(settings.model_dir).load(pinned)

        with tempfile.TemporaryDirectory(prefix="gridpulse-") as tmp:
            local_in = Path(tmp) / "input"
            blob.get_file(input_key, local_in)
            _update(db, job_id, progress=20, message="Preprocessing", model_version=version)
            df = load_hourly(
                local_in,
                source="meters" if source == "meters" else "uci",
                n_meters=n_meters,
                chunksize=settings.chunksize,
                seed=settings.synthetic_seed,
            )
            _update(db, job_id, progress=60, message="Scoring")
            result = score(
                df,
                bundle,
                threshold=threshold,
                if_weight=settings.if_weight,
                rule_weight=settings.rule_weight,
                rule_weights=settings.rule_weights,
            )
            _update(db, job_id, progress=85, message="Saving results")
            local_out = Path(tmp) / "result.parquet"
            result.to_parquet(local_out)
            result_key = f"results/{job_id}.parquet"
            blob.put_file(result_key, local_out)

        summary = build_summary(result, threshold)
        rows = _alert_rows(job_id, result, settings.max_alerts_per_job)
        with db.session() as s:
            s.execute(delete(Alert).where(Alert.job_id == job_id))
            if rows:
                s.execute(insert(Alert), rows)
            job = s.get(Job, job_id)
            assert job is not None
            job.status = JobState.done
            job.progress = 100
            job.message = "Done"
            job.result_key = result_key
            job.summary = summary
        blob.delete(input_key)
        logger.info("job done", extra={**log_extra, "rows": len(result), "alerts": len(rows)})
    except Exception as exc:
        logger.exception("job failed", extra=log_extra)
        try:
            _update(db, job_id, status=JobState.failed, error=str(exc)[:2000], message="Failed")
        except Exception:
            logger.exception("could not record job failure", extra=log_extra)


def run_worker(settings: Settings) -> None:  # pragma: no cover - needs a live Redis (Linux)
    from rq import Worker

    queue = get_queue(settings)
    Worker([queue], connection=queue.connection).work(with_scheduler=False)
