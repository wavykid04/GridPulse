"""Interim API (in-process jobs). Replaced by the queue-backed service."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from gridpulse.config import get_settings
from gridpulse.data.sources import load_hourly
from gridpulse.model.registry import ModelRegistry
from gridpulse.model.score import score
from gridpulse.model.train import TrainParams, train
from gridpulse.scoring.summary import build_summary, flagged_rows

logger = logging.getLogger(__name__)

app = FastAPI(title="GridPulse")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs: dict[str, dict[str, Any]] = {}


def process_pipeline(
    job_id: str, file_path: str, n_meters: int, contam: float, thresh: float
) -> None:
    try:
        jobs[job_id].update({"status": "processing", "progress": 10, "message": "Cleaning data"})
        df = load_hourly(file_path, n_meters=n_meters)
        registry = ModelRegistry(get_settings().model_dir)
        if registry.active_version() is None:
            jobs[job_id].update({"progress": 40, "message": "Training reference model"})
            registry.save(train(df, TrainParams(contamination=contam)))
        _, bundle = registry.load()
        jobs[job_id].update({"progress": 70, "message": "Scoring"})
        result = score(df, bundle, threshold=thresh)
        result_file = f"results_{job_id}.csv"
        result.to_csv(result_file)
        jobs[job_id].update(
            {
                "status": "done",
                "progress": 100,
                "result_file": result_file,
                "summary": build_summary(result, thresh),
            }
        )
    except Exception as exc:
        logger.exception("pipeline failed", extra={"job_id": job_id})
        jobs[job_id].update({"status": "error", "error": str(exc)})


@app.post("/api/upload")
async def upload_file(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    n_meters: int = Form(...),
    contamination: float = Form(...),
    threshold: float = Form(...),
) -> dict[str, str]:
    job_id = str(uuid.uuid4())
    file_path = f"temp_{job_id}.txt"
    Path(file_path).write_bytes(await file.read())
    jobs[job_id] = {"status": "queued", "progress": 0, "message": "File uploaded"}
    background_tasks.add_task(
        process_pipeline, job_id, file_path, n_meters, contamination, threshold
    )
    return {"job_id": job_id}


@app.get("/api/status/{job_id}")
async def get_status(job_id: str) -> dict[str, Any]:
    return jobs.get(job_id, {"status": "not_found"})


@app.get("/api/summary/{job_id}")
async def get_summary(job_id: str) -> dict[str, Any]:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") != "done" or "summary" not in job:
        raise HTTPException(
            status_code=409, detail=f"Job not complete (status={job.get('status')})"
        )
    summary: dict[str, Any] = job["summary"]
    return summary


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/alerts/{job_id}")
async def get_alerts(job_id: str, limit: int = 50) -> list[dict[str, Any]]:
    result_file = Path(f"results_{job_id}.csv")
    if not result_file.exists():
        raise HTTPException(status_code=404, detail="Result file not found")
    rows: list[dict[str, Any]] = (
        flagged_rows(pd.read_csv(result_file)).head(limit).to_dict(orient="records")
    )
    return rows


def create_app() -> FastAPI:
    return app
