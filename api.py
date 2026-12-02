import os
import uuid
import pandas as pd
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Dict

from gridpulse.data.sources import load_hourly
from gridpulse.model.registry import ModelRegistry
from gridpulse.model.score import score
from gridpulse.model.train import TrainParams, train
from gridpulse.scoring.summary import build_summary

MODEL_DIR = os.environ.get("GRIDPULSE_MODEL_DIR", "models")

app = FastAPI()

# Enable CORS so your HTML file can talk to the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory store for job status (In production, use Redis/Database)
jobs: Dict[str, dict] = {}

def process_pipeline(job_id: str, file_path: str, n_meters: int, contam: float, thresh: float):
    try:
        jobs[job_id].update({"status": "processing", "progress": 10, "message": "Cleaning data..."})
        df = load_hourly(file_path, n_meters=n_meters)
        registry = ModelRegistry(MODEL_DIR)
        if registry.active_version() is None:
            jobs[job_id].update({"progress": 40, "message": "Training reference model..."})
            registry.save(train(df, TrainParams(contamination=contam)))
        _, bundle = registry.load()
        jobs[job_id].update({"progress": 70, "message": "Scoring..."})
        final_df = score(df, bundle, threshold=thresh)
        result_file = f"results_{job_id}.csv"
        final_df.to_csv(result_file)

        summary = build_summary(final_df, thresh)

        jobs[job_id].update({"status": "done", "progress": 100, "result_file": result_file, "summary": summary})
    except Exception as e:
        print(f"PIPELINE ERROR: {str(e)}") # This will print the exact crash reason in your terminal
        jobs[job_id].update({"status": "error", "error": str(e)})

@app.post("/api/upload")
async def upload_file(background_tasks: BackgroundTasks, file: UploadFile = File(...), n_meters: int = Form(...), contamination: float = Form(...), threshold: float = Form(...)):
    job_id = str(uuid.uuid4())
    file_path = f"temp_{job_id}.txt"
    with open(file_path, "wb") as f:
        f.write(await file.read())
    
    jobs[job_id] = {"status": "queued", "progress": 0, "message": "File uploaded"}
    background_tasks.add_task(process_pipeline, job_id, file_path, n_meters, contamination, threshold)
    return {"job_id": job_id}

@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    return jobs.get(job_id, {"status": "not_found"})

@app.get("/api/summary/{job_id}")
async def get_summary(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.get("status") != "done" or "summary" not in job:
        raise HTTPException(
            status_code=409,
            detail=f"Job not complete (status={job.get('status')})",
        )
    return job["summary"]

@app.get("/api/health")
async def health(): return {"status": "ok"}

@app.get("/api/alerts/{job_id}")
async def get_alerts(job_id: str, limit: int = 50):
    """
    Returns the top high-risk alerts for the dashboard table.
    """
    import pandas as pd
    result_file = f"results_{job_id}.csv"
    
    if not os.path.exists(result_file):
        return {"error": "Result file not found"}
    
    # Load the results and filter for high risk
    df = pd.read_csv(result_file)
    
    # Filter for rows where Primary_Reason is not "Below threshold"
    alerts = df[df['Primary_Reason'] != "Below threshold"].sort_values(by='Final_Risk_Score', ascending=False)
    
    # Take the top N alerts
    top_alerts = alerts.head(limit).to_dict(orient='records')
    
    return top_alerts

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)