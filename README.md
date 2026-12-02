# GridPulse

GridPulse looks for possible electricity theft in smart-meter data. It
combines seven heuristic rules with an Isolation Forest. You train a model
once on a reference window, store it as a versioned artifact, and then score
new uploads with fixed, calibrated transforms. You can run it from the CLI or
as a batch service: a FastAPI API, an RQ worker, Postgres and Redis.

> **Status:** this is a prototype that has been made production-shaped. Its
> detection quality has **not** been checked against labelled theft cases,
> and this README makes no claims about accuracy. Treat every score as a lead
> for someone to investigate. A score is not proof of theft.

## Architecture

```mermaid
flowchart LR
    subgraph Client
        D[Dashboard<br/>dashboard/index.html]
        C[CLI<br/>gridpulse train / score]
    end

    D -- "POST /api/jobs (X-API-Key)" --> API
    D -- "GET /api/jobs/{id}, /summary, /alerts" --> API

    subgraph Service
        API[FastAPI<br/>gridpulse.api] -- enqueue job id --> R[(Redis / RQ)]
        R --> W[Worker<br/>gridpulse.worker.tasks]
        API -- jobs, alerts --> DB[(Postgres / SQLite)]
        W -- status, summary, alerts --> DB
        API -- upload --> B[(Blob store<br/>local FS or S3)]
        W -- read upload / write results.parquet --> B
    end

    M[(Model registry<br/>models/&lt;version&gt;/)]
    C -- train: save + activate --> M
    W -- load active version --> M
```

**Training** (`gridpulse train`): reference data → preprocess → raw rule
statistics → fit calibration bounds and the hour-of-day profile → fit
StandardScaler, PCA and IsolationForest → fit IF score bounds → save to
`models/<version>/` and optionally mark it active.

**Score job**: the upload is streamed to blob storage, then a `jobs` row is
created as `queued` and the job id is enqueued. The worker loads the active
model and runs preprocess → rules → fixed calibration → IF score → blend →
explain. It writes the results as Parquet to blob storage, the top alerts to
the `alerts` table and a summary to the job row, then sets the job to `done`.
The API only reads job, summary and alert data from the database. It never
runs the pipeline itself.

### Package layout

```
src/gridpulse/
  config.py            pydantic-settings, all knobs from GRIDPULSE_* env vars
  logging.py           JSON log formatter
  schemas.py           API models (JobStatus, Summary, AlertRow, ...)
  data/sources.py      UCI loader (synthetic meters) + real per-meter CSV/Parquet loader
  data/preprocess.py   cleaning, negative flag before clipping, hourly resample
  features/rules.py    R1..R7 registry {name: fn, weight, description, calibrate}
  features/calibration.py  fit/apply fixed bounds
  model/train.py       fit scaler + PCA + IsolationForest + calibration
  model/score.py       score with a stored model, no refit
  model/registry.py    versioned artifacts + ACTIVE pointer
  scoring/             blend, vectorised explanations, summary
  api/                 app factory, routes, dependencies (auth, db)
  worker/tasks.py      RQ task that runs a scoring job
  storage/             SQLAlchemy models, blob storage
  cli.py               gridpulse train|score|run|serve|worker|models
dashboard/index.html   static dashboard (served at /dashboard by the API)
```

## Quickstart (local)

Requires Python 3.11.

```bash
pip install -e ".[dev]"

# 1. Train on a reference window and activate the model
gridpulse train --data household_power_consumption.txt --meters 20

# 2. Score a file with the active model (no refit). Use .parquet or .csv for --output
gridpulse score --data new_readings.txt --threshold 0.7 \
    --output scored.parquet --alerts high_risk_alerts.csv

# 3. Inspect or switch models
gridpulse models
gridpulse models --activate 20261202T101530Z-a1b2c3
```

`python main.py [flags]` still accepts the original prototype flags (`--data`,
`--meters`, `--chunksize`, `--contamination`, `--n-estimators`,
`--pca-variance`, `--threshold`, `--output`, `--alerts`, `--save-models`). It
maps to `gridpulse run`, which trains on the file and then scores that same
file, as the prototype did. Use `train` + `score` for real use.

To run the API locally you need a Redis instance, for example
`docker run -p 6379:6379 redis:7.4-alpine`. Setting `GRIDPULSE_QUEUE_SYNC=true`
runs jobs inside the request, so no separate worker is needed. Only do this
for development:

```bash
GRIDPULSE_QUEUE_SYNC=true gridpulse serve
# open http://localhost:8000/dashboard/
```

## Quickstart (Docker Compose)

```bash
export GRIDPULSE_API_KEYS='["a-long-random-key"]'
docker compose up --build -d

# train a model inside the stack (models live on the shared /data volume)
mkdir -p input && cp household_power_consumption.txt input/
docker compose run --rm api gridpulse train --data /input/household_power_consumption.txt

curl -s localhost:8000/ready
# dashboard: http://localhost:8000/dashboard/ (enter the API key in the form)
```

Compose starts `api`, `worker`, `redis` and `postgres`. The image is
multi-stage and runs as a non-root user (uid 10001).

## API reference

Every `/api/*` route needs the `X-API-Key` header when `GRIDPULSE_API_KEYS` is
set. If the list is empty, auth is turned off and the API logs a warning at
startup.

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check. Always 200 while the process is up. |
| GET | `/ready` | Readiness check. Tests the database and Redis. Returns 200 or 503 with per-check detail. |
| POST | `/api/jobs` | Multipart upload. Fields: `file` (required), `n_meters`, `threshold`, `source` (`uci`\|`meters`, detected automatically if omitted), `model_version` (default: active). Returns **202** `{job_id, status}`. Errors: 413 too large, 415 unrecognised content, 422 bad fields or declared source mismatch, 503 queue unavailable. |
| GET | `/api/jobs/{id}` | Job status: `queued`\|`running`\|`done`\|`failed`, plus progress, message, error, model_version and timestamps. 404 if unknown. |
| GET | `/api/jobs/{id}/summary` | Dashboard summary: totals, flag rate, score distribution, top meters, rule means and a 6-hourly risk timeline. 404 if unknown, 409 if not done or failed. |
| GET | `/api/jobs/{id}/alerts?limit=50&offset=0` | Flagged rows, highest risk first. Uses the output column names (`Timestamp`, `Meter_ID`, `Isolation_Forest_Score`, `Rule_Score`, `Final_Risk_Score`, `Primary_Reason`, `R1_*`..`R7_*`). 404/409 as above. |
| GET | `/api/jobs/{id}/results.csv` | Full scored output as a streamed CSV export. Results are stored internally as Parquet. |
| GET | `/api/models/active` | Metadata of the active model. 404 if there is none. |

### Input formats

* **`uci`**: the UCI *Individual household electric power consumption* file
  (`Date;Time;Global_active_power;...`, `?` for missing values).
* **`meters`**: real per-meter readings as CSV or Parquet with the columns
  `meter_id, timestamp, Global_active_power, Voltage, Global_intensity`.
  `Global_reactive_power` and `Sub_metering_*` are optional. This is the
  intended production schema.

## Configuration

All settings are environment variables with the prefix `GRIDPULSE_`. A `.env`
file is also read. Give lists and dicts as JSON.

| Variable | Default | Meaning |
|---|---|---|
| `ALERT_THRESHOLD` | `0.7` | Default `Final_Risk_Score` alert threshold |
| `IF_WEIGHT` / `RULE_WEIGHT` | `0.6` / `0.4` | Blend weights (must sum to 1) |
| `RULE_WEIGHTS` | R1 .20, R2 .10, R3 .15, R4 .20, R5 .15, R6 .10, R7 .10 | JSON dict, must sum to 1 |
| `N_ESTIMATORS` | `200` | IsolationForest trees (training) |
| `CONTAMINATION` | `0.05` | IsolationForest contamination (training) |
| `PCA_VARIANCE` | `0.95` | PCA variance retained (training) |
| `RANDOM_STATE` | `42` | Seed for PCA / IsolationForest |
| `USE_GPU` | `false` | Use cuML's IsolationForest if it is installed. Falls back to scikit-learn. |
| `N_METERS` | `20` | Synthetic meters for `uci` input |
| `SYNTHETIC_SEED` | `42` | Seed for synthetic meter assignment |
| `CHUNKSIZE` | `200000` | CSV streaming chunk size |
| `MODEL_DIR` | `models` | Model registry root |
| `DATABASE_URL` | `sqlite:///./gridpulse.db` | SQLAlchemy URL (`postgresql+psycopg://...` in compose) |
| `REDIS_URL` | `redis://localhost:6379/0` | RQ broker |
| `QUEUE_NAME` | `gridpulse` | RQ queue name |
| `QUEUE_SYNC` | `false` | Run jobs inline (dev/tests only) |
| `JOB_TIMEOUT_S` | `3600` | RQ job timeout |
| `BLOB_BACKEND` | `local` | `local` or `s3` |
| `BLOB_ROOT` | `var/blobs` | Root for the local blob store |
| `S3_BUCKET` / `S3_PREFIX` / `S3_ENDPOINT_URL` | - / `gridpulse/` / - | S3 or MinIO settings (`pip install .[s3]`) |
| `MAX_ALERTS_PER_JOB` | `10000` | Maximum number of alert rows stored in the DB per job |
| `API_KEYS` | `[]` | Accepted API keys. An empty list disables auth. |
| `CORS_ORIGINS` | `["http://localhost:8000"]` | Allowed browser origins |
| `MAX_UPLOAD_MB` | `500` | Upload size limit |
| `DASHBOARD_DIR` | `dashboard` | Static dashboard directory mounted at `/dashboard` |
| `LOG_LEVEL` / `LOG_JSON` | `INFO` / `true` | Logging |

## Design decisions

**Calibration instead of per-batch min-max.** The prototype min-max scaled
every rule, the rule score and the IF output within each run, so a score of
0.7 meant something different for every upload. Now each rule returns a raw
statistic. Rules with unbounded statistics (R1 drop in kW, R2 night variance,
R6 deviation from the hour-of-day profile, R7 absolute Z-score) are mapped to
[0, 1] with `(x - lo) / (hi - lo)`, clipped. `lo` and `hi` are quantiles
fitted on the training window. R3 (flat ratio), R4 (negative flag) and R5
(correlation mismatch) are already in [0, 1]. The IF anomaly score is
calibrated the same way, using its 0.1% and 99.9% training quantiles. R6's
"peer" baseline is now the training hour-of-day profile instead of the
batch's own mean. All bounds are stored in `calibration.json` with the model.

**Train/score separation.** `score` never fits anything. It loads
`model.joblib`, which holds the scaler, PCA and forest, plus
`calibration.json`. As a result:

* scoring the same file twice with the same model version gives identical
  output (`tests/test_calibration.py`);
* scoring a subset of meters gives the same per-row scores as scoring the
  full file. Changing one meter's data does not move another meter's scores.

Rules use rolling windows over each meter's history, so a subset must contain
the full history of every meter it includes. Cutting a time range out of a
meter's series changes that meter's rolling statistics at the cut.

**Model registry.** `models/<version>/` holds `model.joblib`,
`calibration.json` and `metadata.json`. The metadata records the version,
created_at, training data window, parameters, PCA components, and the
scikit-learn, numpy, pandas and Python versions. `models/ACTIVE` names the
version that jobs use. Versions are written to a temporary directory and
renamed into place, so a half-written model is never visible. Loading a model
trained with a different scikit-learn version logs a warning.

**Synthetic meters caveat.** The UCI dataset covers a single household. The
`uci` source assigns each per-minute reading to a random meter and scales
down three meters to simulate theft. These series are **not** real per-meter
histories, and results on them say nothing about real-world performance. The
`meters` input schema carries a real `meter_id` and is the path for real data.

**R4 and negative readings.** Negative active power is flagged *before*
physical clipping. Before this change, clipping to [0, 20] made R4 unable to
fire.

**Service boundaries.** The API process only validates input, stores the
upload and enqueues a job. CPU-heavy work runs in RQ workers, which you can
scale separately. Job state lives in the database, so it survives restarts
and works with several API replicas. Uploads are copied in 1 MiB chunks with
a size cap. The first bytes are sniffed for a known format: UCI header,
meter CSV header or Parquet magic. Starlette spools multipart bodies to a
temporary file, so a whole upload is never held in memory. Input blobs are
deleted after a job succeeds and kept after a failure for debugging.

**Explanations** are built column-wise with NumPy (no row-wise `apply`).
A test compares them string-for-string with the prototype's row-wise version.

**GPU.** cuML is optional (`GRIDPULSE_USE_GPU=true` plus a RAPIDS install).
The CPU (scikit-learn) path is the default and is what the tests cover.

## Testing

```bash
ruff check . && ruff format --check .
mypy
pytest --cov
```

The tests need no external services. API tests use FastAPI's `TestClient`
with SQLite, a local blob directory, RQ in synchronous mode and `fakeredis`.
What they cover:

* `test_rules.py`: every rule is in [0, 1]; R4 fires on raw negative readings
  end to end; bounds hold on out-of-range data.
* `test_calibration.py`: same file scored twice gives identical results;
  subset of meters matches the full file; other meters are unaffected by one
  meter's data; registry layout and metadata.
* `test_pipeline.py`: CLI train → score (Parquet and CSV), legacy `run`
  flags, real-meter CSV/Parquet loading, vectorised explanations checked
  against the row-wise reference.
* `test_api.py`: job lifecycle, auth, 404/409, size limit (413), content
  validation (415/422), failed jobs, CORS, `/ready` with Redis down.

CI (`.github/workflows/ci.yml`) runs ruff, mypy, pytest with coverage and a
Docker image build.

## Known gaps

* No database migrations yet: tables are created on startup. Add Alembic
  before changing the schema in production.
* The RQ worker needs `fork` (Linux or the Docker image). On Windows use
  `GRIDPULSE_QUEUE_SYNC=true` (still needs a Redis) for local development.
* There is no labelled evaluation set, so thresholds and weights are
  heuristics.
