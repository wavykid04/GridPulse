# GridPulse

GridPulse looks for anomalous electricity use, including possible theft, in
household smart-meter data from India. It runs unsupervised detectors over
meter-days, evaluates them reproducibly against injected theft, and provides
a batch scoring service (FastAPI, RQ worker, SQLAlchemy, versioned model
registry) that uses the chosen detector.

> **Status.** No ground-truth theft labels exist for this data. All accuracy
> numbers below come from *synthetic* theft injected into real meters. Treat
> every score as a lead for someone to inspect, not as proof of theft.

## Problem

Indian distribution companies (DISCOMs) report their losses as aggregate
technical and commercial (AT&C) losses. Part of the commercial loss is
energy that is consumed but never billed: meter tampering, bypasses and
direct hooking. Smart meters make it possible to look for this in each
household's consumption profile. The practical constraints are: there are
almost no labelled theft cases, supply outages are frequent, and any alert
costs an inspection visit. That points to unsupervised detectors, careful
handling of outages, and evaluation at a fixed inspection budget.

## Data

**CEEW "What Smart Meters Can Tell Us"**: smart meters in households in
Mathura (`MH*`) and Bareilly (`BR*`), Uttar Pradesh, 2019 to 2021, with
3-minute readings of energy (`t_kWh`), average voltage, average current and
frequency, plus daily aggregates.

> Agrawal, S., Mani, S., Jain, A., Ganesan, K. (Council on Energy,
> Environment and Water). *What Smart Meters Can Tell Us: Insights on
> Electricity Supply and Use in Mathura and Bareilly Households.* Harvard
> Dataverse, [doi:10.7910/DVN/GOCHJH](https://doi.org/10.7910/DVN/GOCHJH).
> License: CC0.

The dataset is about 1 GB and **is not in this repository**. Download it
from Dataverse into a directory of your choice, then build the cache:

```bash
gridpulse ingest --raw-dir /path/to/ceew --data-dir data   # writes data/ceew_halfhourly.parquet
```

`ingest` reads the six `{mathura,bareilly}_{2019,2020,2021}.csv` files one
at a time with pyarrow and resamples each meter to 30-minute slots. It
writes a single Parquet cache under `data/`, which is gitignored. In the
local copy used here, 84 meters have data (38 Mathura, 46 Bareilly), from
2019-05-01 to 2021-10-31.

**Outage handling.** `Voltage == 0` means the supply was off. That is not
zero consumption and not theft, so those readings are **masked as
missing**. A half-hour slot is kept only if at least 80 % of its expected
readings had supply. Its energy is the mean of the valid readings times the
expected count. A day is *valid* only if at least 39 of its 48 slots are
kept. Detectors never judge invalid days, and they are excluded from every
metric. Missing calendar days are filled in as empty rows so that trailing
windows really are calendar windows. Negative readings are counted (rule R4)
and treated as missing. Meters with too little data are dropped and the
counts are reported (see Results).

## Detectors

Every detector implements `fit(train_days)` and
`score(days) -> score per meter-day` (higher means more anomalous) on a
meter × day × 48-slot matrix, and is registered by name
(`gridpulse detectors`). A `CalibratedDetector` wrapper fits on the first
80 % of training dates. It then maps raw scores to their empirical CDF on
the last 20 %, so `Final_Risk_Score` is in [0, 1] and is comparable across
detectors and runs.

| Name | What it does | Reference |
|---|---|---|
| `rules` | The seven R1–R7 heuristics, re-expressed per meter-day (drop vs own last 7 days, night-usage irregularity, flat readings, negative readings, V·I vs energy mismatch, shape vs reference, 30-day z-score), calibrated and weighted | — |
| `ecod`, `copod`, `iforest` | Daily-profile features (level vs own baseline, night/day ratio, zero and near-zero share, load factor, entropy, change vs trailing 30 days, plus raw R1–R7) scored with PyOD | ECOD: Li et al., IEEE TKDE 2022; COPOD: Li et al., ICDM 2020; Isolation Forest: Liu et al., ICDM 2008 |
| `peer` | KMeans clusters of normal daily load shapes; scores the drift of a meter's daily kWh against its cluster peers on the same date, plus shape distance to its centroid | — |
| `matrix_profile` | One-day-window Matrix Profile AB-join of each day against the meter's own training history (stumpy, not z-normalised) | Yeh et al., ICDM 2016 |
| `forecast` | One global LightGBM model on own lags, calendar and Indian public holidays (`holidays`, IN/UP); relative daily residual | — |
| `autoencoder` | Small shared 1-D conv autoencoder (PyTorch CPU); reconstruction error | — |
| `chronos` | Zero-shot Chronos-Bolt-small forecast from the previous 7 days; relative residual | Ansari et al., *Chronos*, TMLR 2024 |
| `ensemble` | Rank average of calibrated `ecod`, `peer`, `forecast`, `rules` (`ensemble_all` in the report averages every non-floor detector) | — |
| `random`, `drop30` | Sanity floors: random score; % drop of daily kWh vs trailing 30 days | — |

`stumpy`, `torch` and `chronos-forecasting` are optional extras
(`pip install -e ".[mp,deep,chronos]"`). The core install and the Docker
image include only the lightweight detectors.

## Evaluation protocol

`gridpulse evaluate --seeds 5` reproduces everything in `reports/` (about
5 minutes on a 12-core CPU, all detectors, no subsampling).

* **Temporal split.** Train on 2019-08-01 to 2020-07-31, a full seasonal
  year. Evaluate on 2020-08-01 to 2021-01-31. Detectors are fitted once on
  the clean training window.
* **Injected theft** into 10 % of meters per seed: one window of 7–60 days
  inside the evaluation period, using the attack families of Jokar et al.
  (IEEE Trans. Smart Grid, 2016): f1 scale by α~U(0.2, 0.8); f2 zero during
  a random daily window of at least 4 h; f3 cap at α × the window maximum;
  f4 per-half-hour random α_t; f5 flatten to the daily mean; f6 reverse the
  order of the day (day/night swap). Outage slots stay missing.
* **Leakage control.** The data includes average current, so a kWh-only
  change would make injected days stand out through a kWh vs V·I mismatch
  (rule R5). For injected slots, current is **rescaled consistently with
  kWh** (`I_new = I_old · kWh_new / kWh_old`, rebuilt from voltage and the
  meter's apparent/active ratio where the old energy was about 0). Voltage
  is unchanged.
* **Metrics** on valid evaluation meter-days: meter-day and meter-level
  PR-AUC and ROC-AUC; VUS-PR (Paparrizos et al., VLDB 2022), re-implemented
  in simplified form (buffers of 0–7 days, no existence reward) because installing
  the TSB-AD package downgraded numpy below 2 here; precision at a fixed inspection budget (top
  5 % of meters); detection rate and delay at the 95th percentile of clean
  scores. A meter's score is the maximum over the window of its 7-day
  rolling mean. **No point-adjusted F1.** TSB-AD (Liu & Paparrizos, NeurIPS
  2024 Datasets & Benchmarks) shows that point adjustment inflates scores,
  even for random detectors, and that simple statistical methods are often
  competitive with deep ones. That is why the floors are reported next to
  every model.
* Results are broken down by attack family and α bucket. Five seeds,
  reported as mean ± std.

## Results

> **These results predate the latest detector changes.** Since this run the
> code has gained: a validation window (the last 61 days of the training
> period, separate injection seeds 1000-1004) that picks each detector's
> score orientation (`abs`, or `@under` = only consumption below expectation,
> for `forecast`, `chronos`, `autoencoder` and `matrix_profile`; plus a sign
> flip); rule R8 (day's profile vs the meter's own trailing 30-day shape,
> aimed at f6); and validation-weighted (`ensemble_weighted`) and top-3
> (`ensemble_top3`) ensembles. A re-run with `gridpulse evaluate --seeds 5`
> was started but stopped because the machine ran low on memory, so the
> table below is still the previous run and does not reflect those changes.

Copied verbatim from [`reports/results.md`](reports/results.md) (67 of 84
meters kept, 17 dropped for having fewer than 60 valid training days or
fewer than 30 valid evaluation days; 16,967 training and 8,047 evaluation
valid meter-days; 3,773 evaluation meter-days excluded as outage or gap
days; no detector skipped; Chronos-Bolt downloaded and ran on CPU).

| Detector | Day PR-AUC | Day ROC-AUC | Day VUS-PR | Meter PR-AUC | Meter ROC-AUC | P@5% meters | Detected | Median delay (d) |
|---|---|---|---|---|---|---|---|---|
| rules | 0.081 ± 0.032 | 0.722 ± 0.080 | 0.075 ± 0.026 | 0.206 ± 0.067 | 0.640 ± 0.087 | 0.100 ± 0.137 | 0.657 ± 0.128 | 0.7 ± 1.1 |
| ecod | 0.069 ± 0.024 | 0.736 ± 0.096 | 0.069 ± 0.022 | 0.227 ± 0.074 | 0.689 ± 0.042 | 0.200 ± 0.112 | 0.457 ± 0.064 | 2.2 ± 4.9 |
| copod | 0.066 ± 0.022 | 0.732 ± 0.082 | 0.066 ± 0.019 | 0.221 ± 0.073 | 0.697 ± 0.058 | 0.050 ± 0.112 | 0.457 ± 0.120 | 2.8 ± 4.9 |
| iforest | 0.061 ± 0.019 | 0.749 ± 0.086 | 0.062 ± 0.017 | 0.216 ± 0.092 | 0.696 ± 0.077 | 0.100 ± 0.224 | 0.429 ± 0.101 | 4.2 ± 6.3 |
| ensemble | 0.054 ± 0.016 | 0.718 ± 0.076 | 0.055 ± 0.015 | 0.195 ± 0.067 | 0.663 ± 0.069 | 0.100 ± 0.137 | 0.343 ± 0.078 | 6.7 ± 4.7 |
| drop30 | 0.051 ± 0.014 | 0.668 ± 0.038 | 0.052 ± 0.013 | 0.188 ± 0.088 | 0.607 ± 0.116 | 0.150 ± 0.224 | 0.629 ± 0.078 | 2.7 ± 2.6 |
| peer | 0.045 ± 0.023 | 0.665 ± 0.065 | 0.049 ± 0.024 | 0.231 ± 0.157 | 0.628 ± 0.117 | 0.200 ± 0.326 | 0.343 ± 0.239 | 12.0 ± 8.2 |
| ensemble_all | 0.039 ± 0.012 | 0.665 ± 0.060 | 0.042 ± 0.010 | 0.183 ± 0.055 | 0.616 ± 0.058 | 0.050 ± 0.112 | 0.229 ± 0.078 | 11.7 ± 10.7 |
| forecast | 0.028 ± 0.003 | 0.570 ± 0.059 | 0.032 ± 0.003 | 0.174 ± 0.056 | 0.573 ± 0.151 | 0.100 ± 0.137 | 0.314 ± 0.064 | 18.3 ± 5.2 |
| random | 0.024 ± 0.006 | 0.522 ± 0.037 | 0.027 ± 0.007 | 0.158 ± 0.016 | 0.505 ± 0.077 | 0.200 ± 0.112 | 0.600 ± 0.275 | 8.7 ± 4.3 |
| matrix_profile | 0.021 ± 0.008 | 0.412 ± 0.082 | 0.025 ± 0.008 | 0.212 ± 0.114 | 0.585 ± 0.067 | 0.200 ± 0.209 | 0.057 ± 0.128 | 4.5 |
| chronos | 0.019 ± 0.005 | 0.390 ± 0.038 | 0.022 ± 0.005 | 0.178 ± 0.075 | 0.552 ± 0.062 | 0.100 ± 0.137 | 0.200 ± 0.078 | 0.4 ± 0.9 |
| autoencoder | 0.017 ± 0.003 | 0.360 ± 0.077 | 0.020 ± 0.003 | 0.176 ± 0.102 | 0.560 ± 0.103 | 0.050 ± 0.112 | 0.143 ± 0.101 | 1.4 ± 1.1 |

**Winner:** `rules`, with meter-day PR-AUC 0.081 ± 0.032, against `ecod` at
0.069 ± 0.024: a lead of 0.012, smaller than one standard deviation. The
random floor is 0.024 and the 30-day-drop floor is 0.051. The ranking
depends on the metric. ECOD, COPOD and IForest have higher meter-day
ROC-AUC (0.73–0.75) and meter-level PR-AUC than `rules`, and `peer` has the
highest meter-level PR-AUC (0.231 ± 0.157, very noisy). The service
defaults to `rules` (`GRIDPULSE_DETECTOR`), which is also the most
interpretable.

What the numbers say:

* Every useful detector is weak in absolute terms. Precision at the top of
  the ranking is about 0.1–0.2 at a prevalence of about 3 %.
* Simple feature and rule methods beat the heavier ones. Matrix Profile,
  the autoencoder and Chronos score **below chance** on meter-day ROC-AUC.
  They flag *irregular* days, while most attacks make the profile *lower
  and smoother*, which these residual and reconstruction scores treat as
  easier. They are the only detectors that do better than chance on f6
  (reversed day), which the feature methods miss (ROC-AUC about 0.35–0.42).
* For the rule and feature detectors, f5 (flatten) and f2 (zero window) are
  easy (ROC-AUC 0.86–0.98). f1, f3
  and f4 are moderate. Per-attack results vary a lot between seeds because
  each seed has only about seven injected meters.
* The core ensemble does not beat its best member. Rank averaging dilutes
  `rules` and `ecod` with the weaker `forecast`.

![PR curves](reports/pr_curves.png)
![Per attack](reports/per_attack.png)

**Real-data check.** `reports/results.md` lists the top-10 un-injected
7-day windows flagged by `rules` in the evaluation period. All ten sit next
to outage or gap days, and most have 55–82 % near-zero half-hours. In other
words they look like partial occupancy or vacancy and outage edges
(BR44 four times, MH17 and BR46 twice), and one falls in the Diwali week.
None looks like an obvious theft pattern. This is the main false-positive
mode a field team would see.

## Limitations

* About 84 meters (67 evaluated) in two UP cities. The per-attack and
  meter-level numbers rest on about seven injected meters per seed, hence
  the large standard deviations.
* Theft is **synthetic** (Jokar families). Real tampering may look
  different, for example a gradual bypass or a meter that keeps a plausible
  shape. There are **no ground-truth theft labels**, so real-world precision
  is unknown.
* Detector design was iterated once on seeds 0–1 of this same protocol:
  the forecast residual was changed from absolute to relative after it
  scored below chance, and the peer detector got a fallback for clusters
  with fewer than 3 peers. There is no separate held-out protocol.
* The evaluation period (Aug 2020 to Jan 2021) follows the COVID-19
  lockdown that falls inside the training year, so some drift is genuine
  behaviour change.
* The meter-level aggregation (maximum of the 7-day rolling mean) and the
  95th-percentile delay threshold are fixed choices that were not tuned.

## Service architecture

```mermaid
flowchart LR
    subgraph Client
        D[Dashboard<br/>dashboard/index.html]
        C[CLI<br/>gridpulse ingest / train / score / evaluate]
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

**Train** (`gridpulse train --detector rules`): meter-days, then a
`CalibratedDetector` plus the R1–R7 explainer. These are saved to
`models/<version>/` (`model.joblib`, a readable `calibration.json`, and
`metadata.json` with the detector name, data window and library versions)
and optionally activated.

**Score job**: the worker loads the active or pinned model, reads the
upload (CEEW CSV or per-meter CSV/Parquet), builds meter-days, and scores
every valid meter-day. It writes Parquet results to blob storage, the top
alerts to the database and a summary to the job row. Output columns:
`Timestamp` (day), `Meter_ID`, `Detector`, `Detector_Score` (raw),
`Rule_Score`, `Final_Risk_Score` (calibrated, 0–1), `Primary_Reason`
(dominant rule plus detector score) and `R1_*`…`R7_*`. Outage days are not
scored.

```
src/gridpulse/
  data/        ceew.py (ingest), preprocess.py (outage-masked 30-min), days.py (meter-day matrix), sources.py
  features/    rules.py (R1-R7 per meter-day), calibration.py
  detectors/   base.py (interface, registry, calibration) + one module per detector
  eval/        inject.py (Jokar f1-f6), metrics.py, runner.py, report.py
  model/       train.py, score.py, registry.py
  scoring/     explain.py, summary.py
  api/ worker/ storage/ config.py cli.py
```

### Quickstart

```bash
pip install -e ".[dev,eval]"                 # + mp,deep,chronos for all detectors
gridpulse ingest --raw-dir /path/to/ceew     # once
gridpulse evaluate --seeds 5                 # writes reports/
gridpulse train --end 2020-08-01             # default detector: rules
gridpulse score --start 2020-08-01 --threshold 0.95 --output scores.parquet
GRIDPULSE_QUEUE_SYNC=true gridpulse serve    # dev; http://localhost:8000/dashboard/
```

Docker Compose (`docker compose up --build -d`) starts `api`, `worker`,
`redis` and `postgres`. Train inside the stack with
`docker compose run --rm api gridpulse train --data /input/ceew_halfhourly.parquet`.

### API

Every `/api/*` route needs `X-API-Key` when `GRIDPULSE_API_KEYS` is set.

| Method | Path | Description |
|---|---|---|
| GET | `/health`, `/ready` | Liveness; readiness (database and Redis) |
| POST | `/api/jobs` | Multipart `file`, optional `threshold`, `source` (`ceew`\|`meters`, detected automatically), `model_version`. Returns 202 `{job_id}`; 413/415/422/503 on errors |
| GET | `/api/jobs/{id}` | Status, progress, model version, number of meters |
| GET | `/api/jobs/{id}/summary` | Totals, score distribution, top meters, rule means, daily risk timeline |
| GET | `/api/jobs/{id}/alerts` | Flagged meter-days, highest risk first |
| GET | `/api/jobs/{id}/results.csv` | Full scored output |
| GET | `/api/models/active` | Active model metadata |

**Input formats:** `ceew`, the raw CEEW CSV columns; `meters`, CSV or
Parquet with `meter_id, timestamp, kWh` (energy per interval of up to 30
min) and optional `voltage` and `current`. The ingest cache is also
accepted.

### Configuration (env `GRIDPULSE_*`)

`DETECTOR` (`rules`), `ALERT_THRESHOLD` (`0.95` on the calibrated scale,
which is about the top 5 % of normal days), `DATA_DIR` (`data`),
`CEEW_RAW_DIR`, `MODEL_DIR`, `DATABASE_URL`, `REDIS_URL`, `QUEUE_*`,
`BLOB_*`, `S3_*`, `MAX_ALERTS_PER_JOB`, `API_KEYS`, `CORS_ORIGINS`,
`MAX_UPLOAD_MB`, `DASHBOARD_DIR`, `LOG_LEVEL`, `LOG_JSON`.

## Testing

```bash
ruff check . && ruff format --check . && mypy && pytest
```

The tests use small synthetic meter fixtures only: no CEEW data and no
network. Chronos is tested with a stub pipeline, and stumpy and torch tests
are skipped if those packages are missing. CI installs the CPU torch wheel
and the `mp`, `deep` and `eval` extras. There are no database migrations:
the `alerts` table changed (`detector`, `detector_score` replace
`isolation_forest_score`), so recreate the database when upgrading.
