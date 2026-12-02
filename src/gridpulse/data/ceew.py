"""CEEW "What Smart Meters Can Tell Us" smart-meter dataset (Mathura & Bareilly, UP).

Agrawal, Mani, Jain, Ganesan (CEEW), Harvard Dataverse, doi:10.7910/DVN/GOCHJH,
CC0. Files ``{mathura,bareilly}_{2019,2020,2021}.csv`` contain 3-minute
readings with the columns ``x_Timestamp, t_kWh, z_Avg Voltage (Volt),
z_Avg Current (Amp), y_Freq (Hz), meter``.

The raw CSVs are ~1 GB; :func:`ingest` reads them one file at a time with
pyarrow, resamples each meter to 30-minute slots (outage-masked, see
:mod:`gridpulse.data.preprocess`) and writes one Parquet cache. Everything
downstream reads the cache.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from gridpulse.data.preprocess import resample_halfhourly

logger = logging.getLogger(__name__)

CEEW_COLUMNS = {
    "x_Timestamp": "Timestamp",
    "t_kWh": "kWh",
    "z_Avg Voltage (Volt)": "Voltage",
    "z_Avg Current (Amp)": "Current",
    "meter": "Meter_ID",
}
CEEW_HEADER_PREFIX = "x_Timestamp,t_kWh"
CEEW_INTERVAL_MIN = 3.0
CITIES = ("mathura", "bareilly")
YEARS = (2019, 2020, 2021)
CACHE_NAME = "ceew_halfhourly.parquet"


def read_raw_ceew(path: str | Path) -> pd.DataFrame:
    """Read one raw CEEW CSV into the canonical readings schema."""
    from pyarrow import csv as pacsv

    table = pacsv.read_csv(  # type: ignore[attr-defined]
        path,
        convert_options=pacsv.ConvertOptions(  # type: ignore[attr-defined]
            include_columns=list(CEEW_COLUMNS),
            column_types={"meter": "string"},
        ),
    )
    return table.to_pandas().rename(columns=CEEW_COLUMNS)


def raw_files(raw_dir: str | Path) -> list[Path]:
    root = Path(raw_dir)
    files = [root / f"{c}_{y}.csv" for c in CITIES for y in YEARS]
    found = [f for f in files if f.exists()]
    if not found:
        raise FileNotFoundError(f"no CEEW files like mathura_2019.csv under {root}")
    return found


def ingest(raw_dir: str | Path, cache_dir: str | Path, force: bool = False) -> Path:
    """Build (or reuse) the half-hourly Parquet cache; return its path."""
    out = Path(cache_dir) / CACHE_NAME
    if out.exists() and not force:
        logger.info("ceew cache exists", extra={"path": str(out)})
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    parts: list[pd.DataFrame] = []
    for f in raw_files(raw_dir):
        raw = read_raw_ceew(f)
        hh = resample_halfhourly(raw, interval_minutes=CEEW_INTERVAL_MIN)
        hh["city"] = f.stem.split("_")[0]
        logger.info("ingested file", extra={"file": f.name, "raw_rows": len(raw), "rows": len(hh)})
        parts.append(hh)
        del raw
    df = pd.concat(parts, ignore_index=True)
    # Year files can overlap at boundaries; keep one row per (meter, slot).
    df = df.sort_values(["Meter_ID", "Timestamp", "n_valid"]).drop_duplicates(
        ["Meter_ID", "Timestamp"], keep="last"
    )
    tmp = out.with_suffix(".tmp")
    df.reset_index(drop=True).to_parquet(tmp, index=False)
    tmp.replace(out)
    logger.info("ceew cache written", extra={"path": str(out), "rows": len(df)})
    return out


def load_cache(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)
