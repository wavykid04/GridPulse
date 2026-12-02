"""Input data sources.

Two formats are supported:

* ``uci``    - the UCI "Individual household electric power consumption" file
               (semicolon separated, ``Date;Time;...``). It contains a single
               household, so meters are *synthesised* (demo only).
* ``meters`` - real per-meter readings as CSV or Parquet with at least the
               columns ``meter_id``, ``timestamp``, ``Global_active_power``,
               ``Voltage`` and ``Global_intensity``. This is the production
               input schema.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import pandas as pd

from gridpulse.data.preprocess import (
    NUMERIC_COLUMNS,
    assign_synthetic_meters,
    clean_readings,
    resample_hourly,
)

logger = logging.getLogger(__name__)

DataSource = Literal["uci", "meters"]

UCI_COLUMNS = ["Date", "Time", *NUMERIC_COLUMNS]
METER_REQUIRED = ["meter_id", "timestamp", "Global_active_power", "Voltage", "Global_intensity"]
PARQUET_MAGIC = b"PAR1"


def load_uci(path: str | Path, chunksize: int = 200_000) -> pd.DataFrame:
    """Stream-load and clean the UCI file chunk by chunk (per-minute rows)."""
    chunks: list[pd.DataFrame] = []
    reader = pd.read_csv(
        path,
        sep=";",
        header=0,
        names=UCI_COLUMNS,
        na_values=["?", "NA", ""],
        dtype=str,
        chunksize=chunksize,
        low_memory=False,
    )
    for chunk in reader:
        chunk["Datetime"] = pd.to_datetime(
            chunk["Date"] + " " + chunk["Time"], format="%d/%m/%Y %H:%M:%S", errors="coerce"
        )
        chunk = chunk.drop(columns=["Date", "Time"]).dropna(subset=["Datetime"])
        chunks.append(clean_readings(chunk.set_index("Datetime")))
    if not chunks:
        raise ValueError("input file contains no rows")
    df = pd.concat(chunks, axis=0)
    logger.info("loaded uci file", extra={"rows": len(df), "path": str(path)})
    return df


def load_meter_file(path: str | Path) -> pd.DataFrame:
    """Load real per-meter readings from CSV or Parquet (per-reading rows)."""
    path = Path(path)
    with path.open("rb") as fh:
        is_parquet = fh.read(4) == PARQUET_MAGIC
    raw = pd.read_parquet(path) if is_parquet else pd.read_csv(path)
    missing = [c for c in METER_REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"meter file missing columns: {missing}")
    raw = raw.rename(columns={"meter_id": "Meter_ID"})
    raw["Datetime"] = pd.to_datetime(raw.pop("timestamp"), errors="coerce", utc=False)
    raw = raw.dropna(subset=["Datetime", "Meter_ID"])
    raw["Meter_ID"] = raw["Meter_ID"].astype(str)
    raw = raw.sort_values(["Meter_ID", "Datetime"], kind="stable").set_index("Datetime")
    keep = ["Meter_ID", *[c for c in NUMERIC_COLUMNS if c in raw.columns]]
    df = clean_readings(raw[keep])
    logger.info("loaded meter file", extra={"rows": len(df), "path": str(path)})
    return df


def load_hourly(
    path: str | Path,
    source: DataSource = "uci",
    n_meters: int = 20,
    chunksize: int = 200_000,
    seed: int = 42,
) -> pd.DataFrame:
    """Load ``path`` and return the hourly per-meter frame used by the model."""
    if source == "uci":
        df = assign_synthetic_meters(
            load_uci(path, chunksize=chunksize), n_meters=n_meters, seed=seed
        )
    elif source == "meters":
        df = load_meter_file(path)
    else:  # pragma: no cover - guarded by Literal
        raise ValueError(f"unknown source {source!r}")
    return resample_hourly(df)


def sniff_source(head: bytes) -> DataSource | None:
    """Guess the data source from the first bytes of a file, or ``None`` if invalid."""
    if head.startswith(PARQUET_MAGIC):
        return "meters"
    try:
        first = head.split(b"\n", 1)[0].decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        return None
    if first.startswith("Date;Time;Global_active_power"):
        return "uci"
    cols = {c.strip() for c in first.split(",")}
    if set(METER_REQUIRED) <= cols:
        return "meters"
    return None
