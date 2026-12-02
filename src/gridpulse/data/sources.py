"""Input formats accepted by the CLI and the scoring service.

* ``ceew``   - raw CEEW smart-meter CSV (``x_Timestamp,t_kWh,z_Avg Voltage (Volt),
               z_Avg Current (Amp),y_Freq (Hz),meter``).
* ``meters`` - generic per-meter interval readings as CSV or Parquet with at
               least ``meter_id, timestamp, kWh`` (energy per interval) and
               optionally ``voltage`` and ``current``. Any interval up to 30
               minutes works; the half-hourly CEEW cache written by
               ``gridpulse ingest`` is also accepted.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import pandas as pd

from gridpulse.data.ceew import CEEW_COLUMNS, CEEW_HEADER_PREFIX, CEEW_INTERVAL_MIN
from gridpulse.data.days import MeterDays
from gridpulse.data.preprocess import HALFHOURLY_COLUMNS, resample_halfhourly

logger = logging.getLogger(__name__)

DataSource = Literal["ceew", "meters"]

METER_REQUIRED = ["meter_id", "timestamp", "kWh"]
METER_RENAME = {
    "meter_id": "Meter_ID",
    "timestamp": "Timestamp",
    "voltage": "Voltage",
    "current": "Current",
}
PARQUET_MAGIC = b"PAR1"


def _is_parquet(path: Path) -> bool:
    with path.open("rb") as fh:
        return fh.read(4) == PARQUET_MAGIC


def load_halfhourly(path: str | Path, source: DataSource = "meters") -> pd.DataFrame:
    """Load ``path`` and return the half-hourly per-meter frame."""
    path = Path(path)
    raw = pd.read_parquet(path) if _is_parquet(path) else pd.read_csv(path)
    if set(HALFHOURLY_COLUMNS) <= set(raw.columns):  # already our cache format
        return raw[HALFHOURLY_COLUMNS].copy()
    if source == "ceew":
        missing = [c for c in CEEW_COLUMNS if c not in raw.columns]
        if missing:
            raise ValueError(f"CEEW file missing columns: {missing}")
        readings = raw.rename(columns=CEEW_COLUMNS)
        return resample_halfhourly(readings, interval_minutes=CEEW_INTERVAL_MIN)
    missing = [c for c in METER_REQUIRED if c not in raw.columns]
    if missing:
        raise ValueError(f"meter file missing columns: {missing}")
    return resample_halfhourly(raw.rename(columns=METER_RENAME))


def load_days(path: str | Path, source: DataSource = "meters") -> MeterDays:
    hh = load_halfhourly(path, source)
    days = MeterDays.from_halfhourly(hh)
    logger.info("loaded meter-days", extra={"rows": len(days), "meters": len(days.meters)})
    return days


def sniff_source(head: bytes) -> DataSource | None:
    """Guess the data source from the first bytes of a file, or ``None`` if invalid."""
    if head.startswith(PARQUET_MAGIC):
        return "meters"
    try:
        first = head.split(b"\n", 1)[0].decode("utf-8-sig").strip()
    except UnicodeDecodeError:
        return None
    if first.startswith(CEEW_HEADER_PREFIX):
        return "ceew"
    cols = {c.strip() for c in first.split(",")}
    if set(METER_REQUIRED) <= cols:
        return "meters"
    return None
