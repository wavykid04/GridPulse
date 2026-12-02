"""Turn raw interval readings into a half-hourly per-meter frame.

Input readings are long-format rows with ``Meter_ID``, ``Timestamp``, ``kWh``
(energy in that interval) and optionally ``Voltage`` / ``Current``.

Supply outages are common on Indian low-voltage feeders. A reading with
``Voltage == 0`` means there was no supply, *not* that the household used no
energy and not that it was stealing, so such readings are treated as missing.
A half-hour slot is kept only if at least ``min_coverage`` of its expected
readings are present with supply; its energy is the mean of the valid
readings times the expected count (i.e. rescaled to the full slot). Slots
below the coverage threshold are NaN.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

SLOT_MINUTES = 30
SLOTS_PER_DAY = 24 * 60 // SLOT_MINUTES
MIN_COVERAGE = 0.8

HALFHOURLY_COLUMNS = [
    "Meter_ID",
    "Timestamp",
    "kWh",
    "Voltage",
    "Current",
    "n_valid",
    "n_outage",
    "n_negative",
]


def infer_interval_minutes(ts: pd.Series) -> float:
    """Median spacing between consecutive readings of one meter, in minutes."""
    diffs = pd.Series(pd.to_datetime(ts).sort_values().unique()).diff().dropna()
    if diffs.empty:
        return float(SLOT_MINUTES)
    minutes = float(diffs.median() / pd.Timedelta(minutes=1))
    return min(max(minutes, 1.0), float(SLOT_MINUTES))


def resample_halfhourly(
    readings: pd.DataFrame,
    interval_minutes: float | None = None,
    min_coverage: float = MIN_COVERAGE,
) -> pd.DataFrame:
    """Aggregate raw readings to 30-minute slots per meter (see module docstring).

    Returns a frame with ``HALFHOURLY_COLUMNS`` sorted by (Meter_ID, Timestamp).
    """
    missing = [c for c in ("Meter_ID", "Timestamp", "kWh") if c not in readings.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    df = readings.copy()
    df["Meter_ID"] = df["Meter_ID"].astype(str)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["kWh"] = pd.to_numeric(df["kWh"], errors="coerce")
    df = df.dropna(subset=["Timestamp"])
    for col in ("Voltage", "Current"):
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    df = df.drop_duplicates(subset=["Meter_ID", "Timestamp"], keep="last")
    if df.empty:
        raise ValueError("no readings with a valid timestamp")

    if interval_minutes is None:
        first = df["Meter_ID"].iloc[0]
        interval_minutes = infer_interval_minutes(df.loc[df["Meter_ID"] == first, "Timestamp"])
    expected = max(1, round(SLOT_MINUTES / interval_minutes))

    outage = df["Voltage"].notna() & (df["Voltage"] <= 0)
    negative = df["kWh"] < 0
    valid = ~outage & df["kWh"].notna() & ~negative

    df["slot"] = df["Timestamp"].dt.floor(f"{SLOT_MINUTES}min")
    df["kwh_valid"] = df["kWh"].where(valid)
    df["v_valid"] = df["Voltage"].where(valid)
    df["i_valid"] = df["Current"].where(valid)
    df["is_valid"] = valid.astype("int16")
    df["is_outage"] = outage.astype("int16")
    df["is_negative"] = negative.astype("int16")

    g = df.groupby(["Meter_ID", "slot"], sort=True)
    out = g.agg(
        kwh_mean=("kwh_valid", "mean"),
        Voltage=("v_valid", "mean"),
        Current=("i_valid", "mean"),
        n_valid=("is_valid", "sum"),
        n_outage=("is_outage", "sum"),
        n_negative=("is_negative", "sum"),
    ).reset_index()
    ok = out["n_valid"] >= np.ceil(min_coverage * expected)
    out["kWh"] = (out["kwh_mean"] * expected).where(ok)
    out.loc[~ok, ["Voltage", "Current"]] = np.nan
    out = out.rename(columns={"slot": "Timestamp"})
    for col in ("kWh", "Voltage", "Current"):
        out[col] = out[col].astype("float32")
    for col in ("n_valid", "n_outage", "n_negative"):
        out[col] = out[col].astype("int16")
    logger.info(
        "resampled to half-hourly",
        extra={
            "rows": len(out),
            "meters": int(out["Meter_ID"].nunique()),
            "interval_min": interval_minutes,
            "masked_slots": int((~ok).sum()),
        },
    )
    return out[HALFHOURLY_COLUMNS].reset_index(drop=True)
