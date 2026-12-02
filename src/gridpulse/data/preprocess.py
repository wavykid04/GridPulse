"""Cleaning, negative-reading flagging and hourly resampling."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

NEGATIVE_FLAG_COL = "Raw_negative_flag"

NUMERIC_COLUMNS = [
    "Global_active_power",
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3",
]

# Physical bounds applied after the negative flag has been captured.
CLIP_BOUNDS: dict[str, tuple[float, float]] = {
    "Voltage": (0.0, 300.0),
    "Global_intensity": (0.0, 100.0),
    "Global_active_power": (0.0, 20.0),
    "Global_reactive_power": (0.0, 20.0),
    "Sub_metering_1": (0.0, 9000.0),
    "Sub_metering_2": (0.0, 9000.0),
    "Sub_metering_3": (0.0, 9000.0),
}

REQUIRED_COLUMNS = ["Global_active_power", "Voltage", "Global_intensity"]


def clean_readings(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a frame indexed by ``Datetime``.

    Casts numerics to float32, interpolates short gaps, records the raw
    negative-power flag *before* clipping (rule R4 depends on it) and then
    clips every column to physical bounds.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    df = df.sort_index()
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float32")
    if "Global_reactive_power" not in df.columns:
        df["Global_reactive_power"] = np.float32(0.0)

    num_cols = [c for c in NUMERIC_COLUMNS if c in df.columns]
    if "Meter_ID" in df.columns:
        df[num_cols] = df.groupby("Meter_ID", sort=False)[num_cols].transform(
            lambda s: s.interpolate(method="linear", limit=5, limit_direction="both")
        )
    else:
        df[num_cols] = df[num_cols].interpolate(method="linear", limit=5, limit_direction="both")

    df[NEGATIVE_FLAG_COL] = (df["Global_active_power"] < 0).astype("float32")

    for col, (lo, hi) in CLIP_BOUNDS.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)
    return df


def assign_synthetic_meters(df: pd.DataFrame, n_meters: int = 20, seed: int = 42) -> pd.DataFrame:
    """Simulate multiple meters from the single-household UCI dataset.

    Every per-minute row gets a random ``Meter_ID`` and three meters receive a
    synthetic consumption reduction. This is a *demo* data source only: the
    resulting series are not real per-meter histories. The assignment is
    deterministic for a given ``seed`` so the same file always yields the same
    meters.
    """
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["Meter_ID"] = rng.integers(1, n_meters + 1, size=len(df)).astype("int16")
    theft_meters = rng.choice(np.arange(1, n_meters + 1), size=min(3, n_meters), replace=False)
    mask = df["Meter_ID"].isin(theft_meters).to_numpy()
    scale = rng.uniform(0.2, 0.5, size=int(mask.sum())).astype("float32")
    power = df["Global_active_power"].to_numpy(copy=True)
    power[mask] *= scale
    df["Global_active_power"] = power
    logger.info(
        "synthetic theft injected", extra={"theft_meters": sorted(int(m) for m in theft_meters)}
    )
    return df


def resample_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate readings to hourly means per ``Meter_ID``.

    Output is sorted by (Meter_ID, Datetime) and indexed by ``Datetime``.
    """
    value_cols = [c for c in df.columns if c != "Meter_ID"]
    hourly = (
        df.groupby("Meter_ID")[value_cols]
        .resample("1h")
        .mean(numeric_only=True)
        .reset_index()
        .sort_values(["Meter_ID", "Datetime"], kind="stable")
        .set_index("Datetime")
    )
    float_cols = [c for c in hourly.columns if c != "Meter_ID"]
    hourly[float_cols] = hourly[float_cols].astype("float32")
    logger.info("resampled to hourly", extra={"rows": len(hourly)})
    return hourly
