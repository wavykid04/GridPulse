"""Small synthetic smart-meter fixtures. No real CEEW data and no network in tests."""

import numpy as np
import pandas as pd
import pytest

from gridpulse.data.days import MeterDays
from gridpulse.data.preprocess import resample_halfhourly


def make_readings(
    n_meters=8,
    n_days=70,
    freq_min=30,
    start="2024-01-01",
    seed=0,
    theft_meter=None,
    theft_from_day=None,
    theft_alpha=0.2,
    outage_days=(),
):
    """Long-format readings: meter_id, timestamp, kWh, voltage, current.

    Every meter has a diurnal profile with an evening peak; ``theft_meter``
    has its energy (and current) scaled by ``theft_alpha`` from
    ``theft_from_day`` on; ``outage_days`` get voltage 0 for 20 hours.
    """
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n_days * 24 * 60 // freq_min, freq=f"{freq_min}min")
    hours = ts.hour.to_numpy() + ts.minute.to_numpy() / 60
    frames = []
    for m in range(n_meters):
        level = 0.5 + 0.15 * m
        shape = 0.4 + np.exp(-((hours - 20) ** 2) / 6) + 0.5 * np.exp(-((hours - 8) ** 2) / 4)
        kwh = level * shape * freq_min / 30 * (1 + rng.normal(0, 0.12, len(ts)))
        kwh = np.clip(kwh, 0.001, None)
        volt = 230 + rng.normal(0, 4, len(ts))
        meter = f"MT{m:02d}"
        day = (ts - ts[0]).days.to_numpy()
        if theft_meter == meter and theft_from_day is not None:
            kwh = np.where(day >= theft_from_day, kwh * theft_alpha, kwh)
        for d in outage_days:
            sel = (day == d) & (ts.hour.to_numpy() < 20)
            volt = np.where(sel, 0.0, volt)
            kwh = np.where(sel, 0.0, kwh)
        current = kwh * 1000 / (freq_min / 60) / np.where(volt > 0, volt, np.inf) * 1.05
        frames.append(
            pd.DataFrame(
                {
                    "meter_id": meter,
                    "timestamp": ts,
                    "kWh": kwh.round(5),
                    "voltage": volt.round(2),
                    "current": current.round(4),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def to_days(readings):
    hh = resample_halfhourly(
        readings.rename(
            columns={
                "meter_id": "Meter_ID",
                "timestamp": "Timestamp",
                "voltage": "Voltage",
                "current": "Current",
            }
        )
    )
    return MeterDays.from_halfhourly(hh)


@pytest.fixture(scope="session")
def readings():
    return make_readings(theft_meter="MT03", theft_from_day=55)


@pytest.fixture(scope="session")
def days(readings):
    return to_days(readings)


@pytest.fixture(scope="session")
def train_days(days):
    return days.between(None, pd.Timestamp("2024-02-15"))


def write_ceew_file(path, n_meters=2, n_days=3, seed=1):
    """A tiny file in the raw CEEW 3-minute format."""
    r = make_readings(n_meters=n_meters, n_days=n_days, freq_min=3, seed=seed)
    df = pd.DataFrame(
        {
            "x_Timestamp": r["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "t_kWh": r["kWh"],
            "z_Avg Voltage (Volt)": r["voltage"],
            "z_Avg Current (Amp)": r["current"],
            "y_Freq (Hz)": 50.0,
            "meter": r["meter_id"],
        }
    )
    df.to_csv(path, index=False)
    return path
