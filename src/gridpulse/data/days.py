"""Meter-day matrix: one row per (meter, calendar day), one column per half-hour slot.

Every detector consumes a :class:`MeterDays`. Rows cover a contiguous daily
range per meter (missing days are all-NaN rows) so that trailing windows over
rows are trailing windows over calendar days.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from gridpulse.data.preprocess import SLOT_MINUTES, SLOTS_PER_DAY

SLOTS = list(range(SLOTS_PER_DAY))
MIN_VALID_SLOTS = int(np.ceil(0.8 * SLOTS_PER_DAY))
INDEX_NAMES = ["Meter_ID", "Date"]


@dataclass
class MeterDays:
    kwh: pd.DataFrame  # (Meter_ID, Date) x 48 slots, NaN = missing / outage
    voltage: pd.DataFrame
    current: pd.DataFrame
    outage: pd.Series  # outage readings per day
    negative: pd.Series  # raw negative readings per day

    # ------------------------------------------------------------------ build
    @classmethod
    def from_halfhourly(cls, hh: pd.DataFrame) -> MeterDays:
        df = hh.copy()
        ts = pd.to_datetime(df["Timestamp"])
        df["Date"] = ts.dt.normalize()
        df["slot"] = (ts.dt.hour * 60 + ts.dt.minute) // SLOT_MINUTES
        df["Meter_ID"] = df["Meter_ID"].astype(str)
        keyed = df.set_index(["Meter_ID", "Date", "slot"])

        full = _full_index(df)

        def wide(col: str) -> pd.DataFrame:
            w = keyed[col].unstack("slot").reindex(columns=SLOTS).reindex(full)
            w.columns = SLOTS
            return w.astype("float64")

        per_day = df.groupby(["Meter_ID", "Date"])
        outage = per_day["n_outage"].sum().reindex(full).fillna(0).astype("float64")
        negative = per_day["n_negative"].sum().reindex(full).fillna(0).astype("float64")
        return cls(
            kwh=wide("kWh"),
            voltage=wide("Voltage"),
            current=wide("Current"),
            outage=outage,
            negative=negative,
        )

    # ------------------------------------------------------------- accessors
    @property
    def index(self) -> pd.MultiIndex:
        idx = self.kwh.index
        assert isinstance(idx, pd.MultiIndex)
        return idx

    @property
    def meters(self) -> list[str]:
        return list(pd.unique(self.index.get_level_values("Meter_ID")))

    @property
    def dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self.index.get_level_values("Date"))

    def __len__(self) -> int:
        return len(self.kwh)

    def valid_slots(self) -> pd.Series:
        return self.kwh.notna().sum(axis=1)

    def valid_days(self) -> pd.Series:
        """Boolean per row: enough half-hours with supply to judge the day."""
        return self.valid_slots() >= MIN_VALID_SLOTS

    def daily_kwh(self) -> pd.Series:
        """Daily energy (valid-slot mean x 48); NaN on days that are not valid."""
        total = self.kwh.mean(axis=1) * SLOTS_PER_DAY
        return total.where(self.valid_days())

    def filled_kwh(self) -> pd.DataFrame:
        """kWh with missing slots imputed by the meter's median for that slot.

        Only for detectors that need complete vectors; outage slots are never
        imputed as zero.
        """
        med = self.kwh.groupby(level="Meter_ID", sort=False).transform("median")
        return self.kwh.fillna(med).fillna(0.0)

    # ------------------------------------------------------------- selection
    def take(self, mask: np.ndarray | pd.Series) -> MeterDays:
        m = np.asarray(mask, dtype=bool)
        return MeterDays(
            kwh=self.kwh[m],
            voltage=self.voltage[m],
            current=self.current[m],
            outage=self.outage[m],
            negative=self.negative[m],
        )

    def subset_meters(self, meters: Iterable[str]) -> MeterDays:
        keep = set(meters)
        return self.take(self.index.get_level_values("Meter_ID").isin(keep))

    def between(self, start: pd.Timestamp | None, end: pd.Timestamp | None) -> MeterDays:
        """Rows with start <= Date < end (either bound may be None)."""
        d = self.dates
        m = np.ones(len(self), dtype=bool)
        if start is not None:
            m &= d >= pd.Timestamp(start)
        if end is not None:
            m &= d < pd.Timestamp(end)
        return self.take(m)

    def with_values(self, kwh: pd.DataFrame, current: pd.DataFrame | None = None) -> MeterDays:
        return replace(self, kwh=kwh, current=self.current if current is None else current)

    def series(self, meter: str) -> np.ndarray:
        """Flattened half-hourly kWh series of one meter (NaN kept)."""
        out: np.ndarray = self.kwh.xs(meter, level="Meter_ID").to_numpy(dtype="float64").ravel()
        return out


def _full_index(df: pd.DataFrame) -> pd.MultiIndex:
    tuples: list[tuple[str, pd.Timestamp]] = []
    for meter, dates in df.groupby("Meter_ID", sort=True)["Date"]:
        rng = pd.date_range(dates.min(), dates.max(), freq="D")
        tuples.extend((str(meter), d) for d in rng)
    return pd.MultiIndex.from_tuples(tuples, names=INDEX_NAMES)


def drop_sparse_meters(days: MeterDays, min_valid_days: int) -> tuple[MeterDays, dict[str, int]]:
    """Remove meters with fewer than ``min_valid_days`` valid days; return counts."""
    counts = days.valid_days().groupby(level="Meter_ID", sort=False).sum()
    keep = counts[counts >= min_valid_days].index
    report = {
        "meters_total": len(counts),
        "meters_kept": len(keep),
        "meters_dropped": len(counts) - len(keep),
    }
    return days.subset_meters(keep), report
