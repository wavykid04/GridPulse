"""Forecast-residual detector: one global LightGBM model over all meters.

Each half-hour is predicted from the meter's own lags (same slot 1 and 7 days
earlier, trailing 7-day mean of that slot and of the daily total), calendar
features (slot, weekday, month, Indian public holidays from the ``holidays``
package) and the meter's static training level per slot. Residuals are
made scale-free: a day's score is the relative deviation of the day's total
from the forecast total plus the mean absolute slot error relative to the
mean forecast (absolute residuals would shrink exactly when a thief scales
consumption down).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.data.preprocess import SLOTS_PER_DAY
from gridpulse.detectors.base import Detector, register

FEATURES = [
    "slot",
    "dow",
    "month",
    "holiday",
    "lag1d",
    "lag7d",
    "slot_mean7",
    "daily_mean7",
    "meter_slot_level",
]


def india_holidays(years: list[int]) -> set[pd.Timestamp]:
    import holidays

    try:
        cal = holidays.country_holidays("IN", subdiv="UP", years=years)
    except (NotImplementedError, KeyError):
        cal = holidays.country_holidays("IN", years=years)
    return {pd.Timestamp(d) for d in cal}


class _Frames:
    """Long-format design matrix built from a MeterDays (rows = meter-day-slot)."""

    def __init__(self, days: MeterDays, level: dict[str, np.ndarray]) -> None:
        kwh = days.kwh
        g = kwh.groupby(level="Meter_ID", sort=False)
        lag1 = g.shift(1)
        lag7 = g.shift(7)
        mean7 = g.transform(lambda x: x.shift(1).rolling(7, min_periods=3).mean())
        daily = kwh.mean(axis=1)
        dmean7 = daily.groupby(level="Meter_ID", sort=False).transform(
            lambda x: x.shift(1).rolling(7, min_periods=3).mean()
        )
        meters = days.index.get_level_values("Meter_ID")
        fallback = g.transform("median").to_numpy()
        lvl = (
            np.vstack([level.get(m, np.full(SLOTS_PER_DAY, np.nan)) for m in meters])
            if len(days)
            else np.empty((0, SLOTS_PER_DAY))
        )
        lvl = np.where(np.isfinite(lvl), lvl, fallback)
        dates = days.dates
        hol = india_holidays(sorted({d.year for d in dates})) if len(dates) else set()
        n, s = kwh.shape
        self.n_days = n
        self.y = kwh.to_numpy(dtype="float64").ravel()
        self.X = pd.DataFrame(
            {
                "slot": np.tile(np.arange(s), n),
                "dow": np.repeat(dates.dayofweek.to_numpy(), s),
                "month": np.repeat(dates.month.to_numpy(), s),
                "holiday": np.repeat(np.array([d in hol for d in dates], dtype=int), s),
                "lag1d": lag1.to_numpy(dtype="float64").ravel(),
                "lag7d": lag7.to_numpy(dtype="float64").ravel(),
                "slot_mean7": mean7.to_numpy(dtype="float64").ravel(),
                "daily_mean7": np.repeat(dmean7.to_numpy(dtype="float64"), s),
                "meter_slot_level": lvl.ravel(),
            }
        )
        self.meter = np.repeat(np.asarray(meters, dtype=object), s)


@register("forecast")
class ForecastDetector(Detector):
    description = "LightGBM forecaster (lags + calendar + Indian holidays); residual per day"
    independent = True
    context_days = 14
    directions = ("abs", "under")

    def __init__(
        self, max_train_rows: int = 400_000, random_state: int = 42, direction: str = "abs"
    ) -> None:
        self.set_direction(direction)
        self.max_train_rows = max_train_rows
        self.random_state = random_state
        self.model: Any = None
        self.level: dict[str, np.ndarray] = {}

    def fit(self, days: MeterDays) -> ForecastDetector:
        import lightgbm as lgb

        valid = days.kwh.where(days.valid_days(), np.nan)
        self.level = {
            str(m): g.mean().to_numpy(dtype="float64")
            for m, g in valid.groupby(level="Meter_ID", sort=False)
        }
        fr = _Frames(days, self.level)
        ok = np.isfinite(fr.y)
        idx = np.flatnonzero(ok)
        rng = np.random.default_rng(self.random_state)
        if idx.size > self.max_train_rows:
            idx = np.sort(rng.choice(idx, self.max_train_rows, replace=False))
        self.model = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.9,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.model.fit(fr.X.iloc[idx], fr.y[idx])
        return self

    def score(self, days: MeterDays) -> pd.Series:
        if self.model is None:
            raise RuntimeError("detector not fitted")
        fr = _Frames(days, self.level)
        pred = self.model.predict(fr.X) if len(fr.X) else np.empty((0,))
        y = fr.y.reshape(fr.n_days, SLOTS_PER_DAY)
        p = np.clip(pred.reshape(fr.n_days, SLOTS_PER_DAY), 0, None)
        p = np.where(np.isfinite(y), p, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            n = np.isfinite(y).sum(axis=1)
            sy, sp = np.nansum(y, axis=1), np.nansum(p, axis=1)
            level = np.abs(sp - sy) / np.maximum(sp, 1e-3)
            shape = np.nansum(np.abs(y - p), axis=1) / np.maximum(sp, 1e-3)
            if self.direction == "under":  # actual below forecast scores high
                per_day = np.where(n > 0, (sp - sy) / np.maximum(sp, 1e-3), np.nan)
            else:
                per_day = np.where(n > 0, level + shape, np.nan)
        return self._series(per_day, days).where(days.valid_days())
