"""Sanity floors every real detector must beat."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.detectors.base import Detector, register
from gridpulse.features.rules import trailing


@register("random")
class RandomDetector(Detector):
    """Deterministic pseudo-random score per (meter, date, seed)."""

    description = "Random score (chance floor)"
    independent = True
    context_days = 0

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def fit(self, days: MeterDays) -> RandomDetector:
        return self

    def score(self, days: MeterDays) -> pd.Series:
        vals = [
            int.from_bytes(
                hashlib.blake2b(f"{self.seed}|{m}|{d:%Y-%m-%d}".encode(), digest_size=8).digest(),
                "big",
            )
            / 2**64
            for m, d in days.index
        ]
        return self._series(np.asarray(vals), days).where(days.valid_days())


@register("drop30")
class Drop30Detector(Detector):
    """Relative drop of daily kWh below the meter's trailing 30-day mean."""

    description = "% consumption drop vs trailing 30 days"
    independent = True
    context_days = 31

    def fit(self, days: MeterDays) -> Drop30Detector:
        return self

    def score(self, days: MeterDays) -> pd.Series:
        daily = days.daily_kwh()
        base = trailing(daily, 30, "mean", 7).replace(0, np.nan)
        return ((base - daily) / base).rename(self.name)
