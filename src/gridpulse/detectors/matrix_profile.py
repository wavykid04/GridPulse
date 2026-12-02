"""Matrix Profile discords with a one-day window (stumpy, optional extra ``mp``).

For each meter, every one-day (48-slot) subsequence of the scored series is
compared with all one-day subsequences of that meter's training series
(AB-join, non-normalised Euclidean distance so that level changes count).
A day's score is the largest nearest-neighbour distance among subsequences
starting in that day, divided by the meter's typical daily-vector norm.
Subsequences touching outage gaps in the reference are ignored by stumpy;
outage slots in the scored series are imputed with the meter's slot median.

Yeh et al., "Matrix Profile I: All Pairs Similarity Joins for Time Series",
ICDM 2016; Law, "STUMPY", JOSS 2019.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.data.preprocess import SLOTS_PER_DAY
from gridpulse.detectors.base import Detector, register

M = SLOTS_PER_DAY


@register("matrix_profile")
class MatrixProfileDetector(Detector):
    description = "Matrix Profile discords vs own training history, window = 1 day (stumpy)"
    independent = True
    context_days = 1
    directions = ("abs", "under")

    def __init__(self, max_reference_days: int = 180, direction: str = "abs") -> None:
        self.set_direction(direction)
        self.max_reference_days = max_reference_days
        self.reference: dict[str, np.ndarray] = {}
        self.scale: dict[str, float] = {}

    def fit(self, days: MeterDays) -> MatrixProfileDetector:
        import stumpy  # noqa: F401  (fail early if the extra is missing)

        for meter in days.meters:
            sub = days.subset_meters([meter])
            kwh = sub.kwh.iloc[-self.max_reference_days :]
            series = kwh.to_numpy(dtype="float64").ravel()
            if np.isfinite(series).sum() < 2 * M:
                continue
            self.reference[meter] = series
            norms = np.sqrt(np.nansum(kwh.to_numpy() ** 2, axis=1))
            norms = norms[sub.valid_days().to_numpy()[-len(kwh) :]]
            self.scale[meter] = float(np.median(norms)) if norms.size else 1.0
        return self

    def score(self, days: MeterDays) -> pd.Series:
        import stumpy

        out = pd.Series(np.nan, index=days.index, name=self.name)
        filled = days.filled_kwh()
        for meter in days.meters:
            rows = days.index.get_level_values("Meter_ID") == meter
            q = filled[rows].to_numpy(dtype="float64")
            if meter in self.reference:
                ref, scale = self.reference[meter], self.scale[meter]
            else:  # unseen meter: first half of its own data is the reference
                half = max(len(q) // 2, 2)
                ref = days.kwh[rows].to_numpy(dtype="float64")[:half].ravel()
                scale = float(np.median(np.sqrt((q[:half] ** 2).sum(axis=1)))) or 1.0
            if np.isfinite(ref).sum() < 2 * M or len(q) < 1:
                continue
            series = np.concatenate([q.ravel(), q[-1, :1]])  # +1 so the last day has a window
            mp = stumpy.stump(series, M, T_B=ref, ignore_trivial=False, normalize=False)
            dist = mp[:, 0].astype("float64")
            dist[~np.isfinite(dist)] = np.nan
            n_days = len(q)
            padded = np.full(n_days * M, np.nan)
            padded[: min(len(dist), n_days * M)] = dist[: n_days * M]
            daily = np.nanmax(padded.reshape(n_days, M), axis=1) / max(scale, 1e-6)
            if self.direction == "under":  # discord counts only if the day is below usual
                ref_days = ref[: len(ref) // M * M].reshape(-1, M)
                ref_level = float(np.nanmedian(np.nansum(ref_days, axis=1)))
                daily = np.where(q.sum(axis=1) < ref_level, daily, -daily)
            out[rows] = daily
        return out.where(days.valid_days())
