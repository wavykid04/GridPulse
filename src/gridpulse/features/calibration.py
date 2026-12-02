"""Fixed affine [0, 1] bounds fitted on a training window and applied unchanged later."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Bounds:
    lo: float
    hi: float

    def apply(self, values: np.ndarray | pd.Series) -> np.ndarray:
        arr = np.asarray(values, dtype="float64")
        if not np.isfinite(self.hi - self.lo) or self.hi <= self.lo:
            return np.zeros(arr.shape, dtype="float64")
        out = (arr - self.lo) / (self.hi - self.lo)
        return np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0)


IDENTITY = Bounds(0.0, 1.0)


def fit_bounds(values: np.ndarray | pd.Series, upper_q: float, lower_q: float = 0.0) -> Bounds:
    arr = np.asarray(values, dtype="float64")
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return Bounds(0.0, 0.0)
    lo, hi = np.quantile(arr, [lower_q, upper_q])
    return Bounds(float(lo), float(hi))
