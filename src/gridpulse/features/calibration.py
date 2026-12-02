"""Fixed normalisation fitted at train time and applied unchanged at score time.

The prototype min-max scaled every rule and the Isolation Forest output per
run, so a score of 0.7 meant something different for every upload. Here the
bounds are fitted once on the reference (training) window, persisted with the
model and applied as a fixed affine transform + clip at score time. Scores are
therefore comparable across runs and independent of batch composition.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from gridpulse.features.rules import POWER, RULE_NAMES, RULES


@dataclass(frozen=True)
class Bounds:
    lo: float
    hi: float

    def apply(self, values: np.ndarray | pd.Series) -> np.ndarray:
        arr = np.asarray(values, dtype="float64")
        if not np.isfinite(self.hi - self.lo) or self.hi <= self.lo:
            return np.zeros(arr.shape, dtype="float32")
        out = (arr - self.lo) / (self.hi - self.lo)
        return np.clip(np.nan_to_num(out, nan=0.0), 0.0, 1.0).astype("float32")


IDENTITY = Bounds(0.0, 1.0)


def fit_bounds(values: np.ndarray | pd.Series, upper_q: float, lower_q: float = 0.0) -> Bounds:
    arr = np.asarray(values, dtype="float64")
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return Bounds(0.0, 0.0)
    lo, hi = np.quantile(arr, [lower_q, upper_q])
    return Bounds(float(lo), float(hi))


def fit_hourly_profile(df: pd.DataFrame) -> list[float]:
    """Mean active power per hour of day on the reference window (24 values)."""
    means = df[POWER].groupby(df.index.hour).mean()
    overall = float(df[POWER].mean()) if len(df) else 0.0
    return [float(means.get(h, overall)) if pd.notna(means.get(h)) else overall for h in range(24)]


@dataclass
class Calibration:
    """Everything needed to turn raw statistics into fixed [0, 1] scores."""

    hourly_profile: list[float]
    rule_bounds: dict[str, Bounds]
    if_bounds: Bounds = field(default_factory=lambda: Bounds(0.0, 0.0))

    def apply_rules(self, raw: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=raw.index)
        for name in RULE_NAMES:
            out[name] = self.rule_bounds[name].apply(raw[name].to_numpy())
        return out

    def apply_if(self, anomaly: np.ndarray) -> np.ndarray:
        return self.if_bounds.apply(anomaly)

    def to_dict(self) -> dict[str, Any]:
        return {
            "hourly_profile": self.hourly_profile,
            "rule_bounds": {k: asdict(v) for k, v in self.rule_bounds.items()},
            "if_bounds": asdict(self.if_bounds),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Calibration:
        return cls(
            hourly_profile=[float(x) for x in data["hourly_profile"]],
            rule_bounds={k: Bounds(**v) for k, v in data["rule_bounds"].items()},
            if_bounds=Bounds(**data["if_bounds"]),
        )


def fit_rule_bounds(raw: pd.DataFrame) -> dict[str, Bounds]:
    """Fit per-rule bounds; rules that are already in [0, 1] get the identity."""
    return {
        name: fit_bounds(raw[name], rule.upper_quantile) if rule.calibrate else IDENTITY
        for name, rule in RULES.items()
    }
