"""Seven heuristic theft rules.

Each rule returns a *raw* statistic per hourly row. Rules whose raw output is
unbounded (``calibrate=True``) are mapped to [0, 1] with bounds fitted once at
train time (see :mod:`gridpulse.features.calibration`); the others already
produce values in [0, 1]. No rule normalises against the batch it is given,
so a row's score does not depend on which other rows are scored with it,
provided each meter's full history is present.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from gridpulse.data.preprocess import NEGATIVE_FLAG_COL

POWER = "Global_active_power"
NIGHT_HOURS = (1, 2, 3, 4, 5)

RuleFn = Callable[[pd.DataFrame, Sequence[float]], pd.Series]


def _by_meter(df: pd.DataFrame, col: str = POWER) -> pd.core.groupby.SeriesGroupBy:
    return df.groupby("Meter_ID", sort=False)[col]


def rule_sudden_drop(
    df: pd.DataFrame, profile: Sequence[float], window_hours: int = 24
) -> pd.Series:
    """R1: drop of the current reading below the trailing 24 h mean (kW)."""
    gap = _by_meter(df).transform(
        lambda x: x.shift(1).rolling(window_hours, min_periods=1).mean() - x
    )
    return gap.clip(lower=0).fillna(0)


def rule_irregular_tou(df: pd.DataFrame, profile: Sequence[float]) -> pd.Series:
    """R2: rolling 7-day variance of 1-5 AM consumption."""
    night = pd.Series(df.index.hour.isin(NIGHT_HOURS), index=df.index)
    masked = df[POWER].where(night)
    var = masked.groupby(df["Meter_ID"], sort=False).transform(
        lambda x: x.rolling(window=7 * 24, min_periods=1).var()
    )
    return var.fillna(0)


def rule_flat_readings(
    df: pd.DataFrame, profile: Sequence[float], window: int = 24, tol: float = 1e-4
) -> pd.Series:
    """R3: share of near-identical consecutive readings in the last 24 h (0-1)."""
    flat = _by_meter(df).transform(
        lambda x: (x.diff().abs() < tol).astype("float32").rolling(window, min_periods=1).mean()
    )
    return flat.fillna(0).clip(0, 1)


def rule_negative_reset(df: pd.DataFrame, profile: Sequence[float]) -> pd.Series:
    """R4: a raw negative reading occurred in the last 24 h (0 or 1).

    Reads the flag captured before physical clipping; falls back to the power
    column for unclipped input.
    """
    if NEGATIVE_FLAG_COL in df.columns:
        flag = (df[NEGATIVE_FLAG_COL].fillna(0) > 0).astype("float32")
    else:
        flag = (df[POWER] < 0).astype("float32")
    out = flag.groupby(df["Meter_ID"], sort=False).transform(
        lambda x: x.rolling(24, min_periods=1).max()
    )
    return out.fillna(0).clip(0, 1)


def rule_vi_mismatch(df: pd.DataFrame, profile: Sequence[float], window: int = 24) -> pd.Series:
    """R5: (1 - rolling corr(V*I, P)) / 2, in [0, 1]."""
    vi = (df["Voltage"] * df["Global_intensity"]).astype("float64").to_numpy()
    power = df[POWER].astype("float64").to_numpy()
    out = np.zeros(len(df), dtype="float32")
    meters = df["Meter_ID"].to_numpy()
    for m in pd.unique(meters):
        pos = np.flatnonzero(meters == m)
        corr = pd.Series(vi[pos]).rolling(window, min_periods=3).corr(pd.Series(power[pos]))
        out[pos] = ((1 - corr) / 2).clip(0, 1).fillna(0).to_numpy(dtype="float32")
    return pd.Series(out, index=df.index)


def rule_peer_comparison(df: pd.DataFrame, profile: Sequence[float]) -> pd.Series:
    """R6: absolute deviation from the reference hour-of-day profile (kW).

    The profile is fitted on the training window, not on the scored batch.
    """
    ref = np.asarray(profile, dtype="float64")[df.index.hour.to_numpy()]
    return (df[POWER].astype("float64") - ref).abs().fillna(0)


def rule_sudden_pattern_change(
    df: pd.DataFrame, profile: Sequence[float], window: int = 168
) -> pd.Series:
    """R7: absolute rolling 7-day Z-score of consumption."""

    def _z(x: pd.Series) -> pd.Series:
        mu = x.rolling(window, min_periods=24).mean()
        sig = x.rolling(window, min_periods=24).std().replace(0, np.nan)
        return ((x - mu) / sig).abs()

    return _by_meter(df).transform(_z).fillna(0)


@dataclass(frozen=True)
class Rule:
    name: str
    fn: RuleFn
    weight: float
    description: str
    calibrate: bool
    upper_quantile: float = 0.995


RULES: dict[str, Rule] = {
    r.name: r
    for r in [
        Rule(
            "R1_sudden_drop",
            rule_sudden_drop,
            0.20,
            "Sudden consumption drop (possible bypass)",
            True,
        ),
        Rule(
            "R2_irregular_tou",
            rule_irregular_tou,
            0.10,
            "Unusual activity during low-usage hours (1-5 AM)",
            True,
        ),
        Rule("R3_flat_readings", rule_flat_readings, 0.15, "Flat/stuck meter readings", False),
        Rule(
            "R4_negative_reset",
            rule_negative_reset,
            0.20,
            "Non-physical/negative readings (meter tampering)",
            False,
        ),
        Rule(
            "R5_vi_mismatch",
            rule_vi_mismatch,
            0.15,
            "Voltage x Current vs Active Power mismatch",
            False,
        ),
        Rule(
            "R6_peer_comparison",
            rule_peer_comparison,
            0.10,
            "Abnormal deviation from peer-group usage",
            True,
        ),
        Rule(
            "R7_pattern_change",
            rule_sudden_pattern_change,
            0.10,
            "Sudden consumption pattern change (Z-score anomaly)",
            True,
            0.99,
        ),
    ]
}

RULE_NAMES: list[str] = list(RULES)
RULE_WEIGHTS: dict[str, float] = {n: r.weight for n, r in RULES.items()}
RULE_DESCRIPTIONS: dict[str, str] = {n: r.description for n, r in RULES.items()}


def compute_raw_rules(df: pd.DataFrame, profile: Sequence[float]) -> pd.DataFrame:
    """Evaluate every rule and return raw statistics (float64) aligned to ``df``."""
    raw = pd.DataFrame(index=df.index)
    for name, rule in RULES.items():
        raw[name] = rule.fn(df, profile).to_numpy(dtype="float64")
    return raw


def rule_score(features: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
    """Weighted sum of calibrated rule scores. Weights must sum to 1."""
    weights = weights or RULE_WEIGHTS
    w = np.array([weights[n] for n in RULE_NAMES], dtype="float64")
    if abs(w.sum() - 1.0) > 1e-6:
        raise ValueError("rule weights must sum to 1")
    rs = features[RULE_NAMES].to_numpy(dtype="float64") @ w
    return pd.Series(np.clip(np.nan_to_num(rs), 0, 1).astype("float32"), index=features.index)
