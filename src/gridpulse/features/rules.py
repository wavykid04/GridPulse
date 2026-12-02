"""Eight interpretable theft rules (R1-R8), evaluated per meter-day.

R1-R7 are the original hourly heuristics re-expressed on half-hourly data
aggregated to days; R8 compares the day's shape with the meter's own
usual shape. Each returns a raw statistic per meter-day; unbounded
ones (``calibrate=True``) are mapped to [0, 1] with bounds fitted on the
training window. Trailing baselines use only *previous* days of the same
meter. Days that are not valid (too many outage/missing slots) get NaN.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.data.preprocess import SLOT_MINUTES

NIGHT_SLOTS = list(range(2, 12))  # 01:00-05:59
FLAT_TOL_KWH = 1e-3

RuleFn = Callable[[MeterDays, "RuleContext"], pd.Series]


@dataclass
class RuleContext:
    """Fitted reference state shared by the rules."""

    profile: np.ndarray  # mean normalised 48-slot load shape on the training window

    @classmethod
    def fit(cls, days: MeterDays) -> RuleContext:
        shape = normalised_shape(days)[days.valid_days().to_numpy()]
        prof = np.nanmean(shape, axis=0) if len(shape) else np.full(48, 1 / 48)
        return cls(profile=np.nan_to_num(prof, nan=1 / 48))


def normalised_shape(days: MeterDays) -> np.ndarray:
    x = days.kwh.to_numpy(dtype="float64")
    total = np.nansum(x, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, x / total, np.nan)


def _by_meter(s: pd.Series) -> pd.core.groupby.SeriesGroupBy:
    return s.groupby(level="Meter_ID", sort=False)


def trailing(s: pd.Series, window: int, stat: str = "mean", min_periods: int = 3) -> pd.Series:
    """Statistic over the previous ``window`` days of the same meter (excludes today)."""
    out = _by_meter(s).transform(
        lambda x: getattr(x.shift(1).rolling(window, min_periods=min_periods), stat)()
    )
    return out


def rule_sudden_drop(days: MeterDays, ctx: RuleContext) -> pd.Series:
    """R1: relative drop of daily energy below the trailing 7-day mean (0-1)."""
    daily = days.daily_kwh()
    base = trailing(daily, 7)
    with np.errstate(invalid="ignore", divide="ignore"):
        drop = (base - daily) / base
    return drop.clip(0, 1)


def rule_irregular_tou(days: MeterDays, ctx: RuleContext) -> pd.Series:
    """R2: 7-day rolling std of the share of energy used 01:00-05:59."""
    night = days.kwh[NIGHT_SLOTS].sum(axis=1, min_count=1)
    total = days.kwh.sum(axis=1, min_count=1)
    share = (night / total.where(total > 0)).where(days.valid_days())
    return _by_meter(share).transform(lambda x: x.rolling(7, min_periods=3).std())


def rule_flat_readings(days: MeterDays, ctx: RuleContext) -> pd.Series:
    """R3: share of consecutive half-hours with (near) identical energy (0-1)."""
    x = days.kwh.to_numpy(dtype="float64")
    d = np.abs(np.diff(x, axis=1))
    valid = np.isfinite(d)
    flat = (d < FLAT_TOL_KWH) & valid
    with np.errstate(invalid="ignore", divide="ignore"):
        share = flat.sum(axis=1) / valid.sum(axis=1)
    return pd.Series(share, index=days.index)


def rule_negative_reset(days: MeterDays, ctx: RuleContext) -> pd.Series:
    """R4: a raw negative energy reading occurred that day (0 or 1)."""
    return (days.negative > 0).astype("float64")


def rule_vi_mismatch(days: MeterDays, ctx: RuleContext) -> pd.Series:
    """R5: (1 - corr(V*I, energy)) / 2 across the day's half-hours, in [0, 1]."""
    vi = (days.voltage * days.current).to_numpy(dtype="float64") * (SLOT_MINUTES / 60) / 1000
    e = days.kwh.to_numpy(dtype="float64")
    mask = np.isfinite(vi) & np.isfinite(e)
    n = mask.sum(axis=1)
    vi0 = np.where(mask, vi, 0.0)
    e0 = np.where(mask, e, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mv = vi0.sum(axis=1) / n
        me = e0.sum(axis=1) / n
        dv = np.where(mask, vi - mv[:, None], 0.0)
        de = np.where(mask, e - me[:, None], 0.0)
        corr = (dv * de).sum(axis=1) / np.sqrt((dv**2).sum(axis=1) * (de**2).sum(axis=1))
    out = np.clip((1 - corr) / 2, 0, 1)
    out = np.where(n >= 3, np.nan_to_num(out, nan=0.0), np.nan)
    return pd.Series(out, index=days.index)


def rule_peer_comparison(days: MeterDays, ctx: RuleContext) -> pd.Series:
    """R6: L1 distance of the day's load shape from the training reference shape."""
    shape = normalised_shape(days)
    dist = np.nansum(np.abs(shape - ctx.profile[None, :]), axis=1)
    return pd.Series(dist, index=days.index).where(days.valid_days())


def rule_pattern_change(days: MeterDays, ctx: RuleContext) -> pd.Series:
    """R7: |z-score| of daily energy against the trailing 30 days of the meter."""
    daily = days.daily_kwh()
    mu = trailing(daily, 30, "mean", 7)
    sd = trailing(daily, 30, "std", 7).replace(0, np.nan)
    return ((daily - mu) / sd).abs()


def rule_profile_mismatch(days: MeterDays, ctx: RuleContext) -> pd.Series:
    """R8: (1 - corr(today's shape, own trailing 30-day mean shape)) / 2, in [0, 1].

    Catches re-ordered profiles such as a day/night swap (Jokar f6), which
    leave the daily total untouched. The baseline is the meter's *own* usual
    half-hourly shape over the previous 30 days, so it needs no fitting.
    """
    shape = pd.DataFrame(normalised_shape(days), index=days.index)
    shape = shape.where(days.valid_days(), np.nan)
    base = shape.groupby(level="Meter_ID", sort=False).transform(
        lambda x: x.shift(1).rolling(30, min_periods=7).mean()
    )
    a = shape.to_numpy(dtype="float64")
    b = base.to_numpy(dtype="float64")
    mask = np.isfinite(a) & np.isfinite(b)
    n = mask.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        a0 = np.where(mask, a, 0.0)
        b0 = np.where(mask, b, 0.0)
        da = np.where(mask, a - (a0.sum(axis=1) / n)[:, None], 0.0)
        db = np.where(mask, b - (b0.sum(axis=1) / n)[:, None], 0.0)
        corr = (da * db).sum(axis=1) / np.sqrt((da**2).sum(axis=1) * (db**2).sum(axis=1))
    out = np.where(n >= 24, np.clip((1 - np.nan_to_num(corr, nan=1.0)) / 2, 0, 1), np.nan)
    return pd.Series(out, index=days.index)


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
        Rule("R1_sudden_drop", rule_sudden_drop, 0.20, "Sudden drop vs own last 7 days", False),
        Rule(
            "R2_irregular_tou",
            rule_irregular_tou,
            0.10,
            "Irregular night-time (01-06h) usage share",
            True,
        ),
        Rule("R3_flat_readings", rule_flat_readings, 0.10, "Flat/stuck half-hour readings", False),
        Rule(
            "R4_negative_reset",
            rule_negative_reset,
            0.15,
            "Non-physical/negative readings (meter tampering)",
            False,
        ),
        Rule(
            "R5_vi_mismatch",
            rule_vi_mismatch,
            0.15,
            "Voltage x Current vs energy mismatch",
            False,
        ),
        Rule(
            "R6_peer_comparison",
            rule_peer_comparison,
            0.10,
            "Load shape far from the reference shape",
            True,
        ),
        Rule(
            "R7_pattern_change",
            rule_pattern_change,
            0.10,
            "Daily energy z-score vs own last 30 days",
            True,
            0.99,
        ),
        Rule(
            "R8_profile_mismatch",
            rule_profile_mismatch,
            0.10,
            "Daily profile unlike own usual shape (e.g. day/night swap)",
            True,
        ),
    ]
}

RULE_NAMES: list[str] = list(RULES)
RULE_WEIGHTS: dict[str, float] = {n: r.weight for n, r in RULES.items()}
RULE_DESCRIPTIONS: dict[str, str] = {n: r.description for n, r in RULES.items()}


def compute_raw_rules(days: MeterDays, ctx: RuleContext) -> pd.DataFrame:
    """Raw rule statistics per meter-day (NaN on invalid days)."""
    valid = days.valid_days()
    raw = pd.DataFrame(index=days.index)
    for name, rule in RULES.items():
        raw[name] = rule.fn(days, ctx).astype("float64").where(valid)
    return raw


def rule_score(features: pd.DataFrame, weights: dict[str, float] | None = None) -> pd.Series:
    """Weighted sum of calibrated rule scores. Weights must sum to 1."""
    weights = weights or RULE_WEIGHTS
    w = np.array([weights[n] for n in RULE_NAMES], dtype="float64")
    if abs(w.sum() - 1.0) > 1e-6:
        raise ValueError("rule weights must sum to 1")
    rs = features[RULE_NAMES].to_numpy(dtype="float64") @ w
    return pd.Series(np.clip(rs, 0, 1), index=features.index, name="Rule_Score")
