"""Daily-profile features scored with PyOD outlier detectors (ECOD, COPOD, IForest).

Features per meter-day use only that meter's energy (kWh) series and its own
history; the R1-R8 rule statistics are appended. Level features are relative
to the meter's own training baseline so that small and large households are
comparable.

ECOD: Li et al., "ECOD: Unsupervised Outlier Detection Using Empirical
Cumulative Distribution Functions", IEEE TKDE 2022.
COPOD: Li et al., "COPOD: Copula-Based Outlier Detection", ICDM 2020.
Isolation Forest: Liu, Ting, Zhou, ICDM 2008 (the previous GridPulse baseline).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.detectors.base import Detector, register
from gridpulse.features.rules import RULE_NAMES, RuleContext, compute_raw_rules, trailing

NIGHT = [*range(0, 12), *range(44, 48)]  # 22:00-05:59
DAY = list(range(12, 44))
ZERO_KWH = 1e-3


def meter_baseline(daily: pd.Series, fitted: dict[str, float]) -> pd.Series:
    """Per-row baseline daily kWh: fitted value, else the meter's median in ``daily``."""
    meters = daily.index.get_level_values("Meter_ID")
    fallback = daily.groupby(level="Meter_ID", sort=False).transform("median")
    base = pd.Series([fitted.get(m, np.nan) for m in meters], index=daily.index, dtype="float64")
    return base.fillna(fallback).replace(0, np.nan)


def daily_features(days: MeterDays, baseline: dict[str, float], ctx: RuleContext) -> pd.DataFrame:
    x = days.kwh.to_numpy(dtype="float64")
    daily = days.daily_kwh()
    valid = days.valid_days()
    base = meter_baseline(daily, baseline)
    with np.errstate(invalid="ignore", divide="ignore", all="ignore"):
        night = np.nanmean(x[:, NIGHT], axis=1)
        day = np.nanmean(x[:, DAY], axis=1)
        mean = np.nanmean(x, axis=1)
        mx = np.nanmax(np.where(np.isfinite(x), x, -np.inf), axis=1)
        n_valid = np.isfinite(x).sum(axis=1)
        zero = (np.where(np.isfinite(x), x, np.inf) < ZERO_KWH).sum(axis=1) / n_valid
        slot_base = (base.to_numpy() / 48)[:, None]
        near_zero = (np.where(np.isfinite(x), x, np.inf) < 0.1 * slot_base).sum(axis=1) / n_valid
        p = np.where(np.isfinite(x), np.clip(x, 0, None), 0.0)
        p = p / p.sum(axis=1, keepdims=True)
        entropy = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=1) / np.log(48)
        trail30 = trailing(daily, 30, "mean", 7)
        feats = pd.DataFrame(
            {
                "level": daily / base,
                "night_day_ratio": night / np.where(day > 0, day, np.nan),
                "zero_share": zero,
                "near_zero_share": near_zero,
                "load_factor": mean / np.where(mx > 0, mx, np.nan),
                "entropy": entropy,
                "change_vs_trailing30": daily / trail30.replace(0, np.nan) - 1,
                "std_over_mean": np.nanstd(x, axis=1) / np.where(mean > 0, mean, np.nan),
            },
            index=days.index,
        )
    raw_rules = compute_raw_rules(days, ctx)
    feats = pd.concat([feats, raw_rules], axis=1)
    return feats.replace([np.inf, -np.inf], np.nan).where(valid, np.nan)


FEATURE_NAMES = [
    "level",
    "night_day_ratio",
    "zero_share",
    "near_zero_share",
    "load_factor",
    "entropy",
    "change_vs_trailing30",
    "std_over_mean",
    *RULE_NAMES,
]


class FeatureDetector(Detector):
    """Daily features + a PyOD model. Subclasses set ``_make_model``."""

    independent = False
    context_days = 31

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.baseline: dict[str, float] = {}
        self.ctx: RuleContext | None = None
        self.medians: pd.Series | None = None
        self.model: Any = None

    def _make_model(self) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def features(self, days: MeterDays) -> pd.DataFrame:
        if self.ctx is None:
            raise RuntimeError("detector not fitted")
        return daily_features(days, self.baseline, self.ctx)[FEATURE_NAMES]

    def fit(self, days: MeterDays) -> FeatureDetector:
        daily = days.daily_kwh()
        self.baseline = daily.groupby(level="Meter_ID").mean().dropna().to_dict()
        self.ctx = RuleContext.fit(days)
        f = self.features(days)
        f = f[days.valid_days().to_numpy()]
        self.medians = f.median().fillna(0.0)
        X = f.fillna(self.medians).to_numpy(dtype="float64")
        self.model = self._make_model()
        self.model.fit(X)
        return self

    def score(self, days: MeterDays) -> pd.Series:
        assert self.medians is not None
        f = self.features(days)
        valid = days.valid_days().to_numpy()
        out = np.full(len(days), np.nan)
        if valid.any():
            X = f[valid].fillna(self.medians).to_numpy(dtype="float64")
            out[valid] = self.model.decision_function(X)
        return self._series(out, days)


@register("ecod")
class ECODDetector(FeatureDetector):
    description = "Daily-profile features scored with ECOD (Li et al. 2022)"

    def _make_model(self) -> Any:
        from pyod.models.ecod import ECOD

        return ECOD()


@register("copod")
class COPODDetector(FeatureDetector):
    description = "Daily-profile features scored with COPOD (Li et al. 2020)"

    def _make_model(self) -> Any:
        from pyod.models.copod import COPOD

        return COPOD()


@register("iforest")
class IForestDetector(FeatureDetector):
    description = "Daily-profile features scored with Isolation Forest (previous baseline)"
    independent = True

    def _make_model(self) -> Any:
        from pyod.models.iforest import IForest

        return IForest(n_estimators=200, random_state=self.random_state, n_jobs=-1)
