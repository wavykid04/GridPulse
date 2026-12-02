"""The seven R1-R7 rules as an interpretable detector (weighted, calibrated sum)."""

from __future__ import annotations

import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.detectors.base import Detector, register
from gridpulse.features.calibration import IDENTITY, Bounds, fit_bounds
from gridpulse.features.rules import (
    RULE_NAMES,
    RULES,
    RuleContext,
    compute_raw_rules,
    rule_score,
)


@register("rules")
class RulesDetector(Detector):
    description = "Weighted sum of the seven calibrated heuristic rules R1-R7"
    independent = True
    context_days = 31

    def __init__(self, weights: dict[str, float] | None = None) -> None:
        self.weights = weights
        self.ctx: RuleContext | None = None
        self.bounds: dict[str, Bounds] = {}

    def fit(self, days: MeterDays) -> RulesDetector:
        self.ctx = RuleContext.fit(days)
        raw = compute_raw_rules(days, self.ctx)
        self.bounds = {
            n: fit_bounds(raw[n], r.upper_quantile) if r.calibrate else IDENTITY
            for n, r in RULES.items()
        }
        return self

    def rule_features(self, days: MeterDays) -> pd.DataFrame:
        """Calibrated R1..R7 in [0, 1] (NaN on invalid days)."""
        if self.ctx is None:
            raise RuntimeError("detector not fitted")
        raw = compute_raw_rules(days, self.ctx)
        valid = days.valid_days()
        out = pd.DataFrame(index=days.index)
        for n in RULE_NAMES:
            out[n] = pd.Series(self.bounds[n].apply(raw[n]), index=days.index).where(valid)
        return out

    def score(self, days: MeterDays) -> pd.Series:
        return rule_score(self.rule_features(days), self.weights).rename(self.name)
