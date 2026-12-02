"""Assemble the calibrated rule feature matrix."""

from __future__ import annotations

import pandas as pd

from gridpulse.features.calibration import Calibration
from gridpulse.features.rules import RULE_NAMES, compute_raw_rules, rule_score


def build_features(
    df: pd.DataFrame, calibration: Calibration, weights: dict[str, float] | None = None
) -> pd.DataFrame:
    """Return ``Meter_ID``, calibrated ``R1..R7`` and ``Rule_Score`` for ``df``."""
    raw = compute_raw_rules(df, calibration.hourly_profile)
    features = calibration.apply_rules(raw)
    features.insert(0, "Meter_ID", df["Meter_ID"].to_numpy())
    features["Rule_Score"] = rule_score(features[RULE_NAMES], weights)
    return features
