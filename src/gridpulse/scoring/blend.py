"""Blend the Isolation Forest and rule scores."""

from __future__ import annotations

import pandas as pd

IF_WEIGHT = 0.6
RULE_WEIGHT = 0.4


def final_score(
    iso_scores: pd.Series,
    rule_scores: pd.Series,
    if_weight: float = IF_WEIGHT,
    rule_weight: float = RULE_WEIGHT,
) -> pd.Series:
    """``if_weight * IF + rule_weight * Rule`` clipped to [0, 1]."""
    if abs(if_weight + rule_weight - 1.0) > 1e-6:
        raise ValueError("if_weight + rule_weight must equal 1")
    blended = (if_weight * iso_scores.astype("float64") + rule_weight * rule_scores.astype("float64"))
    return blended.clip(0, 1).astype("float32").rename("Final_Risk_Score")
