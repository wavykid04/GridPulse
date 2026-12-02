"""Score new data with a trained model. Nothing is refitted here."""

from __future__ import annotations

import logging

import pandas as pd

from gridpulse.features.build import build_features
from gridpulse.features.rules import RULE_DESCRIPTIONS, RULE_NAMES
from gridpulse.model.train import ModelBundle
from gridpulse.scoring.blend import IF_WEIGHT, RULE_WEIGHT, final_score
from gridpulse.scoring.explain import BELOW_THRESHOLD, primary_reason

logger = logging.getLogger(__name__)

CORE_COLUMNS = [
    "Meter_ID",
    "Isolation_Forest_Score",
    "Rule_Score",
    "Final_Risk_Score",
    "Primary_Reason",
]
OUTPUT_COLUMNS = CORE_COLUMNS + RULE_NAMES


def score(
    df: pd.DataFrame,
    bundle: ModelBundle,
    threshold: float = 0.7,
    if_weight: float = IF_WEIGHT,
    rule_weight: float = RULE_WEIGHT,
    rule_weights: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Return the scored frame (index ``Timestamp``, columns ``OUTPUT_COLUMNS``)."""
    features = build_features(df, bundle.calibration, rule_weights)
    X = features[RULE_NAMES].to_numpy(dtype="float32")
    iso = pd.Series(
        bundle.calibration.apply_if(bundle.anomaly(X)), index=features.index, dtype="float32"
    )

    result = pd.DataFrame(index=features.index)
    result.index.name = "Timestamp"
    result["Meter_ID"] = features["Meter_ID"]
    result["Isolation_Forest_Score"] = iso
    result["Rule_Score"] = features["Rule_Score"]
    result["Final_Risk_Score"] = final_score(iso, features["Rule_Score"], if_weight, rule_weight)
    for name in RULE_NAMES:
        result[name] = features[name]
    result["Primary_Reason"] = primary_reason(result, threshold, RULE_NAMES, RULE_DESCRIPTIONS)
    result = result[OUTPUT_COLUMNS]

    n_flagged = int((result["Primary_Reason"] != BELOW_THRESHOLD).sum())
    logger.info("scored", extra={"rows": len(result), "flagged": n_flagged, "threshold": threshold})
    return result
