"""Score meter-days with a trained model. Nothing is refitted here."""

from __future__ import annotations

import logging

import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.features.rules import RULE_DESCRIPTIONS, RULE_NAMES, rule_score
from gridpulse.model.train import ModelBundle
from gridpulse.scoring.explain import BELOW_THRESHOLD, primary_reason

logger = logging.getLogger(__name__)

CORE_COLUMNS = [
    "Meter_ID",
    "Detector",
    "Detector_Score",
    "Rule_Score",
    "Final_Risk_Score",
    "Primary_Reason",
]
OUTPUT_COLUMNS = CORE_COLUMNS + RULE_NAMES


def score(days: MeterDays, bundle: ModelBundle, threshold: float = 0.95) -> pd.DataFrame:
    """One row per *valid* meter-day (index ``Timestamp`` = day start).

    ``Final_Risk_Score`` is the detector score calibrated to its empirical CDF
    on the training calibration slice, in [0, 1]. Days without enough supply
    (outages / gaps) are not judged and not returned.
    """
    raw = bundle.detector.score(days)
    final = bundle.detector.calibrate(raw)
    rules = bundle.rules.rule_features(days)
    valid = days.valid_days().to_numpy() & final.notna().to_numpy()

    result = pd.DataFrame(index=days.index)
    result["Meter_ID"] = days.index.get_level_values("Meter_ID").astype(str)
    result["Detector"] = bundle.detector_name
    result["Detector_Score"] = raw.astype("float64")
    result["Rule_Score"] = rule_score(rules.fillna(0.0)).astype("float64")
    result["Final_Risk_Score"] = final.astype("float64")
    for name in RULE_NAMES:
        result[name] = rules[name].fillna(0.0).astype("float64")
    result = result[valid]
    result.index = pd.DatetimeIndex(result.index.get_level_values("Date"), name="Timestamp")
    result["Primary_Reason"] = primary_reason(
        result, threshold, RULE_NAMES, RULE_DESCRIPTIONS, bundle.detector_name
    )
    result = result[OUTPUT_COLUMNS]
    n_flagged = int((result["Primary_Reason"] != BELOW_THRESHOLD).sum())
    logger.info(
        "scored",
        extra={
            "rows": len(result),
            "skipped_invalid_days": int((~valid).sum()),
            "flagged": n_flagged,
            "threshold": threshold,
        },
    )
    return result
