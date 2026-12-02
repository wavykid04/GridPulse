"""Fit a calibrated detector (plus the rule explainer) on a reference window."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from gridpulse.data.days import MeterDays
from gridpulse.detectors.base import CalibratedDetector, create
from gridpulse.detectors.rules import RulesDetector

logger = logging.getLogger(__name__)

DEFAULT_DETECTOR = "rules"  # best by reports/results.md


@dataclass
class ModelBundle:
    """A trained, self-contained scoring model."""

    detector: CalibratedDetector
    rules: RulesDetector
    params: dict[str, Any] = field(default_factory=dict)
    data_window: dict[str, Any] = field(default_factory=dict)

    @property
    def detector_name(self) -> str:
        return self.detector.name


def describe_window(days: MeterDays) -> dict[str, Any]:
    d = days.dates
    return {
        "start": str(d.min().date()) if len(days) else None,
        "end": str(d.max().date()) if len(days) else None,
        "n_meter_days": len(days),
        "n_valid_meter_days": int(days.valid_days().sum()),
        "n_meters": len(days.meters),
    }


def train(
    days: MeterDays, detector: str = DEFAULT_DETECTOR, params: dict[str, Any] | None = None
) -> ModelBundle:
    params = params or {}
    if int(days.valid_days().sum()) < 10:
        raise ValueError("need at least 10 valid meter-days to train")
    cal = CalibratedDetector.fit(create(detector, **params), days)
    rules = RulesDetector().fit(days)
    bundle = ModelBundle(
        detector=cal,
        rules=rules,
        params={"detector": detector, **params},
        data_window=describe_window(days),
    )
    logger.info("model trained", extra={"detector": detector, **bundle.data_window})
    return bundle
