"""Rank-average ensemble.

Each member is fitted as a :class:`CalibratedDetector`, so its raw score is
mapped to its empirical CDF on the member's own calibration slice (a rank
against normal days). The ensemble score is the mean of those ranks over the
members that produced a score for the row. Using ranks against a fixed
reference (rather than ranks within the scored batch) keeps scores
independent of what else is in the batch.
"""

from __future__ import annotations

import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.detectors.base import CalibratedDetector, Detector, create, register

DEFAULT_MEMBERS = ("ecod", "peer", "forecast", "rules")


def rank_average(scores: list[pd.Series]) -> pd.Series:
    frame = pd.concat(scores, axis=1)
    return frame.mean(axis=1, skipna=True).where(frame.notna().any(axis=1))


@register("ensemble")
class EnsembleDetector(Detector):
    description = "Rank-average of calibrated member detectors"
    self_calibrating = True

    def __init__(self, members: tuple[str, ...] | list[str] = DEFAULT_MEMBERS) -> None:
        self.members = tuple(members)
        self.fitted: list[CalibratedDetector] = []

    @property
    def context_days(self) -> int:  # type: ignore[override]
        return max(create(m).context_days for m in self.members)

    def fit(self, days: MeterDays) -> EnsembleDetector:
        self.fitted = [CalibratedDetector.fit(create(m), days) for m in self.members]
        return self

    def member_scores(self, days: MeterDays) -> dict[str, pd.Series]:
        return {c.name: c.score_calibrated(days) for c in self.fitted}

    def score(self, days: MeterDays) -> pd.Series:
        if not self.fitted:
            raise RuntimeError("detector not fitted")
        out = rank_average(list(self.member_scores(days).values()))
        return out.where(days.valid_days()).rename(self.name).astype("float64")
