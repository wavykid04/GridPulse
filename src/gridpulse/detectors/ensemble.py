"""Rank-average ensemble.

Each member is fitted as a :class:`CalibratedDetector`, so its raw score is
mapped to its empirical CDF on the member's own calibration slice (a rank
against normal days). The ensemble score is the mean of those ranks over the
members that produced a score for the row. Using ranks against a fixed
reference (rather than ranks within the scored batch) keeps scores
independent of what else is in the batch.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.detectors.base import CalibratedDetector, Detector, create, register

DEFAULT_MEMBERS = ("ecod", "peer", "forecast", "rules")


def parse_spec(spec: str) -> tuple[str, str | None, float]:
    """``"[-]name[@direction]"`` -> (name, direction or None, sign)."""
    sign = -1.0 if spec.startswith("-") else 1.0
    body = spec.lstrip("-")
    name, _, direction = body.partition("@")
    return name, direction or None, sign


def build(spec: str) -> tuple[Detector, float]:
    name, direction, sign = parse_spec(spec)
    det = create(name, direction=direction) if direction else create(name)
    return det, sign


def rank_average(scores: list[pd.Series], weights: list[float] | None = None) -> pd.Series:
    """(Weighted) mean of calibrated ranks, skipping members without a score."""
    frame = pd.concat(scores, axis=1)
    w = np.ones(frame.shape[1]) if weights is None else np.asarray(weights, dtype="float64")
    vals = frame.to_numpy(dtype="float64")
    present = np.isfinite(vals)
    num = np.where(present, vals, 0.0) @ w
    den = present.astype("float64") @ w
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 0, num / den, np.nan)
    return pd.Series(out, index=frame.index)


@register("ensemble")
class EnsembleDetector(Detector):
    """Members are specs like ``"ecod"``, ``"forecast@under"`` or ``"-autoencoder"``.

    ``weights`` (same order as ``members``) default to equal weights. The
    evaluation fits weights on a validation window carved from the end of
    the training period (see :mod:`gridpulse.eval.validation`).
    """

    description = "Rank-average of calibrated member detectors (optionally weighted)"
    self_calibrating = True

    def __init__(
        self,
        members: tuple[str, ...] | list[str] = DEFAULT_MEMBERS,
        weights: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        self.members = tuple(members)
        if weights is not None and len(weights) != len(self.members):
            raise ValueError("weights must match members")
        self.weights = None if weights is None else [float(x) for x in weights]
        self.fitted: list[CalibratedDetector] = []

    @property
    def context_days(self) -> int:  # type: ignore[override]
        return max(build(m)[0].context_days for m in self.members)

    def fit(self, days: MeterDays) -> EnsembleDetector:
        self.fitted = []
        for spec in self.members:
            det, sign = build(spec)
            self.fitted.append(CalibratedDetector.fit(det, days, sign=sign))
        return self

    def member_scores(self, days: MeterDays) -> dict[str, pd.Series]:
        pairs = zip(self.members, self.fitted, strict=True)
        return {spec: c.score_calibrated(days) for spec, c in pairs}

    def score(self, days: MeterDays) -> pd.Series:
        if not self.fitted:
            raise RuntimeError("detector not fitted")
        out = rank_average(list(self.member_scores(days).values()), self.weights)
        return out.where(days.valid_days()).rename(self.name).astype("float64")
