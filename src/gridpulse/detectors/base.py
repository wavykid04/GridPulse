"""Common detector interface, registry and score calibration.

Every detector is unsupervised and works on a :class:`~gridpulse.data.days.MeterDays`:

* ``fit(days)`` learns from a (presumed mostly normal) training window;
* ``score(days)`` returns one float per meter-day row, higher = more
  anomalous. ``NaN`` means "cannot judge" (e.g. not enough valid slots).

``score`` receives each meter's history before the window of interest, so
detectors can use trailing baselines. ``context_days`` declares how much
history a detector actually needs, which lets the evaluation trim inputs.
``independent`` declares that a row's score depends only on that meter's own
data and the fitted state (not on other meters in the batch), which lets the
evaluation rescore only the meters it changed.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays

logger = logging.getLogger(__name__)

CAL_FRACTION = 0.2
MAX_REFERENCE = 5000


class Detector(ABC):
    name: ClassVar[str] = "detector"
    description: ClassVar[str] = ""
    independent: ClassVar[bool] = False
    context_days: ClassVar[int] = 60
    self_calibrating: ClassVar[bool] = False
    # Supported score directions. "abs": any deviation is anomalous (default).
    # "under": only consumption *below* what the detector expected scores high,
    # which is the domain-appropriate direction for theft by under-registration.
    directions: ClassVar[tuple[str, ...]] = ("abs",)
    direction: str = "abs"

    def set_direction(self, direction: str) -> None:
        if direction not in self.directions:
            raise ValueError(f"{self.name} supports directions {self.directions}")
        self.direction = direction

    @abstractmethod
    def fit(self, days: MeterDays) -> Detector: ...

    @abstractmethod
    def score(self, days: MeterDays) -> pd.Series: ...

    def _series(self, values: np.ndarray | pd.Series, days: MeterDays) -> pd.Series:
        return pd.Series(np.asarray(values, dtype="float64"), index=days.index, name=self.name)


_REGISTRY: dict[str, Callable[..., Detector]] = {}


def register(name: str) -> Callable[[type[Detector]], type[Detector]]:
    def deco(cls: type[Detector]) -> type[Detector]:
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return deco


def registered() -> list[str]:
    _import_all()
    return sorted(_REGISTRY)


def create(name: str, **params: Any) -> Detector:
    _import_all()
    try:
        factory = _REGISTRY[name]
    except KeyError:
        raise ValueError(f"unknown detector {name!r}; choose from {sorted(_REGISTRY)}") from None
    return factory(**params)


def _import_all() -> None:
    # Side-effect imports populate the registry; optional heavy deps are
    # imported lazily inside the detectors themselves.
    from gridpulse.detectors import (  # noqa: F401
        autoencoder,
        baselines,
        chronos,
        ensemble,
        features,
        forecast,
        matrix_profile,
        peer,
        rules,
    )


def split_dates(days: MeterDays, cal_fraction: float = CAL_FRACTION) -> pd.Timestamp:
    """First date of the calibration slice (the last ``cal_fraction`` of dates)."""
    dates = np.sort(days.dates.unique())
    if len(dates) < 2:
        raise ValueError("need at least two distinct days to fit")
    cut = int(np.floor(len(dates) * (1 - cal_fraction)))
    cut = min(max(cut, 1), len(dates) - 1)
    return pd.Timestamp(dates[cut])


class CalibratedDetector:
    """A fitted detector plus the reference distribution of its scores.

    The training window is split by date: the detector is fitted on the first
    80 %, and its scores on the last 20 % (valid days only) become the
    reference. ``calibrate`` maps a raw score to its empirical CDF value in
    that reference, so ``Final_Risk_Score`` is in [0, 1], comparable across
    detectors and runs, and roughly "share of normal days scoring lower".
    """

    def __init__(self, detector: Detector, reference: np.ndarray, sign: float = 1.0) -> None:
        self.detector = detector
        self.reference = np.sort(np.asarray(reference, dtype="float64"))
        self.sign = sign

    @property
    def name(self) -> str:
        return self.detector.name

    @classmethod
    def fit(
        cls,
        detector: Detector,
        days: MeterDays,
        cal_fraction: float = CAL_FRACTION,
        sign: float = 1.0,
    ) -> CalibratedDetector:
        """``sign=-1`` flips the score orientation (chosen on validation, see eval)."""
        cal_start = split_dates(days, cal_fraction)
        fit_days = days if detector.self_calibrating else days.between(None, cal_start)
        detector.fit(fit_days)
        raw = sign * detector.score(days)
        in_cal = (days.dates >= cal_start) & days.valid_days().to_numpy()
        ref = raw.to_numpy()[in_cal]
        ref = ref[np.isfinite(ref)]
        if ref.size == 0:
            ref = raw.to_numpy()[np.isfinite(raw.to_numpy())]
        if ref.size == 0:
            ref = np.zeros(1)
        if ref.size > MAX_REFERENCE:
            ref = np.quantile(ref, np.linspace(0, 1, MAX_REFERENCE))
        logger.info(
            "detector fitted", extra={"detector": detector.name, "reference_size": int(ref.size)}
        )
        return cls(detector, ref, sign)

    def score(self, days: MeterDays) -> pd.Series:
        return getattr(self, "sign", 1.0) * self.detector.score(days)

    def calibrate(self, raw: pd.Series) -> pd.Series:
        values = raw.to_numpy(dtype="float64")
        cdf = np.searchsorted(self.reference, values, side="right") / len(self.reference)
        cdf = np.where(np.isfinite(values), cdf, np.nan)
        return pd.Series(cdf, index=raw.index, name=raw.name)

    def score_calibrated(self, days: MeterDays) -> pd.Series:
        return self.calibrate(self.score(days))
