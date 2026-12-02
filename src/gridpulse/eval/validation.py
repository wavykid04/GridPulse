"""Validation window carved from the end of the training period.

Every choice that is made by looking at injected-theft performance is made
here, never on the evaluation window:

* score **orientation** per detector: the direction ("abs" = any deviation,
  "under" = only consumption below expectation, for detectors that support
  it) and the sign (+1 / -1);
* **ensemble weights**: w_i = max(0, val PR-AUC_i - val PR-AUC_random), and a
  top-3 selection by validation PR-AUC.

Protocol: detectors are fitted on the training period *before* the
validation window, theft is injected into the validation window with
separate seeds (1000+), and meter-day PR-AUC is averaged over those seeds.
:func:`validate` refuses input that contains any day on or after the
evaluation split, so the evaluation window cannot leak into these choices.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.detectors.base import Detector, create
from gridpulse.eval import metrics as mt
from gridpulse.eval.inject import inject

logger = logging.getLogger(__name__)

VAL_SEEDS = (1000, 1001, 1002, 1003, 1004)
FLOORS = ("random", "drop30")


@dataclass
class ValidationResult:
    val_start: str
    val_end: str
    n_meters: int
    choices: dict[str, dict[str, Any]] = field(default_factory=dict)
    grid: dict[str, dict[str, float]] = field(default_factory=dict)
    random_pr_auc: float = float("nan")
    weights: dict[str, float] = field(default_factory=dict)
    top3: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)

    def spec(self, name: str) -> str:
        c = self.choices.get(name)
        return name if c is None else str(c["spec"])

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def make_spec(name: str, direction: str, sign: float) -> str:
    return ("-" if sign < 0 else "") + name + ("" if direction == "abs" else f"@{direction}")


def _score(det: Detector, days: MeterDays, start: pd.Timestamp) -> pd.Series:
    window = days.between(start - pd.Timedelta(days=det.context_days + 1), None)
    s = det.score(window)
    return s[s.index.get_level_values("Date") >= start]


def validate(
    train: MeterDays,
    split: pd.Timestamp,
    names: tuple[str, ...] | list[str],
    val_days: int = 61,
    seeds: tuple[int, ...] = VAL_SEEDS,
    frac: float = 0.1,
    min_val_days: int = 14,
) -> ValidationResult:
    if len(train) and train.dates.max() >= split:
        raise ValueError("validation input must end before the evaluation split")
    val_start = split - pd.Timedelta(days=val_days)
    fit_days = train.between(None, val_start)
    in_val = pd.Series(train.dates >= val_start, index=train.index)
    valid = train.valid_days()
    nval = (valid & in_val).groupby(level="Meter_ID").sum()
    eligible = sorted(m for m in nval.index if nval[m] >= min_val_days)
    res = ValidationResult(str(val_start.date()), str(split.date()), len(eligible))
    valid_val = valid[in_val.to_numpy()]

    dets: dict[str, Detector] = {}
    for name in names:
        try:
            dets[name] = create(name).fit(fit_days)
        except Exception as exc:  # optional dependency or download failure
            res.skipped[name] = f"{type(exc).__name__}: {str(exc)[:200]}"
            logger.warning("validation skipped detector", extra={"detector": name})

    clean: dict[tuple[str, str], pd.Series] = {}
    for name, det in dets.items():
        for d in det.directions:
            det.set_direction(d)
            clean[(name, d)] = _score(det, train, val_start).reindex(valid_val.index)

    pr: dict[tuple[str, str, float], list[float]] = {}
    for seed in seeds:
        rng = np.random.default_rng(seed)
        inj, injections, labels = inject(train, val_start, split, rng, frac=frac, meters=eligible)
        changed = sorted({i.meter for i in injections})
        lab = labels.reindex(valid_val.index).fillna(False).astype(bool)
        for name, det in dets.items():
            for d in det.directions:
                det.set_direction(d)
                if det.independent:
                    s = clean[(name, d)].copy()
                    new = _score(det, inj.subset_meters(changed), val_start)
                    s.loc[new.index.intersection(s.index)] = new
                else:
                    s = _score(det, inj, val_start).reindex(valid_val.index)
                v = valid_val & s.notna()
                for sign in (1.0, -1.0):
                    pr.setdefault((name, d, sign), []).append(mt.pr_auc(lab[v], sign * s[v]))

    for name, det in dets.items():
        det.set_direction("abs")
        grid = {
            make_spec(name, d, sg): float(np.nanmean(pr[(name, d, sg)]))
            for d in det.directions
            for sg in (1.0, -1.0)
        }
        res.grid[name] = grid
        default = make_spec(name, "abs", 1.0)
        # floors keep their definition; real detectors take the best orientation
        best = default if name in FLOORS else max(grid, key=lambda k: (grid[k], k == default))
        _, direction, sign = _parse(best)
        res.choices[name] = {
            "spec": best,
            "direction": direction,
            "sign": sign,
            "val_pr_auc": grid[best],
            "val_pr_auc_default": grid[default],
        }

    res.random_pr_auc = res.choices.get("random", {}).get("val_pr_auc", float("nan"))
    floor = res.random_pr_auc if np.isfinite(res.random_pr_auc) else 0.0
    cands = {n: c["val_pr_auc"] for n, c in res.choices.items() if n not in FLOORS}
    res.weights = {n: max(0.0, v - floor) for n, v in cands.items() if v - floor > 0}
    res.top3 = sorted(cands, key=lambda n: -cands[n])[:3]
    logger.info(
        "validation done", extra={"choices": {n: c["spec"] for n, c in res.choices.items()}}
    )
    return res


def _parse(spec: str) -> tuple[str, str, float]:
    sign = -1.0 if spec.startswith("-") else 1.0
    name, _, direction = spec.lstrip("-").partition("@")
    return name, direction or "abs", sign
