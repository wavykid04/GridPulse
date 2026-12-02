"""Evaluation metrics. No point-adjusted F1 (see Paparrizos et al. / TSB-AD).

* PR-AUC (average precision) and ROC-AUC at meter-day and meter level.
* VUS-PR: volume under the range-PR surface (Paparrizos et al., VLDB 2022,
  used by TSB-AD, NeurIPS 2024). Re-implemented here in simplified form:
  for buffer lengths l = 0..L days, labels are softened with a sqrt ramp of
  width l around each anomalous range, precision/recall are computed with
  those soft labels over a threshold grid, and the resulting PR-AUCs are
  averaged over l. The existence-reward term of the original is omitted.
* Precision@k at a fixed inspection budget (top ``budget`` share of meters).
* Detection delay: days from attack start to the first attacked day whose
  score exceeds (strictly) the 95th percentile of clean meter-day scores.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _clean(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(s, dtype="float64")
    y = np.asarray(y, dtype=bool)
    s = np.where(np.isfinite(s), s, np.nanmin(s) if np.isfinite(s).any() else 0.0)
    return y, s


def pr_auc(y: Sequence[bool] | np.ndarray, s: Sequence[float] | np.ndarray) -> float:
    yy, ss = _clean(np.asarray(y), np.asarray(s))
    if yy.sum() == 0 or yy.all():
        return float("nan")
    return float(average_precision_score(yy, ss))


def roc_auc(y: Sequence[bool] | np.ndarray, s: Sequence[float] | np.ndarray) -> float:
    yy, ss = _clean(np.asarray(y), np.asarray(s))
    if yy.sum() == 0 or yy.all():
        return float("nan")
    return float(roc_auc_score(yy, ss))


def soft_labels(labels: np.ndarray, buffer: int) -> np.ndarray:
    """Range labels extended by a sqrt-decaying ramp of ``buffer`` steps each side."""
    lab = labels.astype("float64")
    if buffer <= 0 or not labels.any():
        return lab
    out = lab.copy()
    idx = np.flatnonzero(labels)
    n = len(labels)
    for i in idx:
        for d in range(1, buffer + 1):
            w = math.sqrt(1 - d / (buffer + 1))
            for j in (i - d, i + d):
                if 0 <= j < n and not labels[j]:
                    out[j] = max(out[j], w)
    return out


def _soft_pr_auc(soft: np.ndarray, s: np.ndarray, n_thresholds: int = 200) -> float:
    if soft.sum() == 0:
        return float("nan")
    thr = np.unique(np.quantile(s, np.linspace(0, 1, n_thresholds)))[::-1]
    prec, rec = [1.0], [0.0]
    total = soft.sum()
    for t in thr:
        pred = s >= t
        npred = pred.sum()
        if npred == 0:
            continue
        tp = soft[pred].sum()
        prec.append(tp / npred)
        rec.append(tp / total)
    r = np.asarray(rec)
    p = np.asarray(prec)
    return float(np.sum(np.diff(r) * p[1:]))


def vus_pr(
    groups: pd.Series, labels: pd.Series, scores: pd.Series, mask: pd.Series, max_buffer: int = 7
) -> float:
    """VUS-PR over many per-meter series.

    ``groups``/``labels``/``scores``/``mask`` are aligned per row and rows of
    each group are in time order. Soft labels are built on the full series of
    each group (so ramps do not cross meters), then rows with ``mask`` False
    (e.g. invalid days, training window) are dropped.
    """
    lab = labels.to_numpy(dtype=bool)
    g = groups.to_numpy()
    keep = mask.to_numpy(dtype=bool)
    _, s = _clean(lab, scores.to_numpy())
    vals = []
    for buf in range(max_buffer + 1):
        soft = np.zeros(len(lab))
        for key in pd.unique(g):
            pos = np.flatnonzero(g == key)
            soft[pos] = soft_labels(lab[pos], buf)
        vals.append(_soft_pr_auc(soft[keep], s[keep]))
    return float(np.nanmean(vals)) if np.isfinite(vals).any() else float("nan")


def precision_at_k(meter_labels: pd.Series, meter_scores: pd.Series, budget: float) -> float:
    k = max(1, math.ceil(budget * len(meter_scores)))
    s = meter_scores.fillna(-np.inf).sort_values(ascending=False, kind="stable")
    return float(meter_labels.reindex(s.index[:k]).fillna(False).astype(bool).mean())


def meter_scores(day_scores: pd.Series, window: int = 7) -> pd.Series:
    """Meter score = max over the window of the rolling ``window``-day mean day score."""
    roll = day_scores.groupby(level="Meter_ID", sort=False).transform(
        lambda x: x.rolling(window, min_periods=3).mean()
    )
    return roll.groupby(level="Meter_ID", sort=False).max()


def detection_delays(
    day_scores: pd.Series,
    labels: pd.Series,
    valid: pd.Series,
    starts: dict[str, pd.Timestamp],
    fpr: float = 0.05,
) -> dict[str, float]:
    """Delay in days per injected meter (NaN = not detected within the window)."""
    clean = day_scores[(~labels) & valid].dropna()
    thr = float(np.quantile(clean, 1 - fpr)) if len(clean) else float("inf")
    out: dict[str, float] = {}
    hit = (day_scores > thr) & labels & valid
    for meter, start in starts.items():
        try:
            h = hit.xs(meter, level="Meter_ID")
        except KeyError:
            out[meter] = float("nan")
            continue
        dates = h.index[h.to_numpy()]
        out[meter] = float((dates.min() - start).days) if len(dates) else float("nan")
    return out
