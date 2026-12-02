"""Temporal-split evaluation with injected theft (``gridpulse evaluate``).

Protocol
--------
1. Load the half-hourly CEEW cache, build meter-days, keep
   ``[train_start, eval_end)``.
2. Drop meters with fewer than ``min_train_days`` valid days in the training
   window or ``min_eval_days`` in the evaluation window.
3. Choose score orientation per detector and ensemble weights on a
   validation window carved from the end of the training period
   (:mod:`gridpulse.eval.validation`; separate seeds, no evaluation data).
4. Fit every detector once on the (clean) training window as a
   :class:`CalibratedDetector` (fit on the first 80 % of training dates,
   reference scores from the last 20 %).
5. For each seed, inject theft into ``frac`` of the meters inside the
   evaluation window, score, and compute metrics on valid evaluation
   meter-days. Detectors whose scores are per-meter independent are only
   rescored for the injected meters (identical result, much faster).
6. Report mean and std over seeds.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.detectors.base import CalibratedDetector
from gridpulse.detectors.ensemble import DEFAULT_MEMBERS, build, rank_average
from gridpulse.eval import metrics as mt
from gridpulse.eval.inject import ATTACKS, Injection, inject
from gridpulse.eval.validation import ValidationResult, validate

logger = logging.getLogger(__name__)

DETECTORS = (
    "random",
    "drop30",
    "rules",
    "iforest",
    "ecod",
    "copod",
    "peer",
    "matrix_profile",
    "forecast",
    "autoencoder",
    "chronos",
)
FLOORS = ("random", "drop30")
ALPHA_BUCKETS = ((0.2, 0.4), (0.4, 0.6), (0.6, 0.8 + 1e-9))


@dataclass
class EvalConfig:
    train_start: str = "2019-08-01"
    split: str = "2020-08-01"
    eval_end: str = "2021-02-01"
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    frac: float = 0.1
    budget: float = 0.05
    min_train_days: int = 60
    min_eval_days: int = 30
    detectors: tuple[str, ...] = DETECTORS
    max_meters: int | None = None  # optional subsample for speed
    val_days: int = 61  # validation window = last val_days of the training period


@dataclass
class FittedSet:
    calibrated: dict[str, CalibratedDetector] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    fit_seconds: dict[str, float] = field(default_factory=dict)


def prepare(days: MeterDays, cfg: EvalConfig) -> tuple[MeterDays, dict[str, Any]]:
    split = pd.Timestamp(cfg.split)
    days = days.between(pd.Timestamp(cfg.train_start), pd.Timestamp(cfg.eval_end))
    valid = days.valid_days()
    in_train = pd.Series(days.dates < split, index=days.index)
    tr = (valid & in_train).groupby(level="Meter_ID").sum()
    ev = (valid & ~in_train).groupby(level="Meter_ID").sum()
    keep = sorted(m for m in tr.index if tr[m] >= cfg.min_train_days and ev[m] >= cfg.min_eval_days)
    report: dict[str, Any] = {
        "meters_in_window": len(tr),
        "meters_dropped_too_little_data": len(tr) - len(keep),
    }
    if cfg.max_meters is not None and len(keep) > cfg.max_meters:
        rng = np.random.default_rng(12345)
        keep = sorted(rng.choice(keep, size=cfg.max_meters, replace=False).tolist())
        report["subsampled_to"] = cfg.max_meters
    days = days.subset_meters(keep)
    v = days.valid_days()
    ins = pd.Series(days.dates < split, index=days.index)
    report.update(
        {
            "meters_kept": len(keep),
            "train_valid_meter_days": int((v & ins).sum()),
            "eval_valid_meter_days": int((v & ~ins).sum()),
            "eval_invalid_meter_days_outage_or_gap": int((~v & ~ins).sum()),
        }
    )
    return days, report


def fit_all(
    train: MeterDays, names: tuple[str, ...], specs: dict[str, str] | None = None
) -> FittedSet:
    """Fit each detector with the orientation chosen on validation (``specs``)."""
    out = FittedSet()
    for name in names:
        t0 = time.perf_counter()
        try:
            det, sign = build((specs or {}).get(name, name))
            out.calibrated[name] = CalibratedDetector.fit(det, train, sign=sign)
        except ImportError as exc:
            out.skipped[name] = f"optional dependency missing: {exc}"
            logger.warning("detector skipped", extra={"detector": name, "reason": str(exc)})
        except Exception as exc:  # e.g. model download blocked
            out.skipped[name] = f"{type(exc).__name__}: {str(exc)[:300]}"
            logger.exception("detector failed to fit", extra={"detector": name})
        out.fit_seconds[name] = round(time.perf_counter() - t0, 1)
    return out


def _window(days: MeterDays, split: pd.Timestamp, context: int) -> MeterDays:
    return days.between(split - pd.Timedelta(days=context + 1), None)


def score_set(
    fitted: FittedSet,
    days: MeterDays,
    split: pd.Timestamp,
    clean: dict[str, pd.Series] | None = None,
    changed: list[str] | None = None,
) -> dict[str, pd.Series]:
    """Calibrated scores on evaluation rows for every fitted detector."""
    out: dict[str, pd.Series] = {}
    eval_idx = days.index[days.dates >= split]
    for name, cal in fitted.calibrated.items():
        det = cal.detector
        if clean is not None and changed is not None and det.independent:
            base = clean[name].copy()
            sub = _window(days.subset_meters(changed), split, det.context_days)
            new = cal.score_calibrated(sub)
            new = new[new.index.isin(base.index)]
            base.loc[new.index] = new
            out[name] = base
        else:
            s = cal.score_calibrated(_window(days, split, det.context_days))
            out[name] = s.reindex(eval_idx)
    return out


def add_ensembles(
    scores: dict[str, pd.Series], val: ValidationResult | None = None
) -> dict[str, pd.Series]:
    """Plain ensembles plus the validation-weighted / top-3 ones.

    Members enter with the orientation chosen on validation. Weights come from
    ``val`` only (fitted on the validation window, never on evaluation data).
    """
    base = {n: s for n, s in scores.items() if n not in FLOORS}
    scores = dict(scores)
    core = [base[m] for m in DEFAULT_MEMBERS if m in base]
    if core:
        scores["ensemble"] = rank_average(core)
    if len(base) > len(core):
        scores["ensemble_all"] = rank_average(list(base.values()))
    if val is not None:
        w = {n: v for n, v in val.weights.items() if n in base}
        if w:
            scores["ensemble_weighted"] = rank_average([base[n] for n in w], list(w.values()))
        top = [n for n in val.top3 if n in base]
        if top:
            scores["ensemble_top3"] = rank_average([base[n] for n in top])
    return scores


def evaluate_seed(
    scores: dict[str, pd.Series],
    labels: pd.Series,
    valid: pd.Series,
    injections: list[Injection],
    budget: float,
) -> dict[str, dict[str, Any]]:
    lab = labels.reindex(valid.index).fillna(False).astype(bool)
    meters_inj = {i.meter for i in injections}
    attack_of = {i.meter: i for i in injections}
    groups = pd.Series(valid.index.get_level_values("Meter_ID"), index=valid.index)
    res: dict[str, dict[str, Any]] = {}
    for name, s in scores.items():
        s = s.reindex(valid.index)
        v = valid & s.notna()
        y, sc = lab[v], s[v]
        ms = mt.meter_scores(s.where(valid))
        ml = pd.Series(ms.index.isin(meters_inj), index=ms.index)
        delays = mt.detection_delays(s, lab, valid, {i.meter: i.start for i in injections})
        d = np.array(list(delays.values()), dtype="float64")
        row: dict[str, Any] = {
            "day_pr_auc": mt.pr_auc(y, sc),
            "day_roc_auc": mt.roc_auc(y, sc),
            "day_vus_pr": mt.vus_pr(groups, lab, s, v),
            "meter_pr_auc": mt.pr_auc(ml, ms),
            "meter_roc_auc": mt.roc_auc(ml, ms),
            "precision_at_budget": mt.precision_at_k(ml, ms, budget),
            "detection_rate": float(np.isfinite(d).mean()) if d.size else float("nan"),
            "median_delay_days": float(np.nanmedian(d)) if np.isfinite(d).any() else float("nan"),
        }
        neg = ~y
        per_attack: dict[str, float] = {}
        for attack in ATTACKS:
            ms_a = {m for m, i in attack_of.items() if i.attack == attack}
            if not ms_a:
                continue
            pos = y & y.index.get_level_values("Meter_ID").isin(ms_a)
            sel = pos | neg
            per_attack[attack] = mt.roc_auc(pos[sel], sc[sel])
        row["per_attack_day_roc_auc"] = per_attack
        per_alpha: dict[str, float] = {}
        for lo, hi in ALPHA_BUCKETS:
            ms_b = {m for m, i in attack_of.items() if np.isfinite(i.alpha) and lo <= i.alpha < hi}
            if not ms_b:
                continue
            pos = y & y.index.get_level_values("Meter_ID").isin(ms_b)
            sel = pos | neg
            per_alpha[f"{lo:.1f}-{min(hi, 0.8):.1f}"] = mt.roc_auc(pos[sel], sc[sel])
        row["per_alpha_day_roc_auc"] = per_alpha
        res[name] = row
    return res


def _agg(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype="float64")
    fin = arr[np.isfinite(arr)]
    return {
        "mean": float(fin.mean()) if fin.size else float("nan"),
        "std": float(fin.std(ddof=1)) if fin.size > 1 else float("nan"),
        "n": int(fin.size),
    }


def aggregate(per_seed: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    names = per_seed[0].keys()
    out: dict[str, dict[str, Any]] = {}
    for name in names:
        rows = [ps[name] for ps in per_seed]
        scalar: dict[str, Any] = {
            k: _agg([r[k] for r in rows]) for k, v in rows[0].items() if not isinstance(v, dict)
        }
        for key in ("per_attack_day_roc_auc", "per_alpha_day_roc_auc"):
            cats = sorted({c for r in rows for c in r[key]})
            scalar[key] = {c: _agg([r[key].get(c, np.nan) for r in rows]) for c in cats}
        out[name] = scalar
    return out


def run_from_cache(cache: str, out_dir: str, cfg: EvalConfig) -> dict[str, Any]:
    import warnings

    from gridpulse.data.ceew import load_cache
    from gridpulse.eval.report import write_reports

    warnings.filterwarnings("ignore", category=RuntimeWarning)
    days = MeterDays.from_halfhourly(load_cache(cache))
    return write_reports(run(days, cfg), out_dir)


def run(days_all: MeterDays, cfg: EvalConfig) -> dict[str, Any]:
    t_start = time.perf_counter()
    split = pd.Timestamp(cfg.split)
    eval_end = pd.Timestamp(cfg.eval_end)
    days, data_report = prepare(days_all, cfg)
    train = days.between(None, split)
    logger.info("evaluation data", extra=data_report)

    t0 = time.perf_counter()
    val = validate(train, split, cfg.detectors, val_days=cfg.val_days, frac=cfg.frac)
    val_seconds = round(time.perf_counter() - t0, 1)
    specs = {n: c["spec"] for n, c in val.choices.items()}
    fitted = fit_all(train, cfg.detectors, specs)
    valid_eval = days.valid_days()[days.dates >= split]

    t0 = time.perf_counter()
    clean = score_set(fitted, days, split)
    clean_seconds = round(time.perf_counter() - t0, 1)

    per_seed: list[dict[str, dict[str, Any]]] = []
    injections_log: list[dict[str, Any]] = []
    pr_curve_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for k, seed in enumerate(cfg.seeds):
        rng = np.random.default_rng(seed)
        inj_days, injections, labels = inject(days, split, eval_end, rng, frac=cfg.frac)
        changed = sorted({i.meter for i in injections})
        scores = score_set(fitted, inj_days, split, clean=clean, changed=changed)
        scores = add_ensembles(scores, val)
        lab = labels.reindex(valid_eval.index).fillna(False).astype(bool)
        per_seed.append(evaluate_seed(scores, lab, valid_eval, injections, cfg.budget))
        injections_log.extend({"seed": seed, **i.to_dict()} for i in injections)
        if k == 0:
            for name, s in scores.items():
                v = valid_eval & s.reindex(valid_eval.index).notna()
                pr_curve_data[name] = (
                    lab[v].to_numpy(),
                    s.reindex(valid_eval.index)[v].to_numpy(),
                )
        logger.info("seed done", extra={"seed": seed, "injected_meters": len(changed)})

    summary = aggregate(per_seed)
    clean_all = add_ensembles(clean, val)
    return {
        "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.__dict__.items()},
        "data": data_report,
        "detectors_fitted": sorted(fitted.calibrated),
        "detectors_skipped": fitted.skipped,
        "fit_seconds": fitted.fit_seconds,
        "clean_scoring_seconds": clean_seconds,
        "validation": val.to_dict(),
        "validation_seconds": val_seconds,
        "summary": summary,
        "per_seed": per_seed,
        "injections": injections_log,
        "runtime_seconds": round(time.perf_counter() - t_start, 1),
        "_pr_curves": pr_curve_data,
        "_clean_scores": clean_all,
        "_days": days,
    }
