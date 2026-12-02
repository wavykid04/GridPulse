"""Synthetic theft injection following the attack families of Jokar et al. (2016).

Jokar, Arianpoo, Leung, "Electricity Theft Detection in AMI Using Customers'
Consumption Patterns", IEEE Trans. Smart Grid 7(1), 2016.

For a chosen meter, one contiguous window of 7-60 days inside the evaluation
window is modified with one attack (half-hour values ``x_t`` of each day):

* ``f1_scale``     x_t * alpha, alpha ~ U(0.2, 0.8) fixed for the window
* ``f2_zero``      x_t = 0 during a random daily window of >= 4 hours
* ``f3_cap``       min(x_t, gamma), gamma = alpha * max of the meter's window
* ``f4_varying``   x_t * alpha_t, alpha_t ~ U(0.2, 0.8) drawn per half-hour
* ``f5_mean``      x_t = mean of the day (flattened profile)
* ``f6_reverse``   x_t = x_{T-t} (day order reversed: day/night swap)

Outage slots (NaN) stay NaN: theft cannot create supply.

Leakage control: the dataset carries average current. If only kWh were
changed, detectors could spot injected days through a kWh vs V*I mismatch
(rule R5) that real theft by under-registration would not necessarily show.
We therefore rescale ``Current`` consistently with the injected kWh, slot by
slot (``I_new = I_old * kWh_new / kWh_old``; where the old energy was ~0 the
current is rebuilt from ``kWh_new``, the voltage and the meter's median
apparent/active ratio). Voltage is left unchanged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.data.preprocess import SLOT_MINUTES, SLOTS_PER_DAY

ATTACKS = ("f1_scale", "f2_zero", "f3_cap", "f4_varying", "f5_mean", "f6_reverse")
MIN_LEN, MAX_LEN = 7, 60


@dataclass(frozen=True)
class Injection:
    meter: str
    attack: str
    start: pd.Timestamp
    end: pd.Timestamp  # exclusive
    alpha: float  # NaN for attacks without a single alpha

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["start"] = str(self.start.date())
        d["end"] = str(self.end.date())
        return d


def _attack_day(
    x: np.ndarray, attack: str, alpha: float, gamma: float, rng: np.random.Generator
) -> np.ndarray:
    y = x.copy()
    if attack == "f1_scale":
        y = x * alpha
    elif attack == "f2_zero":
        start = int(rng.integers(0, SLOTS_PER_DAY - 8))
        dur = int(rng.integers(8, SLOTS_PER_DAY - start + 1))
        y[start : start + dur] = np.where(np.isfinite(x[start : start + dur]), 0.0, np.nan)
    elif attack == "f3_cap":
        y = np.minimum(x, gamma)
    elif attack == "f4_varying":
        y = x * rng.uniform(0.2, 0.8, size=x.shape)
    elif attack == "f5_mean":
        y = np.where(np.isfinite(x), np.nanmean(x) if np.isfinite(x).any() else np.nan, np.nan)
    elif attack == "f6_reverse":
        fin = np.isfinite(x)
        y[fin] = x[fin][::-1]  # reverse the supplied slots; outage slots stay put
    else:  # pragma: no cover
        raise ValueError(attack)
    return y


def inject(
    days: MeterDays,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    rng: np.random.Generator,
    frac: float = 0.1,
    meters: list[str] | None = None,
    attacks: tuple[str, ...] = ATTACKS,
) -> tuple[MeterDays, list[Injection], pd.Series]:
    """Return (modified days, injections, boolean label per row)."""
    pool = sorted(meters if meters is not None else days.meters)
    n = max(1, round(frac * len(pool)))
    chosen = sorted(rng.choice(pool, size=n, replace=False).tolist())
    kwh = days.kwh.copy()
    cur = days.current.copy()
    volt = days.voltage
    labels = pd.Series(False, index=days.index)
    dates = days.dates
    meter_ids = days.index.get_level_values("Meter_ID")
    injections: list[Injection] = []
    hours = SLOT_MINUTES / 60
    for meter in chosen:
        in_eval = np.flatnonzero((meter_ids == meter) & (dates >= eval_start) & (dates < eval_end))
        if in_eval.size == 0:
            continue
        length = int(rng.integers(MIN_LEN, MAX_LEN + 1))
        length = min(length, in_eval.size)
        first = int(rng.integers(0, in_eval.size - length + 1))
        rows = in_eval[first : first + length]
        attack = str(rng.choice(list(attacks)))
        alpha = float(rng.uniform(0.2, 0.8)) if attack in ("f1_scale", "f3_cap") else np.nan
        block = kwh.iloc[rows].to_numpy(dtype="float64")
        gamma = alpha * np.nanmax(block) if attack == "f3_cap" and np.isfinite(block).any() else 0
        new = np.vstack([_attack_day(r, attack, alpha, gamma, rng) for r in block])

        # consistent current (see module docstring)
        mrows = meter_ids == meter
        mk = kwh[mrows].to_numpy(dtype="float64")
        mi = cur[mrows].to_numpy(dtype="float64")
        mv = volt[mrows].to_numpy(dtype="float64")
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = np.nanmedian(np.where(mk > 1e-3, mi * mv * hours / 1000 / mk, np.nan))
        ratio = 1.0 if not np.isfinite(ratio) else float(ratio)
        old_i = cur.iloc[rows].to_numpy(dtype="float64")
        v = volt.iloc[rows].to_numpy(dtype="float64")
        with np.errstate(invalid="ignore", divide="ignore"):
            scaled = old_i * new / block
            rebuilt = new * 1000 / hours / v * ratio
        new_i = np.where(block > 1e-6, scaled, rebuilt)
        new_i = np.where(np.isfinite(new), new_i, old_i)

        kwh.iloc[rows] = new
        cur.iloc[rows] = new_i
        labels.iloc[rows] = True
        injections.append(
            Injection(
                meter=meter,
                attack=attack,
                start=pd.Timestamp(dates[rows[0]]),
                end=pd.Timestamp(dates[rows[-1]]) + pd.Timedelta(days=1),
                alpha=alpha,
            )
        )
    return days.with_values(kwh, cur), injections, labels
