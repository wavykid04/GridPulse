"""Write reports/results.json, reports/results.md and PNG plots from an evaluation run."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.detectors.base import create
from gridpulse.eval.inject import ATTACKS

PRIMARY = "day_pr_auc"
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
FLOOR_GRAY = "#9c9c9c"
TEXT = "#191919"
TEXT2 = "#666666"

COLUMNS = [
    ("day_pr_auc", "Day PR-AUC"),
    ("day_roc_auc", "Day ROC-AUC"),
    ("day_vus_pr", "Day VUS-PR"),
    ("meter_pr_auc", "Meter PR-AUC"),
    ("meter_roc_auc", "Meter ROC-AUC"),
    ("precision_at_budget", "P@5% meters"),
    ("detection_rate", "Detected"),
    ("median_delay_days", "Median delay (d)"),
]


def _fmt(cell: dict[str, float], digits: int = 3) -> str:
    m, s = cell.get("mean", float("nan")), cell.get("std", float("nan"))
    if not math.isfinite(m):
        return "n/a"
    return f"{m:.{digits}f} ± {s:.{digits}f}" if math.isfinite(s) else f"{m:.{digits}f}"


def ranking(summary: dict[str, Any]) -> list[str]:
    return sorted(
        summary,
        key=lambda n: (
            -(summary[n][PRIMARY]["mean"] if math.isfinite(summary[n][PRIMARY]["mean"]) else -1)
        ),
    )


def results_table(summary: dict[str, Any]) -> str:
    head = "| Detector | " + " | ".join(c[1] for c in COLUMNS) + " |"
    sep = "|---|" + "---|" * len(COLUMNS)
    rows = [head, sep]
    for name in ranking(summary):
        cells = [_fmt(summary[name][k], 1 if k == "median_delay_days" else 3) for k, _ in COLUMNS]
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def breakdown_table(summary: dict[str, Any], key: str, names: list[str]) -> str:
    cats = sorted({c for n in names for c in summary[n][key]})
    rows = ["| Detector | " + " | ".join(cats) + " |", "|---|" + "---|" * len(cats)]
    for n in names:
        rows.append(
            f"| {n} | " + " | ".join(_fmt(summary[n][key].get(c, {}), 3) for c in cats) + " |"
        )
    return "\n".join(rows)


def validation_section(val: dict[str, Any] | None) -> list[str]:
    if not val:
        return []
    lines = [
        "## Validation choices (made before looking at the evaluation window)",
        "",
        f"Validation window {val['val_start']} to {val['val_end']} (exclusive), the end of the "
        f"training period; detectors fitted on training days before it; theft injected with "
        f"seeds 1000-1004 into {val['n_meters']} eligible meters. Orientation per detector = "
        "best validation meter-day PR-AUC over direction (`abs` = any deviation, `@under` = "
        "only consumption below expectation) and sign (`-` = flipped). Floors keep their "
        "definition. Weights for `ensemble_weighted` = max(0, val PR-AUC - random); "
        f"`ensemble_top3` = {', '.join(val['top3'])}.",
        "",
        "| Detector | Chosen | Val PR-AUC (chosen) | Val PR-AUC (abs, +) | Weight |",
        "|---|---|---|---|---|",
    ]
    for name, c in sorted(val["choices"].items(), key=lambda kv: -kv[1]["val_pr_auc"]):
        w = val["weights"].get(name)
        lines.append(
            f"| {name} | `{c['spec']}` | {c['val_pr_auc']:.3f} | "
            f"{c['val_pr_auc_default']:.3f} | {'' if w is None else f'{w:.3f}'} |"
        )
    lines.append("")
    return lines


# ----------------------------------------------------------------- real data
def real_data_check(
    days: MeterDays, scores: pd.Series, split: pd.Timestamp, top: int = 10, window: int = 7
) -> list[dict[str, Any]]:
    """Top non-overlapping 7-day windows on the clean evaluation data, with notes."""
    import holidays

    s = scores.dropna()
    roll = s.groupby(level="Meter_ID", sort=False).transform(
        lambda x: x.rolling(window, min_periods=3).mean()
    )
    hol = holidays.country_holidays("IN", years=[2020, 2021])
    daily = days.daily_kwh()
    train_daily = daily[days.dates < split].groupby(level="Meter_ID").median()
    outage_share = days.outage / 480.0
    train_outage = outage_share[days.dates < split].groupby(level="Meter_ID").median()
    valid = days.valid_days()
    picked: list[dict[str, Any]] = []
    used: dict[str, list[pd.Timestamp]] = {}
    for (meter, end), val in roll.sort_values(ascending=False).items():
        if len(picked) >= top:
            break
        start = end - pd.Timedelta(days=window - 1)
        if any(abs((end - e).days) < 2 * window for e in used.get(meter, [])):
            continue
        used.setdefault(meter, []).append(end)
        sel = (
            (days.index.get_level_values("Meter_ID") == meter)
            & (days.dates >= start)
            & (days.dates <= end)
        )
        around = (
            (days.index.get_level_values("Meter_ID") == meter)
            & (days.dates >= start - pd.Timedelta(days=3))
            & (days.dates <= end + pd.Timedelta(days=3))
        )
        d = daily[sel]
        base = float(train_daily.get(meter, np.nan))
        level = float(d.mean() / base) if base and math.isfinite(base) else float("nan")
        out_w = float(outage_share[sel].mean())
        out_t = float(train_outage.get(meter, np.nan))
        invalid_near = int((~valid[around]).sum())
        x = days.kwh[sel].to_numpy(dtype="float64")
        near_zero = float(np.nanmean(x < 0.01)) if np.isfinite(x).any() else float("nan")
        hols = sorted({name for dt, name in hol.items() if start.date() <= dt <= end.date()})
        notes = []
        if math.isfinite(level):
            if level < 0.5:
                notes.append(f"consumption at {level:.0%} of own training median")
            elif level > 1.6:
                notes.append(f"consumption at {level:.0%} of own training median (surge)")
            else:
                notes.append(f"consumption level {level:.0%} of own median")
        if near_zero > 0.5:
            notes.append(f"{near_zero:.0%} near-zero half-hours (vacancy or disconnection?)")
        if out_w > max(2 * (out_t if math.isfinite(out_t) else 0), 0.05):
            notes.append(f"outage readings {out_w:.0%} of the day vs {out_t:.0%} normally")
        if invalid_near:
            notes.append(f"{invalid_near} invalid (outage/gap) day(s) within ±3 days: outage edge")
        if hols:
            notes.append("holiday(s): " + ", ".join(hols))
        picked.append(
            {
                "meter": str(meter),
                "window": f"{start.date()} to {end.date()}",
                "mean_score": round(float(val), 3),
                "level_vs_train": round(level, 3) if math.isfinite(level) else None,
                "outage_share": round(out_w, 3),
                "train_outage_share": round(out_t, 3) if math.isfinite(out_t) else None,
                "near_zero_share": round(near_zero, 3) if math.isfinite(near_zero) else None,
                "note": "; ".join(notes),
            }
        )
    return picked


# ----------------------------------------------------------------- plots
def _style(ax: Any) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(True, color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def plot_pr_curves(
    curves: dict[str, tuple[np.ndarray, np.ndarray]], names: list[str], path: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    fig, ax = plt.subplots(figsize=(7, 5), dpi=130)
    for color, name in zip(SERIES, names, strict=False):
        y, s = curves[name]
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=color, linewidth=2, label=name)
    if "random" in curves:
        y, s = curves["random"]
        p, r, _ = precision_recall_curve(y, s)
        ax.plot(r, p, color=FLOOR_GRAY, linewidth=1.5, linestyle="--", label="random (floor)")
    ax.set_xlabel("Recall (injected meter-days)", color=TEXT)
    ax.set_ylabel("Precision", color=TEXT)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Meter-day precision-recall, seed 0", color=TEXT, loc="left", fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_per_attack(summary: dict[str, Any], names: list[str], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    attacks = [a for a in ATTACKS if any(a in summary[n]["per_attack_day_roc_auc"] for n in names)]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=130)
    width = 0.8 / max(len(names), 1)
    xs = np.arange(len(attacks))
    for k, (color, name) in enumerate(zip(SERIES, names, strict=False)):
        cell = summary[name]["per_attack_day_roc_auc"]
        means = [cell.get(a, {}).get("mean", np.nan) for a in attacks]
        stds = [cell.get(a, {}).get("std", np.nan) for a in attacks]
        ax.bar(
            xs + (k - (len(names) - 1) / 2) * width,
            means,
            width * 0.9,
            yerr=np.nan_to_num(stds),
            color=color,
            label=name,
            error_kw={"ecolor": TEXT2, "elinewidth": 1, "capsize": 2},
        )
    ax.axhline(0.5, color=FLOOR_GRAY, linestyle="--", linewidth=1)
    ax.text(len(attacks) - 0.5, 0.51, "chance", color=TEXT2, fontsize=8, ha="right")
    ax.set_xticks(xs, attacks)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Meter-day ROC-AUC (mean ± std over seeds)", color=TEXT)
    ax.set_title(
        "Detection by attack family (Jokar et al. 2016)", color=TEXT, loc="left", fontsize=11
    )
    _style(ax)
    ax.legend(frameon=False, fontsize=9, ncol=len(names), labelcolor=TEXT)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------- writer
def write_reports(result: dict[str, Any], out_dir: str | Path) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = result["summary"]
    order = ranking(summary)
    real = [n for n in order if n not in ("random", "drop30")]
    best = real[0]
    top4 = real[:4]

    plot_pr_curves(result["_pr_curves"], top4, out / "pr_curves.png")
    plot_per_attack(summary, top4[:3], out / "per_attack.png")

    split = pd.Timestamp(result["config"]["split"])
    top_windows = real_data_check(result["_days"], result["_clean_scores"][best], split)

    public = {k: v for k, v in result.items() if not k.startswith("_")}
    public["best_detector"] = best
    public["real_data_top_windows"] = top_windows
    (out / "results.json").write_text(json.dumps(public, indent=2, default=str))

    cfg, data = result["config"], result["data"]
    floor = summary["random"][PRIMARY]["mean"] if "random" in summary else float("nan")
    drop = summary["drop30"][PRIMARY]["mean"] if "drop30" in summary else float("nan")
    second = real[1] if len(real) > 1 else best
    lines = [
        "# GridPulse evaluation results",
        "",
        "Generated by `gridpulse evaluate`. Data: CEEW smart meters, Mathura and Bareilly "
        "(Agrawal, Mani, Jain, Ganesan; Harvard Dataverse doi:10.7910/DVN/GOCHJH, CC0).",
        "",
        "## Setup",
        "",
        f"- Training window: {cfg['train_start']} to {cfg['split']} (exclusive); "
        f"evaluation window: {cfg['split']} to {cfg['eval_end']} (exclusive).",
        f"- Meters: {data['meters_kept']} kept of {data['meters_in_window']} with data in the "
        f"window; {data['meters_dropped_too_little_data']} dropped (< {cfg['min_train_days']} "
        f"valid training days or < {cfg['min_eval_days']} valid evaluation days)"
        + (f"; subsampled to {data['subsampled_to']}" if "subsampled_to" in data else "")
        + ".",
        f"- Valid meter-days: {data['train_valid_meter_days']} training, "
        f"{data['eval_valid_meter_days']} evaluation; "
        f"{data['eval_invalid_meter_days_outage_or_gap']} evaluation meter-days excluded as "
        "outage/gap days (< 80 % of half-hours with supply).",
        f"- Synthetic theft injected into {cfg['frac']:.0%} of meters per seed (one 7-60 day "
        "window each, Jokar et al. 2016 families f1-f6, current rescaled consistently with "
        f"kWh). Seeds: {cfg['seeds']}. Inspection budget: top {cfg['budget']:.0%} of meters.",
        f"- Detectors skipped: {result['detectors_skipped'] or 'none'}.",
        f"- Total runtime: {result['runtime_seconds']} s on CPU.",
        "",
        "## Main results (mean ± std over seeds, sorted by meter-day PR-AUC)",
        "",
        results_table(summary),
        "",
        f"Best detector by meter-day PR-AUC: **{best}** "
        f"({_fmt(summary[best][PRIMARY])}) vs next best **{second}** "
        f"({_fmt(summary[second][PRIMARY])}); random floor {floor:.3f}, "
        f"drop-vs-30-day floor {drop:.3f}.",
        "",
        "Meter-level columns use the meter score = max over the evaluation window of the "
        "7-day rolling mean day score. P@5% = share of injected meters among the top 5 % "
        "of meters. Detected / median delay: share of injected meters with at least one "
        "attacked day above the 95th percentile of clean meter-day scores, and the days "
        "from attack start to that first hit. VUS-PR is a simplified re-implementation "
        "(buffer 0-7 days, no existence reward).",
        "",
        *validation_section(result.get("validation")),
        "## Per attack family: meter-day ROC-AUC (positives of that family vs all clean days)",
        "",
        breakdown_table(summary, "per_attack_day_roc_auc", real),
        "",
        "## Per alpha bucket (f1 scale and f3 cap only): meter-day ROC-AUC",
        "",
        breakdown_table(summary, "per_alpha_day_roc_auc", real),
        "",
        "![PR curves](pr_curves.png)",
        "",
        "![Per attack](per_attack.png)",
        "",
        f"## Real-data check: top-10 clean meter-windows flagged by {best}",
        "",
        "Non-overlapping 7-day windows with the highest mean calibrated score on the "
        "un-injected evaluation data. Notes are generated from the data (level vs the "
        "meter's training median, outage share, nearby outage/gap days, holidays). No "
        "theft labels exist, so these are leads, not findings.",
        "",
        "| # | Meter | Window | Mean score | Note |",
        "|---|---|---|---|---|",
    ]
    for k, w in enumerate(top_windows, 1):
        lines.append(
            f"| {k} | {w['meter']} | {w['window']} | {w['mean_score']:.3f} | {w['note']} |"
        )
    lines.append("")
    (out / "results.md").write_text("\n".join(lines), encoding="utf-8")
    _ = create  # keep registry import side effects available to callers
    return public
