"""Dashboard summary and alert selection from a scored result frame."""

from __future__ import annotations

from typing import Any

import pandas as pd

from gridpulse.features.rules import RULE_NAMES
from gridpulse.scoring.explain import BELOW_THRESHOLD

SCORE_BINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def _py(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value


def build_summary(result: pd.DataFrame, threshold: float) -> dict[str, Any]:
    """Compute the summary served to the dashboard."""
    df = result.copy()
    df.index = pd.to_datetime(df.index)
    score = df["Final_Risk_Score"]
    flagged = score >= threshold
    n = len(df)

    risk_series = df["Final_Risk_Score"].resample("1D").mean().fillna(0)
    dist = pd.cut(score, bins=SCORE_BINS, include_lowest=True).value_counts().sort_index()
    meters = df.groupby("Meter_ID")["Final_Risk_Score"].max().sort_values(ascending=False).head(10)

    return {
        "total_records": n,
        "total_flagged": int(flagged.sum()),
        "flag_rate_pct": float(flagged.mean() * 100) if n else 0.0,
        "n_high_risk_meters": int(df.loc[flagged, "Meter_ID"].nunique()),
        "max_final_score": float(score.max()) if n else 0.0,
        "avg_final_score": float(score.mean()) if n else 0.0,
        "threshold": threshold,
        "rule_contributions": {
            r.split("_", 1)[0]: float(df[r].mean()) if n else 0.0
            for r in RULE_NAMES
            if r in df.columns
        },
        "risk_over_time": [{"t": str(t), "score": float(s)} for t, s in risk_series.items()],
        "score_distribution": [
            {"bucket": f"{b.left:.1f}-{b.right:.1f}", "count": int(c)}
            for b, c in zip(dist.index, dist.to_numpy(), strict=True)
        ],
        "meter_risk_table": [
            {"Meter_ID": _py(m), "max_score": float(s)} for m, s in meters.items()
        ],
    }


def flagged_rows(result: pd.DataFrame) -> pd.DataFrame:
    """Rows with an explanation, highest risk first."""
    flagged = result[result["Primary_Reason"] != BELOW_THRESHOLD]
    return flagged.sort_values("Final_Risk_Score", ascending=False, kind="stable")


def top_alerts(result: pd.DataFrame, n: int = 20, per_meter: bool = True) -> pd.DataFrame:
    """Top-N highest-risk records, optionally one per meter."""
    flagged = flagged_rows(result)
    if per_meter:
        flagged = flagged.groupby("Meter_ID", sort=False).head(1)
    return flagged.head(n)
