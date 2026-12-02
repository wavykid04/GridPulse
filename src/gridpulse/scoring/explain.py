"""Vectorised plain-English explanation of each scored row."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

BELOW_THRESHOLD = "Below threshold"
IF_ONLY = "Isolation Forest anomaly (no dominant rule)"
SECONDARY_MIN = 0.5


def _fmt(values: np.ndarray) -> np.ndarray:
    return np.char.mod("%.2f", np.round(values.astype("float64"), 2))


def primary_reason(
    result: pd.DataFrame,
    threshold: float,
    rule_names: Sequence[str],
    descriptions: Mapping[str, str],
) -> pd.Series:
    """Explain every row without a row-wise ``apply``.

    Rows below ``threshold`` get ``"Below threshold"``. Flagged rows name the
    dominant rule, list other rules scoring above 0.5 and show the IF score.
    """
    n = len(result)
    out = np.full(n, BELOW_THRESHOLD, dtype=object)
    flagged = result["Final_Risk_Score"].to_numpy() >= threshold
    if not flagged.any():
        return pd.Series(out, index=result.index, name="Primary_Reason")

    names = np.asarray(list(rule_names), dtype=object)
    rules = result.loc[flagged, list(rule_names)].to_numpy(dtype="float64")
    top_idx = rules.argmax(axis=1)
    top_val = rules[np.arange(len(rules)), top_idx]

    secondary = np.full(len(rules), "", dtype=object)
    for j, name in enumerate(rule_names):
        hit = (rules[:, j] > SECONDARY_MIN) & (top_idx != j)
        if hit.any():
            piece = name + "=" + _fmt(rules[hit, j]).astype(object)
            sep = np.where(secondary[hit] == "", "", ", ")
            secondary[hit] = secondary[hit] + sep + piece
    sec_str = np.where(secondary == "", "", "; also: " + secondary)

    desc = np.asarray([descriptions.get(x, x) for x in names], dtype=object)[top_idx]
    if_vals = _fmt(result.loc[flagged, "Isolation_Forest_Score"].to_numpy()).astype(object)
    text = (
        desc
        + " ["
        + names[top_idx]
        + "="
        + _fmt(top_val).astype(object)
        + sec_str
        + "] (IF="
        + if_vals
        + ")"
    )
    out[flagged] = np.where(top_val <= 0, IF_ONLY, text)
    return pd.Series(out, index=result.index, name="Primary_Reason")
