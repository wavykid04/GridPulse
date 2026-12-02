"""Zero-shot forecast residual with Chronos-Bolt (optional extra ``chronos``).

For each meter-day the previous ``context_days`` days (outage slots left as
NaN, which Chronos-Bolt treats as missing) are fed to the pretrained
``amazon/chronos-bolt-small`` model on CPU, which forecasts the next 48
half-hours. The score is the mean absolute difference between the actual
and the median forecast, divided by the meter's training mean slot energy.
Nothing is trained; ``fit`` only stores per-meter scales.

Ansari et al., "Chronos: Learning the Language of Time Series", TMLR 2024.
The model weights are downloaded from the Hugging Face Hub on first use.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.data.preprocess import SLOTS_PER_DAY
from gridpulse.detectors.base import Detector, register

DEFAULT_MODEL = "amazon/chronos-bolt-small"


def load_pipeline(model_id: str = DEFAULT_MODEL) -> Any:
    import torch
    from chronos import BaseChronosPipeline

    return BaseChronosPipeline.from_pretrained(
        model_id, device_map="cpu", torch_dtype=torch.float32
    )


@register("chronos")
class ChronosDetector(Detector):
    description = "Chronos-Bolt (small) zero-shot forecast residual"
    independent = True
    context_days = 7
    directions = ("abs", "under")

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        batch_size: int = 128,
        pipeline: Any = None,
        direction: str = "abs",
    ) -> None:
        self.set_direction(direction)
        self.model_id = model_id
        self.batch_size = batch_size
        self._pipeline = pipeline
        self.scale: dict[str, float] = {}

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_pipeline"] = None  # never pickle the network weights
        return state

    @property
    def pipeline(self) -> Any:
        if self._pipeline is None:
            self._pipeline = load_pipeline(self.model_id)
        return self._pipeline

    def fit(self, days: MeterDays) -> ChronosDetector:
        kwh = days.kwh.where(days.valid_days(), np.nan)
        self.scale = kwh.stack().groupby(level="Meter_ID").mean().clip(lower=1e-3).to_dict()
        return self

    def _median_forecast(self, contexts: list[np.ndarray]) -> np.ndarray:
        import torch

        out = []
        for i in range(0, len(contexts), self.batch_size):
            batch = [
                torch.tensor(c, dtype=torch.float32) for c in contexts[i : i + self.batch_size]
            ]
            q, _mean = self.pipeline.predict_quantiles(
                batch, prediction_length=SLOTS_PER_DAY, quantile_levels=[0.5]
            )
            out.append(q[..., 0].numpy())
        return np.concatenate(out, axis=0) if out else np.empty((0, SLOTS_PER_DAY))

    def score(self, days: MeterDays) -> pd.Series:
        out = pd.Series(np.nan, index=days.index, name=self.name)
        valid = days.valid_days().to_numpy()
        ctx_len = self.context_days
        contexts: list[np.ndarray] = []
        targets: list[np.ndarray] = []
        positions: list[int] = []
        scales: list[float] = []
        meters = days.index.get_level_values("Meter_ID")
        kwh = days.kwh.to_numpy(dtype="float64")
        start = 0
        for meter in days.meters:
            n = int((meters == meter).sum())
            block = kwh[start : start + n]
            sc = self.scale.get(
                meter, float(np.nanmean(block)) if np.isfinite(block).any() else 1.0
            )
            for j in range(ctx_len, n):
                if not valid[start + j]:
                    continue
                ctx = block[j - ctx_len : j].ravel()
                if np.isfinite(ctx).sum() < SLOTS_PER_DAY:
                    continue
                contexts.append(ctx)
                targets.append(block[j])
                positions.append(start + j)
                scales.append(max(sc, 1e-3))
            start += n
        if not contexts:
            return out
        pred = self._median_forecast(contexts)
        diff = pred - np.vstack(targets)  # > 0 where actual is below the forecast
        err = diff if self.direction == "under" else np.abs(diff)
        with np.errstate(invalid="ignore"):
            per_day = np.nansum(err, axis=1) / np.isfinite(err).sum(axis=1)
        out.iloc[positions] = per_day / np.asarray(scales)
        return out
