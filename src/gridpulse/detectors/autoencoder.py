"""Small 1-D convolutional autoencoder over daily load vectors (PyTorch CPU, extra ``deep``).

One model is shared by all meters. Inputs are the 48 half-hour values divided
by the meter's training mean per slot (so a uniform drop shows up as a level
change the model has rarely seen), clipped to [0, 8]. The score is the mean
squared reconstruction error of the day.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.data.preprocess import SLOTS_PER_DAY
from gridpulse.detectors.base import Detector, register

CLIP = 8.0


def _build(latent: int) -> Any:
    import torch
    from torch import nn

    class ConvAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv1d(1, 16, 5, padding=2),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(16, 32, 5, padding=2),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Flatten(),
                nn.Linear(32 * 12, latent),
            )
            self.dec_fc = nn.Linear(latent, 32 * 12)
            self.dec = nn.Sequential(
                nn.ConvTranspose1d(32, 16, 4, stride=2, padding=1),
                nn.ReLU(),
                nn.ConvTranspose1d(16, 1, 4, stride=2, padding=1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            z = self.enc(x)
            h = torch.relu(self.dec_fc(z)).view(-1, 32, 12)
            out: torch.Tensor = self.dec(h)
            return out

    return ConvAE()


@register("autoencoder")
class AutoencoderDetector(Detector):
    description = "1-D conv autoencoder reconstruction error (PyTorch, CPU)"
    independent = True
    context_days = 0
    directions = ("abs", "under")

    def __init__(
        self,
        latent: int = 8,
        epochs: int = 30,
        batch_size: int = 256,
        random_state: int = 42,
        direction: str = "abs",
    ) -> None:
        self.set_direction(direction)
        self.latent = latent
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.state: dict[str, Any] | None = None
        self.scale: dict[str, np.ndarray] = {}

    def _inputs(self, days: MeterDays) -> np.ndarray:
        filled = days.filled_kwh().to_numpy(dtype="float64")
        meters = days.index.get_level_values("Meter_ID")
        fallback = days.kwh.groupby(level="Meter_ID", sort=False).transform("mean").to_numpy()
        sc = (
            np.vstack([self.scale.get(m, np.full(SLOTS_PER_DAY, np.nan)) for m in meters])
            if len(days)
            else np.empty((0, SLOTS_PER_DAY))
        )
        sc = np.where(np.isfinite(sc), sc, fallback)
        sc = np.nan_to_num(sc, nan=1.0)
        sc = np.maximum(sc, 1e-3)
        out: np.ndarray = np.clip(filled / sc, 0, CLIP).astype("float32")
        return out

    def fit(self, days: MeterDays) -> AutoencoderDetector:
        import torch

        torch.manual_seed(self.random_state)
        valid = days.valid_days().to_numpy()
        kwh = days.kwh.where(days.valid_days(), np.nan)
        self.scale = {
            str(m): g.mean().to_numpy(dtype="float64")
            for m, g in kwh.groupby(level="Meter_ID", sort=False)
        }
        X = torch.from_numpy(self._inputs(days)[valid]).unsqueeze(1)
        model = _build(self.latent)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        gen = torch.Generator().manual_seed(self.random_state)
        model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(X), generator=gen)
            for i in range(0, len(X), self.batch_size):
                batch = X[perm[i : i + self.batch_size]]
                opt.zero_grad()
                loss = torch.mean((model(batch) - batch) ** 2)
                loss.backward()
                opt.step()
        self.state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        return self

    def score(self, days: MeterDays) -> pd.Series:
        import torch

        if self.state is None:
            raise RuntimeError("detector not fitted")
        model = _build(self.latent)
        model.load_state_dict(self.state)
        model.eval()
        X = torch.from_numpy(self._inputs(days)).unsqueeze(1)
        with torch.no_grad():
            if not len(X):
                err = np.empty(0)
            elif self.direction == "under":  # input below its reconstruction
                err = (model(X) - X).mean(dim=(1, 2)).numpy()
            else:
                err = ((model(X) - X) ** 2).mean(dim=(1, 2)).numpy()
        return self._series(err, days).where(days.valid_days())
