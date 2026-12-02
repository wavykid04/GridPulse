"""Fit calibration + StandardScaler + PCA + IsolationForest on a reference window."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from gridpulse.features.calibration import (
    Calibration,
    fit_bounds,
    fit_hourly_profile,
    fit_rule_bounds,
)
from gridpulse.features.rules import RULE_NAMES, compute_raw_rules

logger = logging.getLogger(__name__)

IF_LOWER_Q = 0.001
IF_UPPER_Q = 0.999


@dataclass(frozen=True)
class TrainParams:
    n_estimators: int = 200
    contamination: float = 0.05
    pca_variance: float = 0.95
    random_state: int = 42
    max_samples: str | int = "auto"
    use_gpu: bool = False


@dataclass
class ModelBundle:
    """A trained, self-contained scoring model."""

    scaler: StandardScaler
    pca: PCA
    iforest: Any
    calibration: Calibration
    params: TrainParams
    backend: str = "scikit-learn"
    data_window: dict[str, Any] = field(default_factory=dict)

    def anomaly(self, X: np.ndarray) -> np.ndarray:
        """Raw anomaly score (higher = more anomalous); deterministic per row."""
        X_pca = self.pca.transform(self.scaler.transform(X))
        raw = self.iforest.decision_function(X_pca)
        if hasattr(raw, "get"):  # cupy array from cuML
            raw = raw.get()
        return -np.asarray(raw, dtype="float64")

    def params_dict(self) -> dict[str, Any]:
        return asdict(self.params)


def _isolation_forest(params: TrainParams) -> tuple[Any, str]:
    kwargs: dict[str, Any] = {
        "n_estimators": params.n_estimators,
        "contamination": params.contamination,
        "max_samples": params.max_samples,
        "random_state": params.random_state,
    }
    if params.use_gpu:
        try:
            from cuml.ensemble import IsolationForest as CuIsolationForest

            logger.info("using cuML IsolationForest")
            return CuIsolationForest(**kwargs), "cuml"
        except ImportError:
            logger.warning("use_gpu set but cuML is not installed; falling back to scikit-learn")
    return IsolationForest(n_jobs=-1, **kwargs), "scikit-learn"


def describe_window(df: pd.DataFrame) -> dict[str, Any]:
    idx = pd.to_datetime(df.index)
    return {
        "start": str(idx.min()) if len(df) else None,
        "end": str(idx.max()) if len(df) else None,
        "n_rows": len(df),
        "n_meters": int(df["Meter_ID"].nunique()),
    }


def train(df: pd.DataFrame, params: TrainParams | None = None) -> ModelBundle:
    """Train a model on an hourly per-meter frame (see ``data.sources.load_hourly``)."""
    params = params or TrainParams()
    if len(df) < 10:
        raise ValueError("need at least 10 hourly rows to train")

    profile = fit_hourly_profile(df)
    raw = compute_raw_rules(df, profile)
    calibration = Calibration(hourly_profile=profile, rule_bounds=fit_rule_bounds(raw))
    X = calibration.apply_rules(raw)[RULE_NAMES].to_numpy(dtype="float32")

    scaler = StandardScaler().fit(X)
    pca = PCA(n_components=params.pca_variance, svd_solver="full", random_state=params.random_state)
    X_pca = pca.fit_transform(scaler.transform(X))
    logger.info(
        "pca fitted",
        extra={
            "components": int(pca.n_components_),
            "variance": float(pca.explained_variance_ratio_.sum()),
        },
    )

    iforest, backend = _isolation_forest(params)
    iforest.fit(X_pca)
    bundle = ModelBundle(
        scaler=scaler,
        pca=pca,
        iforest=iforest,
        calibration=calibration,
        params=params,
        backend=backend,
        data_window=describe_window(df),
    )
    calibration.if_bounds = fit_bounds(bundle.anomaly(X), IF_UPPER_Q, IF_LOWER_Q)
    logger.info("model trained", extra={"backend": backend, **bundle.data_window})
    return bundle
