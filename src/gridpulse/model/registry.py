"""Versioned model artifacts on the local filesystem.

Layout::

    <root>/
      ACTIVE                      # text file containing the active version
      <version>/
        model.joblib              # scaler, PCA, IsolationForest
        calibration.json          # fixed normalisation bounds + hourly profile
        metadata.json             # version, created_at, data window, params, versions
"""

from __future__ import annotations

import json
import logging
import os
import platform
import re
import secrets
import shutil
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

import gridpulse
from gridpulse.features.calibration import Calibration
from gridpulse.features.rules import RULE_NAMES
from gridpulse.model.train import ModelBundle, TrainParams

logger = logging.getLogger(__name__)

ACTIVE_FILE = "ACTIVE"
VERSION_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class ModelNotFoundError(LookupError):
    pass


class ModelRegistry:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _dir(self, version: str) -> Path:
        if not VERSION_RE.match(version):
            raise ValueError(f"invalid model version {version!r}")
        return self.root / version

    @staticmethod
    def new_version() -> str:
        return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3)

    def save(self, bundle: ModelBundle, activate: bool = True, version: str | None = None) -> str:
        """Persist ``bundle`` atomically and optionally make it the active version."""
        version = version or self.new_version()
        target = self._dir(version)
        if target.exists():
            raise FileExistsError(f"model version {version} already exists")
        self.root.mkdir(parents=True, exist_ok=True)

        metadata: dict[str, Any] = {
            "version": version,
            "created_at": datetime.now(UTC).isoformat(),
            "data_window": bundle.data_window,
            "params": bundle.params_dict(),
            "backend": bundle.backend,
            "rule_names": RULE_NAMES,
            "pca_components": int(bundle.pca.n_components_),
            "gridpulse_version": gridpulse.__version__,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "python_version": platform.python_version(),
        }
        tmp = Path(tempfile.mkdtemp(prefix=f".{version}-", dir=self.root))
        try:
            joblib.dump(
                {"scaler": bundle.scaler, "pca": bundle.pca, "iforest": bundle.iforest},
                tmp / "model.joblib",
            )
            (tmp / "calibration.json").write_text(
                json.dumps(bundle.calibration.to_dict(), indent=2)
            )
            (tmp / "metadata.json").write_text(json.dumps(metadata, indent=2))
            os.replace(tmp, target)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        logger.info("model saved", extra={"version": version, "path": str(target)})
        if activate:
            self.set_active(version)
        return version

    def set_active(self, version: str) -> None:
        if not (self._dir(version) / "metadata.json").exists():
            raise ModelNotFoundError(f"model version {version} not found")
        tmp = self.root / f".{ACTIVE_FILE}.tmp"
        tmp.write_text(version)
        os.replace(tmp, self.root / ACTIVE_FILE)
        logger.info("active model set", extra={"version": version})

    def active_version(self) -> str | None:
        path = self.root / ACTIVE_FILE
        if not path.exists():
            return None
        return path.read_text().strip() or None

    def list_versions(self) -> list[str]:
        if not self.root.exists():
            return []
        return sorted(
            p.name for p in self.root.iterdir() if p.is_dir() and (p / "metadata.json").exists()
        )

    def metadata(self, version: str) -> dict[str, Any]:
        path = self._dir(version) / "metadata.json"
        if not path.exists():
            raise ModelNotFoundError(f"model version {version} not found")
        data: dict[str, Any] = json.loads(path.read_text())
        return data

    def resolve(self, version: str | None = None) -> str:
        resolved = version or self.active_version()
        if resolved is None:
            raise ModelNotFoundError("no active model; run `gridpulse train` first")
        return resolved

    def load(self, version: str | None = None) -> tuple[str, ModelBundle]:
        """Load ``version`` (default: the active one). Returns (version, bundle)."""
        version = self.resolve(version)
        meta = self.metadata(version)
        if meta.get("sklearn_version") != sklearn.__version__:
            logger.warning(
                "model trained with a different scikit-learn version",
                extra={"trained": meta.get("sklearn_version"), "running": sklearn.__version__},
            )
        d = self._dir(version)
        objs = joblib.load(d / "model.joblib")
        calibration = Calibration.from_dict(json.loads((d / "calibration.json").read_text()))
        bundle = ModelBundle(
            scaler=objs["scaler"],
            pca=objs["pca"],
            iforest=objs["iforest"],
            calibration=calibration,
            params=TrainParams(**meta["params"]),
            backend=meta.get("backend", "scikit-learn"),
            data_window=meta.get("data_window", {}),
        )
        return version, bundle
