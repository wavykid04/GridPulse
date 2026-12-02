"""Peer/cluster residual detector.

Normal daily load *shapes* from the training window are clustered with
KMeans; every meter is assigned to its dominant cluster. For each day the
detector measures

* level drift: the meter's daily kWh relative to the median of its cluster
  peers on the same date (all meters if fewer than 3 peers report that
  day), as a robust z-score against the meter's own training ratio
  (smoothed with an exponential moving average so a sustained drift
  accumulates), and
* shape drift: distance of the day's normalised shape from the meter's
  cluster centroid, relative to the training distribution of that distance.

Comparing against peers on the same date cancels weather, festivals and
feeder-wide supply conditions that move every household together.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from gridpulse.data.days import MeterDays
from gridpulse.detectors.base import Detector, register
from gridpulse.features.rules import normalised_shape

MIN_PEERS = 3


@register("peer")
class PeerDetector(Detector):
    description = "KMeans load-shape clusters; drift of meter vs cluster peers"
    independent = False
    context_days = 14

    def __init__(self, n_clusters: int = 6, random_state: int = 42, halflife: float = 3.0) -> None:
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.halflife = halflife
        self.kmeans: Any = None
        self.meter_cluster: dict[str, int] = {}
        self.ratio_med: dict[str, float] = {}
        self.ratio_mad: dict[str, float] = {}
        self.dist_med = 0.0
        self.dist_scale = 1.0

    def _assign(self, days: MeterDays) -> pd.Series:
        shape = pd.DataFrame(normalised_shape(days), index=days.index)
        shape = shape[days.valid_days().to_numpy()]
        out: dict[str, int] = {}
        for meter, grp in shape.groupby(level="Meter_ID", sort=False):
            if str(meter) in self.meter_cluster:
                out[str(meter)] = self.meter_cluster[str(meter)]
            elif len(grp):
                med = np.nan_to_num(grp.median().to_numpy()[None, :])
                out[str(meter)] = int(self.kmeans.predict(med)[0])
        meters = days.index.get_level_values("Meter_ID")
        return pd.Series([out.get(m, -1) for m in meters], index=days.index)

    def _log_ratio(self, days: MeterDays, cluster: pd.Series) -> pd.Series:
        daily = days.daily_kwh()
        frame = pd.DataFrame({"daily": daily, "cluster": cluster})
        frame["date"] = days.dates
        grp = frame.groupby(["cluster", "date"])["daily"]
        peer = grp.transform("median")
        n_peers = grp.transform("count")
        everyone = frame.groupby("date")["daily"].transform("median")
        peer = peer.where(n_peers >= MIN_PEERS, everyone)  # tiny cluster: compare with all
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.log((daily + 0.05) / (peer + 0.05))
        return ratio.replace([np.inf, -np.inf], np.nan)

    def _shape_dist(self, days: MeterDays, cluster: pd.Series) -> np.ndarray:
        shape = np.nan_to_num(normalised_shape(days), nan=1 / 48)
        cents = self.kmeans.cluster_centers_
        idx = np.clip(cluster.to_numpy(), 0, len(cents) - 1)
        dist: np.ndarray = np.abs(shape - cents[idx]).sum(axis=1)
        return dist

    def fit(self, days: MeterDays) -> PeerDetector:
        from sklearn.cluster import KMeans

        valid = days.valid_days().to_numpy()
        shape = normalised_shape(days)[valid]
        n_meters = len(set(days.index.get_level_values("Meter_ID")[valid]))
        k = max(1, min(self.n_clusters, n_meters // MIN_PEERS, len(shape)))
        self.kmeans = KMeans(n_clusters=k, n_init=10, random_state=self.random_state)
        labels = self.kmeans.fit_predict(np.nan_to_num(shape, nan=1 / 48))
        meters = days.index.get_level_values("Meter_ID")[valid]
        lab = pd.Series(labels, index=meters)
        self.meter_cluster = {
            str(m): int(g.mode().iloc[0]) for m, g in lab.groupby(level=0, sort=False)
        }
        cluster = self._assign(days)
        ratio = self._log_ratio(days, cluster)
        grp = ratio.groupby(level="Meter_ID")
        self.ratio_med = grp.median().dropna().to_dict()
        mad = grp.apply(lambda r: float(np.nanmedian(np.abs(r - np.nanmedian(r)))))
        self.ratio_mad = mad.clip(lower=0.05).fillna(0.2).to_dict()
        dist = self._shape_dist(days, cluster)[valid]
        self.dist_med = float(np.median(dist)) if dist.size else 0.0
        q75, q25 = np.percentile(dist, [75, 25]) if dist.size else (1.0, 0.0)
        self.dist_scale = float(max(q75 - q25, 1e-3))
        return self

    def score(self, days: MeterDays) -> pd.Series:
        cluster = self._assign(days)
        ratio = self._log_ratio(days, cluster)
        meters = days.index.get_level_values("Meter_ID")
        fallback_med = ratio.groupby(level="Meter_ID", sort=False).transform("median")
        med = pd.Series([self.ratio_med.get(m, np.nan) for m in meters], index=days.index)
        mad = pd.Series([self.ratio_mad.get(m, 0.2) for m in meters], index=days.index)
        z = (ratio - med.fillna(fallback_med)) / mad
        z_smooth = z.groupby(level="Meter_ID", sort=False).transform(
            lambda s: s.ewm(halflife=self.halflife, ignore_na=True).mean()
        )
        shape_z = (self._shape_dist(days, cluster) - self.dist_med) / self.dist_scale
        out = z_smooth.abs() + 0.5 * np.clip(shape_z, 0, None)
        return out.where(days.valid_days()).rename(self.name)
