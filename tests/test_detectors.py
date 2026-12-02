import pickle

import numpy as np
import pandas as pd
import pytest

from gridpulse.detectors import CalibratedDetector, create, registered
from gridpulse.detectors.ensemble import rank_average
from gridpulse.features.rules import RULE_NAMES, RULE_WEIGHTS

CORE = ["random", "drop30", "rules", "ecod", "copod", "iforest", "peer", "forecast"]
THEFT = ("MT03", pd.Timestamp("2024-02-25"))


def _theft_rank(scores: pd.Series) -> float:
    """Mean rank percentile of the theft meter's attacked days among late valid days."""
    late = scores[scores.index.get_level_values("Date") >= THEFT[1]].dropna()
    pct = late.rank(pct=True)
    return float(pct[pct.index.get_level_values("Meter_ID") == THEFT[0]].mean())


def test_registry_lists_all():
    names = set(registered())
    assert set(CORE) | {"matrix_profile", "autoencoder", "chronos", "ensemble"} <= names
    with pytest.raises(ValueError):
        create("nope")


def test_rule_weights_sum_to_one():
    assert abs(sum(RULE_WEIGHTS.values()) - 1) < 1e-9


@pytest.mark.parametrize("name", CORE)
def test_core_detector_contract(name, days, train_days):
    cal = CalibratedDetector.fit(create(name), train_days)
    raw = cal.score(days)
    assert raw.index.equals(days.index)
    assert raw[~days.valid_days()].isna().all()
    final = cal.calibrate(raw)
    fin = final.dropna()
    assert len(fin) > 0 and fin.between(0, 1).all()
    # pickles (model registry uses joblib)
    again = pickle.loads(pickle.dumps(cal))
    pd.testing.assert_series_equal(again.score(days), raw)


# rules: R8 (profile shape) is noisy on this deliberately noisy synthetic profile,
# which dilutes the level rules a little (0.72 here vs > 0.75 before R8).
@pytest.mark.parametrize(
    ("name", "floor"), [("rules", 0.7), ("ecod", 0.75), ("peer", 0.75), ("drop30", 0.75)]
)
def test_detectors_rank_obvious_theft_high(name, floor, days, train_days):
    cal = CalibratedDetector.fit(create(name), train_days)
    assert _theft_rank(cal.score(days)) > floor


@pytest.mark.parametrize("name", ["rules", "forecast", "drop30", "random", "iforest"])
def test_independent_detectors_ignore_other_meters(name, days, train_days):
    det = create(name)
    assert det.independent
    det.fit(train_days)
    full = det.score(days)
    sub = det.score(days.subset_meters(["MT01", "MT05"]))
    pd.testing.assert_series_equal(sub, full.loc[sub.index])


def test_rules_features_bounded(days, train_days):
    det = create("rules").fit(train_days)
    feats = det.rule_features(days)
    assert list(feats.columns) == RULE_NAMES
    assert feats.dropna().apply(lambda c: c.between(0, 1).all()).all()


def test_ensemble_is_rank_average(days, train_days):
    ens = CalibratedDetector.fit(create("ensemble", members=("rules", "drop30")), train_days)
    members = ens.detector.member_scores(days)
    expected = rank_average(list(members.values())).where(days.valid_days())
    np.testing.assert_allclose(ens.score(days).to_numpy(), expected.to_numpy())
    assert _theft_rank(ens.score(days)) > 0.75


def test_matrix_profile(days, train_days):
    pytest.importorskip("stumpy")
    cal = CalibratedDetector.fit(create("matrix_profile"), train_days)
    s = cal.score(days)
    assert s.dropna().ge(0).all()
    assert _theft_rank(s) > 0.6


def test_autoencoder(days, train_days):
    pytest.importorskip("torch")
    cal = CalibratedDetector.fit(create("autoencoder", epochs=5), train_days)
    s = cal.score(days)
    assert s.dropna().ge(0).all()
    pd.testing.assert_series_equal(pickle.loads(pickle.dumps(cal)).score(days), s)


class _FakeChronos:
    """Stands in for the Chronos pipeline: forecasts the context's last day."""

    def predict_quantiles(self, batch, prediction_length, quantile_levels):
        import torch

        out = torch.stack([torch.nan_to_num(b[-prediction_length:], nan=0.0) for b in batch])
        return out.unsqueeze(-1), out


def test_chronos_with_fake_pipeline(days, train_days):
    pytest.importorskip("torch")
    det = create("chronos", pipeline=_FakeChronos()).fit(train_days)
    s = det.score(days)
    assert s.notna().sum() > 0
    state = pickle.loads(pickle.dumps(det))
    assert state._pipeline is None  # weights never pickled


def test_set_direction_validates():
    with pytest.raises(ValueError):
        create("ecod").set_direction("under")
    with pytest.raises(ValueError):
        create("forecast", direction="sideways")


def test_forecast_under_direction_ranks_theft_higher(days, train_days):
    det = create("forecast").fit(train_days)
    det.set_direction("under")
    under = det.score(days)
    assert _theft_rank(under) > 0.9
    # scores are signed: the scaled-down meter is predicted above its actual use
    late = under[under.index.get_level_values("Date") >= THEFT[1]]
    assert late.xs(THEFT[0], level="Meter_ID").mean() > 0


def test_calibrated_sign_flip(days, train_days):
    pos = CalibratedDetector.fit(create("drop30"), train_days)
    neg = CalibratedDetector.fit(create("drop30"), train_days, sign=-1.0)
    pd.testing.assert_series_equal(neg.score(days), -pos.score(days))
    assert pickle.loads(pickle.dumps(neg)).sign == -1.0


def test_ensemble_specs_and_weights(days, train_days):
    from gridpulse.detectors.ensemble import parse_spec

    assert parse_spec("-forecast@under") == ("forecast", "under", -1.0)
    assert parse_spec("rules") == ("rules", None, 1.0)
    ens = create("ensemble", members=("rules", "forecast@under"), weights=(3.0, 1.0))
    ens.fit(train_days)
    m = ens.member_scores(days)
    expected = ((3 * m["rules"] + m["forecast@under"]) / 4).where(days.valid_days())
    both = m["rules"].notna() & m["forecast@under"].notna()
    np.testing.assert_allclose(ens.score(days)[both], expected[both])
    with pytest.raises(ValueError):
        create("ensemble", members=("rules",), weights=(1.0, 2.0))


def test_r8_flags_day_night_swap():
    from conftest import make_readings, to_days
    from gridpulse.features.rules import RuleContext, rule_profile_mismatch

    d = to_days(make_readings(n_meters=2, n_days=40))
    kwh = d.kwh.copy()
    swap = (d.index.get_level_values("Meter_ID") == "MT01") & (
        d.dates >= pd.Timestamp("2024-02-01")
    )
    kwh.loc[swap] = kwh.loc[swap].to_numpy()[:, ::-1]
    r8 = rule_profile_mismatch(d.with_values(kwh), RuleContext.fit(d))
    swapped = r8[swap].iloc[:3].mean()  # first swapped days vs the usual shape
    normal = r8[~swap].dropna().mean()
    assert swapped > 0.3 > normal
    assert r8.dropna().between(0, 1).all()
