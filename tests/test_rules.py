import numpy as np
import pandas as pd
import pytest
from conftest import write_uci_file

from gridpulse.data.preprocess import NEGATIVE_FLAG_COL, clean_readings
from gridpulse.data.sources import load_hourly, load_uci
from gridpulse.features.build import build_features
from gridpulse.features.calibration import (
    Bounds,
    Calibration,
    fit_hourly_profile,
    fit_rule_bounds,
)
from gridpulse.features.rules import (
    RULE_NAMES,
    RULE_WEIGHTS,
    compute_raw_rules,
    rule_negative_reset,
)


def fitted_calibration(df: pd.DataFrame) -> Calibration:
    profile = fit_hourly_profile(df)
    raw = compute_raw_rules(df, profile)
    return Calibration(hourly_profile=profile, rule_bounds=fit_rule_bounds(raw))


def test_weights_sum_to_one():
    assert abs(sum(RULE_WEIGHTS.values()) - 1) < 1e-9


def test_every_rule_in_unit_interval(hourly_df):
    features = build_features(hourly_df, fitted_calibration(hourly_df))
    for col in [*RULE_NAMES, "Rule_Score"]:
        s = features[col]
        assert not s.isna().any(), col
        assert s.min() >= 0.0 and s.max() <= 1.0, (col, s.min(), s.max())


def test_rules_stay_bounded_on_out_of_range_data(hourly_df):
    cal = fitted_calibration(hourly_df)
    df = hourly_df.copy()
    night = df.index.hour.isin([1, 2, 3, 4, 5])
    df.loc[night, "Global_active_power"] *= 50
    features = build_features(df, cal)
    assert features["R2_irregular_tou"].between(0, 1).all()
    assert features["R2_irregular_tou"].max() == 1.0


def test_r4_fires_on_raw_negative_flag(hourly_df):
    df = hourly_df.copy()
    df.iloc[10, df.columns.get_loc(NEGATIVE_FLAG_COL)] = 1.0
    r4 = rule_negative_reset(df, [0.0] * 24)
    assert r4.max() == 1.0
    assert r4.min() >= 0


def test_negative_flag_computed_before_clipping(tmp_path):
    path = write_uci_file(tmp_path / "data.txt", n_minutes=600, negative_rows=range(100, 110))
    df = load_uci(path)
    assert (df["Global_active_power"] >= 0).all()
    assert df[NEGATIVE_FLAG_COL].sum() == 10


def test_r4_end_to_end_with_negative_readings(tmp_path):
    path = write_uci_file(tmp_path / "data.txt", negative_rows=range(500, 560))
    df = load_hourly(path, n_meters=3)
    features = build_features(df, fitted_calibration(df))
    assert features["R4_negative_reset"].max() > 0


def test_rule_score_not_collapsed_when_constant(hourly_df):
    df = hourly_df.copy()
    df["Global_active_power"] = np.float32(1.0)
    df[NEGATIVE_FLAG_COL] = np.float32(1.0)
    features = build_features(df, fitted_calibration(df))
    assert (features["Rule_Score"] > 0).all()


def test_bounds_degenerate_returns_zeros():
    assert (Bounds(1.0, 1.0).apply(np.array([0.5, 2.0])) == 0).all()


def test_clean_requires_columns():
    with pytest.raises(ValueError):
        clean_readings(pd.DataFrame({"Voltage": [1.0]}))
