import numpy as np
import pandas as pd
import pytest

from conftest import write_uci_file
from gridpulse.data.sources import load_hourly
from gridpulse.features.rules import RULE_NAMES
from gridpulse.model.registry import ModelNotFoundError, ModelRegistry
from gridpulse.model.score import OUTPUT_COLUMNS, score
from gridpulse.model.train import TrainParams, train

PARAMS = TrainParams(n_estimators=50)
NUMERIC = ["Isolation_Forest_Score", "Rule_Score", "Final_Risk_Score", *RULE_NAMES]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("cal")
    ref = write_uci_file(root / "ref.txt", seed=1)
    registry = ModelRegistry(root / "models")
    version = registry.save(train(load_hourly(ref, n_meters=5), PARAMS))
    new = write_uci_file(root / "new.txt", seed=7, negative_rows=range(900, 960))
    return registry, version, new


def test_registry_layout_and_metadata(trained):
    registry, version, _ = trained
    assert registry.active_version() == version
    d = registry.root / version
    for name in ("model.joblib", "calibration.json", "metadata.json"):
        assert (d / name).exists()
    meta = registry.metadata(version)
    for key in ("version", "created_at", "data_window", "params", "sklearn_version"):
        assert key in meta
    assert meta["params"]["n_estimators"] == 50
    assert meta["data_window"]["n_meters"] == 5


def test_same_file_scored_twice_is_identical(trained):
    registry, _, new = trained
    df = load_hourly(new, n_meters=5)
    _, b1 = registry.load()
    _, b2 = registry.load()
    a = score(df, b1)
    b = score(load_hourly(new, n_meters=5), b2)
    assert list(a.columns) == OUTPUT_COLUMNS
    pd.testing.assert_frame_equal(a, b)


def test_subset_scores_match_full_file(trained):
    registry, _, new = trained
    _, bundle = registry.load()
    df = load_hourly(new, n_meters=5)
    full = score(df, bundle)
    keep = [1, 3]
    sub = score(df[df["Meter_ID"].isin(keep)], bundle)
    expected = full[full["Meter_ID"].isin(keep)]
    pd.testing.assert_frame_equal(sub, expected)


def test_scores_independent_of_other_meters_values(trained):
    """Changing one meter's data must not move another meter's scores."""
    registry, _, new = trained
    _, bundle = registry.load()
    df = load_hourly(new, n_meters=5)
    base = score(df, bundle)
    perturbed = df.copy()
    m2 = perturbed["Meter_ID"] == 2
    perturbed.loc[m2, "Global_active_power"] *= 10
    out = score(perturbed, bundle)
    other = base["Meter_ID"] != 2
    np.testing.assert_array_equal(
        base.loc[other, NUMERIC].to_numpy(), out.loc[other, NUMERIC].to_numpy()
    )


def test_scores_in_unit_interval(trained):
    registry, _, new = trained
    _, bundle = registry.load()
    out = score(load_hourly(new, n_meters=5), bundle)
    for col in NUMERIC:
        assert out[col].between(0, 1).all(), col


def test_registry_missing_model(tmp_path):
    registry = ModelRegistry(tmp_path / "none")
    with pytest.raises(ModelNotFoundError):
        registry.load()
    with pytest.raises(ValueError):
        registry.load("../escape")


def test_set_active_switches_version(trained, tmp_path):
    registry, version, new = trained
    df = load_hourly(new, n_meters=5)
    v2 = registry.save(train(df, PARAMS), activate=False)
    assert registry.active_version() == version
    registry.set_active(v2)
    assert registry.active_version() == v2
    assert set(registry.list_versions()) >= {version, v2}
    registry.set_active(version)
