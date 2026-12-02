import numpy as np
import pandas as pd
import pytest

from conftest import make_readings
from gridpulse.cli import main
from gridpulse.data.sources import load_days
from gridpulse.features.rules import RULE_DESCRIPTIONS, RULE_NAMES
from gridpulse.model.registry import ModelNotFoundError, ModelRegistry
from gridpulse.model.score import OUTPUT_COLUMNS, score
from gridpulse.model.train import train
from gridpulse.scoring.explain import BELOW_THRESHOLD, NO_RULE, primary_reason


def _reference_reason(row: pd.Series, threshold: float) -> str:
    """Row-wise implementation kept as an oracle for the vectorised one."""
    if row["Final_Risk_Score"] < threshold:
        return BELOW_THRESHOLD
    det = f" (ecod={row['Final_Risk_Score']:.2f})"
    scores = {r: row[r] for r in RULE_NAMES}
    if max(scores.values()) == 0:
        return NO_RULE + det
    top = max(scores, key=scores.get)
    sec = [f"{r}={scores[r]:.2f}" for r in RULE_NAMES if r != top and scores[r] > 0.5]
    sec_str = ("; also: " + ", ".join(sec)) if sec else ""
    return f"{RULE_DESCRIPTIONS[top]} [{top}={scores[top]:.2f}{sec_str}]{det}"


def test_vectorised_explanations_match_rowwise_reference():
    rng = np.random.default_rng(3)
    n = 500
    df = pd.DataFrame(rng.random((n, len(RULE_NAMES))), columns=RULE_NAMES)
    df.iloc[:20, :] = 0.0
    df["Final_Risk_Score"] = rng.random(n)
    df.loc[:19, "Final_Risk_Score"] = 0.95
    got = primary_reason(df, 0.6, RULE_NAMES, RULE_DESCRIPTIONS, "ecod")
    expected = df.apply(_reference_reason, axis=1, threshold=0.6)
    assert (got == expected).all()
    assert got.iloc[:20].str.startswith(NO_RULE).all()


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    root = tmp_path_factory.mktemp("pipe")
    ref = root / "ref.csv"
    make_readings(n_meters=6, n_days=50, seed=1).to_csv(ref, index=False)
    new = root / "new.parquet"
    make_readings(
        n_meters=6, n_days=40, seed=7, start="2024-02-20", theft_meter="MT02", theft_from_day=25
    ).to_parquet(new)
    return root, ref, new


@pytest.fixture(scope="module")
def registry(files):
    root, ref, _ = files
    reg = ModelRegistry(root / "models")
    reg.save(train(load_days(ref), detector="ecod"))
    return reg


def test_registry_layout_and_metadata(registry):
    version = registry.active_version()
    d = registry.root / version
    for name in ("model.joblib", "calibration.json", "metadata.json"):
        assert (d / name).exists()
    meta = registry.metadata(version)
    assert meta["detector"] == "ecod"
    assert meta["data_window"]["n_meters"] == 6
    for key in ("version", "created_at", "params", "sklearn_version"):
        assert key in meta


def test_score_contract_and_determinism(registry, files):
    _, _, new = files
    _, b1 = registry.load()
    _, b2 = registry.load()
    a = score(load_days(new), b1, threshold=0.9)
    b = score(load_days(new), b2, threshold=0.9)
    assert list(a.columns) == OUTPUT_COLUMNS
    assert a.index.name == "Timestamp"
    pd.testing.assert_frame_equal(a, b)
    for col in ["Final_Risk_Score", "Rule_Score", *RULE_NAMES]:
        assert a[col].between(0, 1).all(), col
    # the theft meter rises to the top after the attack starts
    late = a[a.index >= pd.Timestamp("2024-03-20")]
    top = late.groupby("Meter_ID")["Final_Risk_Score"].mean().idxmax()
    assert top == "MT02"


def test_registry_missing_model(tmp_path):
    registry = ModelRegistry(tmp_path / "none")
    with pytest.raises(ModelNotFoundError):
        registry.load()
    with pytest.raises(ValueError):
        registry.load("../escape")


def test_cli_train_score_models(files, tmp_path, capsys):
    _, ref, new = files
    common = ["--model-dir", str(tmp_path / "m")]
    assert main([*common, "train", "--data", str(ref), "--detector", "rules"]) == 0
    assert ModelRegistry(tmp_path / "m").active_version() is not None
    out, alerts = tmp_path / "out.parquet", tmp_path / "alerts.csv"
    args = ["score", "--data", str(new), "--threshold", "0.9"]
    assert main([*common, *args, "--output", str(out), "--alerts", str(alerts)]) == 0
    result = pd.read_parquet(out)
    assert list(result.columns) == OUTPUT_COLUMNS
    exported = pd.read_csv(alerts, index_col=0)
    assert len(exported) == int((result["Final_Risk_Score"] >= 0.9).sum())
    capsys.readouterr()
    assert main([*common, "models"]) == 0
    assert '"detector": "rules"' in capsys.readouterr().out
    assert main([*common, "detectors"]) == 0
    assert "ecod" in capsys.readouterr().out
