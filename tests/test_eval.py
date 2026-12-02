import json

import numpy as np
import pandas as pd
import pytest

from conftest import make_readings, to_days
from gridpulse.eval import metrics as mt
from gridpulse.eval.inject import ATTACKS, inject
from gridpulse.eval.runner import EvalConfig, run

SPLIT, END = pd.Timestamp("2024-02-20"), pd.Timestamp("2024-03-11")


@pytest.fixture(scope="module")
def clean_days():
    return to_days(make_readings(n_meters=10, n_days=70, outage_days=(60,)))


@pytest.mark.parametrize("attack", ATTACKS)
def test_injection_families(clean_days, attack):
    rng = np.random.default_rng(3)
    new, injs, labels = inject(clean_days, SPLIT, END, rng, frac=0.2, attacks=(attack,))
    assert len(injs) == 2
    for i in injs:
        assert i.attack == attack
        assert SPLIT <= i.start < i.end <= END
        assert 7 <= (i.end - i.start).days <= 60 or (i.end - i.start).days == (END - SPLIT).days
    assert labels.sum() == sum((i.end - i.start).days for i in injs)
    # outages stay missing
    assert new.kwh.isna().equals(clean_days.kwh.isna())
    # untouched rows identical
    pd.testing.assert_frame_equal(new.kwh[~labels], clean_days.kwh[~labels])
    if attack in ("f1_scale", "f3_cap", "f4_varying", "f2_zero"):
        assert new.daily_kwh()[labels].sum() < clean_days.daily_kwh()[labels].sum()


def test_injected_current_consistent_with_kwh(clean_days):
    rng = np.random.default_rng(0)
    new, _, labels = inject(clean_days, SPLIT, END, rng, frac=0.3, attacks=("f1_scale",))
    hours = 0.5

    def ratio(d):
        return (d.voltage * d.current * hours / 1000 / d.kwh)[labels].stack()

    np.testing.assert_allclose(ratio(new).median(), ratio(clean_days).median(), rtol=0.02)


def test_metrics_basic():
    y = np.array([0, 0, 1, 1, 0, 1], dtype=bool)
    s = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7])
    assert mt.pr_auc(y, s) == pytest.approx(1.0)
    assert mt.roc_auc(y, s) == pytest.approx(1.0)
    assert np.isnan(mt.pr_auc(np.zeros(3, bool), s[:3]))
    ms = pd.Series([0.9, 0.1, 0.5, 0.2], index=list("abcd"))
    ml = pd.Series([True, False, False, True], index=list("abcd"))
    assert mt.precision_at_k(ml, ms, 0.25) == 1.0
    assert mt.precision_at_k(ml, ms, 0.5) == 0.5


def test_soft_labels_and_vus():
    lab = np.array([0, 0, 0, 1, 1, 0, 0, 0], dtype=bool)
    soft = mt.soft_labels(lab, 2)
    assert soft[3] == soft[4] == 1 and 0 < soft[2] < 1 and soft[0] == 0
    assert soft[2] > soft[1]
    idx = pd.MultiIndex.from_product([["A", "B"], range(8)], names=["Meter_ID", "Date"])
    labels = pd.Series(np.r_[lab, np.zeros(8, bool)], index=idx)
    perfect = labels.astype(float)
    groups = pd.Series(idx.get_level_values(0), index=idx)
    mask = pd.Series(True, index=idx)
    assert mt.vus_pr(groups, labels, perfect, mask, max_buffer=0) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    noisy = pd.Series(rng.random(16), index=idx)
    assert mt.vus_pr(groups, labels, noisy, mask) < mt.vus_pr(groups, labels, perfect, mask)


def test_detection_delay():
    idx = pd.MultiIndex.from_product(
        [["A", "B"], pd.date_range("2024-01-01", periods=10)], names=["Meter_ID", "Date"]
    )
    labels = pd.Series(False, index=idx)
    labels.loc[("A", slice("2024-01-04", "2024-01-08"))] = True
    scores = pd.Series(0.1, index=idx)
    scores.loc[("A", pd.Timestamp("2024-01-06"))] = 0.9
    valid = pd.Series(True, index=idx)
    d = mt.detection_delays(scores, labels, valid, {"A": pd.Timestamp("2024-01-04")})
    assert d == {"A": 2.0}


def test_runner_end_to_end(clean_days, tmp_path, monkeypatch):
    """Also checks that orientation and ensemble weights never see evaluation data."""
    pytest.importorskip("matplotlib")
    from gridpulse.eval import runner
    from gridpulse.eval.report import write_reports

    seen = []
    real_validate = runner.validate

    def spy(train, split, *args, **kwargs):
        seen.append(train.dates.max())
        return real_validate(train, split, *args, **kwargs)

    monkeypatch.setattr(runner, "validate", spy)

    cfg = EvalConfig(
        train_start="2024-01-01",
        split=str(SPLIT.date()),
        eval_end=str(END.date()),
        seeds=(0, 1),
        frac=0.2,
        min_train_days=20,
        min_eval_days=10,
        detectors=("random", "drop30", "rules", "ecod", "peer", "forecast"),
        val_days=20,
    )
    result = run(clean_days, cfg)
    assert result["data"]["meters_kept"] == 10
    s = result["summary"]
    assert {"random", "rules", "ensemble", "ensemble_top3"} <= set(s)
    val = result["validation"]
    assert val["val_end"] == str(SPLIT.date())
    assert set(val["choices"]) == set(cfg.detectors)
    assert val["choices"]["random"]["spec"] == "random"  # floors keep their definition
    assert len(seen) == 1 and seen[0] < SPLIT  # validation got training days only
    for row in s.values():
        assert 0 <= row["day_roc_auc"]["mean"] <= 1
    public = write_reports(result, tmp_path)
    assert (tmp_path / "results.md").exists() and (tmp_path / "pr_curves.png").exists()
    loaded = json.loads((tmp_path / "results.json").read_text())
    assert loaded["best_detector"] == public["best_detector"]
    assert len(loaded["real_data_top_windows"]) > 0
    assert "| Detector |" in (tmp_path / "results.md").read_text(encoding="utf-8")


def test_validation_refuses_eval_window(clean_days):
    from gridpulse.eval.validation import validate

    with pytest.raises(ValueError):
        validate(clean_days, SPLIT, ("rules",), val_days=20)
