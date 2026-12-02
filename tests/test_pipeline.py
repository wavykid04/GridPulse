import numpy as np
import pandas as pd

from conftest import write_uci_file
from gridpulse.cli import main
from gridpulse.features.rules import RULE_DESCRIPTIONS, RULE_NAMES
from gridpulse.model.registry import ModelRegistry
from gridpulse.model.score import OUTPUT_COLUMNS
from gridpulse.scoring.explain import BELOW_THRESHOLD, IF_ONLY, primary_reason


def _reference_reason(row: pd.Series, threshold: float) -> str:
    """The prototype's row-wise implementation, kept as an oracle."""
    if row["Final_Risk_Score"] < threshold:
        return BELOW_THRESHOLD
    scores = {r: row[r] for r in RULE_NAMES}
    if max(scores.values()) == 0:
        return IF_ONLY
    top = max(scores, key=scores.get)
    sec = [f"{r}={scores[r]:.2f}" for r in RULE_NAMES if r != top and scores[r] > 0.5]
    sec_str = ("; also: " + ", ".join(sec)) if sec else ""
    return (
        f"{RULE_DESCRIPTIONS[top]} [{top}={scores[top]:.2f}{sec_str}] "
        f"(IF={row['Isolation_Forest_Score']:.2f})"
    )


def test_vectorised_explanations_match_rowwise_reference():
    rng = np.random.default_rng(3)
    n = 500
    df = pd.DataFrame(rng.random((n, len(RULE_NAMES))), columns=RULE_NAMES)
    df.iloc[:20, :] = 0.0
    df["Isolation_Forest_Score"] = rng.random(n)
    df["Final_Risk_Score"] = rng.random(n)
    df.loc[:19, "Final_Risk_Score"] = 0.95
    got = primary_reason(df, 0.6, RULE_NAMES, RULE_DESCRIPTIONS)
    expected = df.apply(_reference_reason, axis=1, threshold=0.6)
    assert (got == expected).all()
    assert (got.iloc[:20] == IF_ONLY).all()


def test_cli_train_then_score(tmp_path):
    ref = write_uci_file(tmp_path / "ref.txt")
    new = write_uci_file(tmp_path / "new.txt", seed=5, negative_rows=range(100, 200))
    models = tmp_path / "models"
    common = ["--model-dir", str(models)]
    assert (
        main([*common, "train", "--data", str(ref), "--meters", "4", "--n-estimators", "30"]) == 0
    )
    assert ModelRegistry(models).active_version() is not None

    out_pq, alerts = tmp_path / "out.parquet", tmp_path / "alerts.csv"
    args = ["score", "--data", str(new), "--meters", "4", "--threshold", "0.5"]
    main([*common, *args, "--output", str(out_pq), "--alerts", str(alerts)])
    result = pd.read_parquet(out_pq)
    assert list(result.columns) == OUTPUT_COLUMNS
    assert result.index.name == "Timestamp"
    exported = pd.read_csv(alerts, index_col=0)
    assert (exported["Final_Risk_Score"] >= 0.5).all()
    assert len(exported) == int((result["Final_Risk_Score"] >= 0.5).sum())

    out_csv = tmp_path / "out.csv"
    main([*common, *args, "--output", str(out_csv), "--alerts", str(alerts)])
    again = pd.read_csv(out_csv, index_col=0)
    np.testing.assert_allclose(
        again["Final_Risk_Score"].to_numpy(), result["Final_Risk_Score"].to_numpy(), atol=1e-4
    )


def test_cli_run_matches_legacy_flags(tmp_path):
    data = write_uci_file(tmp_path / "d.txt")
    out, alerts = tmp_path / "o.csv", tmp_path / "a.csv"
    argv = [
        "--model-dir",
        str(tmp_path / "m"),
        "run",
        "--data",
        str(data),
        "--meters",
        "3",
        "--chunksize",
        "1000",
        "--contamination",
        "0.05",
        "--n-estimators",
        "20",
        "--pca-variance",
        "0.9",
        "--threshold",
        "0.6",
        "--output",
        str(out),
        "--alerts",
        str(alerts),
        "--save-models",
    ]
    assert main(argv) == 0
    assert out.exists() and alerts.exists()
    assert ModelRegistry(tmp_path / "m").active_version() is not None


def test_meter_source_roundtrip(tmp_path):
    from gridpulse.data.sources import load_hourly, sniff_source

    ts = pd.date_range("2024-01-01", periods=48 * 60, freq="1min")
    frames = []
    for m in ("A", "B"):
        frames.append(
            pd.DataFrame(
                {
                    "meter_id": m,
                    "timestamp": ts,
                    "Global_active_power": 1.0,
                    "Voltage": 240.0,
                    "Global_intensity": 4.2,
                }
            )
        )
    raw = pd.concat(frames)
    raw.iloc[5, raw.columns.get_loc("Global_active_power")] = -2.0
    csv = tmp_path / "m.csv"
    raw.to_csv(csv, index=False)
    pq = tmp_path / "m.parquet"
    raw.to_parquet(pq)
    assert sniff_source(csv.read_bytes()[:512]) == "meters"
    assert sniff_source(pq.read_bytes()[:512]) == "meters"
    assert sniff_source(b"\x00\xff\xfe garbage") is None
    a = load_hourly(csv, source="meters")
    b = load_hourly(pq, source="meters")
    assert set(a["Meter_ID"]) == {"A", "B"}
    assert len(a) == 96
    pd.testing.assert_frame_equal(a, b)
    assert a["Raw_negative_flag"].max() > 0
