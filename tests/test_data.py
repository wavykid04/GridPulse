import numpy as np
import pandas as pd
import pytest

from conftest import make_readings, to_days, write_ceew_file
from gridpulse.data.ceew import CACHE_NAME, ingest
from gridpulse.data.days import drop_sparse_meters
from gridpulse.data.preprocess import resample_halfhourly
from gridpulse.data.sources import load_days, load_halfhourly, sniff_source


def test_outage_rows_are_missing_not_zero():
    r = make_readings(n_meters=1, n_days=3, freq_min=3, outage_days=(1,))
    hh = resample_halfhourly(
        r.rename(columns={"meter_id": "Meter_ID", "timestamp": "Timestamp", "voltage": "Voltage"})
    )
    day1 = hh[hh["Timestamp"].dt.day == 2]
    out = day1[day1["Timestamp"].dt.hour < 20]
    assert out["kWh"].isna().all()  # masked, never 0
    assert (out["n_outage"] == 10).all()
    rest = hh[hh["Timestamp"].dt.day != 2]
    assert rest["kWh"].notna().all() and (rest["kWh"] > 0).all()


def test_partial_coverage_slot_masked():
    ts = pd.date_range("2024-01-01", periods=10, freq="3min")
    df = pd.DataFrame({"Meter_ID": "A", "Timestamp": ts, "kWh": 0.01, "Voltage": 230.0})
    df.loc[:3, "Voltage"] = 0.0  # 4 of 10 readings without supply -> 60% coverage
    hh = resample_halfhourly(df, interval_minutes=3)
    assert hh["kWh"].isna().all()
    df.loc[:3, "Voltage"] = 230.0
    df.loc[0, "Voltage"] = 0.0  # 90% coverage, rescaled to the full slot
    hh = resample_halfhourly(df, interval_minutes=3)
    assert hh["kWh"].iloc[0] == pytest.approx(0.1)


def test_meter_days_shape_and_invalid_days():
    days = to_days(make_readings(n_meters=2, n_days=10, outage_days=(4,)))
    assert days.kwh.shape == (20, 48)
    assert days.index.names == ["Meter_ID", "Date"]
    valid = days.valid_days()
    assert valid.sum() == 18
    assert days.daily_kwh()[~valid].isna().all()


def test_missing_days_are_reindexed():
    r = make_readings(n_meters=1, n_days=10)
    r = r[(r["timestamp"].dt.day != 5)]
    days = to_days(r)
    assert len(days) == 10
    assert days.kwh.iloc[4].isna().all()


def test_drop_sparse_meters():
    r = make_readings(n_meters=3, n_days=20)
    r = r[~((r["meter_id"] == "MT02") & (r["timestamp"].dt.day > 5))]
    kept, report = drop_sparse_meters(to_days(r), min_valid_days=10)
    assert kept.meters == ["MT00", "MT01"]
    assert report == {"meters_total": 3, "meters_kept": 2, "meters_dropped": 1}


def test_ceew_sniff_load_and_ingest(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    f = write_ceew_file(raw / "mathura_2019.csv")
    assert sniff_source(f.read_bytes()[:256]) == "ceew"
    days = load_days(f, source="ceew")
    assert set(days.meters) == {"MT00", "MT01"}
    assert len(days) == 6 and days.valid_days().all()

    cache = ingest(raw, tmp_path / "data")
    assert cache.name == CACHE_NAME and cache.exists()
    assert sniff_source(cache.read_bytes()[:16]) == "meters"
    hh = load_halfhourly(cache)
    assert len(hh) == 2 * 3 * 48
    assert ingest(raw, tmp_path / "data") == cache  # reused


def test_meters_format_csv_and_parquet_match(tmp_path):
    r = make_readings(n_meters=2, n_days=4)
    csv, pq = tmp_path / "m.csv", tmp_path / "m.parquet"
    r.to_csv(csv, index=False)
    r.to_parquet(pq)
    assert sniff_source(csv.read_bytes()[:256]) == "meters"
    a, b = load_days(csv), load_days(pq)
    pd.testing.assert_frame_equal(a.kwh, b.kwh, check_exact=False, atol=1e-5)
    assert sniff_source(b"\x00\xff\xfe garbage") is None
    assert sniff_source(b"a,b,c\n1,2,3") is None


def test_negative_readings_counted_not_used():
    ts = pd.date_range("2024-01-01", periods=48, freq="30min")
    kwh = np.full(48, 0.2)
    kwh[3] = -1.0
    days = to_days(pd.DataFrame({"meter_id": "A", "timestamp": ts, "kWh": kwh}))
    assert days.negative.iloc[0] == 1
    assert np.isnan(days.kwh.iloc[0, 3])
