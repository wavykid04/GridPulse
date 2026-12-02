import io

import fakeredis
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from conftest import make_readings
from gridpulse.api.deps import get_redis_conn
from gridpulse.api.main import create_app
from gridpulse.config import get_settings
from gridpulse.data.sources import load_days
from gridpulse.model.registry import ModelRegistry
from gridpulse.model.train import train
from gridpulse.storage.db import Job, get_database

KEY = {"X-API-Key": "test-key"}


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("api-models")
    ref = root / "ref.csv"
    make_readings(n_meters=4, n_days=40, seed=1).to_csv(ref, index=False)
    ModelRegistry(root / "models").save(train(load_days(ref), detector="rules"))
    return root / "models"


@pytest.fixture
def env(tmp_path, monkeypatch, model_dir):
    monkeypatch.setenv("GRIDPULSE_DATABASE_URL", f"sqlite:///{(tmp_path / 'gp.db').as_posix()}")
    monkeypatch.setenv("GRIDPULSE_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("GRIDPULSE_BLOB_ROOT", str(tmp_path / "blobs"))
    monkeypatch.setenv("GRIDPULSE_QUEUE_SYNC", "true")
    monkeypatch.setenv("GRIDPULSE_API_KEYS", '["test-key"]')
    monkeypatch.setenv("GRIDPULSE_MAX_UPLOAD_MB", "1")
    monkeypatch.setenv("GRIDPULSE_LOG_JSON", "false")
    get_settings.cache_clear()
    get_database.cache_clear()
    yield tmp_path
    get_settings.cache_clear()
    get_database.cache_clear()


@pytest.fixture
def client(env):
    app = create_app()
    redis = fakeredis.FakeRedis()
    app.dependency_overrides[get_redis_conn] = lambda: redis
    with TestClient(app) as c:
        yield c


def _upload(client, path, **form):
    data = {"threshold": "0.5", **form}
    with open(path, "rb") as fh:
        return client.post("/api/jobs", files={"file": ("data.csv", fh)}, data=data, headers=KEY)


def write_upload(path, n_days=20, **kw):
    kw.setdefault("theft_meter", "MT01")
    kw.setdefault("theft_from_day", 10)
    make_readings(n_meters=4, n_days=n_days, seed=5, start="2024-02-15", **kw).to_csv(
        path, index=False
    )
    return path


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "ok", "checks": {}}
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json()["checks"] == {"database": "ok", "redis": "ok"}


def test_ready_reports_redis_down(client):
    class Down:
        def ping(self):
            raise ConnectionError("down")

    client.app.dependency_overrides[get_redis_conn] = lambda: Down()
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["checks"]["redis"].startswith("error")


def test_auth_required(client):
    assert client.get("/api/jobs/x").status_code == 401
    assert client.get("/api/jobs/x", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/api/jobs/x", headers=KEY).status_code == 404


def test_unknown_job_404(client):
    for path in ("", "/summary", "/alerts", "/results.csv"):
        assert client.get(f"/api/jobs/nope{path}", headers=KEY).status_code == 404


def test_unfinished_job_409(client, env):
    db = get_database(get_settings().database_url)
    with db.session() as s:
        s.add(
            Job(
                id="pending",
                status="running",
                progress=10,
                source="meters",
                n_meters=0,
                threshold=0.5,
                input_key="uploads/pending",
            )
        )
    for path in ("/summary", "/alerts", "/results.csv"):
        r = client.get(f"/api/jobs/pending{path}", headers=KEY)
        assert r.status_code == 409, path


def test_job_lifecycle(client, env):
    path = write_upload(env / "data.csv")
    r = _upload(client, path)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]

    status = client.get(f"/api/jobs/{job_id}", headers=KEY).json()
    assert status["status"] == "done", status
    assert status["progress"] == 100
    assert status["source"] == "meters"
    assert status["n_meters"] == 4
    assert status["model_version"] == ModelRegistry(get_settings().model_dir).active_version()

    summary = client.get(f"/api/jobs/{job_id}/summary", headers=KEY).json()
    csv = client.get(f"/api/jobs/{job_id}/results.csv", headers=KEY)
    assert csv.status_code == 200
    result = pd.read_csv(io.StringIO(csv.text), index_col=0)
    assert list(result.columns[:6]) == [
        "Meter_ID",
        "Detector",
        "Detector_Score",
        "Rule_Score",
        "Final_Risk_Score",
        "Primary_Reason",
    ]
    assert summary["total_records"] == len(result)
    assert sum(b["count"] for b in summary["score_distribution"]) == len(result)
    expected = result.groupby("Meter_ID")["Final_Risk_Score"].max()
    for row in summary["meter_risk_table"]:
        assert abs(row["max_score"] - expected[row["Meter_ID"]]) < 1e-3
    assert summary["rule_contributions"]["R1"] > 0

    alerts = client.get(f"/api/jobs/{job_id}/alerts?limit=5", headers=KEY).json()
    assert summary["total_flagged"] > 0
    assert 0 < len(alerts) <= 5
    scores = [a["Final_Risk_Score"] for a in alerts]
    assert scores == sorted(scores, reverse=True)
    assert all(a["Final_Risk_Score"] >= 0.5 for a in alerts)
    assert {"R1_sudden_drop", "R7_pattern_change", "Timestamp"} <= set(alerts[0])

    # input upload is removed once the job succeeds
    assert not (env / "blobs" / "uploads" / job_id).exists()
    assert (env / "blobs" / "results" / f"{job_id}.parquet").exists()


def test_same_upload_twice_gives_same_scores(client, env):
    path = write_upload(env / "data.csv")
    ids = [_upload(client, path).json()["job_id"] for _ in range(2)]
    a, b = (client.get(f"/api/jobs/{i}/results.csv", headers=KEY).text for i in ids)
    assert a == b


def test_upload_too_large(client, env):
    big = env / "big.csv"
    write_upload(big, n_days=150)
    assert big.stat().st_size > 1024 * 1024
    r = _upload(client, big)
    assert r.status_code == 413


def test_upload_rejects_garbage(client, env):
    bad = env / "bad.bin"
    bad.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)
    assert _upload(client, bad).status_code == 415
    good = write_upload(env / "ok.csv")
    assert _upload(client, good, source="ceew").status_code == 422


def test_failed_job_reports_error(client, env, tmp_path, monkeypatch):
    monkeypatch.setenv("GRIDPULSE_MODEL_DIR", str(tmp_path / "empty-models"))
    get_settings.cache_clear()
    path = write_upload(env / "data.csv")
    job_id = _upload(client, path).json()["job_id"]
    status = client.get(f"/api/jobs/{job_id}", headers=KEY).json()
    assert status["status"] == "failed"
    assert "no active model" in status["error"]
    r = client.get(f"/api/jobs/{job_id}/summary", headers=KEY)
    assert r.status_code == 409
    assert "failed" in r.json()["detail"]


def test_cors_from_config(client):
    r = client.options(
        "/api/jobs/x",
        headers={"Origin": "http://localhost:8000", "Access-Control-Request-Method": "GET"},
    )
    assert r.headers.get("access-control-allow-origin") == "http://localhost:8000"
    r = client.options(
        "/api/jobs/x",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in r.headers


def test_active_model_endpoint(client):
    r = client.get("/api/models/active", headers=KEY)
    assert r.status_code == 200
    assert "sklearn_version" in r.json()
