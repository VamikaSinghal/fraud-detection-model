import json

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fraud_detection import api, config, monitor, uncertainty
from fraud_detection.train import load_split


def _client(log_dir, monkeypatch):
    api.get_bundle.cache_clear()
    api.get_ensemble.cache_clear()
    api.get_fingerprint.cache_clear()
    monkeypatch.setattr(api, "requests_log_path", lambda: log_dir / "requests.jsonl")
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
    monkeypatch.setenv("FRAUD_LOG_REQUESTS", "1")
    return TestClient(api.app)


@pytest.fixture
def rows(trained_workspace):
    df = pd.read_csv(trained_workspace[1])
    return df.drop(columns=["isFraud", "isFlaggedFraud"])


def test_health_and_predict(trained_workspace, rows, monkeypatch):
    client = _client(trained_workspace[0], monkeypatch)
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/predict?explain=true", json=rows.iloc[0].to_dict())
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["decision"] in ("legit", "review", "fraud") and 0.0 <= body["fraud_probability"] <= 1.0
    assert body["reasons"] and {"feature", "value", "contribution", "direction"} <= set(body["reasons"][0])


def test_validation_rejects_bad_input(trained_workspace, monkeypatch):
    client = _client(trained_workspace[0], monkeypatch)
    bad = {"step": 1, "type": "WIRE", "amount": -5, "nameOrig": "C1", "oldbalanceOrg": 0, "newbalanceOrig": 0,
           "nameDest": "C2", "oldbalanceDest": 0, "newbalanceDest": 0}
    assert client.post("/predict", json=bad).status_code == 422


def test_api_key_is_enforced_when_set(trained_workspace, rows, monkeypatch):
    client = _client(trained_workspace[0], monkeypatch)
    monkeypatch.setenv("FRAUD_API_KEY", "test-key-123")
    payload = rows.iloc[0].to_dict()
    assert client.post("/predict", json=payload).status_code == 401
    assert client.post("/predict", json=payload, headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.post("/predict", json=payload, headers={"X-API-Key": "test-key-123"}).status_code == 200
    assert client.get("/health").json()["auth"] is True


def test_evasion_risk_from_ensemble(trained_workspace, rows, monkeypatch):
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    X_tr, y_tr = load_split("train"); X_val, y_val = load_split("val")
    cols = b["columns"]
    members = uncertainty.train_ensemble(b, X_tr.reindex(columns=cols, fill_value=0), y_tr,
                                         X_val.reindex(columns=cols, fill_value=0), y_val, k=2)
    joblib.dump({"name": b["name"], "members": members, "columns": cols}, config.MODELS_DIR / "ensemble.joblib")
    client = _client(trained_workspace[0], monkeypatch)
    body = client.post("/predict", json=rows.iloc[0].to_dict()).json()
    assert body["evasion_risk"] in ("low", "elevated", "high") and body["ensemble_std"] >= 0


def test_request_log_and_monitor_endpoint(trained_workspace, rows, monkeypatch, tmp_path):
    client = _client(tmp_path, monkeypatch)
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    X_val, _ = load_split("val")
    ref = monitor.build_reference(b, X_val.reindex(columns=b["columns"], fill_value=0).astype(float))
    monkeypatch.setattr(monitor, "REFERENCE_PATH", config.MODELS_DIR / "monitor_reference.json")
    monitor.REFERENCE_PATH.write_text(json.dumps(ref))

    r = client.post("/predict/batch", json=rows.head(50).to_dict(orient="records"))
    assert r.status_code == 200 and len(r.json()) == 50
    logged = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert len(logged) == 50 and "nameOrig" not in logged[0]["features"] and "features" in logged[0]
    status = client.get("/monitor?last=100").json()
    assert status["verdict"] in ("ok", "warn", "alert") and status["n"] == 50
    assert sum(status["decisions"].values()) == 50


def test_version_and_fingerprint_header(trained_workspace, rows, monkeypatch):
    client = _client(trained_workspace[0], monkeypatch)
    v = client.get("/version").json()
    assert v["model"] and len(v["fingerprint"]) == 16 and v["columns"] > 0 and v["api"] == api.app.version
    r = client.post("/predict", json=rows.iloc[0].to_dict())
    assert r.status_code == 200 and r.headers["X-Model-Fingerprint"] == v["fingerprint"]
    from fraud_detection.lineage import model_fingerprint

    assert model_fingerprint(joblib.load(config.MODELS_DIR / "best.joblib")) == v["fingerprint"]


def test_bench_measures_latency(trained_workspace, monkeypatch):
    from fraud_detection import bench

    monkeypatch.setattr(bench, "BENCH_PATH", trained_workspace[0] / "bench.md")
    api.get_bundle.cache_clear(); api.get_ensemble.cache_clear(); api.get_fingerprint.cache_clear()
    monkeypatch.setattr(api, "requests_log_path", lambda: trained_workspace[0] / "bench_requests.jsonl")
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
    res = bench.run(repeats=5, batch_sizes=(5, 20))
    assert res["single"]["predict"]["p50_ms"] > 0 and res["single"]["predict + reasons"]["p50_ms"] > 0
    assert [b["n"] for b in res["batch"]] == [5, 20] and all(b["rows_per_s"] > 0 for b in res["batch"])
    bench.write_report(res)
    assert (trained_workspace[0] / "bench.md").exists()


def test_request_id_is_echoed_and_logged(trained_workspace, rows, monkeypatch, tmp_path):
    client = _client(tmp_path, monkeypatch)
    r = client.post("/predict", json=rows.iloc[0].to_dict(), headers={"X-Request-ID": "case-4711"})
    assert r.status_code == 200 and r.headers["X-Request-ID"] == "case-4711"
    batch = client.post("/predict/batch", json=[rows.iloc[i].to_dict() for i in range(3)])
    rid = batch.headers["X-Request-ID"]
    assert len(rid) == 32 and rid != "case-4711"
    # an id that is not safe to echo or log is replaced, not reflected
    bad = client.post("/predict", json=rows.iloc[0].to_dict(), headers={"X-Request-ID": "x" * 65})
    assert bad.headers["X-Request-ID"] != "x" * 65
    log = [json.loads(line) for line in (tmp_path / "requests.jsonl").read_text().splitlines()]
    assert log[0]["request_id"] == "case-4711" and log[0]["row"] == 0
    assert [e["row"] for e in log if e["request_id"] == rid] == [0, 1, 2]
    assert all("nameOrig" not in e["features"] and "nameDest" not in e["features"] for e in log)
