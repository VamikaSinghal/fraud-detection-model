import pandas as pd
from fastapi.testclient import TestClient

from fraud_detection import api


def _client(trained_workspace):
    api.get_bundle.cache_clear()
    return TestClient(api.app)


def test_health_and_predict(trained_workspace):
    client = _client(trained_workspace)
    assert client.get("/health").json()["status"] == "ok"

    df = pd.read_csv(trained_workspace[1])
    fraud = df[df.isFraud == 1].iloc[0].drop(["isFraud", "isFlaggedFraud"]).to_dict()
    r = client.post("/predict?explain=true", json=fraud)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["decision"] in ("legit", "review", "fraud")
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["reasons"] and {"feature", "value", "contribution", "direction"} <= set(body["reasons"][0])


def test_validation_rejects_bad_input(trained_workspace):
    client = _client(trained_workspace)
    bad = {"step": 1, "type": "WIRE", "amount": -5, "nameOrig": "C1", "oldbalanceOrg": 0, "newbalanceOrig": 0,
           "nameDest": "C2", "oldbalanceDest": 0, "newbalanceDest": 0}
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(trained_workspace):
    client = _client(trained_workspace)
    df = pd.read_csv(trained_workspace[1]).head(10).drop(columns=["isFraud", "isFlaggedFraud"])
    r = client.post("/predict/batch", json=df.to_dict(orient="records"))
    assert r.status_code == 200 and len(r.json()) == 10
