"""Loading models/best.joblib runs code chosen by whoever wrote the file, and the model fingerprint does not notice.

Run from the worktree root:
    $PY scripts/sprint/a13-security/pickle_load_demo.py [--out experiments/results/a13-security/pickle_load_demo.json]

Everything happens in a temporary copy of models/: the real baseline bundle is wrapped in an object whose unpickling
first runs a harmless payload (it creates a marker file) and then returns the genuine bundle, and the API is pointed
at that copy. The script reports whether the payload ran when the API loaded the model, whether /health and
/predict kept working, and whether the fingerprint the API serves differs from the one it serves for the untouched
file. Both are measured the same way (each a later load in this process: the fingerprint also depends on load order,
see fingerprint_stability.py), and joblib.hash of the two estimators is compared as a load-order-free check. They
agree because the estimator really is the genuine one: the payload ran before it was handed back, so no check on
the loaded object can see it; only a digest of the file bytes taken before unpickling can. If the API supports
FRAUD_MODEL_SHA256 (the pin added in docs/security_audit.md), the script also checks that a pin of the genuine
file's digest stops the tampered file before the payload runs.
"""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import joblib
from fastapi.testclient import TestClient

from fraud_detection import api, config

BASE = {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1305486145", "oldbalanceOrg": 181.0,
        "newbalanceOrig": 0.0, "nameDest": "C553264065", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}


def _payload_then_bundle(marker: str, bundle_path: str):
    """Runs at unpickling time: the 'payload' (touch a marker), then hand back the genuine bundle."""
    Path(marker).write_text("code ran during joblib.load\n")
    return joblib.load(bundle_path)


class Trojan:
    def __init__(self, marker: str, bundle_path: str):
        self.marker, self.bundle_path = marker, bundle_path

    def __reduce__(self):
        return _payload_then_bundle, (self.marker, self.bundle_path)


def _clear():
    api.get_bundle.cache_clear(); api.get_ensemble.cache_clear(); api.get_fingerprint.cache_clear()


def _serve(models: Path) -> dict:
    config.MODELS_DIR = models
    _clear()
    client = TestClient(api.app, raise_server_exceptions=False)
    h = client.get("/health")
    r = client.post("/predict", json=BASE)
    est = None
    try:
        est = joblib.hash(api.get_bundle()["model"])
    except Exception:  # noqa: BLE001 - a refused load raises HTTPException
        pass
    return {"health_status": h.status_code, "health_body": h.text[:160], "predict_status": r.status_code,
            "served_fingerprint": r.headers.get("x-model-fingerprint"), "estimator_joblib_hash": est}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="experiments/results/a13-security/pickle_load_demo.json")
    a = p.parse_args()
    original_models = config.MODELS_DIR
    tmp = Path(tempfile.mkdtemp())
    api.requests_log_path = lambda: tmp / "requests.jsonl"
    for var in ("FRAUD_API_KEY", "FRAUD_REQUIRE_API_KEY", "FRAUD_MODEL_SHA256", "FRAUD_ENSEMBLE_SHA256"):
        os.environ.pop(var, None)
    joblib.load(original_models / "best.joblib")  # make every later load a non-first load (fingerprint_stability)

    genuine = tmp / "genuine"
    genuine.mkdir()
    shutil.copy(original_models / "best.joblib", genuine / "best.joblib")
    tampered = tmp / "tampered"
    tampered.mkdir()
    marker = tmp / "PAYLOAD_RAN"
    joblib.dump(Trojan(str(marker), str(genuine / "best.joblib")), tampered / "best.joblib")
    genuine_sha = hashlib.sha256((genuine / "best.joblib").read_bytes()).hexdigest()
    tampered_sha = hashlib.sha256((tampered / "best.joblib").read_bytes()).hexdigest()

    res = {"data": config.data_source(), "genuine_file_sha256_prefix": genuine_sha[:12],
           "tampered_file_sha256_prefix": tampered_sha[:12], "genuine": _serve(genuine)}
    t = _serve(tampered)
    t["payload_ran"] = marker.exists()
    t["fingerprint_differs_from_genuine"] = t["served_fingerprint"] != res["genuine"]["served_fingerprint"]
    t["estimator_hash_differs_from_genuine"] = t["estimator_joblib_hash"] != res["genuine"]["estimator_joblib_hash"]
    res["tampered_unpinned"] = t

    marker.unlink(missing_ok=True)
    os.environ["FRAUD_MODEL_SHA256"] = genuine_sha  # the deployer pinned the genuine file's digest
    pinned = _serve(tampered)
    pinned["payload_ran"] = marker.exists()
    res["tampered_pinned_to_genuine_digest"] = pinned
    os.environ.pop("FRAUD_MODEL_SHA256", None)
    config.MODELS_DIR = original_models
    _clear()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
