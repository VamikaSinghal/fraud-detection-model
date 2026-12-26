"""`make serve`, checked end to end: start the server exactly as the Makefile does
(`uvicorn fraud_detection.api:app --reload --port 8000`, on a free port instead of 8000 so nothing else on the
machine is disturbed), wait for /health, then call /version, /docs, POST /predict (with and without SHAP reasons),
POST /predict/batch and GET /monitor, and stop the server. Transactions come from --csv (default: the README's
some.csv, first 20 rows) when that file exists, else the one fixed transaction docs/QUICKSTART.md uses in its curl
example. No API key is set, so the API is open, as in the README's `make serve`. /monitor needs the monitoring
reference (`make monitor`); without it the documented answer is 503. Prints a JSON summary; exits 0 only if every
call answered with the documented status.

Usage (from the workspace root): $PY scripts/sprint/a20-portfolio/serve_smoke.py [--csv FILE|none] [--out FILE]
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

FIELDS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
          "newbalanceDest"]
FALLBACK = {"step": 10, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1", "oldbalanceOrg": 181.0,
            "newbalanceOrig": 0.0, "nameDest": "C2", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def call(url: str, body=None, timeout=60):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - localhost only
            raw = r.read()
            status, headers = r.status, dict(r.headers)
    except urllib.error.HTTPError as e:
        raw, status, headers = e.read(), e.code, dict(e.headers)
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = raw[:200].decode(errors="replace")
    return status, payload, headers


def transactions(csv: str, n=20):
    path = Path(csv)
    if csv == "none" or not path.exists():
        return [FALLBACK]
    import pandas as pd

    df = pd.read_csv(path)[FIELDS].head(n)
    return json.loads(df.to_json(orient="records"))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None)
    p.add_argument("--csv", default="some.csv", help="raw PaySim-format rows to send, or 'none' for the fixed one")
    p.add_argument("--startup-timeout", type=float, default=90.0)
    a = p.parse_args()
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "-m", "uvicorn", "fraud_detection.api:app", "--reload", "--port", str(port)]
    log = open("serve_smoke.log", "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    res = {"command": "uvicorn fraud_detection.api:app --reload --port " + str(port), "calls": {}}
    ok = True
    try:
        while True:
            try:
                status, payload, _ = call(base + "/health", timeout=5)
                break
            except (urllib.error.URLError, ConnectionError, OSError):
                if proc.poll() is not None or time.time() - t0 > a.startup_timeout:
                    res["started"] = False
                    raise SystemExit(1) from None
                time.sleep(0.5)
        res["started"] = True
        res["startup_seconds"] = round(time.time() - t0, 1)
        res["calls"]["GET /health"] = {"status": status, "body": payload}
        txns = transactions(a.csv)
        has_reference = Path("models/monitor_reference.json").exists()
        res["monitor_reference_present"] = has_reference
        last = max(10, len(txns))
        checks = [("GET /version", "/version", None, 200), ("GET /docs", "/docs", None, 200),
                  ("POST /predict", "/predict", txns[0], 200),
                  ("POST /predict?explain=true", "/predict?explain=true", txns[0], 200),
                  ("POST /predict/batch", "/predict/batch", txns * (10 if len(txns) < 10 else 1), 200),
                  (f"GET /monitor?last={last}", f"/monitor?last={last}", None, 200 if has_reference else 503)]
        for label, path, body, expected in checks:
            status, payload, headers = call(base + path, body)
            entry = {"status": status, "expected": expected,
                     "x_model_fingerprint": headers.get("x-model-fingerprint") or headers.get("X-Model-Fingerprint")}
            if label == "GET /docs":
                entry["body"] = "html" if isinstance(payload, str) and "swagger" in payload.lower() else payload
            elif label == "POST /predict/batch" and isinstance(payload, list):
                entry["rows"] = len(payload)
                entry["decisions"] = {d: sum(r["decision"] == d for r in payload) for d in ("legit", "review", "fraud")}
                entry["evasion_risk_present"] = all(r.get("evasion_risk") is not None for r in payload)
            elif label.startswith("POST /predict") and isinstance(payload, dict):
                entry["body"] = {k: payload.get(k) for k in ("decision", "fraud_probability", "calibrated_probability",
                                                             "evasion_risk", "out_of_distribution")}
                if payload.get("reasons"):
                    entry["reasons"] = len(payload["reasons"])
            else:
                entry["body"] = payload
            ok &= status == expected
            res["calls"][label] = entry
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()
    res["all_documented_status"] = bool(ok)
    text = json.dumps(res, indent=2, default=str)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
