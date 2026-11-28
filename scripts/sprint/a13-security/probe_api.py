"""Security probe of the scoring API against the baseline model (synthetic PaySim-shaped data).

Run from the worktree root:
    $PY scripts/sprint/a13-security/probe_api.py [--out experiments/results/a13-security/api_probe.json]

Every probe goes through FastAPI's TestClient against `fraud_detection.api.app` with the real baseline bundle
(models/best.joblib: HGB + isotonic calibrator + review band + OOD detector) and ensemble. The request log and the
monitoring reference are redirected to a temporary directory, so nothing under runs/ or models/ is written.
The main client uses `raise_server_exceptions=False`, so it sees what a real caller would receive (a 500); for each
500 the same request is replayed through a second client that re-raises, to name the server-side exception.

Probes: (A) which endpoints answer without a key, with no key / an empty key / a real key configured; (B) what
unauthenticated callers learn; (C) non-finite, huge and empty inputs; (D) whether a logged request can make
/monitor fail afterwards; (E) whether auth is checked before the body is parsed; (F) CORS and simple (CSRF-style)
cross-origin posts; (G) request-id handling; (H) concurrent batch requests and the request log.
"""

import argparse
import json
import os
import tempfile
import threading
import time
import traceback
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from fraud_detection import api, config, monitor
from fraud_detection.train import load_split

BASE = {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1305486145", "oldbalanceOrg": 181.0,
        "newbalanceOrig": 0.0, "nameDest": "C553264065", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
MONEY = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
KEY = "probe-key-0123456789"
JSON = {"content-type": "application/json"}


def _clear_caches():
    api.get_bundle.cache_clear(); api.get_ensemble.cache_clear(); api.get_fingerprint.cache_clear()


def _set_key(value):
    if value is None:
        os.environ.pop("FRAUD_API_KEY", None)
    else:
        os.environ["FRAUD_API_KEY"] = value


def _with(field: str, token: str, base: dict = BASE) -> str:
    """JSON body for `base` with one field's value replaced by a raw JSON token (e.g. 1e400, NaN)."""
    return json.dumps(base).replace(f'"{field}": {json.dumps(base[field])}', f'"{field}": {token}', 1)


class Prober:
    def __init__(self):
        self.client = TestClient(api.app, raise_server_exceptions=False)
        self.raising = TestClient(api.app, raise_server_exceptions=True)

    def post(self, path: str, body: str, headers=None):
        return self.client.post(path, content=body.encode(), headers={**JSON, **(headers or {})})

    def exception_for(self, path: str, body: str) -> str | None:
        try:
            self.raising.post(path, content=body.encode(), headers=JSON)
        except Exception as e:  # noqa: BLE001 - we want whatever the server raised
            frames = traceback.extract_tb(e.__traceback__)
            ours = [f for f in frames if "fraud_detection" in f.filename and "api.py" not in f.filename]
            where = [f"{Path(f.filename).name}:{f.lineno}" for f in (ours[-1:] + frames[-1:])]
            return f"{type(e).__name__}: {str(e)[:120]} @ {' / '.join(dict.fromkeys(where))}"
        return None


def probe_auth(p: Prober) -> dict:
    out = {}
    for label, key in (("key_unset", None), ("key_empty_string", ""), ("key_set", KEY)):
        _set_key(key)
        out[label] = {f"{m} {path}": p.client.request(m, path, json=body).status_code
                      for m, path, body in (("GET", "/health", None), ("GET", "/version", None), ("GET", "/docs", None),
                                            ("GET", "/openapi.json", None), ("POST", "/predict", BASE),
                                            ("POST", "/predict/batch", [BASE]), ("GET", "/monitor?last=10", None))}
    _set_key(None)
    return out


def probe_disclosure(p: Prober) -> dict:
    _set_key(KEY)
    denied = p.client.post("/predict", json=BASE)
    out = {"health_unauthenticated": p.client.get("/health").json(),
           "version_unauthenticated": p.client.get("/version").json(),
           "401_headers": {k: v for k, v in denied.headers.items() if k.lower().startswith("x-")},
           "401_body": denied.json(),
           "openapi_mentions": [w for w in ("FRAUD_API_KEY", "FRAUD_LOG_REQUESTS", "runs/requests.jsonl")
                                if w in p.client.get("/openapi.json").text]}
    _set_key(None)
    return out


def probe_inputs(p: Prober, log: Path) -> list[dict]:
    cases = [(f"{f}={tok}", "/predict", _with(f, tok)) for f in MONEY
             for tok in ("Infinity", "1e400", "1e39", "1e300", "-1", "NaN")]
    cases += [(f"step={label}", "/predict", _with("step", tok)) for label, tok in
              (("10**15", str(10**15)), ("10**17", str(10**17)), ("2**63-1", str(2**63 - 1)),
               ("10**30", str(10**30)), ("Infinity", "Infinity"), ("1.5", "1.5"))]
    cases += [("empty batch", "/predict/batch", "[]"), ("1001-row batch", "/predict/batch", json.dumps([BASE] * 1001))]
    rows = []
    for label, path, body in cases:
        before = len(log.read_text().splitlines()) if log.exists() else 0
        r = p.post(path, body)
        after = len(log.read_text().splitlines()) if log.exists() else 0
        row = {"case": label, "status": r.status_code, "logged_rows": after - before, "body": r.text[:160]}
        if r.status_code == 200 and path == "/predict":
            j = r.json()
            row.update({"decision": j["decision"], "out_of_distribution": j.get("out_of_distribution")})
        if r.status_code >= 500:
            row["server_exception"] = p.exception_for(path, body)
        rows.append(row)
    return rows


def probe_monitor_after_poison(p: Prober, log: Path) -> dict:
    """Fill a fresh log with 60 ordinary rows, check /monitor, send one row with an infinite amount, check again;
    then append a truncated line (what a crash mid-write leaves) and check again."""
    log.unlink(missing_ok=True)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").head(60)[list(BASE)]
    ok = p.client.post("/predict/batch", json=test.to_dict(orient="records"))
    m1 = p.client.get("/monitor?last=100")
    poison = p.post("/predict/batch", json.dumps([BASE]).replace('"amount": 181.0', '"amount": 1e400'))
    lines = log.read_text().splitlines()
    m2 = p.client.get("/monitor?last=100")
    with log.open("a") as f:
        f.write('{"time": "2026-11-28T00:00:00+00:00", "request_id": "cut-off-mid-wri')  # no newline: a crash
    p.client.post("/predict/batch", json=test.head(5).to_dict(orient="records"))
    m3 = p.client.get("/monitor?last=100")
    return {"batch_status": ok.status_code, "monitor_before": m1.status_code,
            "infinite_amount_request_status": poison.status_code, "log_lines_after_poison": len(lines),
            "last_line_has_Infinity_token": "Infinity" in lines[-1], "monitor_after_poison": m2.status_code,
            "monitor_after_truncated_line": m3.status_code,
            "monitor_after_truncated_line_exception": (p.exception_for_get("/monitor?last=100")
                                                       if m3.status_code >= 500 else None)}


def probe_auth_order(p: Prober) -> dict:
    _set_key(KEY)
    out = {"invalid_body_wrong_key": p.client.post("/predict", json={"step": -1}).status_code,
           "malformed_json_wrong_key": p.post("/predict", "{not json", {"x-api-key": "wrong"}).status_code,
           "oversized_batch_wrong_key": p.post("/predict/batch", json.dumps([BASE] * 1001),
                                               {"x-api-key": "wrong"}).status_code}
    _set_key(None)
    return out


def probe_cors(p: Prober) -> dict:
    origin = {"Origin": "https://attacker.example"}
    g = p.client.get("/health", headers=origin)
    pre = p.client.options("/predict", headers={**origin, "Access-Control-Request-Method": "POST"})
    body = json.dumps(BASE).encode()
    return {"acao_on_get": g.headers.get("access-control-allow-origin"), "preflight_status": pre.status_code,
            "text_plain_post": p.client.post("/predict", content=body, headers={"content-type": "text/plain"})
            .status_code,
            "form_urlencoded_post": p.client.post("/predict", content=body, headers={
                "content-type": "application/x-www-form-urlencoded"}).status_code,
            "no_content_type_post": p.client.post("/predict", content=body, headers={"content-type": ""}).status_code}


def probe_request_id(p: Prober, log: Path) -> dict:
    out = {"function_returns_trailing_newline_unchanged": api.request_id_for("case-1\n") == "case-1\n"}
    for label, value in (("64 chars", "a" * 64), ("65 chars", "a" * 65), ("space", "a b"), ("unicode", "café")):
        try:
            r = p.client.post("/predict", json=BASE, headers={"X-Request-ID": value})
            out[label] = "echoed" if r.headers["X-Request-ID"] == value else "replaced"
        except Exception as e:  # noqa: BLE001 - httpx refuses some header values client-side
            out[label] = f"client refused: {type(e).__name__}"
    log.unlink(missing_ok=True)
    for amount in (181.0, 9_000.0):  # two different transactions, one caller-chosen id
        p.client.post("/predict", json=dict(BASE, amount=amount), headers={"X-Request-ID": "case-4711"})
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    out["rows_logged_under_one_caller_chosen_id"] = sum(e["request_id"] == "case-4711" for e in entries)
    return out


def probe_concurrent_log(p: Prober, log: Path, threads: int = 4, rows: int = 1000) -> dict:
    """Several batch requests at once, as uvicorn's thread pool would run them; then parse every log line."""
    log.unlink(missing_ok=True)
    payload = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").head(rows)[list(BASE)].to_dict(orient="records")
    statuses = []
    ts = [threading.Thread(target=lambda: statuses.append(p.client.post("/predict/batch", json=payload).status_code))
          for _ in range(threads)]
    t0 = time.perf_counter()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    bad = 0
    lines = log.read_text().splitlines()
    for line in lines:
        try:
            json.loads(line)
        except json.JSONDecodeError:
            bad += 1
    return {"threads": threads, "rows_per_request": rows, "statuses": statuses, "seconds": time.perf_counter() - t0,
            "log_lines": len(lines), "expected_lines": threads * rows, "unparseable_lines": bad}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="experiments/results/a13-security/api_probe.json")
    ap.add_argument("--concurrency-trials", type=int, default=3)
    a = ap.parse_args()
    for var in ("FRAUD_API_KEY", "FRAUD_REQUIRE_API_KEY", "FRAUD_MODEL_SHA256", "FRAUD_ENSEMBLE_SHA256"):
        os.environ.pop(var, None)
    os.environ["FRAUD_LOG_REQUESTS"] = "1"
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        log = tmp / "requests.jsonl"
        api.requests_log_path = lambda: log  # redirect the log for this probe process only
        _clear_caches()
        b = api.get_bundle()
        X_val, _ = load_split("val")
        ref = monitor.build_reference(b, X_val.reindex(columns=b["columns"], fill_value=0).astype(float))
        monitor.REFERENCE_PATH = tmp / "monitor_reference.json"
        monitor.REFERENCE_PATH.write_text(json.dumps(ref))
        p = Prober()
        p.exception_for_get = lambda path: _get_exception(p, path)
        res = {"data": config.data_source(), "bundle_keys": sorted(b.keys()), "auth": probe_auth(p),
               "disclosure": probe_disclosure(p), "auth_order": probe_auth_order(p), "cors": probe_cors(p),
               "request_id": probe_request_id(p, log), "inputs": probe_inputs(p, log),
               "monitor_poison": probe_monitor_after_poison(p, log),
               "concurrent_log": [probe_concurrent_log(p, log) for _ in range(a.concurrency_trials)]}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, default=str))
    for k in ("auth", "auth_order", "cors", "request_id", "monitor_poison", "concurrent_log"):
        print(k, json.dumps(res[k], default=str))
    for r in res["inputs"]:
        print(f"  {r['case']:24s} -> {r['status']} logged={r['logged_rows']} {r.get('decision', '')} "
              f"{r.get('server_exception') or ''}")
    print("wrote", out)


def _get_exception(p: Prober, path: str) -> str | None:
    try:
        p.raising.get(path)
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:120]}"
    return None


if __name__ == "__main__":
    main()
