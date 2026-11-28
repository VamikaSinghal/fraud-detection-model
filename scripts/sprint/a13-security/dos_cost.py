"""Server-side cost of one large or expensive request, measured in this process (synthetic data, baseline model).

Run each measurement in its own process so peak memory is attributable to it:
    $PY scripts/sprint/a13-security/dos_cost.py body --rows 100000 --key wrong
    $PY scripts/sprint/a13-security/dos_cost.py explain --rows 1000
    $PY scripts/sprint/a13-security/dos_cost.py monitor --log-rows 100000 --last 100000

`body`: one POST /predict/batch whose body holds `--rows` transactions, sent to the ASGI app with a streaming
`receive` (64 KiB chunks generated on the fly), so the client holds no copy of the body and the measured memory is
the server's. `--key wrong` sets FRAUD_API_KEY and sends a wrong key (an unauthenticated caller); `--key right`
sends the right one (an authorised caller, who gets 413 above 1000 rows); `--key none` leaves auth off.
`explain`: one authorised batch of `--rows` rows with explain=true (SHAP), timed after a warm-up request.
`monitor`: a request log of `--log-rows` rows, then GET /monitor?last=`--last`.
Peak memory is ru_maxrss after the request minus ru_maxrss after warm-up (macOS reports bytes, Linux KiB).
"""

import argparse
import asyncio
import json
import os
import resource
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path

import pandas as pd

from fraud_detection import api, config, monitor
from fraud_detection.train import load_split

BASE = {"step": 1, "type": "TRANSFER", "amount": 181.0, "nameOrig": "C1305486145", "oldbalanceOrg": 181.0,
        "newbalanceOrig": 0.0, "nameDest": "C553264065", "oldbalanceDest": 0.0, "newbalanceDest": 0.0}
KEY = "dos-probe-key-0123456789"
COLS = list(BASE)


def maxrss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


async def asgi_request(method: str, path: str, query: str, headers: dict, body_chunks):
    """Drive the ASGI app directly. body_chunks is an iterator of bytes."""
    status, sent_body = None, []
    it = iter(body_chunks)
    pending = [next(it, None)]

    async def receive():
        chunk = pending[0]
        nxt = next(it, None) if chunk is not None else None
        pending[0] = nxt
        return {"type": "http.request", "body": chunk or b"", "more_body": nxt is not None}

    async def send(message):
        nonlocal status
        if message["type"] == "http.response.start":
            status = message["status"]
        elif message["type"] == "http.response.body":
            sent_body.append(message.get("body", b""))

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
             "path": path, "raw_path": path.encode(), "query_string": query.encode(), "root_path": "",
             "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
             "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000)}
    await api.app(scope, receive, send)
    return status, b"".join(sent_body)


def body_chunks(rows: int, chunk: int = 1 << 16):
    one = json.dumps(BASE).encode()
    buf = bytearray(b"[")
    for i in range(rows):
        if i:
            buf += b","
        buf += one
        if len(buf) >= chunk:
            yield bytes(buf)
            buf.clear()
    buf += b"]"
    yield bytes(buf)


def body_size(rows: int) -> int:
    return len(json.dumps(BASE).encode()) * rows + rows + 1


def warm_up(headers):
    status, _ = asyncio.run(asgi_request("POST", "/predict/batch", "", headers, body_chunks(2)))
    return status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["body", "explain", "monitor"])
    p.add_argument("--rows", type=int, default=1000)
    p.add_argument("--key", choices=["wrong", "right", "none"], default="wrong")
    p.add_argument("--log-rows", type=int, default=100_000)
    p.add_argument("--last", type=int, default=100_000)
    p.add_argument("--out", default=None, help="append one JSON line with the measurement")
    a = p.parse_args()
    tmp = Path(tempfile.mkdtemp())
    api.requests_log_path = lambda: tmp / "requests.jsonl"
    os.environ["FRAUD_LOG_REQUESTS"] = "1"
    if a.key == "none":
        os.environ.pop("FRAUD_API_KEY", None)
    else:
        os.environ["FRAUD_API_KEY"] = KEY
    headers = {"content-type": "application/json"}
    if a.key == "right" or a.mode != "body":
        headers["x-api-key"] = KEY
    elif a.key == "wrong":
        headers["x-api-key"] = "not-the-key"
    warm = dict(headers, **{"x-api-key": KEY}) if a.key != "none" else headers
    warm_up(warm)
    res = {"mode": a.mode, "data": config.data_source()}
    if a.mode == "body":
        before = maxrss_bytes()
        t0, c0 = time.perf_counter(), time.process_time()
        status, body = asyncio.run(asgi_request("POST", "/predict/batch", "", headers, body_chunks(a.rows)))
        seconds, cpu = time.perf_counter() - t0, time.process_time() - c0
        rss = maxrss_bytes() - before
        # second identical request under tracemalloc: peak Python-heap bytes allocated while serving it
        tracemalloc.start()
        tracemalloc.reset_peak()
        base = tracemalloc.get_traced_memory()[0]
        asyncio.run(asgi_request("POST", "/predict/batch", "", headers, body_chunks(a.rows)))
        peak = tracemalloc.get_traced_memory()[1] - base
        tracemalloc.stop()
        res.update({"rows": a.rows, "key": a.key, "body_bytes": body_size(a.rows), "status": status,
                    "seconds": seconds, "cpu_seconds": cpu, "peak_rss_increase_bytes": rss,
                    "peak_traced_heap_bytes": peak,
                    "response": body[:120].decode(errors="replace")})
    elif a.mode == "explain":
        test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").head(a.rows)[COLS]
        payload = json.dumps(test.to_dict(orient="records")).encode()
        timings = {}
        for explain in (False, True):
            q = "explain=true" if explain else ""
            asyncio.run(asgi_request("POST", "/predict/batch", q, headers, [payload]))  # warm this path
            t0, c0 = time.perf_counter(), time.process_time()
            status, _ = asyncio.run(asgi_request("POST", "/predict/batch", q, headers, [payload]))
            timings["explain" if explain else "plain"] = {"status": status, "seconds": time.perf_counter() - t0,
                                                          "cpu_seconds": time.process_time() - c0}
        res.update({"rows": a.rows, "body_bytes": len(payload), **timings})
    else:
        X_val, _ = load_split("val")
        b = api.get_bundle()
        ref = monitor.build_reference(b, X_val.reindex(columns=b["columns"], fill_value=0).astype(float))
        monitor.REFERENCE_PATH = tmp / "monitor_reference.json"
        monitor.REFERENCE_PATH.write_text(json.dumps(ref))
        test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")[COLS]
        payload = json.dumps(test.head(1000).to_dict(orient="records")).encode()
        log = tmp / "requests.jsonl"
        log.unlink(missing_ok=True)
        t0, c0 = time.perf_counter(), time.process_time()
        asyncio.run(asgi_request("POST", "/predict/batch", "", headers, [payload]))  # 1,000 genuinely logged rows
        fill_wall, fill_cpu = time.perf_counter() - t0, time.process_time() - c0
        block = log.read_bytes()
        with log.open("ab") as f:  # replicate them: /monitor's cost depends on the log's size, not its origin
            for _ in range(max(0, a.log_rows // 1000 - 1)):
                f.write(block)
        size, lines = log.stat().st_size, sum(1 for _ in log.open())
        before = maxrss_bytes()
        tracemalloc.start()
        t0, c0 = time.perf_counter(), time.process_time()
        status, _ = asyncio.run(asgi_request("GET", "/monitor", f"last={a.last}", headers, [b""]))
        wall, cpu = time.perf_counter() - t0, time.process_time() - c0
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        res.update({"log_rows": lines, "log_bytes": size, "bytes_per_row": size / max(lines, 1),
                    "logging_1000_row_request_wall_s": fill_wall, "logging_1000_row_request_cpu_s": fill_cpu,
                    "last": a.last, "status": status, "seconds": wall, "cpu_seconds": cpu,
                    "peak_traced_heap_bytes": peak, "peak_rss_increase_bytes": maxrss_bytes() - before})
    print(json.dumps(res))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
