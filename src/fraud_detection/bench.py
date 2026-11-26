"""Serving benchmark: what does a decision cost in milliseconds?

Every safety feature in the API (calibration, OOD detection, ensemble disagreement, SHAP reasons) runs in the
request path. This measures what they cost: latency percentiles for a single `/predict` with and without reasons,
and throughput for batches, all through FastAPI's in-process test client so the numbers are the application's own
and not the network's. The report says which attachments are present so the numbers can be compared across runs.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from fraud_detection import config

BENCH_PATH = config.ROOT / "reports" / "bench.md"


def _payloads(n: int) -> list[dict]:
    df = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").sample(n=n, random_state=config.SEED)
    cols = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
            "newbalanceDest"]
    out = df[cols].to_dict(orient="records")
    for r in out:
        r["step"] = int(r["step"]); r["type"] = str(r["type"])
    return out


def time_calls(client, path: str, bodies: list[dict], repeats: int) -> np.ndarray:
    lat = []
    for i in range(repeats):
        body = bodies[i % len(bodies)]
        t0 = time.perf_counter()
        r = client.post(path, json=body)
        lat.append((time.perf_counter() - t0) * 1000)
        assert r.status_code == 200, r.text
    return np.asarray(lat)


def run(repeats: int = 50, batch_sizes=(10, 100, 500)) -> dict:
    import os

    from fraud_detection import api

    os.environ["FRAUD_LOG_REQUESTS"] = "0"
    client = TestClient(api.app)
    rows = _payloads(max(batch_sizes))
    health = client.get("/health").json()
    client.post("/predict", json=rows[0])  # warm caches
    out = {"attachments": {k: health.get(k) for k in ("calibrated", "ensemble", "ood_detector")},
           "model": health["model"], "single": {}, "batch": []}
    for name, path in (("predict", "/predict"), ("predict + reasons", "/predict?explain=true")):
        lat = time_calls(client, path, rows[:20], repeats)
        out["single"][name] = {"p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
                               "max_ms": float(lat.max()), "n": int(len(lat))}
    for n in batch_sizes:
        t0 = time.perf_counter()
        r = client.post("/predict/batch", json=rows[:n])
        dt = time.perf_counter() - t0
        assert r.status_code == 200, r.text
        out["batch"].append({"n": n, "total_ms": dt * 1000, "per_row_ms": dt * 1000 / n, "rows_per_s": n / dt})
    return out


def write_report(res: dict, path=None):
    path = path or BENCH_PATH
    att = ", ".join(k for k, v in res["attachments"].items() if v) or "none"
    L = ["# Serving benchmark", "", f"_Data: {config.data_source()}. In-process FastAPI test client, single thread, "
         f"model `{res['model']}`, attachments: {att}._", "",
         "| Call | n | p50 ms | p95 ms | max ms |", "|---|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['p50_ms']:.1f} | {v['p95_ms']:.1f} | {v['max_ms']:.1f} |"
          for k, v in res["single"].items()]
    L += ["", "| Batch size | Total ms | Per row ms | Rows / s |", "|---|---|---|---|"]
    L += [f"| {b['n']} | {b['total_ms']:.0f} | {b['per_row_ms']:.2f} | {b['rows_per_s']:.0f} |" for b in res["batch"]]
    s, e = res["single"]["predict"], res["single"].get("predict + reasons")
    L += ["", f"A single decision with calibration, OOD check and ensemble disagreement takes {s['p50_ms']:.0f} ms at "
          "the median" + (f"; SHAP reasons add {e['p50_ms'] - s['p50_ms']:.0f} ms, so reasons belong on the analyst's "
                          "click, not in the hot path" if e else "")
          + f". Batching amortises feature engineering: {res['batch'][-1]['per_row_ms']:.2f} ms per row at "
          f"{res['batch'][-1]['n']} rows. These are application numbers; add network, auth and the process model of "
          "the deployment on top.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeats", type=int, default=50)
    a = p.parse_args()
    res = run(a.repeats)
    for k, v in res["single"].items():
        print(f"{k}: p50 {v['p50_ms']:.1f} ms, p95 {v['p95_ms']:.1f} ms")
    for b in res["batch"]:
        print(f"batch {b['n']}: {b['per_row_ms']:.2f} ms/row, {b['rows_per_s']:.0f} rows/s")
    write_report(res)
    (config.MODELS_DIR / "bench.json").write_text(json.dumps(res, indent=2))
    print(f"wrote {BENCH_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
