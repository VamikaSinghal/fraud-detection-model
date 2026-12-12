"""Serving benchmark: what does a decision cost in milliseconds, and where do they go?

Every safety feature in the API (calibration, OOD detection, ensemble disagreement, SHAP reasons) runs in the
request path. `fraud-bench` measures what they cost, through FastAPI's in-process test client so the numbers are the
application's own and not the network's:

- latency of a single `/predict` with and without reasons, and of `/predict/batch` at several sizes: median, 95th
  and 99th percentile and throughput, after warm-up calls, over repeated calls (each batch size used to be timed
  once);
- a stage breakdown of one decision (request validation, feature matrix, model, calibration, OOD check, ensemble,
  request log), so the report says which attachment the milliseconds belong to. What the separately timed steps do
  not account for is reported as a remainder, not as a step: it holds `predict.score`'s frame handling, the per-row
  response loop and timing noise, and for a single row it is mostly the first and the last of those;
- the same single call with request logging on, which is the API's default (the headline rows turn it off);
- with `--threads 1 2 8`, the whole benchmark again in a child process per value of OMP_NUM_THREADS: one row gives
  a thread pool nothing to share, and waking it once per tree is most of the latency when many threads are
  configured. A child process per value, because the environment variable is the one setting that reaches every
  thread: on the machine this was written on (macOS, LLVM's OpenMP runtime) a limit set at run time in the main
  thread (`threadpoolctl`) did not reach the worker threads the API runs its handlers in. A limit set inside the
  worker thread does work there, and Linux with GNU OpenMP was not measured (docs/performance_audit.md, PERF-02);
- with `--concurrency 1 2 4 8`, throughput when several requests are scored at once from threads, as the API's
  worker threads do;
- with `--offline`, the batch-side hot paths: loading the bundle, account history on the raw file, the feature
  matrix and a whole-split `predict.score`, and one label-free monitoring check.

The machine, the library versions and the thread settings are recorded with the numbers (`models/bench.json`,
`reports/bench.md`), because latency without them cannot be compared across runs. All timings are wall-clock on
whatever else the machine is doing: read the load average next to them, and trust ratios between rows of one run
more than any absolute number (the same call at the same thread setting has measured 21 ms and 32 ms on the same
machine under different load).
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from fraud_detection import config

BENCH_PATH = config.ROOT / "reports" / "bench.md"
RAW_COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
            "newbalanceDest"]
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT")
# The part of a scoring call that the separately timed steps do not account for. It is a difference of medians, not
# a measurement of anything: `predict.score`'s frame handling, the per-row response loop and timing noise.
REMAINDER = "remainder (not timed)"


# --------------------------------------------------------------------------- what was measured on
def _sysctl(name: str) -> str | None:
    try:
        r = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() or None


def _cpu_model() -> str | None:
    if sys.platform == "darwin":
        return _sysctl("machdep.cpu.brand_string")
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def _memory_gb() -> float | None:
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        mem = _sysctl("hw.memsize") if sys.platform == "darwin" else None
        return round(int(mem) / 2**30, 1) if mem else None


def machine_info() -> dict:
    """Hardware, load, library versions and thread settings: what a latency number has to be read against."""
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for pkg in ("numpy", "pandas", "scikit-learn", "fastapi", "pydantic", "shap", "threadpoolctl"):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    pools, effective = [], None
    try:
        from threadpoolctl import threadpool_info

        pools = [{"user_api": p.get("user_api"), "internal_api": p.get("internal_api"),
                  "num_threads": p.get("num_threads")} for p in threadpool_info()]
    except ImportError:
        pass
    try:
        from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

        effective = int(_openmp_effective_n_threads())
    except ImportError:
        pass
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except (OSError, AttributeError):
        load = None
    return {"time_utc": datetime.now(UTC).isoformat(timespec="seconds"), "platform": platform.platform(),
            "machine": platform.machine(), "cpu": _cpu_model(), "logical_cpus": os.cpu_count(),
            "memory_gb": _memory_gb(), "load_average_1_5_15": load, "python": platform.python_version(),
            "versions": versions, "thread_env": {k: os.environ.get(k) for k in THREAD_VARS},
            "thread_pools": pools, "sklearn_openmp_threads": effective}


# --------------------------------------------------------------------------- timing helpers
def _payloads(n: int) -> list[dict]:
    df = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    df = df.sample(n=min(n, len(df)), random_state=config.SEED)
    out = df[RAW_COLS].to_dict(orient="records")
    for r in out:
        r["step"] = int(r["step"]); r["type"] = str(r["type"])
    return out


def summarise(lat_ms, rows_per_call: int = 1) -> dict:
    """Median, tail and throughput of a list of call latencies in milliseconds. Throughput is rows per second of
    back-to-back calls from one client (rows / total time), not a concurrent figure."""
    lat = np.asarray(lat_ms, dtype=float)
    return {"n": int(len(lat)), "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95)),
            "p99_ms": float(np.percentile(lat, 99)), "mean_ms": float(lat.mean()), "min_ms": float(lat.min()),
            "max_ms": float(lat.max()), "per_s": float(rows_per_call * len(lat) * 1000 / lat.sum())}


def time_calls(client, path: str, bodies: list, repeats: int, warmup: int = 0) -> np.ndarray:
    """Latencies (ms) of `repeats` POSTs, cycling through `bodies`, after `warmup` untimed calls."""
    lat = []
    for i in range(-warmup, repeats):
        body = bodies[i % len(bodies)]
        t0 = time.perf_counter()
        r = client.post(path, json=body)
        dt = (time.perf_counter() - t0) * 1000
        assert r.status_code == 200, r.text
        if i >= 0:
            lat.append(dt)
    return np.asarray(lat)


def time_fn(fn, repeats: int, warmup: int = 1) -> np.ndarray:
    lat = []
    for i in range(-warmup, repeats):
        t0 = time.perf_counter()
        fn()
        dt = (time.perf_counter() - t0) * 1000
        if i >= 0:
            lat.append(dt)
    return np.asarray(lat)


# --------------------------------------------------------------------------- where one decision's time goes
def stage_breakdown(rows: list[dict], repeats: int = 30, warmup: int = 3) -> dict:
    """Median milliseconds of each step of `api._score` for these rows, timed step by step on the same inputs.

    The steps call the same functions the API calls. `feature matrix` is listed once but the API computes it twice
    per request (once inside `predict.score`, once for the ensemble and the log) and a third time when reasons are
    asked for; `calls_per_request` says so and `ms_per_request` multiplies it in.

    The last entry, `REMAINDER`, is the whole call's median minus the steps' medians (never below zero). Nothing
    times it directly, so it is not a step: it holds `predict.score`'s frame handling (copying the request frame
    and attaching the new columns), the per-row loop that builds the response models, and the noise of subtracting
    medians taken at different moments. It used to be labelled "response objects", which was wrong for a single
    row: timed on its own the loop takes about 0.06 ms for one row (and about 11 ms for 500, where it is most of
    the remainder), while the remainder for one row has measured 2 to 3 ms at one or two OpenMP threads and
    anything from 0 to 79 ms at eight on a loaded machine (docs/performance_audit.md, PERF-09 and "Independent
    verification")."""
    from fraud_detection import api
    from fraud_detection.features import matrix

    bundle, ens = api.get_bundle(), api.get_ensemble()
    txns = [api.Transaction(**r) for r in rows]
    df = pd.DataFrame([t.model_dump() for t in txns])
    X = matrix(bundle, df)
    raw = bundle["model"].predict_proba(X)[:, 1]
    steps = {
        "request validation": (lambda: [api.Transaction(**r) for r in rows], 1),
        "request frame": (lambda: pd.DataFrame([t.model_dump() for t in txns]), 1),
        "feature matrix": (lambda: matrix(bundle, df), 2),
        "model score": (lambda: bundle["model"].predict_proba(X), 1),
    }
    if "calibrator" in bundle:
        from fraud_detection.calibration import decide

        steps["calibration and decision"] = (lambda: decide(bundle["calibrator"].predict(raw),
                                                            bundle["cost_threshold"], bundle["review_band"]), 1)
    if "ood" in bundle:
        from fraud_detection.ood import flag

        steps["out-of-distribution check"] = (lambda: flag(bundle, X), 1)
    if ens is not None:
        steps["ensemble disagreement"] = (lambda: np.column_stack(
            [m.predict_proba(X.reindex(columns=ens["columns"], fill_value=0))[:, 1] for m in ens["members"]]).std(1),
            1)

    def whole():
        return api._score(txns, False)

    with _logging("0"):
        out = {name: {"ms": float(np.median(time_fn(fn, repeats, warmup))), "calls_per_request": calls}
               for name, (fn, calls) in steps.items()}
        total = float(np.median(time_fn(whole, repeats, warmup)))
        scored = [s.model_dump() for s in whole()]
    with tempfile.TemporaryDirectory(prefix="fraud-bench-") as tmp, _logging("1"), _log_to(Path(tmp) / "r.jsonl"):
        log_ms = float(np.median(time_fn(lambda: api._log(X, scored), repeats, warmup)))
    for v in out.values():
        v["ms_per_request"] = v["ms"] * v["calls_per_request"]
    accounted = sum(v["ms_per_request"] for k, v in out.items() if k != "request validation")
    out[REMAINDER] = {"ms": max(total - accounted, 0.0), "calls_per_request": 1,
                      "ms_per_request": max(total - accounted, 0.0)}
    for v in out.values():
        v["share_of_score_call"] = v["ms_per_request"] / total if total else None
    out["request validation"]["share_of_score_call"] = None  # happens before the call, in FastAPI
    return {"rows": len(rows), "score_call_ms": total, "steps": out,
            "request_log_ms": log_ms, "request_log_note": "extra, when FRAUD_LOG_REQUESTS is on (the default)"}


class _logging:
    """Set FRAUD_LOG_REQUESTS for a block and put the previous value back (the benchmark used to leave it at "0" for
    the rest of the process, silently switching the request log off for whatever ran next)."""

    def __init__(self, value: str):
        self.value = value

    def __enter__(self):
        self.previous = os.environ.get("FRAUD_LOG_REQUESTS")
        os.environ["FRAUD_LOG_REQUESTS"] = self.value

    def __exit__(self, *exc):
        if self.previous is None:
            os.environ.pop("FRAUD_LOG_REQUESTS", None)
        else:
            os.environ["FRAUD_LOG_REQUESTS"] = self.previous


class _log_to:
    """Send the API's request log to `path` for a block (so a benchmark never appends to runs/requests.jsonl)."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self):
        from fraud_detection import api

        self.previous = api.requests_log_path
        api.requests_log_path = lambda: self.path

    def __exit__(self, *exc):
        from fraud_detection import api

        api.requests_log_path = self.previous


# --------------------------------------------------------------------------- optional sections
def thread_sweep(limits, repeats: int, batch_sizes, warmup: int, concurrency=(), stages: bool = True) -> list[dict]:
    """The benchmark again under each value of OMP_NUM_THREADS, one child process per value.

    A child process, not an in-process limit set here: an in-process sweep with `threadpool_limits` in the main
    thread showed no effect, because the server's worker threads (which run the handlers) kept the environment's
    thread count. That was measured on macOS with LLVM's OpenMP runtime only. A limit set inside the worker thread
    does take effect there, and Linux with GNU OpenMP was not measured; the environment variable is what this sweep
    varies because it covers every thread on either.

    `stages=False` is passed on, so a run that skips the step breakdown does not pay for it once per child. Each
    entry carries the load average its child started under: under changing load two runs at the same thread setting
    have differed by more than a factor of two, so a number is only comparable with rows taken under similar load."""
    out = []
    for k in limits:
        with tempfile.TemporaryDirectory(prefix="fraud-bench-") as tmp:
            target = Path(tmp) / "bench.json"
            cmd = [sys.executable, "-m", "fraud_detection.bench", "--repeats", str(repeats), "--warmup", str(warmup),
                   "--batch-sizes", *[str(n) for n in batch_sizes], "--no-report", "--json", str(target)]
            if concurrency:
                cmd += ["--concurrency", *[str(c) for c in concurrency]]
            if not stages:
                cmd.append("--no-stages")
            env = {**os.environ, "OMP_NUM_THREADS": str(int(k))}
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            if r.returncode != 0 or not target.exists():
                out.append({"omp_num_threads": int(k), "error": r.stderr[-500:]})
                continue
            child = json.loads(target.read_text())
        out.append({"omp_num_threads": int(k),
                    "sklearn_openmp_threads": child["machine"].get("sklearn_openmp_threads"),
                    "load_average": child["machine"].get("load_average_1_5_15"),
                    **{key: child.get(key) for key in ("single", "batch", "stages", "concurrency")}})
    return out


def concurrency_sweep(rows: list[dict], levels, calls: int = 200) -> list[dict]:
    """Throughput of single-row decisions when `c` threads score at once (the API runs its handlers in worker
    threads, so this is what concurrent clients get from one process, without the HTTP layer)."""
    from fraud_detection import api

    txns = [[api.Transaction(**r)] for r in rows[:20]]

    def one(i: int) -> float:
        t0 = time.perf_counter()
        api._score(txns[i % len(txns)], False)
        return (time.perf_counter() - t0) * 1000

    out = []
    for c in levels:
        with ThreadPoolExecutor(max_workers=int(c)) as pool:
            list(pool.map(one, range(2 * int(c))))  # warm the threads
            t0 = time.perf_counter()
            lat = list(pool.map(one, range(calls)))
            wall = time.perf_counter() - t0
        out.append({"threads": int(c), "calls": calls, "decisions_per_s": calls / wall,
                    "p50_ms": float(np.percentile(lat, 50)), "p95_ms": float(np.percentile(lat, 95))})
    return out


def offline(repeats: int = 3) -> dict:
    """Batch-side hot paths on the files of the current workspace (skipped where a file is missing)."""
    import pickle

    import joblib

    from fraud_detection import monitor
    from fraud_detection.features import matrix
    from fraud_detection.predict import score

    out = {}
    path = config.MODELS_DIR / "best.joblib"
    out["load bundle"] = {**summarise(time_fn(lambda: joblib.load(path), repeats, 1)),
                          "rows": None, "bytes": path.stat().st_size}
    bundle = joblib.load(path)
    out["load bundle"]["pickled_bytes_by_part"] = {
        k: len(pickle.dumps(v, protocol=pickle.HIGHEST_PROTOCOL)) for k, v in bundle.items()
        if k in ("model", "calibrator", "conformal", "ood")}
    raw = next((p for p in (config.RAW_CSV, config.RAW_DIR / "synthetic.csv") if p.exists()), None)
    if raw is not None:
        from fraud_detection.data import load_raw
        from fraud_detection.sequence import add_account_history

        df = load_raw(raw)
        out["account history, raw file"] = {**summarise(time_fn(lambda: add_account_history(df), repeats, 1),
                                                         len(df)), "rows": int(len(df))}
        del df
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    out["feature matrix, test split"] = {**summarise(time_fn(lambda: matrix(bundle, test), repeats, 1), len(test)),
                                         "rows": int(len(test))}
    out["predict.score, test split"] = {**summarise(time_fn(lambda: score(test, bundle), repeats, 1), len(test)),
                                        "rows": int(len(test))}
    ref_path = monitor.reference_path()
    if ref_path.exists():
        ref = json.loads(ref_path.read_text())
        X = matrix(bundle, test)
        for n in (1000, 10000):
            if len(X) >= n:
                Xn = X.iloc[:n]
                out[f"monitor.check_features, {n:,} rows"] = {
                    **summarise(time_fn(lambda Xn=Xn: monitor.check_features(bundle, Xn, ref), repeats * 3, 1), n),
                    "rows": n}
    return out


# --------------------------------------------------------------------------- the benchmark
def run(repeats: int = 50, batch_sizes=(10, 100, 500), warmup: int = 5, batch_repeats: int | None = None,
        stages: bool = True, threads=(), concurrency=(), with_offline: bool = False) -> dict:
    from fraud_detection import api

    batch_repeats = batch_repeats or max(repeats // 5, 3)
    rows = _payloads(max(batch_sizes))
    with _logging("0"):
        client = TestClient(api.app)
        health = client.get("/health").json()
        out = {"machine": machine_info(),
               "settings": {"repeats": repeats, "warmup": warmup, "batch_repeats": batch_repeats,
                            "request_logging": "off, except in the row that says otherwise",
                            "client": "FastAPI TestClient, in process, one call at a time"},
               "attachments": {k: health.get(k) for k in ("calibrated", "ensemble", "ood_detector")},
               "model": health["model"], "single": {}, "batch": []}
        for name, path in (("predict", "/predict"), ("predict + reasons", "/predict?explain=true")):
            out["single"][name] = summarise(time_calls(client, path, rows[:20], repeats, warmup))
        for n in batch_sizes:
            lat = time_calls(client, "/predict/batch", [rows[:n]], batch_repeats, min(warmup, 2))
            s = summarise(lat, n)
            out["batch"].append({"n": n, "repeats": s["n"], "total_ms": s["p50_ms"], "p95_ms": s["p95_ms"],
                                 "per_row_ms": s["p50_ms"] / n, "rows_per_s": n * 1000 / s["p50_ms"]})
        with tempfile.TemporaryDirectory(prefix="fraud-bench-") as tmp, _logging("1"), \
                _log_to(Path(tmp) / "requests.jsonl"):
            out["single"]["predict, request log on"] = summarise(
                time_calls(client, "/predict", rows[:20], repeats, warmup))
    if stages:
        out["stages"] = [stage_breakdown(rows[:1], max(repeats // 2, 5)),
                         stage_breakdown(rows[:max(batch_sizes)], max(batch_repeats, 5), 1)]
    if concurrency:
        with _logging("0"):
            out["concurrency"] = concurrency_sweep(rows, concurrency)
    if with_offline:
        out["offline"] = offline()
    if threads:
        out["threads"] = thread_sweep(threads, repeats, batch_sizes, warmup, concurrency, stages)
    out["machine"]["load_average_after"] = machine_info()["load_average_1_5_15"]
    return out


# --------------------------------------------------------------------------- report
def _machine_line(m: dict) -> str:
    threads = ", ".join(f"{k}={v}" for k, v in (m.get("thread_env") or {}).items() if v) or "no thread variables set"
    load, after = m.get("load_average_1_5_15"), m.get("load_average_after")
    # both ends of the run: a number taken while the load was changing is not comparable with one that was not
    return (f"Machine: {m.get('cpu') or m.get('machine')}, {m.get('logical_cpus')} logical CPUs, "
            f"{m.get('memory_gb')} GB, {m.get('platform')}; Python {m.get('python')}, scikit-learn "
            f"{(m.get('versions') or {}).get('scikit-learn')}, pandas {(m.get('versions') or {}).get('pandas')}; "
            f"{threads}; scikit-learn uses {m.get('sklearn_openmp_threads')} OpenMP thread(s); load average "
            f"{load[0] if load else 'n/a'} when the run started" + (f", {after[0]} when it ended" if after else "")
            + ".")


def write_report(res: dict, path=None):
    path = path or BENCH_PATH
    att = ", ".join(k for k, v in res["attachments"].items() if v) or "none"
    st = res.get("settings", {})
    L = ["# Serving benchmark", "", f"_Data: {config.data_source()}. In-process FastAPI test client, one call at a "
         f"time, model `{res['model']}`, attachments: {att}._", ""]
    if res.get("machine"):
        L += [_machine_line(res["machine"]), ""]
    L += [f"Each row is {st.get('repeats', '?')} timed calls after {st.get('warmup', 0)} warm-up calls "
          f"(batches: {st.get('batch_repeats', 1)} calls). Throughput is back-to-back calls from one client.", "",
          "| Call | n | p50 ms | p95 ms | max ms | Decisions / s |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['n']} | {v['p50_ms']:.1f} | {v['p95_ms']:.1f} | {v['max_ms']:.1f} | "
          f"{v.get('per_s', 1000 / v['p50_ms']):.0f} |" for k, v in res["single"].items()]
    L += ["", "| Batch size | Calls | Median ms | p95 ms | Per row ms | Rows / s |", "|---|---|---|---|---|---|"]
    L += [f"| {b['n']} | {b.get('repeats', 1)} | {b['total_ms']:.0f} | {b.get('p95_ms', b['total_ms']):.0f} | "
          f"{b['per_row_ms']:.2f} | {b['rows_per_s']:.0f} |" for b in res["batch"]]
    for stage in res.get("stages", []):
        L += ["", f"## Where the time goes: {stage['rows']} row{'s' if stage['rows'] != 1 else ''} per call", "",
              f"The scoring call takes {stage['score_call_ms']:.2f} ms at the median (request log off).", "",
              "| Step | ms per call | Calls per request | ms per request | Share |", "|---|---|---|---|---|"]
        for name, v in stage["steps"].items():
            share = f"{v['share_of_score_call']:.0%}" if v.get("share_of_score_call") is not None else "before the call"
            L.append(f"| {name} | {v['ms']:.3f} | {v['calls_per_request']} | {v['ms_per_request']:.3f} | {share} |")
        L.append(f"| request log (when on) | {stage['request_log_ms']:.3f} | 1 | {stage['request_log_ms']:.3f} | "
                 "extra |")
    sweep = [t for t in res.get("threads") or [] if "error" not in t]
    if sweep:
        L += ["", "## OpenMP threads (one child process per value of OMP_NUM_THREADS)", "",
              "| OMP_NUM_THREADS | Load average at start | Single p50 ms | Single p95 ms | Model score, 1 row ms | "
              f"Ensemble, 1 row ms | {sweep[0]['batch'][-1]['n']}-row batch ms | Best concurrent decisions / s |",
              "|---|---|---|---|---|---|---|---|"]
        for t in sweep:
            steps = (t.get("stages") or [{}])[0].get("steps", {})
            best = max((c["decisions_per_s"] for c in t.get("concurrency") or []), default=None)
            load = t.get("load_average")
            L.append(f"| {t['omp_num_threads']} | {load[0] if load else 'n/a'} | "
                     f"{t['single']['predict']['p50_ms']:.1f} | "
                     f"{t['single']['predict']['p95_ms']:.1f} | "
                     + " | ".join(f"{steps[k]['ms']:.2f}" if k in steps else "-"
                                  for k in ("model score", "ensemble disagreement"))
                     + f" | {t['batch'][-1]['total_ms']:.0f} | " + (f"{best:.0f}" if best else "-") + " |")
    if res.get("concurrency"):
        L += ["", "## Concurrent single decisions (threads in one process, no HTTP)", "",
              "| Threads | Decisions / s | p50 ms | p95 ms |", "|---|---|---|---|"]
        L += [f"| {c['threads']} | {c['decisions_per_s']:.0f} | {c['p50_ms']:.1f} | {c['p95_ms']:.1f} |"
              for c in res["concurrency"]]
    if res.get("offline"):
        L += ["", "## Batch-side hot paths", "", "| Step | Rows | Median ms | Rows / s |", "|---|---|---|---|"]
        for name, v in res["offline"].items():
            rows = f"{v['rows']:,}" if v.get("rows") else "-"
            rate = f"{v['per_s']:,.0f}" if v.get("rows") else "-"
            L.append(f"| {name} | {rows} | {v['p50_ms']:.1f} | {rate} |")
    s, e = res["single"]["predict"], res["single"].get("predict + reasons")
    # The reasons figure is reported as a cost of the current implementation and nothing more. It used to end "so
    # reasons belong on the analyst's click, not in the hot path", which does not follow: most of the cost is a SHAP
    # explainer rebuilt on every call (docs/performance_audit.md, PERF-07).
    tail = [f"A single decision with {att if att != 'none' else 'no attachments'} takes {s['p50_ms']:.0f} ms at the "
            "median" + (f"; SHAP reasons add {e['p50_ms'] - s['p50_ms']:.0f} ms as currently implemented (read "
                        "docs/performance_audit.md, PERF-07, before taking that as what reasons have to cost)"
                        if e else "") + "."]
    if res.get("stages"):
        steps = {k: v for k, v in res["stages"][0]["steps"].items()
                 if v.get("share_of_score_call") is not None and k != REMAINDER}
        top = sorted(steps.items(), key=lambda kv: -kv[1]["ms_per_request"])[:3]
        tail.append("For one row the largest timed steps are " + ", ".join(
            f"{k} ({v['share_of_score_call']:.0%})" for k, v in top) + ".")
        rest = res["stages"][0]["steps"].get(REMAINDER)
        if rest is not None and rest.get("share_of_score_call") is not None:
            tail.append(f"{rest['share_of_score_call']:.0%} of that call is not accounted for by the timed steps "
                        "(frame handling, the response loop and timing noise; a difference of medians, not a "
                        "measurement).")
    tail.append(f"A batch spreads the fixed per-call work over its rows: {res['batch'][-1]['per_row_ms']:.2f} ms per "
                f"row at {res['batch'][-1]['n']} rows. These are application numbers on a shared machine; add "
                "network, auth and the process model of the deployment on top.")
    L += ["", " ".join(tail), ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repeats", type=int, default=50, help="timed calls per single-call row")
    p.add_argument("--warmup", type=int, default=5, help="untimed calls before each row")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[10, 100, 500])
    p.add_argument("--threads", type=int, nargs="*", default=[],
                   help="OMP_NUM_THREADS values to compare, each in a child process, e.g. 1 2 8")
    p.add_argument("--concurrency", type=int, nargs="*", default=[], help="client thread counts, e.g. 1 2 4 8")
    p.add_argument("--offline", action="store_true", help="also time the batch-side hot paths")
    p.add_argument("--no-stages", action="store_true", help="skip the per-step breakdown")
    p.add_argument("--json", default=None, help="write the numbers here instead of models/bench.json")
    p.add_argument("--no-report", action="store_true", help="do not rewrite reports/bench.md")
    a = p.parse_args()
    res = run(a.repeats, tuple(a.batch_sizes), a.warmup, stages=not a.no_stages, threads=tuple(a.threads),
              concurrency=tuple(a.concurrency), with_offline=a.offline)
    print(_machine_line(res["machine"]))
    for k, v in res["single"].items():
        print(f"{k}: median {v['p50_ms']:.1f} ms, p95 {v['p95_ms']:.1f} ms, {v['per_s']:.0f} decisions/s (n={v['n']})")
    for b in res["batch"]:
        print(f"batch {b['n']}: median {b['total_ms']:.0f} ms, p95 {b['p95_ms']:.0f} ms, {b['per_row_ms']:.2f} ms/row, "
              f"{b['rows_per_s']:.0f} rows/s (n={b['repeats']})")
    for stage in res.get("stages", []):
        print(f"steps, {stage['rows']} row(s): scoring call {stage['score_call_ms']:.2f} ms")
        for name, v in stage["steps"].items():
            share = f"{v['share_of_score_call']:.0%}" if v.get("share_of_score_call") is not None else "  -"
            print(f"  {name:28s} {v['ms_per_request']:8.3f} ms  {share}")
    for t in res.get("threads", []):
        if "error" in t:
            print(f"OMP_NUM_THREADS={t['omp_num_threads']}: failed: {t['error'][-200:]}")
            continue
        best = max((c["decisions_per_s"] for c in t.get("concurrency") or []), default=float("nan"))
        print(f"OMP_NUM_THREADS={t['omp_num_threads']}: single median {t['single']['predict']['p50_ms']:.1f} ms, p95 "
              f"{t['single']['predict']['p95_ms']:.1f} ms; batch {t['batch'][-1]['n']} median "
              f"{t['batch'][-1]['total_ms']:.0f} ms; best concurrent throughput {best:.0f} decisions/s")
    for c in res.get("concurrency", []):
        print(f"{c['threads']} thread(s): {c['decisions_per_s']:.0f} decisions/s, p50 {c['p50_ms']:.1f} ms, p95 "
              f"{c['p95_ms']:.1f} ms")
    for name, v in (res.get("offline") or {}).items():
        print(f"{name}: median {v['p50_ms']:.1f} ms" + (f", {v['per_s']:,.0f} rows/s" if v.get("rows") else ""))
    out_json = Path(a.json) if a.json else config.MODELS_DIR / "bench.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2))
    if not a.no_report:
        write_report(res)
        print(f"wrote {config.shown(BENCH_PATH)}")


if __name__ == "__main__":
    main()
