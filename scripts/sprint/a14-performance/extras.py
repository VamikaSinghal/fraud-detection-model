"""Smaller measurements for docs/performance_audit.md, one function each; results are merged into
experiments/results/a14-performance/extras.json.

    $PY scripts/sprint/a14-performance/extras.py history_scale cold_start monitor_endpoint bundle_anatomy tree_dispatch

history_scale     `sequence.add_history` on the synthetic ledger tiled to 0.3M, 1M, 3M and 6M rows (each tile gets
                  its own account names, so accounts repeat as often as in the original): seconds and peak memory.
                  Checks the module's claim that 6M rows take seconds.
cold_start        a fresh interpreter: import the API module, load the bundle and the ensemble, score the first and
                  the second request; seconds and resident memory after each (median of 3 processes).
monitor_endpoint  GET /monitor over the last 1,000 / 5,000 / 20,000 logged rows: total and per-step milliseconds.
bundle_anatomy    bytes and load time of each part of models/best.joblib.
tree_dispatch     a one-row predict_proba of the served model and of each ensemble member against its number of
                  trees: the per-tree cost of scikit-learn's Python loop over boosting iterations.

history_scale_prototype / history_breakdown / feature_memory
                  the prototype history at the same sizes (checked against the shipped function up to 3M rows),
                  `add_history` statement by statement, and peak allocations of the feature path.
thread_limit_scope  whether `threadpoolctl.threadpool_limits(1)` set in the main thread is seen by worker threads.

Synthetic PaySim-shaped data; wall-clock on a shared machine.
"""

import io
import json
import os
import pickle
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection import config

OUT = config.ROOT / "experiments" / "results" / "a14-performance" / "extras.json"
RSS_DIV = 1024 * 1024 if sys.platform == "darwin" else 1024


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / RSS_DIV, 1)


def med_ms(fn, reps: int, warm: int = 1) -> dict:
    for _ in range(warm):
        fn()
    lat = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        lat.append((time.perf_counter() - t0) * 1000)
    return {"median_ms": round(float(np.median(lat)), 3), "p95_ms": round(float(np.percentile(lat, 95)), 3),
            "n": reps}


# --------------------------------------------------------------------------- sequence.add_history at scale
def _tiled_ledger(rows: int) -> pd.DataFrame:
    base = pd.read_csv(config.RAW_DIR / "synthetic.csv", usecols=["step", "amount", "nameOrig", "nameDest"])
    tiles = -(-rows // len(base))
    parts = []
    for k in range(tiles):
        part = base.copy()
        part["nameOrig"] = part["nameOrig"] + f"_{k}"
        part["nameDest"] = part["nameDest"] + f"_{k}"
        parts.append(part)
    return pd.concat(parts, ignore_index=True).iloc[:rows]


def _history_prototype_child(rows: int, check: bool) -> dict:
    """The prototype `fast_paths.history_arrays` on the same tiled ledger; with `check`, also the shipped function
    and an exact comparison of all three columns for both account columns."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fast_paths as fp

    from fraud_detection.sequence import WINDOW, add_history

    df = _tiled_ledger(rows)
    out = {"rows": int(len(df)), "checked_against_shipped": check}
    for col, prefix in (("nameDest", "dest"), ("nameOrig", "orig")):
        t0 = time.perf_counter()
        txns, amount, recent = fp.history_arrays(df, col)
        out[f"{prefix}_s"] = round(time.perf_counter() - t0, 3)
        if check:
            t0 = time.perf_counter()
            ref = add_history(df, col, prefix)
            out[f"{prefix}_shipped_s"] = round(time.perf_counter() - t0, 3)
            out[f"{prefix}_equal"] = bool(
                np.array_equal(ref[f"{prefix}_prior_txns"].to_numpy(), txns)
                and np.array_equal(ref[f"{prefix}_prior_amount"].to_numpy(), amount)
                and np.array_equal(ref[f"{prefix}_prior_txns_{WINDOW}h"].to_numpy(), recent))
            del ref
        del txns, amount, recent
    out["both_s"] = round(out["dest_s"] + out["orig_s"], 3)
    out["peak_rss_mb"] = peak_rss_mb()
    return out


def history_scale_prototype(sizes=(300_000, 1_000_000, 3_000_000, 6_000_000)) -> list[dict]:
    """Prototype timings at each size (one process each); checked against the shipped function up to 3M rows (the
    6M comparison would hold both results at once and pass the memory budget)."""
    out = []
    for n in sizes:
        r = subprocess.run([sys.executable, __file__, "_history_prototype_child", str(n),
                            "check" if n <= 3_000_000 else "nocheck"], capture_output=True, text=True, check=False)
        if r.returncode != 0:
            out.append({"rows": n, "error": r.stderr[-300:]})
            break
        out.append(json.loads(r.stdout.strip().splitlines()[-1]))
        print("  ", out[-1])
    return out


def _history_child(rows: int) -> dict:
    from fraud_detection.sequence import add_history

    df = _tiled_ledger(rows)
    out = {"rows": int(len(df)), "rss_before_mb": peak_rss_mb()}
    for col, prefix in (("nameDest", "dest"), ("nameOrig", "orig")):
        t0 = time.perf_counter()
        res = add_history(df, col, prefix)
        out[f"{prefix}_s"] = round(time.perf_counter() - t0, 3)
        out[f"{prefix}_max_prior_txns"] = int(res[f"{prefix}_prior_txns"].max())
        del res
    out["both_s"] = round(out["dest_s"] + out["orig_s"], 3)
    out["peak_rss_mb"] = peak_rss_mb()
    return out


def history_scale(sizes=(300_000, 1_000_000, 3_000_000, 6_000_000)) -> list[dict]:
    """One process per size so the peak memory is that size's own."""
    out = []
    for n in sizes:
        if out and out[-1]["peak_rss_mb"] * n / out[-1]["rows"] > 1500:  # stay inside the sprint's memory budget
            out.append({"rows": n, "skipped": "estimated peak memory "
                        f"{out[-1]['peak_rss_mb'] * n / out[-1]['rows']:.0f} MB is over the 1.5 GB budget"})
            break
        r = subprocess.run([sys.executable, __file__, "_history_child", str(n)], capture_output=True, text=True,
                           check=False)
        if r.returncode != 0:
            out.append({"rows": n, "error": r.stderr[-300:]})
            break
        out.append(json.loads(r.stdout.strip().splitlines()[-1]))
        print("  ", out[-1])
    return out


# --------------------------------------------------------------------------- cold start
_COLD = r"""
import json, os, resource, sys, time
os.environ["FRAUD_LOG_REQUESTS"] = "0"
div = 1024 * 1024 if sys.platform == "darwin" else 1024
rss = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / div, 1)
out = {}
t0 = time.perf_counter()
for name in ("numpy", "pandas", "sklearn.ensemble", "fastapi", "matplotlib.pyplot", "shap"):
    t = time.perf_counter(); __import__(name); out["import " + name] = round(time.perf_counter() - t, 3)
t = time.perf_counter(); from fraud_detection import api
out["import fraud_detection.api (rest)"] = round(time.perf_counter() - t, 3)
out["import_total_s"] = round(time.perf_counter() - t0, 3); out["rss_after_import_mb"] = rss()
t = time.perf_counter(); b = api.get_bundle(); out["load_bundle_s"] = round(time.perf_counter() - t, 3)
t = time.perf_counter(); api.get_ensemble(); out["load_ensemble_s"] = round(time.perf_counter() - t, 3)
out["rss_after_load_mb"] = rss()
txn = [api.Transaction(step=10, type="TRANSFER", amount=1000.0, nameOrig="C1", oldbalanceOrg=5000.0,
                       newbalanceOrig=4000.0, nameDest="C2", oldbalanceDest=0.0, newbalanceDest=1000.0)]
t = time.perf_counter(); api._score(txn, False); out["first_request_s"] = round(time.perf_counter() - t, 4)
t = time.perf_counter(); api._score(txn, False); out["second_request_s"] = round(time.perf_counter() - t, 4)
t = time.perf_counter(); api._score(txn, True); out["first_request_with_reasons_s"] = round(time.perf_counter() - t, 4)
t = time.perf_counter(); api._score(txn, True); out["second_request_with_reasons_s"] = round(time.perf_counter() - t, 4)
out["rss_after_requests_mb"] = rss(); out["ready_total_s"] = round(time.perf_counter() - t0, 3)
print(json.dumps(out))
"""


def cold_start(reps: int = 3) -> dict:
    runs = []
    for _ in range(reps):
        r = subprocess.run([sys.executable, "-c", _COLD], capture_output=True, text=True, check=True)
        runs.append(json.loads(r.stdout.strip().splitlines()[-1]))
    return {"runs": runs, "median": {k: float(np.median([x[k] for x in runs])) for k in runs[0]}}


# --------------------------------------------------------------------------- GET /monitor
def monitor_endpoint(sizes=(1000, 5000, 20000)) -> dict:
    from fastapi.testclient import TestClient

    from fraud_detection import api, monitor
    from fraud_detection.features import matrix

    ref_path = monitor.reference_path()
    made_reference = False
    bundle = api.get_bundle()
    if not ref_path.exists():  # the baseline artifacts carry no monitoring reference: build one, remove it after
        from fraud_detection.train import load_split

        X_val, _ = load_split("val")
        ref_path.write_text(json.dumps(monitor.build_reference(
            bundle, X_val.reindex(columns=bundle["columns"], fill_value=0).astype(float))))
        made_reference = True
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").iloc[:max(sizes)]
    X = matrix(bundle, test)
    p = bundle["model"].predict_proba(X)[:, 1]
    scored = [{"fraud_probability": float(v), "decision": "legit", "ensemble_std": 0.0} for v in p]
    tmp = Path(tempfile.mkdtemp(prefix="a14-monitor-")) / "requests.jsonl"
    original = api.requests_log_path
    api.requests_log_path = lambda: tmp
    os.environ["FRAUD_LOG_REQUESTS"] = "1"
    out = {"made_reference": made_reference, "sizes": {}}
    try:
        api._log(X, scored)
        out["log_bytes"] = tmp.stat().st_size
        out["log_bytes_per_row"] = round(tmp.stat().st_size / len(X), 1)
        client = TestClient(api.app)
        ref = json.loads(ref_path.read_text())
        for n in sizes:
            lines = api._tail_lines(tmp, n)
            rows, _ = api._parse_log(lines)
            frame = pd.DataFrame([r["features"] for r in rows]).reindex(columns=bundle["columns"],
                                                                        fill_value=0).astype(float)
            reps = 5 if n >= 20000 else 10
            out["sizes"][str(n)] = {
                "endpoint": med_ms(lambda n=n: client.get(f"/monitor?last={n}"), reps),
                "read tail": med_ms(lambda n=n: api._tail_lines(tmp, n), reps),
                "parse JSON lines": med_ms(lambda lines=lines: api._parse_log(lines), reps),
                "build frame": med_ms(lambda rows=rows: pd.DataFrame([r["features"] for r in rows]).reindex(
                    columns=bundle["columns"], fill_value=0).astype(float), reps),
                "monitor.check_features": med_ms(lambda frame=frame: monitor.check_features(bundle, frame, ref),
                                                 reps)}
            print("  ", n, {k: v["median_ms"] for k, v in out["sizes"][str(n)].items()})
    finally:
        api.requests_log_path = original
        os.environ["FRAUD_LOG_REQUESTS"] = "0"
        tmp.unlink(missing_ok=True)
        if made_reference:
            ref_path.unlink(missing_ok=True)
    return out


# --------------------------------------------------------------------------- the bundle, part by part
def bundle_anatomy() -> dict:
    path = config.MODELS_DIR / "best.joblib"
    bundle = joblib.load(path)
    out = {"file_bytes": path.stat().st_size, "load_whole_file": med_ms(lambda: joblib.load(path), 5), "parts": {}}
    for k, v in bundle.items():
        buf = io.BytesIO()
        joblib.dump(v, buf)
        data = buf.getvalue()
        if len(data) < 2000:
            continue
        out["parts"][k] = {"bytes": len(data), "share_of_file": round(len(data) / out["file_bytes"], 3),
                           "load": med_ms(lambda data=data: joblib.load(io.BytesIO(data)), 5),
                           "pickle_bytes": len(pickle.dumps(v, protocol=pickle.HIGHEST_PROTOCOL))}
    det = bundle.get("ood", {}).get("detector")
    if det is not None:
        out["ood_detector"] = {"trees": len(det.estimators_), "max_samples": int(det._max_samples),
                               "nodes_total": int(sum(e.tree_.node_count for e in det.estimators_)),
                               "n_jobs": det.n_jobs}
    ens_path = config.MODELS_DIR / "ensemble.joblib"
    if ens_path.exists():
        out["ensemble_file"] = {"bytes": ens_path.stat().st_size, "load": med_ms(lambda: joblib.load(ens_path), 5)}
    return out


# --------------------------------------------------------------------------- per-tree dispatch in predict_proba
def tree_dispatch() -> dict:
    from fraud_detection.features import matrix

    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    X1, X1000 = matrix(bundle, test.iloc[[3]]), matrix(bundle, test.iloc[:1000])
    models = {"served model": bundle["model"]}
    ens_path = config.MODELS_DIR / "ensemble.joblib"
    if ens_path.exists():
        ens = joblib.load(ens_path)
        models.update({f"ensemble member {i}": m for i, m in enumerate(ens["members"])})
    out = {}
    for name, m in models.items():
        one = med_ms(lambda m=m: m.predict_proba(X1), 200, 5)
        many = med_ms(lambda m=m: m.predict_proba(X1000), 40, 3)
        trees = int(getattr(m, "n_iter_", 0))
        out[name] = {"boosting_iterations": trees, "one_row_ms": one["median_ms"], "thousand_rows_ms":
                     many["median_ms"], "one_row_us_per_tree": round(one["median_ms"] * 1000 / trees, 2) if trees
                     else None}
    try:
        from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

        out["openmp_threads"] = int(_openmp_effective_n_threads())
    except ImportError:
        pass
    return out


# --------------------------------------------------------------------------- add_history, statement by statement
def history_breakdown() -> dict:
    """Milliseconds of each statement of `sequence.add_history` on the 300,000-row synthetic file (destination
    accounts), timed in sequence on the same intermediate values: where a vectorised function still spends time."""
    from fraud_detection.sequence import WINDOW, add_history

    df = pd.read_csv(config.RAW_DIR / "synthetic.csv")
    out, t = {}, time.perf_counter

    def lap(name, t0):
        out[name] = round((t() - t0) * 1000, 2)

    for _ in range(2):  # second pass is the warm one that is kept
        t0 = t(); frame = df.copy(); lap("frame copy", t0)
        t0 = t(); names = frame["nameDest"].astype(str); lap("cast account to str", t0)
        t0 = t(); codes, _ = pd.factorize(names); codes = codes.astype(np.int64); lap("factorize accounts", t0)
        step = frame["step"].to_numpy(dtype=np.int64)
        amount = frame["amount"].to_numpy(dtype=np.float64)
        t0 = t(); steps_sorted, rank = np.unique(step, return_inverse=True); lap("rank steps (np.unique)", t0)
        width = len(steps_sorted) + 1
        key = codes * width + rank.astype(np.int64)
        t0 = t(); order = np.argsort(key, kind="stable"); lap("stable argsort of (account, step)", t0)
        skey, samount = key[order], amount[order]
        t0 = t(); cum = pd.Series(samount).groupby(codes[order], sort=False).cumsum().to_numpy()
        lap("running sum per account (groupby cumsum)", t0)
        t0 = t()
        group_start = np.searchsorted(skey, codes * width, side="left")
        before_now = np.searchsorted(skey, key, side="left")
        window_start = np.searchsorted(steps_sorted, np.maximum(step - WINDOW, 0), side="left")
        before_window = np.searchsorted(skey, codes * width + window_start, side="left")
        lap("four searchsorted calls", t0)
        t0 = t()
        frame["dest_prior_txns"] = before_now - group_start
        frame["dest_prior_amount"] = np.where(before_now > group_start, cum[np.maximum(before_now - 1, 0)], 0.0)
        frame[f"dest_prior_txns_{WINDOW}h"] = before_now - before_window
        lap("three column inserts", t0)
    out["sum_of_statements_ms"] = round(sum(out.values()), 2)
    out["whole_function"] = med_ms(lambda: add_history(df, "nameDest", "dest"), 5)
    out["rows"] = int(len(df))
    out["distinct_accounts"] = int(df["nameDest"].nunique())
    return out


# --------------------------------------------------------------------------- peak allocations of the feature path
def feature_memory() -> dict:
    """Peak Python-level allocation (tracemalloc) of the feature path on the raw 300,000-row file and of a whole
    test-split `predict.score`, next to the size of the frame that goes in and the matrix that comes out."""
    import tracemalloc

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import fast_paths as fp

    from fraud_detection.features import engineer, matrix
    from fraud_detection.predict import score

    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    raw = pd.read_csv(config.RAW_DIR / "synthetic.csv").drop(columns=config.LEAKAGE_COLS)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")

    def peak(fn) -> float:
        tracemalloc.start()
        try:
            fn()
            return round(tracemalloc.get_traced_memory()[1] / 2**20, 1)
        finally:
            tracemalloc.stop()

    X = matrix(bundle, raw)
    return {"rows": int(len(raw)), "input_frame_mb": round(raw.memory_usage(deep=True).sum() / 2**20, 1),
            "output_matrix_mb": round(X.memory_usage(deep=True).sum() / 2**20, 1),
            "peak_mb": {"features.engineer": peak(lambda: engineer(raw)),
                        "features.matrix": peak(lambda: matrix(bundle, raw)),
                        "prototype matrix_fast": peak(lambda: fp.matrix_fast(bundle, raw)),
                        "predict.score, test split (45,000 rows)": peak(lambda: score(test, bundle))},
            "process_peak_rss_mb": peak_rss_mb()}


# --------------------------------------------------------------------------- does a run-time limit reach workers?
def thread_limit_scope() -> dict:
    """OpenMP threads scikit-learn would use, seen from the main thread and from threads started while
    `threadpool_limits(1)` is active in the main thread. If the workers still report the environment's value, a
    limit set at start-up in the main thread does not protect request handlers, which run in worker threads.

    That is what it reported on macOS with LLVM's OpenMP runtime, the only platform it was run on. It does not test
    a limit set inside the worker thread (which did take effect there, in independent verification) and says
    nothing about Linux with GNU OpenMP (docs/performance_audit.md, PERF-02)."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
    from threadpoolctl import threadpool_limits

    out = {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
           "main_thread_before_limit": int(_openmp_effective_n_threads())}
    with threadpool_limits(limits=1, user_api="openmp"):
        out["main_thread_under_limit_1"] = int(_openmp_effective_n_threads())
        seen = []
        t = threading.Thread(target=lambda: seen.append(int(_openmp_effective_n_threads())))
        t.start()
        t.join()
        out["new_thread_under_limit_1"] = seen[0]
        with ThreadPoolExecutor(max_workers=2) as pool:
            out["pool_workers_under_limit_1"] = sorted(pool.map(lambda _: int(_openmp_effective_n_threads()),
                                                                range(4)))
    out["limit_reaches_worker_threads"] = out["new_thread_under_limit_1"] == 1
    return out


TASKS = {"history_scale": history_scale, "history_scale_prototype": history_scale_prototype,
         "thread_limit_scope": thread_limit_scope,
         "history_breakdown": history_breakdown, "cold_start": cold_start,
         "monitor_endpoint": monitor_endpoint, "bundle_anatomy": bundle_anatomy, "tree_dispatch": tree_dispatch,
         "feature_memory": feature_memory}


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "_history_child":
        print(json.dumps(_history_child(int(sys.argv[2]))))
        return
    if len(sys.argv) >= 4 and sys.argv[1] == "_history_prototype_child":
        print(json.dumps(_history_prototype_child(int(sys.argv[2]), sys.argv[3] == "check")))
        return
    names = sys.argv[1:] or list(TASKS)
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res["thread_env"] = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "LOKY_MAX_CPU_COUNT")}
    for name in names:
        print(name, "...")
        t0 = time.perf_counter()
        res[name] = TASKS[name]()
        print(f"  done in {time.perf_counter() - t0:.1f}s")
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in names}, indent=1)[:6000])


if __name__ == "__main__":
    main()
