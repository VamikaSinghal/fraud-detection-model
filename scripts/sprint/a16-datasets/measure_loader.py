"""Load one dataset through `benchmark.loaders.load` and report its size, time and the process's peak memory.

    $PY scripts/sprint/a16-datasets/measure_loader.py paysim_mirror [--types TRANSFER CASH_OUT]
    $PY scripts/sprint/a16-datasets/measure_loader.py paysim_mirror --native-rows 1000000

`--native-rows N` also builds the benchmark's native features (`features.native`, registry entry `paysim`, which has
the same builder) on the first N rows and reports the peak of memory allocated while doing so (tracemalloc, which
NumPy and pandas report to), to size what a full benchmark run with PaySim would need.
"""

import argparse
import json
import resource
import sys
import time
import tracemalloc

from fraud_detection.benchmark import features, loaders, registry, schema


def peak() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("key")
    ap.add_argument("--types", nargs="*")
    ap.add_argument("--native-rows", type=int)
    a = ap.parse_args(argv)
    params = {"types": tuple(a.types)} if a.types else {}
    t0 = time.time()
    df = loaders.load(a.key, **params)
    secs = time.time() - t0
    checks = schema.validate_canonical(df, a.key)
    out = {"key": a.key, "params": params, "rows": len(df), "frauds": int(df["label"].sum()), "columns": df.shape[1],
           "frame_bytes": int(df.memory_usage(deep=True).sum()), "seconds": round(secs, 1),
           "peak_rss_bytes": peak(), "valid": checks["ok"], "warnings": checks["warnings"],
           "fingerprint": schema.content_fingerprint(df)}
    if a.native_rows:
        part = df.iloc[:a.native_rows].copy()
        del df
        tracemalloc.start()
        t1 = time.time()
        X, s = features.native(part, registry.get("paysim"))
        _, traced_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out["native"] = {"rows": len(part), "input_frame_bytes": int(part.memory_usage(deep=True).sum()),
                         "columns": X.shape[1], "matrix_bytes": int(X.memory_usage().sum()),
                         "seconds": round(time.time() - t1, 1), "traced_peak_bytes": int(traced_peak),
                         "peak_rss_bytes_process": peak()}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
