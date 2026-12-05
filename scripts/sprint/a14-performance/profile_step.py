"""Run one pipeline step (`python -m fraud_detection.<module> [args]`) under cProfile and summarise where it went.

    $PY scripts/sprint/a14-performance/profile_step.py poison
    $PY scripts/sprint/a14-performance/profile_step.py adversarial --harden
    $PY scripts/sprint/a14-performance/profile_step.py tune --no-profile     # wall time and peak memory only
    $PY scripts/sprint/a14-performance/profile_step.py tune --no-profile --shim --tag tune_shim
                                # the same step with the vectorised bin thresholds of binning_patch.py installed

Writes experiments/results/a14-performance/steps/<module>.json with:
  wall_s, cpu_s (user + system, children included), peak_rss_mb (this process), import_s (time to import the module),
  the cumulative time of every scikit-learn / xgboost `fit`, `predict_proba`, `predict` and of every function in
  src/fraud_detection that takes at least 1% of the run, and the 15 functions with the most own time.

cProfile only sees the main thread: time a step spends waiting for joblib threads or worker processes shows up as
lock/`acquire` or `select` own time in the main thread, which is how it is reported here. Profiling adds overhead to
Python-level loops (not to compiled model fitting), so `wall_s` under the profiler is an upper bound; `--no-profile`
gives the plain number. The step's own outputs (models/*.json, reports/*.md) are written as usual: restore tracked
reports with `git checkout -- reports README.md ...` before committing.
"""

import argparse
import contextlib
import cProfile
import importlib
import json
import platform
import pstats
import resource
import sys
import time
from pathlib import Path

OUT = Path(__file__).resolve().parents[3] / "experiments" / "results" / "a14-performance" / "steps"
LIB_METHODS = {"fit", "predict_proba", "predict", "score_samples", "fit_transform", "shap_values", "savefig",
               "read_parquet", "to_parquet", "load", "dump", "read_csv", "to_csv"}


def _short(path: str) -> str:
    for marker in ("site-packages/", "src/"):
        if marker in path:
            return path.split(marker, 1)[1]
    return path


def summarise(profile: cProfile.Profile, total: float) -> dict:
    stats = pstats.Stats(profile).stats  # (file, line, name) -> (cc, nc, tottime, cumtime, callers)
    own, lib, project = [], [], []
    for (file, line, name), (_cc, nc, tt, ct, _callers) in stats.items():
        row = {"function": f"{_short(file)}:{line}({name})", "calls": int(nc), "own_s": round(tt, 3),
               "cum_s": round(ct, 3), "share_of_wall": round(ct / total, 4) if total else None}
        own.append(row)
        if "fraud_detection/" in file and ct >= 0.01 * total:
            project.append(row)
        elif name in LIB_METHODS and ("site-packages/" in file) and ct >= 0.01 * total:
            lib.append(row)
    return {"project_functions": sorted(project, key=lambda r: -r["cum_s"]),
            "library_calls": sorted(lib, key=lambda r: -r["cum_s"])[:25],
            "top_own_time": sorted(own, key=lambda r: -r["own_s"])[:15],
            "function_calls": int(sum(v[1] for v in stats.values()))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("module")
    p.add_argument("--no-profile", action="store_true")
    p.add_argument("--tag", default=None, help="output name (default: the module name)")
    p.add_argument("--shim", action="store_true", help="install binning_patch (vectorised weighted bin thresholds)")
    a, rest = p.parse_known_args()

    t0 = time.perf_counter()
    mod = importlib.import_module(f"fraud_detection.{a.module}")
    import_s = time.perf_counter() - t0
    sys.argv = [f"fraud_detection.{a.module}", *rest]
    profile = None if a.no_profile else cProfile.Profile()
    r0 = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    t0 = time.perf_counter()
    code = 0
    shim = contextlib.nullcontext()
    if a.shim:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import binning_patch

        shim = binning_patch.installed()
    try:
        with shim:
            if profile is None:
                mod.main()
            else:
                profile.runcall(mod.main)
    except SystemExit as e:  # some steps end with SystemExit(code)
        code = int(e.code or 0) if not isinstance(e.code, str) else 1
    wall = time.perf_counter() - t0
    r1 = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = sum((b.ru_utime + b.ru_stime) - (x.ru_utime + x.ru_stime) for x, b in zip(r0, r1, strict=True))
    rss_div = 1024 * 1024 if platform.system() == "Darwin" else 1024  # ru_maxrss: bytes on macOS, KiB on Linux
    out = {"module": a.module, "args": rest, "exit_code": code, "profiled": profile is not None, "shim": a.shim,
           "wall_s": round(wall, 2), "cpu_s": round(cpu, 2), "import_s": round(import_s, 2),
           "peak_rss_mb": round(r1[0].ru_maxrss / rss_div, 1)}
    if profile is not None:
        out.update(summarise(profile, wall))
    OUT.mkdir(parents=True, exist_ok=True)
    name = a.tag or a.module
    (OUT / f"{name}.json").write_text(json.dumps(out, indent=1))
    print(f"[profile_step] {name}: wall {wall:.1f}s cpu {cpu:.1f}s peak {out['peak_rss_mb']:.0f} MB "
          f"import {import_s:.1f}s exit {code}")
    if profile is not None:
        for r in out["project_functions"][:12]:
            print(f"    {r['cum_s']:8.2f}s {r['share_of_wall']:6.1%}  x{r['calls']:<6} {r['function']}")
        print("  library:")
        for r in out["library_calls"][:8]:
            print(f"    {r['cum_s']:8.2f}s {r['share_of_wall']:6.1%}  x{r['calls']:<6} {r['function']}")


if __name__ == "__main__":
    main()
