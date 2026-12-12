"""Run the measurement scripts one after another as child processes of a single wrapper invocation.

    $PY scripts/sprint/a14-performance/run_queue.py <scratch dir> [name ...]

The sprint's Python wrapper hands out two compute slots for about twenty agents, and every invocation queues for
one (up to ten minutes here). Children started from a process that already holds a slot do not queue again, so this
driver holds one slot and runs the jobs strictly in sequence: still one working Python process at a time. Each job's
output goes to experiments/results/a14-performance/logs/<name>.log.

Jobs (all write under experiments/results/a14-performance/):
  bench        fraud-bench with the OMP_NUM_THREADS sweep and the batch-side hot paths -> bench.json
  bench_concurrency  fraud-bench --concurrency 1 2 4 8 with OMP_NUM_THREADS=1 -> bench_omp1_concurrency.json
  extras       extras.py: history at scale, cold start, GET /monitor, bundle anatomy, per-tree dispatch
  features     compare_fast_paths.py --sections features
  fast_paths   compare_fast_paths.py (everything)
  binning      compare_binning.py --reps 3
  shim         shim_pipeline.py: whole pipeline steps with and without the vectorised bin thresholds
  record       record_results.py: register the headline results with fraud_detection.tracking
  mytests / suite   pytest on this agent's test file and the API tests / on everything
"""

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RES = ROOT / "experiments" / "results" / "a14-performance"


def jobs(scratch: str) -> dict:
    py = sys.executable
    return {
        "bench": [py, "-m", "fraud_detection.bench", "--repeats", "60", "--threads", "1", "2", "8", "--offline",
                  "--json", str(RES / "bench.json"), "--no-report"],
        # concurrency only with one OpenMP thread per request: 8 clients x 8 OpenMP threads put 64 runnable threads
        # on this shared 8-core machine (load average 38 in the first run, bench_all_cores_inprocess_limit.json)
        "bench_concurrency": [py, "-m", "fraud_detection.bench", "--repeats", "30", "--concurrency", "1", "2", "4",
                              "8", "--no-stages", "--json", str(RES / "bench_omp1_concurrency.json"), "--no-report"],
        "extras": [py, str(HERE / "extras.py")],
        "history": [py, str(HERE / "extras.py"), "history_scale_prototype", "feature_memory"],
        "thread_scope": [py, str(HERE / "extras.py"), "thread_limit_scope"],
        "features": [py, str(HERE / "compare_fast_paths.py"), "--sections", "features"],
        "fast_paths": [py, str(HERE / "compare_fast_paths.py")],
        "binning": [py, str(HERE / "compare_binning.py"), "--reps", "3"],
        # the same comparison with eight OpenMP threads (the bin mapper spreads the features over them)
        "binning8": [py, str(HERE / "compare_binning.py"), "--reps", "2", "--out",
                     str(RES / "binning_8_threads.json")],
        "shim": [py, str(HERE / "shim_pipeline.py"), scratch],
        "shim_uncertainty": [py, str(HERE / "shim_pipeline.py"), scratch, "--paired", "uncertainty", "--shim-only"],
        "record": [py, str(HERE / "record_results.py")],
        "record_extra": [py, str(HERE / "record_results.py"), "--extra"],
        "mytests": [py, "-m", "pytest", "-q", "tests/test_sprint_perf.py", "tests/test_api.py"],
        "suite": [py, "-m", "pytest", "-q"],
    }


def main():
    scratch = sys.argv[1]
    table = jobs(scratch)
    names = sys.argv[2:] or ["bench", "bench_concurrency", "extras", "features", "shim"]
    (RES / "logs").mkdir(parents=True, exist_ok=True)
    for name in names:
        t0 = time.perf_counter()
        with (RES / "logs" / f"{name}.log").open("w") as log:
            env = None
            if name == "bench_concurrency":
                env = {**os.environ, "OMP_NUM_THREADS": "1"}
            elif name == "binning8":
                env = {**os.environ, "OMP_NUM_THREADS": "8", "LOKY_MAX_CPU_COUNT": "8"}
            r = subprocess.run(table[name], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False, env=env)
        print(f"{name}: exit {r.returncode} in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
