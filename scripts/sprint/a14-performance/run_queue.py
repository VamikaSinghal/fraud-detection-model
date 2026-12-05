"""Run the measurement scripts one after another as child processes of a single wrapper invocation.

    $PY scripts/sprint/a14-performance/run_queue.py <scratch dir> [name ...]

The sprint's Python wrapper hands out two compute slots for about twenty agents, and every invocation queues for
one (up to ten minutes here). Children started from a process that already holds a slot do not queue again, so this
driver holds one slot and runs the jobs strictly in sequence: still one working Python process at a time. Each job's
output goes to experiments/results/a14-performance/logs/<name>.log.

Jobs (all write under experiments/results/a14-performance/):
  bench        fraud-bench with the OMP_NUM_THREADS sweep, concurrency and the batch-side hot paths -> bench.json
  extras       extras.py: history at scale, cold start, GET /monitor, bundle anatomy, per-tree dispatch
  features     compare_fast_paths.py --sections features
  fast_paths   compare_fast_paths.py (everything)
  binning      compare_binning.py --reps 3
  shim         shim_pipeline.py: whole pipeline steps with and without the vectorised bin thresholds
"""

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
        "bench": [py, "-m", "fraud_detection.bench", "--repeats", "60", "--threads", "1", "2", "8", "--concurrency",
                  "1", "4", "8", "--offline", "--json", str(RES / "bench.json"), "--no-report"],
        "extras": [py, str(HERE / "extras.py")],
        "features": [py, str(HERE / "compare_fast_paths.py"), "--sections", "features"],
        "fast_paths": [py, str(HERE / "compare_fast_paths.py")],
        "binning": [py, str(HERE / "compare_binning.py"), "--reps", "3"],
        "shim": [py, str(HERE / "shim_pipeline.py"), scratch],
    }


def main():
    scratch = sys.argv[1]
    table = jobs(scratch)
    names = sys.argv[2:] or ["bench", "extras", "features", "shim"]
    (RES / "logs").mkdir(parents=True, exist_ok=True)
    for name in names:
        t0 = time.perf_counter()
        with (RES / "logs" / f"{name}.log").open("w") as log:
            r = subprocess.run(table[name], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
        print(f"{name}: exit {r.returncode} in {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
