"""Run the calibration study's experiments one after another, each in its own process (sprint a19-calibration).

    $PY scripts/sprint/a19-calibration/run_all.py              # everything, about 35 minutes
    $PY scripts/sprint/a19-calibration/run_all.py e5 e6        # a subset, by prefix

One experiment runs at a time; each stays under about 1.5 GB. Logs go to the directory given by --logs (default: a
temporary directory), results to experiments/results/a19-calibration/. Synthetic PaySim-shaped data only.
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ORDER = ("e1_methods", "e2_small_sets", "e3_prevalence", "e4_adversarial", "e5_temporal", "e6_segments",
         "e7_retrained", "e8_threshold")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("which", nargs="*", help="prefixes of experiments to run (default: all)")
    ap.add_argument("--logs", default=None)
    a = ap.parse_args()
    logs = Path(a.logs) if a.logs else Path(tempfile.mkdtemp(prefix="a19-calibration-"))
    logs.mkdir(parents=True, exist_ok=True)
    todo = [n for n in ORDER if not a.which or any(n.startswith(w) for w in a.which)]
    failed = []
    for name in todo:
        t0 = time.time()
        with open(logs / f"{name}.log", "w") as fh:
            rc = subprocess.run([sys.executable, str(HERE / f"{name}.py")], stdout=fh,
                                stderr=subprocess.STDOUT).returncode
        print(f"{name}: exit {rc}, {time.time() - t0:.0f}s, log {logs / (name + '.log')}", flush=True)
        if rc:
            failed.append(name)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
