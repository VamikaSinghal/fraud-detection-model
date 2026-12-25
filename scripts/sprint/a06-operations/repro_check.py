"""Do finished dynamic runs reproduce with the current code?

Runs are deterministic given the configuration and the seed, and `dynamic_labels.py --resume` relies on that: rows
written by an earlier session (or by an earlier version of the simulator) are kept. This script compares reruns
with the stored rows, window by window, on every outcome column both files have, and writes
experiments/results/a06-operations/summary/repro_check.csv.

Usage (the reruns go to a scratch folder, never over the stored files):
  $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d2 --seeds 0 --only deployed_risk_no_retrain \
      threshold_oracle --out /tmp/a06_repro
  $PY scripts/sprint/a06-operations/dynamic_labels.py --parts d1 --seeds 1 --only no_retrain bank_delay30_matured \
      --out /tmp/a06_repro
  $PY scripts/sprint/a06-operations/repro_check.py --rerun-dir /tmp/a06_repro
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import config

RES = config.ROOT / "experiments" / "results" / "a06-operations"
META = ("part", "config", "seed", "policy", "capacity", "regime", "delay", "train_on", "retrain_every", "runtime_s",
        "accuracy", "maturity", "window_start")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rerun-dir", required=True)
    a = p.parse_args()
    rows = []
    for f in sorted(Path(a.rerun_dir).glob("d*_runs.csv")):
        new, old = pd.read_csv(f), pd.read_csv(RES / "dynamic" / f.name)
        cols = [c for c in new.columns if c in old.columns and c not in META]
        for (cfg, seed), x in new.groupby(["config", "seed"]):
            y = old[(old.config == cfg) & (old.seed == seed)].sort_values("window_start")
            x = x.sort_values("window_start")
            shared = [c for c in cols if y[c].notna().all() and x[c].notna().all()]
            same = len(x) == len(y) and bool(np.array_equal(x[shared].to_numpy(float), y[shared].to_numpy(float)))
            rows.append({"part": f.name.split("_")[0], "config": cfg, "seed": int(seed), "windows": len(x),
                         "columns_compared": len(shared), "identical": same})
    out = pd.DataFrame(rows)
    (RES / "summary").mkdir(parents=True, exist_ok=True)
    out.to_csv(RES / "summary" / "repro_check.csv", index=False)
    print(out.to_string(index=False))
    if not out.identical.all():
        raise SystemExit("a rerun differs from the stored rows")


if __name__ == "__main__":
    main()
