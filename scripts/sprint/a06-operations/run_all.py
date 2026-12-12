"""Run every a06-operations experiment in one process (the sprint wrapper allows few concurrent processes).

  1. a small dynamic smoke run (fails fast before the long runs)
  2. static_policies.py (deployed model on fresh months; about 10 minutes)
  3. dynamic_labels.py d1 to d6 (retraining on delayed, selective labels; adaptive fraudsters; the capacity x
     accuracy x delay cube; about two hours in all, 20-45 seconds a run)

The dynamic parts keep finished (configuration, seed) runs (--resume), so an interrupted run_all can be restarted.
Usage: $PY scripts/sprint/a06-operations/run_all.py [--skip static d1 d2 d3 d4 d5 d6]
"""

import argparse
import runpy
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent


def call(script: str, *args: str) -> None:
    t0 = time.time()
    old = sys.argv
    sys.argv = [script, *args]
    try:
        runpy.run_path(str(HERE / script), run_name="__main__")
    finally:
        sys.argv = old
    print(f"== {script} {' '.join(args)}: {time.time() - t0:.0f}s", flush=True)


def smoke() -> None:
    from fraud_detection import ops_sim as ops

    t0 = time.time()
    sc = ops.Scenario(days=100, warmup=40, rows_per_day=1000, seed=99, novel_start=60)
    res = ops.run_dynamic(sc, ops.Operation(capacity_share=0.01), ops.LabelProcess(regime="realistic"))
    assert (res.rows.state >= 0).all() and len(res.retrains) >= 4
    res = ops.run_dynamic(replace(sc, adaptive=True, novel_start=None), ops.Operation(policy="expected_loss"),
                          ops.LabelProcess(regime="realistic"))
    assert len(res.mix) >= 4
    print(f"== smoke: {time.time() - t0:.0f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--skip", nargs="*", default=[], choices=["smoke", "static", "d1", "d2", "d3", "d4", "d5", "d6"])
    a = p.parse_args()
    if "smoke" not in a.skip:
        smoke()
    if "static" not in a.skip:
        call("static_policies.py", "--months", "7")
    for part in (x for x in ("d1", "d3", "d2", "d5", "d4", "d6") if x not in a.skip):
        call("dynamic_labels.py", "--parts", part, "--seeds", "0", "1", "2", "--resume")


if __name__ == "__main__":
    main()
