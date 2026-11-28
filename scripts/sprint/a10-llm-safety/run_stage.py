"""Run every A10 experiment for one stage in a single process (one compute slot on the shared machine).

Usage, from the worktree root at a clean commit:
    $PY scripts/sprint/a10-llm-safety/run_stage.py --tag stage2_after_fixes [--record]
Order: the corpus red team (run_red_team.py), the pipeline measurements (population.py), the tolerance what-if
(tolerance_tradeoff.py) and, with --record, the provenance records (record_results.py). Data: synthetic
PaySim-shaped (fraud_detection.synth). No language model is called.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import population  # noqa: E402
import record_results  # noqa: E402
import run_red_team  # noqa: E402
import tables  # noqa: E402
import tolerance_tradeoff  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    s = run_red_team.run(a.tag, a.boot)
    for name, g in s["gates"].items():
        det, fr = g["overall_detection"], g["overall_false_rejection"]
        print(f"{name}: detection {det['rate']:.3f} {det['cluster_ci']}, false rejection {fr['rate']:.3f} "
              f"{fr['cluster_ci']}")
    pop = population.run(a.tag)
    print("population runtime", pop["runtime_s"], "s")
    tol = tolerance_tradeoff.run(a.tag)
    print(json.dumps(tol["overall"]))
    print(tables.run(a.tag, a.boot))
    if a.record:
        for path in record_results.run(a.tag):
            print("recorded", path)


if __name__ == "__main__":
    main()
