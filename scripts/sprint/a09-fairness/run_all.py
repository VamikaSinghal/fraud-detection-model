"""Run the whole fairness deep audit in order (sprint a09-fairness). Synthetic PaySim-shaped data only.

Each step is its own Python process (each well under 10 minutes and 1.5 GB), run one after the other; started through
the sprint wrapper, the children reuse its compute slot. Steps whose outputs exist are skipped unless --force.

    $PY scripts/sprint/a09-fairness/run_all.py [--from STEP] [--force]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

WRAPPER = os.environ.get("SPRINT_PY", "/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py")
POOL_A, POOL_B = common.POOL_SEEDS[:4], common.POOL_SEEDS[4:]
STEPS = [
    ("models", ["build_models.py"], [common.CACHE / "models" / f"model_{s}.joblib" for s in common.TRAIN_SEEDS]),
    ("score_pool_a", ["score_fresh.py", "--shipped", "--seeds", *map(str, POOL_A)],
     [common.CACHE / f"fresh_{s}.parquet" for s in POOL_A] + [common.CACHE / "shipped_test.parquet"]),
    ("score_pool_b", ["score_fresh.py", "--seeds", *map(str, POOL_B)],
     [common.CACHE / f"fresh_{s}.parquet" for s in POOL_B]),
    ("score_valdraws", ["score_fresh.py", "--light", "--seeds", *map(str, common.VALDRAW_SEEDS)],
     [common.CACHE / f"fresh_{s}.parquet" for s in common.VALDRAW_SEEDS]),
    ("segments", ["analysis_segments.py"], [common.RESULTS / "segments" / "chunk_rules.csv"]),
    ("policies", ["analysis_policies.py"], [common.RESULTS / "policies" / "type_flip.csv"]),
    ("shipped", ["shipped_fixed_outputs.py"], [common.RESULTS / "shipped" / "fixed_module_outputs.json"]),
    ("summary", ["record_results.py", "--summary-only"], [common.RESULTS / "summary.json"]),
]
ANALYSES = ("segments", "policies", "shipped", "summary")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default=STEPS[0][0], choices=[s[0] for s in STEPS])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    names = [s[0] for s in STEPS]
    t0 = time.time()
    worst = 0
    for name, args, outputs in STEPS[names.index(a.start):]:
        if not a.force and all(p.exists() for p in outputs):
            print(f"[run_all] {name}: outputs exist, skipped", flush=True)
            continue
        t = time.time()
        rc = subprocess.run([WRAPPER, str(HERE / args[0]), *args[1:]], cwd=common.config.ROOT).returncode
        print(f"[run_all] {name}: exit {rc}, {time.time() - t:.0f}s (total {time.time() - t0:.0f}s)", flush=True)
        worst = worst or rc
        if rc != 0 and name not in ANALYSES:  # the analyses do not depend on each other; everything else is a chain
            sys.exit(rc)
    sys.exit(worst)


if __name__ == "__main__":
    main()
