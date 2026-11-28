"""Run every training part the ablation needs, one process at a time, skipping parts already cached.

    $PY scripts/sprint/a05-defenses/run_all.py [--plan core|all] [--dry-run]

Each part is a separate process (train_components.py) so no process holds more than one or two model fits. The
order puts the cheapest, most decision-relevant parts first. A log of every part (exit code, seconds) is appended to
experiments/results/a05-defenses/cache/run_all.log.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / "experiments" / "results" / "a05-defenses" / "cache"

CORE = (
    [(42, p) for p in ("base", "ensemble", "ood", "hardened", "gate")]
    + [(s, p) for s in (0, 1) for p in ("base", "ood", "hardened", "gate")]
    + [(42, p) for p in ("loao_small", "loao_family")]
    + [(s, "ensemble") for s in (0, 1)]
    + [(s, p) for s in (0, 1) for p in ("loao_small", "loao_family")]
    + [(42, p) for p in ("poison", "sanitised_poison", "sanitised_clean")]
    + [(s, p) for s in (2, 3) for p in ("base", "ood")]
    + [(s, p) for s in (42, 0, 1) for p in ("temporal_base", "temporal_ood", "temporal_hardened")]
    + [(s, p) for s in (2, 3) for p in ("hardened", "gate")]
)
EXTRA = [(s, p) for s in (0, 1) for p in ("poison", "sanitised_poison", "sanitised_clean")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", choices=["core", "all"], default="core")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    plan = CORE + (EXTRA if a.plan == "all" else [])
    CACHE.mkdir(parents=True, exist_ok=True)
    log = CACHE / "run_all.log"
    for seed, part in plan:
        if (CACHE / f"s{seed}_{part}.npz").exists():
            continue
        if a.dry_run:
            print("would run", seed, part)
            continue
        t0 = time.time()
        r = subprocess.run([sys.executable, str(HERE / "train_components.py"), "--seed", str(seed), "--part", part])
        line = f"{time.strftime('%H:%M:%S')}\tseed={seed}\tpart={part}\texit={r.returncode}\t{time.time() - t0:.0f}s"
        print(line, flush=True)
        with log.open("a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
