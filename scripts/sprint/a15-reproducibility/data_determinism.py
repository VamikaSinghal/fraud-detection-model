"""Is the synthetic generator a deterministic function of its seed, whatever the process environment?

    $PY scripts/sprint/a15-reproducibility/data_determinism.py [--rows 300000] [--seeds 42 0 1 2 123]
        [--out experiments/results/a15-reproducibility/data_determinism.json]

For each seed the CSV text `synth.generate(rows, 0.0013, seed=seed).to_csv(index=False)` is produced in two fresh
processes that differ in everything the wrapper normally fixes (PYTHONHASHSEED 0 against 123, OMP and BLAS threads 2
against 8) and the SHA-256 of the two texts is compared. The default seed's hash is also compared with the hash of
the file the committed numbers were computed on (recorded in experiments/baseline/2026-11-28-4e2fb2f/snapshot.json)
and with `data/raw/synthetic.csv` in this worktree when it exists. One process at a time.

What this cannot show: that another operating system, CPU or numpy/pandas version gives the same bytes. The
generator draws lognormal values (libm `exp`) and rounds to two decimals, so a last-bit difference would have to
land on a rounding boundary to matter, but that was not tested on a second platform.
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import config

COMMITTED_SHA = "ccd154d720c0020e31ea15027f707cb1a696ae60da4a7d6f1c07cc709c98636d"  # 300,000 rows, seed 42
SNIPPET = ("import hashlib, sys; from fraud_detection import synth; "
           "df = synth.generate(int(sys.argv[1]), 0.0013, seed=int(sys.argv[2])); "
           "print(hashlib.sha256(df.to_csv(index=False).encode()).hexdigest(), int(df['isFraud'].sum()))")


def run(rows: int, seed: int, hashseed: str, threads: str) -> tuple[str, int]:
    env = dict(os.environ, PYTHONHASHSEED=hashseed, OMP_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads,
               MKL_NUM_THREADS=threads)
    out = subprocess.run([sys.executable, "-c", SNIPPET, str(rows), str(seed)], env=env, capture_output=True,
                         text=True, check=True).stdout.split()
    return out[0], int(out[1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=300_000)
    p.add_argument("--seeds", nargs="+", type=int, default=[config.SEED, 0, 1, 2, 123])
    p.add_argument("--out", default="experiments/results/a15-reproducibility/data_determinism.json")
    a = p.parse_args()
    rows = []
    for seed in a.seeds:
        (sha_a, frauds), (sha_b, _) = run(a.rows, seed, "0", "2"), run(a.rows, seed, "123", "8")
        rows.append({"seed": seed, "sha256_hashseed0_threads2": sha_a, "sha256_hashseed123_threads8": sha_b,
                     "identical": sha_a == sha_b, "frauds": frauds})
        print(rows[-1], flush=True)
    res = {"rows": a.rows, "seeds": rows, "all_identical_across_environments": all(r["identical"] for r in rows),
           "distinct_files_across_seeds": len({r["sha256_hashseed0_threads2"] for r in rows}),
           "environment": {"python": platform.python_version(), "platform": platform.platform(),
                           "numpy": np.__version__, "pandas": pd.__version__}}
    default = next((r for r in rows if r["seed"] == config.SEED), None)
    if default and a.rows == 300_000:
        res["default_seed_matches_committed_sha"] = default["sha256_hashseed0_threads2"] == COMMITTED_SHA
        on_disk = config.RAW_DIR / "synthetic.csv"
        if on_disk.exists():
            res["default_seed_matches_file_on_disk"] = (
                hashlib.sha256(on_disk.read_bytes()).hexdigest() == default["sha256_hashseed0_threads2"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "seeds"}, indent=1))


if __name__ == "__main__":
    main()
