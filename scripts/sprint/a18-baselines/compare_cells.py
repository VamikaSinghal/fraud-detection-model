"""Are the A18 cells reproducible? Compare two sets of cell JSONs field by field.

The first run of this study lost its score arrays to a machine restart, so every cell was run a second time. The
cells are meant to be deterministic (fixed data, split, model and bootstrap seeds); this script checks it: every
number of every cell in `--a` must equal the one in `--b`, timings aside.

    $PY scripts/sprint/a18-baselines/compare_cells.py --a runs/a18-baselines-scratch/cells_before_restart \
        --b experiments/results/a18-baselines/cells

Prints one line per cell and writes experiments/results/a18-baselines/rerun_check.json. SYNTHETIC data only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from common import OUT, write_json

TIMING_KEYS = {"fit_seconds", "runtime_s"}


def differences(a, b, path="", tol=0.0):
    """Paths at which two JSON values differ (timing fields skipped); numbers compared with absolute `tol`."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k in TIMING_KEYS:
                continue
            if k not in a or k not in b:
                out.append((f"{path}/{k}", "missing on one side", None))
                continue
            out += differences(a[k], b[k], f"{path}/{k}", tol)
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [(path, f"length {len(a)} vs {len(b)}", None)]
        out = []
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            out += differences(x, y, f"{path}[{i}]", tol)
        return out
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int | float) or not isinstance(b, int | float):
        return [] if a == b else [(path, f"{a!r} vs {b!r}", None)]
    if a == b or (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol:
        return []
    return [(path, f"{a!r} vs {b!r}", abs(a - b))]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", required=True, help="directory with the first run's cell JSONs")
    p.add_argument("--b", default=str(OUT / "cells"))
    p.add_argument("--tol", type=float, default=0.0, help="absolute tolerance for numbers (default: exact)")
    a = p.parse_args()
    report = {"a": a.a, "b": a.b, "tolerance": a.tol, "cells": {}}
    for fa in sorted(Path(a.a).glob("*.json")):
        fb = Path(a.b) / fa.name
        if not fb.exists():
            report["cells"][fa.stem] = {"status": "missing in b"}
            continue
        diffs = differences(json.loads(fa.read_text()), json.loads(fb.read_text()), tol=a.tol)
        numeric = [d for d in diffs if d[2] is not None]
        report["cells"][fa.stem] = {
            "status": "identical" if not diffs else "different", "fields_different": len(diffs),
            "largest_numeric_difference": max((d[2] for d in numeric), default=0.0),
            "examples": [f"{d[0]}: {d[1]}" for d in diffs[:8]]}
        print(f"{fa.stem:16s} {report['cells'][fa.stem]['status']:10s} {len(diffs)} fields differ"
              + (f"; largest numeric difference {report['cells'][fa.stem]['largest_numeric_difference']:.3g}"
                 if diffs else ""))
    report["identical_cells"] = sum(c["status"] == "identical" for c in report["cells"].values())
    report["compared_cells"] = len(report["cells"])
    path = write_json(OUT / "rerun_check.json", report)
    print(f"{report['identical_cells']} of {report['compared_cells']} cells identical; wrote {path}")


if __name__ == "__main__":
    main()
