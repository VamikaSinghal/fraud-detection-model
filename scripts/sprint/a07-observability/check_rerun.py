"""Check that worlds regenerated from the committed code reproduce the saved window tables (A07).

    $PY scripts/sprint/a07-observability/run_worlds.py --role calib --seeds 5001 --out-dir <tmp>
    $PY scripts/sprint/a07-observability/run_worlds.py --role verify --seeds 7001 --out-dir <tmp>
    $PY scripts/sprint/a07-observability/run_worlds.py --role scen --seeds 6002 --out-dir <tmp>
    $PY scripts/sprint/a07-observability/run_worlds.py --role scen --extra --seeds 6002 --out-dir <tmp>
    $PY scripts/sprint/a07-observability/check_rerun.py <tmp>

Every file in <tmp> must equal the saved file of the same name (numbers to 1e-12 relative); writes the verdict to
experiments/results/a07-observability/rerun_check.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs  # noqa: E402


def main():
    tmp = Path(sys.argv[1])
    saved = obs.RESULTS / "worlds"
    out = {}
    for f in sorted(tmp.glob("*.parquet")):
        a, b = pd.read_parquet(f), pd.read_parquet(saved / f.name)
        num = a.select_dtypes("number").columns
        same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
        diff = float(np.nanmax(np.abs(a[num].to_numpy(float) - b[num].to_numpy(float)) /
                              np.maximum(1.0, np.abs(b[num].to_numpy(float))))) if same_shape else float("inf")
        other = [c for c in a.columns if c not in num]
        out[f.name] = {"rows": len(a), "same_shape": same_shape, "max_rel_diff": diff,
                       "text_columns_equal": bool(same_shape and a[other].equals(b[other]))}
    ok = all(v["same_shape"] and v["max_rel_diff"] <= 1e-12 and v["text_columns_equal"] for v in out.values())
    res = {"files": out, "all_reproduced": ok}
    (obs.RESULTS / "rerun_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
