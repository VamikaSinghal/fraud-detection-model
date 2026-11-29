"""Is the 300,000-row baseline's saved threshold affected by the tuner's miscosting (TST-03)? (sprint a12-testing;
synthetic PaySim-shaped data)

For every model in models/thresholds.json: the true false-negative and false-positive counts of the saved threshold
on the validation split, the cost the tuner reported, and the brute-force optimum over every threshold including
"flag nothing". Read-only: needs the baseline artifacts (models/*.joblib, data/processed/val.parquet).

    $PY scripts/sprint/a12-testing/threshold_on_baseline.py
"""

import json
import sys
from pathlib import Path

import joblib

from fraud_detection import config
from fraud_detection.evaluate import tune_threshold
from fraud_detection.train import load_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from threshold_on_weak_model import brute_force, counts  # noqa: E402

OUT = HERE.parents[2] / "experiments" / "results" / "a12-testing" / "threshold_on_baseline.json"


def main():
    X_val, y_val = load_split("val")
    y = y_val.to_numpy()
    saved = json.loads((config.MODELS_DIR / "thresholds.json").read_text())
    c_fn, c_fp = config.COST_FALSE_NEGATIVE, config.COST_FALSE_POSITIVE
    rows = []
    for name, s in saved.items():
        b = joblib.load(config.MODELS_DIR / f"{name}.joblib")
        p = b["model"].predict_proba(X_val.reindex(columns=b["columns"], fill_value=0))[:, 1]
        thr, reported = tune_threshold(y, p)
        at = counts(y, p, thr, c_fn, c_fp)
        row = {"model": name, "saved_threshold": s["threshold"], "saved_val_cost": s["val_cost"],
               "returned_threshold": thr, "reported_val_cost": reported, "val_at_returned": at,
               "val_brute_force": brute_force(y, p, c_fn, c_fp), "val_rows": int(len(y)), "val_frauds": int(y.sum()),
               "miscosted": bool(abs(reported - at["cost"]) > 1e-6),
               "matches_saved": bool(abs(thr - s["threshold"]) < 1e-9 and abs(reported - s["val_cost"]) < 1e-6)}
        rows.append(row)
        print(row)
    OUT.write_text(json.dumps({"data": "synthetic PaySim-shaped baseline (300,000 rows), validation split",
                               "cost": {"fn": c_fn, "fp": c_fp}, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
