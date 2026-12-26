"""Do the data-dependent strict expected failures pin the issue, or the tests' particular workspace? (sprint
a12-testing; synthetic data)

Several pins in tests/test_audit_regressions.py evaluate their "the issue is still open" condition on the session
workspace (6,000 synthetic rows, seed 1, 18 test frauds). Under one hand mutant (M14, an unstratified split) the AUD-09
pin passed, which strict mode reports as "the issue is fixed" although nothing was fixed. This script rebuilds the
workspace the way conftest.py does for several generator seeds and evaluates, for each, the conditions the AUD-08 and
AUD-09 pins assert, to see how often a pin would flip on data alone.

    $PY scripts/sprint/a12-testing/pin_stability.py --seeds 0 1 2 3 4 5
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection import calibration, config, data, evaluate, ood, synth, train
from fraud_detection.predict import score

OUT = Path(__file__).resolve().parents[3] / "experiments" / "results" / "a12-testing" / "pin_stability.json"


def build(tmp: Path, seed: int):
    for attr in ("RAW_DIR", "PROCESSED_DIR", "MODELS_DIR", "FIGURES_DIR"):
        setattr(config, attr, tmp / attr.lower())
    config.RESULTS_PATH, config.ROOT = tmp / "results.md", tmp
    calibration.CALIBRATION_PATH = tmp / "reports" / "calibration.md"
    ood.OOD_PATH = tmp / "reports" / "ood.md"
    raw = tmp / "raw.csv"
    synth.generate(rows=6000, fraud_rate=0.02, seed=seed).to_csv(raw, index=False)
    evaluate.feature_importance = lambda bundle, X, y, **k: pd.DataFrame(  # not used by any rule; saves time
        {"native": 0.0, "permutation": 0.0}, index=bundle["columns"])
    for argv, main in ((["data", "--input", str(raw)], data.main),
                       (["train", "--models", "logistic_regression", "hist_gradient_boosting"], train.main),
                       (["evaluate"], evaluate.main), (["calibrate"], calibration.main),
                       (["ood", "--trees", "50"], ood.main)):  # the bundle state test_aud09 sees in file order
        sys.argv = argv
        main()


def conditions() -> dict:
    """The quantities the AUD-08 and AUD-09 pins assert on (tests/test_audit_regressions.py)."""
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    tr = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
    te = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    y = te[config.TARGET].to_numpy()
    s = score(te.drop(columns=[config.TARGET]), b)
    reported = json.loads((config.MODELS_DIR / "test_metrics.json").read_text())[b["name"]]["recall"]
    auto_block = float((s["decision"].to_numpy() == "fraud")[y == 1].mean())
    raw = float((s["fraud_probability"].to_numpy() >= b["threshold"])[y == 1].mean())
    seen = set(tr.loc[tr[config.TARGET] == 1, "nameDest"])
    shared = int(te.loc[te[config.TARGET] == 1, "nameDest"].isin(seen).sum())
    return {"best": b["name"], "test_frauds": int(y.sum()), "reported_recall": reported,
            "raw_rule_recall": raw, "auto_block_recall": auto_block,
            "aud09_pin_flips": bool(abs(raw - reported) < 1e-3 and abs(auto_block - reported) < 0.05),
            "test_frauds_to_seen_destinations": shared, "aud08_pin_flips": shared == 0,
            "review_band": b["review_band"]}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5])
    a = p.parse_args()
    rows = []
    for seed in a.seeds:
        with tempfile.TemporaryDirectory() as d:
            build(Path(d), seed)
            rows.append({"generator_seed": seed, **conditions()})
        print(rows[-1], flush=True)
    out = {"note": "conftest.py uses generator seed 1", "rows": rows,
           "aud09_flip_rate": float(np.mean([r["aud09_pin_flips"] for r in rows])),
           "aud08_flip_rate": float(np.mean([r["aud08_pin_flips"] for r in rows]))}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))


if __name__ == "__main__":
    main()
