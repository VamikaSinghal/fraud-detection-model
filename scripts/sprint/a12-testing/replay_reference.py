"""What test_replay_detects_population_shift measures when a real monitor reference exists (sprint a12-testing,
TST-07; synthetic data).

`monitor.REFERENCE_PATH` is bound to the repository's models/ when `monitor` is imported, and `replay.main` uses that
file if it exists. In a checkout where `make monitor` has run (the main checkout has one), the replay test therefore
compares the test suite's 6,000-row model with the reference of the 300,000-row model. This script builds the same
workspace the suite builds (conftest.py) in a temporary directory and replays the population shift twice: with the
reference built from the workspace's own validation split (what happens in a clean checkout), and with a real
reference file (read-only), then compares the monitor verdicts on the days before the shift.

    $PY scripts/sprint/a12-testing/replay_reference.py [--reference /path/to/monitor_reference.json]
"""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from fraud_detection import config, data, evaluate, monitor, replay, synth, train
from fraud_detection.train import load_split

OUT = Path(__file__).resolve().parents[3] / "experiments" / "results" / "a12-testing" / "replay_reference.json"
MAIN_CHECKOUT_REFERENCE = Path("/Users/vamikasinghal/new_project/models/monitor_reference.json")


def workspace(tmp: Path) -> Path:
    """The suite's session workspace, built the way tests/conftest.py builds it."""
    for attr in ("RAW_DIR", "PROCESSED_DIR", "MODELS_DIR", "FIGURES_DIR"):
        setattr(config, attr, tmp / attr.lower())
    config.RESULTS_PATH, config.ROOT = tmp / "results.md", tmp
    raw = tmp / "raw.csv"
    synth.generate(rows=6000, fraud_rate=0.02, seed=1).to_csv(raw, index=False)
    for argv, main in ((["data", "--input", str(raw)], data.main),
                       (["train", "--models", "logistic_regression", "hist_gradient_boosting"], train.main),
                       (["evaluate"], evaluate.main)):
        sys.argv = argv
        main()
    return tmp


def summary(days: pd.DataFrame, lags: dict) -> dict:
    pre = days[~days.shifted]
    return {"pre_shift_days": int(len(pre)), "pre_shift_alert_days": int((pre.verdict == "alert").sum()),
            "pre_shift_warn_days": int((pre.verdict == "warn").sum()),
            # why the days before the shift alert: which of the monitor's three alert conditions hold on them
            "pre_shift_rows_per_day": [int(pre.n.min()), float(pre.n.median()), int(pre.n.max())],
            "pre_shift_days_feature_psi_over_alert": int((pre.max_feature_psi > monitor.PSI_ALERT).sum()),
            "pre_shift_days_score_psi_over_alert": int((pre.score_psi > monitor.PSI_ALERT).sum()),
            "pre_shift_days_alert_rate_z_over_alert": int((pre.alert_z.abs() > monitor.Z_ALERT).sum()),
            "pre_shift_max_feature_psi_range": [float(pre.max_feature_psi.min()), float(pre.max_feature_psi.max())],
            "shifted_days_alerting": float((days[days.shifted].verdict == "alert").mean()),
            "monitor_alert_lag": lags.get("monitor alert"), "monitor_warn_lag": lags.get("monitor warn")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference", default=str(MAIN_CHECKOUT_REFERENCE))
    a = p.parse_args()
    real_path = Path(a.reference)
    if not real_path.exists():
        raise SystemExit(f"no reference at {real_path}")
    real_bytes = real_path.read_bytes()
    real = json.loads(real_bytes)
    with tempfile.TemporaryDirectory() as d:
        ws = workspace(Path(d))
        bundle = joblib.load(ws / "models_dir" / "best.joblib")
        X_val, _ = load_split("val")
        own = monitor.build_reference(bundle, X_val.reindex(columns=bundle["columns"], fill_value=0).astype(float))
        test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
        days = sorted((test["step"] // 24).unique())
        shift_day = int(days[len(days) // 2])
        res = {}
        for name, ref in (("own_validation_reference", own), ("real_reference_file", real)):
            df = replay.replay(bundle, test, ref, "population", shift_day)
            res[name] = summary(df, replay.detection(df, shift_day, 2))
        res["workspace_model"] = {"name": bundle["name"], "threshold": bundle["threshold"],
                                  "reference_alert_rate": own["alert_rate"], "reference_rows": own["n"]}
    res["real_reference"] = {"path": str(real_path), "sha256": hashlib.sha256(real_bytes).hexdigest(),
                             "rows": real["n"], "threshold": real["threshold"], "alert_rate": real["alert_rate"],
                             "features": len(real["features"])}
    res["shift_day"] = shift_day
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
