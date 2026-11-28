"""Small, reproducible probes behind docs/architecture_review.md. Each prints one JSON object.

    $PY scripts/sprint/a11-architecture/probes.py input_paths   # train.load_split vs features.matrix on the test split
    $PY scripts/sprint/a11-architecture/probes.py serving       # what `import fraud_detection.api` and one score() load
    $PY scripts/sprint/a11-architecture/probes.py provenance    # what config.data_source() says when RAW_CSV exists
    $PY scripts/sprint/a11-architecture/probes.py scorecard_nan # scorecard.rank on a model that caught no fraud
    $PY scripts/sprint/a11-architecture/probes.py ece_equivalence  # the two ECE implementations on random cases

All probes read the artifacts in this worktree (synthetic PaySim-shaped data) and write nothing to the repository.
"""

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def input_paths() -> dict:
    """Is the training-time input (train.load_split) the same matrix as the scoring-time input (features.matrix)?"""
    import joblib
    import numpy as np
    import pandas as pd

    from fraud_detection import config, features, train

    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    X_split, _ = train.load_split("test")
    X_matrix = features.matrix(bundle, test)
    p_split = bundle["model"].predict_proba(X_split)[:, 1]
    p_matrix = bundle["model"].predict_proba(X_matrix)[:, 1]
    others = {}
    for name in ("logistic_regression", "random_forest", "hist_gradient_boosting"):
        path = config.MODELS_DIR / f"{name}.joblib"
        if path.exists():
            b = joblib.load(path)
            a = b["model"].predict_proba(X_split.reindex(columns=b["columns"], fill_value=0))[:, 1]
            m = b["model"].predict_proba(features.matrix(b, test))[:, 1]
            others[name] = float(np.max(np.abs(a - m)))
    return {"rows": len(test), "columns_equal": list(X_split.columns) == list(X_matrix.columns),
            "dtypes_differ": sorted(c for c in X_split.columns if X_split[c].dtype != X_matrix[c].dtype),
            "max_abs_score_diff": float(np.max(np.abs(p_split - p_matrix))),
            "decisions_differ_at_threshold": int(((p_split >= bundle["threshold"])
                                                  != (p_matrix >= bundle["threshold"])).sum()),
            "max_abs_score_diff_by_saved_model": others}


SERVING = r"""
import json, sys, time
t0 = time.perf_counter()
import fraud_detection.api as api
t_import = time.perf_counter() - t0
before = {m for m in sys.modules if m.startswith("fraud_detection")}
heavy = {m: (m in sys.modules) for m in ("matplotlib.pyplot", "shap", "fraud_detection.adversarial",
                                         "fraud_detection.drift", "fraud_detection.train", "fraud_detection.evaluate")}
import pandas as pd
row = dict(step=250, type="TRANSFER", amount=181000.0, nameOrig="C1", oldbalanceOrg=181000.0, newbalanceOrig=0.0,
           nameDest="C2", oldbalanceDest=0.0, newbalanceDest=0.0)
t1 = time.perf_counter()
api.score(pd.DataFrame([row]), api.get_bundle())
t_score = time.perf_counter() - t1
after = {m for m in sys.modules if m.startswith("fraud_detection")}
heavy_after = {m: (m in sys.modules) for m in heavy}
print(json.dumps({"import_seconds": round(t_import, 2), "first_score_seconds": round(t_score, 2),
                  "fraud_detection_modules_after_import": sorted(before),
                  "fraud_detection_modules_after_first_score": sorted(after),
                  "heavy_after_import": heavy, "heavy_after_first_score": heavy_after}))
"""


def serving() -> dict:
    """Fresh interpreter: which project modules does the API pull in, before and after its first score()?"""
    res = subprocess.run([sys.executable, "-c", SERVING], capture_output=True, text=True, cwd=ROOT,
                         env={"PYTHONPATH": str(ROOT / "src"), "MPLBACKEND": "Agg", "FRAUD_LOG_REQUESTS": "0",
                              "PATH": "/usr/bin:/bin"})
    if res.returncode:
        return {"error": res.stderr[-800:]}
    return json.loads(res.stdout.strip().splitlines()[-1])


def provenance() -> dict:
    """data_source() looks only at whether the Kaggle file exists now, not at what produced data/processed."""
    from fraud_detection import config

    with tempfile.TemporaryDirectory() as tmp:
        old = config.RAW_CSV
        try:
            config.RAW_CSV = Path(tmp) / "absent.csv"
            without = config.data_source()
            config.RAW_CSV = Path(tmp) / "PS_20174392719_1491204439457_log.csv"
            config.RAW_CSV.write_text("step,type\n")  # any file at that path, e.g. a partial download
            with_file = config.data_source()
        finally:
            config.RAW_CSV = old
    return {"processed_splits_unchanged": True, "stamp_without_kaggle_file": without,
            "stamp_with_any_file_at_RAW_CSV": with_file}


def scorecard_nan() -> dict:
    """A model that catches no test fraud gets cf_distance NaN; does ranking survive it?"""
    import numpy as np
    import pandas as pd

    from fraud_detection import scorecard

    df = pd.DataFrame({"name": ["a", "b"], "pr_auc": [0.9, 0.5], "cf_distance": [0.2, np.nan]})
    try:
        r = scorecard.rank(df)
        return {"raises": False, "ranks": r.to_dict()}
    except Exception as e:  # noqa: BLE001 - the probe reports whatever happens
        return {"raises": True, "error": f"{type(e).__name__}: {e}"}


def ece_equivalence(cases: int = 2000) -> dict:
    """calibration.expected_calibration_error vs benchmark.metrics.ece (equal-width bins) on random cases, a third of
    them with scores rounded onto bin edges and a fifth with 0, 1 and 1/15 planted."""
    import numpy as np

    from fraud_detection.benchmark.metrics import ece
    from fraud_detection.calibration import expected_calibration_error

    rng = np.random.default_rng(0)
    worst = 0.0
    for i in range(cases):
        n = int(rng.integers(5, 400))
        p = rng.random(n)
        if i % 3 == 0:
            p = np.round(p, 1)
        if i % 5 == 0:
            p[:3] = [0.0, 1.0, 1 / 15]
        y = (rng.random(n) < p).astype(int)
        worst = max(worst, abs(expected_calibration_error(y, p) - ece(y, p)))
    return {"cases": cases, "max_abs_difference": float(worst)}


def main():
    probe = sys.argv[1] if len(sys.argv) > 1 else "input_paths"
    t0 = time.perf_counter()
    out = {"probe": probe, **globals()[probe]()}
    out["seconds"] = round(time.perf_counter() - t0, 2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
