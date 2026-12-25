"""Is one saved random forest a deterministic function from inputs to scores, and is `joblib.hash` of it stable?

    $PY scripts/sprint/a15-reproducibility/rf_determinism.py [--model models/random_forest.joblib]
        [--out experiments/results/a15-reproducibility/rf_determinism.json]

One model file, never modified. Measured (synthetic data, the 45,000-row test split):
1. `predict_proba` called 8 times in one process with the saved `n_jobs` (-1): how many distinct outputs bit for
   bit, and the largest absolute difference between any two;
2. the same with `n_jobs=1`;
3. in 4 fresh processes (PYTHONHASHSEED 0, 0, 123, 123): `joblib.hash` of the estimator, the pickle-based lineage
   fingerprint, the content-based fingerprint, and the hash of the `n_jobs=1` predictions;
4. whether any decision at the saved validation-tuned threshold, or the test PR-AUC printed to four decimals, changes
   between the repeated calls.
The forest averages its trees' votes in worker threads that add into one shared array under a lock, so the order of
the floating-point additions follows thread scheduling; that is the hypothesis this script tests.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.features import matrix

SNIPPET = """
import hashlib, json, sys
import joblib, pandas as pd
from fraud_detection import config, lineage
from fraud_detection.features import matrix
b = joblib.load(sys.argv[1])
est = b["model"]
pickle_fp = getattr(lineage, "pickle_fingerprint", lineage.model_fingerprint)  # the legacy pickle hash
out = {"joblib_hash": joblib.hash(est), "pickle_fingerprint": pickle_fp(b)}
if hasattr(lineage, "estimator_fingerprint"):
    out["estimator_fingerprint"] = lineage.estimator_fingerprint(b)
test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
est.set_params(n_jobs=1)
out["pred_sha_n_jobs_1"] = hashlib.sha256(est.predict_proba(matrix(b, test))[:, 1].tobytes()).hexdigest()[:16]
print(json.dumps(out))
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "random_forest.joblib"))
    p.add_argument("--repeats", type=int, default=8)
    p.add_argument("--out", default="experiments/results/a15-reproducibility/rf_determinism.json")
    a = p.parse_args()
    b = joblib.load(a.model)
    est = b["model"]
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    X, y = matrix(b, test), test[config.TARGET].to_numpy()
    thr_path = config.MODELS_DIR / "thresholds.json"
    thr = json.loads(thr_path.read_text()).get(b["name"], {}).get("threshold") if thr_path.exists() else None
    res = {"data": config.data_source(), "model": a.model, "estimator": type(est).__name__,
           "saved_n_jobs": est.get_params().get("n_jobs"), "test_rows": int(len(test)), "test_frauds": int(y.sum()),
           "threshold": thr, "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
           "LOKY_MAX_CPU_COUNT": os.environ.get("LOKY_MAX_CPU_COUNT"), "cpu_count": os.cpu_count()}
    for label, n_jobs in (("saved_n_jobs", est.get_params().get("n_jobs")), ("n_jobs_1", 1)):
        est.set_params(n_jobs=n_jobs)
        runs = [est.predict_proba(X)[:, 1] for _ in range(a.repeats)]
        distinct = {hashlib.sha256(r.tobytes()).hexdigest() for r in runs}
        stack = np.vstack(runs)
        spread = stack.max(axis=0) - stack.min(axis=0)
        entry = {"repeats": a.repeats, "distinct_outputs": len(distinct), "max_abs_difference": float(spread.max()),
                 "rows_that_differ": int((spread > 0).sum()),
                 "pr_auc_4dp": sorted({round(float(average_precision_score(y, r)), 4) for r in runs})}
        if thr is not None:
            entry["distinct_decision_vectors"] = len({(r >= thr).tobytes() for r in runs})
            entry["min_distance_to_threshold"] = float(np.abs(stack - thr).min())
        res[label] = entry
    procs = []
    for seed in ("0", "0", "123", "123"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        r = subprocess.run([sys.executable, "-c", SNIPPET, a.model], env=env, capture_output=True, text=True,
                           check=True)
        procs.append({"PYTHONHASHSEED": seed, **json.loads(r.stdout.strip().splitlines()[-1])})
    res["fresh_processes"] = procs
    for k in ("joblib_hash", "pickle_fingerprint", "estimator_fingerprint", "pred_sha_n_jobs_1"):
        if k in procs[0]:
            res[f"{k}_distinct_values"] = len({pr[k] for pr in procs})
            res[f"{k}_same_within_hashseed"] = all(
                len({pr[k] for pr in procs if pr["PYTHONHASHSEED"] == s}) == 1 for s in ("0", "123"))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
