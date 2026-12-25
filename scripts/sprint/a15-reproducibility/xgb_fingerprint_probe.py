"""Does an xgboost model's identifier depend on the number of threads it was trained with?

    $PY scripts/sprint/a15-reproducibility/xgb_fingerprint_probe.py
        [--out experiments/results/a15-reproducibility/xgb_fingerprint_probe.json]

Fits the same small XGBClassifier (800 random rows, 30 trees, seed 0) in fresh processes with `n_jobs` 1, 2, 2 and 4
and prints, for each: the legacy pickle fingerprint, the content fingerprint before and after a save and reload, the
hash of the raw model (`Booster.save_raw()`), the hash of the pickled booster state, and the hash of its predictions.
xgboost cannot load on this Mac without an OpenMP runtime, so the child processes get the one inside the
scikit-learn wheel through DYLD_FALLBACK_LIBRARY_PATH (nothing is installed). Toy data; the question is about
identifiers, not about performance.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import sklearn

SNIPPET = r'''
import hashlib, json, sys, numpy as np, joblib
from xgboost import XGBClassifier
from fraud_detection import lineage
rng = np.random.default_rng(0)
X = rng.normal(size=(800, 4))
y = (X[:, 0] + 0.5 * rng.normal(size=800) > 0.8).astype(int)
m = XGBClassifier(n_estimators=30, max_depth=3, tree_method="hist", n_jobs=int(sys.argv[1]), random_state=0).fit(X, y)
b = {"model": m, "columns": list("abcd")}
joblib.dump(b, sys.argv[2])
state = m.get_booster().__getstate__()
print(json.dumps({
    "n_jobs": int(sys.argv[1]),
    "legacy_pickle_fingerprint": getattr(lineage, "pickle_fingerprint", lineage.model_fingerprint)(b),
    "estimator_fingerprint": lineage.estimator_fingerprint(b),
    "estimator_fingerprint_after_reload": lineage.estimator_fingerprint(joblib.load(sys.argv[2])),
    "raw_model_sha": hashlib.sha256(bytes(m.get_booster().save_raw())).hexdigest()[:16],
    "pickled_booster_state_sha": hashlib.sha256(bytes(state["handle"])).hexdigest()[:16],
    "predictions_sha": hashlib.sha256(m.predict_proba(X).tobytes()).hexdigest()[:16]}))
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="experiments/results/a15-reproducibility/xgb_fingerprint_probe.json")
    a = p.parse_args()
    env = dict(os.environ, DYLD_FALLBACK_LIBRARY_PATH=str(Path(sklearn.__file__).parent / ".dylibs"))
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for n_jobs in ("1", "2", "2", "4"):
            r = subprocess.run([sys.executable, "-c", SNIPPET, n_jobs, f"{tmp}/m.joblib"],
                               env=dict(env, OMP_NUM_THREADS=n_jobs), capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"xgboost could not run here: {r.stderr[-400:]}")
            rows.append(json.loads(r.stdout.strip().splitlines()[-1]))
    res = {"data": "800 random rows, toy; identifiers only", "fits": rows}
    for key in ("legacy_pickle_fingerprint", "estimator_fingerprint", "estimator_fingerprint_after_reload",
                "raw_model_sha", "pickled_booster_state_sha", "predictions_sha"):
        res[f"distinct_{key}"] = len({r[key] for r in rows})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
