"""Is the model fingerprint a property of the model file, or of the process state it is computed in?

Run from the worktree root (baseline models/best.joblib, synthetic data):
    $PY scripts/sprint/a13-security/fingerprint_stability.py [--out experiments/results/a13-security/fingerprint.json]

`lineage.model_fingerprint` hashed `pickle.dumps(bundle["model"])` when this was measured. The API served it as
X-Model-Fingerprint and /version, and the lineage report used it to tie artifacts to a model. It is now the content
based decision fingerprint (fixed at integration); the pickle hash this script measures is kept as
`lineage.pickle_fingerprint`, which the script uses when it exists, so it still reproduces what it measured. This
script loads the same file several ways and fingerprints each: twice fresh, after predict_proba, after a second load in
the same process, and in a fresh subprocess. A fingerprint that changes without the file changing cannot identify a
model across processes.
"""

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd

from fraud_detection import config, lineage
from fraud_detection.features import matrix

model_fingerprint = getattr(lineage, "pickle_fingerprint", lineage.model_fingerprint)  # the pickle hash measured here
SNIPPET = ("import joblib,sys; from fraud_detection import lineage; "
           "fp = getattr(lineage, 'pickle_fingerprint', lineage.model_fingerprint); "
           "print(fp(joblib.load(sys.argv[1])))")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="experiments/results/a13-security/fingerprint.json")
    a = p.parse_args()
    path = config.MODELS_DIR / "best.joblib"
    file_sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    b1 = joblib.load(path)
    fp_fresh_1 = model_fingerprint(b1)
    fp_fresh_1_again = model_fingerprint(b1)
    b2 = joblib.load(path)
    fp_fresh_2 = model_fingerprint(b2)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").head(200)
    b1["model"].predict_proba(matrix(b1, test))
    fp_after_predict = model_fingerprint(b1)
    est_type = type(b1["model"]).__name__
    # which attributes differ between a used and an unused estimator?
    changed = sorted(k for k in set(vars(b1["model"])) | set(vars(b2["model"]))
                     if pickle.dumps(vars(b1["model"]).get(k), protocol=5)
                     != pickle.dumps(vars(b2["model"]).get(k), protocol=5))
    added = sorted(set(vars(b1["model"])) - set(vars(b2["model"])))
    subs = [subprocess.run([sys.executable, "-c", SNIPPET, str(path)], capture_output=True, text=True).stdout.strip()
            for _ in range(2)]
    res = {"data": config.data_source(), "file_sha256_prefix": file_sha, "estimator": est_type,
           "fresh_load_1": fp_fresh_1, "fresh_load_1_recomputed": fp_fresh_1_again, "fresh_load_2": fp_fresh_2,
           "after_predict_proba": fp_after_predict, "fresh_subprocesses": subs,
           "attributes_differing_after_predict": changed, "attributes_added_by_predict": added,
           "stable_across_loads": len({fp_fresh_1, fp_fresh_2, *subs}) == 1,
           "stable_after_predict": fp_after_predict == fp_fresh_1}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
