"""Why do two models with identical inputs and identical test metrics have different lineage fingerprints?

Run from the worktree root (synthetic data; reads two model files, writes one small JSON):
    $PY scripts/sprint/a15-reproducibility/fingerprint_forensics.py \
        --a models/hist_gradient_boosting.joblib --b /path/to/other/hist_gradient_boosting.joblib \
        --out experiments/results/a15-reproducibility/fingerprint_forensics.json

`--a` and `--b` are two saved model bundles (the dict `train.py` writes). The script answers, in this order:
1. Are the files byte-identical? Are the lineage fingerprints (pickle bytes), `joblib.hash` and the stable
   fingerprint equal? Each is computed in a fresh subprocess so that load order cannot interfere (SEC-07).
2. Do the two estimators predict bit-identically on the test split?
3. Which fitted attributes differ, compared by value (arrays with `np.array_equal`, everything else by `joblib.hash`)?
4. Which bundle keys other than the estimator differ?
It never writes to either model file.
"""

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.features import matrix

SNIPPET = """
import joblib, sys, json, pickle, hashlib
from fraud_detection import lineage
b = joblib.load(sys.argv[1])
est = b["model"]
pickle_fp = getattr(lineage, "pickle_fingerprint", lineage.model_fingerprint)  # the legacy pickle hash
out = {"pickle_fingerprint": pickle_fp(b), "joblib_hash": joblib.hash(est),
       "pickle_len": len(pickle.dumps(est, protocol=5))}
for name in ("estimator_fingerprint", "decision_fingerprint"):
    if hasattr(lineage, name):
        out[name] = getattr(lineage, name)(b)
b2 = joblib.load(sys.argv[1])
out["pickle_fingerprint_second_load"] = pickle_fp(b2)
print(json.dumps(out))
"""


def in_fresh_process(path: str) -> dict:
    r = subprocess.run([sys.executable, "-c", SNIPPET, str(path)], capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def same(x, y) -> bool:
    """Equal by value. Arrays by dtype, shape and elements; anything else by a pickle made on its own, so sharing
    with other attributes (the SEC-07 effect) cannot make two equal values look different."""
    if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
        if x.shape != y.shape or x.dtype != y.dtype:
            return False
        return x.tolist() == y.tolist() if x.dtype.hasobject else x.tobytes() == y.tobytes()
    return pickle.dumps(x, protocol=5) == pickle.dumps(y, protocol=5)


def describe(v):
    if isinstance(v, np.ndarray):
        return f"ndarray{v.shape} {v.dtype}"
    s = repr(v)
    return s if len(s) < 100 else s[:100] + "..."


def attribute_diff(a, b, prefix="") -> list[dict]:
    va, vb = vars(a), vars(b)
    out = []
    for k in sorted(set(va) | set(vb)):
        if k not in va or k not in vb:
            out.append({"attribute": prefix + k, "only_in": "a" if k in va else "b"})
        elif not same(va[k], vb[k]):
            if hasattr(va[k], "__dict__") and hasattr(vb[k], "__dict__") and not prefix:
                out += attribute_diff(va[k], vb[k], prefix=f"{k}.")  # name the sub-attribute that differs
            else:
                out.append({"attribute": prefix + k, "a": describe(va[k]), "b": describe(vb[k])})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--out", default="experiments/results/a15-reproducibility/fingerprint_forensics.json")
    a = p.parse_args()
    res = {"data": config.data_source(), "a": a.a, "b": a.b}
    for tag, path in (("a", a.a), ("b", a.b)):
        res[f"{tag}_file"] = {"bytes": Path(path).stat().st_size,
                              "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                              **in_fresh_process(path)}
    ba, bb = joblib.load(a.a), joblib.load(a.b)
    ea, eb = ba["model"], bb["model"]
    res["files_byte_identical"] = res["a_file"]["sha256"] == res["b_file"]["sha256"]
    res["estimator_types"] = [type(ea).__name__, type(eb).__name__]
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    pa, pb = ea.predict_proba(matrix(ba, test))[:, 1], eb.predict_proba(matrix(bb, test))[:, 1]
    res["test_rows"] = int(len(test))
    res["predictions_bit_identical"] = bool(pa.tobytes() == pb.tobytes())
    res["predictions_max_abs_diff"] = float(np.abs(pa - pb).max())
    res["estimator_attribute_differences"] = attribute_diff(ea, eb)
    res["estimator_fingerprint_equal"] = (res["a_file"].get("estimator_fingerprint") is not None and
                                          res["a_file"].get("estimator_fingerprint")
                                          == res["b_file"].get("estimator_fingerprint"))
    res["estimator_params_equal"] = ea.get_params() == eb.get_params()
    res["param_differences"] = {k: [repr(ea.get_params().get(k)), repr(eb.get_params().get(k))]
                                for k in sorted(set(ea.get_params()) | set(eb.get_params()))
                                if repr(ea.get_params().get(k)) != repr(eb.get_params().get(k))}
    keys = sorted((set(ba) | set(bb)) - {"model"})
    res["bundle_keys_a_only"] = sorted(set(ba) - set(bb))
    res["bundle_keys_b_only"] = sorted(set(bb) - set(ba))
    res["bundle_key_differences"] = [k for k in keys if k in ba and k in bb and not same(ba[k], bb[k])]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
