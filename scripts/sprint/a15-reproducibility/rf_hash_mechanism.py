"""Which part of a saved random forest makes `pickle.dumps` and `joblib.hash` differ between processes?

    $PY scripts/sprint/a15-reproducibility/rf_hash_mechanism.py [--model models/random_forest.joblib]

Loads one model file in several fresh processes and, in each, digests every tree piece by piece: the node table as
raw bytes (padding included), the node table field by field (padding excluded), the value array, and the remaining
scalar state. A piece whose digest changes between processes of one unchanged file is where the instability lives.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from fraud_detection import config

SNIPPET = """
import hashlib, json, pickle, sys
import joblib, numpy as np
b = joblib.load(sys.argv[1])
rf = b["model"]
def d(x): return hashlib.sha256(x).hexdigest()[:12]
raw, fields, values, rest, pad = hashlib.sha256(), hashlib.sha256(), hashlib.sha256(), hashlib.sha256(), 0
for est in rf.estimators_:
    st = est.tree_.__getstate__()
    nodes = st["nodes"]
    raw.update(nodes.tobytes())
    for name in nodes.dtype.names:
        fields.update(np.ascontiguousarray(nodes[name]).tobytes())
    used = sum(nodes.dtype[n].itemsize for n in nodes.dtype.names)
    pad = nodes.dtype.itemsize - used
    values.update(np.ascontiguousarray(st["values"]).tobytes())
    rest.update(repr({k: v for k, v in st.items() if k not in ("nodes", "values")}).encode())
    rest.update(repr(sorted((k, repr(v)) for k, v in vars(est).items() if k != "tree_")).encode())
top = repr(sorted((k, repr(v)[:200]) for k, v in vars(rf).items() if k not in ("estimators_", "estimator_")))
print(json.dumps({"node_table_raw_bytes": raw.hexdigest()[:12], "node_table_field_by_field": fields.hexdigest()[:12],
                  "values": values.hexdigest()[:12], "tree_scalars_and_wrapper_attrs": rest.hexdigest()[:12],
                  "forest_attrs": d(top.encode()), "node_itemsize": int(nodes.dtype.itemsize),
                  "padding_bytes_per_node": int(pad), "trees": len(rf.estimators_),
                  "nodes_total": int(sum(e.tree_.node_count for e in rf.estimators_)),
                  "pickle_sha": d(pickle.dumps(rf, protocol=5)), "joblib_hash": joblib.hash(rf)[:12]}))
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "random_forest.joblib"))
    p.add_argument("--processes", type=int, default=3)
    p.add_argument("--out", default="experiments/results/a15-reproducibility/rf_hash_mechanism.json")
    a = p.parse_args()
    runs = []
    for _ in range(a.processes):
        r = subprocess.run([sys.executable, "-c", SNIPPET, a.model], capture_output=True, text=True, check=True)
        runs.append(json.loads(r.stdout.strip().splitlines()[-1]))
    res = {"data": config.data_source(), "model": a.model, "processes": runs,
           "pieces_that_change": sorted(k for k in runs[0] if len({json.dumps(r[k]) for r in runs}) > 1),
           "pieces_that_do_not": sorted(k for k in runs[0] if len({json.dumps(r[k]) for r in runs}) == 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
