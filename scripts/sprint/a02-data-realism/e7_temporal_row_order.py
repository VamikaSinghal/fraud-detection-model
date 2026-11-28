"""E7. Does the shipped temporal-split PR-AUC (0.9381) depend on nothing but the order of the rows?

    $PY scripts/sprint/a02-data-realism/e7_temporal_row_order.py

Synthetic PaySim-shaped data, default generator, seed 42. drift.main concatenates the train, val and test parquet
files before splitting by time; this harness keeps the generator's row order. The rows, features and
hyperparameters are identical; only the order differs, and HistGradientBoosting's internal early-stopping split
(validation_fraction=0.1) is drawn by position. Fits the shipped configuration on both orders, then on five
random permutations of the drift.py order, and reports the temporal test PR-AUC of each.
Writes experiments/results/a02-data-realism/e7_temporal_row_order.json.
"""

import time

import common as C
import numpy as np
import pandas as pd

from fraud_detection import drift


def temporal_pr_auc(full: pd.DataFrame) -> dict:
    tr, va, te = drift.temporal_split(full)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = C.matrices(tr, va, te)
    m, _, _, _ = C.fit_eval(C.hgb(42), Xtr, ytr, Xva, yva, Xte, yte)
    return {"pr_auc": m["pr_auc"], "recall": m["recall"], "n_frauds": m["n_frauds"]}


def main():
    t0 = time.time()
    proc = C.ROOT / "data" / "processed"
    parts = [pd.read_parquet(proc / f"{n}.parquet") for n in ("train", "val", "test")]
    as_drift = pd.concat(parts, ignore_index=True)  # drift.main:127
    full, *_ = C.splits("default", 42)
    out = {"drift_py_row_order": temporal_pr_auc(as_drift),
           "generator_row_order": temporal_pr_auc(full.reset_index(drop=True))}
    perms = []
    for s in range(5):
        idx = np.random.default_rng(s).permutation(len(as_drift))
        perms.append(temporal_pr_auc(as_drift.iloc[idx].reset_index(drop=True))["pr_auc"])
    out["random_permutations_pr_auc"] = perms
    out["permutation_range"] = [float(min(perms)), float(max(perms))]
    out["shipped_drift_json"] = 0.9381
    out["seconds"] = round(time.time() - t0, 1)
    print(out)
    C.save("e7_temporal_row_order.json", out)


if __name__ == "__main__":
    main()
