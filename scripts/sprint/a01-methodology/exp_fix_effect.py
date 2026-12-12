"""Does the history fix (exact per-account prior amount) change the shipped model? It should not: the old values
differed by at most 3.4e-7 on the synthetic file.

Trains the shipped configuration (seed 42) on the shipped splits twice, once with the shipped (old) history values
and once with history recomputed by the fixed `sequence.add_account_history`, and compares validation thresholds and
test scores. SYNTHETIC data only.

    $PY scripts/sprint/a01-methodology/exp_fix_effect.py
"""

import sys
import time

import joblib
import numpy as np
from common import fit_predict, load_splits, matrix, point, write

from fraud_detection import config, data
from fraud_detection.sequence import add_account_history

KEY = ["step", "nameOrig", "nameDest", "amount"]


def main():
    t0 = time.time()
    cols = joblib.load(config.MODELS_DIR / "best.joblib")["columns"]
    raw = data.load_raw(config.RAW_DIR / "synthetic.csv").drop(columns=config.LEAKAGE_COLS)
    hist = add_account_history(raw)
    hcols = [c for c in hist.columns if "_prior_" in c]
    old = load_splits()
    new = [p.drop(columns=hcols).merge(hist[KEY + hcols], on=KEY, how="left", validate="1:1") for p in old]
    res = {}
    for label, parts in (("shipped_history", old), ("fixed_history", new)):
        (Xtr, ytr), (Xva, yva), (Xte, yte) = (matrix(p, cols) for p in parts)
        r = fit_predict(Xtr, ytr, Xva, yva, {"test": Xte}, seed=config.SEED)
        res[label] = {"threshold": r["threshold"], "n_iter": int(r["model"].n_iter_), "_p": r["p"]["test"],
                      **point(yte, r["p"]["test"], r["threshold"])}
    d = np.abs(res["shipped_history"].pop("_p") - res["fixed_history"].pop("_p"))
    out = {"data": "synthetic PaySim-shaped, shipped random split", **res,
           "max_abs_test_score_difference": float(d.max()), "test_rows_with_any_score_difference": int((d > 0).sum()),
           "max_abs_history_value_change": float(max(np.abs(o[c].to_numpy() - n[c].to_numpy()).max()
                                                     for o, n in zip(old, new, strict=True) for c in hcols)),
           "runtime_s": round(time.time() - t0, 1)}
    print(out)
    print("wrote", write("history_fix_effect", out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
