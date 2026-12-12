"""The patience remedy on the shipped split itself.

exp_early_stop.py showed, on split seed 0 of the shipped file, that n_iter_no_change 200 lifts fresh-pool PR-AUC from
0.826 to 0.916 (five model seeds each). On the shipped split the shipped rule gave 0.873-0.912 over model seeds 0-4 and
42 (exp_optimism.py, seed sweep). This script trains the same seeds with patience 200 on the shipped split and scores
them on validation, test and the fresh pool (seeds 101-103). SYNTHETIC data only.

    $PY scripts/sprint/a01-methodology/exp_early_stop_shipped.py
"""

import sys
import time

import joblib
import numpy as np
import pandas as pd
from common import fit_predict, fresh_draw, hgb, load_splits, matrix, point, write

from fraud_detection import config

SEEDS = (0, 1, 2, 3, 4, 42)


def main():
    t0 = time.time()
    c = joblib.load(config.MODELS_DIR / "best.joblib")["columns"]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (matrix(x, c) for x in load_splits())
    pool = [matrix(fresh_draw(s), c) for s in (101, 102, 103)]
    Xp = pd.concat([x for x, _ in pool], ignore_index=True); yp = np.concatenate([y for _, y in pool])
    del pool
    rows = []
    for s in SEEDS:
        m = hgb(s); m.set_params(n_iter_no_change=200)
        r = fit_predict(Xtr, ytr, Xva, yva, {"test": Xte, "pool": Xp}, seed=s, model=m)
        t, f = point(yte, r["p"]["test"], r["threshold"]), point(yp, r["p"]["pool"], r["threshold"])
        rows.append({"rule": "patience_200", "model_seed": s, "n_iter": int(r["model"].n_iter_),
                     "threshold": r["threshold"], "val_pr_auc": r["val_pr_auc"], "test_pr_auc": t["pr_auc"],
                     "test_recall": t["recall"], "truth_pr_auc": f["pr_auc"], "truth_recall": f["recall"],
                     "truth_precision": f["precision"]})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    out = {"data": "synthetic PaySim-shaped: shipped random split; truth on fresh draws 101-103", "rows": rows,
           "mean": df.drop(columns=["rule"]).mean().to_dict(), "min": df.drop(columns=["rule"]).min().to_dict(),
           "max": df.drop(columns=["rule"]).max().to_dict(), "runtime_s": round(time.time() - t0, 1)}
    print("wrote", write("early_stopping_shipped_split", out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
