"""Model-seed sensitivity on one fixed split: what produced the 0.761 in exp_splits.py?

exp_splits.py (unpaired) scored a random split of the shipped file (split seed 0) with model seed 0 at test PR-AUC
0.761; exp_split_seeds.py scored the same split with model seed 42 at 0.877. HistGradientBoosting's random_state only
chooses the 10% early-stopping hold-out (stratified: about 27 of the split's 273 training frauds), so this script holds
the split fixed and varies the model seed 0-7 and 42, recording iterations, validation and test PR-AUC and the
fresh-pool truth.
SYNTHETIC data only.

    $PY scripts/sprint/a01-methodology/exp_model_seed.py
"""

import sys
import time

import joblib
import numpy as np
import pandas as pd
from common import fit_predict, fresh_draw, matrix, point, processed_full, write

from fraud_detection import config, data

MODEL_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 42)


def main():
    t0 = time.time()
    c = joblib.load(config.MODELS_DIR / "best.joblib")["columns"]
    full = processed_full().drop(columns=["split"]).reset_index(drop=True)
    tr, va, te = data.split(full, seed=0)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (matrix(x, c) for x in (tr, va, te))
    pool = [matrix(fresh_draw(s), c) for s in (101, 102, 103)]
    Xp = pd.concat([x for x, _ in pool], ignore_index=True); yp = np.concatenate([y for _, y in pool])
    del pool
    rows = []
    for s in MODEL_SEEDS:
        r = fit_predict(Xtr, ytr, Xva, yva, {"test": Xte, "pool": Xp}, seed=s)
        est, truth = point(yte, r["p"]["test"], r["threshold"]), point(yp, r["p"]["pool"], r["threshold"])
        rows.append({"model_seed": s, "n_iter": int(r["model"].n_iter_), "threshold": r["threshold"],
                     "val_pr_auc": r["val_pr_auc"], "test_pr_auc": est["pr_auc"], "test_recall": est["recall"],
                     "truth_pr_auc": truth["pr_auc"], "truth_recall": truth["recall"],
                     "truth_precision": truth["precision"]})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    out = {"data": "synthetic PaySim-shaped: shipped file, random split seed 0; truth on fresh draws 101-103",
           "train_frauds": int(ytr.sum()), "val_frauds": int(yva.sum()), "test_frauds": int(yte.sum()),
           "rows": rows, "spread": {k: [float(df[k].min()), float(df[k].max())] for k in
                                    ("n_iter", "val_pr_auc", "test_pr_auc", "truth_pr_auc", "threshold")},
           "spearman_niter_truth": float(df.n_iter.corr(df.truth_pr_auc, method="spearman")),
           "runtime_s": round(time.time() - t0, 1)}
    print({k: v for k, v in out.items() if k != "rows"})
    print("wrote", write("model_seed_one_split", out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
