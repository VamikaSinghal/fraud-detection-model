"""How much does the headline move with the random split alone, on the shipped file?

A different stratified split of the shipped file (seed 0 instead of 42) gave test PR-AUC 0.761 in exp_splits.py,
below the published interval [0.81, 0.95]. Here the full pipeline (split, train the shipped configuration, threshold on
validation) is rerun for split seeds 0-5 and the shipped 42 on the same file, and each model is also scored on the
fresh pool (seeds 101-103) so that test-sample luck and model quality can be told apart. The shipped model is also
used to count hard frauds (score below 0.1) in the shipped file and in each fresh draw. SYNTHETIC data only.

    $PY scripts/sprint/a01-methodology/exp_split_seeds.py
"""

import sys
import time

import joblib
import numpy as np
import pandas as pd
from common import boot_ci, fit_predict, fresh_draw, matrix, point, processed_full, write

from fraud_detection import config, data

SPLIT_SEEDS = (0, 1, 2, 3, 4, 5, 42)


def main():
    t0 = time.time()
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    c = b["columns"]
    full = processed_full().drop(columns=["split"]).reset_index(drop=True)
    pool = [fresh_draw(s) for s in (101, 102, 103)]
    hard = {}
    Xf, yf = matrix(full, c)
    pf = b["model"].predict_proba(Xf)[:, 1]
    hard["shipped_file"] = {"frauds": int(yf.sum()), "below_0.1": int(((pf < 0.1) & (yf == 1)).sum()),
                            "below_0.01": int(((pf < 0.01) & (yf == 1)).sum())}
    Xs, ys = [], []
    for s, d in zip((101, 102, 103), pool, strict=True):
        X, y = matrix(d, c)
        p = b["model"].predict_proba(X)[:, 1]
        hard[f"fresh{s}"] = {"frauds": int(y.sum()), "below_0.1": int(((p < 0.1) & (y == 1)).sum()),
                             "below_0.01": int(((p < 0.01) & (y == 1)).sum())}
        Xs.append(X); ys.append(y)
    Xp = pd.concat(Xs, ignore_index=True); yp = np.concatenate(ys)
    del Xs, pool
    rows = []
    for s in SPLIT_SEEDS:
        tr, va, te = data.split(full, seed=s)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = (matrix(x, c) for x in (tr, va, te))
        r = fit_predict(Xtr, ytr, Xva, yva, {"test": Xte, "pool": Xp}, seed=config.SEED)
        est, truth = point(yte, r["p"]["test"], r["threshold"]), point(yp, r["p"]["pool"], r["threshold"])
        ci = boot_ci(yte, r["p"]["test"], r["threshold"], B=1000, seed=s)
        rows.append({"split_seed": s, "threshold": r["threshold"], "test_pr_auc": est["pr_auc"],
                     "test_pr_auc_ci95": ci["pr_auc"], "test_recall": est["recall"], "val_pr_auc": r["val_pr_auc"],
                     "truth_pr_auc": truth["pr_auc"], "truth_recall": truth["recall"],
                     "test_hard_frauds_below_0.1": int(((r["p"]["test"] < 0.1) & (yte == 1)).sum())})
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    out = {"data": "synthetic PaySim-shaped: shipped file, seven random splits; truth on fresh draws 101-103",
           "rows": rows, "hard_frauds_shipped_model": hard,
           "test_pr_auc_sd": float(df.test_pr_auc.std()), "truth_pr_auc_sd": float(df.truth_pr_auc.std()),
           "test_minus_truth_mean": float((df.test_pr_auc - df.truth_pr_auc).mean()),
           "runtime_s": round(time.time() - t0, 1)}
    print({k: v for k, v in out.items() if k != "rows"})
    print("wrote", write("split_seeds_shipped_file", out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
