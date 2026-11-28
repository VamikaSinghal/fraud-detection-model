"""Early stopping on a tiny hold-out: is the model's quality a lottery, and does a less noisy rule fix it?

exp_model_seed.py found that on one fixed split (split seed 0 of the shipped file) the model seed alone, which only
picks HistGradientBoosting's 10% early-stopping hold-out (about 27 of 273 training frauds), moves the model's PR-AUC on
1,170 fresh frauds from 0.79 to 0.92, together with the iteration count (98-248). This script keeps that split and
compares, over model seeds 0-4, the shipped rule with two rules that do not use any extra data:
- patience: n_iter_no_change 200 instead of 50;
- larger hold-out: validation_fraction 0.25 instead of 0.1 (about 68 frauds).
Thresholds are tuned on the split's validation set; truth is the fresh pool (seeds 101-103). SYNTHETIC data only.

    $PY scripts/sprint/a01-methodology/exp_early_stop.py
"""

import sys
import time

import joblib
import numpy as np
import pandas as pd
from common import fit_predict, fresh_draw, hgb, matrix, point, processed_full, write

from fraud_detection import config, data

SEEDS = (0, 1, 2, 3, 4)
RULES = {"shipped": {}, "patience_200": {"n_iter_no_change": 200}, "holdout_25pct": {"validation_fraction": 0.25}}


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
    for rule, extra in RULES.items():
        for s in SEEDS:
            m = hgb(s); m.set_params(**extra)
            r = fit_predict(Xtr, ytr, Xva, yva, {"test": Xte, "pool": Xp}, seed=s, model=m)
            truth = point(yp, r["p"]["pool"], r["threshold"])
            rows.append({"rule": rule, "model_seed": s, "n_iter": int(r["model"].n_iter_),
                         "val_pr_auc": r["val_pr_auc"], "test_pr_auc": point(yte, r["p"]["test"], 0.5)["pr_auc"],
                         "truth_pr_auc": truth["pr_auc"], "truth_recall": truth["recall"],
                         "truth_precision": truth["precision"], "threshold": r["threshold"]})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    summary = df.groupby("rule")[["n_iter", "val_pr_auc", "test_pr_auc", "truth_pr_auc", "truth_recall",
                                  "truth_precision"]].agg(["mean", "std", "min", "max"])
    print(summary.round(4).T.to_string())
    out = {"data": "synthetic PaySim-shaped: shipped file, random split seed 0; truth on fresh draws 101-103",
           "rows": rows, "summary": {f"{a}|{b}": {r: float(summary.loc[r, (a, b)]) for r in summary.index}
                                     for a, b in summary.columns},
           "runtime_s": round(time.time() - t0, 1)}
    print("wrote", write("early_stopping_rules", out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
