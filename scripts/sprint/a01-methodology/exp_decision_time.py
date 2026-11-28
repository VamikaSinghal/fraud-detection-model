"""Check 2: how much of the model's performance comes from information that does not exist at authorization time?

`newbalanceOrig` and `newbalanceDest` are balances AFTER the transfer is booked; `errorBalanceOrig/Dest`, `deltaOrig/
Dest` and `origEmptiedOut` are computed from them (features.py:13-21). A real-time authorization decision sees the
request (type, amount, accounts, time), the accounts' current balances and their past, not the booked outcome. On
this generator the fraud signature is written into the booked destination balance (synth.py:74-75: 80% of frauds
leave `newbalanceDest == oldbalanceDest`), so the question is how much of the headline survives without it.

Variants (same model class and tuned hyperparameters, threshold tuned on validation, scored on test):
- full: the shipped 28 columns;
- no_dest_post: without the booked destination balance and its two derived features;
- no_post: without every post-transaction column (7);
- no_post_recon: no_post plus what an authorizer CAN compute from the request: the expected sender balance after the
  transfer, the shortfall (amount above the current balance) and whether the transfer would empty the account.

Seeds 0-2 (HistGradientBoosting random_state; the split is the shipped one). Each model is also scored on three fresh
draws from the same generator (new seeds, new accounts, 300,000 rows and about 390 frauds each), a far larger
evaluation set than the 58-fraud test split. SYNTHETIC data only.

    $PY scripts/sprint/a01-methodology/exp_decision_time.py
"""

import sys
import time

import numpy as np
import pandas as pd
from common import (
    DEST_POST_TRANSACTION,
    POST_TRANSACTION,
    boot_ci,
    fit_predict,
    fresh_draw,
    load_splits,
    matrix,
    mean_ci,
    paired_boot,
    point,
    write,
)

from fraud_detection import config

SEEDS = (0, 1, 2)
FRESH_SEEDS = (101, 102, 103)
RECON = ["expectedNewOrig", "shortfallOrig", "wouldEmptyOrig"]


def add_reconstruction(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    cash_in = X.get("type_CASH_IN", 0) == 1
    X["expectedNewOrig"] = np.where(cash_in, X.oldbalanceOrg + X.amount, np.maximum(X.oldbalanceOrg - X.amount, 0))
    X["shortfallOrig"] = np.where(cash_in, 0.0, np.maximum(X.amount - X.oldbalanceOrg, 0))
    X["wouldEmptyOrig"] = ((~cash_in) & (X.amount >= X.oldbalanceOrg) & (X.oldbalanceOrg > 0)).astype(float)
    return X


def main():
    t0 = time.time()
    tr, va, te = load_splits()
    import joblib

    cols = joblib.load(config.MODELS_DIR / "best.joblib")["columns"]
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (matrix(d, cols) for d in (tr, va, te))
    fresh = []
    for s in FRESH_SEEDS:
        Xf, yf = matrix(fresh_draw(s), cols)
        fresh.append((add_reconstruction(Xf), yf))
    Xtr, Xva, Xte = (add_reconstruction(x) for x in (Xtr, Xva, Xte))
    variants = {
        "full": cols,
        "no_dest_post": [c for c in cols if c not in DEST_POST_TRANSACTION],
        "no_post": [c for c in cols if c not in POST_TRANSACTION],
        "no_post_recon": [c for c in cols if c not in POST_TRANSACTION] + RECON,
    }
    yfresh = np.concatenate([yf for _, yf in fresh])
    scores = {}
    rows = []
    for name, vc in variants.items():
        for s in SEEDS:
            r = fit_predict(Xtr[vc], ytr, Xva[vc], yva, {"test": Xte[vc], **{f"fresh{i}": Xf[vc] for i, (Xf, _) in
                                                                             enumerate(fresh)}}, seed=s)
            pf = np.concatenate([r["p"][f"fresh{i}"] for i in range(len(fresh))])
            scores[(name, s)] = (r["p"]["test"], r["threshold"], pf)
            rt, rf = point(yte, r["p"]["test"], r["threshold"]), point(yfresh, pf, r["threshold"])
            rows.append({"variant": name, "seed": s, "n_features": len(vc), "val_pr_auc": r["val_pr_auc"],
                         "threshold": r["threshold"], **{f"test_{k}": v for k, v in rt.items()},
                         **{f"fresh_{k}": v for k, v in rf.items()}})
            print(f"{name:14s} seed {s}: val {r['val_pr_auc']:.4f} test PR-AUC {rt['pr_auc']:.4f} "
                  f"rec {rt['recall']:.3f} | fresh PR-AUC {rf['pr_auc']:.4f} rec {rf['recall']:.3f} "
                  f"prec {rf['precision']:.3f}", flush=True)
    df = pd.DataFrame(rows)
    summary = {}
    for name in variants:
        d = df[df.variant == name]
        summary[name] = {k: mean_ci(d[k]) for k in ("val_pr_auc", "test_pr_auc", "test_recall", "test_precision",
                                                     "fresh_pr_auc", "fresh_recall", "fresh_precision")}
    # paired differences against the full model, same seed, same rows
    diffs = {}
    for name in variants:
        if name == "full":
            continue
        per_seed = []
        for s in SEEDS:
            pa, ta, fa = scores[("full", s)]; pb, tb, fb = scores[(name, s)]
            per_seed.append({"seed": s, "test": paired_boot(yte, pa, pb, ta, tb, B=1000, seed=s),
                             "fresh": paired_boot(yfresh, fa, fb, ta, tb, B=300, seed=s)})
        diffs[name] = per_seed
    ci_full = {s: {"test": boot_ci(yte, scores[("full", s)][0], scores[("full", s)][1], B=1000, seed=s)}
               for s in SEEDS}
    out = {"data": "synthetic PaySim-shaped: shipped random split + 3 fresh draws (seeds 101-103)",
           "test_frauds": int(yte.sum()), "fresh_rows": int(len(yfresh)), "fresh_frauds": int(yfresh.sum()),
           "variants": {k: v for k, v in variants.items()}, "rows": df.to_dict(orient="records"),
           "summary": summary, "paired_differences_vs_full": diffs, "full_model_test_ci": ci_full,
           "runtime_s": round(time.time() - t0, 1)}
    path = write("decision_time", out)
    print(df.groupby("variant")[["val_pr_auc", "test_pr_auc", "test_recall", "fresh_pr_auc", "fresh_recall",
                                 "fresh_precision"]].mean().round(4).to_string())
    for name, per in diffs.items():
        for r in per:
            print(name, r["seed"], "test dPR-AUC", np.round(r["test"]["pr_auc"]["ci95"], 3),
                  "fresh dPR-AUC", np.round(r["fresh"]["pr_auc"]["ci95"], 3),
                  "fresh drecall", np.round(r["fresh"]["recall"]["ci95"], 3))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
