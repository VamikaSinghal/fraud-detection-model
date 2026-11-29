"""Quick probes of the fairness / threshold code paths on the shipped artifacts (sprint a09-fairness).

Synthetic PaySim-shaped data only. Prints: whether threshold_for_fpr meets its own contract, the validation FPR the
capped policy actually reaches per type, the amount-quintile and origin-median edges on each split (AUD-37), how many
test rows change band between test-derived and train-derived edges, and the legit / fraud counts per group.

    $PY scripts/sprint/a09-fairness/probe_contracts.py
"""

import joblib
import numpy as np
import pandas as pd

from fraud_detection import config, fairness, thresholds
from fraud_detection.features import proba


def main():
    p = np.linspace(0, 1, 101)
    t = thresholds.threshold_for_fpr(p, 0.10)
    print(f"linspace(0,1,101) target 0.10: threshold {t!r} flags {(p >= t).sum()} of 101 = FPR {(p >= t).mean():.4f}")

    b = joblib.load(config.MODELS_DIR / "best.joblib")
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet").reset_index(drop=True)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    pv = proba(b, val)
    pols = thresholds.policies(val, pv, "type")
    y = val[config.TARGET].to_numpy()
    g = val["type"].astype(str).to_numpy()
    gf = pols["_global_fpr"]
    print(f"global threshold {pols['global']['__all__']:.4f}, validation FPR {gf:.6f}")
    for k in ("TRANSFER", "CASH_OUT"):
        m = (g == k) & (y == 0)
        thr = thresholds.threshold_for_fpr(pv[m], gf)
        print(f"  {k}: legit {m.sum()}, allowed FPs floor(target*n) = {int(np.floor(gf * m.sum()))}, "
              f"flagged at the returned cap {int((pv[m] >= thr).sum())}, FPR {(pv[m] >= thr).mean():.6f}, "
              f"frauds {int(((g == k) & (y == 1)).sum())}, cap {pols['capped_fpr'][k]:.4f}")

    tr = pd.read_parquet(config.PROCESSED_DIR / "train.parquet", columns=["amount", "oldbalanceOrg", "isFraud"])
    for name, d in (("train", tr), ("val", val), ("test", test)):
        q = np.quantile(d["amount"], [0.2, 0.4, 0.6, 0.8]).round(2)
        med = d.loc[d.oldbalanceOrg > 0, "oldbalanceOrg"].median()
        print(f"{name}: amount quintile edges {q}, origin median {med:.2f}")
    e_tr = np.quantile(tr["amount"], [0.2, 0.4, 0.6, 0.8])
    q_test = pd.qcut(test["amount"], 5, labels=False).to_numpy()
    q_train = np.searchsorted(e_tr, test["amount"].to_numpy(), side="left")
    moved = q_test != q_train
    print(f"test rows whose amount band differs (test-derived vs train-derived edges): {int(moved.sum())}, "
          f"frauds among them {int((moved & (test.isFraud.to_numpy() == 1)).sum())}")
    e_val = np.quantile(val["amount"], [0.2, 0.4, 0.6, 0.8])
    q_val_edges = np.searchsorted(e_val, test["amount"].to_numpy(), side="left")
    print(f"test rows whose band differs (test-derived vs validation-derived edges, the threshold-policy case): "
          f"{int((q_test != q_val_edges).sum())}")

    for seg, fn in fairness.SEGMENTS.items():
        for name, d in (("val", val), ("test", test)):
            gg = fn(d).astype(str).to_numpy()
            yy = d[config.TARGET].to_numpy()
            cnt = {k: (int(((gg == k) & (yy == 0)).sum()), int(((gg == k) & (yy == 1)).sum())) for k in pd.unique(gg)}
            print(f"{seg} {name} (legit, fraud): {cnt}")


if __name__ == "__main__":
    main()
