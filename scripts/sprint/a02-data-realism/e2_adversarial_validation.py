"""E2. Adversarial validation: can a classifier tell the evaluation rows from the training rows?

    $PY scripts/sprint/a02-data-realism/e2_adversarial_validation.py

A classifier is trained to separate two sets of rows (label 1 = the later or held-out set). Out-of-fold ROC-AUC
near 0.5 means the two sets are exchangeable (an i.i.d. split); a deployed model never sees an i.i.d. future.
Each AUC is the mean over 5 stratified folds with the fold standard deviation; the larger set is subsampled to the
size of the smaller one (AUC does not depend on the class ratio).

Synthetic PaySim-shaped data (default and harder generator, seed 42):
- random split: train vs test rows of the project's stratified split;
- temporal: earliest 70% of steps vs last 15% (drift.temporal_split), with (a) all model features, (b) without the
  absolute time index, (c) also without cumulative history counts (the stationary feature set), (d) only cumulative
  history.
Real anonymized data (ULB credit card, via fraud_detection.benchmark.loaders.load, read-only, no download):
- random stratified 70/15/15 split (seed 42): train vs test;
- temporal: earliest 70% of `Time` vs last 15%, on V1-V28 + Amount (no time).
Writes experiments/results/a02-data-realism/e2_adversarial_validation.json.
"""

import time

import common as C
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from fraud_detection import drift

N_MAX = 40_000  # rows per side


def av_auc(A: pd.DataFrame, B: pd.DataFrame, cols, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = min(len(A), len(B), N_MAX)
    a = A.iloc[rng.choice(len(A), n, replace=False)][cols]
    b = B.iloc[rng.choice(len(B), n, replace=False)][cols]
    X = pd.concat([a, b], ignore_index=True).astype(float).to_numpy()
    y = np.r_[np.zeros(n), np.ones(n)]
    oof = np.zeros(len(y))
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        m = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False,
                                           random_state=seed).fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        aucs.append(roc_auc_score(y[te], oof[te]))
    return {"auc": float(np.mean(aucs)), "fold_sd": float(np.std(aucs)), "oof_auc": float(roc_auc_score(y, oof)),
            "n_per_side": int(n), "n_features": len(cols)}


def synthetic(variant: str, seed: int = 42) -> dict:
    full, tr, va, te = C.splits(variant, seed)
    (Xtr, _), (Xte, _) = C.matrices(tr, te)
    cols = list(Xtr.columns)
    out = {"random_split_train_vs_test": av_auc(Xtr, Xte, cols)}
    early, _, late = drift.temporal_split(full)
    (Xe, _), (Xl, _) = C.matrices(early, late)
    Xl = Xl.reindex(columns=Xe.columns, fill_value=0)
    allc = list(Xe.columns)
    no_time = [c for c in allc if c not in drift.TIME_INDEX_FEATURES]
    stationary = [c for c in allc if c not in drift.EXPECTED_SHIFT]
    cumulative = [c for c in allc if c in drift.CUMULATIVE_FEATURES]
    out["temporal_all_features"] = av_auc(Xe, Xl, allc)
    out["temporal_without_time_index"] = av_auc(Xe, Xl, no_time)
    out["temporal_stationary_features"] = av_auc(Xe, Xl, stationary)
    out["temporal_only_cumulative_history"] = av_auc(Xe, Xl, cumulative)
    out["temporal_frauds_stationary_features"] = av_auc(Xe[early.isFraud.to_numpy() == 1],
                                                        Xl[late.isFraud.to_numpy() == 1], stationary)
    return out


def ulb() -> dict:
    from fraud_detection.benchmark.loaders import load

    df = load("ulb_creditcard")
    v = [f"raw__V{i}" for i in range(1, 29)] + ["amount"]
    tr, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=42)
    _, te = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=42)
    out = {"rows": int(len(df)), "frauds": int(df["label"].sum()),
           "random_split_train_vs_test": av_auc(tr, te, v)}
    q70, q85 = df["event_time"].quantile([0.70, 0.85])
    early, late = df[df.event_time <= q70], df[df.event_time > q85]
    out["temporal_v_amount"] = av_auc(early, late, v)
    out["temporal_amount_only"] = av_auc(early, late, ["amount"])
    out["temporal_frauds_v_amount"] = av_auc(early[early.label == 1], late[late.label == 1], v)
    out["temporal_split_seconds"] = [float(q70), float(q85)]
    return out


def main():
    t0 = time.time()
    res = {"method": "5-fold out-of-fold ROC-AUC of a HistGradientBoosting separating the two row sets; "
                     f"each side subsampled to at most {N_MAX:,} rows",
           "synthetic_default_seed42": synthetic("default"), "synthetic_harder_seed42": synthetic("harder")}
    try:
        res["ulb_creditcard_real_anonymized"] = ulb()
    except Exception as e:  # noqa: BLE001 - the dataset is optional (a symlink to the main checkout)
        res["ulb_creditcard_real_anonymized"] = {"error": f"{type(e).__name__}: {e}"}
    res["seconds"] = round(time.time() - t0, 1)
    path = C.save("e2_adversarial_validation.json", res)
    for k, v in res.items():
        if isinstance(v, dict):
            print(k)
            for kk, vv in v.items():
                if isinstance(vv, dict) and "auc" in vv:
                    print(f"  {kk:42s} AUC {vv['auc']:.4f} +/- {vv['fold_sd']:.4f} (n/side {vv['n_per_side']})")
    print(f"wrote {path} in {res['seconds']}s")


if __name__ == "__main__":
    main()
