"""Check 6: exact and near duplicates between the shipped train and test splits.

The earlier audit (E07) hashed full feature vectors, time and history included, so two rows with identical content at
different times did not count. Here:

- content duplicates: identical (type, amount, four balances), ignoring ids, time and history;
- feature duplicates: identical engineered vectors with and without the time columns;
- near duplicates of frauds: nearest training fraud for every test fraud in a standardized space of the
  transaction's content (log money columns and type), compared with the same distance for frauds from fresh draws
  (new data that cannot share rows with training) and for validation frauds. If test frauds sat unusually close to
  training frauds, their nearest-neighbour distances would be smaller than the fresh ones.

SYNTHETIC data only.

    $PY scripts/sprint/a01-methodology/exp_duplicates.py
"""

import sys
import time

import joblib
import numpy as np
import pandas as pd
from common import fresh_draw, load_splits, matrix, write
from scipy import stats
from sklearn.neighbors import NearestNeighbors

from fraud_detection import config

CONTENT = ["type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
MONEY = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
TIME = ["step", "dayOfMonth", "hourOfDay"]


def key(df: pd.DataFrame, cols) -> pd.Series:
    return pd.util.hash_pandas_object(df[cols].astype({c: str for c in cols if c == "type"}), index=False)


def content_space(df: pd.DataFrame) -> np.ndarray:
    z = np.log1p(df[MONEY].to_numpy(dtype=float))
    t = pd.get_dummies(df["type"].astype(str)).reindex(columns=sorted(["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT",
                                                                       "TRANSFER"]), fill_value=0).to_numpy(float)
    return np.c_[z, t * 3.0]


def main():
    t0 = time.time()
    tr, va, te = load_splits()
    y_tr, y_te = tr[config.TARGET].to_numpy(), te[config.TARGET].to_numpy()
    out = {"data": "synthetic PaySim-shaped, shipped random split"}
    ktr = set(key(tr, CONTENT)); kte = key(te, CONTENT)
    dup = kte.isin(ktr).to_numpy()
    out["content_duplicates"] = {"test_rows_with_identical_train_content": int(dup.sum()),
                                 "of_which_frauds": int((dup & (y_te == 1)).sum()),
                                 "share": float(dup.mean()),
                                 "label_disagreements": None}
    # do duplicated contents carry the same label?
    lab = pd.Series(y_tr, index=key(tr, CONTENT).to_numpy()).groupby(level=0).agg(["min", "max"])
    kd = kte[dup]
    out["content_duplicates"]["label_disagreements"] = int(
        sum(1 for k_, yy in zip(kd.to_numpy(), y_te[dup], strict=True) if not lab.loc[k_, "min"] == yy == lab.loc[
            k_, "max"]))
    zero = (te.oldbalanceOrg == 0) & te.type.astype(str).isin(["PAYMENT", "DEBIT"])
    out["content_duplicates"]["share_among_zero_balance_merchant_payments"] = float(dup[zero.to_numpy()].mean())
    c = joblib.load(config.MODELS_DIR / "best.joblib")["columns"]
    (Xtr, _), (Xte, _) = matrix(tr, c), matrix(te, c)
    for label, cols in (("all_features", c), ("without_time", [x for x in c if x not in TIME])):
        a = pd.util.hash_pandas_object(Xtr[cols].round(6), index=False)
        b = pd.util.hash_pandas_object(Xte[cols].round(6), index=False)
        d = b.isin(set(a)).to_numpy()
        out[f"feature_duplicates_{label}"] = {"test_rows": int(d.sum()),
                                              "of_which_frauds": int((d & (y_te == 1)).sum())}

    # near duplicates for frauds
    ftr = content_space(tr[y_tr == 1])
    nn = NearestNeighbors(n_neighbors=1).fit(ftr)
    d_test = nn.kneighbors(content_space(te[y_te == 1]))[0][:, 0]
    d_val = nn.kneighbors(content_space(va[va[config.TARGET] == 1]))[0][:, 0]
    fresh = pd.concat([fresh_draw(s) for s in (101, 102, 103)], ignore_index=True)
    d_fresh = nn.kneighbors(content_space(fresh[fresh[config.TARGET] == 1]))[0][:, 0]
    d_self = NearestNeighbors(n_neighbors=2).fit(ftr).kneighbors(ftr)[0][:, 1]  # leave-one-out within train
    q = lambda v: {"n": int(len(v)), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),  # noqa: E731
                   "min": float(v.min()), "share_below_0.05": float((v < 0.05).mean())}
    out["fraud_nearest_train_fraud_distance"] = {
        "test": q(d_test), "val": q(d_val), "fresh_draws": q(d_fresh), "train_leave_one_out": q(d_self),
        "mannwhitney_test_vs_fresh_p": float(stats.mannwhitneyu(d_test, d_fresh).pvalue),
        "ks_test_vs_fresh_p": float(stats.ks_2samp(d_test, d_fresh).pvalue)}
    out["runtime_s"] = round(time.time() - t0, 1)
    print(pd.Series(out).to_string())
    print("wrote", write("duplicates", out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
