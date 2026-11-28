"""Check 1: can any feature of a row depend on later rows, on same-step rows, or on labels?

Data: the shipped SYNTHETIC CSV (data/raw/synthetic.csv, 300,000 rows).

1. Truncation: features of every row with step <= c computed on the file truncated after c must equal the features
   computed on the full file, for every engineered column (not only the history columns).
2. Future perturbation: rewrite every row after c (amounts, balances, destinations, labels) and recompute; rows up to
   c must not move.
3. Label independence: permute the label column; no feature may change.
4. Brute-force oracle for the history counts on a random sample of rows (independent re-implementation).
5. The shipped parquet splits carry exactly the history a recomputation gives.
6. Ties: how many rows share (account, step) with another row, how many would change if ties were broken by file
   order, whether file order is label-correlated, and whether fraud rows come in TRANSFER -> CASH_OUT chains.

    $PY scripts/sprint/a01-methodology/exp_history.py
"""

import sys
import time

import numpy as np
import pandas as pd
from common import load_splits, write
from sklearn.metrics import roc_auc_score

from fraud_detection import config, data
from fraud_detection.features import engineer
from fraud_detection.sequence import WINDOW, add_account_history

RAW = config.RAW_DIR / "synthetic.csv"
CUTOFFS = (24, 100, 250, 372, 500, 650, 742)


def features(raw: pd.DataFrame) -> pd.DataFrame:
    """Exactly the pipeline: history on the whole (possibly truncated) file, then engineer()."""
    return engineer(add_account_history(raw)).drop(columns=[config.TARGET])


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Rows of b (index subset of a) against the same rows of a; exact equality per column."""
    a = a.loc[b.index, b.columns]
    diff = {}
    for c in b.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        if x.dtype.kind in "fc":
            bad = ~((x == y) | (np.isnan(x) & np.isnan(y)))
        else:
            bad = x != y
        if bad.any():
            diff[c] = int(bad.sum())
    return diff


def brute_force_history(raw: pd.DataFrame, rows: np.ndarray, col: str) -> pd.DataFrame:
    by_acct = {k: g for k, g in raw.groupby(col, sort=False)}
    out = []
    for i in rows:
        r = raw.loc[i]; g = by_acct[r[col]]
        earlier = g[g.step < r.step]
        out.append({"i": i, "n": len(earlier), "amt": float(earlier.amount.sum()),
                    "n24": int(((earlier.step >= max(r.step - WINDOW, 0)) & (earlier.step < r.step)).sum())})
    return pd.DataFrame(out).set_index("i")


def file_order_history(raw: pd.DataFrame, col: str) -> np.ndarray:
    """Alternative (wrong) tie rule: a same-step row counts as earlier if it comes earlier in the file."""
    key = raw[[col, "step"]].copy(); key["pos"] = np.arange(len(raw))
    key = key.sort_values([col, "step", "pos"], kind="stable")
    n_before = key.groupby(col, sort=False).cumcount().to_numpy()
    out = np.empty(len(raw), dtype=np.int64); out[key.pos.to_numpy()] = n_before
    return out


def main():
    t0 = time.time()
    raw = data.load_raw(RAW)
    raw = raw.drop(columns=config.LEAKAGE_COLS)
    full = features(raw)
    res = {"data": "synthetic PaySim-shaped (data/raw/synthetic.csv)", "rows": len(raw),
           "frauds": int(raw[config.TARGET].sum()), "feature_columns": list(full.columns)}

    # 1. truncation
    trunc = {}
    for c in CUTOFFS:
        part = features(raw[raw.step <= c])
        trunc[str(c)] = {"rows_checked": int(len(part)), "columns_with_differences": compare(full, part)}
    res["truncation"] = trunc

    # 2. rewrite the future
    rng = np.random.default_rng(7)
    pert = {}
    for c in (100, 372, 650):
        fut = raw.copy(); m = fut.step > c
        for col in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
            fut.loc[m, col] = rng.permutation(fut.loc[m, col].to_numpy()) * rng.uniform(0.1, 10, m.sum())
        fut.loc[m, "nameDest"] = rng.choice(raw.nameDest.to_numpy(), m.sum())  # future rows hit past destinations
        fut.loc[m, config.TARGET] = rng.integers(0, 2, m.sum()).astype("int8")
        got = features(fut)
        keep = raw.index[raw.step <= c]
        pert[str(c)] = {"rows_checked": int(len(keep)),
                        "columns_with_differences": compare(full, got.loc[keep])}
    res["future_rewrite"] = pert

    # 3. labels
    shuffled = raw.copy(); shuffled[config.TARGET] = rng.permutation(shuffled[config.TARGET].to_numpy())
    res["label_permutation_columns_with_differences"] = compare(full, features(shuffled))

    # 4. brute force oracle
    hist = add_account_history(raw)
    sample = rng.choice(len(raw), 1500, replace=False)
    frauds = np.flatnonzero(raw[config.TARGET].to_numpy() == 1)
    sample = np.unique(np.r_[sample, frauds])  # every fraud row too
    bf = {}
    for col, prefix in (("nameDest", "dest"), ("nameOrig", "orig")):
        ref = brute_force_history(raw, sample, col)
        h = hist.loc[sample]
        bf[prefix] = {"rows": int(len(sample)),
                      "mismatch_prior_txns": int((ref.n.to_numpy() != h[f"{prefix}_prior_txns"].to_numpy()).sum()),
                      "mismatch_prior_amount": int((~np.isclose(ref.amt.to_numpy(), h[f"{prefix}_prior_amount"]
                                                                .to_numpy(), rtol=0, atol=1e-6)).sum()),
                      "mismatch_prior_txns_24h": int((ref.n24.to_numpy()
                                                      != h[f"{prefix}_prior_txns_{WINDOW}h"].to_numpy()).sum())}
    res["brute_force_oracle"] = bf

    # 5. shipped splits
    tr, va, te = load_splits()
    shipped = pd.concat([tr, va, te], ignore_index=True)
    key = ["step", "nameOrig", "nameDest", "amount"]
    merged = shipped.merge(hist.reset_index(drop=True), on=key, suffixes=("", "_re"), how="left", validate="1:1")
    hcols = [c for c in hist.columns if "_prior_" in c]
    res["shipped_splits_match_recomputed_history"] = {
        "rows": int(len(merged)), "unmatched": int(merged[hcols[0] + "_re"].isna().sum()),
        "columns_with_differences": {c: int((merged[c] != merged[c + "_re"]).sum()) for c in hcols
                                     if (merged[c] != merged[c + "_re"]).any()}}

    # 6. ties
    y = raw[config.TARGET].to_numpy()
    ties = {}
    for col, prefix in (("nameDest", "dest"), ("nameOrig", "orig")):
        size = raw.groupby([col, "step"])[config.TARGET].transform("size").to_numpy()
        alt = file_order_history(raw, col)
        changed = alt != hist[f"{prefix}_prior_txns"].to_numpy()
        ties[prefix] = {"rows_sharing_account_and_step": int((size > 1).sum()),
                        "fraud_rows_sharing_account_and_step": int(((size > 1) & (y == 1)).sum()),
                        "rows_changed_by_file_order_tie_rule": int(changed.sum()),
                        "fraud_rows_changed_by_file_order_tie_rule": int((changed & (y == 1)).sum())}
    pos = np.arange(len(raw))
    ties["file_position_vs_label_auc"] = float(roc_auc_score(y, pos))
    ties["step_vs_label_auc"] = float(roc_auc_score(y, raw.step.to_numpy()))
    f = raw[y == 1]
    tr_ = f[f.type == "TRANSFER"]; co = f[f.type == "CASH_OUT"]
    chain = co.merge(tr_, on=["amount"], suffixes=("_co", "_tr"))
    ties["fraud_cash_out_with_equal_amount_fraud_transfer"] = int(len(chain))
    ties["fraud_cash_out_whose_origin_received_a_fraud_transfer"] = int(co.nameOrig.isin(tr_.nameDest).sum())
    res["ties"] = ties
    res["runtime_s"] = round(time.time() - t0, 1)
    path = write("history_causality", res)
    print(pd.Series({k: v for k, v in res.items() if k not in ("feature_columns",)}).to_string())
    print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
