"""The benchmark's native PaySim features (`benchmark.features._native_paysim`), computed without copying the frame.

`_native_paysim` runs the main pipeline's `features.engineer()`, which copies the whole frame several times; on the
6,362,620-row PaySim file that does not fit the memory budget of one process here. This module returns the same
26 columns (same names, same values, same sorted order):

1. `compact(df, keep)` pulls out the arrays the features need: the history inputs (step, amount, account codes) for
   every row, everything else only for the `keep` rows. The caller can then delete the canonical frame.
2. `native_from_compact(c)` computes account history over *all* rows (any type), exactly as
   `sequence.add_history` does (same operations in the same order, so the floating-point sums are bit-identical),
   and the remaining engineered columns for the `keep` rows.

`tests/test_sprint_datasets.py` checks that the result equals `features.native(df, registry.get("paysim"))`.
"""

import numpy as np
import pandas as pd

from fraud_detection import sequence

TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
BALANCE_ERRORS = ("errorBalanceOrig", "errorBalanceDest", "deltaOrig", "deltaDest", "origEmptiedOut")  # ablation.py
BALANCE_FEATURES = ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "errorBalanceOrig",
                    "errorBalanceDest", "deltaOrig", "deltaDest", "amountToOrigBalance", "origEmptiedOut")


def compact(df: pd.DataFrame, keep: np.ndarray | None = None) -> dict:
    keep = np.arange(len(df)) if keep is None else np.asarray(keep)
    c = {"keep": keep, "step": df["raw__step"].to_numpy().astype(np.int64),
         "amount": df["amount"].to_numpy(dtype=np.float64)}
    for account, name in (("dst_id", "dest"), ("src_id", "orig")):
        c[f"{name}_codes"] = pd.factorize(df[account].astype(str))[0].astype(np.int32)  # add_history()'s codes
    for col in ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        c[col] = df[f"raw__{col}"].to_numpy(dtype=np.float64)[keep]
    c["type_code"] = pd.Categorical(df["raw__type"].iloc[keep], categories=TYPES).codes  # no 6M Python strings
    c["dest_is_merchant"] = df["dst_id"].iloc[keep].astype(str).str.startswith("M").to_numpy(dtype=np.float64)
    c["label"] = df["label"].to_numpy()[keep]
    return c


def _history(codes: np.ndarray, step: np.ndarray, amount: np.ndarray, window: int):
    """`sequence.add_history`, line for line, on precomputed account codes."""
    big = int(step.max()) + 2
    key = codes.astype(np.int64) * big + step
    order = np.argsort(key, kind="stable")
    skey, samount = key[order], amount[order]
    cum = np.concatenate([[0.0], np.cumsum(samount)])
    group_start = np.searchsorted(skey, codes.astype(np.int64) * big, side="left")
    before_now = np.searchsorted(skey, key, side="left")
    before_window = np.searchsorted(skey, codes.astype(np.int64) * big + np.maximum(step - window, 0), side="left")
    return before_now - group_start, cum[before_now] - cum[group_start], before_now - before_window


def native_from_compact(c: dict) -> pd.DataFrame:
    keep = c["keep"]
    cols: dict[str, np.ndarray] = {}
    for name in ("dest", "orig"):
        n, s, w = _history(c[f"{name}_codes"], c["step"], c["amount"], sequence.WINDOW)
        n_col, s_col, w_col = sequence.history_columns(name)
        cols[n_col], cols[s_col], cols[w_col] = (v[keep].astype(np.float64) for v in (n, s, w))
        del n, s, w
    a, step = c["amount"][keep], c["step"][keep]
    ob_o, nb_o, ob_d, nb_d = c["oldbalanceOrg"], c["newbalanceOrig"], c["oldbalanceDest"], c["newbalanceDest"]
    cols.update({"amount": a, "oldbalanceOrg": ob_o, "newbalanceOrig": nb_o, "oldbalanceDest": ob_d,
                 "newbalanceDest": nb_d, "errorBalanceOrig": nb_o + a - ob_o, "errorBalanceDest": ob_d + a - nb_d,
                 "deltaOrig": ob_o - nb_o, "deltaDest": nb_d - ob_d, "amountToOrigBalance": a / (ob_o + 1.0),
                 "logAmount": np.log1p(a), "hourOfDay": (step % 24).astype(np.float64),
                 "origEmptiedOut": ((nb_o == 0) & (ob_o > 0)).astype(np.float64),
                 "destIsMerchant": c["dest_is_merchant"],
                 "destIsNew": (cols["dest_prior_txns"] == 0).astype(np.float64)})
    for i, t in enumerate(TYPES):
        cols[f"type_{t}"] = (c["type_code"] == i).astype(np.float64)
    return pd.DataFrame({k: cols[k] for k in sorted(cols)})


def native_paysim_matrix(df: pd.DataFrame, rows: np.ndarray | None = None) -> pd.DataFrame:
    X = native_from_compact(compact(df, rows))
    X.index = df.index[np.arange(len(df)) if rows is None else np.asarray(rows)]
    return X
