"""Leakage-safe account history features.

For every transaction we count what the same account has done strictly before it in time: number of prior
transactions, prior amount, and prior transactions inside a trailing window. Everything is computed on a
time-sorted frame using only rows with an earlier `step`, so no feature can see the future and nothing is
derived from labels. Fully vectorised with searchsorted on a (account, step) key so 6M rows take seconds.

In PaySim origin accounts are almost all unique, but destination accounts repeat: mule accounts receive
from many victims. So the destination history is where the signal is.

At inference time these features need a feature store that knows each account's past. `engineer()` computes
them within the batch it is given, which is exact for training (full history) and conservative for a lone
transaction (no history = treated as a new account).
"""

import numpy as np
import pandas as pd

WINDOW = 24  # steps (hours)


def history_columns(prefix: str) -> list[str]:
    return [f"{prefix}_prior_txns", f"{prefix}_prior_amount", f"{prefix}_prior_txns_{WINDOW}h"]


def add_history(df: pd.DataFrame, account_col: str, prefix: str, window: int = WINDOW) -> pd.DataFrame:
    """Append `{prefix}_prior_*` columns; uses only rows with a strictly smaller `step`."""
    out = df.copy()
    codes, _ = pd.factorize(out[account_col].astype(str))
    step = out["step"].to_numpy(dtype=np.int64)
    amount = out["amount"].to_numpy(dtype=np.float64)
    big = int(step.max()) + 2
    key = codes.astype(np.int64) * big + step
    order = np.argsort(key, kind="stable")
    skey, samount = key[order], amount[order]
    cum = np.concatenate([[0.0], np.cumsum(samount)])

    group_start = np.searchsorted(skey, codes.astype(np.int64) * big, side="left")
    before_now = np.searchsorted(skey, key, side="left")  # rows of this account with step < current step
    before_window = np.searchsorted(skey, codes.astype(np.int64) * big + np.maximum(step - window, 0), side="left")

    out[f"{prefix}_prior_txns"] = before_now - group_start
    out[f"{prefix}_prior_amount"] = cum[before_now] - cum[group_start]
    out[f"{prefix}_prior_txns_{window}h"] = before_now - before_window
    return out


def add_account_history(df: pd.DataFrame) -> pd.DataFrame:
    """Destination and origin history. Idempotent: skips columns that already exist."""
    out = df
    for col, prefix in (("nameDest", "dest"), ("nameOrig", "orig")):
        if col in out.columns and not all(c in out.columns for c in history_columns(prefix)):
            out = add_history(out, col, prefix)
    return out
