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
    """Append `{prefix}_prior_*` columns; uses only rows with a strictly smaller `step`.

    The prior amount is a running sum *within* each account. It used to be the difference of two entries of one
    cumulative sum over every account, so its rounding error grew with the whole file's turnover and the value of a
    row depended, in its last bits, on other accounts' rows, later ones included: truncating the file after a step
    changed 2,299 of the 9,532 earlier rows (by up to 7e-8 on the synthetic file; up to 0.125 when another account
    moves 1e15). Counts were always exact.

    The sort key combines the account code with the step's dense rank, not the raw step, so it cannot overflow int64
    however large a step is (a raw-step key wrapped around for steps near 2**62 and made unrelated accounts share
    history, finding SEC-03b); for ordinary data the order, and so every value, is unchanged."""
    out = df.copy()
    codes, _ = pd.factorize(out[account_col].astype(str))
    codes = codes.astype(np.int64)
    step = out["step"].to_numpy(dtype=np.int64)
    amount = out["amount"].to_numpy(dtype=np.float64)
    steps_sorted, rank = np.unique(step, return_inverse=True)  # dense rank keeps the order of step
    width = len(steps_sorted) + 1
    key = codes * width + rank.astype(np.int64)
    order = np.argsort(key, kind="stable")
    skey, samount = key[order], amount[order]
    # inclusive running total of each account's own rows, in (step, file) order; no other account enters the sum
    cum_within = pd.Series(samount).groupby(codes[order], sort=False).cumsum().to_numpy()

    group_start = np.searchsorted(skey, codes * width, side="left")
    before_now = np.searchsorted(skey, key, side="left")  # rows of this account with step < current step
    window_start = np.searchsorted(steps_sorted, np.maximum(step - window, 0), side="left")  # first step in window
    before_window = np.searchsorted(skey, codes * width + window_start, side="left")

    out[f"{prefix}_prior_txns"] = before_now - group_start
    has_prior = before_now > group_start
    out[f"{prefix}_prior_amount"] = np.where(has_prior, cum_within[np.maximum(before_now - 1, 0)], 0.0)
    out[f"{prefix}_prior_txns_{window}h"] = before_now - before_window
    return out


def add_account_history(df: pd.DataFrame) -> pd.DataFrame:
    """Destination and origin history. Idempotent: skips columns that already exist."""
    out = df
    for col, prefix in (("nameDest", "dest"), ("nameOrig", "orig")):
        if col in out.columns and not all(c in out.columns for c in history_columns(prefix)):
            out = add_history(out, col, prefix)
    return out
