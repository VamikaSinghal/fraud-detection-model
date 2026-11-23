"""Feature engineering. Every function is pure so it can be unit-tested on tiny frames."""

import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.sequence import add_account_history


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add balance-error, ratio, time, destination and account-history features. Drops ID columns."""
    out = add_account_history(df.copy())
    out["errorBalanceOrig"] = out["newbalanceOrig"] + out["amount"] - out["oldbalanceOrg"]
    out["errorBalanceDest"] = out["oldbalanceDest"] + out["amount"] - out["newbalanceDest"]
    out["deltaOrig"] = out["oldbalanceOrg"] - out["newbalanceOrig"]
    out["deltaDest"] = out["newbalanceDest"] - out["oldbalanceDest"]
    out["amountToOrigBalance"] = out["amount"] / (out["oldbalanceOrg"] + 1.0)
    out["logAmount"] = np.log1p(out["amount"])
    out["hourOfDay"] = out["step"] % 24
    out["dayOfMonth"] = out["step"] // 24
    out["origEmptiedOut"] = (out["newbalanceOrig"] == 0) & (out["oldbalanceOrg"] > 0)
    out["destIsMerchant"] = out["nameDest"].astype(str).str.startswith("M")
    if "dest_prior_txns" in out.columns:
        out["destIsNew"] = out["dest_prior_txns"] == 0
    out = out.drop(columns=[c for c in config.ID_COLS if c in out.columns])
    return out


def to_matrix(df: pd.DataFrame):
    """One-hot `type`, return (X, y) with y None if the target is absent."""
    X = pd.get_dummies(df, columns=["type"], dtype="int8")
    y = None
    if config.TARGET in X.columns:
        y = X.pop(config.TARGET)
    return X, y
