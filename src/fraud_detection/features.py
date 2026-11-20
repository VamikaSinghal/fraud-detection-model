"""Feature engineering. Every function is pure so it can be unit-tested on tiny frames."""

import numpy as np
import pandas as pd

from fraud_detection import config


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add balance-error, ratio, time and destination features. Drops ID columns."""
    out = df.copy()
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
    out = out.drop(columns=[c for c in config.ID_COLS if c in out.columns])
    return out


def to_matrix(df: pd.DataFrame):
    """One-hot `type`, return (X, y) with y None if the target is absent."""
    X = pd.get_dummies(df, columns=["type"], dtype="int8")
    y = None
    if config.TARGET in X.columns:
        y = X.pop(config.TARGET)
    return X, y
