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


DROP_BEFORE_SCORING = (config.TARGET, "attack_group", *config.LEAKAGE_COLS)


def matrix(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Engineered feature matrix for `df`, aligned to the columns the bundle's model was trained on.

    Labels, leakage columns and attack bookkeeping are dropped first, missing one-hot columns are filled with 0 and
    everything is cast to float. Every module that scores raw rows goes through this function, so there is one
    definition of "the model's input"."""
    X, _ = to_matrix(engineer(df.drop(columns=[c for c in DROP_BEFORE_SCORING if c in df.columns])))
    return X.reindex(columns=bundle["columns"], fill_value=0).astype(float)


def proba(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    """Raw fraud probability for raw rows."""
    return bundle["model"].predict_proba(matrix(bundle, df))[:, 1]


def to_matrix(df: pd.DataFrame):
    """One-hot `type`, return (X, y) with y None if the target is absent."""
    X = pd.get_dummies(df, columns=["type"], dtype="int8")
    y = None
    if config.TARGET in X.columns:
        y = X.pop(config.TARGET)
    return X, y
