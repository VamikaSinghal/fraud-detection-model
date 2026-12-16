"""Shared harness for the data-realism audit (docs/data_realism_audit.md).

Rebuilds the documented pipeline in memory for any generator variant and seed, without touching data/ or models/:
synth.generate -> the dtypes of data.load_raw -> drop isFlaggedFraud -> account history on the full file -> the
stratified 70/15/15 split of data.split -> features.engineer/to_matrix -> HistGradientBoosting with the tuned
parameters in models/tuned_params.json -> cost threshold tuned on validation. For variant 'default' and seed 42 it
reproduces data/processed/*.parquet and the shipped test PR-AUC 0.8887 exactly (checked by repro_check.py).

All results are on SYNTHETIC PaySim-shaped data unless a function says otherwise.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from fraud_detection import config, data, synth  # noqa: E402
from fraud_detection.evaluate import tune_threshold  # noqa: E402
from fraud_detection.features import engineer, to_matrix  # noqa: E402
from fraud_detection.sequence import add_account_history  # noqa: E402

RESULTS = ROOT / "experiments" / "results" / "a02-data-realism"
ROWS, FRAUD_RATE = 300_000, 0.0013
SEEDS = (42, 43, 44)
VARIANTS = ("default", "consistent", "harder")
DTYPES = {"step": "int32", "type": "category", "amount": "float64", "oldbalanceOrg": "float64",
          "newbalanceOrig": "float64", "oldbalanceDest": "float64", "newbalanceDest": "float64",
          "isFraud": "int8", "isFlaggedFraud": "int8"}
TUNED = json.loads((ROOT / "models" / "tuned_params.json").read_text())["hist_gradient_boosting"] \
    if (ROOT / "models" / "tuned_params.json").exists() else \
    {"l2_regularization": 0.1, "learning_rate": 0.05, "max_iter": 1000, "max_leaf_nodes": 15, "min_samples_leaf": 10}

# bookkeeping columns: recorded after the transaction posts (the PaySim data card says not to use the balances)
POST_TRANSACTION = ["newbalanceOrig", "newbalanceDest", "errorBalanceOrig", "errorBalanceDest", "deltaOrig",
                    "deltaDest", "origEmptiedOut"]
ALL_BALANCE = POST_TRANSACTION + ["oldbalanceOrg", "oldbalanceDest", "amountToOrigBalance"]


def raw(variant: str = "default", seed: int = config.SEED, rows: int = ROWS, fraud_rate: float = FRAUD_RATE):
    """Generator output with the dtypes data.load_raw would give after a CSV round trip (floats round-trip)."""
    df = synth.generate(rows, fraud_rate, seed, realism=variant)
    return df.astype({k: v for k, v in DTYPES.items() if k in df.columns})


def prepared(variant: str = "default", seed: int = config.SEED, history: bool = True, **kw) -> pd.DataFrame:
    """What data.main writes before splitting: leakage column dropped, history on the full file."""
    df = raw(variant, seed, **kw).drop(columns=config.LEAKAGE_COLS)
    return add_account_history(df) if history else df


def splits(variant: str = "default", seed: int = config.SEED, **kw):
    """(full, train, val, test) raw frames with the project's stratified random split (seeded like the generator)."""
    full = prepared(variant, seed, **kw)
    tr, va, te = data.split(full, seed=seed)
    return full, tr, va, te


def matrices(*frames):
    out = []
    cols = None
    for f in frames:
        X, y = to_matrix(engineer(f))
        cols = list(X.columns) if cols is None else cols
        out.append((X.reindex(columns=cols, fill_value=0).astype(float), y.to_numpy()))
    return out


def hgb(seed: int = config.SEED, **overrides) -> HistGradientBoostingClassifier:
    params = {"learning_rate": 0.1, "max_iter": 1000, "max_leaf_nodes": 63, "class_weight": "balanced",
              "early_stopping": True, "validation_fraction": 0.1, "n_iter_no_change": 50, "random_state": seed}
    params.update(TUNED)
    params.update(overrides)
    return HistGradientBoostingClassifier(**params)


def fit_eval(model, Xtr, ytr, Xva, yva, Xte, yte, cols=None):
    """Fit, tune the cost threshold on validation, return metrics and test scores."""
    cols = list(Xtr.columns) if cols is None else cols
    model.fit(Xtr[cols], ytr)
    pva = model.predict_proba(Xva[cols])[:, 1]
    pte = model.predict_proba(Xte[cols])[:, 1]
    thr, _ = tune_threshold(yva, pva)
    return {**operating(yte, pte, thr), "val_pr_auc": float(average_precision_score(yva, pva)),
            "val_alert_rate": float((pva >= thr).mean()), "n_features": len(cols)}, pte, pva, thr


def operating(y, p, thr) -> dict:
    a = p >= thr
    tp = int((a & (y == 1)).sum())
    return {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p)),
            "threshold": float(thr), "recall": tp / max(int(y.sum()), 1), "precision": tp / max(int(a.sum()), 1),
            "alert_rate": float(a.mean()), "tp": tp, "alerts": int(a.sum()), "n_frauds": int(y.sum())}


def bootstrap_ap(y, p, n: int = 500, seed: int = 0, q=(2.5, 97.5)) -> list[float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() > 0:
            vals.append(average_precision_score(y[i], p[i]))
    return [float(np.percentile(vals, q[0])), float(np.percentile(vals, q[1]))]


def paired_bootstrap_ap(y, p1, p2, n: int = 500, seed: int = 0) -> dict:
    """Bootstrap of PR-AUC(p2) - PR-AUC(p1) on the same resampled rows."""
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() > 0:
            d.append(average_precision_score(y[i], p2[i]) - average_precision_score(y[i], p1[i]))
    d = np.array(d)
    return {"mean": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def identity_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Exact bookkeeping identities of one row. In a ledger that records every posting, each of the first six is
    constant (or a pure data-quality fact), so any signal they carry comes from how the data were written."""
    e_o = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    e_d = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    return pd.DataFrame({
        # pure bookkeeping (S1)
        "dest_unchanged": df["newbalanceDest"] == df["oldbalanceDest"],
        "dest_consistent": e_d.abs() < 0.005,
        "orig_consistent": e_o.abs() < 0.005,
        "dest_zero_before": df["oldbalanceDest"] == 0,
        "dest_zero_after": df["newbalanceDest"] == 0,
        "amount_zero": df["amount"] == 0,
        # balance-state identities with some behavioural reading (S2 adds these)
        "orig_zero_before": df["oldbalanceOrg"] == 0,
        "orig_zero_after": df["newbalanceOrig"] == 0,
        "amount_eq_balance": df["amount"] == df["oldbalanceOrg"],
    }).astype(float)


S1 = ["dest_unchanged", "dest_consistent", "orig_consistent", "dest_zero_before", "dest_zero_after", "amount_zero"]
S2 = S1 + ["orig_zero_before", "orig_zero_after", "amount_eq_balance"]


def save(name: str, obj) -> Path:
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default, sort_keys=False))
    return path


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))
