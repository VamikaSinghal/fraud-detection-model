"""Input data validation: refuse to train or score on data that does not look like what the model expects.

Errors stop the pipeline (missing columns, wrong types, impossible values). Warnings are printed and
recorded (fraud outside TRANSFER/CASH_OUT, high share of inconsistent balances, duplicate rows) because
they are legitimate in PaySim but worth knowing about in any other feed.
"""

import argparse
import json

import numpy as np
import pandas as pd

from fraud_detection import config

REQUIRED = {
    "step": "integer", "type": "string", "amount": "numeric", "nameOrig": "string", "oldbalanceOrg": "numeric",
    "newbalanceOrig": "numeric", "nameDest": "string", "oldbalanceDest": "numeric", "newbalanceDest": "numeric",
}
TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
NON_NEGATIVE = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "step"]


class SchemaError(ValueError):
    pass


def _kind(series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return "bool"
    if pd.api.types.is_integer_dtype(series):
        return "integer"
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"
    return "string"


def validate(df: pd.DataFrame, require_label: bool = False) -> dict:
    errors, warnings = [], []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        errors.append(f"missing columns: {missing}")
    if require_label and config.TARGET not in df.columns:
        errors.append(f"missing label column {config.TARGET}")
    for col, kind in REQUIRED.items():
        if col in df.columns:
            got = _kind(df[col])
            if kind == "numeric" and got not in ("numeric", "integer"):
                errors.append(f"{col} should be numeric, got {df[col].dtype}")
            elif kind == "integer" and got not in ("integer", "numeric"):
                errors.append(f"{col} should be integer, got {df[col].dtype}")
    if not errors:
        if df.empty:
            errors.append("no rows")
        nulls = df[list(REQUIRED)].isna().sum()
        if nulls.any():
            errors.append(f"nulls in {nulls[nulls > 0].to_dict()}")
        for col in NON_NEGATIVE:
            n = int((df[col] < 0).sum())
            if n:
                errors.append(f"{n} negative values in {col}")
            n_inf = int(np.isinf(pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)).sum())
            if n_inf:  # an infinite amount or balance poisons features and history (finding SEC-03c)
                errors.append(f"{n_inf} infinite values in {col}")
        bad_types = set(df["type"].astype(str).unique()) - TYPES
        if bad_types:
            errors.append(f"unknown transaction types: {sorted(bad_types)}")
        bad_prefix = int((~df["nameOrig"].astype(str).str.match(r"^[CM]")).sum()
                         + (~df["nameDest"].astype(str).str.match(r"^[CM]")).sum())
        if bad_prefix:
            warnings.append(f"{bad_prefix} account ids do not start with C or M")
        if config.TARGET in df.columns:
            vals = set(pd.unique(df[config.TARGET]))
            if not vals <= {0, 1}:
                errors.append(f"{config.TARGET} must be 0/1, got {sorted(vals)[:5]}")
            else:
                off = df[(df[config.TARGET] == 1) & ~df["type"].isin(["TRANSFER", "CASH_OUT"])]
                if len(off):
                    warnings.append(f"{len(off)} fraud rows outside TRANSFER/CASH_OUT")
                rate = float(df[config.TARGET].mean())
                if rate == 0 or rate > 0.05:
                    warnings.append(f"fraud rate {rate:.4%} is outside the expected range (0, 5%]")
        dup = int(df.duplicated().sum())
        if dup:
            warnings.append(f"{dup} exact duplicate rows")
        inconsistent = float((np.abs(df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]) > 0.01)
                             [df["type"] != "CASH_IN"].mean())
        if inconsistent > 0.5:
            warnings.append(f"{inconsistent:.0%} of debits have inconsistent origin balances "
                            "(normal for PaySim, suspicious elsewhere)")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "rows": int(len(df))}


def validate_or_raise(df: pd.DataFrame, require_label: bool = False) -> dict:
    report = validate(df, require_label)
    for w in report["warnings"]:
        print(f"schema warning: {w}")
    if not report["ok"]:
        raise SchemaError("; ".join(report["errors"]))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input")
    p.add_argument("--require-label", action="store_true")
    a = p.parse_args()
    report = validate(pd.read_csv(a.input), a.require_label)
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
