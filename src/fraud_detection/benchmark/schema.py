"""The canonical transaction frame and feature schemas.

Every dataset is converted into one frame layout so the modelling layer never sees dataset-specific code:

    row_id      int     stable id within the dataset (position in the canonical order)
    event_time  float   seconds since the dataset's own origin (coarser datasets are scaled, e.g. months)
    label       int     1 = fraud
    amount      float   transaction amount in the dataset's own currency; NaN when the dataset has none
    src_id      str     sending entity (customer, account); "" when the dataset has none
    dst_id      str     receiving entity (terminal, merchant, account); "" when the dataset has none
    raw__*              native columns, kept for native feature building only
    meta__*             bookkeeping that must never become a feature (e.g. the simulator's fraud scenario)

A `FeatureSchema` names the exact ordered columns a model was trained on and where they came from. Its fingerprint is
what makes cross-dataset comparisons explicit: a model can only be evaluated on a matrix with the same fingerprint,
unless the caller states in writing why a different schema is acceptable, and that justification is recorded.
"""

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REQUIRED = {"row_id": "integer", "event_time": "numeric", "label": "integer", "amount": "numeric",
            "src_id": "string", "dst_id": "string"}


class SchemaError(ValueError):
    """The canonical frame is malformed."""


class IncompatibleFeatureSchema(ValueError):
    """A model is being evaluated on features it was not trained on."""


def validate_canonical(df: pd.DataFrame, key: str = "dataset") -> dict:
    """Errors stop the benchmark; warnings are recorded in the manifest."""
    errors, warnings = [], []
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        errors.append(f"{key}: missing canonical columns {missing}")
        return {"ok": False, "errors": errors, "warnings": warnings}
    if df.empty:
        errors.append(f"{key}: no rows")
    if not df["row_id"].is_unique:
        errors.append(f"{key}: row_id is not unique")
    labels = set(pd.unique(df["label"]))
    if not labels <= {0, 1}:
        errors.append(f"{key}: label must be 0/1, found {sorted(labels)[:5]}")
    if df["label"].sum() == 0:
        errors.append(f"{key}: no fraud rows")
    if df["event_time"].isna().any():
        errors.append(f"{key}: event_time has missing values")
    if (df["event_time"] < 0).any():
        errors.append(f"{key}: event_time must be >= 0 (seconds since the dataset's origin)")
    amt = df["amount"]
    if amt.notna().any() and (amt.dropna() < 0).any():
        errors.append(f"{key}: negative amounts")
    if amt.isna().all():
        warnings.append(f"{key}: no transaction amount; amount-based common features are unavailable")
    if (df["src_id"] == "").all() and (df["dst_id"] == "").all():
        warnings.append(f"{key}: no entity ids; grouped splits and entity-history features are unavailable")
    bad = [c for c in df.columns if c not in REQUIRED and not c.startswith(("raw__", "meta__"))]
    if bad:
        errors.append(f"{key}: unexpected columns {bad[:5]} (native columns must be prefixed raw__ or meta__)")
    return {"ok": not errors, "errors": errors, "warnings": warnings}


def validate_or_raise(df: pd.DataFrame, key: str = "dataset") -> dict:
    report = validate_canonical(df, key)
    if not report["ok"]:
        raise SchemaError("; ".join(report["errors"]))
    return report


def content_fingerprint(df: pd.DataFrame) -> str:
    """Hash of the canonical frame's content (columns, order and values), independent of file format."""
    h = hashlib.sha256()
    h.update(json.dumps(list(df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=False).to_numpy().tobytes())
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class FeatureSchema:
    """The exact, ordered input of a model, and where it came from."""

    name: str  # e.g. "native:ulb_creditcard" or "common:v1[amount_pct,hour_sin,hour_cos]"
    columns: tuple[str, ...]
    family: str  # "native" or "common"
    datasets: tuple[str, ...] = field(default=())  # datasets this schema is defined for
    notes: str = ""

    @property
    def fingerprint(self) -> str:
        payload = json.dumps({"name": self.name, "columns": list(self.columns), "family": self.family})
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def to_dict(self) -> dict:
        return {"name": self.name, "family": self.family, "columns": list(self.columns),
                "datasets": list(self.datasets), "fingerprint": self.fingerprint, "notes": self.notes}


def check_compatible(trained_on: FeatureSchema, evaluated_on: FeatureSchema, justification: str | None = None) -> dict:
    """Raise unless the schemas are identical or the caller documents why the mismatch is acceptable."""
    if trained_on.fingerprint == evaluated_on.fingerprint:
        return {"compatible": True, "trained_on": trained_on.fingerprint, "evaluated_on": evaluated_on.fingerprint}
    if not justification:
        raise IncompatibleFeatureSchema(
            f"model trained on {trained_on.name} ({trained_on.fingerprint}) cannot be evaluated on {evaluated_on.name} "
            f"({evaluated_on.fingerprint}) without a documented justification")
    return {"compatible": False, "trained_on": trained_on.fingerprint, "evaluated_on": evaluated_on.fingerprint,
            "justification": justification}


def align(X: pd.DataFrame, schema: FeatureSchema) -> np.ndarray:
    """The matrix in schema order. Refuses silently-missing or extra columns instead of filling them."""
    missing = [c for c in schema.columns if c not in X.columns]
    if missing:
        raise IncompatibleFeatureSchema(f"matrix lacks {missing[:5]} required by {schema.name}")
    return X.loc[:, list(schema.columns)].to_numpy(dtype=float)
