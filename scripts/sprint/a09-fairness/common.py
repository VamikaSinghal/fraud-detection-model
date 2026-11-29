"""Shared helpers for the fairness deep audit (sprint a09-fairness). Synthetic PaySim-shaped data only.

Fresh data. The generator is deterministic per seed, so fresh 300k-row files from new seeds are i.i.d. draws of a
whole dataset from the same distribution as the shipped one. They are processed as `fraud-data` processes its own
file (synth.generate -> schema validation -> drop isFlaggedFraud -> account history on the whole 300k-row file), the
procedure sprint a03 verified to reproduce data/processed/test.parquet bit for bit for seed 42 (`verify()` re-checks
it here). Account history depends on file size, so fresh data always comes in 300k-row files.

Seeds (disjoint by role):
- POOL_SEEDS: evaluation pool, 8 files = 2.4M rows; never used to choose anything.
- VALDRAW_SEEDS: validation draws, 4 files cut into 24 validation-sized sets (45,000 rows, 59 frauds each).
- TRAIN_SEEDS: four full-pipeline replicates (new data, the pipeline's split, the shipped recipe and tuned
  parameters), so conclusions can be checked across models and not only across test rows.

Compact frames. Scored frames keep only what the audit needs: the raw segment columns, the label, and every model's
raw score (float64, so threshold comparisons are exact), plus for the shipped model its calibrated probability, OOD
flag, deployed three-way decision and the score with the transaction type flipped (TRANSFER <-> CASH_OUT).
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fraud_detection import config, data, fairness, schema, sequence, synth

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("A09_CACHE", HERE / "_cache"))
RESULTS = config.ROOT / "experiments" / "results" / "a09-fairness"
ROWS, FRAUD_RATE = 300_000, 0.0013
POOL_SEEDS = tuple(range(101, 109))
VALDRAW_SEEDS = tuple(range(201, 205))
TRAIN_SEEDS = (1, 2, 3, 4)
VAL_ROWS, VAL_FRAUDS = 45_000, 59  # the shipped validation split's composition
MODELS = ("m0", "m1", "m2", "m3", "m4")  # m0 = shipped best.joblib; m1..m4 = TRAIN_SEEDS replicates
DECISION_CODES = {"legit": 0, "review": 1, "fraud": 2}


def processed(seed: int) -> pd.DataFrame:
    """One fresh 300k-row file after validation, leakage drop and account history (before splitting)."""
    df = synth.generate(ROWS, FRAUD_RATE, seed=seed)
    schema.validate_or_raise(df, require_label=True)
    df = df.drop(columns=config.LEAKAGE_COLS)
    return sequence.add_account_history(df).reset_index(drop=True)


def verify() -> dict:
    """Does the in-memory seed-42 pipeline reproduce data/processed/test.parquet (row order included)?

    Returns {"ok", "rows", "same_labels", "differing_columns": {column: [rows differing, largest relative gap]},
    "max_abs_score_gap", "flags_changed"}. `ok` requires the same rows and labels, every feature identical except the
    two `*_prior_amount` columns, those two equal to 1e-6 relative, and the shipped model's score identical on every
    row (so no flag changes). The prior-amount columns are allowed their last bits because data/processed was written
    before `sequence.add_history` began summing within each account (commit eb8430f), which changed that sum's
    rounding and nothing else (measured here: 19,578 test rows differ in dest_prior_amount, largest relative gap
    1.6e-8, score gap exactly 0). Raw dtypes differ too (the shipped file went through CSV: category type, int32
    step)."""
    from fraud_detection.features import matrix

    bundle = load_shipped()
    _, _, test = data.split(processed(config.SEED))
    shipped = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    a, b = matrix(bundle, test.reset_index(drop=True)), matrix(bundle, shipped.reset_index(drop=True))
    out = {"ok": False, "rows": [len(a), len(b)], "same_labels": False, "differing_columns": {},
           "max_abs_score_gap": None, "flags_changed": None}
    if a.shape != b.shape:
        return out
    out["same_labels"] = bool(np.array_equal(test[config.TARGET].to_numpy(dtype=int),
                                             shipped[config.TARGET].to_numpy(dtype=int)))
    tolerated = True
    for c in a.columns:
        x, y = a[c].to_numpy(), b[c].to_numpy()
        d = x != y
        if d.any():
            rel = float(np.max(np.abs(x[d] - y[d]) / np.maximum(np.abs(y[d]), 1.0)))
            out["differing_columns"][c] = [int(d.sum()), rel]
            tolerated &= c.endswith("_prior_amount") and rel <= 1e-6
    pa, pb = bundle["model"].predict_proba(a)[:, 1], bundle["model"].predict_proba(b)[:, 1]
    out["max_abs_score_gap"] = float(np.max(np.abs(pa - pb)))
    out["flags_changed"] = int(((pa >= bundle["threshold"]) != (pb >= bundle["threshold"])).sum())
    out["ok"] = bool(out["same_labels"] and tolerated and out["max_abs_score_gap"] == 0.0 and out["flags_changed"] == 0)
    return out


def shipped_edges() -> dict:
    """Segment cut points fitted on the shipped training split (fairness.fit_edges; the fix for AUD-37)."""
    tr = pd.read_parquet(config.PROCESSED_DIR / "train.parquet", columns=["amount", "oldbalanceOrg"])
    return fairness.fit_edges(tr)


def load_shipped() -> dict:
    return joblib.load(config.MODELS_DIR / "best.joblib")


def load_replicate(seed: int) -> dict:
    return joblib.load(CACHE / "models" / f"model_{seed}.joblib")


def compact(df: pd.DataFrame) -> pd.DataFrame:
    """The raw columns every segment definition needs, plus the label."""
    return pd.DataFrame({
        "type": df["type"].astype(str).to_numpy(), "amount": df["amount"].to_numpy(dtype=float),
        "oldbalanceOrg": df["oldbalanceOrg"].to_numpy(dtype=float),
        "nameDest": np.where(df["nameDest"].astype(str).str.startswith("M"), "M", "C"),
        "step": df["step"].to_numpy(dtype=np.int64),
        "dest_prior_txns": df["dest_prior_txns"].to_numpy(dtype=np.int64),
        config.TARGET: df[config.TARGET].to_numpy(dtype=np.int8)})


def read(name: str) -> pd.DataFrame:
    return pd.read_parquet(CACHE / f"{name}.parquet")


def pool() -> pd.DataFrame:
    """The 2.4M-row evaluation pool (compact, scored), with `file` and `row` (index within its file) columns."""
    parts = []
    for s in POOL_SEEDS:
        f = read(f"fresh_{s}")
        parts.append(f.assign(file=s, row=np.arange(len(f))))
    return pd.concat(parts, ignore_index=True)


def pool_gaming() -> pd.DataFrame:
    """Amount-capped variants of the pool's frauds (score_fresh.py), keyed by (file, row)."""
    return pd.concat([read(f"gaming_fresh_{s}").assign(file=s) for s in POOL_SEEDS], ignore_index=True)


def val_draws(seeds=VALDRAW_SEEDS, per_file: int = 6) -> list[pd.DataFrame]:
    """Disjoint validation-sized sets (45,000 rows, 59 frauds; stratified like the split) cut from fresh files."""
    out = []
    for s in seeds:
        df = read(f"fresh_{s}")
        rng = np.random.default_rng(s)
        y = df[config.TARGET].to_numpy()
        pos, neg = rng.permutation(np.flatnonzero(y == 1)), rng.permutation(np.flatnonzero(y == 0))
        n_neg = VAL_ROWS - VAL_FRAUDS
        for i in range(per_file):
            idx = np.sort(np.r_[pos[i * VAL_FRAUDS:(i + 1) * VAL_FRAUDS], neg[i * n_neg:(i + 1) * n_neg]])
            out.append(df.iloc[idx].reset_index(drop=True).assign(draw=f"{s}.{i}"))
    return out


def wilson(k, n, z: float = 1.959963984540054):
    """Wilson score interval for k successes in n trials (vectorised); (nan, nan) where n == 0."""
    k, n = np.asarray(k, dtype=float), np.asarray(n, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = k / n
        den = 1 + z ** 2 / n
        mid = (p + z ** 2 / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    # at k = 0 the lower bound is exactly 0 and at k = n the upper bound exactly 1; in floating point mid - half came
    # out as +-1e-20, so an interval [1e-20, hi] "missed" a population rate of exactly 0
    lo = np.where(k == 0, 0.0, np.clip(mid - half, 0.0, 1.0))
    hi = np.where(k == n, 1.0, np.clip(mid + half, 0.0, 1.0))
    return np.where(n > 0, lo, np.nan), np.where(n > 0, hi, np.nan)


def write_json(path: Path, obj) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_default))


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(type(o))
