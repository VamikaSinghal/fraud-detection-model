"""Fresh synthetic draws, processed exactly as the pipeline processes its own data (sprint a03-statistics).

The pipeline is `fraud-synth` (synth.generate(300_000, 0.0013, seed=42) written to CSV) followed by `fraud-data`
(data.load_raw -> schema.validate_or_raise -> drop isFlaggedFraud -> sequence.add_account_history on the whole
300k-row file -> data.split, stratified 70/15/15). `processed(seed)` runs the same project functions in memory and
skips only the CSV round trip, which is lossless: `verify_against_shipped_split()` regenerates seed 42 and checks the
feature matrix of the test split is identical to data/processed/test.parquet.

Account history depends on the size of the file (a mule account in a bigger file receives more frauds), so fresh data
always comes in 300k-row files. `chunks()` cuts one file into six disjoint test-sized sets of 45,000 rows with exactly
58 frauds each, the composition of the shipped test split.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import config, data, schema, sequence, synth

HERE = Path(__file__).resolve().parent
CACHE = HERE / "_cache"
RESULTS = config.ROOT / "experiments" / "results" / "a03-statistics"
ROWS, FRAUD_RATE = 300_000, 0.0013
CHUNK_ROWS, CHUNK_FRAUDS = 45_000, 58


def processed(seed: int) -> pd.DataFrame:
    """One fresh 300k-row file after validation, leakage drop and account history (before splitting)."""
    df = synth.generate(ROWS, FRAUD_RATE, seed=seed)
    schema.validate_or_raise(df, require_label=True)
    df = df.drop(columns=config.LEAKAGE_COLS)
    return sequence.add_account_history(df).reset_index(drop=True)


def cached(seed: int) -> pd.DataFrame:
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"fresh_{seed}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df = processed(seed)
    df.to_parquet(path, index=False)
    return df


def chunks(df: pd.DataFrame, seed: int, n_chunks: int = 6) -> list[np.ndarray]:
    """Row indices of n disjoint sets of 45,000 rows with exactly 58 frauds each (stratified, like the test split)."""
    rng = np.random.default_rng(seed)
    y = df[config.TARGET].to_numpy()
    pos, neg = rng.permutation(np.flatnonzero(y == 1)), rng.permutation(np.flatnonzero(y == 0))
    n_neg = CHUNK_ROWS - CHUNK_FRAUDS
    if len(pos) < n_chunks * CHUNK_FRAUDS or len(neg) < n_chunks * n_neg:
        raise ValueError("file too small for that many chunks")
    return [np.sort(np.r_[pos[i * CHUNK_FRAUDS:(i + 1) * CHUNK_FRAUDS], neg[i * n_neg:(i + 1) * n_neg]])
            for i in range(n_chunks)]


def verify_against_shipped_split() -> bool:
    import joblib

    from fraud_detection.features import matrix

    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    _, _, test = data.split(processed(config.SEED))
    shipped = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    a = matrix(bundle, test.reset_index(drop=True)).to_numpy()
    b = matrix(bundle, shipped.reset_index(drop=True)).to_numpy()
    return bool(a.shape == b.shape and np.array_equal(a, b))


if __name__ == "__main__":
    ok = verify_against_shipped_split()
    print("in-memory seed-42 pipeline reproduces data/processed/test.parquet:", ok)
    sys.exit(0 if ok else 1)
