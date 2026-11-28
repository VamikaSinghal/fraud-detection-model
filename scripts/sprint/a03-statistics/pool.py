"""A fixed pool of fresh rows for estimating any model's population metrics (sprint a03-statistics).

Four fresh 300k-row files (seeds 900001-900004, 1.2M rows, 1,560 frauds), processed as the pipeline processes its
data. Their frames are cached as parquet and their feature matrix (the champion's 28 columns, which every model in
these experiments shares) as a .npy file, so scoring a model on the pool is one predict_proba call.

The same pool serves every model, so differences between models' population metrics are paired and most of the
pool's own sampling noise cancels in them; `truth_se` in coverage.py gives the scale of that noise.
"""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fresh  # noqa: E402

from fraud_detection import config  # noqa: E402
from fraud_detection.features import matrix  # noqa: E402

POOL_SEEDS = (900001, 900002, 900003, 900004)
COST_FN, COST_FP = config.COST_FALSE_NEGATIVE, config.COST_FALSE_POSITIVE


def frame() -> pd.DataFrame:
    return pd.concat([fresh.cached(s) for s in POOL_SEEDS], ignore_index=True)


def arrays() -> tuple[np.ndarray, np.ndarray]:
    """(X float64 of shape (rows, 28), y) for the pool, cached."""
    fresh.CACHE.mkdir(exist_ok=True)
    xp, yp = fresh.CACHE / "pool_X.npy", fresh.CACHE / "pool_y.npy"
    if not xp.exists():
        bundle = joblib.load(config.MODELS_DIR / "best.joblib")
        df = frame()
        np.save(xp, matrix(bundle, df).to_numpy(dtype=float))
        np.save(yp, df[config.TARGET].to_numpy().astype(np.int8))
    return np.load(xp, mmap_mode="r"), np.load(yp)


def population(p: np.ndarray, y: np.ndarray, thr: float, rows_per_test: int = 45_000) -> dict:
    """Population metrics of one model's pool scores at its threshold; cost is per 45,000 rows (a test split)."""
    from fraud_detection import stats

    pos = y == 1
    flagged = p >= thr
    tpr = float(flagged[pos].mean())
    fpr = float(flagged[~pos].mean())
    prev = float(pos.mean())
    return {"pr_auc": stats.average_precision_from_counts(*stats.score_counts(y, p)), "recall": tpr,
            "precision": float(flagged[pos].sum() / max(flagged.sum(), 1)), "fpr": fpr,
            "cost": rows_per_test * (COST_FN * prev * (1 - tpr) + COST_FP * (1 - prev) * fpr)}


if __name__ == "__main__":
    X, y = arrays()
    print("pool", X.shape, int(y.sum()), "frauds")
