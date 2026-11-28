"""Shared helpers for the A01 methodology-audit experiments.

Everything here runs on the project's SYNTHETIC PaySim-shaped data (`fraud_detection.synth`), never on real PaySim.
The helpers only read `data/` and `models/`; results go to `experiments/results/a01-methodology/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_detection import config, synth
from fraud_detection.evaluate import tune_threshold
from fraud_detection.features import engineer, to_matrix
from fraud_detection.sequence import add_account_history
from fraud_detection.train import build_models

OUT = config.ROOT / "experiments" / "results" / "a01-methodology"
STUDY = "a01-methodology"
SPLITS = ("train", "val", "test")
# post-transaction quantities (written after the transfer is booked) and everything derived from them
POST_TRANSACTION = ["newbalanceOrig", "newbalanceDest", "errorBalanceOrig", "errorBalanceDest", "deltaOrig",
                    "deltaDest", "origEmptiedOut"]
DEST_POST_TRANSACTION = ["newbalanceDest", "errorBalanceDest", "deltaDest"]


def write(name: str, payload: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2, default=_default) + "\n")
    return path


def _default(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def tuned_params() -> dict:
    return json.loads((config.MODELS_DIR / "tuned_params.json").read_text()).get("hist_gradient_boosting", {})


def hgb(seed: int = config.SEED, params: dict | None = None):
    """The shipped model configuration: train.py's HistGradientBoosting with models/tuned_params.json applied."""
    m = build_models(pos_weight=1.0, seed=seed)["hist_gradient_boosting"]
    m.set_params(**(tuned_params() if params is None else params))
    return m


def load_splits() -> list[pd.DataFrame]:
    return [pd.read_parquet(config.PROCESSED_DIR / f"{n}.parquet").reset_index(drop=True) for n in SPLITS]


def processed_full() -> pd.DataFrame:
    """All processed rows (history already computed on the full file) with a `split` column."""
    parts = load_splits()
    return pd.concat([p.assign(split=n) for p, n in zip(parts, SPLITS, strict=True)], ignore_index=True)


def fresh_draw(seed: int, rows: int = 300_000, fraud_rate: float = 0.0013) -> pd.DataFrame:
    """A new month from the same generator, processed exactly as `data.main` processes the shipped one
    (leakage column dropped, account history on the full time-ordered file). Different seed = different accounts,
    including a different mule pool."""
    df = synth.generate(rows, fraud_rate, seed=seed)
    df = df.drop(columns=config.LEAKAGE_COLS)
    df["type"] = df["type"].astype("category")
    return add_account_history(df)


def matrix(df: pd.DataFrame, columns: list[str] | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    X, y = to_matrix(engineer(df.drop(columns=["split"], errors="ignore")))
    if columns is not None:
        X = X.reindex(columns=columns, fill_value=0)
    return X.astype(float), (None if y is None else y.to_numpy().astype(int))


def fit_predict(Xtr, ytr, Xva, yva, Xs: dict, seed: int = config.SEED, params: dict | None = None, model=None):
    """Fit on train, tune the cost threshold on validation, return scores for every frame in `Xs`."""
    m = model if model is not None else hgb(seed, params)
    m.fit(Xtr, ytr)
    p_val = m.predict_proba(Xva)[:, 1]
    thr, val_cost = tune_threshold(yva, p_val)
    out = {"model": m, "threshold": float(thr), "val_cost": float(val_cost), "p_val": p_val,
           "val_pr_auc": float(average_precision_score(yva, p_val))}
    out["p"] = {k: m.predict_proba(X)[:, 1] for k, X in Xs.items()}
    return out


def point(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    return {"pr_auc": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
            "recall": tp / max(int(y.sum()), 1), "precision": tp / max(tp + fp, 1), "tp": tp, "fp": fp, "fn": fn,
            "cost": config.COST_FALSE_NEGATIVE * fn + config.COST_FALSE_POSITIVE * fp, "n": int(len(y)),
            "frauds": int(y.sum())}


# ------------------------------------------------------------------------------------------- fast weighted AP
class APBoot:
    """Average precision under row weights (bootstrap counts) without re-sorting: identical to
    sklearn's average_precision_score(y, p, sample_weight=w), validated in tests/test_sprint_methodology.py."""

    def __init__(self, y: np.ndarray, p: np.ndarray):
        self.order = np.argsort(-p, kind="mergesort")
        ps = p[self.order]
        self.ys = y[self.order].astype(float)
        self.ends = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]

    def ap(self, w_sorted: np.ndarray) -> float:
        tp = np.cumsum(w_sorted * self.ys)[self.ends]
        fp = np.cumsum(w_sorted * (1.0 - self.ys))[self.ends]
        total = tp[-1]
        if total <= 0:
            return float("nan")
        prec = tp / np.maximum(tp + fp, 1e-12)
        drec = np.diff(np.r_[0.0, tp / total])
        return float(np.sum(drec * prec))

    def weights(self, counts: np.ndarray) -> np.ndarray:
        return counts[self.order]


def row_counts(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(float)


def cluster_counts(rng: np.random.Generator, inv: np.ndarray, n_groups: int) -> np.ndarray:
    """Bootstrap counts per row when whole groups (inv = group index per row) are resampled."""
    g = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups).astype(float)
    return g[inv]


def _summ(v) -> dict:
    v = np.asarray(v)
    return {"mean": float(v.mean()), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))],
            "p_le_0": float((v <= 0).mean())}


def pooled(results: list[dict]) -> dict:
    """Average of independent replicates' differences: the r-th draw of the average is the average of the r-th draws
    (replicates are independent datasets, so their bootstrap draws are independent)."""
    out = {}
    for k in ("pr_auc", "recall", "cost"):
        draws = [np.asarray(r["_draws"][k]) for r in results]
        n = min(len(d) for d in draws)
        out[k] = _summ(np.mean([d[:n] for d in draws], axis=0))
    out["replicates"] = len(results)
    return out


def paired_boot(y, pa, pb, thra, thrb, B: int = 1000, seed: int = 0, groups: np.ndarray | None = None,
                keep_draws: bool = False) -> dict:
    """Bootstrap of (b - a) on the same resampled rows (or groups): PR-AUC, recall and cost differences."""
    rng = np.random.default_rng(seed)
    A, Bb = APBoot(y, pa), APBoot(y, pb)
    inv = None
    if groups is not None:
        _, inv = np.unique(groups, return_inverse=True)
    d_ap, d_rec, d_cost = [], [], []
    fa, fb = (pa >= thra), (pb >= thrb)
    for _ in range(B):
        w = row_counts(rng, len(y)) if inv is None else cluster_counts(rng, inv, inv.max() + 1)
        npos = (w * y).sum()
        if npos == 0:
            continue
        d_ap.append(Bb.ap(Bb.weights(w)) - A.ap(A.weights(w)))
        ra = (w * y * fa).sum() / npos; rb = (w * y * fb).sum() / npos
        d_rec.append(rb - ra)
        ca = 10 * (w * y * ~fa).sum() + (w * (1 - y) * fa).sum()
        cb = 10 * (w * y * ~fb).sum() + (w * (1 - y) * fb).sum()
        d_cost.append(cb - ca)
    out = {"pr_auc": _summ(d_ap), "recall": _summ(d_rec), "cost": _summ(d_cost), "B": len(d_ap)}
    if keep_draws:
        out["_draws"] = {"pr_auc": d_ap, "recall": d_rec, "cost": d_cost}
    return out


def boot_ci(y, p, thr, B: int = 1000, seed: int = 0, groups: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    A = APBoot(y, p)
    inv = None
    if groups is not None:
        _, inv = np.unique(groups, return_inverse=True)
    flag = p >= thr
    aps, recs = [], []
    for _ in range(B):
        w = row_counts(rng, len(y)) if inv is None else cluster_counts(rng, inv, inv.max() + 1)
        npos = (w * y).sum()
        if npos == 0:
            continue
        aps.append(A.ap(A.weights(w))); recs.append((w * y * flag).sum() / npos)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {"pr_auc": q(aps), "recall": q(recs), "pr_auc_sd": float(np.std(aps)), "recall_sd": float(np.std(recs))}


def mean_ci(values) -> dict:
    """Mean and a t-interval over seeds (small n: read as a rough spread, not a precise interval)."""
    from scipy import stats

    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return {"mean": float(v.mean()) if len(v) else float("nan"), "n": int(len(v))}
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "ci95": [float(v.mean() - h), float(v.mean() + h)],
            "n": int(len(v)), "values": [float(x) for x in v]}
