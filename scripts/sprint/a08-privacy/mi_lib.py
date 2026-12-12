"""Shared code for the a08-privacy membership-inference study (docs/privacy_deep_audit.md).

A "world" is one fresh draw of the synthetic generator pushed through the repository's own pipeline (generate ->
drop leakage -> account history on the whole file -> stratified 70/15/15 split -> engineer -> matrix), with the
data seed also used as the split seed and the training seed, exactly as the shipped run does with seed 42. Models
trained in a world know their members (the training split) and non-members (validation and test splits; nothing in
this study tunes or calibrates on them). World 42 reproduces the shipped artifacts bit for bit (checked by
`shipped_audit.py`).

Everything is on SYNTHETIC PaySim-shaped data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from fraud_detection import config, data, synth
from fraud_detection.features import engineer, to_matrix
from fraud_detection.sequence import add_account_history
from fraud_detection.train import build_models

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "experiments" / "results" / "a08-privacy"
SLUG = "a08-privacy"

COLUMNS = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
           "dest_prior_txns", "dest_prior_amount", "dest_prior_txns_24h", "orig_prior_txns", "orig_prior_amount",
           "orig_prior_txns_24h", "errorBalanceOrig", "errorBalanceDest", "deltaOrig", "deltaDest",
           "amountToOrigBalance", "logAmount", "hourOfDay", "dayOfMonth", "origEmptiedOut", "destIsMerchant",
           "destIsNew", "type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER"]
# models/tuned_params.json of the shipped run (the served booster's hyperparameters)
TUNED_HGB = {"l2_regularization": 0.1, "learning_rate": 0.05, "max_iter": 1000, "max_leaf_nodes": 15,
             "min_samples_leaf": 10}
ROWS, FRAUD_RATE = 300_000, 0.0013
SHIPPED_SEED = 42
ATTACKER_SEEDS = tuple(range(1001, 1041))  # fresh draws with new seeds


# ----------------------------------------------------------------------------------------------- worlds and models
def make_world(seed: int, rows: int = ROWS, fraud_rate: float = FRAUD_RATE, raw: bool = False) -> dict:
    """{'train'|'val'|'test': (X float64 DataFrame with COLUMNS, y int ndarray)} for one generator draw; with
    `raw`, also {'raw': {split: the raw frame the matrix was built from, as data/processed holds it}}."""
    df = synth.generate(rows, fraud_rate, seed).drop(columns=config.LEAKAGE_COLS)
    df = add_account_history(df)
    out = {"raw": {}} if raw else {}
    for name, part in zip(("train", "val", "test"), data.split(df, seed), strict=True):
        X, y = to_matrix(engineer(part))
        out[name] = (X.reindex(columns=COLUMNS, fill_value=0).astype(float).reset_index(drop=True),
                     y.to_numpy().astype(int))
        if raw:
            out["raw"][name] = part.reset_index(drop=True)
    return out


def build(kind: str, seed: int, **params):
    """The repository's own model definitions: `lr`, `rf`, `hgb` (tuned, as served) and `hgb_untuned`."""
    base = build_models(pos_weight=1.0, seed=seed)
    if kind == "lr":
        m = clone(base["logistic_regression"])
        if "C" in params:
            m.set_params(logisticregression__C=params.pop("C"))
    elif kind == "rf":
        m = clone(base["random_forest"]).set_params(n_jobs=2)
    elif kind == "hgb":
        m = clone(base["hist_gradient_boosting"]).set_params(**TUNED_HGB)
    elif kind == "hgb_untuned":
        m = clone(base["hist_gradient_boosting"])
    else:
        raise ValueError(kind)
    return m.set_params(**params) if params else m


def phi(model, X, y) -> np.ndarray:
    """Logit of the probability the model gives the TRUE class: the membership signal. The per-example log loss is
    log(1 + exp(-phi)), a decreasing function of phi, so thresholding phi is the loss-threshold attack. Uses the raw
    decision function where there is one (no saturation at 0 or 1); forest probabilities are clipped at 1e-6."""
    y = np.asarray(y)
    if hasattr(model, "decision_function"):
        raw = np.asarray(model.decision_function(X), dtype=float)
    else:
        p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
        raw = np.log(p) - np.log1p(-p)
    return np.where(y == 1, raw, -raw)


def loss_from_phi(f: np.ndarray) -> np.ndarray:
    return np.logaddexp(0.0, -np.asarray(f, dtype=float))


def prob_from_phi(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fraud probability recovered from phi and the label."""
    raw = np.where(np.asarray(y) == 1, f, -np.asarray(f, dtype=float))
    with np.errstate(over="ignore"):  # exp overflows to inf for very negative raw scores; 1 / inf is the right 0
        return 1.0 / (1.0 + np.exp(-raw))


def es_holdout_mask(model, y_fit) -> np.ndarray | None:
    """Rows of the fit data that HistGradientBoosting held out for early stopping and never grew a tree on.

    sklearn draws them with train_test_split(..., test_size=validation_fraction, stratify=y,
    random_state=model._random_seed); the same call on row positions returns the same rows."""
    if not getattr(model, "do_early_stopping_", False) or getattr(model, "validation_fraction", None) is None:
        return None
    n = len(y_fit)
    _, held = train_test_split(np.arange(n), test_size=model.validation_fraction, stratify=np.asarray(y_fit),
                               random_state=model._random_seed)
    mask = np.zeros(n, bool)
    mask[held] = True
    return mask


# -------------------------------------------------------------------------------------------------------- metrics
def auc(member: np.ndarray, non: np.ndarray) -> float:
    """P(member score > non-member score) + 0.5 P(tie)."""
    from scipy.stats import rankdata

    a, b = np.asarray(member, float), np.asarray(non, float)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    r = rankdata(np.r_[a, b])
    return float((r[: len(a)].sum() - len(a) * (len(a) + 1) / 2) / (len(a) * len(b)))


def threshold_at_fpr(non: np.ndarray, alpha: float) -> float:
    """The cut-off t such that 'score > t' flags at most alpha of these non-members (ties count against the
    attacker). With fewer than 1/alpha non-members that is their maximum: no false positives at all."""
    b = np.sort(np.asarray(non, float))[::-1]
    k = int(np.floor(alpha * len(b) + 1e-9))
    return float(b[min(k, len(b) - 1)])


def tpr_at_fpr(member: np.ndarray, non: np.ndarray, alpha: float) -> float:
    """TPR at the loosest non-member score used as a cut-off whose FPR on `non` is <= alpha (read off the
    evaluation ROC; ties count against the attacker)."""
    if len(member) == 0 or len(non) == 0:
        return float("nan")
    return float(np.mean(np.asarray(member, float) > threshold_at_fpr(non, alpha)))


def rates(member: np.ndarray, non: np.ndarray, t: float) -> tuple[float, float]:
    return float(np.mean(np.asarray(member) > t)), float(np.mean(np.asarray(non) > t))


FPRS = (0.001, 0.01, 0.05)


def summarize(member: np.ndarray, non: np.ndarray) -> dict:
    out = {"n_member": int(len(member)), "n_non": int(len(non)), "auc": auc(member, non)}
    for a in FPRS:
        out[f"tpr@{a:g}"] = tpr_at_fpr(member, non, a)
    return out


def cluster_bootstrap(score: np.ndarray, member: np.ndarray, cluster: np.ndarray, n_boot: int = 500,
                      seed: int = 0, within: bool = True) -> dict:
    """Point estimates and 95% intervals from a two-stage bootstrap: resample clusters (worlds = data draw + split
    + training seed) with replacement, then rows inside each drawn cluster. A plain row bootstrap would leave out
    the variation between trained models."""
    rng = np.random.default_rng(seed)
    score, member, cluster = np.asarray(score, float), np.asarray(member, bool), np.asarray(cluster)
    order = np.argsort(cluster, kind="stable")  # rows of one cluster become one contiguous block
    score, member, cluster = score[order], member[order], cluster[order]
    ids, start, size = np.unique(cluster, return_index=True, return_counts=True)
    point = summarize(score[member], score[~member])
    draws = {k: [] for k in point if k.startswith(("auc", "tpr"))}
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        st, sz = np.repeat(start[pick], size[pick]), np.repeat(size[pick], size[pick])
        if within:
            idx = st + np.floor(rng.random(len(st)) * sz).astype(np.int64)
        else:
            idx = st + (np.arange(len(st)) - np.repeat(np.cumsum(size[pick]) - size[pick], size[pick]))
        s, m = score[idx], member[idx]
        r = summarize(s[m], s[~m])
        for k in draws:
            draws[k].append(r[k])
    ci = {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in draws.items()}
    return {"point": point, "ci95": ci, "n_clusters": int(len(ids)), "n_boot": n_boot}


def row_bootstrap(member: np.ndarray, non: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Stratified row bootstrap for one model's members vs non-members (omits training-seed variance)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(member, float), np.asarray(non, float)
    point = summarize(a, b)
    draws = {k: [] for k in point if k.startswith(("auc", "tpr"))}
    for _ in range(n_boot):
        r = summarize(rng.choice(a, len(a)), rng.choice(b, len(b)))
        for k in draws:
            draws[k].append(r[k])
    return {"point": point, "ci95": {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                                     for k, v in draws.items()}, "n_boot": n_boot}


# ---------------------------------------------------------------------------------------------------------- LiRA
def lira_offline(own: np.ndarray, out_scores: np.ndarray, global_sd: bool = False) -> np.ndarray:
    """Offline likelihood-ratio statistic (Carlini et al. 2022): how far the target model's phi on an example sits
    above what models that never saw the example give it. `out_scores` is (n_shadow, n_examples), NaN = unused."""
    mu = np.nanmean(out_scores, axis=0)
    sd = np.nanstd(out_scores, axis=0, ddof=1)
    if global_sd:
        sd = np.full_like(mu, np.sqrt(np.nanmean(sd**2)))
    return (np.asarray(own, float) - mu) / np.maximum(sd, 1e-3)


def lira_online(own: np.ndarray, in_scores: np.ndarray, out_scores: np.ndarray) -> np.ndarray:
    """Online likelihood ratio with per-example Gaussians for IN and OUT shadow models (NaN = unused)."""
    from scipy.stats import norm

    mi, mo = np.nanmean(in_scores, axis=0), np.nanmean(out_scores, axis=0)
    si = np.maximum(np.nanstd(in_scores, axis=0, ddof=1), 1e-3)
    so = np.maximum(np.nanstd(out_scores, axis=0, ddof=1), 1e-3)
    own = np.asarray(own, float)
    return norm.logpdf(own, mi, si) - norm.logpdf(own, mo, so)


def write_json(name: str, obj) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name

    def clean(x):
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, (np.floating, float)):
            return None if not np.isfinite(x) else round(float(x), 6)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, np.ndarray):
            return clean(x.tolist())
        if isinstance(x, (np.bool_,)):
            return bool(x)
        return x

    path.write_text(json.dumps(clean(obj), indent=1) + "\n")
    return path


def frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)
