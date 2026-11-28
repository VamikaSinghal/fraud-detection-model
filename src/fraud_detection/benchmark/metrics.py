"""Every metric the benchmark reports, computed the same way for every dataset.

`evaluate` takes test labels, raw scores, calibrated scores and the decision threshold chosen on validation, and
returns ranking metrics (PR-AUC, ROC-AUC), threshold metrics (precision, recall, F1, false positives per 1,000
transactions, business cost), operating points (recall at fixed precision, precision at fixed recall), calibration
(Brier, log loss, ECE with equal-width and with equal-mass bins), and selective prediction (risk at fixed coverage and
the area under the risk-coverage curve). ECE is reported for completeness; at fraud base rates it is dominated by one
bin and can reward a useless model (audit AUD-10), so Brier and log loss are the calibration metrics to read.
"""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_recall_curve, roc_auc_score

FIXED_PRECISION = (0.5, 0.8, 0.9)
FIXED_RECALL = (0.5, 0.8, 0.9)
COVERAGES = (1.0, 0.99, 0.95, 0.9)


def recall_at_precision(y, p, target: float) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    ok = prec >= target
    return float(rec[ok].max()) if ok.any() else 0.0


def precision_at_recall(y, p, target: float) -> float:
    prec, rec, _ = precision_recall_curve(y, p)
    ok = rec >= target
    return float(prec[ok].max()) if ok.any() else 0.0


def ece(y, p, n_bins: int = 15, adaptive: bool = False) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if adaptive:
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    out = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(out)


def selective(y, p_cal, threshold_cal: float, coverages=COVERAGES) -> dict:
    """Abstain on the rows whose calibrated probability is closest to the decision threshold. Risk = error rate on
    the rows that are kept. Returns risk at each coverage and the area under the risk-coverage curve (AURC)."""
    y, p = np.asarray(y), np.asarray(p_cal, float)
    err = ((p >= threshold_cal).astype(int) != y).astype(float)
    order = np.argsort(-np.abs(p - threshold_cal), kind="stable")  # most confident first
    cum = np.cumsum(err[order]) / np.arange(1, len(err) + 1)
    out = {f"risk_at_{c:.2f}": float(cum[max(int(np.ceil(c * len(err))) - 1, 0)]) for c in coverages}
    out["aurc"] = float(cum.mean())
    return out


def evaluate(y, p_raw, p_cal, threshold: float, c_fn: float, c_fp: float) -> dict:
    y = np.asarray(y).astype(int)
    p_raw, p_cal = np.asarray(p_raw, float), np.asarray(p_cal, float)
    pred = p_raw >= threshold
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    n, pos = len(y), int(y.sum())
    both = 0 < pos < n
    prec = tp / max(tp + fp, 1); rec = tp / max(pos, 1)
    out = {"n": n, "frauds": pos, "prevalence": pos / max(n, 1),
           "pr_auc": float(average_precision_score(y, p_raw)) if both else float("nan"),
           "roc_auc": float(roc_auc_score(y, p_raw)) if both else float("nan"),
           "threshold": float(threshold), "precision": prec, "recall": rec,
           "f1": 2 * prec * rec / max(prec + rec, 1e-12), "fp_per_1000": 1000 * fp / max(n, 1),
           "cost": c_fn * fn + c_fp * fp, "cost_per_1000": 1000 * (c_fn * fn + c_fp * fp) / max(n, 1),
           "brier_raw": float(brier_score_loss(y, p_raw)), "brier_cal": float(brier_score_loss(y, p_cal)),
           "logloss_raw": float(log_loss(y, np.clip(p_raw, 1e-7, 1 - 1e-7), labels=[0, 1])),
           "logloss_cal": float(log_loss(y, np.clip(p_cal, 1e-7, 1 - 1e-7), labels=[0, 1])),
           "ece_raw": ece(y, p_raw), "ece_cal": ece(y, p_cal),
           "ece_adaptive_raw": ece(y, p_raw, adaptive=True), "ece_adaptive_cal": ece(y, p_cal, adaptive=True)}
    if both:
        for t in FIXED_PRECISION:
            out[f"recall_at_precision_{t}"] = recall_at_precision(y, p_raw, t)
        for t in FIXED_RECALL:
            out[f"precision_at_recall_{t}"] = precision_at_recall(y, p_raw, t)
    out.update(selective(y, p_cal, c_fp / (c_fn + c_fp)))
    return out


def bootstrap_ci(y, p, fn, n_boot: int = 200, seed: int = 0) -> list[float]:
    """Percentile 95% interval of fn(y, p) over row resamples."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(fn(y[i], p[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else [float("nan")] * 2
