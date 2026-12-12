"""Label-free production monitoring for a scored batch.

Fraud labels arrive weeks after the transaction, so a deployed model is watched through what is available
immediately: the distribution of its scores, its alert and review rates, and the distributions of its
input features. `fraud-monitor --reference` freezes those from the validation split. `fraud-monitor batch.csv`
scores a new batch and compares: PSI on scores and on each feature, and a binomial z-test on the alert rate.
The verdict is ok / warn / alert, with the reasons, as JSON.
"""

import argparse
import json
from math import sqrt

import joblib
import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.drift import EXPECTED_SHIFT, psi_edges
from fraud_detection.features import matrix
from fraud_detection.train import load_split

REFERENCE_PATH = config.MODELS_DIR / "monitor_reference.json"  # kept for callers that read or patch it
_IMPORT_TIME_REFERENCE_PATH = REFERENCE_PATH
SCORE_EDGES = [0.0, 1e-4, 1e-3, 0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0001]
PSI_WARN, PSI_ALERT, Z_ALERT = 0.10, 0.25, 3.0
# Time-of-day features follow the clock, not the traffic: a window that covers only part of a day cannot match the
# reference's whole-day profile, so they are compared only when the window spans at least a day of `step`s.
TIME_OF_DAY_FEATURES = ("hourOfDay",)
STEPS_PER_DAY = 24


def window_span_steps(X: pd.DataFrame) -> int | None:
    """Number of hourly steps a window covers (None when the matrix carries no `step`)."""
    if "step" not in X.columns or not len(X):
        return None
    return int(X["step"].max() - X["step"].min()) + 1


def reference_path():
    """Where the reference lives, resolved when called (audit AUD-39 remainder). An explicitly assigned
    `REFERENCE_PATH` wins; otherwise the path follows `config.MODELS_DIR`, so a workspace that moves the models
    directory (the test suite does) no longer reads the repository's own reference."""
    if REFERENCE_PATH != _IMPORT_TIME_REFERENCE_PATH:
        return REFERENCE_PATH
    return config.MODELS_DIR / "monitor_reference.json"


def score_hist(p: np.ndarray) -> list[float]:
    return (np.histogram(p, SCORE_EDGES)[0] / max(len(p), 1)).tolist()


def alert_rate_z(rate: float, n: int, ref_rate: float, ref_n: int | None = None) -> float:
    """Two-sample z for a window's alert rate against the reference's.

    The reference rate is itself estimated from `ref_n` rows, so its sampling variance counts too (pooled proportion,
    1/n + 1/ref_n). Treating it as exact understated the standard error by sqrt(1 + n/ref_n): for a window as large
    as the 45,000-row reference, |z| > 3 meant |z| > 2.12 on the correct scale, a 3.4% two-sided false-alarm rate
    instead of 0.27% (sprint study A07, docs/observability_gap_study.md). A reference without a row count falls back
    to the one-sample form."""
    n = max(int(n), 1)
    if not ref_n:
        se = sqrt(ref_rate * (1 - ref_rate) / n) or 1e-9
        return (rate - ref_rate) / se
    pooled = (rate * n + ref_rate * ref_n) / (n + ref_n)
    se = sqrt(pooled * (1 - pooled) * (1 / n + 1 / ref_n)) or 1e-9
    return (rate - ref_rate) / se


def _psi_from_hist(expected, actual) -> float:
    e, a = np.clip(np.asarray(expected), 1e-6, None), np.clip(np.asarray(actual), 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_reference(bundle: dict, X: pd.DataFrame, n_quantiles: int = 10) -> dict:
    """Freeze the score distribution, the alert rate and a histogram of every input not expected to shift.

    Binary and near-constant inputs are binned by `drift.psi_edges` (the most common value gets a bin of its own).
    They used to be left out because their decile edges collapse: the five transaction-type one-hots, origEmptiedOut,
    destIsMerchant, destIsNew and orig_prior_txns_24h were never checked, so a change in the type mix was invisible
    (sprint studies A02, A04 and A07). An input with a single value in the reference is still left out: there is no
    distribution to compare a window with."""
    p = bundle["model"].predict_proba(X)[:, 1]
    thr = bundle.get("threshold", 0.5)
    feats = {}
    for c in X.columns:
        if c in EXPECTED_SHIFT:
            continue
        values = X[c].to_numpy(dtype=float)
        if len(values) == 0 or values.min() == values.max():
            continue
        edges = psi_edges(values, n_quantiles)
        feats[c] = {"edges": edges.tolist(), "hist": (np.histogram(values, edges)[0] / len(X)).tolist()}
    return {"n": int(len(X)), "threshold": thr, "alert_rate": float((p >= thr).mean()),
            "mean_score": float(p.mean()), "score_hist": score_hist(p), "features": feats}


def check_batch(bundle: dict, df: pd.DataFrame, ref: dict) -> dict:
    return check_features(bundle, matrix(bundle, df), ref)


def check_features(bundle: dict, X: pd.DataFrame, ref: dict) -> dict:
    """Same check on an already-engineered feature matrix (what the API logs).

    Time-of-day features are skipped (and listed under `skipped_features`) when the window spans less than a day:
    a few hours of traffic hold a few values of `hourOfDay`, so its PSI against the whole-day reference was above
    0.25 on every such window whatever the traffic did (median 10.5 on 1,000-row windows; sprint study A07)."""
    p = bundle["model"].predict_proba(X)[:, 1]
    thr = ref["threshold"]
    n, alert_rate = len(p), float((p >= thr).mean())
    z = alert_rate_z(alert_rate, n, ref["alert_rate"], ref.get("n"))
    score_psi = _psi_from_hist(ref["score_hist"], score_hist(p))
    span = window_span_steps(X)
    sub_day = span is not None and span < STEPS_PER_DAY
    feat_psi, skipped = {}, []
    for c, r in ref["features"].items():
        if c in X.columns:
            if sub_day and c in TIME_OF_DAY_FEATURES:
                skipped.append(c)
                continue
            hist = np.histogram(X[c], np.asarray(r["edges"]))[0] / max(len(X), 1)
            feat_psi[c] = _psi_from_hist(r["hist"], hist)
    worst = sorted(feat_psi.items(), key=lambda kv: -kv[1])[:5]

    reasons, level = [], 0
    if score_psi > PSI_ALERT:
        reasons.append(f"score distribution PSI {score_psi:.3f} > {PSI_ALERT}"); level = 2
    elif score_psi > PSI_WARN:
        reasons.append(f"score distribution PSI {score_psi:.3f} > {PSI_WARN}"); level = max(level, 1)
    if abs(z) > Z_ALERT:
        reasons.append(f"alert rate {alert_rate:.4%} vs reference {ref['alert_rate']:.4%} (z = {z:+.1f})"); level = 2
    for c, v in worst:
        if v > PSI_ALERT:
            reasons.append(f"feature {c} PSI {v:.3f} > {PSI_ALERT}"); level = 2
        elif v > PSI_WARN:
            reasons.append(f"feature {c} PSI {v:.3f} > {PSI_WARN}"); level = max(level, 1)
    return {"verdict": ["ok", "warn", "alert"][level], "n": n, "alert_rate": alert_rate,
            "reference_alert_rate": ref["alert_rate"], "alert_rate_z": float(z), "mean_score": float(p.mean()),
            "score_psi": score_psi, "top_feature_psi": dict(worst), "reasons": reasons,
            "window_span_steps": span, "skipped_features": skipped}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", nargs="?", help="raw PaySim-format CSV to check")
    p.add_argument("--reference", action="store_true", help="(re)build the reference from the validation split")
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--out", default=None)
    a = p.parse_args()
    bundle = joblib.load(a.model)
    path = reference_path()
    if a.reference or not path.exists():
        X_val, _ = load_split("val")
        ref = build_reference(bundle, X_val.reindex(columns=bundle["columns"], fill_value=0).astype(float))
        path.write_text(json.dumps(ref, indent=2))
        print(f"reference built from {ref['n']:,} validation rows: alert rate {ref['alert_rate']:.4%}, "
              f"{len(ref['features'])} features")
    if a.batch:
        ref = json.loads(path.read_text())
        result = check_batch(bundle, pd.read_csv(a.batch), ref)
        print(json.dumps(result, indent=2))
        if a.out:
            with open(a.out, "w") as f:
                json.dump(result, f, indent=2)
        raise SystemExit(0 if result["verdict"] != "alert" else 2)


if __name__ == "__main__":
    main()
