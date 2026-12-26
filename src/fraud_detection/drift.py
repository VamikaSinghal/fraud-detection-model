"""Temporal validation and drift monitoring.

A random split lets the model peek at the future. Here we split by time instead (train on the earliest
70% of steps, test on the last 15%), measure how much each feature's distribution shifts (population
stability index), and track day-by-day alert rate, fraud rate and recall through the test period, the
way a deployed model would be monitored.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

from fraud_detection import config
from fraud_detection.evaluate import test_metrics, tune_threshold
from fraud_detection.features import engineer, to_matrix
from fraud_detection.train import fit

DRIFT_PATH = config.ROOT / "reports" / "drift.md"


def psi_edges(expected: np.ndarray, bins: int = 10) -> np.ndarray:
    """Bin edges for the PSI: quantiles of `expected`, open-ended at both sides.

    When the quantiles collapse (a binary flag, a one-hot type column, or one value holding almost all the mass) the
    most common value gets a bin of its own and the remainder is quantile-binned. Before this, such features got a
    PSI of 0.0 whatever happened to them: a flag going from 10% to 90% of rows read as "no drift" (sprint A07)."""
    expected = np.asarray(expected, dtype=float)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) >= 3:
        edges[0], edges[-1] = -np.inf, np.inf
        return edges
    values, counts = np.unique(expected, return_counts=True)
    mode = values[counts.argmax()]
    rest = expected[expected != mode]
    inner = np.quantile(rest, np.linspace(0, 1, bins)) if len(rest) else np.array([])
    return np.unique(np.r_[-np.inf, mode, np.nextafter(mode, np.inf), inner, np.inf])


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index between two samples, with quantile bins from `expected` (see `psi_edges`)."""
    edges = psi_edges(expected, bins)
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def temporal_split(df: pd.DataFrame):
    q70, q85 = df["step"].quantile([0.70, 0.85])
    return df[df.step <= q70], df[(df.step > q70) & (df.step <= q85)], df[df.step > q85]


TIME_INDEX_FEATURES = ("step", "dayOfMonth")  # shift by construction in a temporal split; not real drift
# cumulative per-account counts only grow as history accumulates; the windowed 24h count is the stationary form
CUMULATIVE_FEATURES = ("dest_prior_txns", "dest_prior_amount", "orig_prior_txns", "orig_prior_amount")
EXPECTED_SHIFT = TIME_INDEX_FEATURES + CUMULATIVE_FEATURES


def feature_psi(X_early: pd.DataFrame, X_late: pd.DataFrame) -> pd.Series:
    cols = [c for c in X_early.columns if c not in EXPECTED_SHIFT]
    return pd.Series({c: psi(X_early[c].astype(float).to_numpy(), X_late[c].astype(float).to_numpy())
                      for c in cols}).sort_values(ascending=False)


def daily_monitoring(test: pd.DataFrame, proba: np.ndarray, thr: float) -> pd.DataFrame:
    """Per-day counts and rates. Recall is undefined (NaN) on a day without frauds and precision on a day without
    alerts; they used to read 0.00, which looks like a collapse of the model on a quiet day (sprint A07)."""
    d = pd.DataFrame({"day": test["step"].to_numpy() // 24, "y": test[config.TARGET].to_numpy(),
                      "alert": proba >= thr, "score": proba})
    d["hit"] = d["alert"] & (d["y"] == 1)
    g = d.groupby("day")
    frauds, alerts, hits = g["y"].sum(), g["alert"].sum(), g["hit"].sum()
    out = pd.DataFrame({
        "transactions": g.size(), "fraud_rate": g["y"].mean(), "alert_rate": g["alert"].mean(),
        "mean_score": g["score"].mean(),
        "recall": (hits / frauds.where(frauds > 0)).astype(float),
        "precision": (hits / alerts.where(alerts > 0)).astype(float),
    })
    return out


def plot(psi_s: pd.Series, daily: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    top = psi_s.head(12).iloc[::-1]
    colors = ["salmon" if v > 0.25 else "orange" if v > 0.10 else "steelblue" for v in top]
    axes[0].barh(top.index, top.values, color=colors)
    axes[0].axvline(0.10, ls="--", c="orange", lw=0.8); axes[0].axvline(0.25, ls="--", c="salmon", lw=0.8)
    axes[0].set(title="Feature drift, early vs late (PSI)", xlabel="PSI  (0.10 moderate, 0.25 major)")
    ax = axes[1]
    ax.plot(daily.index, daily.alert_rate, marker="o", ms=3, label="alert rate")
    ax.plot(daily.index, daily.fraud_rate, marker="s", ms=3, label="true fraud rate")
    ax.set(title="Daily monitoring over the held-out period", xlabel="simulated day", ylabel="rate")
    ax2 = ax.twinx()
    ax2.plot(daily.index, daily.recall, color="gray", ls=":", label="recall")
    ax2.set(ylabel="recall", ylim=(0, 1.05))
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


UNDEFINED = "—"  # how the daily table prints a rate with no denominator that day


def _daily_rate(v: float) -> str:
    """Recall or precision for the daily table. NaN (no frauds, or no alerts, that day) used to print as 'nan'."""
    return UNDEFINED if pd.isna(v) else f"{v:.2f}"


def write_report(random_m, temporal_m, psi_s, daily, path=None):
    path = path or DRIFT_PATH
    flagged = psi_s[psi_s > 0.10]
    lines = [
        "# Temporal validation and drift", "", f"_Data: {config.data_source()}._", "",
        "## Random split vs time-based split", "",
        "Same model class, same features. The temporal model is trained on the earliest 70% of steps and "
        "tested on the last 15%, which is how it would actually be used.", "",
        "| Split | PR-AUC | ROC-AUC | Precision | Recall | F1 | Threshold |", "|---|---|---|---|---|---|---|",
        f"| random | {random_m['pr_auc']} | {random_m['roc_auc']} | {random_m['precision']} | {random_m['recall']} | "
        f"{random_m['f1']} | {random_m['threshold']} |",
        f"| temporal | {temporal_m['pr_auc']} | {temporal_m['roc_auc']} | {temporal_m['precision']} | "
        f"{temporal_m['recall']} | {temporal_m['f1']} | {temporal_m['threshold']} |", "",
        "## Feature drift (PSI, early 70% vs last 15%)", "",
        f"Excluded as shifting by construction: time index ({', '.join(TIME_INDEX_FEATURES)}) and cumulative "
        f"per-account counts ({', '.join(CUMULATIVE_FEATURES)}), which only grow as history accumulates. "
        "The windowed `*_prior_txns_24h` features are the stationary form and are included.", "",
        (f"{len(flagged)} feature(s) above the 0.10 moderate-drift line: {', '.join(flagged.index)}."
         if len(flagged) else "No feature crosses the 0.10 moderate-drift line."), "",
        "| Feature | PSI |", "|---|---|",
    ]
    lines += [f"| {k} | {v:.4f} |" for k, v in psi_s.head(10).items()]
    lines += ["", "## Daily monitoring (held-out period)", "",
              "Alert rate and mean score are available without labels, so they are the signals to watch in production. "
              "Fraud rate, recall and precision need labels and arrive later.", "",
              "| Day | Transactions | Fraud rate | Alert rate | Mean score | Recall | Precision |",
              "|---|---|---|---|---|---|---|"]
    lines += [f"| {d} | {r.transactions:,} | {r.fraud_rate:.4%} | {r.alert_rate:.4%} | {r.mean_score:.4f} | "
              f"{_daily_rate(r.recall)} | {_daily_rate(r.precision)} |" for d, r in daily.iterrows()]
    if daily[["recall", "precision"]].isna().to_numpy().any():
        lines += ["", f"{UNDEFINED}: undefined (recall on a day without frauds, precision on a day without alerts)."]
    lines += ["", "Figure: `reports/figures/drift.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    a = p.parse_args()

    bundle = joblib.load(a.model)
    parts = [pd.read_parquet(config.PROCESSED_DIR / f"{n}.parquet") for n in ("train", "val", "test")]
    full = pd.concat(parts, ignore_index=True)
    tr, va, te = temporal_split(full)
    print(f"temporal split: train {len(tr):,} (steps ≤ {tr.step.max()}), val {len(va):,}, test {len(te):,} "
          f"(steps > {va.step.max()})")

    X_tr, y_tr = to_matrix(engineer(tr)); X_va, y_va = to_matrix(engineer(va)); X_te, y_te = to_matrix(engineer(te))
    cols = bundle["columns"]
    X_tr, X_va, X_te = (x.reindex(columns=cols, fill_value=0) for x in (X_tr, X_va, X_te))

    psi_s = feature_psi(X_tr, X_te)
    print("top PSI:", ", ".join(f"{k}={v:.3f}" for k, v in psi_s.head(5).items()))

    model = clone(bundle["model"])
    fit(model, bundle["name"], X_tr, y_tr, X_va, y_va)
    thr, _ = tune_threshold(y_va, model.predict_proba(X_va)[:, 1])
    p_te = model.predict_proba(X_te)[:, 1]
    temporal_m = test_metrics(y_te.to_numpy(), p_te, thr)

    rand_test = parts[2]
    Xr, yr = to_matrix(engineer(rand_test))
    random_m = test_metrics(yr.to_numpy(), bundle["model"].predict_proba(Xr.reindex(columns=cols, fill_value=0))[:, 1],
                            bundle.get("threshold", 0.5))
    print(f"PR-AUC random {random_m['pr_auc']} vs temporal {temporal_m['pr_auc']}; "
          f"recall {random_m['recall']} vs {temporal_m['recall']}")

    daily = daily_monitoring(te, p_te, thr)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(psi_s, daily, config.FIGURES_DIR / "drift.png")
    write_report(random_m, temporal_m, psi_s, daily)
    joblib.dump({"name": bundle["name"], "model": model, "columns": cols, "threshold": thr},
                config.MODELS_DIR / "temporal.joblib")
    (config.MODELS_DIR / "drift.json").write_text(json.dumps(
        {"random": random_m, "temporal": temporal_m, "psi": psi_s.round(5).to_dict()}, indent=2))
    print(f"wrote {DRIFT_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
