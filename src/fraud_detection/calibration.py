"""Probability calibration and selective prediction.

A raw classifier score is not a probability: a score of 0.9 from a class-weighted booster does not mean
90% of such transactions are fraud. We fit an isotonic calibrator on the validation split so the output
can be read as a probability, then use it for two safety behaviours:

1. A cost-derived decision threshold (flag when p * cost_fn > (1 - p) * cost_fp).
2. An abstain band around that threshold: cases inside it go to a human reviewer instead of being decided
   automatically. We sweep band widths and pick the one with the lowest auto-decision cost within a review budget.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

from fraud_detection import config
from fraud_detection.train import load_split

CALIBRATION_PATH = config.ROOT / "reports" / "calibration.md"


def expected_calibration_error(y, p, n_bins: int = 15) -> float:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def fit_calibrator(p_val, y_val) -> IsotonicRegression:
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p_val, y_val)


def cost_threshold(c_fn=config.COST_FALSE_NEGATIVE, c_fp=config.COST_FALSE_POSITIVE) -> float:
    """Flag when the expected cost of missing exceeds the cost of a false alarm."""
    return c_fp / (c_fn + c_fp)


def selective_table(y, p, t, c_fn=config.COST_FALSE_NEGATIVE, c_fp=config.COST_FALSE_POSITIVE) -> pd.DataFrame:
    """Sweep review bands [lo, hi) around t. Rows inside go to a human; the rest are decided automatically."""
    rows = []
    los = [t] + [t * f for f in (0.75, 0.5, 0.25, 0.1, 0.02)]
    his = [t] + [min(1.0, t * f) for f in (2, 4, 8)] + [0.5, 0.7, 0.9]
    for lo in los:
        for hi in his:
            # The table's four-decimal bounds are what main() stores as the deployed band, so score exactly that
            # band. Scoring the unrounded one described a rule that is not served: at a 1000:1 cost ratio a lower
            # bound of 0.00002 was stored as 0.0, a band that sends every row below `hi` to review.
            lo, hi = round(lo, 4), round(hi, 4)
            review = (p >= lo) & (p < hi)
            auto, pred = ~review, p >= t
            tp = int((auto & pred & (y == 1)).sum())
            fp = int((auto & pred & (y == 0)).sum())
            fn = int((auto & ~pred & (y == 1)).sum())
            rows.append({
                "lo": lo, "hi": hi, "review_rate": float(review.mean()),
                "frauds_in_review": int((review & (y == 1)).sum()),
                "auto_fn": fn, "auto_fp": fp, "auto_cost": c_fn * fn + c_fp * fp,
                "auto_precision": tp / max(tp + fp, 1), "auto_recall": tp / max(tp + fn, 1),
            })
    return pd.DataFrame(rows).drop_duplicates(subset=["lo", "hi"]).sort_values(["auto_cost", "review_rate"])


def choose_band(table: pd.DataFrame, review_budget: float) -> pd.Series:
    within = table[table.review_rate <= review_budget]
    return within.iloc[0] if len(within) else table.sort_values("review_rate").iloc[0]


def decide(p_cal: np.ndarray, t: float, band) -> np.ndarray:
    lo, hi = band
    p_cal = np.asarray(p_cal, dtype=float)
    out = np.where((p_cal >= lo) & (p_cal < hi), "review", np.where(p_cal >= t, "fraud", "legit"))
    # every comparison with NaN is False, so an undefined probability used to be allowed automatically
    return np.where(np.isnan(p_cal), "review", out)


def plot_reliability(y, p_raw, p_cal, path, n_bins=15, min_count=20):
    fig, ax = plt.subplots(figsize=(5.5, 5))
    bins = np.linspace(0, 1, n_bins + 1)
    for p, label, color in [(p_raw, "raw score", "steelblue"), (p_cal, "isotonic", "salmon")]:
        idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            m = idx == b
            if m.sum() >= min_count:
                xs.append(p[m].mean()); ys.append(y[m].mean())
        ax.plot(xs, ys, marker="o", label=label, color=color)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect")
    ax.set(xlabel="predicted probability", ylabel="observed fraud rate", title="Reliability (test)")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_selective(table, chosen, path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(table.review_rate * 100, table.auto_cost, s=18, alpha=0.7)
    ax.scatter([chosen.review_rate * 100], [chosen.auto_cost], s=80, color="salmon", label="chosen band", zorder=3)
    ax.set(xlabel="% of traffic sent to human review", ylabel="cost of automatic decisions",
           title="Coverage vs cost", xscale="symlog")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(metrics, t, chosen, table, path=None):
    path = path or CALIBRATION_PATH
    lines = [
        "# Calibration and selective prediction", "", f"_Data: {config.data_source()}._", "",
        "## Are the scores probabilities?", "",
        "Test-set calibration before and after isotonic regression fitted on the validation split.", "",
        "| | Brier score | ECE (15 bins) |", "|---|---|---|",
        f"| raw score | {metrics['brier_raw']:.5f} | {metrics['ece_raw']:.4f} |",
        f"| calibrated | {metrics['brier_cal']:.5f} | {metrics['ece_cal']:.4f} |", "",
        f"Cost-derived decision threshold on calibrated probability: **{t:.4f}** "
        f"(flag when p × {config.COST_FALSE_NEGATIVE:g} > (1 − p) × {config.COST_FALSE_POSITIVE:g}).", "",
        "## Human-in-the-loop review band", "",
        f"Chosen band: calibrated p in **[{chosen.lo}, {chosen.hi})** goes to a reviewer. "
        f"That is {chosen.review_rate:.2%} of traffic, and it contains {int(chosen.frauds_in_review)} test frauds "
        f"the model would otherwise have had to call on its own.", "",
        "| band lo | band hi | review % | frauds in review | auto FN | auto FP | auto cost "
        "| auto precision | auto recall |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for _, r in table.head(10).iterrows():
        # a DataFrame row is a float Series, so the counts printed as "29.0" without the casts
        lines.append(f"| {r.lo} | {r.hi} | {r.review_rate:.2%} | {int(r.frauds_in_review)} | {int(r.auto_fn)} | "
                     f"{int(r.auto_fp)} | "
                     f"{r.auto_cost:.0f} | {r.auto_precision:.3f} | {r.auto_recall:.3f} |")
    lines += ["", "Figures: `reports/figures/reliability.png`, `reports/figures/selective.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--review-budget", type=float, default=0.005, help="max share of traffic sent to review")
    a = p.parse_args()

    bundle = joblib.load(a.model)
    X_val, y_val = load_split("val")
    X_te, y_te = load_split("test")
    X_val = X_val.reindex(columns=bundle["columns"], fill_value=0)
    X_te = X_te.reindex(columns=bundle["columns"], fill_value=0)
    y_val, y_te = y_val.to_numpy(), y_te.to_numpy()

    p_val = bundle["model"].predict_proba(X_val)[:, 1]
    p_raw = bundle["model"].predict_proba(X_te)[:, 1]
    calibrator = fit_calibrator(p_val, y_val)
    p_cal = calibrator.predict(p_raw)

    metrics = {
        "brier_raw": float(brier_score_loss(y_te, p_raw)), "brier_cal": float(brier_score_loss(y_te, p_cal)),
        "ece_raw": expected_calibration_error(y_te, p_raw), "ece_cal": expected_calibration_error(y_te, p_cal),
    }
    t = cost_threshold()
    # The band is a decision rule, so it is chosen on validation; the test split only scores it. (Audit AUD-01:
    # it used to be chosen on test labels.)
    chosen_val = choose_band(selective_table(y_val, calibrator.predict(p_val), t), a.review_budget)
    table = selective_table(y_te, p_cal, t)
    match = table[(table.lo == chosen_val.lo) & (table.hi == chosen_val.hi)]
    chosen = match.iloc[0] if len(match) else chosen_val
    print(f"Brier raw {metrics['brier_raw']:.5f} -> cal {metrics['brier_cal']:.5f}; "
          f"ECE raw {metrics['ece_raw']:.4f} -> cal {metrics['ece_cal']:.4f}")
    print(f"cost threshold {t:.4f}; review band [{chosen.lo}, {chosen.hi}) = {chosen.review_rate:.2%} of traffic, "
          f"auto cost {chosen.auto_cost:.0f} (no-review cost {table[(table.lo == table.hi)].auto_cost.iloc[0]:.0f})")

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_reliability(y_te, p_raw, p_cal, config.FIGURES_DIR / "reliability.png")
    plot_selective(table, chosen, config.FIGURES_DIR / "selective.png")
    write_report(metrics, t, chosen, table)

    bundle.update({"calibrator": calibrator, "cost_threshold": t, "review_band": [float(chosen.lo), float(chosen.hi)]})
    joblib.dump(bundle, a.model)
    (config.MODELS_DIR / "calibration.json").write_text(json.dumps(
        {**metrics, "cost_threshold": t, "review_band": bundle["review_band"],
         "review_rate": float(chosen.review_rate)}, indent=2))
    print(f"wrote {CALIBRATION_PATH.relative_to(config.ROOT)}; calibrator saved into {a.model}")


if __name__ == "__main__":
    main()
