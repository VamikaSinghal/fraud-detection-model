"""Decision-policy sensitivity: how much of the operating point is model, and how much is policy?

Two numbers in this project are chosen by people, not learned from data: the cost of a missed fraud relative to a
false alarm, and how good the human reviewers are. Both are usually set once and forgotten. This module sweeps
them on the calibrated test scores and shows what moves.

1. Cost ratio. For each FN:FP ratio the cost-optimal threshold is 1/(1+ratio); we report the threshold, recall,
   precision, alert rate, the cost with no human review, and the best review band within the review budget with
   its cost. The operating point the business signs off on is a line on this table, not a property of the model.

2. Analyst accuracy. The review band only pays if the humans beat the model on exactly the cases the model finds
   hard. We take the chosen band and ask what the total cost is when reviewers decide each reviewed case correctly
   with probability a, for a from 60% to 100%, and compare it with auto-deciding the same cases. The break-even
   accuracy, and the model's own accuracy inside the band, say how good the review team has to be for the band
   to be worth having.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.calibration import choose_band, selective_table
from fraud_detection.train import load_split

POLICY_PATH = config.ROOT / "reports" / "policy.md"
RATIOS = (1, 2, 5, 10, 20, 50, 100)
ACCURACIES = (0.6, 0.7, 0.8, 0.9, 0.95, 1.0)
REVIEW_BUDGET = 0.005


def cost_ratio_sweep(y: np.ndarray, p: np.ndarray, ratios=RATIOS, review_budget: float = REVIEW_BUDGET,
                     y_val: np.ndarray | None = None, p_val: np.ndarray | None = None) -> pd.DataFrame:
    """Bands are chosen on validation (`y_val`, `p_val`) and scored on (`y`, `p`). Choosing them on the scored rows
    is test-set contamination (audit AUD-29); passing no validation data falls back to it only for unit tests."""
    sel_y, sel_p = (y, p) if y_val is None else (y_val, p_val)
    rows = []
    for r in ratios:
        t = 1.0 / (1.0 + r)
        pred = p >= t
        fn = int((~pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); tp = int((pred & (y == 1)).sum())
        chosen = choose_band(selective_table(sel_y, sel_p, t, c_fn=float(r), c_fp=1.0), review_budget)
        table = selective_table(y, p, t, c_fn=float(r), c_fp=1.0)
        match = table[(table.lo == chosen.lo) & (table.hi == chosen.hi)]
        band = match.iloc[0] if len(match) else chosen
        rows.append({"ratio": r, "threshold": t, "recall": tp / max(tp + fn, 1), "precision": tp / max(tp + fp, 1),
                     "alert_rate": float(pred.mean()), "cost_no_review": r * fn + fp,
                     "band_lo": float(band.lo), "band_hi": float(band.hi), "review_rate": float(band.review_rate),
                     "cost_with_review": float(band.auto_cost), "frauds_in_review": int(band.frauds_in_review)})
    return pd.DataFrame(rows)


def analyst_sweep(y: np.ndarray, p: np.ndarray, t: float, band: tuple[float, float], c_fn: float, c_fp: float,
                  accuracies=ACCURACIES) -> tuple[pd.DataFrame, dict]:
    lo, hi = band
    review = (p >= lo) & (p < hi)
    auto = ~review
    pred = p >= t
    auto_cost = c_fn * int((auto & ~pred & (y == 1)).sum()) + c_fp * int((auto & pred & (y == 0)).sum())
    n_fraud, n_legit = int((review & (y == 1)).sum()), int((review & (y == 0)).sum())
    # what the model alone would cost on the reviewed cases
    model_cost = c_fn * int((review & ~pred & (y == 1)).sum()) + c_fp * int((review & pred & (y == 0)).sum())
    model_acc = float((pred[review] == (y[review] == 1)).mean()) if review.any() else float("nan")
    rows = []
    for a in accuracies:
        review_cost = (1 - a) * (c_fn * n_fraud + c_fp * n_legit)
        rows.append({"analyst_accuracy": a, "expected_review_error_cost": review_cost,
                     "total_cost": auto_cost + review_cost, "total_cost_no_review": auto_cost + model_cost})
    # break-even: (1 - a*) * (c_fn n_f + c_fp n_l) = model_cost
    denom = c_fn * n_fraud + c_fp * n_legit
    break_even = 1 - model_cost / denom if denom else float("nan")
    return pd.DataFrame(rows), {"review_rate": float(review.mean()), "frauds_in_review": n_fraud,
                                "legit_in_review": n_legit, "model_accuracy_in_band": model_acc,
                                "model_cost_in_band": float(model_cost), "break_even_accuracy": float(break_even)}


def plot(sweep: pd.DataFrame, analysts: pd.DataFrame, info: dict, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].plot(sweep.ratio, sweep.cost_no_review, marker="o", label="no review")
    axes[0].plot(sweep.ratio, sweep.cost_with_review, marker="s", label="with review band")
    axes[0].set(title="Cost by FN:FP ratio", xlabel="cost of a missed fraud (false alarm = 1)", ylabel="test cost",
                xscale="log")
    ax2 = axes[0].twinx(); ax2.plot(sweep.ratio, sweep.recall, color="gray", ls="--", label="recall")
    ax2.set_ylabel("recall", color="gray")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].plot(analysts.analyst_accuracy, analysts.total_cost, marker="o", label="review band + analysts")
    axes[1].axhline(analysts.total_cost_no_review.iloc[0], color="gray", ls="--", label="model decides everything")
    if not np.isnan(info["break_even_accuracy"]):
        axes[1].axvline(info["break_even_accuracy"], color="salmon", ls=":", label="break-even accuracy")
    axes[1].set(title="Total cost vs analyst accuracy",
                xlabel="probability an analyst decides a reviewed case correctly", ylabel="test cost")
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(sweep: pd.DataFrame, analysts: pd.DataFrame, info: dict, ratio: float, band: tuple, path=None):
    path = path or POLICY_PATH
    L = ["# Decision-policy sensitivity", "", f"_Data: {config.data_source()}._", "",
         "Calibrated test scores; the threshold for a cost ratio r is 1/(1+r); the review band is the cheapest band "
         f"within a {REVIEW_BUDGET:.1%} review budget.", "",
         "## 1. The cost ratio is a policy knob", "",
         "| FN:FP | Threshold | Recall | Precision | Alert rate | Cost, no review | Band | Review rate | "
         "Cost, with review |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.ratio} | {r.threshold:.3f} | {r.recall:.3f} | {r.precision:.3f} | {r.alert_rate:.3%} | "
          f"{r.cost_no_review:.0f} | [{r.band_lo:.4f}, {r.band_hi:.4f}) | {r.review_rate:.2%} | "
          f"{r.cost_with_review:.0f} |" for r in sweep.itertuples()]
    lo_r, hi_r = sweep.iloc[0], sweep.iloc[-1]
    L += ["", f"Moving the ratio from {lo_r.ratio} to {hi_r.ratio} moves recall {lo_r.recall:.2f} -> {hi_r.recall:.2f} "
          f"and the alert rate {lo_r.alert_rate:.2%} -> {hi_r.alert_rate:.2%} without retraining anything. The "
          f"project's default is {ratio:g}; whoever owns the fraud budget should own that number.", "",
          "## 2. Review only helps if the reviewers beat the model where it is unsure", "",
          f"Band [{band[0]:.4f}, {band[1]:.4f}) sends {info['review_rate']:.2%} of traffic to review: "
          f"{info['frauds_in_review']} frauds and {info['legit_in_review']} legitimate transactions. The model alone "
          f"gets {info['model_accuracy_in_band']:.0%} of those right (cost {info['model_cost_in_band']:.0f}).", "",
          "| Analyst accuracy | Expected review error cost | Total cost | Total cost if the model decided instead |",
          "|---|---|---|---|"]
    L += [f"| {r.analyst_accuracy:.0%} | {r.expected_review_error_cost:.0f} | {r.total_cost:.0f} | "
          f"{r.total_cost_no_review:.0f} |" for r in analysts.itertuples()]
    be = info["break_even_accuracy"]
    L += ["", (f"Break-even analyst accuracy: **{be:.0%}**. Below that the review band costs more than letting the "
               "model decide, because the cases in the band are the ones where even the model is close to a coin flip "
               "and a tired reviewer is no better." if not np.isnan(be) else "No cases fall in the band."),
          "This is a reason to measure analyst agreement on the band, feed their decisions back as labels, and treat "
          "review capacity as part of the model's operating point rather than as a free safety net.", "",
          "Figure: `reports/figures/policy.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--review-budget", type=float, default=REVIEW_BUDGET)
    a = p.parse_args()
    bundle = joblib.load(a.model)
    if "calibrator" not in bundle:
        raise SystemExit("run fraud-calibrate first: the policy sweep needs calibrated probabilities")
    X_te, y_te = load_split("test"); X_val, y_val = load_split("val")
    X_te = X_te.reindex(columns=bundle["columns"], fill_value=0)
    X_val = X_val.reindex(columns=bundle["columns"], fill_value=0)
    y = y_te.to_numpy()
    p_cal = bundle["calibrator"].predict(bundle["model"].predict_proba(X_te)[:, 1])
    p_cal_val = bundle["calibrator"].predict(bundle["model"].predict_proba(X_val)[:, 1])
    ratio = config.COST_FALSE_NEGATIVE / config.COST_FALSE_POSITIVE
    sweep = cost_ratio_sweep(y, p_cal, review_budget=a.review_budget, y_val=y_val.to_numpy(), p_val=p_cal_val)
    print(sweep.round(4).to_string(index=False))
    band = tuple(bundle["review_band"])
    analysts, info = analyst_sweep(y, p_cal, bundle["cost_threshold"], band, config.COST_FALSE_NEGATIVE,
                                   config.COST_FALSE_POSITIVE)
    print(analysts.round(2).to_string(index=False)); print(info)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(sweep, analysts, info, config.FIGURES_DIR / "policy.png")
    write_report(sweep, analysts, info, ratio, band)
    (config.MODELS_DIR / "policy.json").write_text(json.dumps(
        {"default_ratio": ratio, "band": list(band), "sweep": sweep.to_dict(orient="records"),
         "analysts": analysts.to_dict(orient="records"), **info}, indent=2))
    print(f"wrote {POLICY_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
