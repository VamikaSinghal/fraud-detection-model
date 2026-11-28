"""Conformal prediction: a distribution-free way for the model to say "I am not sure".

Split conformal with class-conditional (Mondrian) calibration on the validation split. For each class c
we take the nonconformity score 1 - p_c and its (1 - alpha) quantile over validation rows of that class.
A new transaction's prediction set contains every class whose score is below that class's quantile.
The guarantee: for each class, P(true class is in the set) >= 1 - alpha, with no assumption about the
model being calibrated or the classes being balanced. Sets of size two (or zero) are routed to review.

We compare this to the isotonic review band from `calibration.py` on the same axis: share of traffic
sent to review versus the cost of the automatic decisions.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from fraud_detection import config
from fraud_detection.train import load_split

CONFORMAL_PATH = config.ROOT / "reports" / "conformal.md"
ALPHAS = (0.01, 0.02, 0.05, 0.10, 0.20)


def _probs(bundle, X):
    """Raw model scores. The isotonic calibrator is fitted on the validation split, which is also the conformal
    calibration set; scoring with it would make validation and test scores non-exchangeable and void the coverage
    guarantee (audit AUD-02). Conformal sets need any fixed score function, not a calibrated one."""
    return bundle["model"].predict_proba(X)[:, 1]


def fit_quantiles(p_fraud_val: np.ndarray, y_val: np.ndarray, alpha: float) -> dict:
    """Class-conditional nonconformity quantiles with the finite-sample correction."""
    q = {}
    for c, name in ((0, "legit"), (1, "fraud")):
        pc = p_fraud_val if c == 1 else 1 - p_fraud_val
        scores = 1 - pc[y_val == c]
        n = len(scores)
        k = int(np.ceil((n + 1) * (1 - alpha)))
        # with too few calibration points for this alpha the valid quantile is +inf: always include the class
        # (audit AUD-03: it used to be clamped to the largest score, which silently under-covers)
        q[name] = float(np.sort(scores)[k - 1]) if 0 < k <= n else 1.0
    return {"alpha": alpha, "q_legit": q["legit"], "q_fraud": q["fraud"], "n_legit": int((y_val == 0).sum()),
            "n_fraud": int((y_val == 1).sum())}


def prediction_sets(p_fraud: np.ndarray, quantiles: dict) -> tuple[np.ndarray, np.ndarray]:
    """Boolean membership arrays (in_legit, in_fraud)."""
    in_legit = (1 - (1 - p_fraud)) <= quantiles["q_legit"]
    in_fraud = (1 - p_fraud) <= quantiles["q_fraud"]
    return in_legit, in_fraud


def decide(p_fraud: np.ndarray, quantiles: dict) -> np.ndarray:
    in_legit, in_fraud = prediction_sets(p_fraud, quantiles)
    return np.where(in_legit & ~in_fraud, "legit", np.where(in_fraud & ~in_legit, "fraud", "review"))


def evaluate(p_fraud: np.ndarray, y: np.ndarray, quantiles: dict,
             c_fn=config.COST_FALSE_NEGATIVE, c_fp=config.COST_FALSE_POSITIVE) -> dict:
    in_legit, in_fraud = prediction_sets(p_fraud, quantiles)
    dec = decide(p_fraud, quantiles)
    auto = dec != "review"
    fn = int((auto & (dec == "legit") & (y == 1)).sum())
    fp = int((auto & (dec == "fraud") & (y == 0)).sum())
    return {
        "alpha": quantiles["alpha"],
        "coverage_legit": float(in_legit[y == 0].mean()) if (y == 0).any() else float("nan"),
        "coverage_fraud": float(in_fraud[y == 1].mean()) if (y == 1).any() else float("nan"),
        "review_rate": float((~auto).mean()), "frauds_in_review": int(((~auto) & (y == 1)).sum()),
        "auto_fn": fn, "auto_fp": fp, "auto_cost": c_fn * fn + c_fp * fp,
    }


def isotonic_band_point(bundle, p_raw_test, y, c_fn=config.COST_FALSE_NEGATIVE, c_fp=config.COST_FALSE_POSITIVE):
    """The calibration.py review band, scored on the same test rows, for the comparison."""
    if "review_band" not in bundle or "calibrator" not in bundle:
        return None
    p_cal_test = bundle["calibrator"].predict(p_raw_test)
    lo, hi = bundle["review_band"]
    t = bundle["cost_threshold"]
    review = (p_cal_test >= lo) & (p_cal_test < hi)
    pred = p_cal_test >= t
    fn = int((~review & ~pred & (y == 1)).sum()); fp = int((~review & pred & (y == 0)).sum())
    return {"review_rate": float(review.mean()), "auto_cost": c_fn * fn + c_fp * fp, "auto_fn": fn, "auto_fp": fp}


def plot(rows, iso, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot([r["review_rate"] * 100 for r in rows], [r["auto_cost"] for r in rows], marker="o", label="conformal")
    for r in rows:
        ax.annotate(f"α={r['alpha']}", (r["review_rate"] * 100, r["auto_cost"]), fontsize=7, xytext=(3, 3),
                    textcoords="offset points")
    if iso:
        ax.scatter([iso["review_rate"] * 100], [iso["auto_cost"]], color="salmon", s=70, zorder=3,
                   label="isotonic band")
    ax.set(xlabel="% of traffic sent to review", ylabel="cost of automatic decisions", xscale="symlog",
           title="Abstention: conformal sets vs isotonic review band")
    ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(rows, iso, chosen, path=None):
    path = path or CONFORMAL_PATH
    lines = ["# Conformal prediction", "", f"_Data: {config.data_source()}._", "",
             "Class-conditional split conformal on the validation split, evaluated on the test split. "
             "`coverage` is the share of each class whose true label is inside its prediction set; the guarantee "
             "is coverage >= 1 - alpha per class. A set of size two or zero is sent to review.", "",
             "| alpha | coverage legit | coverage fraud | review % | frauds in review | auto FN | auto FP "
             "| auto cost |",
             "|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r['alpha']} | {r['coverage_legit']:.4f} | {r['coverage_fraud']:.3f} | {r['review_rate']:.2%} | "
              f"{r['frauds_in_review']} | {r['auto_fn']} | {r['auto_fp']} | {r['auto_cost']:.0f} |" for r in rows]
    lines += ["", f"Chosen alpha for the saved bundle: **{chosen['alpha']}** "
              "(lowest auto cost within the review budget).", ""]
    if iso:
        lines += ["## Versus the isotonic review band", "",
                  f"The band from `calibration.py` sends {iso['review_rate']:.2%} of traffic to review at auto cost "
                  f"{iso['auto_cost']:.0f}. Conformal sets give a per-class coverage guarantee the band does not; "
                  "the band is tuned directly on cost. The figure shows which dominates at your review budget.", ""]
    lines += ["Figure: `reports/figures/conformal.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--review-budget", type=float, default=0.005)
    a = p.parse_args()
    bundle = joblib.load(a.model)
    X_val, y_val = load_split("val"); X_te, y_te = load_split("test")
    X_val = X_val.reindex(columns=bundle["columns"], fill_value=0)
    X_te = X_te.reindex(columns=bundle["columns"], fill_value=0)
    y_val, y_te = y_val.to_numpy(), y_te.to_numpy()
    p_val, p_te = _probs(bundle, X_val), _probs(bundle, X_te)

    rows = [evaluate(p_te, y_te, fit_quantiles(p_val, y_val, alpha)) for alpha in ALPHAS]
    for r in rows:
        print(f"alpha {r['alpha']:.2f}: coverage legit {r['coverage_legit']:.4f} fraud {r['coverage_fraud']:.3f} | "
              f"review {r['review_rate']:.2%} | auto cost {r['auto_cost']:.0f}")
    # alpha is chosen on validation (in-sample there), never on test (audit AUD-03)
    val_rows = [evaluate(p_val, y_val, fit_quantiles(p_val, y_val, alpha)) for alpha in ALPHAS]
    within = ([r for r in val_rows if r["review_rate"] <= a.review_budget]
              or [min(val_rows, key=lambda r: r["review_rate"])])
    chosen_alpha = min(within, key=lambda r: r["auto_cost"])["alpha"]
    chosen = next(r for r in rows if r["alpha"] == chosen_alpha)
    iso = isotonic_band_point(bundle, p_te, y_te)
    if iso:
        print(f"isotonic band: review {iso['review_rate']:.2%} | auto cost {iso['auto_cost']:.0f}")

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(rows, iso, config.FIGURES_DIR / "conformal.png")
    write_report(rows, iso, chosen)
    bundle["conformal"] = fit_quantiles(p_val, y_val, chosen["alpha"])
    joblib.dump(bundle, a.model)
    (config.MODELS_DIR / "conformal.json").write_text(json.dumps({"rows": rows, "isotonic_band": iso,
                                                                   "chosen": bundle["conformal"]}, indent=2))
    print(f"wrote {CONFORMAL_PATH.relative_to(config.ROOT)}; quantiles saved into {a.model}")


if __name__ == "__main__":
    main()
