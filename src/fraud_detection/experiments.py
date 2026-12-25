"""Training experiments that answer two questions a reviewer always asks.

1. Cost-sensitive training or post-hoc thresholding? We compare, for the best model class: no weighting,
   balanced class weights, and sample weights equal to the business cost ratio, each with the default 0.5
   threshold and with a threshold tuned on validation by cost. The metric that matters is test cost.
2. How much data does it need? A learning curve of validation and test PR-AUC against training fraction.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.evaluate import test_metrics, tune_threshold
from fraud_detection.train import load_split

EXPERIMENTS_PATH = config.ROOT / "reports" / "experiments.md"
FRACTIONS = (0.05, 0.10, 0.25, 0.50, 1.00)


def _final_step(model):
    """(parameter prefix, estimator) of the step that is actually fitted: the last step of a Pipeline (train.py's
    logistic regression is `StandardScaler -> LogisticRegression`), otherwise the model itself."""
    if hasattr(model, "steps"):
        name, est = model.steps[-1]
        return f"{name}__", est
    return "", model


def _fit(model, X, y, weighting: str):
    if weighting == "cost":
        w = np.where(y == 1, config.COST_FALSE_NEGATIVE, config.COST_FALSE_POSITIVE)
        prefix, _ = _final_step(model)  # a Pipeline only accepts step-prefixed fit parameters
        model.fit(X, y, **{f"{prefix}sample_weight": w})
    else:
        model.fit(X, y)
    return model


def _configured(base, weighting: str, strict: bool = True):
    """A copy of `base` with its class weighting set for `weighting`.

    For a model whose weighting cannot be switched (no `class_weight` on its fitted step), `strict` (the weighting
    study) raises instead of reporting the model under a weighting it does not use (the rows would be mislabeled);
    otherwise (the learning curve, which compares training sizes, not weightings) the copy keeps the model's own
    weighting, as it did before Pipelines were handled."""
    m = clone(base)
    prefix, est = _final_step(m)
    if "class_weight" not in est.get_params():
        if strict:
            raise ValueError(f"cannot set class weighting on {type(est).__name__}: it has no class_weight parameter")
        return m
    m.set_params(**{f"{prefix}class_weight": "balanced" if weighting == "balanced" else None})
    return m


def weighting_study(bundle, X_tr, y_tr, X_val, y_val, X_te, y_te) -> pd.DataFrame:
    rows = []
    for weighting in ("none", "balanced", "cost"):
        model = _fit(_configured(bundle["model"], weighting), X_tr, y_tr, weighting)
        p_val, p_te = model.predict_proba(X_val)[:, 1], model.predict_proba(X_te)[:, 1]
        tuned, _ = tune_threshold(y_val, p_val)
        for thr_name, thr in (("0.5", 0.5), ("tuned", tuned)):
            m = test_metrics(y_te, p_te, thr)
            cost = config.COST_FALSE_NEGATIVE * m["fn"] + config.COST_FALSE_POSITIVE * m["fp"]
            rows.append({"weighting": weighting, "threshold": thr_name, "thr_value": round(thr, 4),
                         "test_cost": cost, **{k: m[k] for k in ("pr_auc", "precision", "recall", "f1", "fp", "fn")}})
            print(f"  {weighting:9s} thr {thr_name:5s} ({thr:.4f})  cost {cost:6.0f}  PR-AUC {m['pr_auc']:.4f}  "
                  f"P {m['precision']:.3f} R {m['recall']:.3f}")
    return pd.DataFrame(rows)


def learning_curve(bundle, X_tr, y_tr, X_val, y_val, X_te, y_te, fractions=FRACTIONS, seed=config.SEED) -> pd.DataFrame:
    rows = []
    for f in fractions:
        if f < 1.0:
            idx = X_tr.groupby(y_tr, group_keys=False).apply(
                lambda g, frac=f: g.sample(frac=frac, random_state=seed)).index
            Xs, ys = X_tr.loc[idx], y_tr.loc[idx]
        else:
            Xs, ys = X_tr, y_tr
        model = _fit(_configured(bundle["model"], "balanced", strict=False), Xs, ys, "balanced")
        rows.append({"fraction": f, "n_train": int(len(Xs)), "n_fraud": int(ys.sum()),
                     "val_pr_auc": float(average_precision_score(y_val, model.predict_proba(X_val)[:, 1])),
                     "test_pr_auc": float(average_precision_score(y_te, model.predict_proba(X_te)[:, 1]))})
        print(f"  {f:4.0%} of train ({len(Xs):,} rows, {int(ys.sum())} frauds): val {rows[-1]['val_pr_auc']:.4f} "
              f"test {rows[-1]['test_pr_auc']:.4f}")
    return pd.DataFrame(rows)


def plot(w: pd.DataFrame, lc: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    labels = [f"{r.weighting}\nthr {r.threshold}" for r in w.itertuples()]
    colors = ["salmon" if r.threshold == "0.5" else "steelblue" for r in w.itertuples()]
    axes[0].bar(labels, w.test_cost, color=colors)
    axes[0].set(title="Test cost by weighting and threshold policy", ylabel="10·FN + FP")
    axes[0].tick_params(axis="x", labelsize=8)
    axes[1].plot(lc.n_train, lc.val_pr_auc, marker="o", label="validation")
    axes[1].plot(lc.n_train, lc.test_pr_auc, marker="s", label="test")
    axes[1].set(title="Learning curve", xlabel="training rows", ylabel="PR-AUC", xscale="log"); axes[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(w: pd.DataFrame, lc: pd.DataFrame, model_name: str, path=None):
    path = path or EXPERIMENTS_PATH
    best = w.sort_values("test_cost").iloc[0]
    lines = ["# Training experiments", "", f"_Data: {config.data_source()}._", "",
             f"Model class: `{model_name}`.", "",
             "## Cost-sensitive training vs post-hoc thresholding", "",
             f"Cost = {config.COST_FALSE_NEGATIVE:g}·FN + {config.COST_FALSE_POSITIVE:g}·FP on the test split.", "",
             "| Weighting | Threshold | Value | Test cost | PR-AUC | Precision | Recall | F1 | FP | FN |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    lines += [f"| {r.weighting} | {r.threshold} | {r.thr_value} | {r.test_cost:.0f} | {r.pr_auc} | {r.precision} | "
              f"{r.recall} | {r.f1} | {r.fp} | {r.fn} |" for r in w.itertuples()]
    piv = w.pivot(index="weighting", columns="threshold", values="test_cost")
    thr_gain = float((piv["0.5"] - piv["tuned"]).max())
    lines += ["", f"Lowest cost: **{best.weighting} weighting, {best.threshold} threshold** ({best.test_cost:.0f}).",
              f"Tuning the threshold instead of using 0.5 saves up to {thr_gain:.0f} cost units for the same model; "
              f"the weighting scheme moves test PR-AUC between {w.pr_auc.min():.3f} and {w.pr_auc.max():.3f}. "
              "Both levers matter; neither replaces the other.", "",
              "## Learning curve", "", "| Train fraction | Rows | Frauds | Val PR-AUC | Test PR-AUC |",
              "|---|---|---|---|---|"]
    lines += [f"| {r.fraction:.0%} | {r.n_train:,} | {r.n_fraud} | {r.val_pr_auc:.4f} | {r.test_pr_auc:.4f} |"
              for r in lc.itertuples()]
    lines += ["", "Figure: `reports/figures/experiments.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--fractions", nargs="*", type=float, default=list(FRACTIONS))
    a = p.parse_args()
    bundle = joblib.load(a.model)
    X_tr, y_tr = load_split("train"); X_val, y_val = load_split("val"); X_te, y_te = load_split("test")
    cols = bundle["columns"]
    X_tr, X_val, X_te = (x.reindex(columns=cols, fill_value=0) for x in (X_tr, X_val, X_te))
    y_val_np, y_te_np = y_val.to_numpy(), y_te.to_numpy()

    print("weighting study")
    w = weighting_study(bundle, X_tr, y_tr, X_val, y_val_np, X_te, y_te_np)
    print("learning curve")
    lc = learning_curve(bundle, X_tr, y_tr, X_val, y_val_np, X_te, y_te_np, fractions=a.fractions)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(w, lc, config.FIGURES_DIR / "experiments.png")
    write_report(w, lc, bundle["name"])
    (config.MODELS_DIR / "experiments.json").write_text(json.dumps(
        {"weighting": w.to_dict(orient="records"), "learning_curve": lc.to_dict(orient="records")}, indent=2))
    print(f"wrote {EXPERIMENTS_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
