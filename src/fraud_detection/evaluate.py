"""Tune each model's decision threshold on validation by business cost, then score the test set.

Writes reports/results.md, PNG figures in reports/figures/, and models/thresholds.json. The best
model bundle (models/best.joblib) gets its tuned threshold attached for predict.py.
"""

import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from fraud_detection import config
from fraud_detection.train import load_split


def tune_threshold(y_true, proba, c_fn=config.COST_FALSE_NEGATIVE, c_fp=config.COST_FALSE_POSITIVE):
    """Pick the threshold minimising c_fn * FN + c_fp * FP on the given labels."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]  # last point has no threshold
    n_pos = int(np.sum(y_true))
    tp = recall * n_pos
    fp = np.where(precision > 0, tp / np.maximum(precision, 1e-12) - tp, 0.0)
    fn = n_pos - tp
    cost = c_fn * fn + c_fp * fp
    i = int(np.argmin(cost))
    return float(thresholds[i]), float(cost[i])


def test_metrics(y_true, proba, threshold):
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(threshold, 4),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred)), 4),
        "f1": round(float(f1_score(y_true, pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 6),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def feature_importance(bundle, X, y, n_sample=50_000, seed=config.SEED):
    """Model-native importance (gain / impurity / |coef|) plus permutation importance on a sample."""
    model, cols = bundle["model"], bundle["columns"]
    est = model[-1] if hasattr(model, "steps") else model
    if hasattr(est, "feature_importances_"):
        native = pd.Series(est.feature_importances_, index=cols, name="native")
    elif hasattr(est, "coef_"):
        native = pd.Series(np.abs(est.coef_[0]), index=cols, name="native")
    else:
        native = pd.Series(np.nan, index=cols, name="native")
    idx = X.sample(n=min(n_sample, len(X)), random_state=seed).index
    perm = permutation_importance(
        model, X.loc[idx], y.loc[idx], scoring="average_precision", n_repeats=3, random_state=seed, n_jobs=-1
    )
    out = pd.DataFrame({"native": native, "permutation": perm.importances_mean})
    return out.sort_values("permutation", ascending=False)


def plot_curves(curves, path_pr, path_roc):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in curves.items():
        pr, rc, _ = precision_recall_curve(y, p)
        ax.plot(rc, pr, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (test)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path_pr, dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for name, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, p):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC (test)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path_roc, dpi=120); plt.close(fig)


def plot_confusion(m, name, path):
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v:,}", ha="center", va="center", color="black" if v < cm.max() / 2 else "white")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["legit", "fraud"], yticklabels=["legit", "fraud"],
           xlabel="Predicted", ylabel="Actual", title=f"{name} @ threshold {m['threshold']}")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def plot_importance(imp, name, path, top=15):
    top_imp = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.barh(top_imp.index, top_imp["permutation"])
    ax.set(xlabel="Permutation importance (drop in PR-AUC)", title=f"{name}: top features")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_results(rows: dict, best: str, path=None):
    path = path or config.RESULTS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Results", "", f"_Data: {config.data_source()}._", "",
        (
            f"Test-set metrics at the threshold tuned on validation to minimise "
            f"`{config.COST_FALSE_NEGATIVE:g} * FN + {config.COST_FALSE_POSITIVE:g} * FP`. "
            f"Best model by validation PR-AUC: **{best}**."
        ),
        "",
        "| Model | PR-AUC | ROC-AUC | Precision | Recall | F1 | Accuracy | Threshold | TP | FP | FN |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in rows.items():
        lines.append(f"| {name} | {m['pr_auc']} | {m['roc_auc']} | {m['precision']} | {m['recall']} | "
                     f"{m['f1']} | {m['accuracy']} | {m['threshold']} | {m['tp']} | {m['fp']} | {m['fn']} |")
    figures = (
        "Figures: `reports/figures/pr_curve.png`, `roc_curve.png`, "
        f"`confusion_{best}.png`, `importance_{best}.png`."
    )
    lines += ["", figures, ""]
    path.write_text("\n".join(lines))


def main():
    matplotlib.use("Agg")  # headless; set here so notebook imports keep their inline backend
    X_val, y_val = load_split("val")
    X_te, y_te = load_split("test")
    metrics_path = config.MODELS_DIR / "metrics_val.json"
    if not metrics_path.exists():
        raise SystemExit("no models found; run fraud-train first")
    val_metrics = json.loads(metrics_path.read_text())
    best = val_metrics["best"]
    # only the models train.py registered; hardened/temporal bundles are evaluated by their own modules
    bundles = {name: joblib.load(config.MODELS_DIR / f"{name}.joblib") for name in val_metrics if name != "best"}
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rows, thresholds, curves = {}, {}, {}
    for name, b in bundles.items():
        Xv = X_val.reindex(columns=b["columns"], fill_value=0)
        Xt = X_te.reindex(columns=b["columns"], fill_value=0)
        thr, cost = tune_threshold(y_val, b["model"].predict_proba(Xv)[:, 1])
        p_te = b["model"].predict_proba(Xt)[:, 1]
        rows[name] = test_metrics(y_te, p_te, thr)
        thresholds[name] = {"threshold": thr, "val_cost": cost}
        curves[name] = (y_te, p_te)
        print(f"{name}: thr {thr:.4f} | test PR-AUC {rows[name]['pr_auc']} "
              f"P {rows[name]['precision']} R {rows[name]['recall']} F1 {rows[name]['f1']}")

    plot_curves(curves, config.FIGURES_DIR / "pr_curve.png", config.FIGURES_DIR / "roc_curve.png")
    plot_confusion(rows[best], best, config.FIGURES_DIR / f"confusion_{best}.png")
    Xt_best = X_te.reindex(columns=bundles[best]["columns"], fill_value=0)
    imp = feature_importance(bundles[best], Xt_best, y_te)
    imp.to_csv(config.FIGURES_DIR / f"importance_{best}.csv")
    plot_importance(imp, best, config.FIGURES_DIR / f"importance_{best}.png")

    (config.MODELS_DIR / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    (config.MODELS_DIR / "test_metrics.json").write_text(json.dumps(rows, indent=2))
    best_bundle = {**bundles[best], "threshold": thresholds[best]["threshold"]}
    joblib.dump(best_bundle, config.MODELS_DIR / "best.joblib")
    write_results(rows, best)
    print(f"wrote {config.RESULTS_PATH.relative_to(config.ROOT)} and figures; best = {best}")


if __name__ == "__main__":
    main()
