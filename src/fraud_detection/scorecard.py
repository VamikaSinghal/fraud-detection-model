"""Trust scorecard: the best model on PR-AUC is not the best model on every axis that matters.

Model selection in this project is by validation PR-AUC. Everything else in the trust layer is measured for the
winner only. This module measures every saved model on the same held-out test split along the axes the rest of the
project cares about, so the choice can be made with all of them in view:

- accuracy: test PR-AUC, recall and precision at the model's own cost-tuned threshold;
- robustness: recall under the combined evasion attack; median counterfactual distance to the boundary;
- calibration: expected calibration error of the raw score;
- privacy: membership-inference AUC on training frauds;
- segment fairness: worst false-positive disparity across the audited segments;
- cost: validation cost at the tuned threshold.

Each axis is ranked across models, the ranks are shown next to the values, and the report says which model wins each
axis and whether any model dominates. A scorecard is not a decision; it is what makes the decision honest.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.adversarial import recall_under_attack
from fraud_detection.calibration import expected_calibration_error
from fraud_detection.counterfactual import search
from fraud_detection.fairness import audit, fit_edges
from fraud_detection.features import engineer, to_matrix
from fraud_detection.privacy import attack

SCORECARD_PATH = None  # report file; None means <config.ROOT>/reports/scorecard.md, looked up when it is written
MODELS = ("logistic_regression", "random_forest", "hist_gradient_boosting", "xgboost")
# axis -> (column, higher is better)
AXES = {"PR-AUC": ("pr_auc", True), "recall": ("recall", True), "precision": ("precision", True),
        "attack recall": ("attack_recall", True), "boundary distance": ("cf_distance", True),
        "calibration (ECE)": ("ece", False), "privacy (MI AUC)": ("mi_auc_fraud", False),
        "FPR disparity": ("disparity", False), "validation cost": ("val_cost", False)}


def scorecard_path():
    return SCORECARD_PATH or config.under_root("reports", "scorecard.md")


def measure(bundle: dict, threshold: float, train: pd.DataFrame, test: pd.DataFrame, X_tr, y_tr, X_te, y_te,
            cf_rows: int, seed: int = config.SEED, edges: dict | None = None) -> dict:
    cols = bundle["columns"]
    Xtr, Xte = X_tr.reindex(columns=cols, fill_value=0), X_te.reindex(columns=cols, fill_value=0)
    y = np.asarray(y_te)
    p = bundle["model"].predict_proba(Xte)[:, 1]
    pred = p >= threshold
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    out = {"name": bundle["name"], "threshold": float(threshold),
           "pr_auc": float(average_precision_score(y, p)),
           "recall": tp / max(int((y == 1).sum()), 1), "precision": tp / max(tp + fp, 1),
           "attack_recall": float(recall_under_attack(bundle, frauds, threshold, seed)["combined"]["recall"]),
           "ece": expected_calibration_error(y, p),
           "mi_auc_fraud": float(attack(bundle["model"], Xtr, y_tr, Xte, y_te, seed, n_boot=0)["auc_fraud"])}
    # `edges`: amount and origin-balance groups fitted on the training split (main passes fit_edges(train)), as in
    # reports/fairness.md (AUD-37); without them each frame's own quantiles define the groups
    _, summary = audit(test.reset_index(drop=True), pred.astype(int), edges=edges)
    out["disparity"] = float(summary["disparity_ratio"].max()) if len(summary) else float("nan")
    caught = test[pred & (y == 1)]
    if len(caught):
        res = search(bundle, caught.sample(n=min(cf_rows, len(caught)), random_state=seed), threshold)
        out["cf_distance"] = float(res.distance.median()) if res.flipped.any() else float("inf")
    else:
        out["cf_distance"] = float("nan")
    return out


def rank(df: pd.DataFrame) -> pd.DataFrame:
    """Rank each axis across models, 1 = best. A value that could not be measured (NaN: no fraud caught, so no
    boundary distance; no segment large enough to audit) ranks last, so it can never win an axis; an axis no model
    could be measured on is left out."""
    ranks = {}
    for axis, (col, higher) in AXES.items():
        if col in df.columns and df[col].notna().any():
            ranks[axis] = df[col].rank(ascending=not higher, method="min", na_option="bottom").astype(int)
    return pd.DataFrame(ranks, index=df.index)


def plot(df: pd.DataFrame, ranks: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    im = ax.imshow(ranks.to_numpy().T, cmap="RdYlGn_r", aspect="auto", vmin=1, vmax=max(len(df), 2))
    ax.set_xticks(range(len(df))); ax.set_xticklabels(df.name, rotation=20)
    ax.set_yticks(range(len(ranks.columns))); ax.set_yticklabels(ranks.columns)
    for i, model in enumerate(df.index):
        for j, axis in enumerate(ranks.columns):
            col = AXES[axis][0]
            v = df.loc[model, col]
            ax.text(i, j, f"{v:.3f}" if np.isfinite(v) else "-", ha="center", va="center", fontsize=8)
    ax.set(title="Trust scorecard: value (text) and rank (colour, green = best)")
    fig.colorbar(im, ax=ax, label="rank")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(df: pd.DataFrame, ranks: pd.DataFrame, best: str, path=None):
    path = path or scorecard_path()
    L = ["# Trust scorecard", "", f"_Data: {config.data_source()}._", "",
         f"Every saved model on the held-out test split at its own cost-tuned threshold. `{best}` is the model "
         "selected by validation PR-AUC. Ranks in brackets, 1 = best on that axis.", "",
         "| Axis | " + " | ".join(df.name) + " |", "|---|" + "---|" * len(df)]
    for axis, (col, _) in AXES.items():
        if col not in df.columns or axis not in ranks.columns:
            continue
        cells = []
        for m in df.index:
            v = df.loc[m, col]
            txt = ("-" if not np.isfinite(v) else f"{v:.4f}" if abs(v) < 10 else f"{v:.0f}")
            cells.append(f"{txt} ({ranks.loc[m, axis]})")
        L.append(f"| {axis} | " + " | ".join(cells) + " |")
    wins = {m: [a for a in ranks.columns if ranks.loc[m, a] == 1] for m in df.index}
    L += ["", "## Who wins what", ""]
    L += [f"- `{df.loc[m, 'name']}`: " + (", ".join(wins[m]) if wins[m] else "no axis") for m in df.index]
    dominant = [m for m in df.index if (ranks.loc[m] == 1).all()]
    mean_rank = ranks.mean(axis=1)
    L += ["", (f"`{df.loc[dominant[0], 'name']}` is best on every axis." if dominant else
               "No model dominates. Mean rank: " + ", ".join(f"`{df.loc[m, 'name']}` {mean_rank[m]:.1f}"
                                                            for m in mean_rank.sort_values().index) + ".")]
    b = df.index[df.name == best][0] if (df.name == best).any() else None
    if b is not None and not dominant:
        lost = [a for a in ranks.columns if ranks.loc[b, a] > 1]
        if lost:
            L.append("")
            L.append(f"The selected model `{best}` is not the best on: {', '.join(lost)}. "
                     "Each of those is a reason the selection rule (validation PR-AUC) should be a starting point "
                     "rather than the decision, and a reason the release gate checks more than PR-AUC.")
    L += ["", "Figure: `reports/figures/scorecard.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=list(MODELS))
    p.add_argument("--cf-rows", type=int, default=40, help="flagged frauds per model for the boundary distance")
    a = p.parse_args()
    thresholds = json.loads((config.MODELS_DIR / "thresholds.json").read_text())
    val = json.loads((config.MODELS_DIR / "metrics_val.json").read_text())
    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet").reset_index(drop=True)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    X_tr, y_tr = to_matrix(engineer(train)); X_te, y_te = to_matrix(engineer(test))
    edges = fit_edges(train)
    rows = []
    for name in a.models:
        path = config.MODELS_DIR / f"{name}.joblib"
        if not path.exists() or name not in thresholds:
            continue
        print(f"measuring {name}")
        b = joblib.load(path)
        r = measure(b, thresholds[name]["threshold"], train, test, X_tr, y_tr, X_te, y_te, a.cf_rows, edges=edges)
        r["val_cost"] = float(thresholds[name]["val_cost"])
        rows.append(r)
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    df = pd.DataFrame(rows)
    ranks = rank(df)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(df, ranks, config.FIGURES_DIR / "scorecard.png")
    write_report(df, ranks, val["best"])
    (config.MODELS_DIR / "scorecard.json").write_text(json.dumps(
        {"best": val["best"], "models": df.to_dict(orient="records"),
         "ranks": {df.loc[i, "name"]: {k: int(v) for k, v in ranks.loc[i].items()} for i in df.index}},
        indent=2, default=float))
    print(f"wrote {config.shown(scorecard_path())}")


if __name__ == "__main__":
    main()
