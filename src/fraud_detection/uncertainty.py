"""Epistemic uncertainty from a bootstrap ensemble, and what it is good for.

We train K copies of the best model class on bootstrap resamples of the training split. The spread of
their predictions on a transaction is a measure of how much the data pins down the answer there. Two
uses are evaluated:

1. Attack detection. Evasion attacks push transactions into regions the training data covers poorly, so
   the ensemble should disagree more on attacked frauds than on clean traffic. We measure that directly.
2. A third way to abstain. Routing the most-disagreed-on transactions to review is compared with the
   isotonic band and conformal sets on the same review-rate vs auto-cost axis.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.utils.class_weight import compute_class_weight

from fraud_detection import config
from fraud_detection.adversarial import ATTACKS
from fraud_detection.features import matrix
from fraud_detection.train import fit, load_split

UNCERTAINTY_PATH = config.ROOT / "reports" / "uncertainty.md"
# What the independent audit concluded about the disagreement ratio the report gives (docs/audit_findings.json AUD-11,
# evidence E10 of scripts/audit_reproduce.py). The ratio alone supports no conclusion, so the report draws none.
SPREAD_VERDICT = ("The independent audit found that the ratio mostly reflects the score (the members' spread is near "
                  "zero when their mean score is near 0 or 1, and attacked frauds get intermediate scores) and that "
                  "the disagreement adds little beyond the score itself, so spread is not established as an attack "
                  "signal (audit AUD-11, on the project's synthetic data).")


def train_ensemble(bundle: dict, X_tr, y_tr, X_val, y_val, k: int = 5, seed: int = config.SEED) -> list:
    """K copies of the bundle's model, each fitted to its own bootstrap resample of the training split.

    A member that early-stops on a hold-out of its fit rows (HistGradientBoosting) stops on its out-of-bag rows
    instead, the training rows its resample did not draw: left to itself it holds out a tenth of the resample, and a
    row drawn more than once can sit on both sides (about 59% of that hold-out, docs/privacy_deep_audit.md P-09).
    The out-of-bag rows get the class weights the fitted rows get, as sklearn's own hold-out does."""
    rng = np.random.default_rng(seed)
    members = []
    for i in range(k):
        idx = rng.integers(0, len(X_tr), len(X_tr))
        m = clone(bundle["model"])
        if hasattr(m, "random_state"):
            m.set_params(random_state=seed + i)
        if _holds_out_fit_rows(m):
            oob = np.flatnonzero(np.bincount(idx, minlength=len(X_tr)) == 0)
            m.fit(X_tr.iloc[idx], y_tr.iloc[idx], X_val=X_tr.iloc[oob], y_val=y_tr.iloc[oob],
                  sample_weight_val=_class_weights(m, y_tr.iloc[idx], y_tr.iloc[oob]))
        else:
            fit(m, bundle["name"], X_tr.iloc[idx], y_tr.iloc[idx], X_val, y_val)
        members.append(m)
        print(f"  member {i + 1}/{k} trained")
    return members


def _holds_out_fit_rows(model) -> bool:
    """HistGradientBoosting early-stops on `validation_fraction` of the rows it is fitted to unless given others
    (with early_stopping='auto' only above 10,000 rows; given rows are then ignored)."""
    return (isinstance(model, HistGradientBoostingClassifier) and model.early_stopping is not False
            and model.validation_fraction is not None)


def _class_weights(model, y_fit, y_out):
    """Weights of the rows labelled `y_out` under the class weights `model` derives from its fit labels `y_fit`."""
    if model.class_weight is None:
        return None
    y_fit = np.asarray(y_fit)
    classes = np.unique(y_fit)
    return compute_class_weight(model.class_weight, classes=classes, y=y_fit)[np.searchsorted(classes, y_out)]


def predict(members: list, X) -> tuple[np.ndarray, np.ndarray]:
    P = np.column_stack([m.predict_proba(X)[:, 1] for m in members])
    return P.mean(1), P.std(1)


def attack_disagreement(bundle, members, test: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    legit = test[test[config.TARGET] == 0].sample(n=min(20_000, int((test[config.TARGET] == 0).sum())),
                                                  random_state=seed)
    rows = []
    for name, df in [("legit", legit), ("clean fraud", frauds)] + [(n, fn(frauds, rng)) for n, fn in ATTACKS.items()]:
        mean, std = predict(members, matrix(bundle, df))
        rows.append({"group": name, "n": len(df), "mean_score": float(mean.mean()), "mean_std": float(std.mean()),
                     "share_std_over_0.1": float((std > 0.1).mean())})
    return pd.DataFrame(rows)


def abstain_by_std(mean, std, y, threshold, budgets=(0.001, 0.0025, 0.005, 0.01, 0.02),
                   c_fn=config.COST_FALSE_NEGATIVE, c_fp=config.COST_FALSE_POSITIVE) -> pd.DataFrame:
    rows = []
    order = np.argsort(-std)
    for b in budgets:
        k = int(len(std) * b)
        review = np.zeros(len(std), bool)
        review[order[:k]] = True
        pred = mean >= threshold
        fn = int((~review & ~pred & (y == 1)).sum()); fp = int((~review & pred & (y == 0)).sum())
        rows.append({"review_rate": float(review.mean()), "std_cutoff": float(std[order[k - 1]]) if k else 1.0,
                     "frauds_in_review": int((review & (y == 1)).sum()), "auto_fn": fn, "auto_fp": fp,
                     "auto_cost": c_fn * fn + c_fp * fp})
    return pd.DataFrame(rows)


def plot(dis: pd.DataFrame, abst: pd.DataFrame, others: dict, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    colors = ["steelblue" if g == "legit" else "gray" if g == "clean fraud" else "salmon" for g in dis.group]
    axes[0].bar(dis.group, dis.mean_std, color=colors)
    axes[0].set(title="Ensemble disagreement (mean std of 5 members)", ylabel="std of predicted probability")
    axes[0].tick_params(axis="x", rotation=30)
    axes[1].plot(abst.review_rate * 100, abst.auto_cost, marker="o", label="abstain by disagreement")
    for name, pt in others.items():
        if pt:
            axes[1].scatter([pt["review_rate"] * 100], [pt["auto_cost"]], s=60, zorder=3, label=name)
    axes[1].set(title="Abstention methods compared", xlabel="% of traffic to review", ylabel="auto-decision cost",
                xscale="symlog")
    axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(summary, dis, abst, others, path=None):
    path = path or UNCERTAINTY_PATH
    lines = ["# Epistemic uncertainty (bootstrap ensemble)", "", f"_Data: {config.data_source()}._", "",
             f"{summary['k']} members of `{summary['model']}` trained on bootstrap resamples of the training split.",
             "",
             "| | PR-AUC | ROC-AUC |", "|---|---|---|",
             f"| single model | {summary['single_pr_auc']:.4f} | {summary['single_roc_auc']:.4f} |",
             f"| ensemble mean | {summary['ensemble_pr_auc']:.4f} | {summary['ensemble_roc_auc']:.4f} |", "",
             "## Do the members disagree more under attack?", "",
             "| Group | n | Mean score | Mean std | Share with std > 0.1 |", "|---|---|---|---|---|"]
    lines += [f"| {r.group} | {r.n:,} | {r.mean_score:.4f} | {r.mean_std:.4f} | {r._5:.1%} |" for r in dis.itertuples()]
    base = dis.set_index("group")
    ratio = base.loc["combined", "mean_std"] / max(base.loc["legit", "mean_std"], 1e-9)
    lines += ["", f"Disagreement on the `combined` attack is {ratio:.0f}x the disagreement on legitimate traffic. "
              + SPREAD_VERDICT, "",
              "## Abstaining by disagreement", "",
              "| Review % | Std cutoff | Frauds in review | Auto FN | Auto FP | Auto cost |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {r.review_rate:.2%} | {r.std_cutoff:.4f} | {r.frauds_in_review} | {r.auto_fn} | {r.auto_fp} | "
              f"{r.auto_cost:.0f} |" for r in abst.itertuples()]
    for name, pt in others.items():
        if pt:
            lines.append(f"\nFor comparison, {name}: review {pt['review_rate']:.2%}, auto cost {pt['auto_cost']:.0f}.")
    lines += ["", "Figure: `reports/figures/uncertainty.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("-k", type=int, default=5)
    a = p.parse_args()
    bundle = joblib.load(a.model)
    X_tr, y_tr = load_split("train"); X_val, y_val = load_split("val"); X_te, y_te = load_split("test")
    cols = bundle["columns"]
    X_tr, X_val, X_te = (x.reindex(columns=cols, fill_value=0) for x in (X_tr, X_val, X_te))
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)

    print(f"training {a.k}-member bootstrap ensemble of {bundle['name']}")
    members = train_ensemble(bundle, X_tr, y_tr, X_val, y_val, k=a.k)
    mean, std = predict(members, X_te)
    single = bundle["model"].predict_proba(X_te)[:, 1]
    y = y_te.to_numpy()
    summary = {"k": a.k, "model": bundle["name"],
               "single_pr_auc": float(average_precision_score(y, single)),
               "single_roc_auc": float(roc_auc_score(y, single)),
               "ensemble_pr_auc": float(average_precision_score(y, mean)),
               "ensemble_roc_auc": float(roc_auc_score(y, mean))}
    print(f"PR-AUC single {summary['single_pr_auc']:.4f} vs ensemble {summary['ensemble_pr_auc']:.4f}")

    dis = attack_disagreement(bundle, members, test)
    print(dis.round(4).to_string(index=False))
    from fraud_detection.evaluate import tune_threshold

    ens_thr, _ = tune_threshold(y_val.to_numpy(), predict(members, X_val)[0])  # the ensemble's own (audit AUD-30)
    abst = abstain_by_std(mean, std, y, ens_thr)

    others = {}
    cal = config.MODELS_DIR / "calibration.json"
    if cal.exists():
        c = json.loads(cal.read_text())
        from fraud_detection.calibration import selective_table
        if "calibrator" in bundle:
            t = selective_table(y, bundle["calibrator"].predict(single), c["cost_threshold"])
            lo, hi = c["review_band"]
            row = t[(t.lo == round(lo, 4)) & (t.hi == round(hi, 4))]
            if len(row):
                others["isotonic band"] = {"review_rate": float(row.review_rate.iloc[0]),
                                           "auto_cost": float(row.auto_cost.iloc[0])}
    conf = config.MODELS_DIR / "conformal.json"
    if conf.exists():
        c = json.loads(conf.read_text())
        row = next(r for r in c["rows"] if r["alpha"] == c["chosen"]["alpha"])
        others["conformal (chosen alpha)"] = {"review_rate": row["review_rate"], "auto_cost": row["auto_cost"]}

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(dis, abst, others, config.FIGURES_DIR / "uncertainty.png")
    write_report(summary, dis, abst, others)
    joblib.dump({"name": bundle["name"], "members": members, "columns": cols},
                config.MODELS_DIR / "ensemble.joblib")
    (config.MODELS_DIR / "uncertainty.json").write_text(json.dumps(
        {**summary, "disagreement": dis.to_dict(orient="records"), "abstain": abst.to_dict(orient="records")},
        indent=2))
    print(f"wrote {UNCERTAINTY_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
