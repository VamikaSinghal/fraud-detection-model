"""Feature-group ablation: what does each family of features buy?

For the best model class we train once per feature group with that group removed ("drop"), and once with
only that group ("only"), on the same splits, and report validation and test PR-AUC against the full model.
The deltas tell you which features carry the signal and which are decoration; the "only" rows show how
far a single family gets on its own.
"""

import argparse

import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.train import fit, load_split

ABLATION_PATH = config.ROOT / "reports" / "ablation.md"

GROUPS = {
    "balance_errors": ["errorBalanceOrig", "errorBalanceDest", "deltaOrig", "deltaDest", "origEmptiedOut"],
    "amount": ["amount", "logAmount", "amountToOrigBalance"],
    "raw_balances": ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"],
    "type": "type_",  # prefix
    "time": ["step", "hourOfDay", "dayOfMonth"],
    "destination": ["destIsMerchant", "destIsNew"],
    "history": "_prior_",  # substring
}


def group_columns(columns: list[str], spec) -> list[str]:
    if isinstance(spec, str):
        return [c for c in columns if (c.startswith(spec) if spec.endswith("_") and not spec.startswith("_")
                                       else spec in c)]
    return [c for c in spec if c in columns]


def run(bundle, X_tr, y_tr, X_val, y_val, X_te, y_te, groups) -> pd.DataFrame:
    rows = []

    def one(label, cols):
        model = clone(bundle["model"])
        m = fit(model, bundle["name"], X_tr[cols], y_tr, X_val[cols], y_val)
        te = float(average_precision_score(y_te, model.predict_proba(X_te[cols])[:, 1]))
        rows.append({"variant": label, "n_features": len(cols), "val_pr_auc": m["val_pr_auc"], "test_pr_auc": te})
        print(f"  {label:28s} {len(cols):2d} features  val {m['val_pr_auc']:.4f}  test {te:.4f}")

    all_cols = list(X_tr.columns)
    one("full", all_cols)
    for name in groups:
        cols = group_columns(all_cols, GROUPS[name])
        if not cols:
            continue
        one(f"drop {name}", [c for c in all_cols if c not in cols])
        one(f"only {name}", cols)
    df = pd.DataFrame(rows)
    full = df.loc[df.variant == "full", "test_pr_auc"].iloc[0]
    df["delta_test"] = df.test_pr_auc - full
    return df


def plot(df: pd.DataFrame, path):
    drops = df[df.variant.str.startswith("drop")].copy()
    drops["group"] = drops.variant.str.replace("drop ", "")
    onlys = df[df.variant.str.startswith("only")].copy()
    onlys["group"] = onlys.variant.str.replace("only ", "")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    d = drops.sort_values("delta_test")
    axes[0].barh(d.group, d.delta_test, color=["salmon" if v < 0 else "steelblue" for v in d.delta_test])
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].set(title="Test PR-AUC change when a group is removed", xlabel="delta vs full model")
    o = onlys.sort_values("test_pr_auc")
    axes[1].barh(o.group, o.test_pr_auc, color="steelblue")
    axes[1].axvline(df.loc[df.variant == "full", "test_pr_auc"].iloc[0], ls="--", color="salmon", label="full")
    axes[1].set(title="Test PR-AUC with only that group", xlabel="PR-AUC"); axes[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(df: pd.DataFrame, model_name: str, path=None):
    path = path or ABLATION_PATH
    lines = ["# Feature-group ablation", "", f"_Data: {config.data_source()}._", "",
             f"Model class: `{model_name}`, same splits and hyperparameters for every row.", "",
             "| Variant | Features | Val PR-AUC | Test PR-AUC | Delta (test) |", "|---|---|---|---|---|"]
    lines += [f"| {r.variant} | {r.n_features} | {r.val_pr_auc:.4f} | {r.test_pr_auc:.4f} | {r.delta_test:+.4f} |"
              for r in df.itertuples()]
    drops = df[df.variant.str.startswith("drop")].sort_values("delta_test")
    if len(drops):
        worst = drops.iloc[0]
        lines += ["", f"Most load-bearing group: **{worst.variant.replace('drop ', '')}** "
                  f"(removing it costs {-worst.delta_test:.4f} PR-AUC).", ""]
    lines += ["Figure: `reports/figures/ablation.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--groups", nargs="*", default=list(GROUPS))
    p.add_argument("--sample", type=float, default=1.0, help="fraction of train rows (speed)")
    a = p.parse_args()
    bundle = joblib.load(a.model)
    X_tr, y_tr = load_split("train"); X_val, y_val = load_split("val"); X_te, y_te = load_split("test")
    cols = bundle["columns"]
    X_tr, X_val, X_te = (x.reindex(columns=cols, fill_value=0) for x in (X_tr, X_val, X_te))
    if a.sample < 1.0:
        idx = X_tr.sample(frac=a.sample, random_state=config.SEED).index
        X_tr, y_tr = X_tr.loc[idx], y_tr.loc[idx]
    df = run(bundle, X_tr, y_tr, X_val, y_val, X_te, y_te, a.groups)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(df, config.FIGURES_DIR / "ablation.png")
    write_report(df, bundle["name"])
    (config.MODELS_DIR / "ablation.json").write_text(df.to_json(orient="records", indent=2))
    print(f"wrote {ABLATION_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
