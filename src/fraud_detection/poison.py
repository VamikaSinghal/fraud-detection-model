"""Data poisoning: can an attacker who controls a slice of the training data blind the model to their own frauds?

Training data for a fraud model comes from pipelines an attacker can sometimes touch: disputes that are settled
as "not fraud", analyst labels, merchant feeds. We simulate the simplest attack, label flipping: the attacker
inserts copies of their own fraud pattern (here, CASH_OUT frauds) labelled legitimate, at a few fractions of the
training set, and the model is retrained. Two things are measured at each dose: recall on the targeted pattern
in the test set, and the aggregate metrics a team would normally look at (test PR-AUC, recall on the other
frauds). A poison that moves the first without moving the second is one that routine evaluation will not catch.

The defence tested is loss-based sanitisation: a model cross-fitted on the rest of the training data scores every
training row, and rows whose label the model finds very surprising (a "legitimate" transaction that looks exactly
like fraud) are removed before the final fit. We report how much poison it removes, how many genuine rows it
costs, and what recall it buys back.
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
from sklearn.model_selection import KFold

from fraud_detection import config
from fraud_detection.evaluate import tune_threshold
from fraud_detection.train import fit, load_split

POISON_PATH = config.ROOT / "reports" / "poison.md"
DOSES = (0.0, 0.0005, 0.001, 0.005, 0.01)  # fraction of the training set
TARGET_TYPE = "CASH_OUT"
SANITISE_CONFIDENCE = 0.9  # drop a training row if a cross-fitted model gives the opposite label >= this probability


def craft_poison(X_tr: pd.DataFrame, y_tr: pd.Series, n: int,
                 rng: np.random.Generator) -> tuple[pd.DataFrame, pd.Series]:
    """Copies of the attacker's own fraud pattern, jittered, labelled legitimate."""
    col = f"type_{TARGET_TYPE}"
    src = X_tr[(y_tr == 1) & (X_tr[col] == 1)]
    if src.empty:
        raise ValueError(f"no {TARGET_TYPE} frauds in the training split")
    idx = rng.integers(0, len(src), n)
    pois = src.iloc[idx].copy()
    for c in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "logAmount"):
        if c in pois.columns:
            pois[c] = pois[c] * rng.uniform(0.97, 1.03, n)
    pois.index = range(len(X_tr), len(X_tr) + n)
    return pois, pd.Series(0, index=pois.index)


def sanitise(base_model, name: str, X: pd.DataFrame, y: pd.Series, X_val, y_val,
             confidence: float = SANITISE_CONFIDENCE, seed: int = config.SEED) -> np.ndarray:
    """Boolean mask of rows to keep: those whose label a cross-fitted model does not confidently contradict."""
    p_opposite = np.zeros(len(X))
    for tr, ho in KFold(n_splits=3, shuffle=True, random_state=seed).split(X):
        m = clone(base_model)
        fit(m, name, X.iloc[tr], y.iloc[tr], X_val, y_val)
        p = m.predict_proba(X.iloc[ho])[:, 1]
        p_opposite[ho] = np.where(y.iloc[ho] == 1, 1 - p, p)
    return p_opposite < confidence


def run(base_model, name: str, X_tr, y_tr, X_val, y_val, X_te, y_te, doses=DOSES, defend: bool = True,
        seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y_te = np.asarray(y_te)
    target = (y_te == 1) & (X_te[f"type_{TARGET_TYPE}"] == 1).to_numpy()
    other = (y_te == 1) & ~target
    rows = []
    for dose in doses:
        n = int(round(dose * len(X_tr)))
        if n:
            px, py = craft_poison(X_tr, y_tr, n, rng)
            X, y = pd.concat([X_tr, px]), pd.concat([y_tr, py])
        else:
            X, y = X_tr, y_tr
        is_poison = np.r_[np.zeros(len(X_tr), bool), np.ones(len(X) - len(X_tr), bool)]
        variants = [("none", np.ones(len(X), bool))]
        if defend and n:
            variants.append(("sanitised", sanitise(base_model, name, X, y, X_val, y_val, seed=seed)))
        for defence, keep in variants:
            m = clone(base_model)
            fit(m, name, X[keep], y[keep], X_val, y_val)
            thr, _ = tune_threshold(y_val, m.predict_proba(X_val)[:, 1])
            p = m.predict_proba(X_te)[:, 1]
            pred = p >= thr
            rows.append({"dose": dose, "poison_rows": n, "defence": defence,
                         "poison_removed": int((~keep & is_poison).sum()),
                         "genuine_removed": int((~keep & ~is_poison).sum()),
                         "pr_auc": float(average_precision_score(y_te, p)),
                         "recall_target": float(pred[target].mean()) if target.any() else float("nan"),
                         "recall_other": float(pred[other].mean()) if other.any() else float("nan"),
                         "recall": float(pred[y_te == 1].mean()), "fpr": float(pred[y_te == 0].mean())})
            print(f"dose {dose:.2%} ({n} rows), {defence}: target recall {rows[-1]['recall_target']:.3f}, "
                  f"other recall {rows[-1]['recall_other']:.3f}, PR-AUC {rows[-1]['pr_auc']:.4f}")
    return pd.DataFrame(rows)


def plot(df: pd.DataFrame, path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for defence, g in df.groupby("defence"):
        g = g.sort_values("dose")
        ax.plot(g.dose * 100, g.recall_target, marker="o", label=f"target pattern recall ({defence})")
    base = df[df.defence == "none"].sort_values("dose")
    ax.plot(base.dose * 100, base.recall_other, marker="s", ls="--", color="gray", label="other frauds recall (none)")
    ax.plot(base.dose * 100, base.pr_auc, marker="^", ls=":", color="gray", label="test PR-AUC (none)")
    ax.set(title=f"Label-flip poisoning of {TARGET_TYPE} frauds", xlabel="poison as % of training rows",
           ylabel="metric", ylim=(0, 1.05))
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(df: pd.DataFrame, path=None):
    path = path or POISON_PATH
    none = df[df.defence == "none"].set_index("dose")
    san = df[df.defence == "sanitised"].set_index("dose")
    L = ["# Data poisoning: label flipping and sanitisation", "", f"_Data: {config.data_source()}._", "",
         f"The attacker inserts jittered copies of training {TARGET_TYPE} frauds labelled legitimate, at the doses "
         "below, and the model is retrained with the project's own training routine and threshold tuning. "
         "Sanitisation drops a training row when a model cross-fitted on the rest gives the opposite label at least "
         f"{SANITISE_CONFIDENCE:.0%} probability.", "",
         "| Dose | Poison rows | Defence | Poison removed | Genuine removed | Target recall | Other recall | "
         "Overall recall | FPR | PR-AUC |", "|---|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.dose:.2%} | {r.poison_rows:,} | {r.defence} | {r.poison_removed} | {r.genuine_removed} | "
          f"{r.recall_target:.3f} | {r.recall_other:.3f} | {r.recall:.3f} | {r.fpr:.4%} | {r.pr_auc:.4f} |"
          for r in df.itertuples()]
    clean, worst = none.iloc[0], none.iloc[-1]
    L += ["", "## What the attack does", "",
          f"- Clean model: target-pattern recall {clean.recall_target:.3f}, other frauds {clean.recall_other:.3f}, "
          f"PR-AUC {clean.pr_auc:.4f}.",
          f"- At {worst.name:.2%} poison ({int(worst.poison_rows):,} rows): target recall {worst.recall_target:.3f}, "
          f"other frauds {worst.recall_other:.3f}, PR-AUC {worst.pr_auc:.4f}."]
    hidden = [d for d in none.index if d > 0 and none.loc[d, "recall_target"] < clean.recall_target - 0.1
              and none.loc[d, "pr_auc"] > clean.pr_auc - 0.02]
    if hidden:
        L.append(f"- At dose {min(hidden):.2%} the targeted recall has dropped by more than 10 points while test "
                 "PR-AUC has moved less than 0.02: the attack is invisible to the headline metric. Per-pattern recall "
                 "is the evaluation that catches it.")
    else:
        L.append("- Every dose that hurts the targeted recall also moves test PR-AUC noticeably here; the headline "
                 "metric would have shown it.")
    if len(san):
        L += ["", "## What sanitisation buys", ""]
        for d in san.index:
            s, n_ = san.loc[d], none.loc[d]
            L.append(f"- Dose {d:.2%}: removes {int(s.poison_removed)} of {int(s.poison_rows):,} poison rows and "
                     f"{int(s.genuine_removed)} genuine rows; target recall {n_.recall_target:.3f} -> "
                     f"{s.recall_target:.3f}, PR-AUC {n_.pr_auc:.4f} -> {s.pr_auc:.4f}.")
        share = san.poison_removed / san.poison_rows.clip(lower=1)
        L += ["", f"Across doses the sanitiser removes {share.min():.0%} to {share.max():.0%} of the planted rows and "
              f"{int(san.genuine_removed.min())} to {int(san.genuine_removed.max())} genuine rows. Each dose is a "
              "single run on a few dozen target frauds, so the recall changes are within a few frauds of each other "
              "(audit AUD-17). The poison is built in feature space from the defender's own training frauds, which "
              "flatters a cross-fitted sanitiser (audit AUD-34). Label provenance (who supplied each label) is the "
              "stronger control; this measures what a purely statistical defence can do without it."]
    L += ["", "Figure: `reports/figures/poison.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--doses", nargs="+", type=float, default=list(DOSES))
    p.add_argument("--no-defence", action="store_true")
    p.add_argument("--sample", type=int, default=None, help="subsample the training split")
    a = p.parse_args()
    bundle = joblib.load(a.model)
    cols = bundle["columns"]
    X_tr, y_tr = load_split("train"); X_val, y_val = load_split("val"); X_te, y_te = load_split("test")
    X_tr, X_val, X_te = (x.reindex(columns=cols, fill_value=0) for x in (X_tr, X_val, X_te))
    if a.sample and a.sample < len(X_tr):
        idx = X_tr.sample(n=a.sample, random_state=config.SEED).index
        X_tr, y_tr = X_tr.loc[idx], y_tr.loc[idx]
    X_tr, y_tr = X_tr.reset_index(drop=True), y_tr.reset_index(drop=True)
    df = run(bundle["model"], bundle["name"], X_tr, y_tr, X_val, y_val, X_te, y_te, a.doses, not a.no_defence)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(df, config.FIGURES_DIR / "poison.png")
    write_report(df)
    (config.MODELS_DIR / "poison.json").write_text(json.dumps(
        {"target_type": TARGET_TYPE, "rows": df.to_dict(orient="records")}, indent=2))
    print(f"wrote {POISON_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
