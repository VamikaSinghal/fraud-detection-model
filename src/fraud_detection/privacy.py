"""Membership inference: does the model leak which transactions it was trained on?

A fraud model is trained on real customers' transactions. If its scores reveal whether a particular
transaction was in the training set, anyone with query access learns something about those customers, and a
model that memorises its training frauds is also a model that generalises worse. We run the loss-threshold
attack of Yeom et al. (2018): the attacker knows a transaction and its label, queries the model, and guesses
"member" when the per-example loss is small. We report the attack's ROC-AUC on balanced member/non-member
samples (training vs test rows), overall and for the fraud class alone, since rare classes are memorised most.
0.5 means no leakage.

Every saved model is audited, and a utility-privacy sweep retrains the random forest with increasing minimum
leaf size: bigger leaves average over more customers, so the attack should weaken while PR-AUC may fall. The
report makes that trade explicit instead of leaving it to the default hyperparameters.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from fraud_detection import config
from fraud_detection.train import fit, load_split

PRIVACY_PATH = config.ROOT / "reports" / "privacy.md"
LEAVES = (1, 5, 20, 100)


def per_example_loss(model, X, y) -> np.ndarray:
    p = np.clip(model.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7)
    return -np.where(y == 1, np.log(p), np.log(1 - p))


def _balanced(loss_in: np.ndarray, loss_out: np.ndarray, rng: np.random.Generator, n_max: int):
    n = min(len(loss_in), len(loss_out), n_max)
    a = rng.choice(loss_in, n, replace=False); b = rng.choice(loss_out, n, replace=False)
    return a, b


def attack(model, X_in, y_in, X_out, y_out, seed: int = config.SEED, n_max: int = 5000) -> dict:
    """Loss-threshold membership inference. Returns AUC and advantage overall and per class."""
    rng = np.random.default_rng(seed)
    l_in, l_out = per_example_loss(model, X_in, y_in), per_example_loss(model, X_out, y_out)
    y_in, y_out = np.asarray(y_in), np.asarray(y_out)
    out = {"train_loss": float(l_in.mean()), "test_loss": float(l_out.mean())}
    for name, m_in, m_out in (("all", np.ones(len(l_in), bool), np.ones(len(l_out), bool)),
                              ("fraud", y_in == 1, y_out == 1), ("legit", y_in == 0, y_out == 0)):
        if m_in.sum() < 5 or m_out.sum() < 5:
            out[f"auc_{name}"] = float("nan"); out[f"advantage_{name}"] = float("nan")
            continue
        a, b = _balanced(l_in[m_in], l_out[m_out], rng, n_max)
        member = np.r_[np.ones(len(a)), np.zeros(len(b))]
        score = -np.r_[a, b]  # low loss -> member
        fpr, tpr, _ = roc_curve(member, score)
        out[f"auc_{name}"] = float(roc_auc_score(member, score))
        out[f"advantage_{name}"] = float(np.max(tpr - fpr))
        out[f"n_{name}"] = int(len(a))
    return out


def audit_models(names: list[str], X_tr, y_tr, X_te, y_te) -> pd.DataFrame:
    rows = []
    for name in names:
        path = config.MODELS_DIR / f"{name}.joblib"
        if not path.exists():
            continue
        b = joblib.load(path)
        cols = b["columns"]
        r = attack(b["model"], X_tr.reindex(columns=cols, fill_value=0), y_tr,
                   X_te.reindex(columns=cols, fill_value=0), y_te)
        rows.append({"model": name, **r})
        print(f"{name}: attack AUC all {r['auc_all']:.3f}, fraud {r['auc_fraud']:.3f}, legit {r['auc_legit']:.3f}")
    return pd.DataFrame(rows)


def leaf_sweep(X_tr, y_tr, X_val, y_val, X_te, y_te, leaves=LEAVES, seed: int = config.SEED) -> pd.DataFrame:
    """Utility vs privacy for the random forest as the minimum leaf size grows."""
    from fraud_detection.train import build_models

    base = build_models(pos_weight=1.0, seed=seed)["random_forest"]
    rows = []
    for leaf in leaves:
        m = clone(base).set_params(min_samples_leaf=leaf, n_estimators=100)
        fit(m, "random_forest", X_tr, y_tr, X_val, y_val)
        r = attack(m, X_tr, y_tr, X_te, y_te, seed)
        pr = float(average_precision_score(y_te, m.predict_proba(X_te)[:, 1]))
        rows.append({"min_samples_leaf": leaf, "test_pr_auc": pr, "attack_auc_all": r["auc_all"],
                     "attack_auc_fraud": r["auc_fraud"], "train_loss": r["train_loss"], "test_loss": r["test_loss"]})
        print(f"leaf {leaf}: PR-AUC {pr:.4f}, attack AUC fraud {r['auc_fraud']:.3f}")
    return pd.DataFrame(rows)


def plot(models: pd.DataFrame, sweep: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(models))
    axes[0].bar(x - 0.2, models.auc_legit, 0.4, label="legit rows", color="steelblue")
    axes[0].bar(x + 0.2, models.auc_fraud, 0.4, label="fraud rows", color="salmon")
    axes[0].axhline(0.5, color="k", ls="--", lw=1)
    axes[0].set_xticks(x); axes[0].set_xticklabels(models.model, rotation=20)
    axes[0].set(title="Membership-inference attack AUC (0.5 = no leakage)", ylim=(0.4, 1.0))
    axes[0].legend(fontsize=8)
    if len(sweep):
        axes[1].plot(sweep.attack_auc_fraud, sweep.test_pr_auc, marker="o")
        for r in sweep.itertuples():
            axes[1].annotate(f"leaf {r.min_samples_leaf}", (r.attack_auc_fraud, r.test_pr_auc), fontsize=8,
                             xytext=(4, 4), textcoords="offset points")
        axes[1].set(title="Random forest: privacy vs utility", xlabel="attack AUC on frauds", ylabel="test PR-AUC")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(models: pd.DataFrame, sweep: pd.DataFrame, path=None):
    path = path or PRIVACY_PATH
    L = ["# Membership inference audit", "", f"_Data: {config.data_source()}._", "",
         "Loss-threshold attack (Yeom et al. 2018) on balanced samples of training vs test rows. The attacker "
         "knows the transaction and its label and guesses 'member' when the model's loss on it is small. "
         "ROC-AUC 0.5 means the model gives nothing away; advantage is max(TPR - FPR).", "",
         "| Model | Attack AUC (all) | AUC (frauds) | AUC (legit) | Advantage (frauds) | Train loss | Test loss |",
         "|---|---|---|---|---|---|---|"]
    L += [f"| {r.model} | {r.auc_all:.3f} | {r.auc_fraud:.3f} | {r.auc_legit:.3f} | {r.advantage_fraud:.3f} | "
          f"{r.train_loss:.4f} | {r.test_loss:.4f} |" for r in models.itertuples()]
    if len(models):
        worst = models.loc[models.auc_fraud.idxmax()]
        best_name = models.loc[models.auc_fraud.idxmin(), "model"]
        L += ["", f"`{worst.model}` leaks most: an attacker identifies training frauds with AUC {worst.auc_fraud:.3f} "
              f"(legitimate rows: {worst.auc_legit:.3f}). Rare-class rows are the ones a model memorises, and the "
              "ones whose owners have the most to lose from being identifiable. "
              f"`{best_name}` leaks least."]
    if len(sweep):
        L += ["", "## Random forest: leaf size as a privacy knob", "",
              "| min_samples_leaf | Test PR-AUC | Attack AUC (all) | Attack AUC (frauds) | Train loss | Test loss |",
              "|---|---|---|---|---|---|"]
        L += [f"| {r.min_samples_leaf} | {r.test_pr_auc:.4f} | {r.attack_auc_all:.3f} | {r.attack_auc_fraud:.3f} | "
              f"{r.train_loss:.4f} | {r.test_loss:.4f} |" for r in sweep.itertuples()]
        first, last = sweep.iloc[0], sweep.iloc[-1]
        near_best = sweep[sweep.test_pr_auc >= sweep.test_pr_auc.max() - 0.005]
        pick = near_best.loc[near_best.attack_auc_fraud.idxmin()]
        lo, hi = int(first.min_samples_leaf), int(last.min_samples_leaf)
        L += ["", f"Going from leaves of {lo} to {hi} moves the attack "
              f"AUC on frauds {first.attack_auc_fraud:.3f} -> {last.attack_auc_fraud:.3f} and test PR-AUC "
              f"{first.test_pr_auc:.4f} -> {last.test_pr_auc:.4f}. "
              + (f"Larger leaves cost nothing in utility here: leaf size {int(pick.min_samples_leaf)} is within 0.005 "
                 f"PR-AUC of the best setting with attack AUC {pick.attack_auc_fraud:.3f}."
                 if last.test_pr_auc >= first.test_pr_auc - 0.005 else
                 f"Utility falls with privacy; leaf size {int(pick.min_samples_leaf)} is the most private setting "
                 "within 0.005 PR-AUC of the best. Whether the rest is worth paying is a policy question.")]
    L += ["", "This attack is the weakest standard one (no shadow models), so these numbers are a lower bound on "
          "leakage. A model that passes it can still fail a stronger attack; one that fails it should not be exposed "
          "to untrusted queries without rate limits and without reconsidering its capacity.", "",
          "Figure: `reports/figures/privacy.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", default=["logistic_regression", "random_forest", "hist_gradient_boosting",
                                                   "xgboost"])
    p.add_argument("--leaves", nargs="+", type=int, default=list(LEAVES))
    p.add_argument("--no-sweep", action="store_true")
    p.add_argument("--sample", type=int, default=None, help="subsample training rows for the sweep")
    a = p.parse_args()
    X_tr, y_tr = load_split("train"); X_val, y_val = load_split("val"); X_te, y_te = load_split("test")
    models = audit_models(a.models, X_tr, y_tr, X_te, y_te)
    sweep = pd.DataFrame()
    if not a.no_sweep:
        if a.sample and a.sample < len(X_tr):
            idx = X_tr.sample(n=a.sample, random_state=config.SEED).index
            X_s, y_s = X_tr.loc[idx], y_tr.loc[idx]
        else:
            X_s, y_s = X_tr, y_tr
        sweep = leaf_sweep(X_s, y_s, X_val, y_val, X_te, y_te, a.leaves)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(models, sweep, config.FIGURES_DIR / "privacy.png")
    write_report(models, sweep)
    (config.MODELS_DIR / "privacy.json").write_text(json.dumps(
        {"models": models.to_dict(orient="records"), "sweep": sweep.to_dict(orient="records")}, indent=2))
    print(f"wrote {PRIVACY_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
