"""Membership inference: does the model leak which transactions it was trained on?

A fraud model is trained on real customers' transactions. If its scores reveal whether a particular
transaction was in the training set, anyone with query access learns something about those customers, and a
model that memorises its training frauds is also a model that generalises worse. We run the loss-threshold
attack of Yeom et al. (2018): the attacker knows a transaction and its label, queries the model, and guesses
"member" when the per-example loss is small. We report the attack's ROC-AUC for training rows against test rows,
overall and for the fraud class alone, since rare classes are memorised most. 0.5 means no leakage. Every member
row is used (up to `n_max` per side): an AUC needs no balancing, and drawing 58 of the 273 training frauds to
match the 58 test frauds made the published number move by about +/- 0.05 with the draw. Each AUC carries a
bootstrap interval, and the "advantage" (the best TPR - FPR over all thresholds, picked on the very rows it is
reported on) carries the value it reaches by chance alone, which with 58 non-member frauds is about 0.2.

What this audit cannot say: it is one model, one split and the weakest standard attack, with thresholds read off
the evaluated rows. Attacks calibrated per example with shadow models, true-positive rates at low false-positive
rates and the spread across data draws and training seeds are in `docs/privacy_deep_audit.md`.

Every saved model is audited, and a utility-privacy sweep retrains the random forest with increasing minimum
leaf size: bigger leaves average over more customers, so the attack should weaken while PR-AUC may fall. The
report makes that trade explicit instead of leaving it to the default hyperparameters. The leaf size it recommends
is chosen on the validation split (PR-AUC there, and the attack with validation rows as the non-members); the test
figures are reported beside it and play no part in the choice.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.train import fit, load_split

PRIVACY_PATH = config.ROOT / "reports" / "privacy.md"
LEAVES = (1, 5, 20, 100)
LEAF_TOL = 0.005  # leaf sizes within this much validation PR-AUC of the best count as equally useful
VAL_COLS = ("val_pr_auc", "val_attack_auc_fraud")  # the sweep columns the recommended leaf size is chosen on


def per_example_loss(model, X, y) -> np.ndarray:
    p = np.clip(model.predict_proba(X)[:, 1], 1e-7, 1 - 1e-7)
    return -np.where(y == 1, np.log(p), np.log(1 - p))


def _capped(x: np.ndarray, rng: np.random.Generator, n_max: int) -> np.ndarray:
    """All of `x`, or a random `n_max` of it when there is more. Members are never thrown away to match the number
    of non-members: with 273 training frauds and 58 test frauds that discarded four members in five and made the
    result depend on which 58 were drawn."""
    return x if len(x) <= n_max else rng.choice(x, n_max, replace=False)


def _auc(member_score: np.ndarray, non_score: np.ndarray) -> float:
    """P(a member scores higher than a non-member) + half the ties: the ROC-AUC, from ranks."""
    r = rankdata(np.r_[member_score, non_score])
    n, m = len(member_score), len(non_score)
    return float((r[:n].sum() - n * (n + 1) / 2) / (n * m))


def _advantage(member_score: np.ndarray, non_score: np.ndarray) -> float:
    """max over thresholds t of TPR - FPR for the rule "member if score >= t"."""
    t = np.unique(np.r_[member_score, non_score])
    tpr = 1 - np.searchsorted(np.sort(member_score), t, side="left") / len(member_score)
    fpr = 1 - np.searchsorted(np.sort(non_score), t, side="left") / len(non_score)
    return float(np.max(tpr - fpr))


def uncertainty(member_score: np.ndarray, non_score: np.ndarray, rng: np.random.Generator, n_boot: int = 500,
                n_perm: int = 200) -> dict:
    """A 95% bootstrap interval for the AUC (rows resampled within each side) and the 95th percentile of the
    advantage when the membership labels are shuffled: what the best threshold finds when nothing leaks. One
    trained model is behind both, so neither includes the variation between training runs."""
    aucs = [_auc(rng.choice(member_score, len(member_score)), rng.choice(non_score, len(non_score)))
            for _ in range(n_boot)]
    pooled, n = np.r_[member_score, non_score], len(member_score)
    null = []
    for _ in range(n_perm):
        z = rng.permutation(pooled)
        null.append(_advantage(z[:n], z[n:]))
    return {"auc_lo": float(np.percentile(aucs, 2.5)), "auc_hi": float(np.percentile(aucs, 97.5)),
            "advantage_null95": float(np.percentile(null, 95))}


def attack(model, X_in, y_in, X_out, y_out, seed: int = config.SEED, n_max: int = 5000, n_boot: int = 500) -> dict:
    """Loss-threshold membership inference. Returns AUC and advantage overall and per class, each AUC with a 95%
    bootstrap interval (`auc_lo_*`, `auc_hi_*`) and each advantage with its chance level (`advantage_null95_*`).
    `n_boot=0` skips both."""
    rng = np.random.default_rng(seed)
    rng_unc = np.random.default_rng([seed, 1])  # its own stream: asking for intervals does not change the rows drawn
    l_in, l_out = per_example_loss(model, X_in, y_in), per_example_loss(model, X_out, y_out)
    y_in, y_out = np.asarray(y_in), np.asarray(y_out)
    out = {"train_loss": float(l_in.mean()), "test_loss": float(l_out.mean())}
    for name, m_in, m_out in (("all", np.ones(len(l_in), bool), np.ones(len(l_out), bool)),
                              ("fraud", y_in == 1, y_out == 1), ("legit", y_in == 0, y_out == 0)):
        if m_in.sum() < 5 or m_out.sum() < 5:
            out[f"auc_{name}"] = float("nan"); out[f"advantage_{name}"] = float("nan")
            continue
        a, b = -_capped(l_in[m_in], rng, n_max), -_capped(l_out[m_out], rng, n_max)  # low loss -> member
        out[f"auc_{name}"] = _auc(a, b)
        out[f"advantage_{name}"] = _advantage(a, b)
        out[f"n_{name}"] = int(min(len(a), len(b)))
        out[f"n_in_{name}"], out[f"n_out_{name}"] = int(len(a)), int(len(b))
        if n_boot:
            for k, v in uncertainty(a, b, rng_unc, n_boot).items():
                out[f"{k}_{name}"] = v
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
    """Utility vs privacy for the random forest as the minimum leaf size grows. Each setting is measured on the
    validation split (`val_pr_auc`, and `val_attack_auc_fraud`: the attack with validation rows as the non-members),
    which is what `recommend_leaf` chooses on, and on the test split (`test_pr_auc`, `attack_auc_*`), which is only
    reported. The forest is fitted on the training rows alone, so validation rows are non-members as test rows are."""
    from fraud_detection.train import build_models

    base = build_models(pos_weight=1.0, seed=seed)["random_forest"]
    rows = []
    for leaf in leaves:
        m = clone(base).set_params(min_samples_leaf=leaf, n_estimators=100)
        val_pr = fit(m, "random_forest", X_tr, y_tr, X_val, y_val)["val_pr_auc"]
        r_val = attack(m, X_tr, y_tr, X_val, y_val, seed, n_boot=0)  # for the choice only: no interval
        r = attack(m, X_tr, y_tr, X_te, y_te, seed)
        pr = float(average_precision_score(y_te, m.predict_proba(X_te)[:, 1]))
        rows.append({"min_samples_leaf": leaf, "test_pr_auc": pr, "attack_auc_all": r["auc_all"],
                     "attack_auc_fraud": r["auc_fraud"], "train_loss": r["train_loss"], "test_loss": r["test_loss"],
                     "attack_auc_fraud_lo": r.get("auc_lo_fraud", float("nan")),
                     "attack_auc_fraud_hi": r.get("auc_hi_fraud", float("nan")),
                     "val_pr_auc": val_pr, "val_attack_auc_fraud": r_val["auc_fraud"]})
        print(f"leaf {leaf}: validation PR-AUC {val_pr:.4f}, attack AUC fraud {r_val['auc_fraud']:.3f}; "
              f"test PR-AUC {pr:.4f}, attack AUC fraud {r['auc_fraud']:.3f}")
    return pd.DataFrame(rows)


def recommend_leaf(sweep: pd.DataFrame, tol: float = LEAF_TOL) -> pd.Series | None:
    """The row of a `leaf_sweep` table to recommend, chosen on the validation split only: among the leaf sizes
    within `tol` validation PR-AUC of the best, the one with the lowest attack AUC against validation frauds. No test
    column is read, so the recommendation cannot follow the test split. None when the validation figures are missing
    (the attack needs five frauds among the training rows and five among the validation rows; or a table recorded
    without them)."""
    if not set(VAL_COLS) <= set(sweep.columns):
        return None
    ok = sweep.dropna(subset=list(VAL_COLS))
    if ok.empty:
        return None
    near = ok[ok.val_pr_auc >= ok.val_pr_auc.max() - tol]
    return near.loc[near.val_attack_auc_fraud.idxmin()]


def _fig(x, spec: str) -> str:
    """A figure of the leaf-size table, or n/a when it was not measured (fewer than five frauds on one side of the
    attack) or not recorded (a sweep table from before the validation columns)."""
    return "n/a" if pd.isna(x) else format(x, spec)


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
         "Loss-threshold attack (Yeom et al. 2018), training rows against test rows. The attacker knows the "
         "transaction and its label and guesses 'member' when the model's loss on it is small. ROC-AUC 0.5 means "
         "the model gives nothing away. Intervals are 95% bootstrap intervals over rows for this one trained model "
         "(they leave out the variation between training runs). Advantage is max(TPR - FPR) with the threshold "
         "picked on the same rows, so it is positive even when nothing leaks: the chance column is the value 95% of "
         "label-shuffled runs stay below.", ""]
    has_ci = "auc_lo_fraud" in models.columns
    if has_ci:
        L += ["| Model | Attack AUC (all) | AUC (frauds) | 95% interval | Frauds in / out | AUC (legit) | "
              "Advantage (frauds) | Chance | Train loss | Test loss |", "|---|---|---|---|---|---|---|---|---|---|"]
        def count(x):  # a class with fewer than five rows on one side is skipped by attack(): its counts are missing
            return "n/a" if pd.isna(x) else f"{int(x)}"

        L += [f"| {r.model} | {r.auc_all:.3f} | {r.auc_fraud:.3f} | {r.auc_lo_fraud:.3f} to {r.auc_hi_fraud:.3f} | "
              f"{count(r.n_in_fraud)} / {count(r.n_out_fraud)} | {r.auc_legit:.3f} | {r.advantage_fraud:.3f} | "
              f"{r.advantage_null95_fraud:.3f} | {r.train_loss:.4f} | {r.test_loss:.4f} |" for r in models.itertuples()]
    else:
        L += ["| Model | Attack AUC (all) | AUC (frauds) | AUC (legit) | Advantage (frauds) | Train loss | Test loss |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {r.model} | {r.auc_all:.3f} | {r.auc_fraud:.3f} | {r.auc_legit:.3f} | {r.advantage_fraud:.3f} | "
              f"{r.train_loss:.4f} | {r.test_loss:.4f} |" for r in models.itertuples()]
    if len(models) and has_ci:
        leaky = models[models.auc_lo_fraud > 0.5]
        below = models[models.auc_hi_fraud < 0.5]  # the whole interval under 0.5 is not "the interval includes 0.5"
        unclear = models[(models.auc_lo_fraud <= 0.5) & (models.auc_hi_fraud >= 0.5)]
        skipped = models[models.auc_lo_fraud.isna()]
        if len(leaky):
            worst = leaky.loc[leaky.auc_fraud.idxmax()]
            L += ["", f"`{worst.model}` leaks most: this attack separates its training frauds from unseen frauds with "
                  f"AUC {worst.auc_fraud:.3f} ({worst.auc_lo_fraud:.3f} to {worst.auc_hi_fraud:.3f}; legitimate rows: "
                  f"{worst.auc_legit:.3f}). Rare-class rows are the ones a model memorises, and the ones whose owners "
                  "have the most to lose from being identifiable."]
        if len(unclear):
            L += ["", "For " + ", ".join(f"`{m}`" for m in unclear.model) + " the interval includes 0.5: with this "
                  "many unseen frauds this attack cannot tell a leak from none. That is not evidence of no leak, and "
                  "it does not rank these models against each other."]
        if len(below):
            named = ", ".join(f"`{r.model}` ({r.auc_fraud:.3f}, {r.auc_lo_fraud:.3f} to {r.auc_hi_fraud:.3f})"
                              for r in below.itertuples())
            L += ["", f"For {named} the whole interval lies below 0.5: on this split the training frauds have the "
                  "higher loss, the opposite of what this attack looks for. The attack as defined finds nothing, but "
                  "training and unseen frauds are still told apart (an attacker could reverse the rule), so this is "
                  "not evidence of no leak; with one split it can also be a difference between the two samples of "
                  "frauds."]
        if len(skipped):
            L += ["", "For " + ", ".join(f"`{m}`" for m in skipped.model) + " there were fewer than five frauds on "
                  "one side, so the fraud-class attack was not run."]
    elif len(models):
        worst = models.loc[models.auc_fraud.idxmax()]
        L += ["", f"`{worst.model}` has the highest attack AUC on training frauds, {worst.auc_fraud:.3f} "
              f"(legitimate rows: {worst.auc_legit:.3f}); no intervals were computed, so no ranking is claimed."]
    if len(sweep):
        sweep = sweep.reindex(columns=list(dict.fromkeys([*sweep.columns, *VAL_COLS])))  # absent: nan, no pick
        ci = "attack_auc_fraud_lo" in sweep.columns and sweep.attack_auc_fraud_lo.notna().all()
        L += ["", "## Random forest: leaf size as a privacy knob", "",
              "The validation columns choose the recommended leaf size: PR-AUC on the validation split, and the "
              "attack with validation rows as the non-members (the forest is fitted without them). The test columns "
              "are outcomes, reported here and not used to choose.", "",
              "| min_samples_leaf | Validation PR-AUC | Validation attack AUC (frauds) | Test PR-AUC | "
              "Test attack AUC (all) | Test attack AUC (frauds) | Train loss | Test loss |",
              "|---|---|---|---|---|---|---|---|"]
        L += [f"| {r.min_samples_leaf} | {_fig(r.val_pr_auc, '.4f')} | {_fig(r.val_attack_auc_fraud, '.3f')} | "
              f"{_fig(r.test_pr_auc, '.4f')} | {_fig(r.attack_auc_all, '.3f')} | {_fig(r.attack_auc_fraud, '.3f')}"
              + (f" ({r.attack_auc_fraud_lo:.3f} to {r.attack_auc_fraud_hi:.3f})" if ci else "")
              + f" | {_fig(r.train_loss, '.4f')} | {_fig(r.test_loss, '.4f')} |" for r in sweep.itertuples()]
        first, last = sweep.iloc[0], sweep.iloc[-1]
        L += ["", f"Going from leaves of {int(first.min_samples_leaf)} to {int(last.min_samples_leaf)} moves the "
              f"attack AUC against test frauds {first.attack_auc_fraud:.3f} -> {last.attack_auc_fraud:.3f} and test "
              f"PR-AUC {first.test_pr_auc:.4f} -> {last.test_pr_auc:.4f}."]
        pick = recommend_leaf(sweep)
        if pick is None:
            L += ["", "No leaf size is recommended: the validation figures it is chosen on are missing (the attack "
                  "needs five frauds among the training rows and five among the validation rows, or the sweep was "
                  "recorded without them), and the test split is not used instead."]
        else:
            big = sweep.loc[sweep.min_samples_leaf.idxmax()]  # the largest leaves, in whatever order they were run
            k, best = int(pick.min_samples_leaf), sweep.val_pr_auc.max()
            near = big.val_pr_auc >= best - LEAF_TOL  # the largest leaves count as equally useful as the best
            L += ["", f"On validation, the largest leaves (leaf size {int(big.min_samples_leaf)}, PR-AUC "
                  f"{big.val_pr_auc:.4f}) "
                  + (f"are within {LEAF_TOL} of the best PR-AUC" if near else
                     f"fall more than {LEAF_TOL} below the best PR-AUC")
                  + f" ({best:.4f}): leaf size {k} is the setting with the lowest attack AUC against validation "
                  f"frauds ({pick.val_attack_auc_fraud:.3f}) among those within {LEAF_TOL} PR-AUC of the best."
                  + ("" if near else " Whether larger leaves are worth that gap is a policy question that this sweep "
                     "alone cannot settle: the validation figures come from one forest on one split and carry no "
                     "interval (how leaf size moves PR-AUC across data draws is measured in "
                     "`docs/privacy_deep_audit.md`).")
                  + f" The test split played no part in this choice; on it, leaf size {k} scores PR-AUC "
                  f"{pick.test_pr_auc:.4f} and attack AUC {pick.attack_auc_fraud:.3f} against test frauds."]
    L += ["", "This attack is the weakest standard one (no shadow models), so these numbers are a lower bound on "
          "leakage. A model that passes it can still fail a stronger attack; one that fails it should not be exposed "
          "to untrusted queries without rate limits and without reconsidering its capacity. Attacks calibrated per "
          "example with shadow models, true-positive rates at low false-positive rates and the spread across data "
          "draws and training seeds are in `docs/privacy_deep_audit.md`.", "",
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
