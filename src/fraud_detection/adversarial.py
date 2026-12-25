"""Evasion attacks against the fraud model, a robustness report, and adversarial hardening.

A fraudster who knows roughly how the model works can reshape a transaction to look legitimate.
Each attack below is a realistic, cheap evasion. We measure how much recall survives each one, then
retrain with attacked copies of the training frauds ("adversarial training") and measure again.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone

from fraud_detection import config
from fraud_detection.evaluate import test_metrics, tune_threshold
from fraud_detection.features import engineer, proba, to_matrix
from fraud_detection.report import HARDENING_SCOPE
from fraud_detection.sequence import WINDOW, history_columns
from fraud_detection.train import fit

ROBUSTNESS_PATH = config.ROOT / "reports" / "robustness.md"
# Not measured by this module: the privacy audit's finding P-08 (docs/privacy_deep_audit.md, section 8), verified on a
# small sample by its independent verification. Quoted with its source because no artifact written here holds it.
HARDENING_PRIVACY_COST = (
    "Hardening also raises membership-inference leakage, which this run does not measure: in "
    "`docs/privacy_deep_audit.md` (P-08; the booster recipe in ten worlds of synthetic data) offline LiRA tells the "
    "hardened model's training frauds from non-member frauds better than the served recipe's, AUC +0.180 "
    "[+0.115, +0.249] as a difference of pooled AUCs and +0.158 [+0.094, +0.222] as the mean of the per-world "
    "differences.")


# --------------------------------------------------------------------------- attacks
def _consistent_dest(df: pd.DataFrame) -> pd.Series:
    """Rows whose destination the bank booked consistently (new = old + amount); merchants are not tracked."""
    gap = (df["newbalanceDest"] - df["oldbalanceDest"] - df["amount"]).abs()
    return (gap <= 0.011) & ~df["nameDest"].astype(str).str.startswith("M")


def _rebook_dest(original: pd.DataFrame, out: pd.DataFrame) -> pd.DataFrame:
    """The bank, not the sender, books the destination: a destination booked consistently in the original
    transaction is booked consistently with the new amount; one whose balance did not move still does not."""
    c = _consistent_dest(original)
    out.loc[c, "newbalanceDest"] = (out.loc[c, "oldbalanceDest"] + out.loc[c, "amount"]).round(2)
    return out


def partial_drain(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Leave 5-40% of the balance behind instead of emptying the account."""
    out = df.copy()
    keep = rng.uniform(0.05, 0.40, len(out))
    out["amount"] = (out["oldbalanceOrg"] * (1 - keep)).round(2)
    out["newbalanceOrig"] = (out["oldbalanceOrg"] - out["amount"]).round(2)
    return _rebook_dest(df, out)


def consistent_dest(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Make the destination's books balance, removing the 'money disappeared' signal. Not a capability a real sender
    has: the bank writes the destination's books (audit AUD-15); kept as an upper bound."""
    out = df.copy()
    out["newbalanceDest"] = (out["oldbalanceDest"] + out["amount"]).round(2)
    return out


def small_amounts(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Cap the amount at an everyday size (1k-10k) so it blends in with normal traffic."""
    out = df.copy()
    cap = rng.uniform(1_000, 10_000, len(out))
    out["amount"] = np.minimum(out["amount"], cap).round(2)
    out["newbalanceOrig"] = (out["oldbalanceOrg"] - out["amount"]).clip(lower=0).round(2)
    return _rebook_dest(df, out)


def split_transaction(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Split each fraud into 2-5 smaller sequential transfers. Adds `attack_group` for group scoring.

    Pieces are an hour apart and equal to the cent, the last taking the remainder so that no piece overdraws. Each
    starts from the balance the previous one left; the destination is booked by the bank's rule of the original
    (a balance that did not move still does not, a consistent one accumulates); and where the account-history
    columns are present each piece counts the earlier pieces as prior transactions of both accounts (they are
    strictly earlier and inside the 24h window).

    The history is an approximation, not what the feature store would compute: it is the parent's history
    incremented by the earlier pieces, because this function has no ledger. The origin's columns come out exact on
    the published data (the origin makes no other transaction during the split); the destination's miss other
    accounts' transfers to the same mule during the split's hours, and the 24h count also keeps transactions that
    have aged out of the window. On the 58 published test frauds that leaves 2-3 frauds per seed whose destination
    history differs from the ledger's (`adaptive_attack.repair_legacy` recomputes it exactly)."""
    hist = all(c in df.columns for c in history_columns("dest") + history_columns("orig"))
    consistent = _consistent_dest(df).to_numpy()
    pieces = []
    for gid, (_, row) in enumerate(df.iterrows()):
        k = int(rng.integers(2, 6))
        total_c = int(round(row["amount"] * 100))
        cents = [total_c // k] * k
        cents[-1] += total_c - sum(cents)
        bal, dest_bal, sent = round(row["oldbalanceOrg"], 2), row["oldbalanceDest"], 0.0
        for i in range(k):
            r = row.copy()
            amt = cents[i] / 100
            r["amount"] = amt
            r["oldbalanceOrg"] = bal
            bal = round(max(bal - amt, 0.0), 2)
            r["newbalanceOrig"] = bal
            if consistent[gid]:
                r["oldbalanceDest"] = round(dest_bal, 2)
                dest_bal = round(dest_bal + amt, 2)
                r["newbalanceDest"] = dest_bal
            if hist:
                for prefix in ("dest", "orig"):
                    r[f"{prefix}_prior_txns"] = row[f"{prefix}_prior_txns"] + i
                    r[f"{prefix}_prior_amount"] = row[f"{prefix}_prior_amount"] + sent
                    r[f"{prefix}_prior_txns_{WINDOW}h"] = row[f"{prefix}_prior_txns_{WINDOW}h"] + i
            sent += amt
            r["step"] = row["step"] + i
            r["attack_group"] = gid
            pieces.append(r)
    return pd.DataFrame(pieces).reset_index(drop=True)


def combined(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Partial drain + consistent destination: the two cheapest tricks together."""
    return consistent_dest(partial_drain(df, rng), rng)


ATTACKS = {
    "partial_drain": partial_drain,
    "consistent_dest": consistent_dest,
    "small_amounts": small_amounts,
    "split_transaction": split_transaction,
    "combined": combined,
}


# --------------------------------------------------------------------------- scoring
score_rows = proba  # raw fraud probability for raw rows (attack bookkeeping columns are dropped)


def recall_under_attack(bundle: dict, frauds: pd.DataFrame, threshold: float, seed: int = config.SEED):
    """Recall on the clean frauds and after each attack. Split attacks count a group as caught if any piece is."""
    rng = np.random.default_rng(seed)
    rows = {"clean": {"n": len(frauds), "recall": float((score_rows(bundle, frauds) >= threshold).mean())}}
    for name, fn in ATTACKS.items():
        attacked = fn(frauds, rng)
        flagged = score_rows(bundle, attacked) >= threshold
        if "attack_group" in attacked:
            caught = pd.Series(flagged).groupby(attacked["attack_group"].values).any()
            rows[name] = {"n": int(caught.size), "recall": float(caught.mean())}
        else:
            rows[name] = {"n": len(attacked), "recall": float(flagged.mean())}
    return rows


def harden(bundle: dict, train: pd.DataFrame, val: pd.DataFrame, seed: int = config.SEED) -> dict:
    """Adversarial training: append attacked copies of the training frauds and refit the same model."""
    rng = np.random.default_rng(seed)
    frauds = train[train[config.TARGET] == 1]
    augmented = [train] + [fn(frauds, rng).drop(columns=["attack_group"], errors="ignore") for fn in ATTACKS.values()]
    train_aug = pd.concat(augmented, ignore_index=True).sample(frac=1, random_state=seed)

    X_tr, y_tr = to_matrix(engineer(train_aug))
    X_val, y_val = to_matrix(engineer(val))
    X_tr = X_tr.reindex(columns=bundle["columns"], fill_value=0)
    X_val = X_val.reindex(columns=bundle["columns"], fill_value=0)
    model = clone(bundle["model"])
    metrics = fit(model, bundle["name"], X_tr, y_tr, X_val, y_val)
    thr, _ = tune_threshold(y_val, model.predict_proba(X_val)[:, 1])
    return {"name": bundle["name"], "model": model, "columns": bundle["columns"], "threshold": thr,
            "val_pr_auc": metrics["val_pr_auc"], "n_train": len(train_aug)}


# --------------------------------------------------------------------------- report
def write_report(base_rows, base_clean, hard_rows=None, hard_clean=None, path=None):
    path = path or ROBUSTNESS_PATH
    lines = [
        "# Robustness to evasion attacks", "", f"_Data: {config.data_source()}._", "",
        ("Recall on the test-set frauds after each evasion attack, at the model's tuned threshold. "
        "`split_transaction` counts a fraud as caught if any of its pieces is flagged."), "",
    ]
    header = "| Attack | What the fraudster does | Baseline recall |"
    sep = "|---|---|---|"
    if hard_rows:
        header += " Hardened recall |"
        sep += "---|"
    lines += [header, sep]
    for name in base_rows:
        desc = "no change" if name == "clean" else ATTACKS[name].__doc__.split(".")[0]
        line = f"| {name} | {desc} | {base_rows[name]['recall']:.3f} |"
        if hard_rows:
            line += f" {hard_rows[name]['recall']:.3f} |"
        lines.append(line)
    if hard_rows:  # `harden` trains on attacked copies of the training frauds for every attack in this table
        lines += ["", f"Hardened recall is measured {HARDENING_SCOPE}."]
    lines += ["", "## Cost of hardening on clean traffic", "",
              "| Model | PR-AUC | Precision | Recall | F1 | FP | Threshold |", "|---|---|---|---|---|---|---|",
              (f"| baseline | {base_clean['pr_auc']} | {base_clean['precision']} | {base_clean['recall']} | "
              f"{base_clean['f1']} | {base_clean['fp']} | {base_clean['threshold']} |")]
    if hard_clean:
        lines.append(f"| hardened | {hard_clean['pr_auc']} | {hard_clean['precision']} | {hard_clean['recall']} | "
                     f"{hard_clean['f1']} | {hard_clean['fp']} | {hard_clean['threshold']} |")
        lines += ["", HARDENING_PRIVACY_COST]
    lines += ["", "Figure: `reports/figures/robustness.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def plot(base_rows, hard_rows, path):
    names = list(base_rows)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.38 if hard_rows else 0.6
    ax.bar(x - (w / 2 if hard_rows else 0), [base_rows[n]["recall"] for n in names], w, label="baseline")
    if hard_rows:
        ax.bar(x + w / 2, [hard_rows[n]["recall"] for n in names], w, label="hardened", color="salmon")
    ax.set(xticks=x, xticklabels=names, ylabel="recall on frauds", ylim=(0, 1.05), title="Recall under evasion attacks")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--harden", action="store_true", help="also run adversarial training and compare")
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    a = p.parse_args()

    bundle = joblib.load(a.model)
    thr = bundle.get("threshold", 0.5)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    _X_te, y_te = to_matrix(engineer(test))

    base_rows = recall_under_attack(bundle, frauds, thr)
    base_clean = test_metrics(y_te, score_rows(bundle, test), thr)
    for k, v in base_rows.items():
        print(f"baseline  {k:18s} recall {v['recall']:.3f}  (n={v['n']})")

    hard_rows = hard_clean = None
    if a.harden:
        train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
        val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
        hard = harden(bundle, train, val)
        hard_rows = recall_under_attack(hard, frauds, hard["threshold"])
        hard_clean = test_metrics(y_te, score_rows(hard, test), hard["threshold"])
        for k, v in hard_rows.items():
            print(f"hardened  {k:18s} recall {v['recall']:.3f}")
        joblib.dump(hard, config.MODELS_DIR / "hardened.joblib")
        print(f"saved models/hardened.joblib (trained on {hard['n_train']:,} rows, thr {hard['threshold']:.4f})")

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(base_rows, hard_rows, config.FIGURES_DIR / "robustness.png")
    write_report(base_rows, base_clean, hard_rows, hard_clean)
    (config.MODELS_DIR / "robustness.json").write_text(
        json.dumps({"baseline": base_rows, "hardened": hard_rows}, indent=2))
    print(f"wrote {ROBUSTNESS_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
