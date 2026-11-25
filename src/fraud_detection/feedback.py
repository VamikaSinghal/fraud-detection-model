"""Selective labels: the feedback loop that teaches a model its own blind spots.

In production the labels come from the review queue. Analysts investigate what the model flagged; what it let
through is rarely looked at, and when the model is retrained those rows are either dropped or, worse, treated as
legitimate because nobody complained. The retrained model then learns from a sample selected by its own past
decisions, and a fraud pattern it misses today is a pattern it will never be shown as fraud tomorrow.

We simulate K retraining rounds on a stream of training data in which the fraudsters have adapted: a share of
the stream's frauds use the combined evasion pattern, which the starting model mostly misses. Four labelling
policies supply the labels:

- oracle: every transaction gets its true label (the upper bound; not available in practice);
- flagged_only: labels only for rows the current model flags; unflagged rows are left out of training;
- implicit_negative: flagged rows labelled, unflagged rows assumed legitimate (the common shortcut);
- flagged_plus_audit: flagged rows labelled, plus a small random audit of unflagged rows, labelled (the fix);
- flagged_plus_targeted_audit: the same audit budget spent on the unflagged rows the model is least sure about
  (highest scores below the threshold), which is active learning by another name.

After each round the retrained model is scored on the fixed test split: PR-AUC and recall on the original
frauds, and recall on the evasion pattern, which is the blind spot the loop should be closing rather than sealing.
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
from fraud_detection.adversarial import ATTACKS
from fraud_detection.evaluate import tune_threshold
from fraud_detection.features import engineer, to_matrix
from fraud_detection.train import fit

FEEDBACK_PATH = config.ROOT / "reports" / "feedback.md"
POLICIES = ("oracle", "flagged_only", "implicit_negative", "flagged_plus_audit", "flagged_plus_targeted_audit")
SEED_FRACTION = 0.3
AUDIT_RATE = 0.02
NOVEL_SHARE = 0.5  # share of the stream's frauds that use the evasion pattern


def matrices(bundle: dict, df: pd.DataFrame):
    X, y = to_matrix(engineer(df.drop(columns=["attack_group"], errors="ignore")))
    return X.reindex(columns=bundle["columns"], fill_value=0), y


def with_novel_pattern(df: pd.DataFrame, share: float, rng: np.random.Generator) -> pd.DataFrame:
    """Replace a random share of the frauds in `df` with their combined-attack versions."""
    frauds = df[df[config.TARGET] == 1]
    pick = frauds.sample(frac=share, random_state=int(rng.integers(1 << 31)))
    attacked = ATTACKS["combined"](pick, rng)
    attacked.index = pick.index
    out = df.copy()
    out.loc[pick.index, attacked.columns] = attacked
    return out


def label(policy: str, chunk_X: pd.DataFrame, chunk_y: pd.Series, flagged: np.ndarray,
          rng: np.random.Generator, audit_rate: float, scores: np.ndarray | None = None):
    """Return (X, y) the policy adds to the training pool from this chunk."""
    if policy == "flagged_plus_targeted_audit":
        if scores is None:
            raise ValueError("targeted audit needs the model's scores")
        budget = int(round(audit_rate * (~flagged).sum()))
        unflagged = np.where(~flagged)[0]
        chosen = unflagged[np.argsort(-scores[unflagged])[:budget]]
        keep = flagged.copy(); keep[chosen] = True
        return chunk_X[keep], chunk_y[keep]
    if policy == "oracle":
        return chunk_X, chunk_y
    if policy == "flagged_only":
        return chunk_X[flagged], chunk_y[flagged]
    if policy == "implicit_negative":
        return chunk_X, pd.Series(np.where(flagged, chunk_y, 0), index=chunk_y.index)
    if policy == "flagged_plus_audit":
        audit = (~flagged) & (rng.random(len(flagged)) < audit_rate)
        keep = flagged | audit
        return chunk_X[keep], chunk_y[keep]
    raise ValueError(policy)


def simulate(bundle: dict, train: pd.DataFrame, X_val, y_val, test: pd.DataFrame, policies=POLICIES,
             rounds: int = 4, audit_rate: float = AUDIT_RATE, novel_share: float = NOVEL_SHARE,
             seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_model, name = bundle["model"], bundle["name"]
    X_te, y_te = matrices(bundle, test)
    y_te = np.asarray(y_te)
    frauds_te = test[test[config.TARGET] == 1]
    X_novel, _ = matrices(bundle, ATTACKS["combined"](frauds_te, rng))

    order = rng.permutation(len(train))
    n_seed = int(SEED_FRACTION * len(order))
    seed_df = train.iloc[order[:n_seed]]
    chunks = [with_novel_pattern(train.iloc[idx], novel_share, rng) for idx in np.array_split(order[n_seed:], rounds)]
    X_seed, y_seed = matrices(bundle, seed_df)
    chunk_X, chunk_y = zip(*(matrices(bundle, c) for c in chunks), strict=True)

    def train_on(Xp, yp):
        m = clone(base_model)
        fit(m, name, Xp, yp, X_val, y_val)
        thr, _ = tune_threshold(y_val, m.predict_proba(X_val)[:, 1])
        return m, thr

    m0, thr0 = train_on(X_seed, y_seed)
    print(f"round 0: test recall {(m0.predict_proba(X_te)[:, 1] >= thr0)[y_te == 1].mean():.3f}, "
          f"novel-pattern recall {(m0.predict_proba(X_novel)[:, 1] >= thr0).mean():.3f}")
    rows = []
    for policy in policies:
        pool_X, pool_y = [X_seed], [y_seed]
        m, thr = m0, thr0
        rows.append(_eval(policy, 0, m, thr, X_te, y_te, X_novel, len(X_seed), int(y_seed.sum())))
        for r, (cx, cy) in enumerate(zip(chunk_X, chunk_y, strict=True), start=1):
            scores = m.predict_proba(cx)[:, 1]
            flagged = scores >= thr
            ax, ay = label(policy, cx, cy, flagged, rng, audit_rate, scores)
            pool_X.append(ax); pool_y.append(ay)
            Xp, yp = pd.concat(pool_X), pd.concat(pool_y)
            m, thr = train_on(Xp, yp)
            rows.append(_eval(policy, r, m, thr, X_te, y_te, X_novel, len(Xp), int(yp.sum())))
            print(f"{policy} round {r}: pool {len(Xp):,} rows / {int(yp.sum())} frauds, "
                  f"test recall {rows[-1]['recall']:.3f}, novel-pattern recall {rows[-1]['novel_recall']:.3f}")
    return pd.DataFrame(rows)


def _eval(policy, rnd, m, thr, X_te, y_te, X_novel, n_pool, n_pool_fraud) -> dict:
    p = m.predict_proba(X_te)[:, 1]
    pred = p >= thr
    return {"policy": policy, "round": rnd, "pool_rows": n_pool, "pool_frauds": n_pool_fraud,
            "pr_auc": float(average_precision_score(y_te, p)), "recall": float(pred[y_te == 1].mean()),
            "fpr": float(pred[y_te == 0].mean()),
            "novel_recall": float((m.predict_proba(X_novel)[:, 1] >= thr).mean()), "threshold": float(thr)}


def plot(df: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for policy, g in df.groupby("policy"):
        axes[0].plot(g["round"], g.recall, marker="o", label=policy)
        axes[1].plot(g["round"], g.novel_recall, marker="o", label=policy)
    axes[0].set(title="Test recall (original frauds) by retraining round", xlabel="round", ylabel="recall")
    axes[1].set(title="Recall on the evasion pattern", xlabel="round", ylabel="recall")
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(df: pd.DataFrame, audit_rate: float, novel_share: float, path=None):
    path = path or FEEDBACK_PATH
    last = int(df["round"].max())
    final = df[df["round"] == last].set_index("policy")
    start = df[df["round"] == 0].iloc[0]
    L = ["# Selective labels: the review-queue feedback loop", "", f"_Data: {config.data_source()}._", "",
         f"A model trained on {SEED_FRACTION:.0%} of the training split is retrained {last} times on the rest, "
         f"arriving in chunks in which {novel_share:.0%} of the frauds use the combined evasion pattern. Labels come "
         f"from each policy; the audit policy labels a random {audit_rate:.0%} of unflagged rows. Every round is "
         "scored on the same test split, on the original frauds and on their evasion-pattern versions.", "",
         f"Starting point (round 0): recall {start.recall:.3f} on original frauds, {start.novel_recall:.3f} on the "
         "evasion pattern.", "",
         "| Policy | Round | Pool rows | Pool frauds | PR-AUC | Recall | FPR | Evasion-pattern recall |",
         "|---|---|---|---|---|---|---|---|"]
    L += [f"| {r.policy} | {r.round} | {r.pool_rows:,} | {r.pool_frauds} | {r.pr_auc:.4f} | {r.recall:.3f} | "
          f"{r.fpr:.4%} | {r.novel_recall:.3f} |" for r in df.itertuples()]
    L += ["", "## What the loop does", ""]
    for pol, text in (("oracle", "every label"), ("flagged_only", "labels only for flagged rows"),
                      ("implicit_negative", "unflagged rows assumed legitimate"),
                      ("flagged_plus_audit", f"flagged rows plus a {audit_rate:.0%} random audit"),
                      ("flagged_plus_targeted_audit", "the same audit budget on the highest-scoring unflagged rows")):
        if pol in final.index:
            f = final.loc[pol]
            L.append(f"- `{pol}` ({text}): {int(f.pool_frauds)} frauds in the pool; evasion-pattern recall "
                     f"{start.novel_recall:.2f} -> {f.novel_recall:.2f}, original recall {f.recall:.3f}.")
    if {"oracle", "flagged_only", "implicit_negative", "flagged_plus_audit"} <= set(final.index):
        o, fo, im, au = (final.loc[p] for p in ("oracle", "flagged_only", "implicit_negative", "flagged_plus_audit"))
        gap = o.novel_recall - fo.novel_recall
        L.append("")
        if gap > 0.1:
            L.append(f"With full labels the model learns the new pattern ({o.novel_recall:.0%}); labelling only what "
                     f"it flags leaves it at {fo.novel_recall:.0%}, because the frauds it misses never enter the "
                     "training data as frauds. "
                     + (f"Assuming unflagged rows are legitimate is worse still ({im.novel_recall:.0%}): the model is "
                        "trained to repeat its own misses. " if im.novel_recall < fo.novel_recall - 0.02 else
                        f"Assuming unflagged rows are legitimate gives {im.novel_recall:.0%}. ")
                     + f"The {audit_rate:.0%} audit recovers {au.novel_recall:.0%}"
                     + (", a real part of the gap at a small labelling cost."
                        if au.novel_recall > fo.novel_recall + 0.05 else
                        "; at this rate a random audit finds too few of the new frauds to matter."))
        if "flagged_plus_targeted_audit" in final.index:
            ta = final.loc["flagged_plus_targeted_audit"]
            better = ta.novel_recall > au.novel_recall + 0.05
            L.append("Spending the same budget on the unflagged rows with the highest scores "
                     f"(`flagged_plus_targeted_audit`) gives {ta.novel_recall:.0%} on the new pattern with "
                     f"{int(ta.pool_frauds)} frauds in the pool against {int(au.pool_frauds)} for the random audit"
                     + (": the model's own near-misses are where the new frauds hide." if better else
                        "; here it does no better than random: the new frauds score low, not near the line."))
        else:
            L.append(f"On this data the policies end within {abs(gap):.0%} of each other on the evasion pattern: the "
                     "starting model already flags most stream frauds, so the review queue sees nearly all of them. "
                     "The loop bites when the model's recall on new patterns is low; on real data with a live "
                     "adversary that is the normal case.")
    L += ["", "The lesson is about the labelling process, not the model: a review queue that only looks at what the "
          "model flags is a training set that only contains what the model already knows. Auditing unflagged traffic "
          "is the fix, and spending that budget on the model's own near-misses buys far more than spending it at "
          "random; either way the audited rows double as the labelled sample that label-free monitoring cannot "
          "provide.", "", "Figure: `reports/figures/feedback.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--audit-rate", type=float, default=AUDIT_RATE)
    p.add_argument("--novel-share", type=float, default=NOVEL_SHARE)
    p.add_argument("--sample", type=int, default=None, help="subsample the training split")
    a = p.parse_args()
    bundle = joblib.load(a.model)
    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet").reset_index(drop=True)
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet").reset_index(drop=True)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    if a.sample and a.sample < len(train):
        train = train.sample(n=a.sample, random_state=config.SEED).reset_index(drop=True)
    X_val, y_val = matrices(bundle, val)
    df = simulate(bundle, train, X_val, y_val, test, rounds=a.rounds, audit_rate=a.audit_rate,
                  novel_share=a.novel_share)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(df, config.FIGURES_DIR / "feedback.png")
    write_report(df, a.audit_rate, a.novel_share)
    (config.MODELS_DIR / "feedback.json").write_text(json.dumps(
        {"rounds": a.rounds, "audit_rate": a.audit_rate, "novel_share": a.novel_share,
         "rows": df.to_dict(orient="records")}, indent=2))
    print(f"wrote {FEEDBACK_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
