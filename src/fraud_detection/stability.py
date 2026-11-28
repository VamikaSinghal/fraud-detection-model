"""Explanation stability: can an analyst rely on the reasons, or only on the score?

A SHAP attribution that changes when the amount moves by one percent is not an explanation of the decision, it is
noise around it. Three checks, on the transactions the model actually flags:

1. Perturbation: each flagged row is copied with its money fields jittered by a small relative amount (default 1%),
   both are explained, and the top-k reason sets are compared (Jaccard overlap, same top reason, Spearman rank
   correlation of the full attribution vectors). The score change is recorded alongside, so instability of the
   reasons can be told apart from instability of the decision.
2. Cross-model agreement: the baseline and the adversarially hardened model explain the same rows; if two models that
   agree on the decision disagree on why, the "why" is a property of the model, not of the transaction.
3. True positives vs false positives: the two groups are reported separately, because an unstable explanation on a
   false positive is exactly the case where an analyst would be misled.
"""

import argparse
import json

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fraud_detection import config
from fraud_detection.explain import attributions
from fraud_detection.features import matrix
from fraud_detection.ood import MONEY

STABILITY_PATH = None  # report file; None means <config.ROOT>/reports/stability.md, looked up when it is written
TOP_K = 3
JITTER = 0.01


def stability_path():
    return STABILITY_PATH or config.under_root("reports", "stability.md")


def perturb(df: pd.DataFrame, jitter: float, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    out[MONEY] = out[MONEY].to_numpy() * rng.uniform(1 - jitter, 1 + jitter, (len(out), len(MONEY)))
    return out


def top_sets(contrib: np.ndarray, columns, k: int = TOP_K) -> list[frozenset]:
    return [frozenset(columns[j] for j in np.argsort(-np.abs(row))[:k]) for row in contrib]


def compare(c1: np.ndarray, c2: np.ndarray, columns, k: int = TOP_K) -> pd.DataFrame:
    s1, s2 = top_sets(c1, columns, k), top_sets(c2, columns, k)
    rows = []
    for i, (a, b) in enumerate(zip(s1, s2, strict=True)):
        rho = spearmanr(c1[i], c2[i]).statistic if np.ptp(c1[i]) > 0 and np.ptp(c2[i]) > 0 else float("nan")
        rows.append({"jaccard": len(a & b) / len(a | b),
                     "same_top1": columns[int(np.argmax(np.abs(c1[i])))] == columns[int(np.argmax(np.abs(c2[i])))],
                     "rank_corr": float(rho)})
    return pd.DataFrame(rows)


def perturbation_check(bundle: dict, df: pd.DataFrame, jitter: float, rng: np.random.Generator) -> pd.DataFrame:
    X = matrix(bundle, df); Xp = matrix(bundle, perturb(df, jitter, rng))
    c1, method = attributions(bundle, X); c2, _ = attributions(bundle, Xp)
    out = compare(c1, c2, list(X.columns))
    p1 = bundle["model"].predict_proba(X)[:, 1]; p2 = bundle["model"].predict_proba(Xp)[:, 1]
    out["score_change"] = np.abs(p1 - p2); out["method"] = method
    return out


def cross_model_check(a: dict, b: dict, df: pd.DataFrame) -> pd.DataFrame:
    Xa, Xb = matrix(a, df), matrix(b, df)
    ca, _ = attributions(a, Xa); cb, _ = attributions(b, Xb)
    out = compare(ca, cb, list(Xa.columns))
    out["both_flag"] = (a["model"].predict_proba(Xa)[:, 1] >= a.get("threshold", 0.5)) & \
                       (b["model"].predict_proba(Xb)[:, 1] >= b.get("threshold", 0.5))
    return out


def summarise(df: pd.DataFrame) -> dict:
    out = {"n": int(len(df)), "mean_jaccard": float(df.jaccard.mean()), "same_top1": float(df.same_top1.mean()),
           "mean_rank_corr": float(df.rank_corr.mean()), "share_jaccard_below_half": float((df.jaccard < 0.5).mean())}
    if "score_change" in df:
        out["mean_score_change"] = float(df.score_change.mean())
    return out


def plot(results: dict[str, pd.DataFrame], path):
    fig, ax = plt.subplots(figsize=(7, 4.2))
    names = list(results)
    ax.boxplot([results[n].jaccard for n in names], tick_labels=names, showmeans=True)
    ax.set(title=f"Top-{TOP_K} reason overlap (Jaccard)", ylabel="overlap", ylim=(-0.05, 1.05))
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(summary: dict[str, dict], jitter: float, path=None):
    path = path or stability_path()
    L = ["# Explanation stability", "", f"_Data: {config.data_source()}._", "",
         f"Top-{TOP_K} reasons compared between each flagged transaction and a copy with its money fields jittered by "
         f"up to {jitter:.0%}, and between the baseline and hardened models on the same rows.", "",
         "| Check | n | Mean Jaccard | Same top reason | Mean rank corr. | Share with overlap < 0.5 | "
         "Mean score change |", "|---|---|---|---|---|---|---|"]
    for name, s in summary.items():
        sc = f"{s['mean_score_change']:.4f}" if "mean_score_change" in s else "-"
        L.append(f"| {name} | {s['n']} | {s['mean_jaccard']:.2f} | {s['same_top1']:.0%} | {s['mean_rank_corr']:.2f} | "
                 f"{s['share_jaccard_below_half']:.0%} | {sc} |")
    tp, fp = summary.get("perturbation: true positives"), summary.get("perturbation: false positives")
    L += ["", "## Reading it", ""]
    if tp:
        L.append(f"On true positives a {jitter:.0%} jitter keeps the same top reason {tp['same_top1']:.0%} of the time "
                 f"and the same top-{TOP_K} set with mean overlap {tp['mean_jaccard']:.2f}, while the score moves by "
                 f"{tp['mean_score_change']:.3f} on average"
                 + ("; the reasons are at least as stable as the decision." if tp["mean_jaccard"] >= 0.6 else
                    "; the reasons move more than the decision does, so an analyst should read them as a ranking of "
                    "signals, not as a fixed cause."))
    if fp and tp:
        L.append("")
        L.append(f"On false positives the overlap is {fp['mean_jaccard']:.2f} (same top reason {fp['same_top1']:.0%})"
                 + (". False positives sit near the boundary, where attributions trade places easily; that is one more "
                    "argument for routing them to review rather than auto-blocking on a reason the model itself cannot "
                    "hold still." if fp["mean_jaccard"] < tp["mean_jaccard"] - 0.05 else
                    ", about the same as for true positives."))
    cm = summary.get("baseline vs hardened")
    if cm:
        L.append("")
        L.append(f"The baseline and hardened models agree on the top reason {cm['same_top1']:.0%} of the time (overlap "
                 f"{cm['mean_jaccard']:.2f}). Adversarial training changes what the model leans on, so explanations "
                 "written for one model do not transfer to its replacement; regenerate case notes after a promotion.")
    L += ["", "Figure: `reports/figures/stability.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    matplotlib.use("Agg")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--rows", type=int, default=200, help="max flagged rows per group")
    p.add_argument("--jitter", type=float, default=JITTER)
    a = p.parse_args()
    rng = np.random.default_rng(config.SEED)
    bundle = joblib.load(a.model)
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    X = matrix(bundle, test)
    pred = bundle["model"].predict_proba(X)[:, 1] >= bundle.get("threshold", 0.5)
    y = test[config.TARGET].to_numpy()
    groups = {"true positives": test[pred & (y == 1)], "false positives": test[pred & (y == 0)]}
    results, summary = {}, {}
    for name, rows in groups.items():
        if rows.empty:
            continue
        rows = rows.sample(n=min(a.rows, len(rows)), random_state=config.SEED)
        res = perturbation_check(bundle, rows, a.jitter, rng)
        results[f"perturbation: {name}"] = res; summary[f"perturbation: {name}"] = summarise(res)
        print(f"{name}: {summary[f'perturbation: {name}']}")
    hard = config.MODELS_DIR / "hardened.joblib"
    if hard.exists():
        flagged = pd.concat([g for g in groups.values() if not g.empty]).sample(frac=1, random_state=config.SEED)
        flagged = flagged.head(a.rows)
        res = cross_model_check(bundle, joblib.load(hard), flagged)
        results["baseline vs hardened"] = res; summary["baseline vs hardened"] = summarise(res)
        print(f"baseline vs hardened: {summary['baseline vs hardened']}")
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(results, config.FIGURES_DIR / "stability.png")
    write_report(summary, a.jitter)
    (config.MODELS_DIR / "stability.json").write_text(json.dumps({"jitter": a.jitter, "top_k": TOP_K, **summary},
                                                                 indent=2))
    print(f"wrote {config.shown(stability_path())}")


if __name__ == "__main__":
    main()
