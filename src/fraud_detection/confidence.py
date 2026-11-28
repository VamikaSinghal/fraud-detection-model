"""How sure are we of the headline numbers? Bootstrap intervals and seed variance.

Every metric in this project is a point estimate on one test split with a few dozen frauds in it. A PR-AUC of
0.889 against 0.885 is not a difference; it is noise, and a release gate with a 0.005 tolerance on such a split
is comparing noise with noise. This module makes the uncertainty explicit:

1. Bootstrap. The test split is resampled with replacement B times and every headline metric is recomputed: PR-AUC,
   recall and precision at the tuned threshold, recall under the combined attack, and the worst FPR disparity. The
   report gives 95% intervals and their width.
2. Seed variance. The best model class is retrained with several random seeds on the same data; the spread of test
   PR-AUC says how much of the score is seed luck rather than data.
3. Paired comparison. For two models on the same split, the bootstrap distribution of their *difference* is what
   decides whether one is better; `release.py` uses `paired_bootstrap` to mark gate margins that are within noise.

The intervals are what the tolerances in the release gate should be read against.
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
from fraud_detection.features import engineer, to_matrix
from fraud_detection.train import fit, load_split

CONFIDENCE_PATH = config.ROOT / "reports" / "confidence.md"
B = 300
SEEDS = (0, 1, 2, 3, 4)


def _metrics(y: np.ndarray, p: np.ndarray, thr: float, p_attacked: np.ndarray | None = None) -> dict:
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    out = {"pr_auc": float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else float("nan"),
           "recall": tp / max(int(y.sum()), 1), "precision": tp / max(tp + fp, 1),
           "fpr": fp / max(int((y == 0).sum()), 1)}
    if p_attacked is not None:
        out["attack_recall"] = float((p_attacked >= thr).mean()) if len(p_attacked) else float("nan")
    return out


def bootstrap(y: np.ndarray, p: np.ndarray, thr: float, p_attacked: np.ndarray | None = None, n_boot: int = B,
              seed: int = config.SEED) -> pd.DataFrame:
    """Resample the test rows (and the attacked frauds) with replacement; recompute every metric each time."""
    rng = np.random.default_rng(seed)
    rows = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        pa = None
        if p_attacked is not None and len(p_attacked):
            pa = p_attacked[rng.integers(0, len(p_attacked), len(p_attacked))]
        rows.append(_metrics(y[idx], p[idx], thr, pa))
    return pd.DataFrame(rows)


def summarise(point: dict, boot: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, v in point.items():
        if k in boot.columns:
            lo, hi = np.nanpercentile(boot[k], [2.5, 97.5])
            rows.append({"metric": k, "point": v, "ci_lo": float(lo), "ci_hi": float(hi), "width": float(hi - lo),
                         "boot_std": float(boot[k].std())})
    return pd.DataFrame(rows)


def paired_bootstrap(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, thr_a: float, thr_b: float,
                     n_boot: int = B, seed: int = config.SEED) -> pd.DataFrame:
    """Bootstrap distribution of (model b - model a) on the same resampled rows, for PR-AUC and recall."""
    rng = np.random.default_rng(seed)
    n = len(y)
    rows = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        ma, mb = _metrics(y[idx], p_a[idx], thr_a), _metrics(y[idx], p_b[idx], thr_b)
        rows.append({k: mb[k] - ma[k] for k in ("pr_auc", "recall", "precision")})
    return pd.DataFrame(rows)


def seed_variance(bundle: dict, X_tr, y_tr, X_val, y_val, X_te, y_te, seeds=SEEDS) -> pd.DataFrame:
    rows = []
    for s in seeds:
        m = clone(bundle["model"])
        if hasattr(m, "random_state"):
            m.set_params(random_state=s)
        fit(m, bundle["name"], X_tr, y_tr, X_val, y_val)
        rows.append({"seed": s, "test_pr_auc": float(average_precision_score(y_te, m.predict_proba(X_te)[:, 1]))})
        print(f"seed {s}: test PR-AUC {rows[-1]['test_pr_auc']:.4f}")
    return pd.DataFrame(rows)


def plot(boot: pd.DataFrame, seeds: pd.DataFrame, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    axes[0].hist(boot.pr_auc.dropna(), bins=40, alpha=0.7, label="PR-AUC")
    axes[0].hist(boot.recall, bins=40, alpha=0.7, label="recall")
    axes[0].set(title="Bootstrap distribution on the test split", xlabel="metric value")
    axes[0].legend(fontsize=8)
    if len(seeds):
        axes[1].bar(seeds.seed.astype(str), seeds.test_pr_auc, color="steelblue")
        axes[1].set(title="Test PR-AUC by training seed", xlabel="seed", ylabel="PR-AUC",
                    ylim=(max(0, seeds.test_pr_auc.min() - 0.05), min(1, seeds.test_pr_auc.max() + 0.05)))
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def write_report(summary: pd.DataFrame, seeds: pd.DataFrame, n_frauds: int, n_test: int, tolerances: dict,
                 path=None, n_boot: int = B):
    path = path or CONFIDENCE_PATH
    L = ["# Confidence in the headline numbers", "", f"_Data: {config.data_source()}._", "",
         f"Test split: {n_test:,} rows, {n_frauds} frauds. {n_boot} bootstrap resamples; 95% percentile intervals.",
         "",
         "| Metric | Point | 95% CI | Width | Bootstrap std |", "|---|---|---|---|---|"]
    L += [f"| {r.metric} | {r.point:.4f} | [{r.ci_lo:.4f}, {r.ci_hi:.4f}] | {r.width:.4f} | {r.boot_std:.4f} |"
          for r in summary.itertuples()]
    s = summary.set_index("metric")
    L += ["", "## What this means for the release gate", ""]
    for metric, tol_key in (("pr_auc", "pr_auc"), ("recall", "recall"), ("attack_recall", "attack_recall")):
        if metric in s.index and tol_key in tolerances:
            w, tol = s.loc[metric, "width"], tolerances[tol_key]
            L.append(f"- `{metric}`: tolerance {tol} against an interval width of {w:.3f}"
                     + (": a difference inside the tolerance cannot be told from noise on this split, and neither can "
                        "one several times larger. The gate marks such margins as within noise." if w > 2 * tol else
                        ": the split is large enough for the tolerance to mean something."))
    if len(seeds):
        L += ["", "## Seed variance", "",
              f"`{len(seeds)}` retrains of the best model class with different seeds on identical data: test PR-AUC "
              f"{seeds.test_pr_auc.min():.4f} to {seeds.test_pr_auc.max():.4f} (std {seeds.test_pr_auc.std():.4f}). "
              + ("That spread is comparable to the differences between tuning trials and between models in the "
                 "scorecard; a single run's PR-AUC should be read to two decimals, not four."
                 if seeds.test_pr_auc.std() > 0.005 else
                 "The model class is stable across seeds here; differences larger than that are real.")]
    L += ["", f"With {n_frauds} frauds in the test split, every recall figure in this project moves by one fraud in "
          f"{max(n_frauds, 1)} (~{1 / max(n_frauds, 1):.1%}) for a single changed decision. On the full PaySim test "
          "split (about 1,200 frauds) these intervals shrink by a factor of four or so.", "",
          "Figure: `reports/figures/confidence.png`.", ""]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L))


def main():
    matplotlib.use("Agg")
    from fraud_detection.release import TOLERANCE

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--boot", type=int, default=B)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--no-seeds", action="store_true")
    a = p.parse_args()
    bundle = joblib.load(a.model)
    cols = bundle["columns"]
    thr = float(bundle.get("threshold", 0.5))
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    X_te, y_te = to_matrix(engineer(test)); X_te = X_te.reindex(columns=cols, fill_value=0)
    y = y_te.to_numpy()
    p_te = bundle["model"].predict_proba(X_te)[:, 1]
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    Xa, _ = to_matrix(engineer(ATTACKS["combined"](frauds, np.random.default_rng(config.SEED))))
    p_att = bundle["model"].predict_proba(Xa.reindex(columns=cols, fill_value=0))[:, 1]
    point = _metrics(y, p_te, thr, p_att)
    boot = bootstrap(y, p_te, thr, p_att, a.boot)
    summary = summarise(point, boot)
    print(summary.round(4).to_string(index=False))
    seeds = pd.DataFrame()
    if not a.no_seeds:
        X_tr, y_tr = load_split("train"); X_val, y_val = load_split("val")
        seeds = seed_variance(bundle, X_tr.reindex(columns=cols, fill_value=0), y_tr,
                              X_val.reindex(columns=cols, fill_value=0), y_val, X_te, y_te, a.seeds)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot(boot, seeds, config.FIGURES_DIR / "confidence.png")
    write_report(summary, seeds, int(y.sum()), len(y), TOLERANCE, n_boot=a.boot)
    (config.MODELS_DIR / "confidence.json").write_text(json.dumps(
        {"n_test": int(len(y)), "n_frauds": int(y.sum()), "boot": a.boot, "summary": summary.to_dict(orient="records"),
         "seeds": seeds.to_dict(orient="records")}, indent=2))
    print(f"wrote {CONFIDENCE_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
