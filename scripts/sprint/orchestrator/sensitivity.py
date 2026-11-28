"""Orchestrator sensitivity sweeps (sprint Phase 4): training-set size, fraud prevalence and the cost ratio.

Three questions the specialist agents do not cover:

1. Training size. How much do test PR-AUC and recall at the validation-chosen threshold move when only 10%, 25%,
   50% or 100% of the training split is available, across three subsampling seeds?
2. Prevalence. On fresh synthetic datasets generated at 0.05%, 0.13% (the default), 0.5% and 2% fraud, with the same
   pipeline (account history, 70/15/15 split, tuned HGB, cost threshold on validation), what happens to PR-AUC
   (which scales with prevalence), ROC-AUC (which does not), recall and precision? Three data seeds each.
3. Cost ratio. For the baseline model, how do the validation-chosen threshold, test recall, precision and alert rate
   move as the false-negative : false-positive cost ratio goes from 1 to 200?

All operating points are chosen on validation; test is used once per configuration. Data: synthetic PaySim-shaped.
Run from the worktree root:  <py wrapper> scripts/sprint/orchestrator/sensitivity.py [size|prevalence|cost|all]
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud_detection import config, synth, tracking
from fraud_detection.data import split
from fraud_detection.evaluate import tune_threshold
from fraud_detection.features import engineer, to_matrix
from fraud_detection.sequence import add_account_history
from fraud_detection.train import build_models

OUT = Path("experiments/results/orchestrator")
STUDY = "orchestrator"
TUNED = json.loads((config.MODELS_DIR / "tuned_params.json").read_text())["hist_gradient_boosting"]
SEEDS = (0, 1, 2)


def hgb(pos_weight: float, seed: int):
    m = build_models(pos_weight, seed=seed)["hist_gradient_boosting"]
    return m.set_params(**TUNED)


def matrices(train, val, test):
    X_tr, y_tr = to_matrix(engineer(train))
    X_val, y_val = to_matrix(engineer(val))
    X_te, y_te = to_matrix(engineer(test))
    cols = list(X_tr.columns)
    return (X_tr, y_tr), (X_val.reindex(columns=cols, fill_value=0), y_val), (X_te.reindex(columns=cols, fill_value=0),
                                                                               y_te)


def operating(y_val, p_val, y_te, p_te, c_fn=config.COST_FALSE_NEGATIVE, c_fp=config.COST_FALSE_POSITIVE):
    t, _ = tune_threshold(y_val, p_val, c_fn=c_fn, c_fp=c_fp)
    pred = p_te >= t
    y = np.asarray(y_te).astype(bool)
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    return {
        "threshold": t,
        "pr_auc": float(average_precision_score(y_te, p_te)),
        "roc_auc": float(roc_auc_score(y_te, p_te)),
        "recall": tp / max(int(y.sum()), 1),
        "precision": tp / max(tp + fp, 1),
        "alert_rate": float(pred.mean()),
        "cost": c_fn * fn + c_fp * fp,
        "test_frauds": int(y.sum()),
        "tp": tp, "fp": fp, "fn": fn,
    }


def bootstrap_pr_auc(y, p, n=300, seed=0):
    """Stratified percentile bootstrap of PR-AUC over test rows (frauds and legits resampled separately)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(average_precision_score(y[idx], p[idx]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summarize(df: pd.DataFrame, by: str, cols) -> pd.DataFrame:
    g = df.groupby(by)[list(cols)]
    out = g.mean().add_suffix("_mean").join(g.std(ddof=1).add_suffix("_sd")).join(g.min().add_suffix("_min")).join(
        g.max().add_suffix("_max"))
    return out.reset_index()


def flat(summ: pd.DataFrame, by: str, cols) -> dict:
    """Scalar metrics for the registry: '<metric>_mean@<level>' and '<metric>_sd@<level>'."""
    out = {}
    for _, row in summ.iterrows():
        for c in cols:
            out[f"{c}_mean@{row[by]:g}"] = float(row[f"{c}_mean"])
            out[f"{c}_sd@{row[by]:g}"] = float(row[f"{c}_sd"])
    return out


def size_sweep():
    paths = [config.PROCESSED_DIR / f"{s}.parquet" for s in ("train", "val", "test")]
    train, val, test = (pd.read_parquet(p) for p in paths)
    (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = matrices(train, val, test)
    rows = []
    with tracking.Timer() as t:
        for frac in (0.10, 0.25, 0.50, 1.00):
            for seed in SEEDS:
                if frac < 1.0:  # stratified subsample so every fraction keeps the class balance
                    rng = np.random.default_rng(seed)
                    pos, neg = np.flatnonzero(y_tr == 1), np.flatnonzero(y_tr == 0)
                    idx = np.sort(np.concatenate([rng.choice(pos, int(round(frac * len(pos))), replace=False),
                                                  rng.choice(neg, int(round(frac * len(neg))), replace=False)]))
                else:
                    idx = np.arange(len(y_tr))
                Xs, ys = X_tr.iloc[idx], y_tr.iloc[idx]
                pw = float((ys == 0).sum() / max((ys == 1).sum(), 1))
                m = hgb(pw, seed).fit(Xs, ys)
                r = operating(y_val, m.predict_proba(X_val)[:, 1], y_te, p_te := m.predict_proba(X_te)[:, 1])
                r.update(frac=frac, seed=seed, train_rows=int(len(ys)), train_frauds=int(ys.sum()))
                if seed == 0:
                    r["pr_auc_ci"] = bootstrap_pr_auc(y_te, p_te)
                rows.append(r)
                print(f"size {frac:.2f} seed {seed}: PR-AUC {r['pr_auc']:.4f} recall {r['recall']:.3f} "
                      f"frauds {r['train_frauds']}", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "size_sweep.csv", index=False)
    summ = summarize(df, "frac", ["pr_auc", "recall", "precision", "cost"])
    summ.to_csv(OUT / "size_sweep_summary.csv", index=False)
    tracking.record("training_size_sweep", study=STUDY, dataset="synthetic_paysim", data_paths=paths,
                    split="random 70/15/15 (baseline); train subsampled stratified", seeds=SEEDS,
                    config={"fractions": [0.1, 0.25, 0.5, 1.0], "model": "hgb tuned", "threshold": "cost on val"},
                    model="hist_gradient_boosting", metrics=flat(summ, "frac", ["pr_auc", "recall"]),
                    runtime_s=t.seconds, artifacts=[OUT / "size_sweep.csv", OUT / "size_sweep_summary.csv"])
    print(summ.to_string(index=False))


def prevalence_sweep(rows_per_dataset: int = 300_000):
    rows = []
    with tracking.Timer() as t:
        for rate in (0.0005, 0.0013, 0.005, 0.02):
            for seed in SEEDS:
                df = synth.generate(rows=rows_per_dataset, fraud_rate=rate, seed=1000 + seed)
                df = add_account_history(df.drop(columns=config.LEAKAGE_COLS))
                train, val, test = split(df, seed=config.SEED)
                (X_tr, y_tr), (X_val, y_val), (X_te, y_te) = matrices(train, val, test)
                pw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
                m = hgb(pw, config.SEED).fit(X_tr, y_tr)
                r = operating(y_val, m.predict_proba(X_val)[:, 1], y_te, m.predict_proba(X_te)[:, 1])
                r.update(fraud_rate=rate, data_seed=1000 + seed, realized_rate=float(df[config.TARGET].mean()),
                         train_frauds=int(y_tr.sum()))
                rows.append(r)
                print(f"rate {rate} seed {seed}: PR-AUC {r['pr_auc']:.4f} ROC {r['roc_auc']:.4f} recall "
                      f"{r['recall']:.3f} precision {r['precision']:.3f} test frauds {r['test_frauds']}", flush=True)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "prevalence_sweep.csv", index=False)
    summ = summarize(df, "fraud_rate", ["pr_auc", "roc_auc", "recall", "precision"])
    summ.to_csv(OUT / "prevalence_sweep_summary.csv", index=False)
    tracking.record("prevalence_sweep", study=STUDY, dataset="synthetic_paysim (fresh draws)",
                    dataset_fingerprint=f"synth.generate(rows={rows_per_dataset}, fraud_rate in (0.0005, 0.0013, "
                                        "0.005, 0.02), seed=1000+s)",
                    split="random 70/15/15 per dataset", seeds=[1000 + s for s in SEEDS],
                    config={"rows": rows_per_dataset, "model": "hgb tuned", "threshold": "cost on val"},
                    model="hist_gradient_boosting", metrics=flat(summ, "fraud_rate", ["pr_auc", "roc_auc", "recall"]),
                    runtime_s=t.seconds, artifacts=[OUT / "prevalence_sweep.csv", OUT / "prevalence_sweep_summary.csv"])
    print(summ.to_string(index=False))


def cost_sweep():
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    paths = [config.PROCESSED_DIR / f"{s}.parquet" for s in ("val", "test")]
    val, test = (pd.read_parquet(p) for p in paths)
    from fraud_detection.features import proba

    p_val, p_te = proba(bundle, val), proba(bundle, test)
    y_val, y_te = val[config.TARGET].to_numpy(), test[config.TARGET].to_numpy()
    rows = []
    with tracking.Timer() as t:
        for ratio in (1, 2, 5, 10, 20, 50, 100, 200):
            r = operating(y_val, p_val, y_te, p_te, c_fn=float(ratio), c_fp=1.0)
            r.update(cost_ratio=ratio)
            rows.append(r)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "cost_sweep.csv", index=False)
    tracking.record("cost_ratio_sweep", study=STUDY, dataset="synthetic_paysim", data_paths=paths,
                    split="random 70/15/15 (baseline)", seeds=[config.SEED],
                    config={"ratios": [1, 2, 5, 10, 20, 50, 100, 200], "model": "models/best.joblib raw score"},
                    model=bundle["name"],
                    metrics={f"{k}@{int(r)}": v for r, row in zip(df["cost_ratio"], df.to_dict(orient="records"),
                                                                    strict=True)
                             for k, v in row.items() if k in ("recall", "precision", "alert_rate")},
                    runtime_s=t.seconds,
                    artifacts=[OUT / "cost_sweep.csv"])
    print(df[["cost_ratio", "threshold", "recall", "precision", "alert_rate", "tp", "fp", "fn"]].to_string(index=False))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("cost", "all"):
        cost_sweep()
    if which in ("size", "all"):
        size_sweep()
    if which in ("prevalence", "all"):
        prevalence_sweep()
