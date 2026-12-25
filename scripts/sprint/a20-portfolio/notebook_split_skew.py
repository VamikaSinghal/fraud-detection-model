"""How much does running notebooks/02_features.ipynb change the pipeline's numbers?

The notebook's last cell writes data/processed/{train,val,test}.parquet with `data.split(df)` straight from the raw
CSV. `fraud-splits` (data.main) writes the same files after `schema.validate_or_raise` and
`sequence.add_account_history` on the full time-ordered file. The notebook's files have the same rows (same seed,
same order, same stratified split) but none of the six account-history columns, and nothing fails afterwards:
`features.engineer` recomputes history when the columns are missing, but only from the rows of the split it is
given, so a test transaction no longer sees the same accounts' earlier rows in train and validation.

Everything here is computed in memory; no file is written except the result JSON.

1. Same rows? The notebook's splits against data.main's, compared on the raw columns.
2. What changes in the features: the share of test rows (and test frauds) whose destination / origin history differs.
3. The shipped model (models/best.joblib, its own threshold) on the same 45,000 test rows with each version of the
   features: PR-AUC, recall, precision and the deployed three-way decision; paired bootstrap (stratified by class,
   same rows in both arms) for the PR-AUC and recall differences.
4. Optionally (--retrain-seeds), what `make train && make evaluate` would report after the notebook: the tuned HGB
   retrained on each version of the splits with the same seeds (paired), threshold tuned on its own validation split.

Synthetic PaySim-shaped data. Usage (from the worktree root):
  $PY scripts/sprint/a20-portfolio/notebook_split_skew.py [--boot 1000] [--retrain-seeds 0 1 2] [--out FILE]
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraud_detection import config, data, evaluate, train
from fraud_detection.features import engineer, matrix, to_matrix
from fraud_detection.predict import score
from fraud_detection.sequence import history_columns

RAW_COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
            "newbalanceDest", "isFraud"]
HIST = history_columns("dest") + history_columns("orig")


def notebook_splits(raw_path: Path):
    """Exactly the notebook's last cell (after its first cell's `load_raw`)."""
    df = data.load_raw(raw_path)
    return data.split(df.drop(columns=config.LEAKAGE_COLS))


def key(df: pd.DataFrame) -> pd.Series:
    return pd.util.hash_pandas_object(df[RAW_COLS].astype({"type": str}), index=False)


def metrics(y, p, thr) -> dict:
    flag = p >= thr
    return {"pr_auc": float(average_precision_score(y, p)), "recall": float(flag[y == 1].mean()),
            "precision": float(y[flag].mean()) if flag.any() else float("nan"), "flagged": int(flag.sum())}


def paired_boot(y, p_a, p_b, thr, n_boot, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d_auc, d_rec = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        yy = y[idx]
        d_auc.append(average_precision_score(yy, p_b[idx]) - average_precision_score(yy, p_a[idx]))
        d_rec.append((p_b[idx][yy == 1] >= thr).mean() - (p_a[idx][yy == 1] >= thr).mean())
    q = lambda v: [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)]  # noqa: E731
    return {"pr_auc_diff_ci95": q(d_auc), "recall_diff_ci95": q(d_rec), "boot": n_boot,
            "resampling": "rows, stratified by class, same rows in both arms"}


def decisions(bundle, df) -> dict:
    s = score(df.reset_index(drop=True), bundle)
    y = df[config.TARGET].to_numpy()
    out = {}
    for cls, name in ((1, "fraud"), (0, "legit")):
        vc = s.loc[y == cls, "decision"].value_counts()
        out[name] = {d: int(vc.get(d, 0)) for d in ("fraud", "review", "legit")}
    return out


def retrain(seed: int, tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame) -> dict:
    X_tr, y_tr = to_matrix(engineer(tr))
    X_va, y_va = to_matrix(engineer(va))
    X_te, y_te = to_matrix(engineer(te))
    X_va, X_te = X_va.reindex(columns=X_tr.columns, fill_value=0), X_te.reindex(columns=X_tr.columns, fill_value=0)
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    model = train.build_models(pos_weight, seed=seed)["hist_gradient_boosting"]
    tuned = json.loads((config.MODELS_DIR / "tuned_params.json").read_text()).get("hist_gradient_boosting", {})
    model.set_params(**tuned)
    model.fit(X_tr, y_tr)
    thr, _ = evaluate.tune_threshold(y_va.to_numpy(), model.predict_proba(X_va)[:, 1])
    m = evaluate.test_metrics(y_te.to_numpy(), model.predict_proba(X_te)[:, 1], thr)
    return {k: m[k] for k in ("pr_auc", "recall", "precision", "threshold", "tp", "fp")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--retrain-seeds", type=int, nargs="*", default=[])
    p.add_argument("--out", default=None)
    a = p.parse_args()
    t0 = time.time()
    raw = config.RAW_DIR / "synthetic.csv"
    pipe = {s: pd.read_parquet(config.PROCESSED_DIR / f"{s}.parquet") for s in ("train", "val", "test")}
    nb = dict(zip(("train", "val", "test"), notebook_splits(raw), strict=True))
    res = {"data": "synthetic PaySim-shaped, data/raw/synthetic.csv (300,000 rows); random 70/15/15 split",
           "pipeline_splits": "data/processed/*.parquet written by fraud_detection.data (data.main)",
           "notebook_splits": "notebooks/02_features.ipynb last cell, recomputed in memory"}

    same = {}
    for s in pipe:
        a_keys, b_keys = key(pipe[s]).sort_values().to_numpy(), key(nb[s]).sort_values().to_numpy()
        same[s] = {"rows_pipeline": len(pipe[s]), "rows_notebook": len(nb[s]),
                   "identical_row_sets": bool(len(a_keys) == len(b_keys) and (a_keys == b_keys).all()),
                   "history_columns_in_notebook_file": [c for c in HIST if c in nb[s].columns]}
    res["rows"] = same

    # align the notebook's test rows to the pipeline's order, then compare features row by row
    te_pipe = pipe["test"].reset_index(drop=True)
    order = pd.Series(range(len(nb["test"])), index=key(nb["test"]).to_numpy())
    te_nb = nb["test"].reset_index(drop=True).iloc[order.loc[key(te_pipe).to_numpy()].to_numpy()].reset_index(drop=True)
    hist_nb = engineer(te_nb)[HIST].reset_index(drop=True)
    y = te_pipe[config.TARGET].to_numpy()
    changed = {}
    for c in HIST:
        diff = ~np.isclose(te_pipe[c].to_numpy(dtype=float), hist_nb[c].to_numpy(dtype=float))
        changed[c] = {"test_rows": round(float(diff.mean()), 4), "test_frauds": round(float(diff[y == 1].mean()), 4)}
    res["history_differs_share"] = changed

    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    thr = float(bundle["threshold"])
    p_pipe = bundle["model"].predict_proba(matrix(bundle, te_pipe))[:, 1]
    p_nb = bundle["model"].predict_proba(matrix(bundle, te_nb))[:, 1]
    res["shipped_model"] = {"threshold": round(thr, 4), "frauds": int(y.sum()),
                            "pipeline": metrics(y, p_pipe, thr), "notebook": metrics(y, p_nb, thr),
                            "paired_bootstrap_notebook_minus_pipeline": paired_boot(y, p_pipe, p_nb, thr, a.boot),
                            "deployed_decision": {"pipeline": decisions(bundle, te_pipe),
                                                  "notebook": decisions(bundle, te_nb)}}
    if a.retrain_seeds:
        rows = []
        for seed in a.retrain_seeds:
            rows.append({"seed": seed, "pipeline": retrain(seed, pipe["train"], pipe["val"], pipe["test"]),
                         "notebook": retrain(seed, nb["train"], nb["val"], nb["test"])})
        d = [r["notebook"]["pr_auc"] - r["pipeline"]["pr_auc"] for r in rows]
        res["retrain"] = {"model": "hist_gradient_boosting with models/tuned_params.json",
                          "threshold": "cost-tuned on each version's own validation split",
                          "runs": rows, "pr_auc_diff_per_seed": [round(x, 4) for x in d],
                          "pr_auc_diff_mean": round(float(np.mean(d)), 4)}
    res["runtime_s"] = round(time.time() - t0, 1)
    text = json.dumps(res, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
