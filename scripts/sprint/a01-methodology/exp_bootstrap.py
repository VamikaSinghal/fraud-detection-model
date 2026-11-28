"""Check 7: what do the published bootstrap intervals cover?

`confidence.bootstrap` (confidence.py:50) resamples test rows with the model and the validation-tuned threshold held
fixed. That interval is about one trained model at one threshold on rows like the test rows. Two questions:

A. On the shipped split: how much wider are intervals that also resample the validation rows and re-tune the
   threshold each time, or that resample destination accounts instead of rows?

B. Coverage, by simulation. The whole pipeline (random 70/15/15 split, train with the shipped configuration,
   threshold tuned on validation, 95% interval on test) is run on K independent datasets from the same generator.
   For each run, two truths are computed on a large independent pool of fresh data (seeds 101-103, 900,000 rows,
   about 1,170 frauds, new accounts):
   - conditional: this run's model and threshold on new data (what a reader of "recall 0.91 [0.83, 0.98]" expects);
   - procedure: the mean of the conditional truths over runs (what "this pipeline achieves").
   Each interval method's coverage of each truth is counted. K = 20 runs (seeds 201-220), 1,000 resamples each.
   SYNTHETIC data only; with K = 20 a coverage estimate has a binomial standard error of about 5 points.

    $PY scripts/sprint/a01-methodology/exp_bootstrap.py
"""

import sys
import time

import joblib
import numpy as np
import pandas as pd
from common import (
    APBoot,
    cluster_counts,
    fit_predict,
    fresh_draw,
    load_splits,
    matrix,
    point,
    row_counts,
    tune_threshold,
    write,
)

from fraud_detection import config, data

B = 1000
RUN_SEEDS = tuple(range(201, 221))
POOL_SEEDS = (101, 102, 103)


def intervals(y_te, p_te, thr, y_va, p_va, dest_te, seed):
    """95% percentile intervals for PR-AUC and recall at the threshold, by three resampling schemes."""
    rng = np.random.default_rng(seed)
    A = APBoot(y_te, p_te)
    _, inv = np.unique(dest_te, return_inverse=True)
    flag = p_te >= thr
    res = {"rows_fixed_threshold": {"ap": [], "rec": [], "prec": []},
           "dest_clusters_fixed_threshold": {"ap": [], "rec": [], "prec": []},
           "rows_retuned_threshold": {"ap": [], "rec": [], "prec": []}}
    for _ in range(B):
        w = row_counts(rng, len(y_te))
        if (w * y_te).sum() == 0:
            continue
        ap = A.ap(A.weights(w))
        res["rows_fixed_threshold"]["ap"].append(ap)
        res["rows_fixed_threshold"]["rec"].append((w * y_te * flag).sum() / (w * y_te).sum())
        res["rows_fixed_threshold"]["prec"].append((w * y_te * flag).sum() / max((w * flag).sum(), 1e-12))
        # validation resample -> new threshold, applied to the same test resample
        iv = rng.integers(0, len(y_va), len(y_va))
        t2, _ = tune_threshold(y_va[iv], p_va[iv])
        f2 = p_te >= t2
        res["rows_retuned_threshold"]["ap"].append(ap)
        res["rows_retuned_threshold"]["rec"].append((w * y_te * f2).sum() / (w * y_te).sum())
        res["rows_retuned_threshold"]["prec"].append((w * y_te * f2).sum() / max((w * f2).sum(), 1e-12))
        wc = cluster_counts(rng, inv, inv.max() + 1)
        if (wc * y_te).sum() == 0:
            continue
        res["dest_clusters_fixed_threshold"]["ap"].append(A.ap(A.weights(wc)))
        res["dest_clusters_fixed_threshold"]["rec"].append((wc * y_te * flag).sum() / (wc * y_te).sum())
        res["dest_clusters_fixed_threshold"]["prec"].append((wc * y_te * flag).sum() / max((wc * flag).sum(), 1e-12))
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {m: {k: q(v) for k, v in d.items()} for m, d in res.items()}


def main():
    t0 = time.time()
    c = joblib.load(config.MODELS_DIR / "best.joblib")["columns"]
    pool = [matrix(fresh_draw(s), c) for s in POOL_SEEDS]
    Xp = pd.concat([x for x, _ in pool], ignore_index=True); yp = np.concatenate([y for _, y in pool])
    del pool
    out = {"data": "synthetic PaySim-shaped; runs on fresh draws 201-220; truth pool = fresh draws 101-103",
           "B": B, "pool_rows": int(len(yp)), "pool_frauds": int(yp.sum())}

    # A. the shipped split, shipped model
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    tr, va, te = load_splits()
    (Xva, yva), (Xte, yte) = matrix(va, c), matrix(te, c)
    pva, pte = b["model"].predict_proba(Xva)[:, 1], b["model"].predict_proba(Xte)[:, 1]
    shipped = {"point": point(yte, pte, b["threshold"]),
               "intervals": intervals(yte, pte, b["threshold"], yva, pva, te.nameDest.astype(str).to_numpy(), 0)}
    pp = b["model"].predict_proba(Xp)[:, 1]
    shipped["new_data_truth"] = point(yp, pp, b["threshold"])
    out["shipped"] = shipped
    print("shipped:", shipped["point"]["pr_auc"], shipped["point"]["recall"], shipped["intervals"],
          "truth", shipped["new_data_truth"]["pr_auc"], shipped["new_data_truth"]["recall"], flush=True)

    # B. coverage
    runs = []
    for s in RUN_SEEDS:
        t1 = time.time()
        df = fresh_draw(s)
        tr, va, te = data.split(df, seed=s)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = (matrix(d, c) for d in (tr, va, te))
        r = fit_predict(Xtr, ytr, Xva, yva, {"test": Xte, "pool": Xp}, seed=s)
        thr = r["threshold"]
        est = point(yte, r["p"]["test"], thr)
        truth = point(yp, r["p"]["pool"], thr)
        iv = intervals(yte, r["p"]["test"], thr, yva, r["p_val"], te.nameDest.astype(str).to_numpy(), s)
        runs.append({"seed": s, "test_frauds": est["frauds"], "val_frauds": int(yva.sum()), "threshold": thr,
                     "test_pr_auc": est["pr_auc"], "test_recall": est["recall"], "test_precision": est["precision"],
                     "truth_pr_auc": truth["pr_auc"], "truth_recall": truth["recall"],
                     "truth_precision": truth["precision"], "intervals": iv})
        print(f"run {s}: test PR-AUC {est['pr_auc']:.3f} truth {truth['pr_auc']:.3f} | recall {est['recall']:.3f} "
              f"truth {truth['recall']:.3f} | thr {thr:.3f} ({time.time() - t1:.0f}s)", flush=True)
    df = pd.DataFrame(runs)
    proc = {k: float(df[f"truth_{k}"].mean()) for k in ("pr_auc", "recall", "precision")}
    cov = {}
    for m in ("rows_fixed_threshold", "dest_clusters_fixed_threshold", "rows_retuned_threshold"):
        cov[m] = {}
        for metric, k in (("pr_auc", "ap"), ("recall", "rec"), ("precision", "prec")):
            lo = np.array([r["intervals"][m][k][0] for r in runs])
            hi = np.array([r["intervals"][m][k][1] for r in runs])
            tc = df[f"truth_{metric}"].to_numpy()
            cov[m][metric] = {"conditional_coverage": float(((lo <= tc) & (tc <= hi)).mean()),
                              "procedure_coverage": float(((lo <= proc[metric]) & (proc[metric] <= hi)).mean()),
                              "mean_width": float((hi - lo).mean()),
                              "truth_below_interval": int((tc < lo).sum()),
                              "truth_above_interval": int((tc > hi).sum())}
    out["runs"] = runs
    out["procedure_truth"] = proc
    out["coverage"] = cov
    out["test_minus_truth"] = {k: {"mean": float((df[f"test_{k}"] - df[f"truth_{k}"]).mean()),
                                   "sd": float((df[f"test_{k}"] - df[f"truth_{k}"]).std()),
                                   "sd_of_test_estimate_across_runs": float(df[f"test_{k}"].std()),
                                   "sd_of_truth_across_runs": float(df[f"truth_{k}"].std())}
                               for k in ("pr_auc", "recall", "precision")}
    out["runtime_s"] = round(time.time() - t0, 1)
    print(pd.DataFrame({m: {f"{k}_{kk}": v[kk] for k, v in d.items() for kk in ("conditional_coverage",
                                                                                 "procedure_coverage", "mean_width")}
                        for m, d in cov.items()}).round(3).to_string())
    print(out["test_minus_truth"])
    print("wrote", write("bootstrap_coverage", out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
