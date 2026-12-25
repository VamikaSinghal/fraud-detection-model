"""Elliptic (REAL, anonymized Bitcoin transactions): loader check against the published baseline, random-split
optimism on real data, the time-step-43 dark-market shutdown, and the time step as a feature.

E1  Replication of Weber et al. (2019), the dataset paper: scikit-learn random forest (50 trees, max_features 50),
    train on labelled transactions of time steps 1-34, test on 35-49, default 0.5 decision. Published illicit
    precision / recall / F1: all features 0.956 / 0.670 / 0.788, local features 0.803 / 0.611 / 0.694. Their
    "local features" include the time step; we also run every variant without it.
E2  The benchmark's protocol: the HistGradientBoosting configuration of benchmarks/configs/benchmark.toml, cost-optimal
    threshold on validation, isotonic calibrator on a separate calibration partition. Temporal split: train steps
    1-30, validation 31-32, calibration 33-34, test 35-49 (the published test window). Random split: stratified
    60/10/10/20, one partition (seed 0); the seeds vary only the model, so partition-to-partition variance is in no
    interval. Paired comparison on identical rows: the random split's test rows that fall in steps 35-49, scored by
    the random-split model and by the temporal model.
E3  Shift: per-step recall, precision and calibration in the test window; steps 35-42 against 43-49.
E4  The time step added as a feature to the temporal HGB model, paired on the same test rows.

All intervals are 95% percentile bootstraps over test rows (paired: one resample applied to every model compared,
seed-averaged). Nothing is chosen on test: thresholds come from validation, calibrators from calibration.

    $PY scripts/sprint/a16-datasets/elliptic_experiments.py [--seeds 0 1 2] [--boot 1000]
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, brier_score_loss

from fraud_detection import config
from fraud_detection.benchmark import loaders, runner, splits

OUT = config.ROOT / "experiments" / "results" / "a16-datasets"
STEP = loaders.ELLIPTIC_STEP
PUBLISHED = {"AF": {"precision": 0.956, "recall": 0.670, "f1": 0.788},
             "LF": {"precision": 0.803, "recall": 0.611, "f1": 0.694}}


def prf(y, pred) -> dict:
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-12), "accuracy": float((pred == y).mean())}


def f1(y, pred) -> float:
    return prf(y, pred)["f1"]


def boot(y, fn, preds_a, preds_b=None, n_boot=1000, seed=0, strata=None) -> list[float]:
    """Percentile 95% interval of the seed-averaged fn(y, a) (or fn(y, a) - fn(y, b), paired) over row resamples.
    `strata`: resample within each stratum (keeps block sizes fixed)."""
    rng = np.random.default_rng(seed)
    groups = [np.arange(len(y))] if strata is None else [np.flatnonzero(strata == s) for s in np.unique(strata)]
    vals = []
    for _ in range(n_boot):
        i = np.concatenate([rng.choice(g, len(g)) for g in groups])
        if not 0 < y[i].sum() < len(i):
            continue
        a = np.mean([fn(y[i], p[i]) for p in preds_a])
        vals.append(a - np.mean([fn(y[i], p[i]) for p in preds_b]) if preds_b is not None else a)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def e1_replication(X, ts, y, seeds, n_boot) -> dict:
    tr, te = ts <= 34, ts >= 35
    local = [c for c in X.columns if c.startswith("raw__local_")]
    variants = {"AF with time step": ["ts", *X.columns], "LF with time step": ["ts", *local],
                "AF": list(X.columns), "LF": local}
    M = X.assign(ts=ts.astype(float))
    out, preds = {}, {}
    for name, cols in variants.items():
        rows, preds[name] = [], []
        for seed in seeds:
            rf = RandomForestClassifier(n_estimators=50, max_features=50, random_state=seed, n_jobs=2)
            rf.fit(M.loc[tr, cols].to_numpy(), y[tr])
            pred = rf.predict(M.loc[te, cols].to_numpy()).astype(bool)
            preds[name].append(pred)
            rows.append(prf(y[te], pred))
        out[name] = {"n_features": len(cols), "per_seed": rows,
                     "mean": {k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
                     "sd": {k: float(np.std([r[k] for r in rows], ddof=1)) for k in rows[0]},
                     "f1_ci95_seed_avg": boot(y[te], f1, preds[name], n_boot=n_boot)}
    yt = y[te]
    out["paired"] = {
        "AF - LF (with time step), F1": boot(yt, f1, preds["AF with time step"], preds["LF with time step"],
                                              n_boot=n_boot),
        "AF with - without time step, F1": boot(yt, f1, preds["AF with time step"], preds["AF"], n_boot=n_boot),
        "LF with - without time step, F1": boot(yt, f1, preds["LF with time step"], preds["LF"], n_boot=n_boot)}
    out["published"] = PUBLISHED
    out["train_rows"], out["train_illicit"] = int(tr.sum()), int(y[tr].sum())
    out["test_rows"], out["test_illicit"] = int(te.sum()), int(y[te].sum())
    return out


def fit_hgb(cfg, seed, M, y, P) -> dict:
    return runner.fit_and_score(runner.make_model(cfg, seed), M[P["train"]], y[P["train"]], M[P["val"]],
                                y[P["val"]], M[P["cal"]], y[P["cal"]], M[P["test"]], y[P["test"]], cfg["cost"])


def summary(rows: list[dict]) -> dict:
    keys = ("pr_auc", "roc_auc", "precision", "recall", "f1", "threshold", "brier_raw", "brier_cal", "logloss_raw",
            "logloss_cal", "fp_per_1000")
    return {"mean": {k: float(np.mean([r[k] for r in rows])) for k in keys},
            "sd": {k: float(np.std([r[k] for r in rows], ddof=1)) for k in keys}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args(argv)
    t0 = time.time()
    df = loaders.load("elliptic")
    load_s = time.time() - t0
    y = df["label"].to_numpy()
    ts = df["meta__time_step"].to_numpy()
    X = df[[c for c in df.columns if c.startswith("raw__")]].astype(float)
    res = {"data": {"dataset": "elliptic (REAL, anonymized)", "rows_labelled": int(len(df)), "illicit": int(y.sum()),
                    "features": int(X.shape[1]), "load_seconds": round(load_s, 1)},
           "seeds": a.seeds, "bootstrap": a.boot}
    print(f"loaded {len(df)} labelled rows ({int(y.sum())} illicit) in {load_s:.0f}s", flush=True)

    res["E1_replication"] = e1_replication(X, ts, y, a.seeds, a.boot)
    print("E1", {k: v["mean"] for k, v in res["E1_replication"].items() if isinstance(v, dict) and "mean" in v},
          flush=True)

    cfg = runner.load_config(config.ROOT / "benchmarks" / "configs" / "benchmark.toml")
    temporal = splits.SplitSpec("temporal", "temporal", time_boundaries=(30 * STEP, 32 * STEP, 34 * STEP))
    random_ = splits.SplitSpec("random", "random", seed=0)
    parts = {s.name: splits.make_split(df, s) for s in (temporal, random_)}
    for p in parts.values():
        splits.assert_disjoint(p)
    res["splits"] = {n: splits.describe(df, p) for n, p in parts.items()}
    res["splits"]["temporal_steps"] = {k: [int(ts[v].min()), int(ts[v].max())] for k, v in parts["temporal"].items()}
    local = [c for c in X.columns if c.startswith("raw__local_")]
    fsets = {"all": X.to_numpy(), "local": X[local].to_numpy(),
             "all + time step": np.column_stack([X.to_numpy(), ts.astype(float)])}
    runs = {}
    for split_name, P in parts.items():
        for fs, M in fsets.items():
            if split_name == "random" and fs == "all + time step":
                continue
            runs[(split_name, fs)] = [fit_hgb(cfg, seed, M, y, P) for seed in a.seeds]
            r0 = runs[(split_name, fs)][0]
            print(f"E2 {split_name:8s} {fs:16s} PR-AUC {np.mean([r['pr_auc'] for r in runs[(split_name, fs)]]):.4f}"
                  f" recall {np.mean([r['recall'] for r in runs[(split_name, fs)]]):.3f} (thr {r0['threshold']:.3f})",
                  flush=True)
    e2 = {}
    for (split_name, fs), rr in runs.items():
        te = parts[split_name]["test"]
        e2[f"{split_name} / {fs}"] = {**summary(rr), "test_rows": int(len(te)), "test_illicit": int(y[te].sum()),
                                     "pr_auc_ci95_seed_avg": boot(y[te], average_precision_score,
                                                                  [r["_p"] for r in rr], n_boot=a.boot)}
    # paired: identical rows (random test rows in steps 35-49), random-split model vs temporal model
    te_r, te_t = parts["random"]["test"], parts["temporal"]["test"]
    common = te_r[ts[te_r] >= 35]
    pos_t = {int(r): k for k, r in enumerate(te_t)}
    idx_t = np.array([pos_t[int(r)] for r in common])
    in_r = np.flatnonzero(ts[te_r] >= 35)
    yc = y[common]
    pr_rand = [r["_p"][in_r] for r in runs[("random", "all")]]
    pr_temp = [r["_p"][idx_t] for r in runs[("temporal", "all")]]
    e2["paired_random_vs_temporal_same_rows"] = {
        "rows": int(len(common)), "illicit": int(yc.sum()),
        "pr_auc_random_model": float(np.mean([average_precision_score(yc, p) for p in pr_rand])),
        "pr_auc_temporal_model": float(np.mean([average_precision_score(yc, p) for p in pr_temp])),
        "difference_ci95": boot(yc, average_precision_score, pr_rand, pr_temp, n_boot=a.boot)}
    yt = y[te_t]
    e2["paired_all_minus_local_temporal_pr_auc_ci95"] = boot(
        yt, average_precision_score, [r["_p"] for r in runs[("temporal", "all")]],
        [r["_p"] for r in runs[("temporal", "local")]], n_boot=a.boot)
    e2["paired_with_minus_without_time_step_temporal_pr_auc_ci95"] = boot(
        yt, average_precision_score, [r["_p"] for r in runs[("temporal", "all + time step")]],
        [r["_p"] for r in runs[("temporal", "all")]], n_boot=a.boot)
    tr_t = parts["temporal"]["train"]
    e2["calibration_brier_cal_minus_raw_temporal_ci95"] = boot(
        yt, brier_score_loss, [r["_calibrator"].predict(r["_p"]) for r in runs[("temporal", "all")]],
        [r["_p"] for r in runs[("temporal", "all")]], n_boot=a.boot)
    res["E2_benchmark_protocol"] = e2
    res["E2_benchmark_protocol"]["train_prevalence_temporal"] = float(y[tr_t].mean())

    # E3: per step in the test window, and before / after the time-step-43 shutdown
    tt = ts[te_t]
    rr = runs[("temporal", "all")]
    preds = [r["_p"] >= r["_threshold"] for r in rr]
    cals = [r["_calibrator"].predict(r["_p"]) for r in rr]
    rows = []
    for s in range(35, 50):
        m = tt == s
        ys = yt[m]
        row = {"time_step": s, "rows": int(m.sum()), "illicit": int(ys.sum()), "prevalence": float(ys.mean())}
        for k, v in prf(ys, preds[0][m]).items():
            row[f"{k}_seed0"] = v
        row["recall_mean"] = float(np.mean([prf(ys, p[m])["recall"] for p in preds]))
        row["precision_mean"] = float(np.mean([prf(ys, p[m])["precision"] for p in preds]))
        row["flagged_mean"] = float(np.mean([p[m].sum() for p in preds]))
        row["pr_auc_mean"] = (float(np.mean([average_precision_score(ys, r["_p"][m]) for r in rr]))
                              if 0 < ys.sum() < len(ys) else float("nan"))
        row["expected_illicit_calibrated"] = float(np.mean([c[m].sum() for c in cals]))
        rows.append(row)
    per_step = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    per_step.to_csv(OUT / "elliptic_per_step.csv", index=False)
    block = np.where(tt >= 43, 1, 0)
    pre, post = block == 0, block == 1

    def recall(yv, pv):
        return prf(yv, pv)["recall"]

    def blockdiff(fn, scores):
        """fn(post) - fn(pre), seed-averaged, with a bootstrap that resamples rows within each block."""
        point = float(np.mean([fn(yt[post], s[post]) - fn(yt[pre], s[pre]) for s in scores]))
        rng = np.random.default_rng(0)
        ip, iq = np.flatnonzero(pre), np.flatnonzero(post)
        vals = []
        for _ in range(a.boot):
            bp, bq = rng.choice(ip, len(ip)), rng.choice(iq, len(iq))
            if yt[bp].sum() and yt[bq].sum():
                vals.append(np.mean([fn(yt[bq], s[bq]) - fn(yt[bp], s[bp]) for s in scores]))
        return {"post_minus_pre": point, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}

    res["E3_shift"] = {
        "pre": {"steps": "35-42", "rows": int(pre.sum()), "illicit": int(yt[pre].sum()),
                "recall_mean": float(np.mean([recall(yt[pre], p[pre]) for p in preds])),
                "pr_auc_mean": float(np.mean([average_precision_score(yt[pre], r["_p"][pre]) for r in rr])),
                "expected_illicit_calibrated": float(np.mean([c[pre].sum() for c in cals]))},
        "post": {"steps": "43-49", "rows": int(post.sum()), "illicit": int(yt[post].sum()),
                 "recall_mean": float(np.mean([recall(yt[post], p[post]) for p in preds])),
                 "pr_auc_mean": float(np.mean([average_precision_score(yt[post], r["_p"][post]) for r in rr])),
                 "expected_illicit_calibrated": float(np.mean([c[post].sum() for c in cals]))},
        "recall": blockdiff(recall, preds),
        "pr_auc": blockdiff(average_precision_score, [r["_p"] for r in rr]),
        "brier_cal": blockdiff(brier_score_loss, cals),
    }
    res["runtime_s"] = round(time.time() - t0, 1)
    (OUT / "elliptic_results.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    print(json.dumps({k: res["E3_shift"][k] for k in ("pre", "post", "recall", "pr_auc")}, indent=1), flush=True)
    print(f"wrote {OUT / 'elliptic_results.json'} in {res['runtime_s']}s")


if __name__ == "__main__":
    main()
