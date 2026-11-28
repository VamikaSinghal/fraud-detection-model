"""Elliptic intervals that respect time-step dependence, and step-level sign counts.

The row bootstrap in elliptic_experiments.py treats transactions as independent. Inside one Elliptic time step they
are not: each step is one connected component, and many transactions share an entity and so a label. This script
refits the same models (same seeds, deterministic, checked against elliptic_results.json) and reports:

- a block bootstrap over the 15 test time steps (a step's rows stay together), for the temporal model's PR-AUC,
  random-split minus temporal model on identical rows, and all features minus local features;
- for the shift, a block bootstrap that resamples steps within 35-42 and within 43-49;
- per step: the random-split model against the temporal model on the same rows, and recall at the validation
  threshold, so the direction can be read without any resampling model.

    $PY scripts/sprint/a16-datasets/elliptic_step_robustness.py [--boot 2000]
"""

import argparse
import json

import numpy as np
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.benchmark import loaders, runner, splits

OUT = config.ROOT / "experiments" / "results" / "a16-datasets"
STEP = loaders.ELLIPTIC_STEP


def fit(cfg, seed, M, y, P):
    return runner.fit_and_score(runner.make_model(cfg, seed), M[P["train"]], y[P["train"]], M[P["val"]],
                                y[P["val"]], M[P["cal"]], y[P["cal"]], M[P["test"]], y[P["test"]], cfg["cost"])


def block_ci(y, blocks, fn, a, b=None, n_boot=2000, seed=0, within=None):
    """95% percentile interval of seed-averaged fn(a) [- fn(b)] when whole blocks are resampled with replacement.
    `within`: an array giving each row's period; blocks are then resampled inside each period separately, and fn is
    applied per period and differenced (period 1 minus period 0)."""
    rng = np.random.default_rng(seed)
    ids = {u: np.flatnonzero(blocks == u) for u in np.unique(blocks)}
    vals = []
    for _ in range(n_boot):
        if within is None:
            pick = rng.choice(list(ids), len(ids))
            i = np.concatenate([ids[u] for u in pick])
            if not 0 < y[i].sum() < len(i):
                continue
            va = np.mean([fn(y[i], s[i]) for s in a])
            vals.append(va - np.mean([fn(y[i], s[i]) for s in b]) if b is not None else va)
        else:
            parts = []
            for period in (0, 1):
                us = [u for u in ids if within[ids[u][0]] == period]
                i = np.concatenate([ids[u] for u in rng.choice(us, len(us))])
                parts.append(i)
            if any(y[i].sum() == 0 for i in parts):
                continue
            vals.append(np.mean([fn(y[parts[1]], s[parts[1]]) - fn(y[parts[0]], s[parts[0]]) for s in a]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], len(vals)


def recall(y, pred):
    return float((pred & (y == 1)).sum() / max((y == 1).sum(), 1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    seeds = [0, 1, 2]
    df = loaders.load("elliptic")
    y, ts = df["label"].to_numpy(), df["meta__time_step"].to_numpy()
    X = df[[c for c in df.columns if c.startswith("raw__")]].astype(float)
    local = [c for c in X.columns if c.startswith("raw__local_")]
    cfg = runner.load_config(config.ROOT / "benchmarks" / "configs" / "benchmark.toml")
    P_t = splits.make_split(df, splits.SplitSpec("temporal", "temporal", time_boundaries=(30 * STEP, 32 * STEP,
                                                                                           34 * STEP)))
    P_r = splits.make_split(df, splits.SplitSpec("random", "random", seed=0))
    runs = {"temporal all": [fit(cfg, s, X.to_numpy(), y, P_t) for s in seeds],
            "temporal local": [fit(cfg, s, X[local].to_numpy(), y, P_t) for s in seeds],
            "random all": [fit(cfg, s, X.to_numpy(), y, P_r) for s in seeds]}
    ref = json.loads((OUT / "elliptic_results.json").read_text())["E2_benchmark_protocol"]
    for k, key in (("temporal all", "temporal / all"), ("temporal local", "temporal / local"),
                   ("random all", "random / all")):
        got = float(np.mean([r["pr_auc"] for r in runs[k]]))
        assert abs(got - ref[key]["mean"]["pr_auc"]) < 1e-12, (k, got, ref[key]["mean"]["pr_auc"])
    te_t, te_r = P_t["test"], P_r["test"]
    yt, st = y[te_t], ts[te_t]
    out = {"note": "block = one time step; models refit with the same seeds, PR-AUC equal to elliptic_results.json"}
    out["temporal_all_pr_auc_step_block_ci95"], _ = block_ci(yt, st, average_precision_score,
                                                             [r["_p"] for r in runs["temporal all"]], n_boot=a.boot)
    out["all_minus_local_pr_auc_step_block_ci95"], _ = block_ci(
        yt, st, average_precision_score, [r["_p"] for r in runs["temporal all"]],
        [r["_p"] for r in runs["temporal local"]], n_boot=a.boot)
    # random-split model against the temporal model on identical rows: random test rows in steps 35-49
    in_r = np.flatnonzero(ts[te_r] >= 35)
    common = te_r[in_r]
    pos_t = {int(r): k for k, r in enumerate(te_t)}
    idx_t = np.array([pos_t[int(r)] for r in common])
    yc, sc = y[common], ts[common]
    pr = [r["_p"][in_r] for r in runs["random all"]]
    pt = [r["_p"][idx_t] for r in runs["temporal all"]]
    out["random_minus_temporal_same_rows_step_block_ci95"], _ = block_ci(yc, sc, average_precision_score, pr, pt,
                                                                         n_boot=a.boot)
    per_step = []
    for s in range(35, 50):
        m = sc == s
        if 0 < yc[m].sum() < m.sum():
            per_step.append({"time_step": s, "rows": int(m.sum()), "illicit": int(yc[m].sum()),
                             "pr_auc_random_model": float(np.mean([average_precision_score(yc[m], p[m]) for p in pr])),
                             "pr_auc_temporal_model": float(np.mean([average_precision_score(yc[m], p[m])
                                                                     for p in pt]))})
    out["same_rows_per_step"] = per_step
    out["steps_where_random_model_beats_temporal"] = int(sum(r["pr_auc_random_model"] > r["pr_auc_temporal_model"]
                                                             for r in per_step))
    out["steps_compared"] = len(per_step)
    # shift: recall at the validation threshold, steps resampled within 35-42 and within 43-49
    preds = [r["_p"] >= r["_threshold"] for r in runs["temporal all"]]
    period = (st >= 43).astype(int)
    out["recall_post_minus_pre_step_block_ci95"], _ = block_ci(yt, st, recall, preds, n_boot=a.boot, within=period)
    out["pr_auc_post_minus_pre_step_block_ci95"], _ = block_ci(yt, st, average_precision_score,
                                                               [r["_p"] for r in runs["temporal all"]],
                                                               n_boot=a.boot, within=period)
    out["recall_per_step"] = {int(s): float(np.mean([recall(yt[st == s], p[st == s]) for p in preds]))
                              for s in range(35, 50)}
    out["pre_steps_with_recall_at_least_0.6"] = int(sum(out["recall_per_step"][s] >= 0.6 for s in range(35, 43)))
    out["post_steps_with_recall_at_most_0.15"] = int(sum(out["recall_per_step"][s] <= 0.15 for s in range(43, 50)))
    (OUT / "elliptic_step_robustness.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("same_rows_per_step", "recall_per_step")}, indent=1))


if __name__ == "__main__":
    main()
