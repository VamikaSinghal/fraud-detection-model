"""E7: do the conclusions hold for other fits of the model, and is cross-fitted calibration a better use of labels?

E1-E6 use the one shipped model. Here the whole recipe is repeated on R fresh files: split 70/15/15 as `fraud-data`
does, train the shipped hyperparameters on the training split (class_weight="balanced", a new random_state), and
calibrate. Evaluation is on 10 further fresh files scored by that replicate's model.

Per replicate:
  val-only     calibrators fitted on the replicate's validation split (about 59 frauds): the repository's recipe;
  oof          calibrators fitted on 5-fold out-of-fold scores of the training split (about 273 frauds; each fold
               model has the same hyperparameters and its own early stopping);
  oof+val      both together (about 332 frauds);
  prior        the label-free correction from the training class counts;
  unweighted   the same hyperparameters with class_weight=None, raw probabilities (no calibrator).

Reported: Brier, log loss, expected / observed frauds, cost of 'p >= 1/11' per 45,000 rows and regret against the
best threshold of that model's ranking, for isotonic, Platt and beta; means over replicates with the range, and
paired differences (oof+val minus val-only) per replicate.

Run from the worktree root (about 8 minutes; one model fit at a time):
    $PY scripts/sprint/a19-calibration/e7_retrained.py [--replicates 4]
Writes experiments/results/a19-calibration/e7_retrained.json.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

from fraud_detection import config, data  # noqa: E402
from fraud_detection.features import matrix  # noqa: E402

TRAIN_SEEDS = (4001, 4002, 4003, 4004, 4005, 4006)
EVAL = lib.EVAL_SEEDS[:10]
METHODS = ("isotonic", "platt", "beta")
KEYS = ("brier", "logloss", "expected_over_observed", "cost_per_45k", "mean_p_fraud", "share_frauds_p0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replicates", type=int, default=4)
    a = ap.parse_args()
    t0 = time.time()
    b = lib.bundle()
    reps = []
    for r, seed in enumerate(TRAIN_SEEDS[:a.replicates]):
        df = lib.processed(seed)
        train, val, _ = data.split(df, seed=seed)
        X_tr, y_tr = matrix(b, train), train[config.TARGET].to_numpy().astype(int)
        X_va, y_va = matrix(b, val), val[config.TARGET].to_numpy().astype(int)
        model = clone(b["model"]).set_params(random_state=seed).fit(X_tr, y_tr)
        unweighted = clone(b["model"]).set_params(random_state=seed, class_weight=None).fit(X_tr, y_tr)
        oof = np.zeros(len(y_tr))
        for k, (i_fit, i_out) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X_tr, y_tr)):
            fold = clone(b["model"]).set_params(random_state=seed + 100 * (k + 1)).fit(X_tr.iloc[i_fit], y_tr[i_fit])
            oof[i_out] = fold.predict_proba(X_tr.iloc[i_out])[:, 1]
        s_va = model.predict_proba(X_va)[:, 1]
        tc = (int((y_tr == 0).sum()), int((y_tr == 1).sum()))
        print(f"replicate {r} (file {seed}): trained, n_iter {model.n_iter_} / unweighted {unweighted.n_iter_}, "
              f"val PR-AUC {average_precision_score(y_va, s_va):.3f}, oof PR-AUC "
              f"{average_precision_score(y_tr, oof):.3f}, {time.time() - t0:.0f}s", flush=True)
        del X_tr, df, train

        ev = lib.Population.build(EVAL, b, model=model, keep_frauds=False)
        es, ey, ew = lib.compress(ev.s, ev.y)
        oracle, _ = lib.oracle_cost(ev.s, ev.y)
        ev_u = lib.Population.build(EVAL, b, model=unweighted, keep_frauds=False)
        us, uy, uw = lib.compress(ev_u.s, ev_u.y, cut=1e-6)
        oracle_u, _ = lib.oracle_cost(ev_u.s, ev_u.y)
        out = {"file": seed, "n_iter": int(model.n_iter_), "n_iter_unweighted": int(unweighted.n_iter_),
               "val_frauds": int(y_va.sum()), "train_frauds": tc[1], "oracle_cost_per_45k": oracle,
               "pr_auc_population": float(average_precision_score(ev.y, ev.s)),
               "pr_auc_population_unweighted": float(average_precision_score(ev_u.y, ev_u.s)),
               "oracle_cost_per_45k_unweighted": oracle_u, "fits": {}}
        del ev, ev_u
        sources = {"val": (s_va, y_va), "oof": (oof, y_tr), "oof+val": (np.r_[oof, s_va], np.r_[y_tr, y_va])}
        for src, (s_c, y_c) in sources.items():
            for m in METHODS:
                met = lib.weighted_metrics(lib.fit(m, s_c, y_c, tc).predict(es), ey, ew)
                out["fits"][f"{src}.{m}"] = {**{q: met[q] for q in KEYS},
                                             "regret_per_45k": met["cost_per_45k"] - oracle}
        for m in ("raw", "prior"):
            met = lib.weighted_metrics(lib.fit(m, s_va, y_va, tc).predict(es), ey, ew)
            out["fits"][m] = {**{q: met[q] for q in KEYS}, "regret_per_45k": met["cost_per_45k"] - oracle}
        met = lib.weighted_metrics(us, uy, uw)
        out["fits"]["unweighted.raw"] = {**{q: met[q] for q in KEYS}, "regret_per_45k": met["cost_per_45k"] - oracle_u}
        s_va_u = unweighted.predict_proba(X_va)[:, 1]
        for m in ("isotonic", "platt"):
            met = lib.weighted_metrics(lib.fit(m, s_va_u, y_va, tc).predict(us), uy, uw)
            out["fits"][f"unweighted.val.{m}"] = {**{q: met[q] for q in KEYS},
                                                  "regret_per_45k": met["cost_per_45k"] - oracle_u}
        reps.append(out)
        for name, v in out["fits"].items():
            print(f"   {name:24s} brier {v['brier']:.6f} logloss {v['logloss']:.5f} E/O "
                  f"{v['expected_over_observed']:.3f} cost {v['cost_per_45k']:.1f} regret {v['regret_per_45k']:.1f}",
                  flush=True)

    names = list(reps[0]["fits"])
    summary = {n: {q: {"mean": float(np.mean([r["fits"][n][q] for r in reps])),
                       "min": float(np.min([r["fits"][n][q] for r in reps])),
                       "max": float(np.max([r["fits"][n][q] for r in reps]))}
                   for q in (*KEYS, "regret_per_45k")} for n in names}
    paired = {}
    for m in METHODS:
        for src in ("oof", "oof+val"):
            paired[f"{src}.{m}_minus_val.{m}"] = {
                q: [float(r["fits"][f"{src}.{m}"][q] - r["fits"][f"val.{m}"][q]) for r in reps]
                for q in ("brier", "logloss", "cost_per_45k")}
    paired["val.isotonic_minus_val.platt"] = {q: [float(r["fits"]["val.isotonic"][q] - r["fits"]["val.platt"][q])
                                                 for r in reps] for q in ("brier", "logloss", "cost_per_45k")}
    paired["oof+val.isotonic_minus_val.platt"] = {
        q: [float(r["fits"]["oof+val.isotonic"][q] - r["fits"]["val.platt"][q]) for r in reps]
        for q in ("brier", "logloss", "cost_per_45k")}
    res = {"config": {"train_files": list(TRAIN_SEEDS[:a.replicates]), "eval_seeds": list(EVAL),
                      "model_params": {k: v for k, v in b["model"].get_params().items()
                                       if k in ("learning_rate", "max_iter", "max_leaf_nodes", "l2_regularization",
                                                "min_samples_leaf", "class_weight", "early_stopping")}},
           "replicates": reps, "summary": summary, "paired_per_replicate": paired, "runtime_s": time.time() - t0}
    print("\nmeans over replicates:")
    for n, v in summary.items():
        print(f"  {n:24s} brier {v['brier']['mean']:.6f} logloss {v['logloss']['mean']:.5f} E/O "
              f"{v['expected_over_observed']['mean']:.3f} [{v['expected_over_observed']['min']:.3f}, "
              f"{v['expected_over_observed']['max']:.3f}] cost {v['cost_per_45k']['mean']:.1f} regret "
              f"{v['regret_per_45k']['mean']:.1f}")
    for n, v in paired.items():
        print(f"  {n}: brier {np.round(np.array(v['brier']) * 1e6, 1)} e-6, cost {np.round(v['cost_per_45k'], 1)}")
    print("wrote", lib.write_json("e7_retrained.json", res), f"{res['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
