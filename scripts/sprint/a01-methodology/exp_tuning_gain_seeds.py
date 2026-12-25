"""A01-05a after the independent verification: the tuning gain over several paired model seeds, on two fresh pools.

exp_optimism.py compared one seed of each configuration (default and tuned, both seed 42). The verifier showed that
pair is the largest of six. This script trains train.py's hand-set default and the shipped tuned configuration with
model seeds 0-4 and 42 on the shipped split, and scores every model on:

- pool A: fresh draws 101-103 (the audit's standard pool, 900,000 rows),
- pool B: fresh draws 911-913 (the pool the verifier used, never used by the original audit),

with the paired gain per seed, a t-interval over the six seeds, and a row bootstrap of the six-seed mean gain (rows
resampled, models fixed). For the shipped model (tuned, seed 42) it also gives bootstrap intervals for the fresh cost
per 45,000 rows at its validation threshold and for the fresh-optimal threshold. SYNTHETIC data only.

    $PY scripts/sprint/a01-methodology/exp_tuning_gain_seeds.py
"""

import gc
import sys
import time

import joblib
import numpy as np
from common import APBoot, fresh_draw, hgb, load_splits, matrix, mean_ci, point, write
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.evaluate import tune_threshold
from fraud_detection.train import build_models

POOLS = {"A_101_103": (101, 102, 103), "B_911_913": (911, 912, 913)}
SEEDS = (0, 1, 2, 3, 4, config.SEED)
B_ROWS = 300


def pool(seeds, columns):
    parts = [matrix(fresh_draw(s), columns) for s in seeds]
    X = np.concatenate([x.to_numpy(dtype=np.float32) for x, _ in parts])
    y = np.concatenate([y for _, y in parts])
    del parts
    gc.collect()
    return X, y


def weighted_cost_curve(y, p, w):
    """Cost 10*FN + FP at every distinct score cut-off under row weights; returns (thresholds, cost)."""
    order = np.argsort(-p, kind="mergesort")
    ps, ys, ws = p[order], y[order].astype(float), w[order]
    ends = np.r_[np.nonzero(np.diff(ps))[0], len(ps) - 1]
    tp = np.cumsum(ws * ys)[ends]
    fp = np.cumsum(ws * (1.0 - ys))[ends]
    cost = config.COST_FALSE_NEGATIVE * (tp[-1] - tp) + config.COST_FALSE_POSITIVE * fp
    return ps[ends], cost


def main():
    t0 = time.time()
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    c = b["columns"]
    tr, va, te = load_splits()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = (matrix(d, c) for d in (tr, va, te))
    del tr, va, te

    models = {}
    for cfg in ("default", "tuned"):
        for s in SEEDS:
            m = build_models(pos_weight=1.0, seed=s)["hist_gradient_boosting"] if cfg == "default" else hgb(s)
            m.fit(Xtr, ytr)
            pv, pt = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
            thr, vcost = tune_threshold(yva, pv)
            models[(cfg, s)] = {"model": m, "threshold": thr, "val_cost": vcost,
                                "val_pr_auc": float(average_precision_score(yva, pv)),
                                "test_pr_auc": float(average_precision_score(yte, pt)), "n_iter": int(m.n_iter_)}
            print(cfg, s, {k: v for k, v in models[(cfg, s)].items() if k != "model"}, flush=True)

    out = {"design": "shipped split; default (train.py) vs tuned (models/tuned_params.json) HistGradientBoosting, "
                     "model seeds 0-4 and 42, paired by seed; scored on two fresh pools",
           "seeds": list(SEEDS), "pools": {k: list(v) for k, v in POOLS.items()}, "per_seed": [], "pool": {}}
    per_seed = {s: {"seed": s} for s in SEEDS}
    for s in SEEDS:
        for cfg in ("default", "tuned"):
            r = models[(cfg, s)]
            per_seed[s].update({f"{cfg}_{k}": r[k] for k in ("val_pr_auc", "test_pr_auc", "n_iter", "threshold")})
    for name, seeds in POOLS.items():
        Xf, yf = pool(seeds, c)
        pf = {k: v["model"].predict_proba(Xf)[:, 1] for k, v in models.items()}
        del Xf
        gc.collect()
        for s in SEEDS:
            for cfg in ("default", "tuned"):
                per_seed[s][f"{cfg}_{name}_pr_auc"] = float(average_precision_score(yf, pf[(cfg, s)]))
            per_seed[s][f"gain_{name}"] = per_seed[s][f"tuned_{name}_pr_auc"] - per_seed[s][f"default_{name}_pr_auc"]
        gains = [per_seed[s][f"gain_{name}"] for s in SEEDS]
        # row bootstrap of the six-seed mean gain (models fixed, fresh rows resampled)
        boots = {k: APBoot(yf, v) for k, v in pf.items()}
        rng = np.random.default_rng(0)
        draws = []
        for _ in range(B_ROWS):
            w = np.bincount(rng.integers(0, len(yf), len(yf)), minlength=len(yf)).astype(float)
            draws.append(np.mean([boots[("tuned", s)].ap(boots[("tuned", s)].weights(w))
                                  - boots[("default", s)].ap(boots[("default", s)].weights(w)) for s in SEEDS]))
        del boots
        tuned_fresh = {s: per_seed[s][f"tuned_{name}_pr_auc"] for s in SEEDS}
        rank42 = 1 + sum(v > tuned_fresh[config.SEED] for v in tuned_fresh.values())
        # the shipped model (tuned, seed 42): fresh cost at its validation threshold, fresh-optimal threshold
        p42, thr42 = pf[("tuned", config.SEED)], models[("tuned", config.SEED)]["threshold"]
        pt42 = point(yf, p42, thr42)
        scale = 45_000 / len(yf)
        thr_opt, cost_opt = tune_threshold(yf, p42)
        rng = np.random.default_rng(1)
        cost_d, thr_d, opt_cost_d = [], [], []
        flag = p42 >= thr42
        for _ in range(B_ROWS):
            w = np.bincount(rng.integers(0, len(yf), len(yf)), minlength=len(yf)).astype(float)
            cost_d.append((10 * (w * yf * ~flag).sum() + (w * (1 - yf) * flag).sum()) * scale)
            th, cost = weighted_cost_curve(yf, p42, w)
            i = int(np.argmin(cost))
            thr_d.append(float(th[i])); opt_cost_d.append(float(cost[i]) * scale)
        ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
        out["pool"][name] = {
            "rows": int(len(yf)), "frauds": int(yf.sum()),
            "gain_over_seeds": mean_ci(gains), "gain_positive_seeds": int(sum(g > 0 for g in gains)),
            "gain_row_bootstrap_of_mean_ci95": ci(draws),
            "default_mean": float(np.mean([per_seed[s][f"default_{name}_pr_auc"] for s in SEEDS])),
            "tuned_mean": float(np.mean(list(tuned_fresh.values()))),
            "seed42_pair_gain": per_seed[config.SEED][f"gain_{name}"],
            "seed42_pair_rank_among_six_gains": 1 + sum(g > per_seed[config.SEED][f"gain_{name}"] for g in gains),
            "shipped_model_rank_among_six_tuned_seeds": int(rank42),
            "shipped_model": {"threshold": thr42, "recall": pt42["recall"], "precision": pt42["precision"],
                              "cost_per_45k": pt42["cost"] * scale, "cost_per_45k_ci95": ci(cost_d),
                              "fresh_optimal_threshold": thr_opt, "fresh_optimal_threshold_ci95": ci(thr_d),
                              "fresh_optimal_cost_per_45k": cost_opt * scale,
                              "fresh_optimal_cost_per_45k_ci95": ci(opt_cost_d)},
        }
        print(name, out["pool"][name], flush=True)
        del pf, yf
        gc.collect()
    out["per_seed"] = [per_seed[s] for s in SEEDS]
    tg = [per_seed[s]["tuned_test_pr_auc"] - per_seed[s]["default_test_pr_auc"] for s in SEEDS]
    vg = [per_seed[s]["tuned_val_pr_auc"] - per_seed[s]["default_val_pr_auc"] for s in SEEDS]
    out["test_gain_over_seeds"] = mean_ci(tg)
    out["val_gain_over_seeds"] = mean_ci(vg)
    out["runtime_s"] = round(time.time() - t0, 1)
    print("wrote", write("tuning_gain_seeds", out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
