"""Where does the run-to-run variance of test PR-AUC, recall and cost come from? (sprint a03-statistics)

Each run re-executes the shipped recipe: tuned hyperparameters from models/tuned_params.json (held fixed; the
12-trial search itself is not repeated), fit on train, cost threshold tuned on that run's validation split
(evaluate.tune_threshold), metrics on that run's test split, and population metrics on the fixed fresh pool
(pool.py), which are free of test noise. Three families, one factor varied at a time around the shipped run
(data seed 42, split seed 42, training seed 42):

- train: training seeds 42 (the champion), 1, 2, 3, 4 on the shipped split; these are the gate simulation's
  seed challengers (gate_sim.py), so no extra fit is needed;
- split: split seeds 1, 2, 3 on the shipped 300k-row file;
- data:  data seeds 2001, 2002, 2003 (fresh files), split seed 42.

In a nested model (data > split > training seed), re-using the label "training seed 42" on a different training set
is a fresh draw of the training-seed effect, so Var(train) = s2_T, Var(split) = s2_S + s2_T and
Var(data) = s2_D + s2_S + s2_T. With 5, 4 and 4 runs these are rough (4, 3 and 3 degrees of freedom); the chi-square
intervals are reported. The machine was shared and heavily loaded (one fit took 134 s instead of 9 s), which is why
this is a one-factor-at-a-time design rather than the full 5 x 5 x 5 one.

    $PY scripts/sprint/a03-statistics/seed_variance.py run --factor split --seeds 1 2 3
    $PY scripts/sprint/a03-statistics/seed_variance.py run --factor data --seeds 2001 2002 2003
    $PY scripts/sprint/a03-statistics/seed_variance.py analyse
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fresh  # noqa: E402
import pool  # noqa: E402

from fraud_detection import config, data, stats  # noqa: E402
from fraud_detection.evaluate import tune_threshold  # noqa: E402
from fraud_detection.features import engineer, to_matrix  # noqa: E402
from fraud_detection.train import build_models, fit  # noqa: E402

OUT = fresh.RESULTS / "seed_variance"
METRICS = ("pr_auc", "recall", "precision", "cost")
TRAIN_FAMILY = ("champion", "seed_1", "seed_2", "seed_3", "seed_4")
CHAMPION_THRESHOLD = 0.6053428547829771


def recipe(seed: int):
    """The shipped booster recipe with a given random_state: build_models' HGB plus the tuned parameters."""
    tuned = json.loads((config.MODELS_DIR / "tuned_params.json").read_text())["hist_gradient_boosting"]
    return build_models(pos_weight=1.0, seed=seed)["hist_gradient_boosting"].set_params(**tuned)


def xy(df: pd.DataFrame, cols: list[str]):
    X, y = to_matrix(engineer(df))
    return X.reindex(columns=cols, fill_value=0).astype(float), y.to_numpy()


def test_metrics(y, p, thr, rng, n_boot=1000) -> dict:
    cb = stats.CellBootstrap(y, [p], [thr])
    point = cb.metrics(*cb.base())[0]
    boot = cb.metrics(*cb.sample(rng, n_boot, stratified=True))[0]  # the split is stratified: 58-59 frauds fixed
    cost_pt = config.COST_FALSE_NEGATIVE * point["fn"][0] + config.COST_FALSE_POSITIVE * point["fp"][0]
    cost_b = config.COST_FALSE_NEGATIVE * boot["fn"] + config.COST_FALSE_POSITIVE * boot["fp"]
    out = {f"test_{k}": float(point[k][0]) for k in ("pr_auc", "recall", "precision")}
    out["test_cost"] = float(cost_pt)
    for k in ("pr_auc", "recall", "precision"):
        out[f"boot_sd_{k}"] = float(np.nanstd(boot[k], ddof=1))
    out["boot_sd_cost"] = float(np.std(cost_b, ddof=1))
    return out


def one_run(df: pd.DataFrame, split_seed: int, train_seed: int, cols, Xp, yp, rng) -> dict:
    tr, va, te = data.split(df, seed=split_seed)
    (X_tr, y_tr), (X_va, y_va), (X_te, y_te) = xy(tr, cols), xy(va, cols), xy(te, cols)
    m = recipe(train_seed)
    val = fit(m, "hist_gradient_boosting", X_tr, y_tr, X_va, y_va)
    thr, val_cost = tune_threshold(y_va, m.predict_proba(X_va)[:, 1])
    rec = {"n_iter": int(m.n_iter_), "val_pr_auc": val["val_pr_auc"], "threshold": thr, "val_cost": val_cost,
           "test_frauds": int(y_te.sum()), "val_frauds": int(y_va.sum())}
    rec.update(test_metrics(y_te, m.predict_proba(X_te)[:, 1], thr, rng))
    rec.update({f"pop_{k}": v for k, v in pool.population(m.predict_proba(Xp)[:, 1], yp, thr).items()})
    return rec


def run(factor: str, seeds):
    OUT.mkdir(parents=True, exist_ok=True)
    cols = joblib.load(config.MODELS_DIR / "best.joblib")["columns"]
    Xp, yp = pool.arrays()
    rng = np.random.default_rng(7)
    t0 = time.time()
    for s in seeds:
        path = OUT / f"{factor}_{s}.json"
        if path.exists():
            continue
        if factor == "split":
            rec = one_run(fresh.processed(config.SEED), s, config.SEED, cols, Xp, yp, rng)
        elif factor == "data":
            rec = one_run(fresh.cached(s), config.SEED, config.SEED, cols, Xp, yp, rng)
        else:
            raise SystemExit(factor)
        rec.update({"factor": factor, "seed": s})
        path.write_text(json.dumps(rec, indent=2))
        print(f"{factor} {s}: test AP {rec['test_pr_auc']:.4f} pop AP {rec['pop_pr_auc']:.4f}, recall "
              f"{rec['test_recall']:.3f} pop {rec['pop_recall']:.3f}, cost {rec['test_cost']:.0f} pop "
              f"{rec['pop_cost']:.1f} ({time.time() - t0:.0f}s)", flush=True)


def train_family() -> list[dict]:
    """Champion and the gate's seed challengers: shipped split, shipped test, population from the pool."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import gate_sim

    te = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    cols = joblib.load(config.MODELS_DIR / "best.joblib")["columns"]
    X_te, y_te = xy(te, cols)
    Xp, yp = pool.arrays()
    rng = np.random.default_rng(8)
    out = []
    for name in TRAIN_FAMILY:
        b = gate_sim.champion() if name == "champion" else joblib.load(gate_sim.MODELS / f"{name}.joblib")
        rec = {"factor": "train", "seed": 42 if name == "champion" else int(name.split("_")[1]),
               "threshold": float(b["threshold"]), "n_iter": int(b["model"].n_iter_)}
        rec.update(test_metrics(y_te, b["model"].predict_proba(X_te)[:, 1], b["threshold"], rng))
        pp = b["model"].predict_proba(Xp)[:, 1]
        rec.update({f"pop_{k}": v for k, v in pool.population(pp, yp, b["threshold"]).items()})
        # separate ranking quality from the validation-chosen threshold: the same model at the champion's threshold,
        # and at its own population cost-optimal threshold
        at_champ = pool.population(pp, yp, CHAMPION_THRESHOLD)
        rec.update({"pop_recall_at_champion_threshold": at_champ["recall"],
                    "pop_cost_at_champion_threshold": at_champ["cost"]})
        pos = yp == 1
        grid = np.unique(pp[pos])  # cost only changes at positive scores (between them FPs only fall)
        neg_sorted = np.sort(pp[~pos])
        tpr = 1 - np.searchsorted(np.sort(pp[pos]), grid, side="left") / pos.sum()
        fpr = 1 - np.searchsorted(neg_sorted, grid, side="left") / len(neg_sorted)
        prev = float(pos.mean())
        costs = 45_000 * (pool.COST_FN * prev * (1 - tpr) + pool.COST_FP * (1 - prev) * fpr)
        i = int(np.argmin(costs))
        rec.update({"pop_optimal_threshold": float(grid[i]), "pop_optimal_cost": float(costs[i])})
        out.append(rec)
    return out


def sd_ci(x) -> dict:
    x = np.asarray(x, dtype=float)
    k = len(x) - 1
    s = float(np.std(x, ddof=1))
    return {"sd": s, "n": len(x), "ci95": [s * np.sqrt(k / st.chi2.ppf(0.975, k)),
                                           s * np.sqrt(k / st.chi2.ppf(0.025, k))]}


def analyse():
    fam = {"train": train_family()}
    shipped = [r for r in fam["train"] if r["seed"] == 42][0]
    for factor in ("split", "data"):
        fam[factor] = [shipped] + [json.loads(p.read_text()) for p in sorted(OUT.glob(f"{factor}_*.json"))]
    summary = {"runs": {f: len(v) for f, v in fam.items()}, "metrics": {}}
    for k in METRICS:
        entry = {}
        for f, rows in fam.items():
            entry[f] = {"population": sd_ci([r[f"pop_{k}"] for r in rows]),
                        "observed_test": sd_ci([r[f"test_{k}"] for r in rows]),
                        "mean_bootstrap_sd": float(np.mean([r[f"boot_sd_{k}"] for r in rows])),
                        "population_values": [r[f"pop_{k}"] for r in rows],
                        "test_values": [r[f"test_{k}"] for r in rows]}
        v_t = entry["train"]["population"]["sd"] ** 2
        v_s = entry["split"]["population"]["sd"] ** 2
        v_d = entry["data"]["population"]["sd"] ** 2
        entry["components_population_sd"] = {"train_seed": v_t ** 0.5, "split_seed": max(v_s - v_t, 0) ** 0.5,
                                             "data_seed": max(v_d - v_s, 0) ** 0.5,
                                             "note": "differences of variances with 3-4 df each: very imprecise"}
        summary["metrics"][k] = entry
    summary["thresholds"] = {f: [r["threshold"] for r in rows] for f, rows in fam.items()}
    summary["threshold_diagnostic_train_family"] = [
        {k: r[k] for k in ("seed", "threshold", "pop_recall", "pop_recall_at_champion_threshold", "pop_cost",
                           "pop_cost_at_champion_threshold", "pop_optimal_threshold", "pop_optimal_cost",
                           "test_pr_auc", "pop_pr_auc")} for r in fam["train"]]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--factor", choices=("split", "data"), required=True)
    r.add_argument("--seeds", type=int, nargs="+", required=True)
    sub.add_parser("analyse")
    a = ap.parse_args()
    run(a.factor, a.seeds) if a.cmd == "run" else analyse()
