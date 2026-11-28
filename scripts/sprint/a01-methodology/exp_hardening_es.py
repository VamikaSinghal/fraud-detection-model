"""Near-duplicate leakage into early stopping: is the "cost of hardening" an artifact?

`adversarial.harden` (adversarial.py:104-119) appends five attacked copies of every training fraud to the training
split and refits the shipped HistGradientBoosting, whose early stopping (train.py:55-57) holds out a random 10% of
the rows it is given. That hold-out is therefore full of attacked copies whose originals and sibling copies are in
the part being fitted: near duplicates. The shipped hardened model ran to max_iter (1,000 iterations; the clean
model stopped at 161), and its lower clean PR-AUC (0.8345 vs 0.8887) is what the release gate holds it for.

Variants, same augmented rows, same tuned hyperparameters, threshold tuned on the clean validation split:
- shipped:  as adversarial.harden does it (random 10% internal hold-out);
- grouped:  internal hold-out of 10% of *groups*, a group being one training fraud with all its attacked copies
            (legitimate rows are their own groups), passed to HistGradientBoosting via X_val / y_val;
- fixed:    no early stopping, as many iterations as the clean shipped model used (161).
Seeds 42 (the shipped run), 0, 1 for the attack sampler and the model. Scored on the clean test split, on the five
attacks against the test frauds, and on three fresh draws (900,000 rows, about 1,170 frauds) clean and attacked.
SYNTHETIC data only.

    $PY scripts/sprint/a01-methodology/exp_hardening_es.py
"""

import sys
import time

import joblib
import numpy as np
import pandas as pd
from common import fresh_draw, load_splits, matrix, point, write
from sklearn.base import clone
from sklearn.metrics import average_precision_score

from fraud_detection import config
from fraud_detection.adversarial import ATTACKS, recall_under_attack
from fraud_detection.evaluate import tune_threshold

SEEDS = (42, 0, 1)


def augmented(train: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """adversarial.harden's training rows, in its order, plus a group id per row (the original fraud's index)."""
    rng = np.random.default_rng(seed)
    frauds = train[train[config.TARGET] == 1]
    parts, groups = [train], [np.where(train[config.TARGET].to_numpy() == 1, train.index.to_numpy(), -1 - np.arange(
        len(train)))]
    for fn in ATTACKS.values():
        a = fn(frauds, rng)
        g = frauds.index.to_numpy()[a["attack_group"].to_numpy()] if "attack_group" in a else a.index.to_numpy()
        parts.append(a.drop(columns=["attack_group"], errors="ignore"))
        groups.append(g)
    aug = pd.concat(parts, ignore_index=True)
    grp = np.concatenate(groups)
    order = aug.sample(frac=1, random_state=seed).index.to_numpy()
    return aug.iloc[order].reset_index(drop=True), grp[order]


def main():
    t0 = time.time()
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    cols = b["columns"]
    tr, va, te = load_splits()
    (Xva, yva), (Xte, yte) = matrix(va, cols), matrix(te, cols)
    test_frauds = te[te[config.TARGET] == 1].reset_index(drop=True)
    pool = [fresh_draw(s) for s in (101, 102, 103)]
    pool_frauds = pd.concat([p[p[config.TARGET] == 1] for p in pool], ignore_index=True)
    pool_X = [matrix(p, cols) for p in pool]
    del pool
    Xp = pd.concat([x for x, _ in pool_X], ignore_index=True); yp = np.concatenate([y for _, y in pool_X])
    del pool_X
    clean_iters = int(b["model"].n_iter_)
    rows = []
    for seed in SEEDS:
        aug, grp = augmented(tr, seed)
        Xa, ya = matrix(aug, cols)
        for variant in ("shipped", "grouped", "fixed"):
            t1 = time.time()
            m = clone(b["model"]).set_params(random_state=seed)
            if variant == "shipped":
                m.fit(Xa, ya)
            elif variant == "grouped":
                ug = np.unique(grp)
                hold = np.isin(grp, np.random.default_rng(seed).choice(ug, size=len(ug) // 10, replace=False))
                m.fit(Xa[~hold], ya[~hold], X_val=Xa[hold], y_val=ya[hold])
            else:
                m.set_params(early_stopping=False, max_iter=clean_iters).fit(Xa, ya)
            pv = m.predict_proba(Xva)[:, 1]
            thr, _ = tune_threshold(yva, pv)
            pt = m.predict_proba(Xte)[:, 1]; pp = m.predict_proba(Xp)[:, 1]
            bundle = {"name": b["name"], "model": m, "columns": cols}
            att_test = recall_under_attack(bundle, test_frauds, thr, config.SEED)
            att_pool = recall_under_attack(bundle, pool_frauds, thr, config.SEED)
            r = {"seed": seed, "variant": variant, "n_iter": int(m.n_iter_), "threshold": float(thr),
                 "val_pr_auc": float(average_precision_score(yva, pv)),
                 "test": point(yte, pt, thr), "fresh": point(yp, pp, thr),
                 "attack_recall_test": {k: v["recall"] for k, v in att_test.items()},
                 "attack_recall_fresh": {k: v["recall"] for k, v in att_pool.items()}}
            rows.append(r)
            print(f"seed {seed} {variant:8s} iters {r['n_iter']:4d} | test PR-AUC {r['test']['pr_auc']:.4f} rec "
                  f"{r['test']['recall']:.3f} | fresh PR-AUC {r['fresh']['pr_auc']:.4f} rec {r['fresh']['recall']:.3f}"
                  f" | fresh attack recall {', '.join(f'{k} {v:.2f}' for k, v in r['attack_recall_fresh'].items())}"
                  f" ({time.time() - t1:.0f}s)", flush=True)
    # the clean shipped model on the same yardsticks
    pv = b["model"].predict_proba(Xva)[:, 1]
    clean = {"n_iter": clean_iters, "threshold": float(b["threshold"]),
             "test": point(yte, b["model"].predict_proba(Xte)[:, 1], b["threshold"]),
             "fresh": point(yp, b["model"].predict_proba(Xp)[:, 1], b["threshold"]),
             "attack_recall_test": {k: v["recall"] for k, v in recall_under_attack(b, test_frauds, b["threshold"],
                                                                                   config.SEED).items()},
             "attack_recall_fresh": {k: v["recall"] for k, v in recall_under_attack(b, pool_frauds, b["threshold"],
                                                                                    config.SEED).items()}}
    df = pd.json_normalize(rows)
    summary = df.groupby("variant")[[c for c in df.columns if c.startswith(("n_iter", "test.pr_auc", "test.recall",
                                                                           "fresh.pr_auc", "fresh.recall",
                                                                           "fresh.precision",
                                                                           "attack_recall_fresh."))]].agg(
        ["mean", "min", "max"])
    print(summary.T.round(4).to_string())
    out = {"data": "synthetic PaySim-shaped: shipped split + fresh draws 101-103", "seeds": SEEDS,
           "clean_shipped_model": clean, "rows": rows,
           "summary": {f"{a}|{b_}": {v: float(summary.loc[v, (a, b_)]) for v in summary.index}
                       for a, b_ in summary.columns},
           "fresh_frauds": int(yp.sum()), "test_frauds": int(yte.sum()), "runtime_s": round(time.time() - t0, 1)}
    print("wrote", write("hardening_early_stopping", out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
