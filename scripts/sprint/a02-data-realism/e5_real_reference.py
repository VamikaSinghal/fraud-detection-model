"""E5. A real-data reference point for the 'how simple is the signal' measurements.

    $PY scripts/sprint/a02-data-realism/e5_real_reference.py

REAL ANONYMIZED data: ULB credit-card fraud (284,807 rows, 492 frauds), read through
fraud_detection.benchmark.loaders.load('ulb_creditcard') from the checksum-locked local copy; nothing is downloaded.
Same frozen model configuration as the synthetic experiments (HistGradientBoosting, tuned parameters, cost threshold
on validation), features V1-V28 and Amount (no Time), stratified 70/15/15 split for seeds 42, 43, 44. For each
seed: test PR-AUC with bootstrap CI, depth-1/2/3 trees (class weighting chosen on validation) as a share of the
HGB's PR-AUC, and the best single feature's PR-AUC.
Writes experiments/results/a02-data-realism/e5_real_reference.json.
"""

import time

import common as C
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from fraud_detection.evaluate import tune_threshold


def one_seed(df, seed: int) -> dict:
    feats = [f"raw__V{i}" for i in range(1, 29)] + ["amount"]
    tr, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=seed)
    Xtr, Xva, Xte = (d[feats].astype(float) for d in (tr, va, te))
    ytr, yva, yte = (d["label"].to_numpy() for d in (tr, va, te))
    m = C.hgb(seed).fit(Xtr, ytr)
    pva, pte = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
    thr, _ = tune_threshold(yva, pva)
    out = {"seed": seed, "n_test": int(len(yte)), "n_test_frauds": int(yte.sum()),
           "hgb": {**C.operating(yte, pte, thr), "pr_auc_ci95": C.bootstrap_ap(yte, pte, seed=seed)}}
    trees = []
    for d in (1, 2, 3):
        best = None
        for cw in (None, "balanced"):
            t = DecisionTreeClassifier(max_depth=d, class_weight=cw, min_samples_leaf=20, random_state=0)
            t.fit(Xtr, ytr)
            ap = average_precision_score(yva, t.predict_proba(Xva)[:, 1])
            if best is None or ap > best[0]:
                best = (ap, cw, t)
        ap_te = float(average_precision_score(yte, best[2].predict_proba(Xte)[:, 1]))
        trees.append({"depth": d, "class_weight": best[1], "val_pr_auc": float(best[0]), "test_pr_auc": ap_te,
                      "share_of_hgb": ap_te / out["hgb"]["pr_auc"]})
    out["trees"] = trees
    single = {c: float(max(average_precision_score(yte, Xte[c]), average_precision_score(yte, -Xte[c])))
              for c in feats}
    top = sorted(single.items(), key=lambda kv: -kv[1])[:5]
    out["best_single_features"] = dict(top)
    out["best_single_share_of_hgb"] = top[0][1] / out["hgb"]["pr_auc"]
    return out


def main():
    from fraud_detection.benchmark.loaders import load

    t0 = time.time()
    df = load("ulb_creditcard")
    res = {"data": "ULB credit card fraud, real anonymized (PCA features), local checksum-locked copy",
           "rows": int(len(df)), "frauds": int(df["label"].sum()), "seeds": [one_seed(df, s) for s in C.SEEDS]}
    for d in (1, 2, 3):
        shares = [s["trees"][d - 1]["share_of_hgb"] for s in res["seeds"]]
        res[f"depth{d}_share_of_hgb_mean"] = float(np.mean(shares))
    res["hgb_pr_auc_mean"] = float(np.mean([s["hgb"]["pr_auc"] for s in res["seeds"]]))
    res["seconds"] = round(time.time() - t0, 1)
    path = C.save("e5_real_reference.json", res)
    for s in res["seeds"]:
        print(s["seed"], round(s["hgb"]["pr_auc"], 4), s["hgb"]["pr_auc_ci95"],
              [round(t["share_of_hgb"], 3) for t in s["trees"]], list(s["best_single_features"].items())[:2])
    print(f"wrote {path} in {res['seconds']}s")


if __name__ == "__main__":
    main()
