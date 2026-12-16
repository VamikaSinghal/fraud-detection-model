"""E9. Is the PR-AUC drop on the variants an artifact of hyperparameters tuned on the default generator?

    $PY scripts/sprint/a02-data-realism/e9_model_classes.py

Synthetic PaySim-shaped data, seed 42, variants default / consistent / harder (same rows and split). Fits the three
model classes of train.build_models with their *untuned* settings (logistic regression, random forest with n_jobs=2
instead of all cores, HistGradientBoosting without models/tuned_params.json) and reports test PR-AUC with bootstrap
intervals, next to the frozen tuned booster of the sweep. If every class shows the same drop, the drop belongs to
the data, not to the tuning.
Writes experiments/results/a02-data-realism/e9_model_classes.json.
"""

import time

import common as C
from sklearn.base import clone

from fraud_detection.train import build_models


def main():
    t0 = time.time()
    res = {}
    for v in C.VARIANTS:
        full, tr, va, te = C.splits(v, 42)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = C.matrices(tr, va, te)
        pos_weight = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
        models = {k: m for k, m in build_models(pos_weight, seed=42).items() if k != "xgboost"}
        models["random_forest"].set_params(n_jobs=2)
        res[v] = {}
        for name, model in models.items():
            m, p, _, _ = C.fit_eval(clone(model), Xtr, ytr, Xva, yva, Xte, yte)
            res[v][name] = {"pr_auc": m["pr_auc"], "pr_auc_ci95": C.bootstrap_ap(yte, p, seed=42),
                            "recall": m["recall"], "precision": m["precision"]}
            print(v, name, round(m["pr_auc"], 4), res[v][name]["pr_auc_ci95"], flush=True)
    res["seconds"] = round(time.time() - t0, 1)
    C.save("e9_model_classes.json", res)


if __name__ == "__main__":
    main()
