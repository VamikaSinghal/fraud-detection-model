"""Would the project ship a different model on a machine where xgboost loads?

`train.py` trains xgboost only when its native library loads (`HAS_XGB`); this machine lacks libomp, so it never
has. Here `train.build_models` and `train.fit` run exactly as `fraud-train` would with xgboost available (including
early stopping on the VALIDATION split, `train.py:88`), on the shipped processed split (SYNTHETIC data), using
scikit-learn's bundled libomp through the same process-local re-exec as run_cell.py. Prints the validation PR-AUC that
`train.py:157` ranks by, and the test numbers at the validation cost threshold (`evaluate.tune_threshold`).

    $PY scripts/sprint/a18-baselines/xgboost_selection.py
"""

from __future__ import annotations

from common import ensure_xgboost_loadable

ensure_xgboost_loadable()

import json  # noqa: E402

from common import OUT, tuned_params, write_json  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402

from fraud_detection import train  # noqa: E402
from fraud_detection.evaluate import test_metrics, tune_threshold  # noqa: E402


def main():
    if not train.HAS_XGB:
        raise SystemExit("xgboost does not load even with scikit-learn's libomp")
    X_tr, y_tr = train.load_split("train")
    X_val, y_val = train.load_split("val")
    X_te, y_te = train.load_split("test")
    X_val, X_te = (X.reindex(columns=X_tr.columns, fill_value=0) for X in (X_val, X_te))
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    models = train.build_models(pos_weight)
    models["hist_gradient_boosting"].set_params(**tuned_params())  # as fraud-train applies tuned_params.json
    rows = {}
    for name in ("hist_gradient_boosting", "xgboost"):
        m = models[name]
        metrics = train.fit(m, name, X_tr, y_tr, X_val, y_val)
        p_val = m.predict_proba(X_val)[:, 1]
        thr, val_cost = tune_threshold(y_val, p_val)
        t = test_metrics(y_te, m.predict_proba(X_te)[:, 1], thr)
        rows[name] = {"val_pr_auc": metrics["val_pr_auc"], "val_cost": val_cost, "threshold": thr,
                      "test_pr_auc": float(average_precision_score(y_te, m.predict_proba(X_te)[:, 1])),
                      "test_cost": 10 * t["fn"] + t["fp"], **{k: t[k] for k in ("precision", "recall", "fp", "fn")},
                      "best_iteration": getattr(m, "best_iteration", None)}
        print(name, json.dumps(rows[name]))
    best = max(rows, key=lambda k: rows[k]["val_pr_auc"])
    path = write_json(OUT / "xgboost_selection.json",
                      {"data": "synthetic PaySim-shaped; shipped processed split", "train_py_would_select": best,
                       "note": "xgboost early-stops on the validation split here, exactly as train.py:88 does",
                       "models": rows})
    print(f"train.py would select {best}; wrote {path}")


if __name__ == "__main__":
    main()
