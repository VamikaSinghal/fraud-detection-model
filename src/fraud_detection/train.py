"""Train several classifiers on identical splits and save them, ranking by validation PR-AUC.

Models: Logistic Regression (baseline), Random Forest, HistGradientBoosting, and XGBoost when the
xgboost library can load (it needs the OpenMP runtime on macOS: `brew install libomp`).
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection import config
from fraud_detection.features import engineer, to_matrix

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except (ImportError, ValueError):  # XGBoostError (a ValueError) when libomp is missing
    HAS_XGB = False


def load_split(name: str):
    df = pd.read_parquet(config.PROCESSED_DIR / f"{name}.parquet")
    return to_matrix(engineer(df))


def build_models(pos_weight: float, seed: int = config.SEED) -> dict:
    models = {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=1000,
            max_leaf_nodes=63,
            class_weight="balanced",
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=50,
            random_state=seed,
        ),
    }
    if HAS_XGB:
        models["xgboost"] = XGBClassifier(
            n_estimators=1000,
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            early_stopping_rounds=50,
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
    return models


XGB_SEARCH_SPACE = {
    "max_depth": [4, 6, 8],
    "learning_rate": [0.03, 0.1, 0.2],
    "subsample": [0.7, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 5, 10],
}


def fit(model, name, X_tr, y_tr, X_val, y_val):
    kwargs = {"eval_set": [(X_val, y_val)], "verbose": False} if name == "xgboost" else {}
    t0 = time.time()
    model.fit(X_tr, y_tr, **kwargs)
    proba = model.predict_proba(X_val)[:, 1]
    return {
        "val_pr_auc": float(average_precision_score(y_val, proba)),
        "val_roc_auc": float(roc_auc_score(y_val, proba)),
        "fit_seconds": round(time.time() - t0, 1),
    }


def random_search_xgb(base, n_iter, X_tr, y_tr, X_val, y_val, seed=config.SEED):
    """Tiny randomised search scored on the validation split only."""
    rng = np.random.default_rng(seed)
    best, best_params, best_metrics = base, base.get_params(), None
    for i in range(n_iter):
        params = {k: rng.choice(v).item() for k, v in XGB_SEARCH_SPACE.items()}
        cand = XGBClassifier(**{**base.get_params(), **params})
        m = fit(cand, "xgboost", X_tr, y_tr, X_val, y_val)
        print(f"  search {i + 1}/{n_iter} {params} -> PR-AUC {m['val_pr_auc']:.4f}")
        if best_metrics is None or m["val_pr_auc"] > best_metrics["val_pr_auc"]:
            best, best_params, best_metrics = cand, params, m
    return best, best_params, best_metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="*", help="subset of model names to train (default: all)")
    p.add_argument("--search", type=int, default=0, help="random-search iterations for xgboost")
    p.add_argument("--sample", type=float, default=1.0, help="fraction of train rows to use")
    p.add_argument("--no-tuned", action="store_true", help="ignore models/tuned_params.json")
    a = p.parse_args()

    X_tr, y_tr = load_split("train")
    X_val, y_val = load_split("val")
    X_val = X_val.reindex(columns=X_tr.columns, fill_value=0)
    if a.sample < 1.0:
        idx = X_tr.sample(frac=a.sample, random_state=config.SEED).index
        X_tr, y_tr = X_tr.loc[idx], y_tr.loc[idx]
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    print(f"train {len(X_tr):,} rows, val {len(X_val):,} rows, {X_tr.shape[1]} features, "
          f"pos_weight {pos_weight:.1f}, xgboost {'available' if HAS_XGB else 'unavailable'}")

    models = build_models(pos_weight)
    if a.models:
        models = {k: v for k, v in models.items() if k in a.models}
    tuned_path = config.MODELS_DIR / "tuned_params.json"
    if tuned_path.exists() and not a.no_tuned:
        tuned = json.loads(tuned_path.read_text())
        for name, params in tuned.items():
            if name in models:
                models[name].set_params(**params)
                print(f"applied tuned params to {name}: {params}")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, model in models.items():
        print(f"training {name} ...")
        if name == "xgboost" and a.search > 0:
            model, params, metrics = random_search_xgb(model, a.search, X_tr, y_tr, X_val, y_val)
            metrics["search_params"] = params
        else:
            metrics = fit(model, name, X_tr, y_tr, X_val, y_val)
        results[name] = metrics
        joblib.dump({"name": name, "model": model, "columns": list(X_tr.columns)},
                    config.MODELS_DIR / f"{name}.joblib")
        print(f"  {name}: val PR-AUC {metrics['val_pr_auc']:.4f}, "
              f"ROC-AUC {metrics['val_roc_auc']:.4f}, {metrics['fit_seconds']}s")

    best = max(results, key=lambda k: results[k]["val_pr_auc"])
    joblib.dump(joblib.load(config.MODELS_DIR / f"{best}.joblib"), config.MODELS_DIR / "best.joblib")
    (config.MODELS_DIR / "metrics_val.json").write_text(json.dumps({"best": best, **results}, indent=2))
    print(f"best model by val PR-AUC: {best}")
    from fraud_detection.runlog import record

    record(best=best, models=results, n_train=int(len(X_tr)), n_features=int(X_tr.shape[1]),
           features=list(X_tr.columns), args=vars(a))


if __name__ == "__main__":
    main()
