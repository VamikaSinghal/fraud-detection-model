"""Hyperparameter search for the gradient-boosting models, scored on the validation split by PR-AUC.

Random search with a seeded sampler so runs are reproducible. The winning parameters are written to
models/tuned_params.json and `fraud-train` applies them automatically on the next run. The report shows
every trial so the search itself can be audited (and so you can see when a search is not worth its cost).
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.base import clone

from fraud_detection import config
from fraud_detection.train import build_models, fit, load_split

TUNING_PATH = config.ROOT / "reports" / "tuning.md"
PARAMS_PATH = config.MODELS_DIR / "tuned_params.json"

SPACES = {
    "hist_gradient_boosting": {
        "learning_rate": [0.03, 0.05, 0.1, 0.2],
        "max_leaf_nodes": [15, 31, 63, 127],
        "min_samples_leaf": [10, 20, 50, 100],
        "l2_regularization": [0.0, 0.1, 1.0],
        "max_iter": [300, 600, 1000],
    },
    "random_forest": {
        "n_estimators": [100, 200],
        "max_depth": [8, 12, 16, None],
        "min_samples_leaf": [1, 5, 20],
        "max_features": ["sqrt", 0.5, None],
    },
    "xgboost": {
        "max_depth": [4, 6, 8],
        "learning_rate": [0.03, 0.1, 0.2],
        "subsample": [0.7, 0.9, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "min_child_weight": [1, 5, 10],
    },
}


def sample(space: dict, rng: np.random.Generator) -> dict:
    return {k: v[int(rng.integers(len(v)))] for k, v in space.items()}


def search(name: str, base, X_tr, y_tr, X_val, y_val, n_iter: int, seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [{"trial": 0, "params": "default", "val_pr_auc": None, "seconds": None}]
    m = fit(clone(base), name, X_tr, y_tr, X_val, y_val)
    rows[0].update(val_pr_auc=m["val_pr_auc"], seconds=m["fit_seconds"])
    print(f"  default: {m['val_pr_auc']:.4f}")
    seen = set()
    for i in range(1, n_iter + 1):
        params = sample(SPACES[name], rng)
        key = json.dumps(params, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        model = clone(base).set_params(**params)
        t0 = time.time()
        m = fit(model, name, X_tr, y_tr, X_val, y_val)
        rows.append({"trial": i, "params": key, "val_pr_auc": m["val_pr_auc"], "seconds": round(time.time() - t0, 1)})
        print(f"  trial {i:2d}: {m['val_pr_auc']:.4f}  {params}")
    return pd.DataFrame(rows)


def write_report(results: dict[str, pd.DataFrame], chosen: dict, path=None):
    path = path or TUNING_PATH
    lines = ["# Hyperparameter search", "", f"_Data: {config.data_source()}._", "",
             "Random search scored by validation PR-AUC. Trial 0 is the hand-set default from `train.py`.", ""]
    for name, df in results.items():
        best = df.sort_values("val_pr_auc", ascending=False).iloc[0]
        default = df.iloc[0].val_pr_auc
        lines += [f"## {name}", "", f"Best val PR-AUC {best.val_pr_auc:.4f} (default {default:.4f}, "
                  f"{best.val_pr_auc - default:+.4f}). "
                  + (f"Chosen: `{best.params}`." if name in chosen else "Default kept: no trial beat it."), "",
                  "| Trial | Val PR-AUC | Seconds | Params |", "|---|---|---|---|"]
        lines += [f"| {r.trial} | {r.val_pr_auc:.4f} | {r.seconds} | `{r.params}` |"
                  for r in df.sort_values("val_pr_auc", ascending=False).itertuples()]
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="*", default=["hist_gradient_boosting"])
    p.add_argument("--n-iter", type=int, default=12)
    p.add_argument("--sample", type=float, default=1.0, help="fraction of train rows (speed)")
    a = p.parse_args()
    X_tr, y_tr = load_split("train"); X_val, y_val = load_split("val")
    X_val = X_val.reindex(columns=X_tr.columns, fill_value=0)
    if a.sample < 1.0:
        idx = X_tr.sample(frac=a.sample, random_state=config.SEED).index
        X_tr, y_tr = X_tr.loc[idx], y_tr.loc[idx]
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    models = build_models(pos_weight)

    results, chosen = {}, {}
    for name in a.models:
        if name not in models or name not in SPACES:
            print(f"skipping {name} (unavailable or no search space)")
            continue
        print(f"searching {name} ({a.n_iter} trials)")
        df = search(name, models[name], X_tr, y_tr, X_val, y_val, a.n_iter)
        results[name] = df
        best = df.sort_values("val_pr_auc", ascending=False).iloc[0]
        if best.params != "default":
            chosen[name] = json.loads(best.params)
    existing = json.loads(PARAMS_PATH.read_text()) if PARAMS_PATH.exists() else {}
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PARAMS_PATH.write_text(json.dumps({**existing, **chosen}, indent=2))
    write_report(results, chosen)
    print(f"wrote {TUNING_PATH.relative_to(config.ROOT)}; tuned params for {list(chosen) or 'nothing'} "
          f"saved to models/tuned_params.json (fraud-train applies them)")


if __name__ == "__main__":
    main()
