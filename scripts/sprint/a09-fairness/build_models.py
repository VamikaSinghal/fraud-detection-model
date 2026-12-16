"""Four full-pipeline replicates of the shipped model (sprint a09-fairness). Synthetic PaySim-shaped data only.

For each seed in TRAIN_SEEDS: a fresh 300k-row file processed as the pipeline does, the pipeline's stratified
70/15/15 split (data.split, seed 42), the shipped HistGradientBoosting recipe with the shipped tuned parameters
(models/tuned_params.json, not re-tuned per replicate), the cost-tuned threshold on its own validation split and an
isotonic calibrator fitted there. Saves the bundle and compact scored validation/test frames to the cache.

    $PY scripts/sprint/a09-fairness/build_models.py            # also verifies the seed-42 reproduction first
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib

from fraud_detection import calibration, config, data, fairness
from fraud_detection.evaluate import tune_threshold
from fraud_detection.features import engineer, proba, to_matrix
from fraud_detection.train import build_models

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def main():
    t0 = time.time()
    check = common.verify()
    print(f"seed-42 in-memory pipeline vs data/processed/test.parquet: {json.dumps(check)}", flush=True)
    common.write_json(common.RESULTS / "reproduction_check.json", check)
    if not check["ok"]:
        sys.exit(1)
    tuned = json.loads((config.MODELS_DIR / "tuned_params.json").read_text())["hist_gradient_boosting"]
    (common.CACHE / "models").mkdir(parents=True, exist_ok=True)
    for seed in common.TRAIN_SEEDS:
        df = common.processed(seed)
        train, val, test = data.split(df)
        X_tr, y_tr = to_matrix(engineer(train))
        pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
        model = build_models(pos_weight)["hist_gradient_boosting"].set_params(**tuned)
        model.fit(X_tr, y_tr)
        bundle = {"name": "hist_gradient_boosting", "model": model, "columns": list(X_tr.columns)}
        val, test = val.reset_index(drop=True), test.reset_index(drop=True)
        p_val, p_te = proba(bundle, val), proba(bundle, test)
        y_val = val[config.TARGET].to_numpy()
        thr, _ = tune_threshold(y_val, p_val)
        bundle.update({"threshold": thr, "calibrator": calibration.fit_calibrator(p_val, y_val),
                       "cost_threshold": calibration.cost_threshold(), "data_seed": seed,
                       "edges": fairness.fit_edges(train)})
        joblib.dump(bundle, common.CACHE / "models" / f"model_{seed}.joblib")
        for name, part, p in (("val", val, p_val), ("test", test, p_te)):
            common.compact(part).assign(p=p).to_parquet(common.CACHE / f"m{seed}_{name}.parquet", index=False)
        print(f"seed {seed}: train {len(train):,} rows ({int(y_tr.sum())} frauds), val frauds {int(y_val.sum())}, "
              f"test frauds {int(test[config.TARGET].sum())}, n_iter {model.n_iter_}, threshold {thr:.4f}, "
              f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
