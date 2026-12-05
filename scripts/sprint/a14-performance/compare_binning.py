"""Is the vectorised bin-threshold function output-identical, and how much of a fit does it save?

    $PY scripts/sprint/a14-performance/compare_binning.py            # shipped configuration, full training split
    $PY scripts/sprint/a14-performance/compare_binning.py --reps 3
    OMP_NUM_THREADS=8 $PY scripts/sprint/a14-performance/compare_binning.py --reps 2 --out <file>   # all cores

Fits the shipped HistGradientBoosting configuration (train.build_models + models/tuned_params.json) on the full
training split with stock scikit-learn and with `binning_patch.installed()`, alternating, and checks:
  * every feature's bin thresholds are equal (np.array_equal),
  * the number of boosting iterations is equal,
  * predict_proba on the whole test split is equal bit for bit,
  * the stock refit reproduces the shipped models/hist_gradient_boosting.joblib on the test split
and the same on three other training seeds and row subsamples (so equality is not a property of one fit).
Times the whole fit and the bin-mapper fit inside it. Writes experiments/results/a14-performance/binning.json.
Synthetic PaySim-shaped data.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.ensemble._hist_gradient_boosting import binning

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binning_patch  # noqa: E402

from fraud_detection import config  # noqa: E402
from fraud_detection.train import build_models, load_split  # noqa: E402

OUT = config.ROOT / "experiments" / "results" / "a14-performance" / "binning.json"


class BinTimer:
    """Accumulates the wall time of `_BinMapper.fit` while active."""

    def __enter__(self):
        self.seconds = 0.0
        self._orig = binning._BinMapper.fit
        timer = self

        def timed(mapper, X, y=None, sample_weight=None):
            t0 = time.perf_counter()
            try:
                return timer._orig(mapper, X, y, sample_weight=sample_weight)
            finally:
                timer.seconds += time.perf_counter() - t0

        binning._BinMapper.fit = timed
        return self

    def __exit__(self, *exc):
        binning._BinMapper.fit = self._orig


def shipped_model(pos_weight: float, seed: int = config.SEED):
    model = build_models(pos_weight, seed)["hist_gradient_boosting"]
    tuned = config.MODELS_DIR / "tuned_params.json"
    if tuned.exists():
        params = json.loads(tuned.read_text()).get("hist_gradient_boosting")
        if params:
            model.set_params(**params)
    return model


def fit_once(model, X, y, patched: bool, single_pass: bool = False):
    m = clone(model)
    with BinTimer() as bins:
        t0 = time.perf_counter()
        if patched or single_pass:
            with binning_patch.installed(single_pass=single_pass):
                m.fit(X, y)
        else:
            m.fit(X, y)
        total = time.perf_counter() - t0
    return m, total, bins.seconds


def same_model(a, b, X_test) -> dict:
    ta, tb = a._bin_mapper.bin_thresholds_, b._bin_mapper.bin_thresholds_
    return {"thresholds_equal": bool(len(ta) == len(tb) and all(np.array_equal(x, y) for x, y in zip(ta, tb,
                                                                                                    strict=True))),
            "n_iter_equal": bool(a.n_iter_ == b.n_iter_), "n_iter": int(a.n_iter_),
            "test_scores_equal": bool(np.array_equal(a.predict_proba(X_test), b.predict_proba(X_test)))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps", type=int, default=2)
    p.add_argument("--out", default=str(OUT), help="result file (default: binning.json)")
    a = p.parse_args()
    out_path = Path(a.out)
    X_tr, y_tr = load_split("train")
    X_te, _ = load_split("test")
    X_te = X_te.reindex(columns=X_tr.columns, fill_value=0)
    pos_weight = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    model = shipped_model(pos_weight)
    print("configuration:", {k: v for k, v in model.get_params().items() if v is not None})

    res = {"data": config.data_source(), "n_train": int(len(X_tr)), "n_features": int(X_tr.shape[1]),
           "rows_binned": int(round(len(X_tr) * (1 - model.validation_fraction))) if model.early_stopping else
           int(len(X_tr)),
           "bin_mapper_subsample_threshold": 200_000, "sklearn_source_sha256": binning_patch.source_hash(),
           "fits": [], "equality": {}}
    stock = patched = None
    for rep in range(a.reps):
        for is_patched in (False, True):
            m, total, bins = fit_once(model, X_tr, y_tr, is_patched)
            res["fits"].append({"rep": rep, "patched": is_patched, "fit_s": round(total, 3),
                                "bin_mapper_s": round(bins, 3)})
            print(f"rep {rep} {'patched' if is_patched else 'stock  '}: fit {total:6.2f}s, bin mapper {bins:6.2f}s")
            if is_patched:
                patched = m
            else:
                stock = m
    res["equality"]["shipped_configuration"] = same_model(stock, patched, X_te)
    shipped = joblib.load(config.MODELS_DIR / "hist_gradient_boosting.joblib")
    res["equality"]["stock_refit_equals_shipped_model_on_test"] = bool(np.array_equal(
        stock.predict_proba(X_te), shipped["model"].predict_proba(X_te.reindex(columns=shipped["columns"],
                                                                               fill_value=0))))
    res["equality"]["patched_refit_equals_shipped_model_on_test"] = bool(np.array_equal(
        patched.predict_proba(X_te), shipped["model"].predict_proba(X_te.reindex(columns=shipped["columns"],
                                                                                 fill_value=0))))
    others = []
    for seed, frac in ((1, 0.5), (2, 0.25), (3, 0.9)):
        idx = X_tr.sample(frac=frac, random_state=seed).index
        base = shipped_model(pos_weight, seed)
        s, ts, bs = fit_once(base, X_tr.loc[idx], y_tr.loc[idx], False)
        q, tq, bq = fit_once(base, X_tr.loc[idx], y_tr.loc[idx], True)
        others.append({"seed": seed, "train_fraction": frac, "rows": int(len(idx)), **same_model(s, q, X_te),
                       "stock_fit_s": round(ts, 3), "patched_fit_s": round(tq, 3),
                       "stock_bin_s": round(bs, 3), "patched_bin_s": round(bq, 3)})
        print(others[-1])
    res["equality"]["other_seeds_and_subsamples"] = others

    # a single pass that never re-sorts (the approach of scikit-learn's development branch): same bins as 1.9.1?
    sp, t_sp, b_sp = fit_once(model, X_tr, y_tr, False, single_pass=True)
    single = {"shipped_configuration": {**same_model(stock, sp, X_te), "fit_s": round(t_sp, 3),
                                        "bin_mapper_s": round(b_sp, 3)}, "other_seeds_and_subsamples": []}
    for seed, frac in ((1, 0.5), (2, 0.25), (3, 0.9)):
        idx = X_tr.sample(frac=frac, random_state=seed).index
        base = shipped_model(pos_weight, seed)
        s0, _, _ = fit_once(base, X_tr.loc[idx], y_tr.loc[idx], False)
        s1, _, _ = fit_once(base, X_tr.loc[idx], y_tr.loc[idx], False, single_pass=True)
        single["other_seeds_and_subsamples"].append({"seed": seed, "train_fraction": frac,
                                                     **same_model(s0, s1, X_te)})
    res["single_pass_without_resorting"] = single
    print("single pass vs 1.9.1:", json.dumps(single))

    def med(patched_flag, key):
        return float(np.median([f[key] for f in res["fits"] if f["patched"] is patched_flag]))

    res["summary"] = {"stock_fit_s_median": med(False, "fit_s"), "patched_fit_s_median": med(True, "fit_s"),
                      "stock_bin_mapper_s_median": med(False, "bin_mapper_s"),
                      "patched_bin_mapper_s_median": med(True, "bin_mapper_s")}
    s = res["summary"]
    s["fit_speedup"] = round(s["stock_fit_s_median"] / s["patched_fit_s_median"], 2)
    s["bin_mapper_share_of_stock_fit"] = round(s["stock_bin_mapper_s_median"] / s["stock_fit_s_median"], 3)
    s["all_equal"] = bool(all(res["equality"]["shipped_configuration"][k] for k in
                              ("thresholds_equal", "n_iter_equal", "test_scores_equal"))
                          and all(o["thresholds_equal"] and o["n_iter_equal"] and o["test_scores_equal"]
                                  for o in others))
    import os

    from sklearn.utils._openmp_helpers import _openmp_effective_n_threads

    res["threads"] = {"OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                      "sklearn_openmp_threads": int(_openmp_effective_n_threads()),
                      "load_average": [round(x, 2) for x in os.getloadavg()]}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res["summary"], indent=1))
    print(json.dumps(res["equality"]["shipped_configuration"]), "refit equals shipped:",
          res["equality"]["stock_refit_equals_shipped_model_on_test"])
    print("threads:", res["threads"])
    print("wrote", config.shown(out_path))


if __name__ == "__main__":
    main()
