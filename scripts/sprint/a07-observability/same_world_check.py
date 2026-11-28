"""Is a model's false-positive rate lower on held-out rows of its own world than on a fresh world? (A07, OBS-03)

    $PY scripts/sprint/a07-observability/same_world_check.py

For each of four fresh worlds (seeds 8001-8004), built exactly as `fraud-data` builds its file (synth, history over
the whole world, stratified 70/15/15 split with the shipped split seed): train the shipped model recipe
(clone of models/best.joblib's estimator) on the world's training split, tune the cost threshold on its validation
split (evaluate.tune_threshold, as the shipped pipeline does), then measure the false-positive and alert rates at that
threshold on (a) its own validation split, (b) its own test split and (c) the next world in the list (all of it except
day 0, fresh accounts). If the shipped model's same-world advantage (0.083% vs 0.110%) is a property of the random
split rather than chance, (b) should sit below (c) for every model. Writes same_world_check.json. Synthetic only.
"""

import json
import resource
import sys
import time
from pathlib import Path

import joblib
from scipy import stats
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs  # noqa: E402

from fraud_detection import config, data  # noqa: E402
from fraud_detection.evaluate import tune_threshold  # noqa: E402
from fraud_detection.features import matrix  # noqa: E402

SEEDS = (8001, 8002, 8003, 8004)


def world(seed):
    df = obs.raw_world(seed).drop(columns=["rid"])
    df = obs.sequence.add_account_history(df)
    return df


def rates(model, cols, df, thr):
    X = matrix({"columns": cols}, df)
    p = model.predict_proba(X)[:, 1]
    y = df[config.TARGET].to_numpy()
    a = p >= thr
    return {"rows": int(len(y)), "legit": int((y == 0).sum()), "frauds": int(y.sum()),
            "fp": int((a & (y == 0)).sum()), "tp": int((a & (y == 1)).sum()), "alerts": int(a.sum())}


def main():
    t0 = time.time()
    shipped = joblib.load(config.MODELS_DIR / "best.joblib")
    worlds = {s: world(s) for s in SEEDS}
    out = {"seeds": list(SEEDS), "models": {}}
    for i, s in enumerate(SEEDS):
        tr, va, te = data.split(worlds[s])
        cols = shipped["columns"]
        model = clone(shipped["model"])
        Xtr, Xva = matrix({"columns": cols}, tr), matrix({"columns": cols}, va)
        model.fit(Xtr, tr[config.TARGET])
        thr, _ = tune_threshold(va[config.TARGET].to_numpy(), model.predict_proba(Xva)[:, 1])
        other = SEEDS[(i + 1) % len(SEEDS)]
        fresh = worlds[other][worlds[other].step >= 24]
        r = {"threshold": thr, "own_validation": rates(model, cols, va, thr), "own_test": rates(model, cols, te, thr),
             "fresh_world": rates(model, cols, fresh, thr), "fresh_seed": other}
        for k in ("own_validation", "own_test", "fresh_world"):
            r[k]["fpr"] = r[k]["fp"] / r[k]["legit"]
        lam = r["fresh_world"]["fpr"] * r["own_test"]["legit"]
        r["p_own_test_fp_this_low"] = float(stats.poisson.cdf(r["own_test"]["fp"], lam))
        out["models"][s] = r
        print(f"[{time.time() - t0:6.1f}s] world {s}: thr {thr:.4f} | FPR val {r['own_validation']['fpr']:.5f} "
              f"test {r['own_test']['fpr']:.5f} ({r['own_test']['fp']} FP) fresh {r['fresh_world']['fpr']:.5f} "
              f"({r['fresh_world']['fp']} FP) | p {r['p_own_test_fp_this_low']:.3f}", flush=True)
    m = out["models"].values()
    own_fp, own_legit = sum(r["own_test"]["fp"] for r in m), sum(r["own_test"]["legit"] for r in m)
    fr_fp, fr_legit = sum(r["fresh_world"]["fp"] for r in m), sum(r["fresh_world"]["legit"] for r in m)
    val_fp, val_legit = sum(r["own_validation"]["fp"] for r in m), sum(r["own_validation"]["legit"] for r in m)
    out["pooled"] = {"own_test_fpr": own_fp / own_legit, "own_validation_fpr": val_fp / val_legit,
                     "fresh_fpr": fr_fp / fr_legit, "ratio_test_to_fresh": (own_fp / own_legit) / (fr_fp / fr_legit),
                     "own_test_fp": own_fp, "expected_at_fresh_rate": fr_fp / fr_legit * own_legit,
                     "poisson_p_pooled": float(stats.poisson.cdf(own_fp, fr_fp / fr_legit * own_legit)),
                     "models_with_test_below_fresh": int(sum(r["own_test"]["fpr"] < r["fresh_world"]["fpr"]
                                                             for r in m))}
    out["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    out["runtime_s"] = time.time() - t0
    (obs.RESULTS / "same_world_check.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["pooled"], indent=1))


def record():
    """Record the saved result (run after committing this script; the record stores the commit)."""
    from fraud_detection import tracking

    d = json.loads((obs.RESULTS / "same_world_check.json").read_text())
    fv = ev = 0.0
    for r in d["models"].values():
        fv += r["own_validation"]["fp"]
        ev += r["fresh_world"]["fpr"] * r["own_validation"]["legit"]
    p = d["pooled"]
    path = tracking.record(
        "threshold_tuning_winners_curse", study="a07-observability", dataset="synthetic_paysim", data_paths=[],
        split="fresh worlds 8001-8004, each split 70/15/15 (stratified, seed 42) as fraud-data does",
        seeds=list(SEEDS), model="hist_gradient_boosting (clone of the shipped estimator, retrained per world)",
        config={"threshold": "evaluate.tune_threshold on each world's validation split",
                "fresh": "next world, day 0 out"},
        metrics={"pooled_validation_fp": fv, "pooled_validation_fp_expected_at_fresh_rate": ev,
                 "validation_to_fresh_ratio": fv / ev, "poisson_p_validation": float(stats.poisson.cdf(fv, ev)),
                 "pooled_test_fp": p["own_test_fp"], "pooled_test_fp_expected": p["expected_at_fresh_rate"],
                 "test_to_fresh_ratio": p["ratio_test_to_fresh"], "poisson_p_test": p["poisson_p_pooled"]},
        runtime_s=d["runtime_s"], artifacts=[obs.RESULTS / "same_world_check.json"],
        notes="Tests OBS-03's mechanism: held-out test rows of the training world are not easier than fresh worlds "
              "(ratio 1.00); the validation split the threshold is tuned on has 27% fewer false positives.")
    print(path)


if __name__ == "__main__":
    if "--record" in sys.argv:
        record()
    else:
        main()
