"""Is a model's false-positive rate lower on held-out rows of its own world than on a fresh world? (A07, OBS-03)

    S=scripts/sprint/a07-observability/same_world_check.py
    $PY $S                                           # first batch, worlds 8001-8004 -> same_world_check.json
    $PY $S --replication                             # worlds 8005-8012 -> same_world_check_replication.json
    $PY $S --summarise                               # -> same_world_summary.json
    $PY $S --record                                  # provenance records (after committing the code)

For each fresh world, built exactly as `fraud-data` builds its file (synth, history over the whole world, stratified
70/15/15 split with the shipped split seed): train the shipped model recipe (clone of models/best.joblib's estimator)
on the world's training split, tune the cost threshold on its validation split (evaluate.tune_threshold, as the
shipped pipeline does), then measure the false-positive and alert rates at that threshold on (a) its own validation
split, (b) its own test split and (c) the next world in the list (all of it except day 0, fresh accounts).

Two hypotheses about the shipped model's low reference false-positive rate (validation 0.080% vs 0.110% fresh):
- same-world advantage: held-out rows of the training world are easier, so (b) < (c);
- winner's curse of threshold tuning: only the split the threshold was fitted to is low, so (a) < (b) = (c).

The first batch (8001-8004) suggested the second. The replication batch (8005-8012) was run afterwards to test it on
worlds that played no part in forming the hypothesis. Its test was fixed before it ran: pooled validation false
positives below pooled own-test false positives, one-sided exact binomial conditional on their sum (validation and
test rows are exchangeable under the null, so this needs no estimate of the fresh rate), alpha = 0.05.

`--summarise` computes, per batch and combined:
- validation and test false positives against the count expected at the model's fresh-world rate (Poisson, treats
  the fresh rate as exact: optimistic);
- the same comparisons as stratified conditional tests, which count the fresh world's own sampling error;
- the paired validation-vs-test exact test above;
- misses (false negatives) and the tuned cost (10 x misses + false positives) on validation against test.
Synthetic PaySim-shaped data only.
"""

import argparse
import gc
import json
import resource
import sys
import time
from math import sqrt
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
REPLICATION_SEEDS = (8005, 8006, 8007, 8008, 8009, 8010, 8011, 8012)
FIRST, REPLICATION, SUMMARY = "same_world_check.json", "same_world_check_replication.json", "same_world_summary.json"
FN_COST, FP_COST = 10, 1  # evaluate.tune_threshold's costs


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


def main(seeds=SEEDS, out_name=FIRST):
    t0 = time.time()
    shipped = joblib.load(config.MODELS_DIR / "best.joblib")
    worlds = {}

    def get(s):  # at most two worlds in memory: the one being trained on and the fresh one
        if s not in worlds:
            worlds[s] = world(s)
        return worlds[s]

    out = {"seeds": list(seeds), "models": {}}
    for i, s in enumerate(seeds):
        other = seeds[(i + 1) % len(seeds)]
        for k in [k for k in worlds if k not in (s, other)]:
            del worlds[k]
        gc.collect()
        tr, va, te = data.split(get(s))
        cols = shipped["columns"]
        model = clone(shipped["model"])
        Xtr, Xva = matrix({"columns": cols}, tr), matrix({"columns": cols}, va)
        model.fit(Xtr, tr[config.TARGET])
        thr, _ = tune_threshold(va[config.TARGET].to_numpy(), model.predict_proba(Xva)[:, 1])
        fresh = get(other)[get(other).step >= 24]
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
    (obs.RESULTS / out_name).write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["pooled"], indent=1))


def stratified_low(pairs) -> dict:
    """One-sided test that the first count of each pair is low, conditional on the pair's total.

    `pairs` holds (k, exposure_k, other, exposure_other) per model. Under equal rates k | k + other is
    Binomial(k + other, exposure_k / (exposure_k + exposure_other)); the strata are summed and standardised (a
    Cochran-Mantel-Haenszel-style statistic), so each model keeps its own rate and the comparison count's sampling
    error is counted. Returns z and the lower-tail normal p."""
    num = var = 0.0
    for k, ek, o, eo in pairs:
        n, q = k + o, ek / (ek + eo)
        num += k - n * q
        var += n * q * (1 - q)
    z = num / sqrt(var) if var > 0 else 0.0
    return {"z": z, "p_low": float(stats.norm.cdf(z))}


def batch_summary(models: dict) -> dict:
    m = list(models.values())
    v, t, f = ([r[k] for r in m] for k in ("own_validation", "own_test", "fresh_world"))
    fv, ft = sum(x["fp"] for x in v), sum(x["fp"] for x in t)
    ev = sum(fr["fpr"] * x["legit"] for fr, x in zip(f, v, strict=True))
    et = sum(fr["fpr"] * x["legit"] for fr, x in zip(f, t, strict=True))
    q = sum(x["legit"] for x in v) / (sum(x["legit"] for x in v) + sum(x["legit"] for x in t))
    fn_v = sum(x["frauds"] - x["tp"] for x in v)
    fn_t = sum(x["frauds"] - x["tp"] for x in t)
    qf = sum(x["frauds"] for x in v) / (sum(x["frauds"] for x in v) + sum(x["frauds"] for x in t))
    def tuned_cost(x):
        return FN_COST * (x["frauds"] - x["tp"]) + FP_COST * x["fp"]

    cost = [(tuned_cost(a), tuned_cost(b)) for a, b in zip(v, t, strict=True)]
    return {
        "models": len(m), "thresholds": [r["threshold"] for r in m],
        "validation_fp": fv, "test_fp": ft, "fresh_fp": sum(x["fp"] for x in f),
        "validation_fp_expected_at_fresh_rate": ev, "test_fp_expected_at_fresh_rate": et,
        "validation_to_fresh_ratio": fv / ev, "test_to_fresh_ratio": ft / et,
        "validation_to_test_ratio": fv / ft,
        "poisson_p_validation_low_fresh_rate_exact": float(stats.poisson.cdf(fv, ev)),
        "poisson_p_test_low_fresh_rate_exact": float(stats.poisson.cdf(ft, et)),
        "validation_vs_fresh_stratified": stratified_low([(a["fp"], a["legit"], c["fp"], c["legit"])
                                                          for a, c in zip(v, f, strict=True)]),
        "test_vs_fresh_stratified": stratified_low([(b["fp"], b["legit"], c["fp"], c["legit"])
                                                    for b, c in zip(t, f, strict=True)]),
        "validation_vs_test_exact_p_low": float(stats.binomtest(fv, fv + ft, q, alternative="less").pvalue),
        "models_with_validation_fp_below_test": int(sum(a["fp"] < b["fp"] for a, b in zip(v, t, strict=True))),
        "validation_fn": fn_v, "test_fn": fn_t,
        "validation_vs_test_fn_exact_p_low": float(stats.binomtest(fn_v, fn_v + fn_t, qf, alternative="less").pvalue),
        "validation_recall": sum(x["tp"] for x in v) / sum(x["frauds"] for x in v),
        "test_recall": sum(x["tp"] for x in t) / sum(x["frauds"] for x in t),
        "fresh_recall": sum(x["tp"] for x in f) / sum(x["frauds"] for x in f),
        "tuned_cost_validation_vs_test": cost,
        "models_with_validation_cost_below_test": int(sum(a < b for a, b in cost)),
        "mean_cost_validation": sum(a for a, _ in cost) / len(cost),
        "mean_cost_test": sum(b for _, b in cost) / len(cost),
    }


def label_baseline_optimism(believed: float, true: float) -> dict:
    """What a label-based recall monitor does when its baseline recall is read off the split the threshold was tuned
    on. The label-delay study's exact test (label_delay.power, alpha = 1%) is run with the null recall set to the
    validation recall while the model's recall is, and stays, the unbiased test-split recall: the result is the
    probability of a recall-drop alarm although nothing changed. f = 390 / 31 frauds a day (one world)."""
    import label_delay as ld

    f = 390 / 31
    out = {"believed_recall_validation": believed, "true_recall_test": true, "frauds_per_day": f,
           "nominal_alpha": ld.ALPHA, "false_alarm_probability": {}}
    for name, h in (("every_miss_labelled", 1.0), ("random_audit_5pct", 0.05)):
        out["false_alarm_probability"][name] = {
            str(D): ld.power(D, f, h, h, r0=believed, r1=true) for D in (7, 14, 30, 90)}
        out["false_alarm_probability"][name + "|baseline_from_test"] = {
            str(D): ld.power(D, f, h, h, r0=true, r1=true) for D in (7, 14, 30, 90)}
    return out


def summarise():
    batches = {}
    for name, fname in (("first_batch_8001_8004", FIRST), ("replication_8005_8012", REPLICATION)):
        path = obs.RESULTS / fname
        if path.exists():
            batches[name] = json.loads(path.read_text())["models"]
    out = {name: batch_summary(models) for name, models in batches.items()}
    if len(batches) > 1:
        out["combined"] = batch_summary({f"{n}:{s}": r for n, ms in batches.items() for s, r in ms.items()})
    out["note"] = ("The hypothesis (validation below test = fresh) was formed on the first batch; the replication "
                   "batch is the out-of-sample test (pre-specified: validation_vs_test_exact_p_low < 0.05).")
    if "combined" in out:
        out["label_baseline_optimism"] = label_baseline_optimism(out["combined"]["validation_recall"],
                                                                 out["combined"]["test_recall"])
    (obs.RESULTS / SUMMARY).write_text(json.dumps(out, indent=1, default=float))
    for name, s in out.items():
        if isinstance(s, dict) and "validation_fp" in s:
            print(f"{name}: validation FP {s['validation_fp']} test FP {s['test_fp']} "
                  f"(expected at fresh rate {s['validation_fp_expected_at_fresh_rate']:.1f}); "
                  f"val/fresh x{s['validation_to_fresh_ratio']:.2f} "
                  f"(stratified p {s['validation_vs_fresh_stratified']['p_low']:.4f}), "
                  f"test/fresh x{s['test_to_fresh_ratio']:.2f} (p {s['test_vs_fresh_stratified']['p_low']:.3f}), "
                  f"val vs test exact p {s['validation_vs_test_exact_p_low']:.4f}; "
                  f"FN {s['validation_fn']} vs {s['test_fn']} (p {s['validation_vs_test_fn_exact_p_low']:.3f}); "
                  f"cost lower on validation in {s['models_with_validation_cost_below_test']} of {s['models']}")


def record():
    """Record the saved results (run after committing this script; the record stores the commit)."""
    from fraud_detection import tracking

    summary = json.loads((obs.RESULTS / SUMMARY).read_text())
    keys = ("validation_fp", "test_fp", "fresh_fp", "validation_fp_expected_at_fresh_rate",
            "test_fp_expected_at_fresh_rate", "validation_to_fresh_ratio", "test_to_fresh_ratio",
            "validation_to_test_ratio", "poisson_p_validation_low_fresh_rate_exact",
            "poisson_p_test_low_fresh_rate_exact", "validation_vs_test_exact_p_low",
            "models_with_validation_fp_below_test", "validation_fn", "test_fn", "validation_vs_test_fn_exact_p_low",
            "models_with_validation_cost_below_test", "mean_cost_validation", "mean_cost_test")
    for name, seeds, fname in (("threshold_tuning_winners_curse", SEEDS, FIRST),
                               ("threshold_tuning_winners_curse_replication", REPLICATION_SEEDS, REPLICATION)):
        batch = "first_batch_8001_8004" if fname == FIRST else "replication_8005_8012"
        if batch not in summary:
            continue
        s = summary[batch]
        metrics = {k: s[k] for k in keys}
        metrics["validation_vs_fresh_stratified_p_low"] = s["validation_vs_fresh_stratified"]["p_low"]
        metrics["test_vs_fresh_stratified_p_low"] = s["test_vs_fresh_stratified"]["p_low"]
        if fname == REPLICATION and "combined" in summary:
            metrics.update({f"combined_{k}": summary["combined"][k] for k in keys})
        d = json.loads((obs.RESULTS / fname).read_text())
        path = tracking.record(
            name, study="a07-observability", dataset="synthetic_paysim", data_paths=[],
            split=f"fresh worlds {seeds[0]}-{seeds[-1]}, each split 70/15/15 (stratified, seed 42) as fraud-data does",
            seeds=list(seeds), model="hist_gradient_boosting (clone of the shipped estimator, retrained per world)",
            config={"threshold": "evaluate.tune_threshold on each world's validation split",
                    "fresh": "next world in the list, day 0 out",
                    "pre_specified_test": "validation FP < own-test FP, one-sided exact binomial, alpha 0.05"
                    if fname == REPLICATION else "exploratory (the hypothesis was formed on this batch)"},
            metrics=metrics, runtime_s=d["runtime_s"],
            artifacts=[obs.RESULTS / fname, obs.RESULTS / SUMMARY],
            notes="Tests OBS-03's mechanism: are held-out test rows of the training world easier than fresh worlds "
                  "(same-world advantage), or is only the split the threshold was tuned on low (winner's curse)?")
        print(path)
    if "combined" in summary and "label_baseline_optimism" in summary:  # OBS-15
        c, lb = summary["combined"], summary["label_baseline_optimism"]
        rep = summary["replication_8005_8012"]
        metrics = {k: c[k] for k in ("validation_fn", "test_fn", "validation_vs_test_fn_exact_p_low",
                                     "validation_recall", "test_recall", "fresh_recall",
                                     "models_with_validation_cost_below_test", "mean_cost_validation",
                                     "mean_cost_test")}
        metrics.update({"replication_validation_fn": rep["validation_fn"], "replication_test_fn": rep["test_fn"],
                        "replication_validation_vs_test_fn_exact_p_low": rep["validation_vs_test_fn_exact_p_low"]})
        for name, by_days in lb["false_alarm_probability"].items():
            metrics.update({f"false_recall_drop_alarm|{name}|{d}d": p for d, p in by_days.items()})
        print(tracking.record(
            "recall_optimism_on_tuning_split", study="a07-observability", dataset="synthetic_paysim", data_paths=[],
            split="fresh worlds 8001-8012, each split 70/15/15 (stratified, seed 42) as fraud-data does",
            seeds=list(SEEDS + REPLICATION_SEEDS),
            model="hist_gradient_boosting (clone of the shipped estimator, retrained per world)",
            config={"threshold": "evaluate.tune_threshold on each world's validation split",
                    "status": "secondary endpoint: computed for the first batch before the replication ran, but only "
                              "the false-positive test was fixed in advance",
                    "label_test": "label_delay.power, alpha 1%, baseline recall = validation, true recall = test, "
                                  f"{lb['frauds_per_day']:.2f} frauds a day"},
            metrics=metrics, artifacts=[obs.RESULTS / SUMMARY],
            notes="OBS-15: recall at the tuned threshold is optimistic on the split the threshold was tuned on; a "
                  "label-based recall monitor with that baseline reports a drop that did not happen."))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--out", default=FIRST)
    ap.add_argument("--replication", action="store_true", help="worlds 8005-8012 into the replication file")
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    if a.record:
        record()
    elif a.summarise:
        summarise()
    elif a.replication:
        main(REPLICATION_SEEDS, REPLICATION)
    else:
        main(tuple(a.seeds), a.out)
