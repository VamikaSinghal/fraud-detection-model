"""E4: adversarial drift. What do the calibrated probabilities say about frauds that were edited to evade?

Every fraud in the evaluation population is edited with one of the five attacks in `fraud_detection.adversarial`
(partial_drain, consistent_dest, small_amounts, split_transaction, combined) and re-scored by the shipped model;
legitimate rows are untouched. Calibrators are the ones fitted on the clean shipped validation split.

Reported per attack and calibrator: mean predicted probability among frauds, expected / observed frauds, Brier,
log loss, share of frauds given exactly p = 0 and below the review band's lower edge (0.0091: allowed without
review), share auto-blocked (p >= 0.9), cost of 'flag when p >= 1/11' against the best threshold the attacked
ranking still allows (regret = what stale calibration costs on top of the ranking loss), and the same calibrator
refitted on a validation split whose frauds received the same attack (what recalibration with labelled attacked
frauds would recover).

`split_transaction` turns one fraud into 2-5 rows, each labelled fraud, so its row-level prevalence is about 3.5
times higher; its numbers are per row, not per original fraud.

Run from the worktree root (about 4 minutes):
    $PY scripts/sprint/a19-calibration/e4_adversarial.py [--draws 30]
Writes experiments/results/a19-calibration/e4_adversarial.json.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

from fraud_detection import adversarial, config  # noqa: E402
from fraud_detection.features import proba  # noqa: E402

METHODS = ("raw", "prior", "platt", "beta", "isotonic")
BAND_LO = 0.0091
N_BOOT = 500


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=30)
    a = ap.parse_args()
    t0 = time.time()
    b = lib.bundle()
    tc = lib.train_counts()
    s_val, y_val, val = lib.shipped_split("val", b)
    cals = {m: lib.fit(m, s_val, y_val, tc) for m in METHODS}
    seeds = lib.EVAL_SEEDS[:a.draws]
    pop = lib.Population.build(seeds, b, keep_frauds=True)
    k = pop.n_draws
    W = lib.boot_weights(k, N_BOOT, 4)
    legit = pop.y == 0
    s_legit, d_legit = pop.s[legit], pop.draw[legit]
    print(f"population: {len(pop.y):,} rows, {int(pop.y.sum())} frauds, {time.time() - t0:.0f}s", flush=True)

    def scenario(s_fraud, d_fraud):
        s = np.r_[s_legit, s_fraud]
        y = np.r_[np.zeros(len(s_legit), dtype=int), np.ones(len(s_fraud), dtype=int)]
        return s, y, np.r_[d_legit, d_fraud]

    def evaluate(cal_set, s, y, d):
        oracle, oracle_thr = lib.oracle_cost(s, y)
        out = {"oracle_cost_per_45k": oracle, "oracle_raw_threshold": oracle_thr, "rows": int(len(y)),
               "fraud_rows": int(y.sum()), "methods": {}}
        f = y == 1
        for m, c in cal_set.items():
            p = c.predict(s)
            sums = lib.per_draw_sums(p, y, d, k)
            est, ci = lib.with_ci(sums, W)
            below = np.bincount(d[f], weights=(p[f] < BAND_LO).astype(float), minlength=k)
            n1 = np.bincount(d[f], minlength=k).astype(float)
            reps = [(w @ below) / (w @ n1) for w in W]
            keep = ("mean_p_fraud", "expected_over_observed", "brier", "logloss", "cost_per_45k",
                    "expected_cost_per_45k", "share_frauds_p0", "autoblock_recall", "recall_at_bayes", "fp_per_45k")
            out["methods"][m] = {
                **{q: est[q] for q in keep}, "regret_per_45k": est["cost_per_45k"] - oracle,
                "share_frauds_below_band": float(below.sum() / n1.sum()),
                "fraud_logloss_per_fraud": float(-np.log(np.clip(p[f], lib.EPS_LOGLOSS, 1)).mean()),
                "ci95": {**{q: ci[q] for q in ("mean_p_fraud", "expected_over_observed", "cost_per_45k", "brier",
                                               "logloss", "share_frauds_p0", "autoblock_recall")},
                         "share_frauds_below_band": [float(np.percentile(reps, 2.5)),
                                                     float(np.percentile(reps, 97.5))]}}
        return out

    res = {"config": {"eval_seeds": list(seeds), "band_lo": BAND_LO, "n_boot": N_BOOT, "methods": list(METHODS)},
           "scenarios": {}}
    s_f_clean = np.concatenate([pop.s[(pop.draw == i) & (pop.y == 1)] for i in range(k)])
    d_f_clean = np.concatenate([np.full(len(f), i) for i, f in enumerate(pop.frauds)])
    res["scenarios"]["clean"] = evaluate(cals, *scenario(s_f_clean, d_f_clean))
    val_frauds = val[val[config.TARGET] == 1]

    for name, fn in adversarial.ATTACKS.items():
        t1 = time.time()
        s_att, d_att = [], []
        for i, (seed, fr) in enumerate(zip(seeds, pop.frauds, strict=True)):
            attacked = fn(fr, np.random.default_rng(10_000 + seed))
            s_att.append(proba(b, attacked))
            d_att.append(np.full(len(attacked), i))
        s, y, d = scenario(np.concatenate(s_att), np.concatenate(d_att))
        entry = evaluate(cals, s, y, d)
        # recalibration with labelled attacked frauds: the same attack on the validation frauds
        val_att = fn(val_frauds, np.random.default_rng(77))
        s_val_att = np.r_[s_val[y_val == 0], proba(b, val_att)]
        y_val_att = np.r_[np.zeros(int((y_val == 0).sum()), dtype=int), np.ones(len(val_att), dtype=int)]
        recal = {m: lib.fit(m, s_val_att, y_val_att, tc) for m in ("platt", "beta", "isotonic")}
        entry["recalibrated_on_attacked_validation"] = evaluate(recal, s, y, d)["methods"]
        res["scenarios"][name] = entry
        for m in METHODS:
            e = entry["methods"][m]
            print(f"{name:17s} {m:9s} p|fraud {e['mean_p_fraud']:.3f} E/O {e['expected_over_observed']:.3f} "
                  f"logloss {e['logloss']:.5f} p=0 {e['share_frauds_p0']:.3f} <band {e['share_frauds_below_band']:.3f} "
                  f"auto-block {e['autoblock_recall']:.3f} cost {e['cost_per_45k']:.0f} "
                  f"(regret {e['regret_per_45k']:.0f}, self-predicted {e['expected_cost_per_45k']:.0f})", flush=True)
        for m, e in entry["recalibrated_on_attacked_validation"].items():
            print(f"{name:17s} recal {m:9s} E/O {e['expected_over_observed']:.3f} logloss {e['logloss']:.5f} "
                  f"cost {e['cost_per_45k']:.0f} (regret {e['regret_per_45k']:.0f})", flush=True)
        print(f"  [{name}: {time.time() - t1:.0f}s]", flush=True)
    for m in METHODS:
        e = res["scenarios"]["clean"]["methods"][m]
        print(f"{'clean':17s} {m:9s} p|fraud {e['mean_p_fraud']:.3f} E/O {e['expected_over_observed']:.3f} "
              f"logloss {e['logloss']:.5f} p=0 {e['share_frauds_p0']:.3f} <band {e['share_frauds_below_band']:.3f} "
              f"auto-block {e['autoblock_recall']:.3f} cost {e['cost_per_45k']:.0f}", flush=True)
    res["runtime_s"] = time.time() - t0
    print("wrote", lib.write_json("e4_adversarial.json", res), f"{res['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
