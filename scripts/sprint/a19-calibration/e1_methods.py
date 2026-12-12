"""E1: which calibrator is best for the shipped model, measured on a population instead of 58 test frauds?

Every calibrator is fitted once, on the shipped validation split (45,000 rows, 59 frauds), exactly as
`fraud-calibrate` fits the isotonic one. Each is then scored on

  - the shipped test split (58 frauds; row bootstrap, to connect with the published numbers), and
  - 30 fresh files from the same generator (9M rows, about 11,700 frauds; cluster bootstrap over files).

Metrics: Brier, log loss (clip 1e-6), calibration slope and calibration-in-the-large, mean predicted probability
among frauds and among legitimate rows, expected / observed frauds overall and in the top 10% / 1% / 0.1% of raw
scores, equal-mass ECE (all rows, and inside the top 1%), the repository's 15 equal-width-bin ECE, and realised
against self-predicted cost of the rule 'flag when p >= 1/11'. Differences from isotonic are paired.

Run from the worktree root (about 3 minutes, under 1.5 GB):
    $PY scripts/sprint/a19-calibration/e1_methods.py
Writes experiments/results/a19-calibration/e1_methods.json.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

from fraud_detection import calibration  # noqa: E402

N_BOOT = 1000


def evaluate(cals, s, y, draw, n_draws, W, label):
    out = {}
    oracle, oracle_thr = lib.oracle_cost(s, y)
    sums = {}
    top = {name: s >= np.quantile(s, q) for name, q in (("top10pct", 0.9), ("top1pct", 0.99), ("top0.1pct", 0.999))}
    for m, c in cals.items():
        p = c.predict(s)
        sums[m] = lib.per_draw_sums(p, y, draw, n_draws)
        est, ci = lib.with_ci(sums[m], W)
        si, si_ci = lib.slope_intercept(p, y, draw, n_draws, W[:200])
        ece, ece_ci = lib.adaptive_ece(p, y, draw, n_draws, W)
        ece1, ece1_ci = lib.adaptive_ece(p, y, draw, n_draws, W, mask=top["top1pct"])
        est.update(si)
        est.update({"ece_equal_mass_15": ece, "ece_equal_mass_15_top1pct": ece1,
                    "ece_equal_width_15_repo": calibration.expected_calibration_error(y, p),
                    "regret_vs_oracle_per_45k": est["cost_per_45k"] - oracle,
                    "raw_cut_at_bayes": c.raw_cut(lib.T_BAYES), "raw_cut_at_0.9": c.raw_cut(0.9),
                    "distinct_values": int(len(np.unique(p)))})
        ci.update(si_ci)
        ci.update({"ece_equal_mass_15": ece_ci, "ece_equal_mass_15_top1pct": ece1_ci})
        for name, mask in top.items():
            ts = lib.per_draw_sums(p[mask], y[mask], draw[mask], n_draws)
            te, tci = lib.with_ci(ts, W)
            est[f"expected_over_observed_{name}"] = te["expected_over_observed"]
            ci[f"expected_over_observed_{name}"] = tci["expected_over_observed"]
        out[m] = {"estimate": est, "ci95": ci, "params": c.params}
        print(f"[{label}] {m:12s} brier {est['brier']:.6f} logloss {est['logloss']:.5f} slope {est['slope']:.3f} "
              f"E/O {est['expected_over_observed']:.3f} p|fraud {est['mean_p_fraud']:.3f} "
              f"cost/45k {est['cost_per_45k']:.1f} (self-predicted {est['expected_cost_per_45k']:.1f}) "
              f"p0-frauds {est['share_frauds_p0']:.3f}", flush=True)
    paired = {m: lib.paired_ci(sums[m], sums["isotonic"], W) for m in cals if m != "isotonic"}
    paired["platt_minus_beta"] = lib.paired_ci(sums["platt"], sums["beta"], W)
    paired["platt_minus_prior"] = lib.paired_ci(sums["platt"], sums["prior"], W)
    return {"methods": out, "minus_isotonic": paired, "oracle_cost_per_45k": oracle,
            "oracle_raw_threshold": oracle_thr, "rows": int(len(y)), "frauds": int(y.sum()), "n_boot": int(len(W))}


def main():
    t0 = time.time()
    b = lib.bundle()
    tc = lib.train_counts()
    s_val, y_val, _ = lib.shipped_split("val", b)
    s_te, y_te, _ = lib.shipped_split("test", b)
    cals = lib.fit_all(s_val, y_val, tc)
    # the isotonic fit here must be the calibrator the bundle serves
    grid = np.linspace(0, 1, 100_001)
    same = bool(np.allclose(cals["isotonic"].predict(grid), b["calibrator"].predict(grid), atol=0, rtol=0))
    print("isotonic refit == served calibrator:", same)
    print({m: c.params for m, c in cals.items() if c.params})

    res = {"fit": {"split": "shipped validation", "rows": int(len(y_val)), "frauds": int(y_val.sum()),
                   "train_counts_n0_n1": list(tc), "isotonic_equals_served": same,
                   "tuned_raw_threshold": float(b["threshold"]),
                   "isotonic_knots": int(len(cals["isotonic"].iso.X_thresholds_)),
                   "isotonic_levels": int(len(np.unique(cals["isotonic"].iso.y_thresholds_)))},
           "config": {"eps_logloss": lib.EPS_LOGLOSS, "t_bayes": lib.T_BAYES, "c_fn": lib.C_FN, "c_fp": lib.C_FP,
                      "eval_seeds": list(lib.EVAL_SEEDS)}}

    # in-sample (validation) for the optimism of the self-predicted cost
    val_sums = {m: lib.summarise(lib.per_draw_sums(c.predict(s_val), y_val, np.zeros(len(y_val), dtype=int), 1))
                for m, c in cals.items()}
    res["validation_in_sample"] = val_sums

    # shipped test split: rows are the resampling unit; reuse the cluster machinery with one 'draw' per row block
    rng = np.random.default_rng(0)
    blocks = rng.integers(0, 200, len(y_te))  # 200 random blocks ~ a row bootstrap (Poisson-like), cheap
    res["shipped_test"] = evaluate(cals, s_te, y_te, blocks, 200, lib.boot_weights(200, N_BOOT, 1), "test")

    pop = lib.Population.build(lib.EVAL_SEEDS, b, keep_frauds=False, verbose=False)
    print(f"population: {len(pop.y):,} rows, {int(pop.y.sum())} frauds, {time.time() - t0:.0f}s", flush=True)
    res["population"] = evaluate(cals, pop.s, pop.y, pop.draw, pop.n_draws, lib.boot_weights(pop.n_draws, N_BOOT, 2),
                                 "population")
    res["runtime_s"] = time.time() - t0
    print("wrote", lib.write_json("e1_methods.json", res), f"{res['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
