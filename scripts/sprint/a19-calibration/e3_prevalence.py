"""E3: prevalence (label) shift. Does 'flag when calibrated p >= 1/11' stay the right rule when the fraud rate
moves, and does a prior-shift correction repair it?

The evaluation population (30 fresh files) is re-weighted so that frauds count k times (k = 0.5, 1, 2, 5, 10):
exactly the population a pure label shift would produce (the score distribution within each class is unchanged).
Calibrators are the ones fitted on the shipped validation split. Rules compared, per calibrator:

  stale       flag when p >= 1/11, with the probabilities as fitted at 0.13%
  known       odds of p multiplied by the true prior ratio, then p' >= 1/11
  em          the ratio estimated without labels by Saerens' EM, on the whole shifted population (large-sample limit)
              and on 200 windows of 45,000 rows (what one would have in practice)
  raw_tuned   the validation-tuned raw-score threshold 0.6053 (prevalence-blind)
  oracle      the best raw-score threshold on the shifted population (a bound; uses its labels)

Run from the worktree root (about 3 minutes):
    $PY scripts/sprint/a19-calibration/e3_prevalence.py
Writes experiments/results/a19-calibration/e3_prevalence.json.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

KS = (0.5, 1.0, 2.0, 5.0, 10.0)
METHODS = ("isotonic", "platt", "beta", "prior")
N_BOOT, N_WINDOWS, WINDOW = 500, 200, 45_000


def weighted_em(p, w, pi_cal, n_iter=2000, tol=1e-12):
    pi = pi_cal
    for _ in range(n_iter):
        r = (pi / (1 - pi)) / (pi_cal / (1 - pi_cal))
        new = float(w @ lib.prior_shift(p, r) / w.sum())
        if abs(new - pi) < tol * max(pi, 1e-15):
            return new
        pi = new
    return pi


def main():
    t0 = time.time()
    b = lib.bundle()
    tc = lib.train_counts()
    s_val, y_val, _ = lib.shipped_split("val", b)
    cals = {m: lib.fit(m, s_val, y_val, tc) for m in METHODS}
    pi_cal = float(y_val.mean())
    pop = lib.Population.build(lib.EVAL_SEEDS, b, keep_frauds=False)
    s, y, draw, k_draws = pop.s, pop.y.astype(int), pop.draw, pop.n_draws
    W = lib.boot_weights(k_draws, N_BOOT, 3)
    P = {m: c.predict(s) for m, c in cals.items()}
    es, ey, ew = lib.compress(s, y)  # weighted stand-in, for the 200 window evaluations per cell
    Pc = {m: c.predict(es) for m, c in cals.items()}
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    pi0 = float(y.mean())
    rng = np.random.default_rng(33)
    res = {"config": {"ks": list(KS), "pi_calibration": pi_cal, "pi_population": pi0, "n_boot": N_BOOT,
                      "n_windows": N_WINDOWS, "window_rows": WINDOW, "eval_seeds": list(lib.EVAL_SEEDS)},
           "by_k": {}}
    for k in KS:
        w = np.where(y == 1, k, 1.0)
        pi_new = k * pi0 / (k * pi0 + 1 - pi0)
        true_ratio = (pi_new / (1 - pi_new)) / (pi_cal / (1 - pi_cal))
        oracle, oracle_thr = lib.oracle_cost(s, y, w)
        tuned = lib.per_draw_sums((s >= b["threshold"]).astype(float), y, draw, k_draws, t=0.5, w=w)
        entry = {"pi_new": pi_new, "true_odds_ratio_vs_calibration": true_ratio, "oracle_cost_per_45k": oracle,
                 "oracle_raw_threshold": oracle_thr,
                 "raw_tuned": {"cost_per_45k": lib.summarise(tuned)["cost_per_45k"],
                               "regret": lib.summarise(tuned)["cost_per_45k"] - oracle}, "methods": {}}
        # windows of 45,000 rows at the shifted prevalence, shared by every method
        windows = []
        for _ in range(N_WINDOWS):
            n1 = rng.binomial(WINDOW, pi_new)
            windows.append(np.r_[rng.choice(pos, n1), rng.choice(neg, WINDOW - n1)])
        sums_known = {}
        for m in METHODS:
            p = P[m]
            stale = lib.per_draw_sums(p, y, draw, k_draws, w=w)
            known = lib.per_draw_sums(lib.prior_shift(p, true_ratio), y, draw, k_draws, w=w)
            sums_known[m] = known
            pi_em = weighted_em(p, w, pi_cal)
            r_em = (pi_em / (1 - pi_em)) / (pi_cal / (1 - pi_cal))
            em = lib.per_draw_sums(lib.prior_shift(p, r_em), y, draw, k_draws, w=w)
            est_s, ci_s = lib.with_ci(stale, W)
            est_k, ci_k = lib.with_ci(known, W)
            est_e = lib.summarise(em)
            # finite windows: estimate the prior on the window, evaluate the corrected rule on the population
            pis, costs = [], []
            for idx in windows:
                pw = lib.em_prior(p[idx], pi_cal)
                pis.append(pw)
                rw = (pw / (1 - pw)) / (pi_cal / (1 - pi_cal))
                costs.append(lib.weighted_metrics(lib.prior_shift(Pc[m], rw), ey, np.where(ey == 1, k * ew, ew))
                             ["cost_per_45k"])
            pis = np.array(pis)
            costs = np.array(costs)
            # the corrected rule as a raw-score cut: p' >= t  <=>  p >= t_stale, where odds(t_stale) = odds(t) / ratio
            t_stale = lib.prior_shift(lib.T_BAYES, 1 / true_ratio)
            entry["methods"][m] = {
                "stale": {"cost_per_45k": est_s["cost_per_45k"], "ci95": ci_s["cost_per_45k"],
                          "regret": est_s["cost_per_45k"] - oracle,
                          "expected_over_observed": est_s["expected_over_observed"],
                          "self_predicted_cost_per_45k": est_s["expected_cost_per_45k"], "brier": est_s["brier"],
                          "recall": est_s["recall_at_bayes"], "fp_per_45k": est_s["fp_per_45k"]},
                "known_prior": {"cost_per_45k": est_k["cost_per_45k"], "ci95": ci_k["cost_per_45k"],
                                "regret": est_k["cost_per_45k"] - oracle,
                                "expected_over_observed": est_k["expected_over_observed"],
                                "self_predicted_cost_per_45k": est_k["expected_cost_per_45k"],
                                "brier": est_k["brier"], "recall": est_k["recall_at_bayes"],
                                "fp_per_45k": est_k["fp_per_45k"],
                                "raw_cut": cals[m].raw_cut(float(t_stale))},
                "em_population": {"pi_hat": pi_em, "pi_hat_over_true": pi_em / pi_new,
                                  "cost_per_45k": est_e["cost_per_45k"], "regret": est_e["cost_per_45k"] - oracle},
                "em_windows_45k": {"pi_hat_over_true_mean": float(np.mean(pis / pi_new)),
                                   "pi_hat_over_true_p05_p95": [float(np.percentile(pis / pi_new, 5)),
                                                                float(np.percentile(pis / pi_new, 95))],
                                   "cost_per_45k_mean": float(np.nanmean(costs)),
                                   "cost_per_45k_p05_p95": [float(np.nanpercentile(costs, 5)),
                                                                    float(np.nanpercentile(costs, 95))]},
            }
            e = entry["methods"][m]
            print(f"k={k:<4} {m:9s} stale {e['stale']['cost_per_45k']:7.1f} (regret {e['stale']['regret']:6.1f}, "
                  f"E/O {e['stale']['expected_over_observed']:.2f}) | known {e['known_prior']['cost_per_45k']:7.1f} "
                  f"(regret {e['known_prior']['regret']:5.1f}, raw cut {e['known_prior']['raw_cut']:.4f}) | "
                  f"EM pi/true {pi_em / pi_new:.3f} cost {est_e['cost_per_45k']:7.1f} | windows pi/true "
                  f"{np.mean(pis / pi_new):.3f} cost {np.nanmean(costs):7.1f}", flush=True)
        entry["known_prior_isotonic_minus_platt"] = lib.paired_ci(sums_known["isotonic"], sums_known["platt"], W,
                                                                  keys=("cost_per_45k", "brier", "logloss"))
        entry["known_prior_isotonic_minus_beta"] = lib.paired_ci(sums_known["isotonic"], sums_known["beta"], W,
                                                                 keys=("cost_per_45k", "brier", "logloss"))
        print(f"k={k:<4} oracle {oracle:.1f} at raw {oracle_thr:.4f}; raw tuned 0.6053: "
              f"{entry['raw_tuned']['cost_per_45k']:.1f}; isotonic - platt (known prior) "
              f"{entry['known_prior_isotonic_minus_platt']['cost_per_45k']}", flush=True)
        res["by_k"][str(k)] = entry
    res["runtime_s"] = time.time() - t0
    print("wrote", lib.write_json("e3_prevalence.json", res), f"{res['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
