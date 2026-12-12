"""E5: temporal drift. Three questions, all on the shipped model.

The generator has no time trend: P(fraud | transaction) does not depend on the step, so there is no real concept
drift to find. What does change with time is (i) the cumulative account-history features (`dest_prior_txns`,
`dest_prior_amount` grow through the month) and (ii) the absolute time features `step` and `dayOfMonth` (audit
AUD-07), which leave the training range the day the model is deployed on a new month.

  a. Within the month: expected / observed frauds of the shipped calibrators by week of the evaluation population.
  b. Fit early, evaluate late: calibrators fitted on 59-fraud calibration sets from steps <= 372 against calibrators
     fitted on equally sized sets from steps > 372, both scored on the late half of the evaluation population
     (paired by pool file; 3 sets per half per file).
  c. Next month: the same evaluation files with `step` shifted by 744 hours (hourOfDay unchanged, dayOfMonth + 31,
     histories identical), scored by the shipped model and the shipped calibrators; paired by file with the
     unshifted scores. Label and feature distributions are otherwise identical, so every change is the model's
     reaction to an out-of-range time feature.

Run from the worktree root (about 4 minutes):
    $PY scripts/sprint/a19-calibration/e5_temporal.py
Writes experiments/results/a19-calibration/e5_temporal.json.
"""

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

METHODS = ("isotonic", "platt", "beta")
HALF = 372
N_BOOT = 1000
SHIFT_DRAWS = 15
BAND = (0.0091, 0.9)


def main():
    t0 = time.time()
    b = lib.bundle()
    tc = lib.train_counts()
    s_val, y_val, _ = lib.shipped_split("val", b)
    cals = {m: lib.fit(m, s_val, y_val, tc) for m in METHODS}
    ev = lib.Population.build(lib.EVAL_SEEDS, b, keep_frauds=False)
    k = ev.n_draws
    W = lib.boot_weights(k, N_BOOT, 5)
    res = {"config": {"half_step": HALF, "n_boot": N_BOOT, "shift_draws": SHIFT_DRAWS, "shift_hours": 744}}

    # a. within the month
    week = np.minimum(ev.cols["step"] // 168, 3)  # 4 blocks: 0-167, 168-335, 336-503, 504-743
    res["a_by_week"] = {}
    for m, c in cals.items():
        p = c.predict(ev.s)
        rows = []
        for wk in range(4):
            mask = week == wk
            est, ci = lib.with_ci(lib.per_draw_sums(p[mask], ev.y[mask], ev.draw[mask], k), W)
            rows.append({"week_block": wk, "rows": int(mask.sum()), "frauds": int(ev.y[mask].sum()),
                         "expected_over_observed": est["expected_over_observed"],
                         "ci95": ci["expected_over_observed"], "recall_at_bayes": est["recall_at_bayes"],
                         "recall_ci95": ci["recall_at_bayes"], "cost_per_45k": est["cost_per_45k"],
                         "cost_ci95": ci["cost_per_45k"], "mean_dest_prior_txns":
                             float(ev.cols["dest_prior_txns"][mask].mean())})
        # first block against last block, paired by file
        first, last = week == 0, week == 3
        sf = lib.per_draw_sums(p[first], ev.y[first], ev.draw[first], k)
        sl = lib.per_draw_sums(p[last], ev.y[last], ev.draw[last], k)
        d = [lib.summarise(sl, w)["expected_over_observed"] - lib.summarise(sf, w)["expected_over_observed"]
             for w in W]
        res["a_by_week"][m] = {"blocks": rows, "last_minus_first_expected_over_observed": {
            "delta": rows[3]["expected_over_observed"] - rows[0]["expected_over_observed"],
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}}
        print(f"a. {m:9s} E/O by week block: " + "  ".join(
            f"{r['expected_over_observed']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}]" for r in rows), flush=True)

    # b. fit early, evaluate late
    late = ev.cols["step"] > HALF
    es, ey, ew = lib.compress(ev.s[late], ev.y[late])
    oracle_late, _ = lib.oracle_cost(ev.s[late], ev.y[late])
    pool = lib.Population.build(lib.POOL_SEEDS, b, keep_frauds=False)
    rng = np.random.default_rng(55)
    recs = []
    for d_i in range(pool.n_draws):
        in_file = pool.draw == d_i
        halves = (("early", in_file & (pool.cols["step"] <= HALF)), ("late", in_file & (pool.cols["step"] > HALF)))
        for half, mask in halves:
            s_h, y_h = pool.s[mask], pool.y[mask]
            for j, idx in enumerate(lib.stratified_chunks(y_h, rng, 59, 3)):
                for m in METHODS:
                    c = lib.fit(m, s_h[idx], y_h[idx].astype(int), tc)
                    met = lib.weighted_metrics(c.predict(es), ey, ew)
                    recs.append((d_i, half, j, m, met["brier"], met["logloss"], met["cost_per_45k"],
                                 met["expected_over_observed"]))
    names = ("brier", "logloss", "cost_per_45k", "expected_over_observed")
    res["b_fit_early_eval_late"] = {"oracle_cost_late_per_45k": oracle_late, "sets_per_half_per_file": 3,
                                    "frauds_per_set": 59, "methods": {}}
    for m in METHODS:
        per_file = {h: np.array([[np.mean([r[4 + q] for r in recs if r[0] == f and r[1] == h and r[3] == m])
                                  for q in range(4)] for f in range(pool.n_draws)]) for h in ("early", "late")}
        diff = per_file["early"] - per_file["late"]  # files x metrics
        rb = np.random.default_rng(6)
        boots = np.array([diff[rb.integers(0, len(diff), len(diff))].mean(axis=0) for _ in range(2000)])
        res["b_fit_early_eval_late"]["methods"][m] = {
            n: {"fit_early": float(per_file["early"][:, q].mean()), "fit_late": float(per_file["late"][:, q].mean()),
                "early_minus_late": float(diff[:, q].mean()),
                "ci95": [float(np.percentile(boots[:, q], 2.5)), float(np.percentile(boots[:, q], 97.5))]}
            for q, n in enumerate(names)}
        e = res["b_fit_early_eval_late"]["methods"][m]
        print(f"b. {m:9s} " + "  ".join(f"{n}: early {e[n]['fit_early']:.6g} late {e[n]['fit_late']:.6g} "
                                         f"diff {e[n]['early_minus_late']:.3g} {np.round(e[n]['ci95'], 7)}"
                                         for n in names), flush=True)
    del pool

    # c. next month
    seeds = lib.EVAL_SEEDS[:SHIFT_DRAWS]
    base_mask = ev.draw < SHIFT_DRAWS
    base = ev.subset(base_mask)
    shifted = lib.Population.build(seeds, b, step_shift=744, keep_frauds=False)
    assert np.array_equal(base.y, shifted.y)
    Wc = lib.boot_weights(SHIFT_DRAWS, N_BOOT, 7)
    out = {"rows": int(len(base.y)), "frauds": int(base.y.sum()),
           "share_of_rows_whose_score_changed": float(np.mean(base.s != shifted.s)),
           "share_of_frauds_whose_score_changed": float(np.mean(base.s[base.y == 1] != shifted.s[base.y == 1])),
           "median_abs_logit_change_frauds": float(np.median(np.abs(
               lib.logit(base.s[base.y == 1]) - lib.logit(shifted.s[base.y == 1])))),
           "pr_auc": {}, "methods": {}}
    ap = {n: np.array([average_precision_score(pp.y[pp.draw == i], pp.s[pp.draw == i]) for i in range(SHIFT_DRAWS)])
          for n, pp in (("this_month", base), ("next_month", shifted))}
    dd = ap["next_month"] - ap["this_month"]
    rb = np.random.default_rng(8)
    bb = [dd[rb.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
    out["pr_auc"] = {"this_month_mean_per_file": float(ap["this_month"].mean()),
                     "next_month_mean_per_file": float(ap["next_month"].mean()), "delta": float(dd.mean()),
                     "ci95": [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))]}
    tuned = {n: lib.per_draw_sums((pp.s >= b["threshold"]).astype(float), pp.y, pp.draw, SHIFT_DRAWS, t=0.5)
             for n, pp in (("this", base), ("next", shifted))}
    out["raw_tuned_threshold"] = {
        "this_month": {q: lib.summarise(tuned["this"])[q] for q in ("cost_per_45k", "recall_at_bayes", "fp_per_45k")},
        "next_month": {q: lib.summarise(tuned["next"])[q] for q in ("cost_per_45k", "recall_at_bayes", "fp_per_45k")},
        "delta": lib.paired_ci(tuned["next"], tuned["this"], Wc, keys=("cost_per_45k", "recall_at_bayes"))}
    for m, c in cals.items():
        sums = {n: lib.per_draw_sums(c.predict(pp.s), pp.y, pp.draw, SHIFT_DRAWS)
                for n, pp in (("this", base), ("next", shifted))}
        keys = ("brier", "logloss", "cost_per_45k", "expected_over_observed", "mean_p_fraud", "recall_at_bayes",
                "fp_per_45k", "autoblock_recall", "share_frauds_p0")
        tw = {n: lib.three_way(c.predict(pp.s), pp.y, np.ones(len(pp.y)), BAND)
              for n, pp in (("this", base), ("next", shifted))}
        out["methods"][m] = {"this_month": {q: lib.summarise(sums["this"])[q] for q in keys},
                             "next_month": {q: lib.summarise(sums["next"])[q] for q in keys},
                             "next_minus_this": lib.paired_ci(sums["next"], sums["this"], Wc, keys=keys),
                             "three_way_shipped_band": tw}
        e = out["methods"][m]
        print(f"c. {m:9s} " + "  ".join(
            f"{q}: {e['this_month'][q]:.5g} -> {e['next_month'][q]:.5g} "
            f"{np.round(e['next_minus_this'][q]['ci95'], 6)}" for q in ("brier", "expected_over_observed",
                                                                       "cost_per_45k", "recall_at_bayes",
                                                                       "autoblock_recall")), flush=True)
        print(f"   three-way this {tw['this']}", flush=True)
        print(f"   three-way next {tw['next']}", flush=True)
    print("c. PR-AUC", out["pr_auc"], "raw tuned", out["raw_tuned_threshold"]["delta"], flush=True)
    # a different shift must give the same scores if only 'beyond the training range' matters
    one = lib.Population.build(seeds[:1], b, step_shift=744 * 6, keep_frauds=False)
    out["six_months_equals_one_month_on_first_file"] = bool(np.array_equal(one.s, shifted.s[shifted.draw == 0]))
    res["c_next_month"] = out
    res["runtime_s"] = time.time() - t0
    print("wrote", lib.write_json("e5_temporal.json", res), f"{res['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
