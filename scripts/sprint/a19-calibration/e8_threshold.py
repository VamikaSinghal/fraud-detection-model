"""E8: the calibrated 'Bayes' rule as a threshold selector.

Isotonic regression's level set {p >= t} minimises c_fn * FN + c_fp * FP on the calibration set, so 'isotonic
p >= 1/11' and the validation-tuned raw threshold of `evaluate.tune_threshold` are the same rule on the rows they
were fitted on (tests/test_sprint_calibration.py pins this). Out of sample they can differ only through sklearn's
linear interpolation between knots. This script measures, over 180 calibration sets of 59 frauds (45,385 rows; the
shipped validation size) and 30 sets of 390 frauds:

  tuned      evaluate.tune_threshold on the raw score (what `fraud-evaluate` stores as bundle["threshold"])
  isotonic   isotonic p >= 1/11
  platt      Platt p >= 1/11
  beta       beta p >= 1/11
  oracle     best raw threshold on the evaluation population (a bound)

each scored on the evaluation population (30 fresh files): cost per 45,000 rows, regret, and the raw-score cut.
Paired differences resample pool files.

Run from the worktree root (about 3 minutes):
    $PY scripts/sprint/a19-calibration/e8_threshold.py
Writes experiments/results/a19-calibration/e8_threshold.json.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

from fraud_detection.evaluate import tune_threshold  # noqa: E402

SIZES = {59: 6, 390: 1}


def main():
    t0 = time.time()
    b = lib.bundle()
    tc = lib.train_counts()
    ev = lib.Population.build(lib.EVAL_SEEDS, b, keep_frauds=False)
    es, ey, ew = lib.compress(ev.s, ev.y)
    oracle, oracle_thr = lib.oracle_cost(ev.s, ev.y)
    del ev

    def cost_at(cut):
        return lib.weighted_metrics((es >= cut).astype(float), ey, ew, t=0.5)["cost_per_45k"]

    pool = lib.Population.build(lib.POOL_SEEDS, b, keep_frauds=False)
    starts = np.r_[0, np.cumsum(np.bincount(pool.draw, minlength=pool.n_draws))]
    rng = np.random.default_rng(88)
    res = {"oracle_cost_per_45k": oracle, "oracle_raw_threshold": oracle_thr,
           "shipped_tuned_threshold": {"cut": float(b["threshold"]), "cost_per_45k": cost_at(b["threshold"])},
           "sizes": {}}
    for n_fraud, per_file in SIZES.items():
        rows = []
        for d in range(pool.n_draws):
            sl = slice(starts[d], starts[d + 1])
            s_d, y_d = pool.s[sl], pool.y[sl]
            for idx in lib.stratified_chunks(y_d, rng, n_fraud, per_file):
                s_c, y_c = s_d[idx], y_d[idx].astype(int)
                thr, val_cost = tune_threshold(y_c, s_c)
                row = {"file": d, "tuned_cut": thr, "tuned_cost": cost_at(thr),
                       "tuned_in_sample_cost_per_45k": val_cost / len(y_c) * lib.TEST_ROWS}
                for m in ("isotonic", "platt", "beta"):
                    c = lib.fit(m, s_c, y_c, tc)
                    cut = c.raw_cut(lib.T_BAYES)
                    met = lib.weighted_metrics(c.predict(es), ey, ew)
                    row[f"{m}_cut"], row[f"{m}_cost"] = cut, met["cost_per_45k"]
                    row[f"{m}_self_predicted_cost"] = met["expected_cost_per_45k"]
                    in_s = lib.weighted_metrics(c.predict(s_c), y_c, np.ones(len(y_c)))
                    row[f"{m}_in_sample_cost_per_45k"] = in_s["cost_per_45k"]
                rows.append(row)
        files = np.array([r["file"] for r in rows])

        def col(k, rows=rows):
            return np.array([r[k] for r in rows], dtype=float)

        def stat(v):
            return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "p05": float(np.percentile(v, 5)),
                    "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95)), "max": float(v.max())}

        def paired(a, c, files=files):
            d = a - c
            uf = np.unique(files)
            rb = np.random.default_rng(9)
            reps = [np.mean(np.concatenate([d[files == f] for f in rb.choice(uf, len(uf))])) for _ in range(2000)]
            return {"mean": float(d.mean()),
                    "ci95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
                    "share_first_worse": float((d > 0).mean()), "share_equal": float((d == 0).mean())}

        out = {"n_sets": len(rows)}
        for m in ("tuned", "isotonic", "platt", "beta"):
            out[m] = {"cost_per_45k": stat(col(f"{m}_cost")), "regret": stat(col(f"{m}_cost") - oracle),
                      "raw_cut": stat(col(f"{m}_cut")),
                      "in_sample_cost_per_45k": stat(col(f"{m}_in_sample_cost_per_45k"))}
            if m != "tuned":
                out[m]["self_predicted_cost_per_45k"] = stat(col(f"{m}_self_predicted_cost"))
                out[m]["optimism_realised_minus_self_predicted"] = stat(col(f"{m}_cost")
                                                                        - col(f"{m}_self_predicted_cost"))
        out["optimism_in_sample"] = {m: paired(col(f"{m}_cost"), col(f"{m}_in_sample_cost_per_45k"))
                                     for m in ("tuned", "isotonic", "platt", "beta")}
        out["paired_cost"] = {"tuned_minus_isotonic": paired(col("tuned_cost"), col("isotonic_cost")),
                              "tuned_minus_platt": paired(col("tuned_cost"), col("platt_cost")),
                              "tuned_minus_beta": paired(col("tuned_cost"), col("beta_cost")),
                              "isotonic_minus_platt": paired(col("isotonic_cost"), col("platt_cost"))}
        out["tuned_vs_isotonic_in_sample_cost_equal_share"] = float(np.mean(
            np.isclose(col("tuned_in_sample_cost_per_45k"), col("isotonic_in_sample_cost_per_45k"))))
        out["abs_cut_difference_tuned_vs_isotonic"] = stat(np.abs(col("tuned_cut") - col("isotonic_cut")))
        res["sizes"][str(n_fraud)] = out
        print(f"\n{n_fraud} frauds, {len(rows)} sets; oracle {oracle:.2f} at {oracle_thr:.4f}")
        for m in ("tuned", "isotonic", "platt", "beta"):
            o = out[m]
            print(f"  {m:9s} cost {o['cost_per_45k']['mean']:.2f} (sd {o['cost_per_45k']['sd']:.2f}, p95 "
                  f"{o['cost_per_45k']['p95']:.1f}, max {o['cost_per_45k']['max']:.1f}) regret "
                  f"{o['regret']['mean']:.2f} cut {o['raw_cut']['mean']:.3f} [{o['raw_cut']['p05']:.3f}, "
                  f"{o['raw_cut']['p95']:.3f}] in-sample cost {o['in_sample_cost_per_45k']['mean']:.1f}", flush=True)
        print("  paired:", {k: (round(v["mean"], 2), np.round(v["ci95"], 2).tolist()) for k, v in
                            out["paired_cost"].items()})
        print("  optimism (population minus in-sample):", {k: (round(v["mean"], 1), np.round(v["ci95"], 1).tolist())
                                                           for k, v in out["optimism_in_sample"].items()})
        print("  tuned == isotonic in-sample cost in", out["tuned_vs_isotonic_in_sample_cost_equal_share"], "of sets")
    res["runtime_s"] = time.time() - t0
    print("wrote", lib.write_json("e8_threshold.json", res), f"{res['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
