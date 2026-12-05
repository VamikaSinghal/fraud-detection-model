"""E2: how much does a calibrator depend on which calibration set it happened to get, and on its size?

The shipped calibrator was fitted on one validation split with 59 frauds. Here every calibrator is refitted on many
calibration sets of 10 / 30 / 59 / 100 / 390 / 1,170 frauds at the natural prevalence (0.13%: 7,692 / 23,077 /
45,385 / 76,923 / 300,000 / 900,000 rows), drawn as disjoint stratified pieces of 30 fresh files (the pool), and
each fit is scored on the same evaluation population (30 other fresh files, 9M rows, about 11,700 frauds). The
model is the shipped one throughout, so the spread across calibration sets is calibrator variance only.

Per fit: Brier, log loss, cost of 'flag when p >= 1/11' per 45,000 rows and its regret against the best threshold
the ranking allows, share of frauds given p = 0, share of frauds auto-blocked at p >= 0.9, the raw-score cuts that
p >= 1/11 and p >= 0.9 correspond to, and the calibrated value at fixed raw scores. For the 59-fraud sets it also
re-runs the repository's band selection (calibration.selective_table + choose_band, 0.5% budget) on the calibration
set and scores the resulting three-way rule on the population.

Run from the worktree root (about 6 minutes, under 1.5 GB):
    $PY scripts/sprint/a19-calibration/e2_small_sets.py
Writes experiments/results/a19-calibration/e2_small_sets.json (summaries) and e2_small_sets_fits.csv (one row per
fit).
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

from fraud_detection import calibration  # noqa: E402

SIZES = {10: 6, 30: 6, 59: 6, 100: 3, 390: 1}  # frauds -> disjoint sets per pool file
PROBES = (0.5, 0.6053, 0.9, 0.99, 0.999, 0.9995)
REVIEW_BUDGET = 0.005
SHIPPED_BAND = (0.0091, 0.9)


def score_fit(c, es, ey, ew, oracle):
    p = c.predict(es)
    m = lib.weighted_metrics(p, ey, ew)
    row = {k: m[k] for k in ("brier", "logloss", "cost_per_45k", "expected_cost_per_45k", "expected_over_observed",
                             "mean_p_fraud", "share_frauds_p0", "autoblock_recall", "autoblock_fp_per_45k",
                             "recall_at_bayes", "fp_per_45k")}
    row["regret_per_45k"] = m["cost_per_45k"] - oracle
    row["raw_cut_bayes"] = c.raw_cut(lib.T_BAYES)
    row["raw_cut_0.9"] = c.raw_cut(0.9)
    for q, v in zip(PROBES, c.predict(np.array(PROBES)), strict=True):
        row[f"p_at_{q}"] = float(v)
    tw = lib.three_way(p, ey, ew, SHIPPED_BAND)
    row.update({f"shippedband_{k}": v for k, v in tw.items()})
    return row, p


def main():
    t0 = time.time()
    b = lib.bundle()
    tc = lib.train_counts()
    ev = lib.Population.build(lib.EVAL_SEEDS, b, keep_frauds=False)
    es, ey, ew = lib.compress(ev.s, ev.y)
    oracle, oracle_thr = lib.oracle_cost(ev.s, ev.y)
    print(f"eval: {len(ev.y):,} rows, {int(ev.y.sum())} frauds -> {len(es):,} weighted points; oracle cost/45k "
          f"{oracle:.2f} at raw {oracle_thr:.4f}; {time.time() - t0:.0f}s", flush=True)

    # the compression must not move the numbers: check on the calibrators fitted on the shipped validation split
    s_val, y_val, _ = lib.shipped_split("val", b)
    shipped = lib.fit_all(s_val, y_val, tc)
    check = {}
    for m, c in shipped.items():
        exact = lib.summarise(lib.per_draw_sums(c.predict(ev.s), ev.y, np.zeros(len(ev.y), dtype=np.int64), 1))
        approx = lib.weighted_metrics(c.predict(es), ey, ew)
        check[m] = max(abs(approx[k] - exact[k]) / max(abs(exact[k]), 1e-12)
                       for k in ("brier", "logloss", "cost_per_45k", "expected_over_observed"))
    print("max relative error of the compressed evaluation:", {k: f"{v:.1e}" for k, v in check.items()}, flush=True)
    shipped_rows = {m: score_fit(c, es, ey, ew, oracle)[0] for m, c in shipped.items()}
    rule_tuned = lib.weighted_metrics((es >= b["threshold"]).astype(float), ey, ew, t=0.5)
    del ev

    rows = []
    pool = lib.Population.build(lib.POOL_SEEDS, b, keep_frauds=False)
    print(f"pool: {len(pool.y):,} rows, {int(pool.y.sum())} frauds; {time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(19)
    starts = np.r_[0, np.cumsum(np.bincount(pool.draw, minlength=pool.n_draws))]
    for n_fraud, per_file in SIZES.items():
        for d in range(pool.n_draws):
            sl = slice(starts[d], starts[d + 1])
            s_d, y_d = pool.s[sl], pool.y[sl]
            for j, idx in enumerate(lib.stratified_chunks(y_d, rng, n_fraud, per_file)):
                s_c, y_c = s_d[idx], y_d[idx].astype(int)
                for m in lib.METHODS:
                    c = lib.fit(m, s_c, y_c, tc)
                    row, p_ev = score_fit(c, es, ey, ew, oracle)
                    row.update({"n_fraud": n_fraud, "rows": len(idx), "file": int(pool.seeds[d]), "set": j,
                                "method": m, **{f"param_{k}": v for k, v in c.params.items()}})
                    if m == "isotonic":
                        row["iso_levels"] = int(len(np.unique(c.iso.y_thresholds_)))
                    if n_fraud == 59 and m in ("isotonic", "platt", "beta"):
                        # the repository's own band selection, on this calibration set
                        band = calibration.choose_band(
                            calibration.selective_table(y_c, c.predict(s_c), lib.T_BAYES), REVIEW_BUDGET)
                        row["band_lo"], row["band_hi"] = float(band.lo), float(band.hi)
                        row.update({f"ownband_{k}": v
                                    for k, v in lib.three_way(p_ev, ey, ew, (band.lo, band.hi)).items()})
                    rows.append(row)
        print(f"n_fraud {n_fraud}: done, {time.time() - t0:.0f}s", flush=True)

    # 1,170 frauds: three pool files together (10 sets)
    for g in range(pool.n_draws // 3):
        sl = slice(starts[3 * g], starts[3 * g + 3])
        s_c, y_c = pool.s[sl], pool.y[sl].astype(int)
        for m in lib.METHODS:
            c = lib.fit(m, s_c, y_c, tc)
            row, _ = score_fit(c, es, ey, ew, oracle)
            row.update({"n_fraud": int(y_c.sum()), "rows": len(y_c), "file": int(pool.seeds[3 * g]), "set": 0,
                        "method": m, **{f"param_{k}": v for k, v in c.params.items()}})
            if m == "isotonic":
                row["iso_levels"] = int(len(np.unique(c.iso.y_thresholds_)))
            rows.append(row)
    fits = pd.DataFrame(rows)
    fits["size"] = np.where(fits.n_fraud > 1000, 1170, fits.n_fraud)
    lib.RESULTS.mkdir(parents=True, exist_ok=True)
    fits.to_csv(lib.RESULTS / "e2_small_sets_fits.csv", index=False, float_format="%.8g")

    def q(v):
        v = np.asarray(v, dtype=float)
        v = v[~np.isnan(v)]
        return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                "p05": float(np.percentile(v, 5)), "p50": float(np.percentile(v, 50)),
                "p95": float(np.percentile(v, 95)), "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}

    keys = [c for c in fits.columns if c not in ("n_fraud", "rows", "file", "set", "method", "size")]
    summary = {}
    for (size, m), g in fits.groupby(["size", "method"]):
        summary.setdefault(str(int(size)), {})[m] = {k: q(g[k]) for k in keys if g[k].notna().any()}
    # paired contrasts on the same calibration sets
    paired = {}
    for size, g in fits.groupby("size"):
        wide = g.pivot_table(index=["file", "set"], columns="method",
                             values=["brier", "logloss", "cost_per_45k"])
        out = {}
        for other in ("platt", "beta", "prior", "bias"):
            for k in ("brier", "logloss", "cost_per_45k"):
                d = (wide[k]["isotonic"] - wide[k][other]).to_numpy()
                # sets from one file are not independent: resample files
                files = wide.index.get_level_values("file").to_numpy()
                uf = np.unique(files)
                rb = np.random.default_rng(5)
                reps = []
                for _ in range(2000):
                    pick = rb.choice(uf, len(uf))
                    reps.append(np.mean(np.concatenate([d[files == f] for f in pick])))
                out[f"isotonic_minus_{other}.{k}"] = {
                    "mean": float(d.mean()),
                    "ci95": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
                    "share_sets_isotonic_worse": float((d > 0).mean()), "n_sets": int(len(d))}
        paired[str(int(size))] = out

    res = {"config": {"sizes": {**SIZES, 1170: "3 files pooled"}, "pool_seeds": list(lib.POOL_SEEDS),
                      "eval_seeds": list(lib.EVAL_SEEDS), "review_budget": REVIEW_BUDGET,
                      "shipped_band": list(SHIPPED_BAND), "probes": list(PROBES)},
           "eval": {"oracle_cost_per_45k": oracle, "oracle_raw_threshold": oracle_thr,
                    "tuned_raw_threshold_rule": {k: rule_tuned[k] for k in ("cost_per_45k", "recall_at_bayes",
                                                                           "fp_per_45k")},
                    "compression_max_rel_error": check},
           "shipped_calibrators_on_population": shipped_rows, "summary": summary, "paired": paired,
           "runtime_s": time.time() - t0}
    print("wrote", lib.write_json("e2_small_sets.json", res), f"{res['runtime_s']:.0f}s")
    show = fits.groupby(["size", "method"])[["brier", "logloss", "cost_per_45k", "share_frauds_p0",
                                              "autoblock_recall", "raw_cut_bayes"]].agg(["mean", "std"])
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.5g}".format):
        print(show)


if __name__ == "__main__":
    main()
