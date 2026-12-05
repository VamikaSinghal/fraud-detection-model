"""E6: per-segment calibration on a population.

`fraud-fairness` reports calibration parity on the 58-fraud test split, where most groups hold a handful of frauds
or none. Here the same question is asked on 30 fresh files (9M rows, about 11,700 frauds). Two calibrator families:

  shipped     fitted on the shipped validation split (59 frauds): what is deployed, including its sampling error;
  large       fitted on 30 other fresh files (the pool, about 11,700 frauds): a near-noise-free map from score to
              probability. Whatever segment miscalibration remains under `large` cannot be fixed by any calibrator
              that looks only at the score.

Per segment group: rows, frauds, observed rate, expected / observed frauds with a cluster-bootstrap interval, and a
Holm-adjusted bootstrap p-value for E/O = 1 across all groups of that calibrator. Amount and balance bands use edges
from the shipped training split. Groups with fewer than 30 frauds are reported but not tested.

Run from the worktree root (about 3 minutes):
    $PY scripts/sprint/a19-calibration/e6_segments.py
Writes experiments/results/a19-calibration/e6_segments.json.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

from fraud_detection import config, stats  # noqa: E402

N_BOOT = 2000
MIN_FRAUDS = 30


def segments(pop, edges):
    c = pop.cols
    amount_band = np.searchsorted(edges["amount"], c["amount"], side="right")
    seg = {
        "type": (np.array(lib.TYPES)[c["type"]], None),
        "amount_quintile": (amount_band, [f"Q{i + 1}" for i in range(5)]),
        "week_block": (np.minimum(c["step"] // 168, 3), ["steps 0-167", "168-335", "336-503", "504-743"]),
        "hour": (np.minimum((c["step"] % 24) // 6, 3), ["00-05", "06-11", "12-17", "18-23"]),
        "dest_history": (np.searchsorted([1, 3], c["dest_prior_txns"], side="right"),
                         ["new destination", "1-2 prior", "3+ prior"]),
        "origin_emptied": (((c["newbalanceOrig"] == 0) & (c["oldbalanceOrg"] > 0)).astype(int), ["no", "yes"]),
        "origin_balance": ((c["oldbalanceOrg"] > edges["balance_median"]).astype(int),
                           ["at or below train median", "above train median"]),
    }
    return seg


def main():
    t0 = time.time()
    b = lib.bundle()
    tc = lib.train_counts()
    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet", columns=["amount", "oldbalanceOrg"])
    edges = {"amount": np.quantile(train["amount"].to_numpy(), [0.2, 0.4, 0.6, 0.8]),
             "balance_median": float(np.median(train["oldbalanceOrg"]))}
    s_val, y_val, _ = lib.shipped_split("val", b)
    cals = {f"shipped_{m}": lib.fit(m, s_val, y_val, tc) for m in ("isotonic", "platt", "beta")}
    pool = lib.Population.build(lib.POOL_SEEDS, b, keep_frauds=False)
    for m in ("isotonic", "platt", "beta"):
        cals[f"large_{m}"] = lib.fit(m, pool.s, pool.y.astype(int), tc)
    print("large-sample fits:", {k: c.params for k, c in cals.items() if c.params}, f"{time.time() - t0:.0f}s",
          flush=True)
    del pool
    ev = lib.Population.build(lib.EVAL_SEEDS, b, keep_frauds=False)
    k = ev.n_draws
    W = lib.boot_weights(k, N_BOOT, 9)
    seg = segments(ev, edges)
    res = {"config": {"n_boot": N_BOOT, "min_frauds_tested": MIN_FRAUDS, "amount_edges": list(edges["amount"]),
                      "balance_median": edges["balance_median"]}, "calibrators": {}}
    for cname, c in cals.items():
        p = c.predict(ev.s)
        overall, overall_ci = lib.with_ci(lib.per_draw_sums(p, ev.y, ev.draw, k), W)
        rows = []
        for sname, (codes, labels) in seg.items():
            for g in np.unique(codes):
                mask = codes == g
                n1 = int(ev.y[mask].sum())
                row = {"segment": sname, "group": str(g) if labels is None else labels[int(g)],
                       "rows": int(mask.sum()), "frauds": n1, "observed_rate": n1 / int(mask.sum()),
                       "mean_p": float(p[mask].mean())}
                if n1 >= MIN_FRAUDS:
                    sp = np.bincount(ev.draw[mask], weights=p[mask], minlength=k)
                    sy = np.bincount(ev.draw[mask], weights=ev.y[mask].astype(float), minlength=k)
                    reps = (W @ sp) / (W @ sy)
                    row["expected_over_observed"] = float(sp.sum() / sy.sum())
                    row["ci95"] = [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]
                    row["p_value"] = stats.bootstrap_p_value(np.log(reps), 0.0)
                    # cost of the Bayes rule inside the group, per 45,000 group rows
                    est = lib.summarise(lib.per_draw_sums(p[mask], ev.y[mask], ev.draw[mask], k))
                    row["recall_at_bayes"] = est["recall_at_bayes"]
                    row["fp_per_45k"] = est["fp_per_45k"]
                rows.append(row)
        tested = [r for r in rows if "p_value" in r]
        for r, adj in zip(tested, stats.holm([r["p_value"] for r in tested]), strict=True):
            r["p_holm"] = float(adj)
        res["calibrators"][cname] = {"overall_expected_over_observed": overall["expected_over_observed"],
                                     "overall_ci95": overall_ci["expected_over_observed"], "groups": rows}
        print(f"\n{cname}: overall E/O {overall['expected_over_observed']:.3f} "
              f"{np.round(overall_ci['expected_over_observed'], 3)}", flush=True)
        for r in rows:
            if "expected_over_observed" in r:
                flag = "*" if r["p_holm"] < 0.05 else " "
                print(f"  {r['segment']:16s} {r['group']:26s} frauds {r['frauds']:6d} E/O "
                      f"{r['expected_over_observed']:.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] holm "
                      f"{r['p_holm']:.3f}{flag}", flush=True)
            else:
                print(f"  {r['segment']:16s} {r['group']:26s} frauds {r['frauds']:6d} rows {r['rows']:8d} "
                      f"mean p {r['mean_p']:.2e} (not tested)", flush=True)
    res["runtime_s"] = time.time() - t0
    print("wrote", lib.write_json("e6_segments.json", res), f"{res['runtime_s']:.0f}s")


if __name__ == "__main__":
    main()
