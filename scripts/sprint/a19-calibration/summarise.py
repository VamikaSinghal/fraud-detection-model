"""Print the tables of docs/calibration_research.md from the result files (no experiment is run).

    $PY scripts/sprint/a19-calibration/summarise.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

R = lib.RESULTS


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def f(x, d=3):
    return f"{x:.{d}f}"


def ci(c, d=3, scale=1.0):
    return f"[{c[0] * scale:.{d}f}, {c[1] * scale:.{d}f}]"


def e1():
    r = load("e1_methods.json")
    if not r:
        return
    for part in ("shipped_test", "population"):
        P = r[part]
        print(f"\n## E1 {part}: {P['rows']:,} rows, {P['frauds']} frauds; oracle cost/45k "
              f"{P['oracle_cost_per_45k']:.1f} at raw {P['oracle_raw_threshold']:.3f}")
        print("| method | Brier x1e6 | log loss x1e3 | slope | E/O | E/O top 1% | mean p frauds | ECE top 1% | "
              "cost/45k | self-predicted | frauds p=0 | auto-block recall |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for m, v in P["methods"].items():
            e, c = v["estimate"], v["ci95"]
            print(f"| {m} | {e['brier'] * 1e6:.0f} {ci(c['brier'], 0, 1e6)} | {e['logloss'] * 1e3:.3f} "
                  f"{ci(c['logloss'], 3, 1e3)} | {f(e['slope'], 2)} {ci(c['slope'], 2)} | "
                  f"{f(e['expected_over_observed'])} {ci(c['expected_over_observed'])} | "
                  f"{f(e['expected_over_observed_top1pct'])} | {f(e['mean_p_fraud'])} | "
                  f"{f(e['ece_equal_mass_15_top1pct'], 4)} {ci(c['ece_equal_mass_15_top1pct'], 4)} | "
                  f"{f(e['cost_per_45k'], 1)} {ci(c['cost_per_45k'], 1)} | {f(e['expected_cost_per_45k'], 1)} | "
                  f"{e['share_frauds_p0']:.2%} | {f(e['autoblock_recall'])} |")
        print("paired, method minus isotonic:")
        for m, d in P["minus_isotonic"].items():
            print(f"  {m:18s} Brier {d['brier']['delta'] * 1e6:+.1f} {ci(d['brier']['ci95'], 1, 1e6)} e-6; log loss "
                  f"{d['logloss']['delta'] * 1e3:+.3f} {ci(d['logloss']['ci95'], 3, 1e3)} e-3; cost "
                  f"{d['cost_per_45k']['delta']:+.2f} {ci(d['cost_per_45k']['ci95'], 2)}")


def e2():
    r = load("e2_small_sets.json")
    if not r:
        return
    print("\n## E2 calibration-set size (mean [5%, 95%] over calibration sets; population metrics)")
    print("| frauds | sets | method | Brier x1e6 | log loss x1e3 | cost/45k (max) | E/O | frauds p=0 (max) | "
          "auto-block recall | raw cut of p>=1/11 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for size, by in r["summary"].items():
        for m in ("isotonic", "platt", "beta", "bias"):
            v = by[m]

            def cell(k, d=3, s=1.0, v=v):
                return f"{v[k]['mean'] * s:.{d}f} [{v[k]['p05'] * s:.{d}f}, {v[k]['p95'] * s:.{d}f}]"

            print(f"| {size} | {v['brier']['n']} | {m} | {cell('brier', 0, 1e6)} | {cell('logloss', 2, 1e3)} | "
                  f"{cell('cost_per_45k', 1)} ({v['cost_per_45k']['max']:.0f}) | {cell('expected_over_observed', 2)} | "
                  f"{v['share_frauds_p0']['mean']:.1%} ({v['share_frauds_p0']['max']:.0%}) | "
                  f"{cell('autoblock_recall', 2)} | {cell('raw_cut_bayes', 2)} |")
    print("\npaired isotonic minus other (mean [95% CI over pool files], share of sets where isotonic is worse):")
    for size, d in r["paired"].items():
        for k, v in d.items():
            if "platt" in k or "beta" in k:
                s = 1e6 if k.endswith("brier") else 1e3 if k.endswith("logloss") else 1.0
                print(f"  {size:>5} {k:34s} {v['mean'] * s:+.2f} {ci(v['ci95'], 2, s)}  worse in "
                      f"{v['share_sets_isotonic_worse']:.0%} of {v['n_sets']}")
    fits = pd.read_csv(R / "e2_small_sets_fits.csv")
    print("\nlog loss x1e3, isotonic minus Platt on the same calibration sets: the gap, the part that is isotonic's "
          "exact-zero frauds priced at the clip, and what is left (mean; share of sets where what is left is > 0; "
          "the gap if a zero were priced at the square root of the clip):")
    for size, g in fits.groupby("size"):
        key = ["file", "set"]
        iso = g[g.method == "isotonic"].set_index(key)
        platt = g[g.method == "platt"].set_index(key).reindex(iso.index)
        gap = iso.logloss - platt.logloss
        zero = lib.zero_fraud_logloss(iso.share_frauds_p0)
        print(f"  {size:>5} gap {gap.mean() * 1e3:+.3f}  zero-fraud part {zero.mean() * 1e3:.3f}  left "
              f"{(gap - zero).mean() * 1e3:+.3f} (> 0 in {((gap - zero) > 0).mean():.0%} of {len(gap)})  "
              f"at clip {lib.EPS_LOGLOSS ** 0.5:.0e}: {(gap - zero / 2).mean() * 1e3:+.3f}")
    s59 = fits[fits["size"] == 59]
    print("\nwhere the shipped fit sits among the 180 calibration sets of 59 frauds (share of sets at or below):")
    for m in ("isotonic", "platt"):
        for k in ("brier", "logloss", "cost_per_45k", "expected_over_observed", "autoblock_recall", "raw_cut_bayes",
                  "shippedband_review_rows_per_45k"):
            v = s59[s59.method == m][k].to_numpy()
            x = r["shipped_calibrators_on_population"][m][k]
            print(f"  {m:9s} {k:32s} shipped {x:.5g}  percentile {np.mean(v <= x):.0%}")
    print("\n59 frauds: three-way outcome on the population (mean, sd, [5%, 95%], min-max)")
    for m in ("isotonic", "platt", "beta"):
        g = s59[s59.method == m]
        for k in ("shippedband_fraud_blocked", "shippedband_fraud_review", "shippedband_fraud_allowed",
                  "shippedband_review_rows_per_45k", "shippedband_legit_blocked_per_45k", "ownband_fraud_blocked",
                  "ownband_fraud_allowed", "ownband_review_rows_per_45k", "ownband_legit_blocked_per_45k",
                  "p_at_0.6053", "p_at_0.9", "p_at_0.99", "p_at_0.999", "raw_cut_0.9"):
            v = g[k].dropna().to_numpy()
            print(f"  {m:9s} {k:34s} {v.mean():.4g} sd {v.std(ddof=1):.3g} [{np.percentile(v, 5):.4g}, "
                  f"{np.percentile(v, 95):.4g}] {v.min():.4g}-{v.max():.4g}")
        print(f"  {m:9s} bands chosen: "
              f"{g.groupby(['band_lo', 'band_hi']).size().sort_values(ascending=False).head(6).to_dict()}")
    rr = s59[s59.method == "isotonic"].shippedband_review_rate
    print(f"\n59 frauds, isotonic, share of rows reviewed under the served band: 5%-95% "
          f"{rr.quantile(0.05):.2%} to {rr.quantile(0.95):.2%}; range {rr.min():.2%} to {rr.max():.2%}")
    iso = fits[fits.method == "isotonic"]
    print("\nisotonic levels by size:", iso.groupby("size").iso_levels.agg(["mean", "min", "max"]).round(1).to_dict())
    # precision of the auto-block region across sets
    for m in ("isotonic", "platt"):
        g = s59[s59.method == m]
        tp = g.autoblock_recall * 58.5
        prec = tp / (tp + g.autoblock_fp_per_45k)
        print(f"  {m}: realised precision of p >= 0.9 across 59-fraud sets: mean {prec.mean():.3f}, 5% "
              f"{prec.quantile(0.05):.3f}, min {prec.min():.3f}; share of sets below 0.9: {(prec < 0.9).mean():.0%}")


def e3():
    r = load("e3_prevalence.json")
    if not r:
        return
    print("\n## E3 prevalence shift (cost per 45,000 rows; regret against the oracle threshold)")
    print("| k | fraud rate | oracle | raw 0.6053 | method | stale | stale E/O | known prior | EM (population) | "
          "EM pi/true | EM 45k windows: pi/true [5%, 95%] | cost |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, e in r["by_k"].items():
        for m, v in e["methods"].items():
            w = v["em_windows_45k"]
            print(f"| {k} | {e['pi_new']:.3%} | {e['oracle_cost_per_45k']:.1f} | {e['raw_tuned']['cost_per_45k']:.1f} "
                  f"| {m} | {v['stale']['cost_per_45k']:.1f} (+{v['stale']['regret']:.1f}) | "
                  f"{v['stale']['expected_over_observed']:.2f} | {v['known_prior']['cost_per_45k']:.1f} "
                  f"(+{v['known_prior']['regret']:.1f}) | {v['em_population']['cost_per_45k']:.1f} "
                  f"(+{v['em_population']['regret']:.1f}) | {v['em_population']['pi_hat_over_true']:.2f} | "
                  f"{w['pi_hat_over_true_mean']:.2f} {ci(w['pi_hat_over_true_p05_p95'], 2)} | "
                  f"{w['cost_per_45k_mean']:.1f} {ci(w['cost_per_45k_p05_p95'], 1)} |")
        for name in ("known_prior_isotonic_minus_platt", "known_prior_isotonic_minus_beta"):
            d = e[name]["cost_per_45k"]
            print(f"  k={k} {name}: cost {d['delta']:+.2f} {ci(d['ci95'], 2)}")


def e4():
    r = load("e4_adversarial.json")
    if not r:
        return
    print("\n## E4 adversarial drift")
    print("| scenario | oracle cost | method | mean p frauds | E/O | frauds p=0 | frauds below band | auto-block | "
          "log loss x1e3 | cost/45k | regret | self-predicted |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, e in r["scenarios"].items():
        for m, v in e["methods"].items():
            print(f"| {name} | {e['oracle_cost_per_45k']:.0f} | {m} | {v['mean_p_fraud']:.3f} | "
                  f"{v['expected_over_observed']:.2f} | {v['share_frauds_p0']:.1%} | "
                  f"{v['share_frauds_below_band']:.1%} {ci(v['ci95']['share_frauds_below_band'], 3)} | "
                  f"{v['autoblock_recall']:.3f} | {v['logloss'] * 1e3:.2f} | {v['cost_per_45k']:.0f} | "
                  f"{v['regret_per_45k']:.0f} | {v['expected_cost_per_45k']:.0f} |")
        for m, v in e.get("recalibrated_on_attacked_validation", {}).items():
            print(f"| {name} | | recalibrated {m} | {v['mean_p_fraud']:.3f} | {v['expected_over_observed']:.2f} | "
                  f"{v['share_frauds_p0']:.1%} | {v['share_frauds_below_band']:.1%} | {v['autoblock_recall']:.3f} | "
                  f"{v['logloss'] * 1e3:.2f} | {v['cost_per_45k']:.0f} | {v['regret_per_45k']:.0f} | "
                  f"{v['expected_cost_per_45k']:.0f} |")


def e5():
    r = load("e5_temporal.json")
    if not r:
        return
    print("\n## E5 temporal")
    for m, v in r["a_by_week"].items():
        print(f"a. {m}: " + "; ".join(f"block {b['week_block']}: E/O {b['expected_over_observed']:.3f} "
                                      f"{ci(b['ci95'])} cost {b['cost_per_45k']:.1f}" for b in v["blocks"]),
              "| last - first", f(v["last_minus_first_expected_over_observed"]["delta"]),
              ci(v["last_minus_first_expected_over_observed"]["ci95"]))
    for m, v in r["b_fit_early_eval_late"]["methods"].items():
        print(f"b. {m}: " + "; ".join(f"{k}: early {x['fit_early']:.6g}, late {x['fit_late']:.6g}, diff "
                                      f"{x['early_minus_late']:.3g} [{x['ci95'][0]:.3g}, {x['ci95'][1]:.3g}]"
                                      for k, x in v.items()))
    c = r["c_next_month"]
    print("c. rows", c["rows"], "frauds", c["frauds"], "score changed: rows",
          f"{c['share_of_rows_whose_score_changed']:.1%}", "frauds",
          f"{c['share_of_frauds_whose_score_changed']:.1%}", "PR-AUC", c["pr_auc"])
    print("   raw tuned:", c["raw_tuned_threshold"])
    for m, v in c["methods"].items():
        print(f"   {m}: " + "; ".join(f"{k}: {v['this_month'][k]:.5g} -> {v['next_month'][k]:.5g} "
                                      f"[{v['next_minus_this'][k]['ci95'][0]:.3g}, "
                                      f"{v['next_minus_this'][k]['ci95'][1]:.3g}]" for k in v["this_month"]))
        print("      three-way this:", {k: round(x, 4) for k, x in v["three_way_shipped_band"]["this"].items()})
        print("      three-way next:", {k: round(x, 4) for k, x in v["three_way_shipped_band"]["next"].items()})
    print("   six months == one month:", c["six_months_equals_one_month_on_first_file"])


def e6():
    r = load("e6_segments.json")
    if not r:
        return
    print("\n## E6 segments (E/O with 95% CI; * Holm < 0.05)")
    cals = r["calibrators"]
    names = list(cals)
    print("overall:", {n: (round(cals[n]["overall_expected_over_observed"], 3),
                           [round(x, 3) for x in cals[n]["overall_ci95"]]) for n in names})
    groups = [(g["segment"], g["group"]) for g in cals[names[0]]["groups"]]
    print("| segment | group | frauds | " + " | ".join(names) + " |")
    print("|---|---|---|" + "---|" * len(names))
    for i, (s, g) in enumerate(groups):
        row = cals[names[0]]["groups"][i]
        cells = []
        for n in names:
            x = cals[n]["groups"][i]
            cells.append(f"{x['expected_over_observed']:.2f} {ci(x['ci95'], 2)}{'*' if x['p_holm'] < 0.05 else ''}"
                         if "expected_over_observed" in x else f"- (mean p {x['mean_p']:.1e})")
        print(f"| {s} | {g} | {row['frauds']} | " + " | ".join(cells) + " |")


def e7():
    r = load("e7_retrained.json")
    if not r:
        return
    print("\n## E7 retrained models:", [(x["file"], x["n_iter"], round(x["pr_auc_population"], 3),
                                        x["n_iter_unweighted"], round(x["pr_auc_population_unweighted"], 3))
                                       for x in r["replicates"]])
    print("| fit | Brier x1e6 | log loss x1e3 | E/O [min, max] | cost/45k | regret |")
    print("|---|---|---|---|---|---|")
    for n, v in r["summary"].items():
        print(f"| {n} | {v['brier']['mean'] * 1e6:.0f} [{v['brier']['min'] * 1e6:.0f}, "
              f"{v['brier']['max'] * 1e6:.0f}] | "
              f"{v['logloss']['mean'] * 1e3:.3f} | {v['expected_over_observed']['mean']:.3f} "
              f"[{v['expected_over_observed']['min']:.3f}, {v['expected_over_observed']['max']:.3f}] | "
              f"{v['cost_per_45k']['mean']:.1f} [{v['cost_per_45k']['min']:.1f}, {v['cost_per_45k']['max']:.1f}] | "
              f"{v['regret_per_45k']['mean']:.1f} |")
    for n, v in r["paired_per_replicate"].items():
        print(f"  {n}: Brier e-6 {np.round(np.array(v['brier']) * 1e6, 1).tolist()}, log loss e-3 "
              f"{np.round(np.array(v['logloss']) * 1e3, 3).tolist()}, cost {np.round(v['cost_per_45k'], 1).tolist()}")
    zero = [float(lib.zero_fraud_logloss(x["fits"]["val.isotonic"]["share_frauds_p0"])) for x in r["replicates"]]
    print(f"  val.isotonic: part of its log loss that is exact-zero frauds at the clip, e-3 "
          f"{np.round(np.array(zero) * 1e3, 3).tolist()}")


def e8():
    r = load("e8_threshold.json")
    if not r:
        return
    print("\n## E8 threshold selection; oracle", round(r["oracle_cost_per_45k"], 2), "shipped tuned threshold:",
          r["shipped_tuned_threshold"])
    for size, o in r["sizes"].items():
        print(f"{size} frauds, {o['n_sets']} sets")
        for m in ("tuned", "isotonic", "platt", "beta"):
            v = o[m]
            print(f"  {m:9s} cost {v['cost_per_45k']['mean']:.2f} sd {v['cost_per_45k']['sd']:.2f} p95 "
                  f"{v['cost_per_45k']['p95']:.1f} max {v['cost_per_45k']['max']:.1f}; regret "
                  f"{v['regret']['mean']:.2f}; cut {v['raw_cut']['mean']:.3f} sd {v['raw_cut']['sd']:.3f} "
                  f"[{v['raw_cut']['p05']:.3f}, {v['raw_cut']['p95']:.3f}]; in-sample cost "
                  f"{v['in_sample_cost_per_45k']['mean']:.1f}")
        print("  paired:", {k: (round(v["mean"], 2), [round(x, 2) for x in v["ci95"]], round(v["share_first_worse"], 2),
                                round(v["share_equal"], 2)) for k, v in o["paired_cost"].items()})
        print("  optimism:", {k: (round(v["mean"], 1), [round(x, 1) for x in v["ci95"]])
                              for k, v in o["optimism_in_sample"].items()})
        print("  tuned == isotonic in-sample:", o["tuned_vs_isotonic_in_sample_cost_equal_share"],
              "|cut difference|:", {k: round(x, 4) for k, x in o["abs_cut_difference_tuned_vs_isotonic"].items()})


def verification():
    """The figures the document quotes as "independent verification", recomputed from the verifier's raw output.

    `independent_verification/verify_a19.py` is the verifier's own script (it does not import lib.py; fresh seeds;
    an unsmoothed Platt fit) and `verify_a19.json` what it wrote. Means are exact. The verifier's report does not say
    how its intervals were computed; the ones printed here are a percentile bootstrap over its 10 pool files and
    come out a little narrower than the ones it reported."""
    r = load("independent_verification/verify_a19.json")
    if not r:
        return
    sets = r["sets"]
    files = np.array([x["file"] for x in sets])
    uniq = np.unique(files)
    W = lib.boot_weights(len(uniq), 2000, seed=0)

    def col(fn):
        return np.array([fn(x) for x in sets], dtype=float)

    def line(label, x, scale=1.0, d=2):
        per_file = np.array([x[files == u].mean() for u in uniq])
        b = W @ per_file / len(uniq)
        print(f"  {label:58s} {x.mean() * scale:+.{d}f} [{np.percentile(b, 2.5) * scale:.{d}f}, "
              f"{np.percentile(b, 97.5) * scale:.{d}f}]  > 0 in {(x > 0).sum()} of {len(x)}")

    ev = r["eval"]
    print(f"\n## Independent verification: {ev['rows']:,} fresh rows, {ev['frauds']} frauds; {len(sets)} calibration "
          f"sets of 59 frauds from {len(uniq)} other files; Platt unsmoothed (shipped validation split: slope "
          f"{r['platt_shipped_params'][0]:.3f}, offset {r['platt_shipped_params'][1]:.2f})")
    print("isotonic minus Platt over the sets (mean [95% over pool files]):")
    line("cost of p >= 1/11", col(lambda x: x["iso"]["cost45k"] - x["platt"]["cost45k"]))
    line("Brier x1e6", col(lambda x: x["iso"]["brier"] - x["platt"]["brier"]), 1e6)
    gap = col(lambda x: x["iso"]["logloss"] - x["platt"]["logloss"])
    zero = lib.zero_fraud_logloss(col(lambda x: x["iso"]["p0_frauds"]), fraud_rate=ev["frauds"] / ev["rows"])
    line("log loss x1e3", gap, 1e3, 3)
    line("log loss x1e3 without the exact-zero frauds", gap - zero, 1e3, 3)
    line(f"log loss x1e3 with a zero priced at {lib.EPS_LOGLOSS ** 0.5:.0e}", gap - zero / 2, 1e3, 3)
    print("threshold selection:")
    same = np.isclose(col(lambda x: x["tuned_in_cost45k"]), col(lambda x: x["iso_in_cost45k"])).sum()
    cut = col(lambda x: x["tuned_cut"])
    print(f"  tuned threshold and isotonic rule, identical in-sample cost in {same} of {len(sets)}; tuned raw cut "
          f"5%-95% [{np.percentile(cut, 5):.2f}, {np.percentile(cut, 95):.2f}]")
    line("tuned minus Platt, population cost", col(lambda x: x["tuned_pop_cost45k"] - x["platt"]["cost45k"]))
    line("tuned: population minus validation cost", col(lambda x: x["tuned_pop_cost45k"] - x["tuned_in_cost45k"]))
    line("Platt rule: population minus validation cost", col(lambda x: x["platt"]["cost45k"] - x["platt_in_cost45k"]))
    print("served band [0.0091, 0.9) on each refit (mean [5%, 95%] min-max):")
    for m in ("iso", "platt"):
        for k, d in (("fraud_blocked", 2), ("review_rows_45k", 0)):
            v = col(lambda x, m=m, k=k: x[m][k])
            print(f"  {m:5s} {k:16s} {v.mean():.{d}f} [{np.percentile(v, 5):.{d}f}, {np.percentile(v, 95):.{d}f}] "
                  f"{v.min():.{d}f}-{v.max():.{d}f}")
    p0 = col(lambda x: x["iso"]["p0_frauds"])
    shipped = sum(1 for x in sets if np.allclose(x["band"], r["served_band"]))
    print(f"  isotonic frauds at p = 0 over refits: mean {p0.mean():.1%}, max {p0.max():.1%}; own band selection "
          f"returns the served band in {shipped} of {len(sets)}")
    print("calibrators fitted on the shipped validation split, on the fresh population:")
    for m in ("isotonic", "platt", "prior"):
        v = r["e1"][m]
        print(f"  {m:9s} cost {v['cost45k']:.1f}, cost its own p predicts {v['self_pred_cost45k']:.1f} (ratio "
              f"{v['cost45k'] / v['self_pred_cost45k']:.2f}), E/O {v['eo']:.3f}, frauds at p = 0 {v['p0_frauds']:.2%}, "
              f"frauds blocked under the served band {v['fraud_blocked']:.3f}")
    nm = list(r["next_month"].values())
    print("next month (step + 744), served isotonic, per file: E/O change",
          [round(x["eo_next"] - x["eo_now"], 3) for x in nm], "cost change",
          [round(x["cost_next"] - x["cost_now"], 2) for x in nm], "recall change",
          [round(x["recall_next"] - x["recall_now"], 3) for x in nm], "share of rows / frauds whose score changes",
          [(round(x["share_rows_changed"], 3), round(x["share_frauds_changed"], 2)) for x in nm])
    print(f"served isotonic: {len(r['served_iso_levels'])} levels {np.round(r['served_iso_levels'], 4).tolist()}; "
          f"first non-zero knot at raw {r['served_iso_first_positive_knot_x']:.4f}; test frauds at p = 0: "
          f"{r['test_frauds_p0'][0]} of {r['test_frauds_p0'][1]}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8"]
    for name in which:
        globals()[name]()
