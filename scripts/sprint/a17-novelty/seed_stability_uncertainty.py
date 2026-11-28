"""A17 (research novelty) experiment N2: does benchmark conclusion C7 ("PR-AUC is stable across seeds, sd < 0.02")
have the evidence behind its verdicts?

`benchmark.report.conclusions` decides C7 by comparing the sample standard deviation of test PR-AUC over the
configured seeds (three) with 0.02, with no interval, although its docstring says verdicts come from 95% intervals.
With n = 3 the sample sd has 2 degrees of freedom; under a normal model the 95% interval for the true sd is
    [s * sqrt(2 / chi2_{0.975, 2}), s * sqrt(2 / chi2_{0.025, 2})] = [0.52 s, 6.29 s],
so a point estimate of 0.0213 (ULB, the only real dataset) cannot be told apart from 0.02.

This script recomputes, from the committed results (benchmarks/results/benchmark-v1/within.json, no retraining):
- the sd over seeds and its chi-square 95% interval for every dataset, split and feature set;
- the C7 verdict as published (point rule) and under an interval rule (holds if the upper bound < 0.02,
  contradicted if the lower bound > 0.02, otherwise inconclusive);
- how the seed spread compares with the test-set sampling spread the benchmark already reports (the half-width of
  the seed-0 bootstrap PR-AUC interval), which says which source of noise dominates a single reported number.

    $PY scripts/sprint/a17-novelty/seed_stability_uncertainty.py
Writes experiments/results/a17-novelty/seed_stability_uncertainty.json.
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import chi2

from fraud_detection import config

WITHIN = config.ROOT / "benchmarks" / "results" / "benchmark-v1" / "within.json"
OUT = config.ROOT / "experiments" / "results" / "a17-novelty" / "seed_stability_uncertainty.json"
THRESHOLD = 0.02


def sd_interval(s: float, n: int, level: float = 0.95) -> tuple[float, float]:
    """Chi-square interval for a normal standard deviation from a sample sd s over n values."""
    df = n - 1
    a = (1 - level) / 2
    return float(s * np.sqrt(df / chi2.ppf(1 - a, df))), float(s * np.sqrt(df / chi2.ppf(a, df)))


def interval_verdict(lo: float, hi: float, threshold: float = THRESHOLD) -> str:
    if hi < threshold:
        return "holds"
    if lo > threshold:
        return "contradicted"
    return "inconclusive"


def point_verdict(s: float, threshold: float = THRESHOLD) -> str:
    """The rule in benchmark/report.py (C7)."""
    return "holds" if s < threshold else "contradicted"


def seeds_needed(s: float, threshold: float = THRESHOLD, level: float = 0.95, n_max: int = 10_000) -> int | None:
    """Smallest n at which an observed sd equal to s would give an interval excluding the threshold."""
    for n in range(3, n_max):
        lo, hi = sd_interval(s, n, level)
        if hi < threshold or lo > threshold:
            return n
    return None


def analyse(within: pd.DataFrame) -> list[dict]:
    w = within[within["pr_auc"].notna()]
    rows = []
    for (ds, split, fs), g in w.groupby(["dataset", "split", "featureset"], sort=False):
        vals = g.sort_values("seed")["pr_auc"].to_numpy()
        n = len(vals)
        if n < 2:
            continue
        s = float(np.std(vals, ddof=1))
        lo, hi = sd_interval(s, n)
        ci0 = g[g.seed == g.seed.min()]["pr_auc_ci95"].iloc[0]
        half = float((ci0[1] - ci0[0]) / 2) if isinstance(ci0, list | tuple) else float("nan")
        rows.append({"dataset": ds, "nature": g["nature"].iloc[0], "split": split, "featureset": fs, "n_seeds": n,
                     "pr_auc_by_seed": [float(v) for v in vals], "sd": s, "sd_ci95": [lo, hi],
                     "published_rule_verdict": point_verdict(s), "interval_rule_verdict": interval_verdict(lo, hi),
                     "seeds_needed_to_decide_at_this_sd": seeds_needed(s),
                     "test_bootstrap_ci_half_width_seed0": half,
                     "seed_sd_over_test_sampling_half_width": s / half if half == half and half > 0 else None})
    return rows


def main(argv=None) -> int:
    record = "--record" in (sys.argv[1:] if argv is None else argv)
    within = pd.read_json(WITHIN)
    rows = analyse(within)
    c7 = [r for r in rows if r["split"] == "temporal" and r["featureset"] == "native"]
    out = {"source": str(WITHIN.relative_to(config.ROOT)), "threshold": THRESHOLD,
           "method": "chi-square interval for a normal sd; C7 as published uses the point estimate only",
           "c7_rows": c7, "all_rows": rows,
           "changed_verdicts": [{k: r[k] for k in ("dataset", "split", "featureset", "sd", "sd_ci95",
                                                    "published_rule_verdict", "interval_rule_verdict")}
                                for r in c7 if r["published_rule_verdict"] != r["interval_rule_verdict"]]}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    for r in c7:
        print(f"{r['dataset']:18s} sd {r['sd']:.4f} CI [{r['sd_ci95'][0]:.4f}, {r['sd_ci95'][1]:.4f}] "
              f"published {r['published_rule_verdict']:12s} interval rule {r['interval_rule_verdict']:12s} "
              f"seed sd / test half-width {r['seed_sd_over_test_sampling_half_width']:.2f}")
    print(f"wrote {OUT}")
    if record:
        from fraud_detection import tracking

        metrics, ci = {"changed_c7_verdicts": len(out["changed_verdicts"])}, {}
        for r in c7:
            metrics[f"sd_{r['dataset']}"] = r["sd"]
            metrics[f"c7_published_contradicted_{r['dataset']}"] = r["published_rule_verdict"] == "contradicted"
            metrics[f"c7_interval_contradicted_{r['dataset']}"] = r["interval_rule_verdict"] == "contradicted"
            metrics[f"seed_sd_over_test_half_width_{r['dataset']}"] = r["seed_sd_over_test_sampling_half_width"]
            ci[f"sd_{r['dataset']}"] = r["sd_ci95"]
        rec = tracking.record("c7_seed_stability_uncertainty", study="a17-novelty", dataset="benchmark-v1 (4 datasets)",
                              data_paths=[WITHIN], split="benchmark temporal split, native features",
                              seeds=[0, 1, 2], config={"threshold": THRESHOLD, "interval": "chi-square, normal sd"},
                              model="hist_gradient_boosting", metrics=metrics, ci=ci, artifacts=[OUT],
                              notes="re-analysis of committed benchmark results; no retraining")
        print(f"recorded {rec}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
