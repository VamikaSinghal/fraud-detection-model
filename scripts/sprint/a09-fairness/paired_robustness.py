"""Robust summaries of the paired policy-minus-global differences (sprint a09-fairness, correction pass).

Synthetic PaySim-shaped data only. Reads the committed per-draw table experiments/results/a09-fairness/policies/
policy_draws.csv (written by analysis_policies.py: every policy chosen on a validation-sized set and scored on the
2.4M-row pool) and, per model and policy, summarises the per-draw difference from the global threshold chosen on the
same draw in ways that do not lean on normality:

- the median with a distribution-free 95% interval (order statistics of the draws; coverage is at least 95%);
- the number of draws on which the policy costs more, less, or exactly the same (a difference of 0 means every
  threshold it chose equals the global one), and an exact two-sided sign test on the non-zero draws;
- the four largest differences, which show how much of the mean a few draws carry;
- the mean and t interval again, as a check against paired_vs_global.csv.

The independent verification of this audit found the t interval of per_segment_cost[type] (+4.1 [1.5, 6.8]) carried
by a few large draws (experiments/results/orchestrator/agent_reports/a09-fairness.verdict.json, FAIR-09); this script
puts the numbers it asked for in a committed file. Nothing is recomputed from data: no cache or model is needed.

    $PY scripts/sprint/a09-fairness/paired_robustness.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

DRAWS = common.RESULTS / "policies" / "policy_draws.csv"
OUT = common.RESULTS / "policies" / "paired_robustness.csv"
ZERO = 1e-9  # a difference this small is a draw on which the policy chose the global threshold everywhere


def median_interval(x: np.ndarray, level: float = 0.95) -> tuple[float, float, float]:
    """Distribution-free interval for the median: [x(k), x(n-k+1)] with the largest k whose coverage
    1 - 2 P(Binomial(n, 1/2) <= k - 1) is still at least `level`. Returns (lo, hi, coverage)."""
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    k = 1
    while k + 1 <= (n + 1) // 2 and 1 - 2 * sps.binom.cdf(k, n, 0.5) >= level:
        k += 1
    return float(x[k - 1]), float(x[n - k]), float(1 - 2 * sps.binom.cdf(k - 1, n, 0.5))


def summarise(d: pd.Series) -> dict:
    x = d.to_numpy(dtype=float)
    n = len(x)
    pos, neg = int((x > ZERO).sum()), int((x < -ZERO).sum())
    lo, hi, cover = median_interval(x)
    sd = float(x.std(ddof=1))
    half = float(sps.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    top = np.sort(x)[::-1][:4]
    return {"draws": n, "mean": float(x.mean()), "t_lo": float(x.mean()) - half, "t_hi": float(x.mean()) + half,
            "median": float(np.median(x)), "median_lo": lo, "median_hi": hi, "median_ci_coverage": cover,
            "more_expensive": pos, "cheaper": neg, "identical": n - pos - neg,
            "sign_test_p": float(sps.binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else float("nan"),
            "largest_4": ";".join(f"{v:.2f}" for v in top),
            "largest_4_share_of_sum": float(top.sum() / x.sum()) if x.sum() > 0 else float("nan"),
            "min": float(x.min()), "max": float(x.max())}


def main():
    draws = pd.read_csv(DRAWS, dtype={"draw": str})
    rows = []
    for (model, pol), part in draws.groupby(["model", "policy"]):
        if pol == "global":
            continue
        base = draws[(draws.model == model) & (draws.policy == "global")].set_index("draw")["cost"]
        d = (part.set_index("draw")["cost"] - base).dropna()
        rows.append({"model": model, "policy": pol, "metric": "cost", **summarise(d)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT, index=False)
    show = out[out.policy.str.startswith(("per_segment_cost", "capped_fpr"))]
    cols = ["model", "policy", "draws", "mean", "t_lo", "t_hi", "median", "median_lo", "median_hi", "more_expensive",
            "cheaper", "identical", "sign_test_p", "largest_4"]
    print(show[cols].round(4).to_string(index=False))
    print(f"wrote {OUT.relative_to(common.config.ROOT)}")


if __name__ == "__main__":
    main()
