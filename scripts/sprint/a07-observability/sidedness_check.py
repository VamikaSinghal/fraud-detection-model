"""Sidedness of the p-values in section 5.5 and OBS-03 / OBS-15: the one-sided values as computed, with two-sided ones.

    $PY scripts/sprint/a07-observability/sidedness_check.py      # -> sidedness_check.json

Written for the corrections after independent verification (A07). No model is trained and no world is rescored: the
counts come from the saved retrain files (same_world_check.json, same_world_check_replication.json) and from
analysis.json:reference_bias.

Every p-value the study reports for the reference and the retrains is one-sided, lower tail (the first count is low):
`same_world_check.py --summarise` uses scipy's binomtest with alternative="less", Poisson CDFs and the lower normal tail
of the stratified z; the shipped model's Poisson p-values are the lower Poisson tail at the fresh-world rate. The
replication's test was pre-specified one-sided. This script recomputes the one-sided exact conditional binomial tests
from the per-model counts, checks them against same_world_summary.json, and adds:

- the two-sided exact binomial p (scipy's default two-sided method: the probability of every outcome no more likely
  than the one observed);
- for the Poisson tests, twice the smaller tail (capped at 1), since the Poisson has no single standard two-sided form;
- for the stratified (normal) tests against the fresh world, twice the smaller normal tail.

Data: synthetic PaySim-shaped only.
"""

import json
import sys
from pathlib import Path

from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs  # noqa: E402

OUT = obs.RESULTS / "sidedness_check.json"
BATCHES = {"first_batch_8001_8004": ("same_world_check.json",),
           "replication_8005_8012": ("same_world_check_replication.json",),
           "combined": ("same_world_check.json", "same_world_check_replication.json")}


def conditional_binomial(k: int, other: int, share: float) -> dict:
    """k | k + other ~ Binomial(k + other, share) under equal rates; one-sided (k low) and two-sided exact p."""
    n = k + other
    return {"k": k, "other": other, "share_under_h0": share,
            "p_one_sided_low": float(stats.binomtest(k, n, share, alternative="less").pvalue),
            "p_two_sided": float(stats.binomtest(k, n, share, alternative="two-sided").pvalue)}


def poisson_low(k: int, lam: float) -> dict:
    low, high = float(stats.poisson.cdf(k, lam)), float(stats.poisson.sf(k - 1, lam))
    return {"k": k, "expected": lam, "p_one_sided_low": low,
            "p_two_sided_doubled_smaller_tail": min(1.0, 2 * min(low, high))}


def batch(models: list[dict]) -> dict:
    v = [m["own_validation"] for m in models]
    t = [m["own_test"] for m in models]
    legit_v, legit_t = sum(x["legit"] for x in v), sum(x["legit"] for x in t)
    frauds_v, frauds_t = sum(x["frauds"] for x in v), sum(x["frauds"] for x in t)
    return {
        "false_positives_validation_vs_test": conditional_binomial(
            sum(x["fp"] for x in v), sum(x["fp"] for x in t), legit_v / (legit_v + legit_t)),
        "misses_validation_vs_test": conditional_binomial(
            sum(x["frauds"] - x["tp"] for x in v), sum(x["frauds"] - x["tp"] for x in t),
            frauds_v / (frauds_v + frauds_t)),
    }


def main():
    summary = json.loads((obs.RESULTS / "same_world_summary.json").read_text())
    res = {"note": "one-sided = lower tail, as the study computed and reported them; two-sided added here",
           "retrains": {}}
    for name, files in BATCHES.items():
        models = [m for f in files for m in json.loads((obs.RESULTS / f).read_text())["models"].values()]
        b = batch(models)
        stored = summary[name]
        # the recomputation must reproduce the values the document quotes
        assert abs(b["false_positives_validation_vs_test"]["p_one_sided_low"]
                   - stored["validation_vs_test_exact_p_low"]) < 1e-12, name
        assert abs(b["misses_validation_vs_test"]["p_one_sided_low"]
                   - stored["validation_vs_test_fn_exact_p_low"]) < 1e-12, name
        for key in ("validation_vs_fresh_stratified", "test_vs_fresh_stratified"):
            p = stored[key]["p_low"]
            b[key] = {"z": stored[key]["z"], "p_one_sided_low": p, "p_two_sided": 2 * min(p, 1 - p)}
        res["retrains"][name] = b | {"models": len(models)}
    rb = json.loads((obs.RESULTS / "analysis.json").read_text())["reference_bias"]
    sw, fpr = rb["same_world"], rb["fresh_fpr"]
    res["shipped_model_false_positives_vs_fresh_rate"] = {
        "validation": poisson_low(sw["validation"]["fp"], fpr * sw["validation"]["legit"]),
        "test": poisson_low(sw["test"]["fp"], fpr * sw["test"]["legit"]),
        "validation_plus_test": poisson_low(sw["validation"]["fp"] + sw["test"]["fp"],
                                            fpr * (sw["validation"]["legit"] + sw["test"]["legit"])),
    }
    assert abs(res["shipped_model_false_positives_vs_fresh_rate"]["validation_plus_test"]["p_one_sided_low"]
               - rb["poisson_p_same_world_fp_this_low"]) < 1e-12
    for name, b in res["retrains"].items():
        for test, v in b.items():
            if isinstance(v, dict):
                counts = f"{v['k']:4d} vs {v['other']:4d}" if "k" in v else f"z {v['z']:+.2f}     "
                print(f"{name:24s} {test:36s} {counts}: one-sided {v['p_one_sided_low']:.4f}, "
                      f"two-sided {v['p_two_sided']:.4f}")
    for name, v in res["shipped_model_false_positives_vs_fresh_rate"].items():
        print(f"shipped {name:20s} {v['k']:3d} vs {v['expected']:.1f} expected: one-sided {v['p_one_sided_low']:.4f}, "
              f"two-sided (doubled) {v['p_two_sided_doubled_smaller_tail']:.4f}")
    OUT.write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
