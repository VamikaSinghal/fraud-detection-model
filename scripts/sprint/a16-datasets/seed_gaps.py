"""Per-seed values behind the paired intervals of paysim_vs_generator.py (both SYNTHETIC; standard library only).

paysim_vs_generator.py reports each paired comparison as a seed-averaged PR-AUC difference with a Poisson-bootstrap
interval over test rows. The bootstrap keeps the three model seeds fixed, so the interval leaves out seed-to-seed
variance, which dominates the generator-to-PaySim transfer (independent verification). This script reads the
committed per-seed runs (paysim_vs_generator_runs.csv), computes every paired difference seed by seed, checks that
their mean equals the committed point estimate in paysim_vs_generator.json, and writes paysim_seed_gaps.json.

    python3 -I scripts/sprint/a16-datasets/seed_gaps.py
"""

import csv
import json
import math
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[3] / "experiments" / "results" / "a16-datasets"
# interval key in paysim_vs_generator.json -> (eval dataset, (train, features, mode) of a, (train, features, mode) of b)
COMPARISONS = {
    "paysim: native - minus balance errors":
        ("paysim", ("paysim", "native", "within"), ("paysim", "minus balance errors", "within")),
    "paysim: native - minus all balance columns":
        ("paysim", ("paysim", "native", "within"), ("paysim", "minus all balance columns", "within")),
    "synthetic_paysim: native - minus balance errors":
        ("synthetic_paysim", ("synthetic_paysim", "native", "within"),
         ("synthetic_paysim", "minus balance errors", "within")),
    "synthetic_paysim: native - minus all balance columns":
        ("synthetic_paysim", ("synthetic_paysim", "native", "within"),
         ("synthetic_paysim", "minus all balance columns", "within")),
    "paysim: within - transfer from synthetic_paysim":
        ("paysim", ("paysim", "native", "within"), ("synthetic_paysim", "native", "target-adapted")),
    "synthetic_paysim: within - transfer from paysim":
        ("synthetic_paysim", ("synthetic_paysim", "native", "within"), ("paysim", "native", "target-adapted")),
}


def _mean(xs: list[float]) -> float:
    return math.fsum(xs) / len(xs)


def _sd(xs: list[float]) -> float:
    """Sample standard deviation from exactly rounded sums, so Python 3.9 and 3.11 give the same bits."""
    m = _mean(xs)
    return math.sqrt(math.fsum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def seed_gaps(runs_csv: Path, results_json: Path) -> dict:
    with open(runs_csv, newline="") as f:
        pr = {(r["train"], r["eval"], r["features"], r["mode"], int(r["seed"])): float(r["pr_auc"])
              for r in csv.DictReader(f)}
    committed = json.loads(results_json.read_text())
    seeds = committed["seeds"]
    out = {"source": [runs_csv.name, results_json.name], "seeds": seeds,
           "note": "a and b are scored on the same test rows with the same model seed; the committed interval is a "
                   "Poisson bootstrap over rows with these seeds fixed, so it does not include seed variance",
           "comparisons": {}}
    for key, (ev, (ta, fa, ma), (tb, fb, mb)) in COMPARISONS.items():
        a = [pr[(ta, ev, fa, ma, s)] for s in seeds]
        b = [pr[(tb, ev, fb, mb, s)] for s in seeds]
        gaps = [a[i] - b[i] for i in range(len(seeds))]
        point = committed["intervals"][key]["a_minus_b"]
        if abs(_mean(gaps) - point) > 1e-9:
            raise ValueError(f"{key}: mean per-seed gap {_mean(gaps)} != committed point {point}")
        out["comparisons"][key] = {
            "a_per_seed": a, "b_per_seed": b, "gap_per_seed": gaps, "gap_mean": _mean(gaps),
            "gap_min": min(gaps), "gap_max": max(gaps),
            "gap_seed_sd": _sd(gaps) if len(gaps) > 1 else None,
            "sign_holds_on_every_seed": all(g > 0 for g in gaps) or all(g < 0 for g in gaps),
            "committed_row_bootstrap_ci95_seeds_fixed": committed["intervals"][key]["ci95"]}
    return out


def main() -> int:
    res = seed_gaps(RESULTS / "paysim_vs_generator_runs.csv", RESULTS / "paysim_vs_generator.json")
    (RESULTS / "paysim_seed_gaps.json").write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res["comparisons"].items():
        print(f"{k}: per seed {[round(g, 4) for g in v['gap_per_seed']]}, mean {v['gap_mean']:.4f}, "
              f"row CI (seeds fixed) {[round(x, 3) for x in v['committed_row_bootstrap_ci95_seeds_fixed']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
