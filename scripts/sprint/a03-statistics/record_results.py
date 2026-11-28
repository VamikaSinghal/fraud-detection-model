"""Record the sprint's headline experiments in the provenance registry (sprint a03-statistics).

Run after the code that produced the results is committed, so each record's git commit describes it:

    $PY scripts/sprint/a03-statistics/record_results.py

Reads the summaries under experiments/results/a03-statistics/ and writes one record per experiment under
experiments/registry/a03-statistics/ (tracking.record refuses to overwrite).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fresh  # noqa: E402

from fraud_detection import config, tracking  # noqa: E402

STUDY = "a03-statistics"
DATASET = "synthetic_paysim"
NOTE = "synthetic PaySim-shaped data from fraud_detection.synth; fresh files processed as fraud-data does (fresh.py)"


def load(*parts) -> dict:
    return json.loads(fresh.RESULTS.joinpath(*parts).read_text())


def main():
    model = "hist_gradient_boosting (models/best.joblib)"
    test = [str(config.PROCESSED_DIR / "test.parquet")]

    cov = load("coverage", "summary.json")
    metrics = {k.replace("/", "_"): v["coverage"] for k, v in cov["coverage"].items()}
    metrics.update({f"truth_{k}": v for k, v in cov["truth"].items() if k in ("pr_auc", "recall", "precision")})
    print(tracking.record(
        "interval_coverage", study=STUDY, dataset=DATASET, data_paths=test, split="fresh 45,000-row sets, 58 frauds",
        seeds=list(range(1001, 1061)), model=model, metrics=metrics,
        ci={k.replace("/", "_"): v["wilson95"] for k, v in cov["coverage"].items()},
        config={"test_sets": cov["test_sets"], "files": cov["files"], "truth_rows": cov["truth"]["rows"],
                "project_method": "row bootstrap B=300 percentile, seed 42"},
        artifacts=[fresh.RESULTS / "coverage" / "summary.json"], notes=NOTE))

    gate = load("gate", "summary.json")
    print(tracking.record(
        "release_gate_simulation", study=STUDY, dataset=DATASET, data_paths=test,
        split="champion's training split; 30 fresh 45,000-row test sets", seeds=list(range(3001, 3006)),
        model=model, metrics={n: c["promote_rate"] for n, c in gate["challengers"].items()},
        ci={n: c["promote_wilson95"] for n, c in gate["challengers"].items()},
        config={"oracle": {n: c["oracle_verdict"] for n, c in gate["challengers"].items()},
                "population_delta_pr_auc": {n: c["population_delta"]["pr_auc"] for n, c in gate["challengers"].items()},
                "proposed_rule_promote_rate": {n: c["proposed_rule_promote_rate"]
                                               for n, c in gate["challengers"].items()}},
        artifacts=[fresh.RESULTS / "gate" / "summary.json", fresh.RESULTS / "gate" / "population.json"], notes=NOTE))

    sv = load("seed_variance", "summary.json")
    m = {}
    for k, e in sv["metrics"].items():
        for f in ("train", "split", "data"):
            m[f"{k}_{f}_population_sd"] = e[f]["population"]["sd"]
            m[f"{k}_{f}_observed_sd"] = e[f]["observed_test"]["sd"]
    print(tracking.record(
        "seed_variance", study=STUDY, dataset=DATASET, data_paths=test,
        split="one factor at a time around data 42 / split 42 / training 42", seeds=[1, 2, 3, 4, 2001, 2002, 2003],
        model="hist_gradient_boosting, shipped recipe", metrics=m,
        ci={f"{k}_{f}_population_sd": sv["metrics"][k][f]["population"]["ci95"] for k in sv["metrics"]
            for f in ("train", "split", "data")},
        config={"runs": sv["runs"]}, artifacts=[fresh.RESULTS / "seed_variance" / "summary.json"], notes=NOTE))

    rows = json.loads((fresh.RESULTS / "claims" / "claims_table.json").read_text())
    counts = {}
    for r in rows:
        counts[r["strength"]] = counts.get(r["strength"], 0) + 1
    print(tracking.record(
        "readme_claims_power_multiplicity", study=STUDY, dataset=DATASET, data_paths=test, split="random 70/15/15",
        seeds=[20261127], model=model, metrics={**{f"n_{k.replace(' ', '_')}": v for k, v in counts.items()},
                                                "n_claims": len(rows)},
        config={"holm_survivors": [r["id"] for r in rows if r["holm_p_used"] is not None and r["holm_p_used"] < 0.05]},
        artifacts=[fresh.RESULTS / "claims" / "claims_table.csv", fresh.RESULTS / "claims" / "claims.json"],
        notes=NOTE))

    bench = load("claims", "claims.json")["benchmark_verdicts"]
    print(tracking.record(
        "benchmark_verdict_recheck", study=STUDY, dataset="benchmark-v1 (four datasets)",
        data_paths=[str(config.ROOT / "benchmarks" / "results" / "benchmark-v1" / "within.json")],
        split="benchmark-v1 frozen splits", seeds=[0, 1, 2], model="benchmark booster",
        metrics={f"{ds}_C1_p_unpaired": v["C1"]["p_unpaired"] for ds, v in bench.items() if "C1" in v},
        ci={f"{ds}_C7_sd": v["C7"]["sd_ci95"] for ds, v in bench.items() if "C7" in v},
        config={f"{ds}_verdicts": {c: v[c].get("verdict_by_difference_test", v[c].get("verdict_with_interval"))
                                   for c in v} for ds, v in bench.items()},
        notes="ulb_creditcard is real-anonymized; baf_base synthetic-from-real; the other two synthetic"))


if __name__ == "__main__":
    main()
