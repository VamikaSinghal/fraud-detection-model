"""Record the fairness audit's headline experiments in the provenance registry (sprint a09-fairness).

Run after the code that produced the results is committed, so each record's git commit describes it:

    $PY scripts/sprint/a09-fairness/record_results.py

Reads experiments/results/a09-fairness/{segments,policies}/, writes summary.json there (the headline numbers the
document quotes) and one record per experiment under experiments/registry/a09-fairness/ (tracking.record refuses
to overwrite). Synthetic PaySim-shaped data only.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from fraud_detection import config, tracking  # noqa: E402

STUDY = "a09-fairness"
DATASET = "synthetic_paysim"
NOTE = ("synthetic PaySim-shaped data from fraud_detection.synth; fresh 300k-row files processed as fraud-data does "
        "(common.processed); pool = seeds 101-108 (2.4M rows), validation draws = seeds 201-204, replicates m1-m4 = "
        "data seeds 1-4 with the shipped recipe and tuned parameters; segment bins fitted on the shipped training "
        "split")
SEG, POL = common.RESULTS / "segments", common.RESULTS / "policies"
MODEL = "hist_gradient_boosting (models/best.joblib = m0; replicates m1-m4)"
TEST = [str(config.PROCESSED_DIR / "test.parquet")]
SEEDS = list(common.POOL_SEEDS) + list(common.VALDRAW_SEEDS) + list(common.TRAIN_SEEDS)


def f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def summary() -> dict:
    out = {}
    d = pd.read_csv(SEG / "disparity.csv")
    m0 = d[d.model == "m0"].set_index("segment")
    out["disparity_m0"] = {s: {k: (f(r[k]) if not isinstance(r[k], (str, bool, np.bool_)) else r[k])
                               for k in ("ratio", "worst_group", "boot_lo", "boot_hi", "flag_point", "flag_boot_lo",
                                         "flag_binom_holm", "binom_holm_p", "fp_total", "pop_ratio", "pop_worst",
                                         "pop_fp")} for s, r in m0.iterrows()}
    flags = d[d.segment.isin(list(common.fairness.SEGMENTS))].groupby("model")[
        ["flag_point", "flag_boot_lo", "flag_binom_holm"]].sum()
    out["flags_of_five_by_model"] = flags.astype(int).to_dict(orient="index")
    out["pop_ratio_by_model"] = d.pivot(index="segment", columns="model", values="pop_ratio").round(4).to_dict()
    nr = pd.read_csv(SEG / "null_rules.csv")
    out["null_false_flag"] = nr.set_index("groups")[["false_flag_point", "false_flag_boot_lo",
                                                     "false_flag_binom_holm"]].to_dict(orient="index")
    ch = pd.read_csv(SEG / "chunk_rules.csv")
    out["fresh_chunks"] = ch.groupby("segment").agg(
        sets=("ratio", "size"), flag_point=("flag_point", "mean"), flag_boot_lo=("flag_boot_lo", "mean"),
        flag_binom_holm=("flag_binom_holm", "mean"), boot_covers_population=("covers_pop", "mean"),
        pop_ratio=("pop_ratio", "first"), median_fp=("fp_total", "median")).round(4).to_dict(orient="index")
    out["rate_interval_coverage"] = pd.read_csv(SEG / "group_rates_coverage.csv").drop(
        columns=["missed"]).set_index("metric").to_dict(orient="index")
    out["pairwise"] = pd.read_csv(SEG / "pairwise.csv").to_dict(orient="records")
    out["floor"] = pd.read_csv(SEG / "floor.csv").to_dict(orient="records")
    out["aud37"] = pd.read_csv(SEG / "aud37_bins.csv").to_dict(orient="records")
    dep = pd.read_csv(SEG / "deployed_disparity.csv")
    out["deployed_disparity"] = {f"{r.segment}|{r.event}": {
        "test_ratio": f(r.ratio), "test_worst": r.worst_group, "test_boot": [f(r.boot_lo), f(r.boot_hi)],
        "test_binom_holm_p": f(r.binom_holm_p), "test_events": int(r.events_total), "pop_ratio": f(r.pop_ratio),
        "pop_worst": r.pop_worst, "pop_events": int(r.pop_events), "pop_overall_rate": f(r.pop_overall_rate),
        "pop_group_rate": ast.literal_eval(r.pop_group_rate),
        "pop_group_events": ast.literal_eval(r.pop_group_events)} for r in dep.itertuples()}
    pv = pd.read_csv(POL / "paired_vs_global.csv")
    out["paired_vs_global"] = {f"{r.model}|{r.policy}|{r.metric}": {
        "mean": f(r.mean_diff), "ci": [f(r.ci_lo), f(r.ci_hi)], "draw_p05_p95": [f(r.draw_p05), f(r.draw_p95)],
        "share_draws_lower": f(r.share_draws_lower), "draws": int(r.draws), "pool_se": f(r.pool_se_of_mean)}
        for r in pv.itertuples()}
    out["oracle"] = json.loads((POL / "oracle.json").read_text())
    out["side_effects"] = json.loads((POL / "side_effects.json").read_text())
    out["type_flip"] = pd.read_csv(POL / "type_flip.csv").to_dict(orient="records")
    cal_cols = ["segment", "group", "observed", "expected", "o_over_e", "o_over_e_lo", "o_over_e_hi"]
    out["calibration_pool"] = pd.read_csv(POL / "calibration_by_group_pool.csv")[cal_cols].to_dict(orient="records")
    common.write_json(common.RESULTS / "summary.json", out)
    return out


def main():
    s = summary()
    if "--summary-only" in sys.argv[1:]:  # write summary.json and stop (nothing is recorded in the registry)
        print(f"wrote {common.RESULTS / 'summary.json'}")
        return
    common_kw = dict(study=STUDY, dataset=DATASET, data_paths=TEST, seeds=SEEDS, model=MODEL, notes=NOTE)
    d0 = s["disparity_m0"]
    print(tracking.record(
        "segment_disparity_flags", split="shipped test (58 frauds) + 2.4M-row fresh pool",
        metrics={**{f"{k}_test_ratio": v["ratio"] for k, v in d0.items()},
                 **{f"{k}_population_ratio": v["pop_ratio"] for k, v in d0.items()},
                 **{f"{k}_flag_binom_holm": bool(v["flag_binom_holm"]) for k, v in d0.items()},
                 **{f"flags_of_five_{m}_{r}": int(n) for m, row in s["flags_of_five_by_model"].items()
                    for r, n in row.items()}},
        ci={f"{k}_test_ratio_bootstrap_worst_group_reselected": [v["boot_lo"], v["boot_hi"]] for k, v in d0.items()},
        config={"bootstrap": "stratified legit-row multinomial, B=4000, worst group re-chosen per resample",
                "binom_test": "conditional exact one-sided test of ratio <= 1.25 per group, Holm within segment",
                "bins": "fitted on shipped training split"},
        artifacts=[SEG / "disparity.csv"], **common_kw))
    dd = s["deployed_disparity"]
    print(tracking.record(
        "deployed_decision_disparity", split="shipped test + 2.4M-row fresh pool, legitimate rows",
        defense="deployed three-way decision (calibrated probability, review band, OOD override)",
        metrics={**{f"{k}_population_ratio": v["pop_ratio"] for k, v in dd.items()},
                 **{f"{k}_test_ratio": v["test_ratio"] for k, v in dd.items()},
                 **{f"type|held_population_rate_{g}": r for g, r in dd["type|held"]["pop_group_rate"].items()},
                 "held_population_rate_overall": dd["type|held"]["pop_overall_rate"],
                 "ood_forced_share_of_held_legit": dd["type|ood_forced"]["pop_events"] / dd["type|held"]["pop_events"]},
        ci={f"{k}_test_ratio_bootstrap_worst_group_reselected": v["test_boot"] for k, v in dd.items()},
        config={"events": {"held": "reviewed or blocked", "held_by_score": "held without the OOD flag",
                           "ood_forced": "flagged out-of-distribution"}},
        artifacts=[SEG / "deployed_disparity.csv", SEG / "group_rates.csv"], **common_kw))
    nf = s["null_false_flag"]
    print(tracking.record(
        "flag_rule_null_calibration", split="shipped test legit rows, random partitions into k groups",
        metrics={f"k{k}_{r}": v for k, row in nf.items() for r, v in row.items()},
        config={"reps": 1000, "bootstrap_B": 400, "rules": ["point > 1.25", "bootstrap 2.5% > 1.25",
                                                            "binomial Holm"]},
        artifacts=[SEG / "null_rules.csv"], **common_kw))
    fc = s["fresh_chunks"]
    print(tracking.record(
        "flag_rules_on_fresh_test_sets", split="48 fresh 45,000-row sets (58 frauds) cut from the pool",
        metrics={f"{seg}_{k}": v for seg, row in fc.items() for k, v in row.items()},
        artifacts=[SEG / "chunk_rules.csv"], **common_kw))
    pv = s["paired_vs_global"]
    keep = {k: v for k, v in pv.items() if k.split("|")[2] in ("cost", "recall", "disparity[type]",
                                                               "disparity[amount_band]")}
    print(tracking.record(
        "threshold_policies_out_of_sample", split="chosen on 25 validation-sized sets (m0) / 7 (m1-m4), "
                                                  "scored on the 2.4M-row pool",
        metrics={f"{k}_mean_diff_vs_global": v["mean"] for k, v in keep.items()},
        ci={f"{k}_mean_diff_vs_global": v["ci"] for k, v in keep.items()},
        config={"cost": "10 FN + 1 FP per 45,000 transactions", "caps": [1.0, 1.5, 2.0, 3.0]},
        artifacts=[POL / "paired_vs_global.csv", POL / "policy_draws.csv"], **common_kw))
    orc = s["oracle"]
    print(tracking.record(
        "threshold_policy_oracle_bound", split="thresholds chosen on the 2.4M-row pool itself (upper bound)",
        metrics={f"{seg}_{k}": v for seg, r in orc.items() for k, v in r.items() if isinstance(v, (int, float))},
        artifacts=[POL / "oracle.json", POL / "frontier_global_threshold.csv"], **common_kw))
    se = s["side_effects"]
    print(tracking.record(
        "segment_policy_gaming", split="pool frauds; policies chosen on the shipped validation split",
        attack="fraud picks its type (TRANSFER/CASH_OUT flip) or caps its amount at an amount-band edge",
        metrics={f"{sec}|{pol}|{k}": v for sec in ("gaming_type", "gaming_amount") for pol, r in se[sec].items()
                 for k, v in r.items()},
        artifacts=[POL / "side_effects.json"], **common_kw))
    print(tracking.record(
        "type_flip_counterfactual", split="pool TRANSFER and CASH_OUT rows scored with their type flipped",
        metrics={f"{r['type']}_{r['label']}_{k}": r[k] for r in s["type_flip"]
                 for k in ("flag_rate", "flag_rate_type_flipped", "median_logit_shift")},
        ci={f"{r['type']}_{r['label']}_flag_rate": [r["flag_rate_lo"], r["flag_rate_hi"]] for r in s["type_flip"]},
        artifacts=[POL / "type_flip.csv"], **common_kw))
    print(tracking.record(
        "calibration_by_segment", split="pool groups with >= 50 frauds; calibrator fitted on the shipped validation",
        metrics={f"{r['segment']}={r['group']}_o_over_e": r["o_over_e"] for r in s["calibration_pool"]},
        ci={f"{r['segment']}={r['group']}_o_over_e": [r["o_over_e_lo"], r["o_over_e_hi"]]
            for r in s["calibration_pool"]},
        artifacts=[POL / "calibration_by_group_pool.csv", POL / "calibration_by_group_test.csv"], **common_kw))


if __name__ == "__main__":
    main()
