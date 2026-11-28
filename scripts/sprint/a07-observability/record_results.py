"""Record the A07 headline experiments in the provenance registry (fraud_detection.tracking).

Run from the worktree root after run_worlds.py, analyse.py, label_delay.py and drift_checks.py, with the code that
produced the results committed (the record stores the commit):
    $PY scripts/sprint/a07-observability/record_results.py

Each record carries the headline numbers; the full tables stay in experiments/results/a07-observability/.
All data are synthetic PaySim-shaped (fraud_detection.synth, fresh seeds); nothing here is a benchmark.
"""

import json
from pathlib import Path

from fraud_detection import tracking

STUDY = "a07-observability"
RES = Path("experiments/results/a07-observability")
WORLDS = RES / "worlds"
MODEL = "hist_gradient_boosting (shipped models/best.joblib, models/ensemble.joblib)"
REF = ["data/processed/val.parquet"]
SPLIT = "fresh synthetic worlds (300k rows, 31 days) by role: calibration / held-out null / scenario"


def seeds():
    out = {}
    for f in sorted(WORLDS.glob("windows_*.parquet")):
        role, seed = f.stem.split("_")[1], int(f.stem.split("_")[2])
        out.setdefault(role, []).append(seed)
    return out


def main():
    a = json.loads((RES / "analysis.json").read_text())
    ld = json.loads((RES / "label_delay.json").read_text())
    dc = json.loads((RES / "drift_checks.json").read_text())
    s = seeds()
    all_seeds = sorted(x for v in s.values() for x in v)
    cfg = {"seeds_by_role": s, "alpha_family_wise": a["alpha"], "signals": list(a["signals"])}
    paths = []
    far, ci = {}, {}
    for size, r in a["sizes"].items():
        h = r["null"]["held_out"]
        for key in ("shipped_warn_or_alert", "shipped_alert", "after_fixes_warn_or_alert", "after_fixes_alert",
                    "shipped_alert_z_only", "two_sample_alert_z", "battery_alarm"):
            far[f"{key}@{size}"] = h[key]["rate"]
            ci[f"{key}@{size}"] = h[key]["ci95"]
        if "same_world_test_split" in r["null"]:
            far[f"same_world_shipped_warn_or_alert@{size}"] = r["null"]["same_world_test_split"][
                "shipped_warn_or_alert"]["rate"]
        far[f"battery_threshold_c@{size}"] = r["battery"]["c"]
        far[f"mean_null_alerts@{size}"] = h["mean_alerts"]
        far[f"reference_expected_alerts@{size}"] = h["reference_expected_alerts"]
    paths.append(tracking.record(
        "null_false_alarm_rates", study=STUDY, dataset="synthetic_paysim", data_paths=REF, split=SPLIT,
        seeds=all_seeds, config=cfg, model=MODEL, metrics=far, ci=ci,
        artifacts=[RES / "analysis.json"],
        notes="Per-window false-alarm rates with no change, on held-out worlds never used for calibration. "
              "CIs: percentile bootstrap over worlds. 'shipped' = monitor.check_features rule as found (one-sample "
              "alert z); 'two_sample_alert_z' = the fixed z alone; 'battery' = 12 signals, max-statistic, 1%."))
    pw, pci = {}, {}
    for size, r in a["sizes"].items():
        for name, v in r["power"].items():
            pw[f"{name}@{size}|battery"] = v["battery"]["rate"]
            pci[f"{name}@{size}|battery"] = v["battery"]["ci95"]
            pw[f"{name}@{size}|shipped_warn_or_alert"] = v["shipped_warn_or_alert"]["rate"]
            pw[f"{name}@{size}|after_fixes_warn_or_alert"] = v["after_fixes_warn_or_alert"]["rate"]
            pw[f"{name}@{size}|window_recall"] = v["window_recall_hindsight"]
    paths.append(tracking.record(
        "detection_power_by_scenario", study=STUDY, dataset="synthetic_paysim", data_paths=REF, split=SPLIT,
        seeds=s.get("scen", []), config=cfg, model=MODEL, attack="legit drift, fraud volume, adaptive evasion",
        defense="label-free monitoring", metrics=pw, ci=pci, artifacts=[RES / "analysis.json", RES / "power.png"],
        notes="Share of windows that alarm, per scenario and window size; scenarios built history-exact on the "
              "held-out scenario worlds (paired with their null versions)."))
    conf = {}
    for size, r in a["sizes"].items():
        for cl, row in zip(r["confusion"]["rows_true"], r["confusion"]["counts"], strict=True):
            for pred, n in zip(r["confusion"]["cols_predicted"], row, strict=True):
                conf[f"{cl}->{pred}@{size}"] = n
    paths.append(tracking.record(
        "signal_pattern_confusion", study=STUDY, dataset="synthetic_paysim", data_paths=REF, split=SPLIT,
        seeds=s.get("scen", []) + s.get("verify", []), config=cfg, model=MODEL, metrics=conf,
        artifacts=[RES / "analysis.json"],
        notes="Pre-specified rule: input-distribution alarm = legit drift; else sign of alert/block/mean-score z."))
    td = {}
    for size, r in a["trailing"].items():
        for name, v in r.items():
            td[f"{name}@{size}|worlds_alarmed"] = v["worlds_alarmed"]
            td[f"{name}@{size}|worlds"] = v["worlds"]
            td[f"{name}@{size}|median_first_alarm_day"] = v["median_first_alarm_day"]
    paths.append(tracking.record(
        "time_to_detect_daily_monitoring", study=STUDY, dataset="synthetic_paysim", data_paths=REF, split=SPLIT,
        seeds=s.get("scen", []) + s.get("verify", []), config=cfg, model=MODEL, metrics=td,
        artifacts=[RES / "analysis.json"],
        notes="Trailing windows of the last 10k / 45k rows at the end of each day (about 9,700 rows a day)."))
    lm = {}
    for att, out in ld["attacks"].items():
        lm[f"{att}|attack_recall"] = out["attack_recall"]
        lm[f"{att}|phi"] = out["phi"]
        for pol_L, mins in out["min_rate"]["world (300k rows / 31 days)"].items():
            for dl, v in mins.items():
                lm[f"{att}|{pol_L}|min_audit_rate_within_{dl}d"] = v
    paths.append(tracking.record(
        "label_delay_audit_rate", study=STUDY, dataset="synthetic_paysim", data_paths=REF, split=SPLIT,
        seeds=s.get("scen", []), config={"R0": ld["R0"], "R1": ld["R1"], "power": ld["power"], "alpha": ld["alpha"],
                                         "volumes": ld["volumes"]}, model=MODEL, metrics=lm,
        artifacts=[RES / "label_delay.json", RES / "label_delay.png"],
        notes="Exact conditional binomial test; h (audit catch probability of a missed fraud) from fresh worlds."))
    rb = a["reference_bias"]
    facts = json.loads((RES / "facts.json").read_text())
    nd = facts["null_decisions"]
    paths.append(tracking.record(
        "reference_alert_rate_bias", study=STUDY, dataset="synthetic_paysim",
        data_paths=REF + ["data/processed/test.parquet"], split=SPLIT, seeds=all_seeds, config=cfg, model=MODEL,
        metrics={"fresh_worlds": rb["fresh_worlds"], "fresh_rows": rb["fresh_rows"],
                 "fresh_alert_rate": rb["fresh_alert_rate"], "reference_alert_rate": rb["reference_alert_rate"],
                 "fresh_fpr": rb["fresh_fpr"], "same_world_fpr_validation_plus_test": rb["same_world_fpr"],
                 "poisson_p_same_world_fpr_this_low": rb["poisson_p_same_world_fp_this_low"],
                 "z_with_between_world_variance": rb["z_same_vs_fresh_with_between_world_var"],
                 "fresh_recall": rb["fresh_recall"], "alert_precision_fresh": nd["alert_precision"],
                 "block_precision_fresh": nd["block_precision"], "block_recall_fresh": nd["block_recall"]},
        ci={"fresh_fpr": rb["fresh_fpr_ci95"]}, artifacts=[RES / "analysis.json", RES / "facts.json"],
        notes="Fresh worlds exclude day 0. Same-world = the shipped validation (the monitor's reference) and test "
              "splits, which share accounts with the training split."))
    rr = json.loads((RES / "rerun_check.json").read_text())
    paths.append(tracking.record(
        "world_rerun_reproducibility", study=STUDY, dataset="synthetic_paysim", data_paths=REF, split=SPLIT,
        seeds=[5001, 7001, 6002], config={"files": list(rr["files"])}, model=MODEL,
        metrics={"files_checked": len(rr["files"]), "all_reproduced": rr["all_reproduced"],
                 "max_rel_diff": max(v["max_rel_diff"] for v in rr["files"].values())},
        artifacts=[RES / "rerun_check.json"],
        notes="Worlds regenerated from the committed code into a scratch directory and compared with the saved files."))
    paths.append(tracking.record(
        "drift_report_checks", study=STUDY, dataset="synthetic_paysim",
        data_paths=["data/processed/train.parquet", "data/processed/val.parquet", "data/processed/test.parquet"],
        split="temporal 70/15/15 by step (drift.temporal_split)", seeds=[], model=None,
        metrics={"features_zeroed_before_fix": len(dc["features_reported_as_zero_before_fix"]),
                 "hourOfDay_psi_shipped_split": dc["hourOfDay_psi"]["shipped_quantile_split"],
                 "hourOfDay_psi_day_aligned": dc["hourOfDay_psi"]["day_aligned_split"],
                 "any_feature_over_0.10_after_fix": dc["any_feature_over_0.10_after_fix"]},
        artifacts=[RES / "drift_checks.json"]))
    for p in paths:
        print(p)


if __name__ == "__main__":
    main()
