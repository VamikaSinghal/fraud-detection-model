"""Record the headline A16 results in the experiment registry (experiments/registry/a16-datasets/).

Reads the JSON files the experiment scripts wrote and stores one provenance record per headline experiment, with the
data files' fingerprint, split, seeds, configuration, metrics and intervals. Run after the code that produced the
results is committed, so each record names that commit.

    $PY scripts/sprint/a16-datasets/record_results.py
"""

import json

from fraud_detection import config, tracking

STUDY = "a16-datasets"
RES = config.ROOT / "experiments" / "results" / "a16-datasets"
ELLIPTIC_FILES = ["data/benchmarks/elliptic/elliptic_txs_features.csv.zip",
                  "data/benchmarks/elliptic/elliptic_txs_classes.csv.zip"]
PAYSIM_FILES = ["data/benchmarks/paysim_mirror/paysim.zip"]
HGB = "hist_gradient_boosting (benchmarks/configs/benchmark.toml [model])"


def main():
    paths = []
    prov = json.loads((RES / "provenance_checks.json").read_text())
    for key, files in (("elliptic", ELLIPTIC_FILES), ("paysim_mirror", PAYSIM_FILES)):
        d = prov["datasets"][key]
        copies = {m: v.get("independent_copies") for a in d["archives"].values() for m, v in a["members"].items()
                  if not m.startswith("__MACOSX/")}
        paths.append(tracking.record(
            f"provenance_{key}", study=STUDY, dataset=key, data_paths=files,
            metrics={"member_bytes_total": d["member_bytes_total"], "kaggle_total_bytes": d["kaggle"]["total_bytes"],
                     "matches_kaggle_byte_count": d["matches_kaggle_byte_count"],
                     "all_members_identical_to_independent_copies": all(
                         v["identical"] for c in copies.values() for v in (c or {}).values()),
                     **{k: v for k, v in d["counts"].items() if isinstance(v, int)}},
            config={"script": "scripts/sprint/a16-datasets/verify_provenance.py"},
            notes="Copy verification: byte count vs Kaggle metadata, SHA-256 / blob SHA-1 vs independent Hugging Face "
                  "uploads, counts vs the publisher's description.",
            artifacts=[RES / "provenance_checks.json"]))

    el = json.loads((RES / "elliptic_results.json").read_text())
    e1 = el["E1_replication"]
    paths.append(tracking.record(
        "elliptic_weber_rf_replication", study=STUDY, dataset="elliptic (REAL, anonymized)", data_paths=ELLIPTIC_FILES,
        split="temporal: train time steps 1-34, test 35-49 (Weber et al. 2019)", seeds=el["seeds"],
        config={"n_estimators": 50, "max_features": 50, "threshold": 0.5}, model="random_forest",
        features="AF / LF, with and without the time step",
        metrics={f"{v}__{m}": e1[v]["mean"][m] for v in ("AF with time step", "LF with time step", "AF", "LF")
                 for m in ("precision", "recall", "f1")},
        ci={f"{v}__f1": e1[v]["f1_ci95_seed_avg"] for v in ("AF with time step", "LF with time step", "AF", "LF")},
        notes="Published (Weber et al. 2019, Table 1): AF 0.956/0.670/0.788, LF 0.803/0.611/0.694.",
        artifacts=[RES / "elliptic_results.json"]))
    e2 = el["E2_benchmark_protocol"]
    paths.append(tracking.record(
        "elliptic_benchmark_protocol", study=STUDY, dataset="elliptic (REAL, anonymized)", data_paths=ELLIPTIC_FILES,
        split="temporal: train 1-30, val 31-32, cal 33-34, test 35-49; random: stratified 60/10/10/20 seed 0",
        seeds=el["seeds"], model=HGB, features="165 native (time step excluded); local 93",
        metrics={**{f"{k}__pr_auc": v["mean"]["pr_auc"] for k, v in e2.items() if isinstance(v, dict) and "mean" in v},
                 **{f"{k}__recall": v["mean"]["recall"] for k, v in e2.items() if isinstance(v, dict) and "mean" in v},
                 "paired_same_rows__pr_auc_random_model": e2["paired_random_vs_temporal_same_rows"][
                     "pr_auc_random_model"],
                 "paired_same_rows__pr_auc_temporal_model": e2["paired_random_vs_temporal_same_rows"][
                     "pr_auc_temporal_model"]},
        ci={"random_minus_temporal_same_rows_pr_auc": e2["paired_random_vs_temporal_same_rows"]["difference_ci95"],
            "all_minus_local_pr_auc": e2["paired_all_minus_local_temporal_pr_auc_ci95"],
            "with_minus_without_time_step_pr_auc": e2["paired_with_minus_without_time_step_temporal_pr_auc_ci95"],
            "brier_cal_minus_raw": e2["calibration_brier_cal_minus_raw_temporal_ci95"],
            **{f"{k}__pr_auc": v["pr_auc_ci95_seed_avg"] for k, v in e2.items()
               if isinstance(v, dict) and "pr_auc_ci95_seed_avg" in v}},
        artifacts=[RES / "elliptic_results.json"]))
    e3 = el["E3_shift"]
    paths.append(tracking.record(
        "elliptic_dark_market_shift", study=STUDY, dataset="elliptic (REAL, anonymized)", data_paths=ELLIPTIC_FILES,
        split="temporal test window 35-49: steps 35-42 vs 43-49", seeds=el["seeds"], model=HGB,
        metrics={"recall_pre": e3["pre"]["recall_mean"], "recall_post": e3["post"]["recall_mean"],
                 "pr_auc_pre": e3["pre"]["pr_auc_mean"], "pr_auc_post": e3["post"]["pr_auc_mean"],
                 "illicit_pre": e3["pre"]["illicit"], "illicit_post": e3["post"]["illicit"],
                 "expected_illicit_calibrated_post": e3["post"]["expected_illicit_calibrated"]},
        ci={"recall_post_minus_pre": e3["recall"]["ci95"], "pr_auc_post_minus_pre": e3["pr_auc"]["ci95"],
            "brier_cal_post_minus_pre": e3["brier_cal"]["ci95"]},
        artifacts=[RES / "elliptic_results.json", RES / "elliptic_per_step.csv"]))

    rb = json.loads((RES / "elliptic_step_robustness.json").read_text())
    paths.append(tracking.record(
        "elliptic_step_block_intervals", study=STUDY, dataset="elliptic (REAL, anonymized)", data_paths=ELLIPTIC_FILES,
        split="as elliptic_benchmark_protocol; intervals resample whole test time steps", seeds=[0, 1, 2], model=HGB,
        metrics={"steps_where_random_model_beats_temporal": rb["steps_where_random_model_beats_temporal"],
                 "steps_compared": rb["steps_compared"],
                 "pre_steps_with_recall_at_least_0.6": rb["pre_steps_with_recall_at_least_0.6"],
                 "post_steps_with_recall_at_most_0.15": rb["post_steps_with_recall_at_most_0.15"]},
        ci={k: v for k, v in rb.items() if k.endswith("_ci95")},
        notes="Block = one time step (one connected component). Models refit with the same seeds; PR-AUC asserted "
              "equal to elliptic_results.json.",
        artifacts=[RES / "elliptic_step_robustness.json"]))

    pv = json.loads((RES / "paysim_vs_generator.json").read_text())
    summ = {(r["train"], r["eval"], r["features"], r["mode"]): r for r in pv["summary"]}
    metrics = {f"{t}->{e} | {f} | {m}__{k}": r[f"{k}_mean"] for (t, e, f, m), r in summ.items()
               for k in ("pr_auc", "recall", "precision")}
    sig = pv["signature"]
    paths.append(tracking.record(
        "paysim_vs_generator", study=STUDY, dataset="paysim_mirror and synthetic_paysim (both SYNTHETIC)",
        data_paths=PAYSIM_FILES,
        split="temporal 60/10/10/20 of TRANSFER+CASH_OUT rows; PaySim train keeps all frauds + 20% of legit "
              "(sample seed 12345)", seeds=pv["seeds"], model=HGB, features="26 native (benchmark _native_paysim)",
        metrics={**metrics, **{f"signature__{d}__{k}": v for d, s in sig.items() for k, v in s.items()
                               if isinstance(v, (int, float))}},
        ci={k: (v["ci95"] if isinstance(v, dict) else v) for k, v in pv["intervals"].items()},
        artifacts=[RES / "paysim_vs_generator.json", RES / "paysim_vs_generator_runs.csv"]))
    for p in paths:
        print(p.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
