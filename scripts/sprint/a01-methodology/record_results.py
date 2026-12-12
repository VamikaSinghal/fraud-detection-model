"""Register the A01 headline experiments in the provenance registry (experiments/registry/a01-methodology/).

Reads the result files written by the exp_*.py scripts and records one entry per headline with
`fraud_detection.tracking.record`. Run it after committing the code that produced the results.

    $PY scripts/sprint/a01-methodology/record_results.py
"""

import json
import sys

from common import OUT, STUDY

from fraud_detection import tracking

DATA = ["data/raw/synthetic.csv"]


def load(name):
    p = OUT / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def main():
    written = []
    d = load("history_causality")
    if d:
        written.append(tracking.record(
            "history_truncation_invariance", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="none (whole file)", seeds=[7], config={"cutoffs": list(d["truncation"])},
            metrics={"columns_with_differences_after_truncation": sum(len(v["columns_with_differences"])
                                                                      for v in d["truncation"].values()),
                     "columns_with_differences_after_future_rewrite": sum(len(v["columns_with_differences"])
                                                                          for v in d["future_rewrite"].values()),
                     "fraud_rows_changed_by_file_order_tie_rule": d["ties"]["dest"][
                         "fraud_rows_changed_by_file_order_tie_rule"]},
            runtime_s=d["runtime_s"], artifacts=[OUT / "history_causality.json"],
            notes="after the sequence.py fix; before the fix see history_causality_before_fix.json"))
    d = load("decision_time")
    if d:
        s = d["summary"]
        written.append(tracking.record(
            "decision_time_features", study=STUDY, dataset="synthetic_paysim",
            data_paths=["data/processed/train.parquet", "data/processed/val.parquet", "data/processed/test.parquet"],
            split="shipped random 70/15/15 + fresh draws 101-103", seeds=[0, 1, 2], model="hist_gradient_boosting",
            config={"variants": {k: len(v) for k, v in d["variants"].items()}},
            metrics={f"{v}_{m}": s[v][m]["mean"] for v in s for m in ("test_pr_auc", "fresh_pr_auc", "fresh_recall")},
            ci={f"{v}_fresh_pr_auc_seed_t95": s[v]["fresh_pr_auc"]["ci95"] for v in s},
            runtime_s=d["runtime_s"], artifacts=[OUT / "decision_time.json"]))
    d = load("hardening_early_stopping")
    if d:
        written.append(tracking.record(
            "hardening_early_stopping", study=STUDY, dataset="synthetic_paysim",
            data_paths=["data/processed/train.parquet", "data/processed/test.parquet"],
            split="shipped random 70/15/15 + fresh draws 101-103", seeds=list(d["seeds"]),
            model="hist_gradient_boosting", defense="adversarial_training",
            metrics={k: v for k, v in d["summary"].items() if k.endswith("|mean")} or {"rows": len(d["rows"])},
            runtime_s=d["runtime_s"], artifacts=[OUT / "hardening_early_stopping.json"]))
    for part in ("unpaired", "paired"):
        d = load(f"splits_{part}")
        if not d:
            continue
        if part == "paired":
            metrics = {f"{k}_{m}": v["pooled_rows"][m]["mean"] for k, v in d.items() if isinstance(v, dict)
                       and "pooled_rows" in v for m in ("pr_auc", "recall")}
            ci = {f"{k}_{m}": v["pooled_rows"][m]["ci95"] for k, v in d.items() if isinstance(v, dict)
                  and "pooled_rows" in v for m in ("pr_auc", "recall")}
        else:
            metrics = {f"{k}_{m}": v[m]["mean"] for k, v in d["summary"].items() for m in ("pr_auc", "recall")}
            ci = {f"{k}_{m}": v[m].get("ci95") for k, v in d["summary"].items() for m in ("pr_auc", "recall")}
        written.append(tracking.record(
            f"splits_{part}", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="random / destination-grouped / temporal", seeds=[0, 1, 2], model="hist_gradient_boosting",
            metrics=metrics, ci=ci, runtime_s=d["runtime_s"], artifacts=[OUT / f"splits_{part}.json"]))
    d = load("validation_optimism")
    if d:
        written.append(tracking.record(
            "validation_optimism", study=STUDY, dataset="synthetic_paysim",
            data_paths=["data/processed/train.parquet", "data/processed/val.parquet", "data/processed/test.parquet"],
            split="shipped random 70/15/15 + fresh draws 101-103", seeds=[42, 0, 1, 2, 3, 4],
            model="hist_gradient_boosting",
            metrics={**{f"winners_curse_{k}": v for k, v in d["winners_curse"].items()},
                     **{f"tuning_gain_{k}": v for k, v in d["tuning_gain"].items() if not isinstance(v, list)},
                     "spearman_val_fresh": d["rank_agreement"]["spearman_val_fresh"],
                     "release_gate_holds_of_5_equivalent": d.get("release_gate_on_equivalent_challengers", {}).get(
                         "holds")},
            ci={"tuning_gain_fresh": d["tuning_gain"].get("fresh_ci95")},
            runtime_s=d["runtime_s"], artifacts=[OUT / "validation_optimism.json"]))
    d = load("duplicates")
    if d:
        written.append(tracking.record(
            "train_test_duplicates", study=STUDY, dataset="synthetic_paysim",
            data_paths=["data/processed/train.parquet", "data/processed/test.parquet"], split="shipped random",
            metrics={"content_duplicates": d["content_duplicates"]["test_rows_with_identical_train_content"],
                     "content_duplicate_frauds": d["content_duplicates"]["of_which_frauds"],
                     "nn_distance_test_vs_fresh_p": d["fraud_nearest_train_fraud_distance"][
                         "mannwhitney_test_vs_fresh_p"]},
            runtime_s=d["runtime_s"], artifacts=[OUT / "duplicates.json"]))
    d = load("bootstrap_coverage")
    if d:
        written.append(tracking.record(
            "bootstrap_coverage", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="random 70/15/15 on fresh draws 201-220", seeds=[r["seed"] for r in d["runs"]],
            model="hist_gradient_boosting",
            metrics={f"{m}_{k}_{c}": v[c] for m, dd in d["coverage"].items() for k, v in dd.items()
                     for c in ("conditional_coverage", "procedure_coverage", "mean_width")},
            runtime_s=d["runtime_s"], artifacts=[OUT / "bootstrap_coverage.json"]))
    hashes = (OUT.parent.parent.parent / "scripts" / "sprint" / "a01-methodology")
    note = "ran from the working tree before commit; SHA-256 of the script at run time: "
    d = load("model_seed_one_split")
    if d:
        written.append(tracking.record(
            "early_stopping_lottery", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="random 70/15/15, split seed 0 of the shipped file", seeds=[r["model_seed"] for r in d["rows"]],
            model="hist_gradient_boosting",
            metrics={"fresh_pr_auc_min": d["spread"]["truth_pr_auc"][0],
                     "fresh_pr_auc_max": d["spread"]["truth_pr_auc"][1],
                     "n_iter_min": d["spread"]["n_iter"][0], "n_iter_max": d["spread"]["n_iter"][1],
                     "spearman_n_iter_fresh_pr_auc": d["spearman_niter_truth"]},
            runtime_s=d["runtime_s"], artifacts=[OUT / "model_seed_one_split.json"],
            notes=note + _sha(hashes / "exp_model_seed.py")))
    d = load("early_stopping_rules")
    if d:
        s = d["summary"]
        written.append(tracking.record(
            "early_stopping_rules", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="random 70/15/15, split seed 0 of the shipped file", seeds=[0, 1, 2, 3, 4],
            model="hist_gradient_boosting",
            metrics={f"{rule}_fresh_pr_auc_{stat}": s[f"truth_pr_auc|{stat}"][rule]
                     for rule in s["truth_pr_auc|mean"] for stat in ("mean", "min", "max")},
            runtime_s=d["runtime_s"], artifacts=[OUT / "early_stopping_rules.json"],
            notes=note + _sha(hashes / "exp_early_stop.py")))
    d = load("early_stopping_shipped_split")
    if d:
        written.append(tracking.record(
            "early_stopping_patience_shipped_split", study=STUDY, dataset="synthetic_paysim",
            data_paths=["data/processed/train.parquet", "data/processed/val.parquet", "data/processed/test.parquet"],
            split="shipped random 70/15/15", seeds=[r["model_seed"] for r in d["rows"]],
            model="hist_gradient_boosting",
            metrics={"fresh_pr_auc_mean": d["mean"]["truth_pr_auc"], "fresh_pr_auc_min": d["min"]["truth_pr_auc"],
                     "fresh_pr_auc_max": d["max"]["truth_pr_auc"], "test_pr_auc_mean": d["mean"]["test_pr_auc"]},
            runtime_s=d["runtime_s"], artifacts=[OUT / "early_stopping_shipped_split.json"],
            notes=note + _sha(hashes / "exp_early_stop_shipped.py")))
    d = load("ap_small_sample_bias")
    if d:
        written.append(tracking.record(
            "pr_auc_small_sample_bias", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="fresh draws 101-103 cut into 45,000-row chunks", seeds=[0], model="hist_gradient_boosting",
            metrics={"bias": d["chunk_pr_auc_bias"], "chunk_sd": d["chunk_pr_auc_sd"], "pool": d["pool_pr_auc"]},
            ci={"chunk_pr_auc_central95": d["chunk_pr_auc_p2.5_p97.5"]}, runtime_s=d["runtime_s"],
            artifacts=[OUT / "ap_small_sample_bias.json"], notes=note + _sha(hashes / "exp_ap_bias.py")))
    d = load("history_fix_effect")
    if d:
        written.append(tracking.record(
            "history_fix_effect", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="shipped random 70/15/15", seeds=[42], model="hist_gradient_boosting",
            metrics={"max_abs_test_score_difference": d["max_abs_test_score_difference"],
                     "max_abs_history_value_change": d["max_abs_history_value_change"]},
            runtime_s=d["runtime_s"], artifacts=[OUT / "history_fix_effect.json"],
            notes=note + _sha(hashes / "exp_fix_effect.py")))
    d = load("split_seeds_shipped_file")
    if d:
        written.append(tracking.record(
            "split_seeds_shipped_file", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="seven random 70/15/15 splits of the shipped file", seeds=[r["split_seed"] for r in d["rows"]],
            model="hist_gradient_boosting",
            metrics={"test_pr_auc_sd": d["test_pr_auc_sd"], "truth_pr_auc_sd": d["truth_pr_auc_sd"],
                     "test_minus_truth_mean": d["test_minus_truth_mean"]},
            runtime_s=d["runtime_s"], artifacts=[OUT / "split_seeds_shipped_file.json"],
            notes=note + _sha(hashes / "exp_split_seeds.py")))
    for p in written:
        print("recorded", p)
    return 0


def _sha(path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    sys.exit(main())
