"""Write the audit's headline experiments into the registry (experiments/registry/a15-reproducibility/).

    $PY scripts/sprint/a15-reproducibility/record_results.py [EXPERIMENT_NAME ...]

Reads the result files the other scripts in this directory wrote under experiments/results/a15-reproducibility/ and
records one registry entry per headline experiment with `fraud_detection.tracking.record`. It runs nothing itself, so
commit the scripts and results first: the recorded commit then contains the code that produced them. A record is
never overwritten; running this twice adds a second set with a later timestamp, so name the experiments to record
when only some are new.
"""

import json
import sys
from pathlib import Path

from fraud_detection import tracking

REPO = Path(__file__).resolve().parents[3]
RES = REPO / "experiments" / "results" / "a15-reproducibility"
STUDY = "a15-reproducibility"
SYNTH_SHA = "ccd154d720c0020e31ea15027f707cb1a696ae60da4a7d6f1c07cc709c98636d"
ONLY: set[str] = set()  # experiment names given on the command line; empty means all


def load(name: str) -> dict | None:
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def rec(name: str, metrics: dict, *, config: dict, artifacts: list[str], notes: str, model=None, seeds=(42,),
        split="random 70/15/15 (stratified), seed 42"):
    if ONLY and name not in ONLY:
        return
    path = tracking.record(name, study=STUDY, dataset="synthetic_paysim", dataset_fingerprint=SYNTH_SHA, split=split,
                           seeds=list(seeds), config=config, model=model, metrics=metrics,
                           artifacts=[str(RES / a) for a in artifacts], notes=notes)
    print("recorded", path.relative_to(REPO))


def headline(run: str) -> dict:
    p = RES / "runs" / run / "models" / "test_metrics.json"
    val = RES / "runs" / run / "models" / "metrics_val.json"
    if not p.exists():
        return {}
    best = json.loads(val.read_text())["best"]
    m = json.loads(p.read_text())[best]
    return {"best": best, **{k: m[k] for k in ("pr_auc", "precision", "recall", "threshold", "tp", "fp", "fn")}}


def main():
    f = load("fingerprint_forensics_hgb.json")
    if f:
        rec("fingerprint_depends_on_thread_count",
            {"predictions_bit_identical": f["predictions_bit_identical"],
             "attributes_that_differ": [d["attribute"] for d in f["estimator_attribute_differences"]],
             "legacy_fingerprint_a": f["a_file"]["pickle_fingerprint"],
             "legacy_fingerprint_b": f["b_file"]["pickle_fingerprint"],
             "estimator_fingerprint_equal": f.get("estimator_fingerprint_equal"),
             "test_rows": f["test_rows"]},
            config={"a": "baseline regeneration, OMP_NUM_THREADS=2", "b": "owner's model of 24 November, 8 threads"},
            artifacts=["fingerprint_forensics_hgb.json", "compare_threads_2_vs_8.json"], model="hist_gradient_boosting",
            notes="Two fits of the same data and parameters; the only fitted attribute that differs is "
                  "_bin_mapper.n_threads. Deterministic observation, no sampling uncertainty.")
    h = load("compare_hashseed_0_vs_123.json")
    if h:
        rec("pythonhashseed_0_vs_123",
            {**h["summary"], "data_and_model_files_identical": sum(h["binary_files_identical"].values()),
             "data_and_model_files_compared": len(h["binary_files_identical"]),
             "figures_identical": h["figures"]["identical"], "figures_compared": h["figures"]["compared"],
             "substantive_files": sorted(h["substantive"])},
            config={"rows": 100_000, "plan": "core (17 steps)", "PYTHONHASHSEED": [0, 123]},
            artifacts=["compare_hashseed_0_vs_123.json"],
            notes="The files flagged substantive differ only in the size+mtime data fingerprint (fixed afterwards) "
                  "and the seconds column of the tuning table. 100,000-row synthetic file, 20 test frauds.")
    r = load("rf_determinism.json")
    if r:
        rec("forest_scoring_is_not_bit_reproducible",
            {"distinct_outputs_saved_n_jobs": r["saved_n_jobs"]["distinct_outputs"],
             "repeats": r["saved_n_jobs"]["repeats"], "max_abs_difference": r["saved_n_jobs"]["max_abs_difference"],
             "rows_that_differ": r["saved_n_jobs"]["rows_that_differ"],
             "distinct_outputs_n_jobs_1": r["n_jobs_1"]["distinct_outputs"],
             "distinct_decision_vectors": r["saved_n_jobs"].get("distinct_decision_vectors"),
             "joblib_hash_distinct_in_4_processes": r.get("joblib_hash_distinct_values"),
             "pickle_fingerprint_distinct_in_4_processes": r.get("pickle_fingerprint_distinct_values"),
             "estimator_fingerprint_distinct_in_4_processes": r.get("estimator_fingerprint_distinct_values")},
            config={"model_file": "models/random_forest.joblib (baseline)", "test_rows": r["test_rows"]},
            artifacts=["rf_determinism.json", "rf_hash_mechanism.json"], model="random_forest",
            notes="One unchanged file. Differences are one unit in the last place; no decision at the validation "
                  "threshold and no 4-decimal metric changed.")
    xa, xb = headline("xgb_tune_train_eval"), headline("tuned_first")
    if xa:
        val = json.loads((RES / "runs" / "xgb_tune_train_eval" / "models" / "metrics_val.json").read_text())
        full = load("runs/xgb_tuned_first/snapshot.json") or {}
        bullets = load("readme_bullets.json") or {}
        differing = (bullets.get("bullets_with_different_numbers_vs_first") or {}).get("xgb_tuned_first")
        rec("openmp_runtime_changes_the_selected_model",
            {"with_xgboost": xa, "without_xgboost": xb or None,
             "val_pr_auc": {k: v["val_pr_auc"] for k, v in val.items() if isinstance(v, dict)},
             "quick_start_failed_steps_with_xgboost": [s["step"] for s in full.get("steps", []) if s["rc"]],
             "readme_bullets_differing_from_committed": None if differing is None else len(differing)},
            config={"rows": 300_000, "plan": "tune, train, evaluate",
                    "how": "DYLD_FALLBACK_LIBRARY_PATH -> scikit-learn's bundled libomp; nothing installed"},
            artifacts=["runs/xgb_tune_train_eval/snapshot.json", "runs/xgb_train_only/snapshot.json"],
            model="xgboost vs hist_gradient_boosting",
            notes="Single training seed, 58 validation and 58 test frauds: the two models are not statistically "
                  "distinguishable; the point is that the deterministic selection, and so every downstream report, "
                  "changes with a system library. Tested on macOS arm64 only.")
    for name, a, b, note in (
            ("readme_literal_order_vs_committed", "literal", "ref:4e2fb2f",
             "README quick start in printed order (train and evaluate before tune) against the committed reports."),
            ("tuned_first_vs_committed", "tuned_first", "ref:4e2fb2f",
             "Tune before train at the sprint branch head against the reports committed before the sprint."),
            ("reproduce_recipe_vs_committed", "reproduce_xgb_present", "ref:4e2fb2f",
             "The `make reproduce` order with xgboost loadable against the committed reports.")):
        c = load(f"compare_{a}_vs_{b.replace('ref:', 'committed_')}.json")
        if c:
            snap = load(f"runs/{a}/snapshot.json") or {}
            rec(name, {**c["summary"], "substantive_files": sorted(c["substantive"]),
                       "headline": headline(a),
                       "failed_steps": [s["step"] for s in snap.get("steps", []) if s["rc"]]},
                config={"rows": 300_000, "run": a, "against": b, "commit_run": snap.get("git_commit")},
                artifacts=[f"compare_{a}_vs_{b.replace('ref:', 'committed_')}.json", f"runs/{a}/snapshot.json"],
                notes=note + " Timing-only differences are counted separately from substantive ones.")
    c = load("compare_reproduce_vs_tuned_first.json")
    if c:
        json_files = [n for n in c["identical"] + c["timing_only"] + list(c["substantive"])
                      if n.startswith("models/") and n.endswith(".json")]
        rec("full_size_determinism_hashseed_threads_xgboost",
            {**c["summary"], "study_json_files": len(json_files),
             "study_json_substantively_different": sorted(n for n in c["substantive"] if n.startswith("models/")),
             "substantive_files": sorted(c["substantive"]),
             "models_with_equal_estimator_fingerprint": sum(bool(m["estimator_fingerprint_equal"])
                                                            for m in c["models"].values()),
             "models_with_bit_identical_predictions": sum(m["predictions_bit_identical"]
                                                          for m in c["models"].values()),
             "models_compared": len(c["models"]), "figures_identical": c["figures"]["identical"],
             "figures_compared": c["figures"]["compared"], "figures_different": c["figures"]["different"]},
            config={"rows": 300_000, "a": c["env"]["a"], "b": c["env"]["b"], "xgboost_loadable": c["env"]["xgboost"],
                    "a_plan": "reproduce (named candidates, documents last)", "b_plan": "tuned_first"},
            artifacts=["compare_reproduce_vs_tuned_first.json", "runs/reproduce_xgb_present/snapshot.json",
                       "runs/tuned_first/snapshot.json"],
            notes="Hash seed, thread count and xgboost availability changed together, once. The substantive files "
                  "differ in document order (three README bullets present instead of 'Not run'), staleness lines "
                  "and the legacy pickle fingerprint; no study JSON differs.")
    d = load("data_determinism.json")
    if d:
        rec("synthetic_generator_determinism",
            {"all_identical_across_environments": d["all_identical_across_environments"],
             "seeds_checked": len(d["seeds"]), "distinct_files_across_seeds": d["distinct_files_across_seeds"],
             "default_seed_matches_committed_sha": d.get("default_seed_matches_committed_sha")},
            config={"rows": d["rows"],
                    "environments": ["PYTHONHASHSEED=0, 2 threads", "PYTHONHASHSEED=123, 8 threads"]},
            artifacts=["data_determinism.json"], seeds=[s["seed"] for s in d["seeds"]], split=None,
            notes="Same machine, same library versions; another platform was not tested.")
    c = load("compare_reproduce_final_vs_reproduce_xgb_present.json")
    if c:
        snap = load("runs/reproduce_final/snapshot.json") or {}
        rec("same_environment_repeat_of_the_reproduce_recipe",
            {**c["summary"], "substantive_files": sorted(c["substantive"]),
             "data_and_model_files_byte_identical": sum(c["binary_files_identical"].values()),
             "data_and_model_files_compared": len(c["binary_files_identical"]),
             "stored_numbers_that_differ": c["substantive"].get("models/privacy.json", {}).get("examples", []),
             "figures_identical": c["figures"]["identical"], "figures_compared": c["figures"]["compared"],
             "figures_different": c["figures"]["different"], "headline": headline("reproduce_final"),
             "failed_steps": [s["step"] for s in snap.get("steps", []) if s["rc"]],
             "steps": len(snap.get("steps", []))},
            config={"rows": 300_000, "a": c["env"]["a"], "b": c["env"]["b"], "xgboost_loadable": c["env"]["xgboost"],
                    "a_plan": "reproduce, final order (lineage before the documents)",
                    "b_plan": "reproduce, first version (no lineage pass before the documents)"},
            artifacts=["compare_reproduce_final_vs_reproduce_xgb_present.json", "runs/reproduce_final/snapshot.json",
                       "runs/reproduce_xgb_present/snapshot.json"],
            notes="One pair of runs in the same environment. Four documents differ because the second run has a "
                  "lineage pass before them; one stored training loss of a retrained random forest differs in its "
                  "last digit (thread-order summation); shap_summary.png differs because shap draws it with "
                  "numpy's unseeded global generator.")


if __name__ == "__main__":
    ONLY.update(sys.argv[1:])
    main()
