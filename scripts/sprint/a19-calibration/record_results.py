"""Write the headline results of the calibration study into the experiment registry (sprint a19-calibration).

Reads experiments/results/a19-calibration/*.json (written by e1..e8) and records one registry entry per experiment
with `fraud_detection.tracking.record`. Run it after committing the code that produced the result files:

    $PY scripts/sprint/a19-calibration/record_results.py

Every experiment is seeded and deterministic. The commit an entry records is the commit at which this script ran,
not the commit at which the experiment ran: it describes the result files only if the experiment scripts and lib.py
are unchanged between the two (check with `git diff <run commit> <recorded commit> -- scripts/sprint/a19-calibration/`).
For the entries recorded at 58efb16 that holds, but E3 to E8 were run earlier and not re-run at that commit (see
"Reproduction" in docs/calibration_research.md). Synthetic PaySim-shaped data from `fraud_detection.synth` only.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib  # noqa: E402

from fraud_detection import tracking  # noqa: E402

DATASET = "synthetic_paysim (shipped splits + fresh files from synth.generate)"
MODEL = "hist_gradient_boosting (models/best.joblib)"
SPLIT = "calibrators fitted on the shipped validation split or on pieces of 30 pool files; scored on 30 other files"


def load(name):
    p = lib.RESULTS / name
    return json.loads(p.read_text()) if p.exists() else None


def rec(name, metrics, ci=None, config=None, seeds=(), artifacts=(), notes="", attack=None, runtime=None):
    path = tracking.record(name, study=lib.STUDY, dataset=DATASET, metrics=metrics, ci=ci or {},
                           data_paths=["data/processed/train.parquet", "data/processed/val.parquet",
                                       "data/processed/test.parquet"],
                           split=SPLIT, seeds=list(seeds), config=config or {}, model=MODEL, attack=attack,
                           defense="probability calibration", runtime_s=runtime,
                           artifacts=[lib.RESULTS / a for a in artifacts], notes=notes)
    print("recorded", path.name)


def main():
    ev, pool = list(lib.EVAL_SEEDS), list(lib.POOL_SEEDS)
    r = load("e1_methods.json")
    if r:
        pop = r["population"]
        m, c = {}, {}
        for k in ("isotonic", "platt", "beta", "prior", "bias", "raw"):
            e = pop["methods"][k]
            for q in ("brier", "logloss", "expected_over_observed", "cost_per_45k", "expected_cost_per_45k", "slope",
                      "share_frauds_p0", "ece_equal_mass_15_top1pct", "autoblock_recall"):
                m[f"{k}.{q}"] = e["estimate"][q]
                if q in e["ci95"]:
                    c[f"{k}.{q}"] = e["ci95"][q]
        for k in ("platt", "beta", "prior"):
            for q, d in pop["minus_isotonic"][k].items():
                m[f"{k}_minus_isotonic.{q}"] = d["delta"]
                c[f"{k}_minus_isotonic.{q}"] = d["ci95"]
        m["test.isotonic.brier"] = r["shipped_test"]["methods"]["isotonic"]["estimate"]["brier"]
        m["oracle_cost_per_45k"] = pop["oracle_cost_per_45k"]
        rec("e1_calibrators_on_population", m, c, {**r["config"], "fit": r["fit"], "rows": pop["rows"],
                                                  "frauds": pop["frauds"], "n_boot": pop["n_boot"]},
            seeds=ev, artifacts=["e1_methods.json"], runtime=r["runtime_s"],
            notes="Calibrators fitted once on the shipped validation split (59 frauds); cluster bootstrap over files.")
    r = load("e2_small_sets.json")
    if r:
        m, c = {}, {}
        for size, by in r["summary"].items():
            for k in ("isotonic", "platt", "beta"):
                for q in ("brier", "logloss", "cost_per_45k", "share_frauds_p0", "autoblock_recall", "raw_cut_bayes"):
                    m[f"n{size}.{k}.{q}.mean"] = by[k][q]["mean"]
                    m[f"n{size}.{k}.{q}.sd"] = by[k][q]["sd"]
                    c[f"n{size}.{k}.{q}.p05_p95"] = [by[k][q]["p05"], by[k][q]["p95"]]
        for size, d in r["paired"].items():
            for k, v in d.items():
                if "platt" in k:
                    m[f"n{size}.{k}"] = v["mean"]
                    c[f"n{size}.{k}"] = v["ci95"]
        rec("e2_calibration_set_size", m, c, r["config"], seeds=pool + ev,
            artifacts=["e2_small_sets.json", "e2_small_sets_fits.csv"], runtime=r["runtime_s"],
            notes="Spread across calibration sets is calibrator variance for the one shipped model. Intervals named "
                  "p05_p95 are percentiles across calibration sets, not confidence intervals.")
    r = load("e3_prevalence.json")
    if r:
        m, c = {}, {}
        for k, e in r["by_k"].items():
            m[f"k{k}.oracle_cost"] = e["oracle_cost_per_45k"]
            m[f"k{k}.raw_tuned_cost"] = e["raw_tuned"]["cost_per_45k"]
            for meth, v in e["methods"].items():
                m[f"k{k}.{meth}.stale_cost"] = v["stale"]["cost_per_45k"]
                m[f"k{k}.{meth}.stale_expected_over_observed"] = v["stale"]["expected_over_observed"]
                m[f"k{k}.{meth}.known_prior_cost"] = v["known_prior"]["cost_per_45k"]
                m[f"k{k}.{meth}.em_population_cost"] = v["em_population"]["cost_per_45k"]
                m[f"k{k}.{meth}.em_pi_hat_over_true"] = v["em_population"]["pi_hat_over_true"]
                m[f"k{k}.{meth}.em_windows_pi_hat_over_true"] = v["em_windows_45k"]["pi_hat_over_true_mean"]
                c[f"k{k}.{meth}.stale_cost"] = v["stale"]["ci95"]
                c[f"k{k}.{meth}.known_prior_cost"] = v["known_prior"]["ci95"]
        rec("e3_prevalence_shift", m, c, r["config"], seeds=ev, artifacts=["e3_prevalence.json"],
            runtime=r["runtime_s"], notes="Pure label shift by re-weighting frauds; costs per 45,000 rows.")
    r = load("e4_adversarial.json")
    if r:
        m, c = {}, {}
        for name, e in r["scenarios"].items():
            m[f"{name}.oracle_cost"] = e["oracle_cost_per_45k"]
            for meth, v in e["methods"].items():
                for q in ("mean_p_fraud", "expected_over_observed", "share_frauds_p0", "share_frauds_below_band",
                          "autoblock_recall", "logloss", "cost_per_45k", "regret_per_45k"):
                    m[f"{name}.{meth}.{q}"] = v[q]
                c[f"{name}.{meth}.mean_p_fraud"] = v["ci95"]["mean_p_fraud"]
            for meth, v in e.get("recalibrated_on_attacked_validation", {}).items():
                m[f"{name}.recalibrated_{meth}.regret_per_45k"] = v["regret_per_45k"]
                m[f"{name}.recalibrated_{meth}.expected_over_observed"] = v["expected_over_observed"]
        rec("e4_adversarial_drift", m, c, r["config"], seeds=r["config"]["eval_seeds"],
            artifacts=["e4_adversarial.json"], runtime=r["runtime_s"],
            attack="adversarial.ATTACKS applied to every fraud of the evaluation files",
            notes="Calibrators fitted on clean validation data; legitimate rows untouched.")
    r = load("e5_temporal.json")
    if r:
        m, c = {}, {}
        for meth, v in r["a_by_week"].items():
            d = v["last_minus_first_expected_over_observed"]
            m[f"a.{meth}.last_minus_first_expected_over_observed"] = d["delta"]
            c[f"a.{meth}.last_minus_first_expected_over_observed"] = d["ci95"]
        for meth, v in r["b_fit_early_eval_late"]["methods"].items():
            for q, x in v.items():
                m[f"b.{meth}.{q}.early_minus_late"] = x["early_minus_late"]
                c[f"b.{meth}.{q}.early_minus_late"] = x["ci95"]
        nm = r["c_next_month"]
        m["c.pr_auc_delta"] = nm["pr_auc"]["delta"]
        c["c.pr_auc_delta"] = nm["pr_auc"]["ci95"]
        m["c.share_of_rows_whose_score_changed"] = nm["share_of_rows_whose_score_changed"]
        for meth, v in nm["methods"].items():
            for q, x in v["next_minus_this"].items():
                m[f"c.{meth}.{q}.next_minus_this"] = x["delta"]
                c[f"c.{meth}.{q}.next_minus_this"] = x["ci95"]
            for q in ("fraud_blocked", "fraud_review", "fraud_allowed", "review_rows_per_45k"):
                m[f"c.{meth}.this.{q}"] = v["three_way_shipped_band"]["this"][q]
                m[f"c.{meth}.next.{q}"] = v["three_way_shipped_band"]["next"][q]
        rec("e5_temporal_drift", m, c, r["config"], seeds=ev + pool, artifacts=["e5_temporal.json"],
            runtime=r["runtime_s"],
            notes="The generator has no time trend; 'next month' shifts step by 744 hours and nothing else.")
    r = load("e6_segments.json")
    if r:
        m, c = {}, {}
        for name, v in r["calibrators"].items():
            m[f"{name}.overall_expected_over_observed"] = v["overall_expected_over_observed"]
            c[f"{name}.overall_expected_over_observed"] = v["overall_ci95"]
            tested = [g for g in v["groups"] if "p_holm" in g]
            m[f"{name}.groups_tested"] = len(tested)
            m[f"{name}.groups_holm_significant"] = sum(g["p_holm"] < 0.05 for g in tested)
            for g in tested:
                key = f"{name}.{g['segment']}.{g['group']}".replace(" ", "_")
                m[key] = g["expected_over_observed"]
                c[key] = g["ci95"]
        rec("e6_segment_calibration", m, c, r["config"], seeds=ev + pool, artifacts=["e6_segments.json"],
            runtime=r["runtime_s"], notes="Expected / observed frauds per segment group; Holm across groups.")
    r = load("e7_retrained.json")
    if r:
        m, c = {}, {}
        for name, v in r["summary"].items():
            for q in ("brier", "logloss", "expected_over_observed", "cost_per_45k", "regret_per_45k"):
                m[f"{name}.{q}.mean"] = v[q]["mean"]
                c[f"{name}.{q}.min_max"] = [v[q]["min"], v[q]["max"]]
        rec("e7_retrained_models", m, c, r["config"], seeds=r["config"]["train_files"] + r["config"]["eval_seeds"],
            artifacts=["e7_retrained.json"], runtime=r["runtime_s"],
            notes="Intervals named min_max are ranges over replicates (a handful), not confidence intervals.")
    r = load("e8_threshold.json")
    if r:
        m, c = {"oracle_cost_per_45k": r["oracle_cost_per_45k"],
                "shipped_tuned_threshold_cost": r["shipped_tuned_threshold"]["cost_per_45k"]}, {}
        for size, o in r["sizes"].items():
            for meth in ("tuned", "isotonic", "platt", "beta"):
                m[f"n{size}.{meth}.cost.mean"] = o[meth]["cost_per_45k"]["mean"]
                m[f"n{size}.{meth}.cost.max"] = o[meth]["cost_per_45k"]["max"]
                m[f"n{size}.{meth}.raw_cut.sd"] = o[meth]["raw_cut"]["sd"]
            for k, v in o["paired_cost"].items():
                m[f"n{size}.{k}"] = v["mean"]
                c[f"n{size}.{k}"] = v["ci95"]
            for k, v in o["optimism_in_sample"].items():
                m[f"n{size}.{k}.population_minus_in_sample_cost"] = v["mean"]
                c[f"n{size}.{k}.population_minus_in_sample_cost"] = v["ci95"]
        rec("e8_threshold_selection", m, c, {"sizes": {"59": 180, "390": 30}}, seeds=pool + ev,
            artifacts=["e8_threshold.json"], runtime=r["runtime_s"],
            notes="Cost of 'flag when ...' rules chosen on a calibration set, scored on the population.")


if __name__ == "__main__":
    main()
