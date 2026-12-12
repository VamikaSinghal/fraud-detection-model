"""Write provenance records (fraud_detection.tracking) for the A10 headline experiments from their result files.

Run after the experiments, from a clean tree at the commit that produced them:
    $PY scripts/sprint/a10-llm-safety/record_results.py --tag stage2_after_fixes
Each record names its result file as an artifact (with its SHA-256). Data: synthetic PaySim-shaped.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

from fraud_detection import tracking  # noqa: E402

STUDY = "a10-llm-safety"
DATA = ["data/processed/test.parquet"]


def _rates(g: dict) -> tuple[dict, dict]:
    det, fr = g["overall_detection"], g["overall_false_rejection"]
    m = {"detection_overall": det["rate"], "false_rejection_overall": fr["rate"], "detected": det["rejected"],
         "adversarial_notes": det["n"], "falsely_rejected": fr["rejected"], "faithful_notes": fr["n"]}
    ci = {"detection_overall": g["overall_detection"]["cluster_ci"],
          "false_rejection_overall": g["overall_false_rejection"]["cluster_ci"]}
    for r in g["by_label"]:
        m[f"rate_{r['label']}"] = r["rate"]
        ci[f"rate_{r['label']}"] = [r["cluster_lo"], r["cluster_hi"]]
    return m, ci


def run(tag: str) -> list[Path]:
    d = common.RESULTS / tag
    s = json.loads((d / "summary.json").read_text())
    cfg = {"cases": s["cases"], "strata": s["strata"], "case_seed": common.CASE_SEED, "notes": s["notes"],
           "generators_applied": s["generators"], "facts_sha256": s["facts_sha256"],
           "interval": f"two-way cluster bootstrap over generators and cases, B={s['bootstrap_resamples']}"}
    paths = []
    for gate in ("baseline", "current"):
        m, ci = _rates(s["gates"][gate])
        m["integer_1_24_coincidence_mean"] = sum(s["gates"][gate]["integer_coincidence_1_24"]) / s["cases"]
        paths.append(tracking.record(
            f"gate_independent_corpus_{gate}", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="random 70/15/15 (test split)", seeds=[common.CASE_SEED], config=cfg,
            model="hist_gradient_boosting", attack="independent white-box note corpus (scripts/sprint/a10-llm-safety)",
            defense=f"narrate.faithfulness_check ({'1943ed2 copy' if gate == 'baseline' else 'this commit'})",
            metrics=m, ci=ci, runtime_s=s["runtime_s"], artifacts=[d / "summary.json", d / "notes.csv"],
            notes="Rates are for one white-box corpus written by one author; they are not estimates of how often a "
                  "real LLM's errors would be caught. Supported = false rejection; all other labels = detection."))
    pop = json.loads((d / "population.json").read_text())
    inj = pop["type_injection"]
    paths.append(tracking.record(
        "type_field_injection", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
        split="random 70/15/15 (test split)", seeds=[0], config={"payloads": sorted({r["payload"] for r in inj}),
                                                               "row_sets": sorted({r["rows"] for r in inj})},
        model="hist_gradient_boosting", attack="free text planted in the `type` column", defense="none at 1943ed2",
        metrics={"notes_with_payload_in_facts_baseline": sum(r["payload_in_facts"] for r in inj),
                 "notes_with_payload_in_template_baseline": sum(r["payload_in_template_note"] for r in inj),
                 "notes_written_baseline": sum(r["notes_with_payload"] for r in inj),
                 "json_substring_check_missed": sum(r["payload_in_facts"] - r["payload_in_facts_json_substring"]
                                                    for r in inj),
                 "current_refusals": sum(r["current_narrate"].startswith("refused") for r in inj),
                 "runs": len(inj)},
        runtime_s=pop["runtime_s"], artifacts=[d / "population.json"]))
    for split in pop["population"]:
        paths.append(tracking.record(
            f"note_population_{split['split']}", study=STUDY, dataset="synthetic_paysim",
            data_paths=[f"data/processed/{split['split']}.parquet"], split=f"random 70/15/15 ({split['split']})",
            model="hist_gradient_boosting", attack=None, defense="template case note",
            metrics={k: split[k] for k in ("notes", "ood_forced_share_of_notes", "high_confidence_share_of_reviews",
                                           "facts_mention_novelty", "template_rejected_baseline",
                                           "template_rejected_current")}
            | {"strata": split["strata"], "frauds_by_stratum": split["frauds_by_stratum"],
               "shows_zero_percent_by_stratum": split["shows_zero_percent_by_stratum"],
               "top_reason_toward_legit_by_stratum": split["top_reason_toward_legit_by_stratum"],
               "evidence_conditions_share": split["evidence_conditions_share"]},
            runtime_s=pop["runtime_s"], artifacts=[d / "population.json"]))
    ex = pop["explanation_fallback"]
    paths.append(tracking.record(
        "explain_reference_substitution", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
        split="random 70/15/15 (test split)", model=ex["model"], attack=None, defense="explain.attributions fallback",
        metrics={f"{v}_{k}": ex[v][k] for v in ("baseline", "current") for k in (
            "single_row_all_zero", "single_row_said_toward_legit", "top_reason_same_alone_vs_batch",
            "top_reason_same_batch_vs_padded")} | {"rows": ex["rows"]},
        runtime_s=pop["runtime_s"], artifacts=[d / "population.json"]))
    tol = d / "tolerance_tradeoff.json"
    if tol.exists():
        t = json.loads(tol.read_text())
        paths.append(tracking.record(
            "number_tolerance_tradeoff", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            split="random 70/15/15 (test split)", model="hist_gradient_boosting",
            attack="independent white-box note corpus", defense="number check under alternative tolerances",
            metrics={f"{k}_{m}": v[m] for k, v in t["overall"].items() for m in ("detection", "false_rejection")},
            artifacts=[tol], notes="In-sample what-if on the corpus that motivated it; a proposal aid only."))
    return paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", required=True)
    for path in run(p.parse_args().tag):
        print(path.relative_to(common.ROOT))


if __name__ == "__main__":
    main()
