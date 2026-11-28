"""Record the architecture review's headline measurements in the experiment registry
(experiments/registry/a11-architecture/), from the result files the other scripts in this folder wrote.

Run after committing the code that produced them, so each record's git commit describes it:
    $PY scripts/sprint/a11-architecture/record_results.py
"""

import json
from pathlib import Path

from fraud_detection import tracking

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "experiments" / "results" / "a11-architecture"
STUDY = "a11-architecture"
SYNTH = "synthetic_paysim"


def _load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def main():
    written = []
    static = _load("static_baseline/summary.json")
    if static:
        written.append(tracking.record(
            "static_architecture_metrics", study=STUDY, dataset="source_code", split=None,
            config={"scope": "src/fraud_detection at the sprint base, before this review's changes",
                    "complexity": "McCabe: 1 + decisions (if, loops, except, assert, ternary, comprehension "
                                  "clauses, boolean operands - 1)"},
            metrics={k: v for k, v in static.items() if isinstance(v, int | float)},
            artifacts=[RES / "static_baseline" / "summary.json"],
            notes="ast-only static analysis; no code executed. scripts/sprint/a11-architecture/archgraph.py"))
    before, after = _load("missing_artifacts_before.json"), _load("missing_artifacts_after.json")
    if before and after:
        metrics = {}
        for tag, res in (("before", before), ("after", after)):
            for doc, r in res["documents"].items():
                key = doc.split(".")[0].split(" ")[0].lower()
                metrics[f"{key}_silent_{tag}"] = r["counts"].get("silent", 0)
                metrics[f"{key}_named_{tag}"] = r["counts"].get("named", 0)
                s = res["make_all_scenario"][doc]
                metrics[f"{key}_make_all_absent_named_{tag}"] = len(s["named"])
                metrics[f"{key}_make_all_absent_read_{tag}"] = len(s["named"]) + len(s["not_named"])
                metrics[f"{key}_make_all_wrong_make_trust_hints_{tag}"] = s["run_make_trust_hints"]
        written.append(tracking.record(
            "missing_artifact_visibility", study=STUDY, dataset=SYNTH,
            data_paths=sorted((RES / "golden" / "models").glob("*.json")), split="random 70/15/15 (baseline)",
            config={"method": "remove one JSON artifact at a time and rebuild MODEL_CARD.md, THREAT_MODEL.md and the "
                              "README summary; silent = text changed without a not-available marker"},
            metrics=metrics, artifacts=[RES / "missing_artifacts_before.json", RES / "missing_artifacts_after.json"],
            notes="before = sprint base code; after = this branch"))
    eq = _load("input_paths.json")
    if eq:
        written.append(tracking.record(
            "input_definition_equivalence", study=STUDY, dataset=SYNTH,
            data_paths=[ROOT / "data" / "processed" / "test.parquet"], split="random 70/15/15 (baseline), test",
            model="hist_gradient_boosting (models/best.joblib)",
            config={"compare": "train.load_split('test') vs features.matrix(bundle, test)"},
            metrics={"rows": eq["rows"], "max_abs_score_diff": eq["max_abs_score_diff"],
                     "decisions_differ_at_threshold": eq["decisions_differ_at_threshold"],
                     "columns_with_different_dtype": len(eq["dtypes_differ"]),
                     **{f"max_abs_score_diff_{k}": v
                        for k, v in eq.get("max_abs_score_diff_by_saved_model", {}).items()}},
            artifacts=[RES / "input_paths.json"]))
    ro = _load("readme_order.json")
    if ro:
        written.append(tracking.record(
            "readme_order_untuned_model", study=STUDY, dataset=SYNTH, split="random 70/15/15", seeds=[42],
            model=ro["readme_order_best"],
            config={"order": "synth -> data -> train -> evaluate with no tuned_params.json (README / make real order)"},
            metrics={"test_pr_auc_readme_order": ro["readme_order"]["pr_auc"],
                     "test_pr_auc_documented_tune_first": ro["documented_tune_first"]["pr_auc"],
                     "recall_readme_order": ro["readme_order"]["recall"],
                     "precision_readme_order": ro["readme_order"]["precision"],
                     "threshold_readme_order": ro["readme_order"]["threshold"]},
            runtime_s=ro["seconds"], artifacts=[RES / "readme_order.json"],
            notes="single seed (42), the documented configuration; 58 test frauds"))
    own = ("experiments/results/a11-architecture/", "scripts/sprint/a11-architecture/", "docs/architecture_review.md",
           "tests/test_sprint_architecture.py")
    for fname, tag in (("test_writes.json", "sprint_base"), ("test_writes_after.json", "this_branch")):
        tw = _load(fname)
        if not tw:
            continue
        created = [f for f in tw["created"] if not f.startswith(own)]
        written.append(tracking.record(
            f"test_suite_repository_writes_{tag}", study=STUDY, dataset="repository_files", split=None,
            config={"command": " ".join(tw["command"][-4:]), "files_before": tw["files_before"], "code": tag},
            metrics={"created_by_suite": len(created), "modified": len(tw["modified"]), "deleted": len(tw["deleted"]),
                     "tracked_changed": len(tw["tracked_changed"]), "exit_code": tw["exit_code"]},
            runtime_s=tw["seconds"], artifacts=[RES / fname],
            notes="files this review wrote from other commands during the run are excluded from created_by_suite; "
                  "pytest tail: " + " ".join(tw["tail"][-1:])))
    for p in written:
        print(f"recorded {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
