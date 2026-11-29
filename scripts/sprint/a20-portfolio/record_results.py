"""Provenance records for the A20 headline results (`fraud_detection.tracking.record`, study a20-portfolio).

Reads only the result files the other scripts in this folder wrote under experiments/results/a20-portfolio/ and
writes one registry record per result. Run it after the code that produced the results is committed, from a clean
tree, so each record's commit describes that code; the scripts' own SHA-256 digests go into each record's config so
the link can be checked later.

Usage (from the worktree root): $PY scripts/sprint/a20-portfolio/record_results.py
"""

import hashlib
import json
import re
from pathlib import Path

from fraud_detection import tracking

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RES = ROOT / "experiments" / "results" / "a20-portfolio"
STUDY = "a20-portfolio"
DATA = ["data/raw/synthetic.csv"]
SPLIT = "random 70/15/15 (stratified), test 45,000 rows / 58 frauds"


def sha(*names) -> dict:
    return {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()[:16] for n in names}


def pytest_counts(log: Path) -> dict:
    text = log.read_text() if log.exists() else ""
    out = {}
    for n, word in re.findall(r"(\d+) (passed|failed|xfailed|xpassed|errors?)", text):
        out[word] = int(n)
    return out


def run_record(name: str, run: str, runs: dict, extra_config: dict, notes: str):
    r = runs[run]
    metrics = {"steps": r["n_steps"], "steps_nonzero_exit": len(r["failed"]), "total_wall_seconds": r["total_seconds"],
               "max_peak_rss_mb": r["max_peak_rss_mb"]}
    for row in r["steps"]:
        if row["step"] == "lineage-strict":
            metrics["lineage_strict_exit"] = row["exit"]
    m = r.get("test_metrics_hgb")
    if m:
        metrics.update({"test_pr_auc": m["pr_auc"], "test_precision": m["precision"], "test_recall": m["recall"],
                        "threshold": m["threshold"], "test_tp": m["tp"], "test_fp": m["fp"]})
    cmp_ = r.get("readme_summary_vs_committed")
    if cmp_:
        metrics.update({"readme_bullets_identical": len(cmp_["identical"]),
                        "readme_bullets_changed": len(cmp_["changed"])})
    log = RES / "runs" / run / "logs" / "pytest.out"
    if not log.exists():
        log = RES / "runs" / run / "logs" / "test.out"
    metrics.update({f"pytest_{k}": v for k, v in pytest_counts(log).items()})
    return tracking.record(name, study=STUDY, dataset="synthetic_paysim", data_paths=DATA, split=SPLIT, seeds=[42],
                           config={"code_commit": r["commit"], "failed_steps": r["failed"], **extra_config},
                           model="hist_gradient_boosting", metrics=metrics, notes=notes,
                           artifacts=[RES / "runs.json"])


def main():
    runs = json.loads((RES / "runs.json").read_text())
    written = []
    steps_sha = sha("run_steps.sh", "clean_copy.sh", "run_all.sh")
    if "literal" in runs:
        written.append(run_record("readme_quickstart_literal_order", "literal", runs,
                                  {"steps_file": sha("readme_literal.steps"), "scripts": steps_sha},
                                  "README quick start at 31ce390 followed in its own order on a clean copy"))
    if "tune_first" in runs:
        written.append(run_record("readme_quickstart_corrected_order", "tune_first", runs,
                                  {"steps_file": sha("tune_first.steps"), "scripts": steps_sha},
                                  "the README quick start of this branch, command for command, on a clean copy; "
                                  "feedback and poison left out (run in the literal check)"))
    if "ci" in runs:
        written.append(run_record("ci_workflow_on_clean_copy", "ci", runs,
                                  {"steps_file": sha("ci_replica.steps"), "scripts": steps_sha},
                                  ".github/workflows/ci.yml step by step; uv replaced by the shared virtualenv"))
    if "quickstart" in runs:
        written.append(run_record("quickstart_doc_on_clean_copy", "quickstart", runs,
                                  {"steps_file": sha("quickstart.steps"), "scripts": steps_sha},
                                  "docs/QUICKSTART.md command for command on a clean copy"))

    skew = json.loads((RES / "notebook_split_skew.json").read_text())
    sm = skew["shipped_model"]
    boot = sm["paired_bootstrap_notebook_minus_pipeline"]
    dd = sm["deployed_decision"]
    written.append(tracking.record(
        "notebook_02_split_skew", study=STUDY, dataset="synthetic_paysim", data_paths=DATA + ["data/processed"],
        split=SPLIT, seeds=[42] + [r["seed"] for r in skew.get("retrain", {}).get("runs", [])],
        config={"script": sha("notebook_split_skew.py"), "boot": boot["boot"], "resampling": boot["resampling"]},
        model="hist_gradient_boosting (models/best.joblib; retrains with models/tuned_params.json)",
        metrics={"pr_auc_pipeline_splits": round(sm["pipeline"]["pr_auc"], 4),
                 "pr_auc_notebook_splits": round(sm["notebook"]["pr_auc"], 4),
                 "pr_auc_diff": round(sm["notebook"]["pr_auc"] - sm["pipeline"]["pr_auc"], 4),
                 "recall_pipeline_splits": round(sm["pipeline"]["recall"], 4),
                 "recall_notebook_splits": round(sm["notebook"]["recall"], 4),
                 "auto_blocked_frauds_pipeline": dd["pipeline"]["fraud"]["fraud"],
                 "auto_blocked_frauds_notebook": dd["notebook"]["fraud"]["fraud"],
                 "test_rows_dest_history_changed": skew["history_differs_share"]["dest_prior_txns"]["test_rows"],
                 "test_frauds_dest_history_changed": skew["history_differs_share"]["dest_prior_txns"]["test_frauds"],
                 "retrain_pr_auc_diff_mean": skew.get("retrain", {}).get("pr_auc_diff_mean")},
        ci={"pr_auc_diff": boot["pr_auc_diff_ci95"], "recall_diff": boot["recall_diff_ci95"]},
        runtime_s=skew["runtime_s"], artifacts=[RES / "notebook_split_skew.json"],
        notes="notebooks/02_features.ipynb last cell vs data.main splits; same rows, no history columns"))

    img = json.loads((RES / "image_smoke.json").read_text())
    written.append(tracking.record(
        "docker_image_layout_api", study=STUDY, dataset="synthetic_paysim", data_paths=["data/processed/test.parquet"],
        split=SPLIT, config={"script": sha("image_smoke.py"), "image_model_files": ["best.joblib"]},
        model="hist_gradient_boosting (models/best.joblib)",
        metrics={"image_monitor_status": img["image"]["GET /monitor?last=20"]["status"],
                 "image_evasion_risk_present": img["image"]["POST /predict"]["evasion_risk"] is not None,
                 "image_ensemble_loaded": img["image"]["GET /health"]["ensemble"],
                 "image_explain_status": img["image"]["POST /predict?explain=true"]["status"],
                 "repository_monitor_status": img["repository"]["GET /monitor?last=20"]["status"],
                 "repository_evasion_risk_present": img["repository"]["POST /predict"]["evasion_risk"] is not None},
        artifacts=[RES / "image_smoke.json"],
        notes="FastAPI app in-process against the Dockerfile's file layout vs the repository's"))

    facts = json.loads((RES / "facts.json").read_text())
    d, s = facts["deployed_decision"], facts["bookkeeping_signature"]
    written.append(tracking.record(
        "deployed_decision_and_bookkeeping_signature", study=STUDY, dataset="synthetic_paysim",
        data_paths=DATA + ["data/processed/test.parquet"], split=SPLIT, seeds=[42],
        config={"script": sha("facts.py"), "rule": s["rule"]}, model="hist_gradient_boosting (models/best.joblib)",
        metrics={"frauds_blocked": d["by_class"]["fraud"]["fraud"], "frauds_reviewed": d["by_class"]["fraud"]["review"],
                 "frauds_allowed": d["by_class"]["fraud"]["legit"], "legit_reviewed": d["by_class"]["legit"]["review"],
                 "review_share": d["review_share"], "auto_block_recall": d["auto_block_recall"],
                 "raw_threshold_recall": d["raw_threshold"]["recall"],
                 "signature_frauds": s["fires_on_frauds"], "signature_legit": s["fires_on_legit"],
                 "frauds_total": s["frauds"], "legit_total": s["legit"]},
        artifacts=[RES / "facts.json"], notes="predict.score on the test split; rule counted on the raw CSV"))

    nb = RES / "notebooks_smoke.json"
    if nb.exists():
        n = json.loads(nb.read_text())["notebooks"]
        written.append(tracking.record(
            "notebooks_execution", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            config={"script": sha("notebooks_smoke.py"), "workspace": "tune_first clean copy after the pipeline"},
            metrics={"notebooks": len(n), "ran_without_error": sum(e["ok"] for e in n),
                     "rewrote_processed_splits": sum(bool(e["rewrote_processed_splits"]) for e in n)},
            artifacts=[nb], notes="; ".join(f"{e['notebook']}: {'ok' if e['ok'] else e.get('error')}" for e in n)))
    for p in written:
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
