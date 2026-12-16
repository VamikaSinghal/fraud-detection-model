"""Provenance records for the A20 headline results (`fraud_detection.tracking.record`, study a20-portfolio).

Reads only the result files the other scripts in this folder wrote under experiments/results/a20-portfolio/ and
writes one registry record per result. Run it after the code that produced the results is committed, from a clean
tree, so each record's commit describes that code; the scripts' own SHA-256 digests go into each record's config so
the link can be checked later.

Usage (from the worktree root): $PY scripts/sprint/a20-portfolio/record_results.py [--ci-data CSV]
--ci-data: the 60,000-row CSV a CI replica's smoke pipeline generated (BASE/ci/data/raw/synthetic.csv), to
fingerprint the CI records' data; without it they carry no data fingerprint.
"""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

from fraud_detection import tracking

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RES = ROOT / "experiments" / "results" / "a20-portfolio"
STUDY = "a20-portfolio"
# the raw CSV here is byte-identical to the one the clean copies generated (SHA-256 ccd154d720c0..., also the sprint
# baseline's); the processed splits are not fingerprinted, because the measurements used the clean copy's own
DATA = ["data/raw/synthetic.csv"]
SPLIT = "random 70/15/15 (stratified), test 45,000 rows / 58 frauds"
CI_SPLIT = "the CI smoke run: 60,000 synthetic rows (synth --rows 60000), random 70/15/15 (stratified)"
STEPS_FILES = {"literal_core": "literal_core.steps", "tune_first": "tune_first.steps", "quickstart": "quickstart.steps"}
RUN_NOTES = {
    "literal_core": ("readme_quickstart_old_order_core",
                     "the old README's first four commands (synth, splits, train, evaluate) in its order, train before "
                     "tune, on a clean copy: the evaluated model is the untuned default (A20-06, ARC-04)"),
    "tune_first": ("readme_quickstart_corrected_order",
                   "this branch's README quick start, both blocks, command for command on a clean copy; monitor "
                   "exits 2 by design on an alert verdict; demo failed once because of the check script and passed "
                   "when re-run (runs/tune_first/reruns.tsv)"),
    "quickstart": ("quickstart_doc_on_clean_copy", "docs/QUICKSTART.md command for command on a clean copy"),
}


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT))


def sha(*names) -> dict:
    return {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest()[:16] for n in names}


def sha_at(commit: str, name: str) -> str | None:
    """Digest of this folder's `name` as it was at `commit` (the step list the run actually used)."""
    try:
        blob = subprocess.check_output(["git", "show", f"{commit}:scripts/sprint/a20-portfolio/{name}"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL)
    except subprocess.CalledProcessError:
        return None
    return hashlib.sha256(blob).hexdigest()[:16]


def pytest_counts(log: Path) -> dict:
    text = log.read_text() if log.exists() else ""
    out = {}
    for n, word in re.findall(r"(\d+) (passed|failed|xfailed|xpassed|errors?)", text):
        out[word] = int(n)
    return out


def run_record(name: str, run: str, runs: dict, extra_config: dict, notes: str, split: str = SPLIT,
               data_fingerprint: str | None = None):
    r = runs[run]
    metrics = {"steps": r["n_steps"], "steps_nonzero_exit": len(r["failed"]),
               "steps_nonzero_exit_after_reruns": len(r.get("failed_after_reruns", r["failed"])),
               "total_wall_seconds": r["total_seconds"], "max_peak_rss_mb": r["max_peak_rss_mb"]}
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
    return tracking.record(name, study=STUDY, dataset="synthetic_paysim", data_paths=() if split != SPLIT else DATA,
                           dataset_fingerprint=data_fingerprint, split=split, seeds=[42],
                           config={"code_commit": r["commit"], "failed_steps": r["failed"],
                                   "reruns": r.get("reruns", []), **extra_config},
                           model="hist_gradient_boosting", metrics=metrics, notes=notes,
                           artifacts=[rel(RES / "runs.json"), rel(RES / "runs.md")])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ci-data", type=Path, help="the CI smoke run's 60,000-row synthetic CSV")
    args = ap.parse_args()
    ci_fp = tracking.file_fingerprint([args.ci_data]) if args.ci_data else None
    runs = json.loads((RES / "runs.json").read_text())
    written = []
    steps_sha = sha("run_steps.sh", "clean_copy.sh", "run_all.sh")
    for run in sorted(runs):
        commit = runs[run]["commit"]
        split, fp, extra = SPLIT, None, {}
        if run in RUN_NOTES:
            name, notes = RUN_NOTES[run]
            steps_file = STEPS_FILES[run]
        elif run.startswith("ci_"):
            name = f"ci_workflow_on_clean_copy_{run.removeprefix('ci_')}"
            notes = (".github/workflows/ci.yml step by step on a clean copy of the commit; uv replaced by the shared "
                     "virtualenv; the test metrics are the smoke pipeline's, on 60,000 rows")
            steps_file = "ci_replica.steps"
            split, fp = CI_SPLIT, ci_fp
            if ci_fp:  # one deterministic draw: synth.py, data.py and sequence.py are identical at both CI commits
                extra = {"data_fingerprint_from": "the 60,000-row CSV of the CI replica at 373d705"}
        else:
            continue
        written.append(run_record(name, run, runs, {"steps_file": steps_file,
                                                    "steps_file_sha256_at_commit": sha_at(commit, steps_file),
                                                    "scripts": steps_sha, **extra}, notes, split, fp))

    skew = json.loads((RES / "notebook_split_skew.json").read_text())
    sm = skew["shipped_model"]
    boot = sm["paired_bootstrap_notebook_minus_pipeline"]
    dd = sm["deployed_decision"]
    written.append(tracking.record(
        "notebook_02_split_skew", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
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
        runtime_s=skew["runtime_s"], artifacts=[rel(RES / "notebook_split_skew.json")],
        notes="notebooks/02_features.ipynb last cell vs data.main splits; same rows, no history columns"))

    img = json.loads((RES / "image_smoke.json").read_text())
    written.append(tracking.record(
        "docker_image_layout_api", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
        split=SPLIT, config={"script": sha("image_smoke.py"), "image_model_files": ["best.joblib"]},
        model="hist_gradient_boosting (models/best.joblib)",
        metrics={"image_monitor_status": img["image"]["GET /monitor?last=20"]["status"],
                 "image_evasion_risk_present": img["image"]["POST /predict"]["evasion_risk"] is not None,
                 "image_ensemble_loaded": img["image"]["GET /health"]["ensemble"],
                 "image_explain_status": img["image"]["POST /predict?explain=true"]["status"],
                 "repository_monitor_status": img["repository"]["GET /monitor?last=20"]["status"],
                 "repository_evasion_risk_present": img["repository"]["POST /predict"]["evasion_risk"] is not None},
        artifacts=[rel(RES / "image_smoke.json")],
        notes="FastAPI app in-process against the Dockerfile's file layout vs the repository's"))

    facts = json.loads((RES / "facts.json").read_text())
    d, s = facts["deployed_decision"], facts["bookkeeping_signature"]
    written.append(tracking.record(
        "deployed_decision_and_bookkeeping_signature", study=STUDY, dataset="synthetic_paysim",
        data_paths=DATA, split=SPLIT, seeds=[42],
        config={"script": sha("facts.py"), "rule": s["rule"]}, model="hist_gradient_boosting (models/best.joblib)",
        metrics={"frauds_blocked": d["by_class"]["fraud"]["fraud"], "frauds_reviewed": d["by_class"]["fraud"]["review"],
                 "frauds_allowed": d["by_class"]["fraud"]["legit"], "legit_reviewed": d["by_class"]["legit"]["review"],
                 "review_share": d["review_share"], "auto_block_recall": d["auto_block_recall"],
                 "raw_threshold_recall": d["raw_threshold"]["recall"],
                 "signature_frauds": s["fires_on_frauds"], "signature_legit": s["fires_on_legit"],
                 "frauds_total": s["frauds"], "legit_total": s["legit"]},
        artifacts=[rel(RES / "facts.json")],
        notes="predict.score on the test split of the corrected quick start's clean copy; rule counted on the raw CSV"))

    nb = RES / "notebooks_smoke.json"
    if nb.exists():
        n = json.loads(nb.read_text())["notebooks"]
        written.append(tracking.record(
            "notebooks_execution", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
            config={"script": sha("notebooks_smoke.py"), "workspace": "tune_first clean copy after the pipeline"},
            metrics={"notebooks": len(n), "ran_without_error": sum(e["ok"] for e in n),
                     "rewrote_processed_splits": sum(bool(e["rewrote_processed_splits"]) for e in n)},
            artifacts=[rel(nb)], notes="; ".join(f"{e['notebook']}: {'ok' if e['ok'] else e.get('error')}" for e in n)))

    dirty = json.loads((RES / "run_log_dirty.json").read_text())
    written.append(tracking.record(
        "run_log_dirty_flag_on_fresh_clone", study=STUDY, dataset="synthetic_paysim", data_paths=DATA,
        config={"workspace": "tune_first clean copy of c598b08", "rewritten_before_train": "reports/tuning.md"},
        metrics={"run_log_entries": len(dirty["run_log_entries"]),
                 "run_log_entries_marked_dirty": sum(bool(e["git_dirty"]) for e in dirty["run_log_entries"]),
                 "tracked_files_differing_after_run": dirty["n_tracked_files_differing"]},
        artifacts=[rel(RES / "run_log_dirty.json")],
        notes="A20-11: make tune rewrites a tracked report (timings) before make train records the run"))
    for p in written:
        print("wrote", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
