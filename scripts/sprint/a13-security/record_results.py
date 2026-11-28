"""Record the security experiments in the provenance registry (fraud_detection.tracking).

Run from the worktree root after the experiments of one phase have written their JSON files:
    $PY scripts/sprint/a13-security/record_results.py --phase before   # api.py as found (commit before the fixes)
    $PY scripts/sprint/a13-security/record_results.py --phase after    # api.py with the fixes
    $PY scripts/sprint/a13-security/record_results.py --phase static   # fingerprint, secret scan, log interleave

Each record stores the git commit that ran (so `before` records point at the commit with the original api.py),
the data fingerprint, and the headline numbers; the full tables stay in experiments/results/a13-security/.
All data are synthetic PaySim-shaped (fraud_detection.synth); nothing here is a benchmark.
"""

import argparse
import json
from pathlib import Path

from fraud_detection import tracking

STUDY = "a13-security"
RES = Path("experiments/results/a13-security")
TEST = ["data/processed/test.parquet"]
MODEL = "hist_gradient_boosting (baseline models/best.joblib)"


def _load(path: Path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return json.loads(path.read_text())


def record_phase(phase: str) -> list[Path]:
    d = RES / phase
    out = []
    probe = _load(d / "api_probe.json")
    inputs = probe["inputs"]
    nonfinite = [r for r in inputs if any(t in r["case"] for t in ("Infinity", "1e400"))]
    huge = [r for r in inputs if any(t in r["case"] for t in ("1e39", "1e300", "step=10**"))]
    out.append(tracking.record(
        f"api_input_validation_{phase}", study=STUDY, dataset="synthetic_paysim", data_paths=TEST,
        split="none (hand-built requests)", seeds=[], model=MODEL, attack="malformed and extreme request values",
        defense="pydantic schema" if phase == "before" else "finite + bounded schema, JSON-safe 422 handler",
        config={"cases": len(inputs), "artifact": str(d / "api_probe.json")},
        metrics={"cases": len(inputs), "status_500": sum(r["status"] >= 500 for r in inputs),
                 "nonfinite_cases_accepted_200": sum(r["status"] == 200 for r in nonfinite),
                 "nonfinite_cases": len(nonfinite),
                 "huge_value_cases_accepted_200": sum(r["status"] == 200 for r in huge), "huge_value_cases": len(huge),
                 "nonfinite_rows_logged": sum(r["logged_rows"] or 0 for r in nonfinite),
                 "empty_batch_status": next(r["status"] for r in inputs if r["case"] == "empty batch"),
                 "monitor_status_after_truncated_log_line": probe["monitor_poison"]["monitor_after_truncated_line"],
                 "predict_without_key_when_unset": probe["auth"]["key_unset"]["POST /predict"],
                 "malformed_json_with_wrong_key": probe["auth_order"]["malformed_json_wrong_key"],
                 "request_id_trailing_newline_kept": probe["request_id"]["function_returns_trailing_newline_unchanged"],
                 "concurrent_unparseable_lines": sum(c["unparseable_lines"] for c in probe["concurrent_log"])},
        notes="TestClient against fraud_detection.api.app with the baseline bundle; log and reference redirected to "
              "a temporary directory."))
    bc = _load(d / "batch_contamination.json")
    s = bc["summary"]
    metrics = {}
    for label, key in (("amount=1e400", "inf"), ("amount=1e308", "1e308"), ("step=10**17", "step1e17"),
                       ("step=2**62-2", "step2p62"), ("step=2**63-3", "step2p63"),
                       ("control (ordinary row)", "control")):
        v = s[label]
        metrics[f"{key}_trials_accepted"] = v["trials_ok"]
        if v["trials_ok"]:
            metrics[f"{key}_mean_rows_nonfinite"] = v["mean_rows_nonfinite"]
            metrics[f"{key}_mean_rows_history_counts_changed"] = v["mean_rows_history_counts_changed"]
            metrics[f"{key}_mean_rows_history_amounts_changed"] = v["mean_rows_history_amounts_changed"]
            metrics[f"{key}_new_destination_share"] = v["mean_new_destination_share_poisoned"]
            metrics[f"{key}_decisions_changed_total"] = sum(v["decisions_changed_per_trial"])
            metrics[f"{key}_flipped_to_legit_total"] = sum(v["other_to_legit_per_trial"])
            metrics[f"{key}_flipped_from_legit_total"] = sum(v["legit_to_other_per_trial"])
            for decision in ("legit", "review", "fraud"):
                metrics[f"{key}_{decision}_after"] = v["decisions_poisoned_total"][decision]
    control = s["control (ordinary row)"]
    if control["trials_ok"]:
        metrics["clean_new_destination_share"] = control["mean_new_destination_share_clean"]
        for decision in ("legit", "review", "fraud"):
            metrics[f"clean_{decision}"] = control["decisions_clean_total"][decision]
    out.append(tracking.record(
        f"batch_cross_row_contamination_{phase}", study=STUDY, dataset="synthetic_paysim", data_paths=TEST,
        split="random 70/15/15 (test split rows, no labels used)", seeds=bc["seeds"], model=MODEL,
        attack="one extra row with an extreme value, placed first in a /predict/batch request",
        defense=None if phase == "before" else "finite + bounded schema",
        config={"batch_rows": bc["batch_rows"], "trials": bc["trials"],
                "artifact": str(d / "batch_contamination.json")},
        metrics=metrics,
        notes="Paired: the same batch with and without the extra row; counts are over the original rows."))
    cost = _load(d / "dos_cost.jsonl")
    m = {}
    for r in cost:
        if r["mode"] == "body":
            tag = f"body_{r['rows']}rows_{r['key']}key"
            m[f"{tag}_status"] = r["status"]
            m[f"{tag}_mb"] = round(r["body_bytes"] / 1e6, 2)
            m[f"{tag}_heap_mb"] = round(r["peak_traced_heap_bytes"] / 1e6, 1)
            m[f"{tag}_cpu_s"] = round(r["cpu_seconds"], 3)
        elif r["mode"] == "monitor":
            tag = f"monitor_log{r['log_rows']}_last{r['last']}"
            m[f"{tag}_status"] = r["status"]
            m[f"{tag}_heap_mb"] = round(r["peak_traced_heap_bytes"] / 1e6, 1)
            m[f"{tag}_cpu_s"] = round(r["cpu_seconds"], 2)
            m["log_bytes_per_row"] = round(r["bytes_per_row"], 1)
        elif r["mode"] == "explain":
            m[f"batch{r['rows']}_plain_cpu_s"] = round(r["plain"]["cpu_seconds"], 2)
            m[f"batch{r['rows']}_explain_cpu_s"] = round(r["explain"]["cpu_seconds"], 2)
    out.append(tracking.record(
        f"request_cost_{phase}", study=STUDY, dataset="synthetic_paysim", data_paths=TEST, split="none", seeds=[],
        model=MODEL, attack="large bodies, SHAP batches, /monitor on a large log",
        defense=None if phase == "before" else "body-size limit; /monitor reads only the tail it needs",
        config={"artifact": str(d / "dos_cost.jsonl"), "measurement": "tracemalloc peak and process CPU time; the "
                "machine was shared (load average ~29 on 8 cores), so wall times are not reported"},
        metrics=m))
    pk = _load(d / "pickle_load_demo.json")
    out.append(tracking.record(
        f"model_pickle_load_{phase}", study=STUDY, dataset="synthetic_paysim", data_paths=["models/best.joblib"],
        split="none", seeds=[], model=MODEL, attack="best.joblib replaced by a pickle that runs code, then returns "
        "the genuine bundle", defense=None if phase == "before" else "FRAUD_MODEL_SHA256 digest pin",
        config={"artifact": str(d / "pickle_load_demo.json")},
        metrics={"payload_ran_unpinned": pk["tampered_unpinned"]["payload_ran"],
                 "served_after_tampering_status": pk["tampered_unpinned"]["predict_status"],
                 "fingerprint_differs_after_tampering": pk["tampered_unpinned"]["fingerprint_differs_from_genuine"],
                 "estimator_hash_differs_after_tampering":
                     pk["tampered_unpinned"]["estimator_hash_differs_from_genuine"],
                 "payload_ran_with_pin": pk["tampered_pinned_to_genuine_digest"]["payload_ran"],
                 "health_status_with_pin": pk["tampered_pinned_to_genuine_digest"]["health_status"]}))
    return out


def record_secrets() -> list[Path]:
    sc = _load(RES / "secret_scan.json")
    return [tracking.record(
        "secret_scan", study=STUDY, dataset="repository", dataset_fingerprint=None, split="none", seeds=[],
        config={"artifact": str(RES / "secret_scan.json")},
        metrics={"self_test_planted": sc.get("self_test", {}).get("planted"),
                 "self_test_detected": sc.get("self_test", {}).get("detected"),
                 "commits_scanned": sc["history"]["commits_scanned"], "tree_files_scanned": sc["tree"]["files_scanned"],
                 "high_signal_hits": len(sc["high_signal_hits"]), "generic_hits": len(sc["generic_hits_for_review"]),
                 "gitignore_misses": sum(not v for v in sc["gitignore_covers"].values())})]


def record_static() -> list[Path]:
    out = []
    fp = _load(RES / "fingerprint.json")
    out.append(tracking.record(
        "model_fingerprint_stability", study=STUDY, dataset="synthetic_paysim", data_paths=["models/best.joblib"],
        split="none", seeds=[], model=MODEL, config={"artifact": str(RES / "fingerprint.json")},
        metrics={"stable_across_loads": fp["stable_across_loads"], "stable_after_predict": fp["stable_after_predict"],
                 "distinct_fingerprints_for_one_file": len({fp["fresh_load_1"], fp["fresh_load_2"],
                                                            *fp["fresh_subprocesses"]})},
        notes=f"first load {fp['fresh_load_1']}, second load {fp['fresh_load_2']}, fresh processes "
              f"{fp['fresh_subprocesses']}"))
    sc = _load(RES / "secret_scan.json")
    out.append(tracking.record(
        "secret_scan", study=STUDY, dataset="repository", dataset_fingerprint=None, split="none", seeds=[],
        config={"artifact": str(RES / "secret_scan.json")},
        metrics={"self_test_planted": sc.get("self_test", {}).get("planted"),
                 "self_test_detected": sc.get("self_test", {}).get("detected"),
                 "commits_scanned": sc["history"]["commits_scanned"], "tree_files_scanned": sc["tree"]["files_scanned"],
                 "high_signal_hits": len(sc["high_signal_hits"]), "generic_hits": len(sc["generic_hits_for_review"]),
                 "gitignore_misses": sum(not v for v in sc["gitignore_covers"].values())}))
    li = _load(RES / "log_interleave.json")
    out.append(tracking.record(
        "request_log_concurrent_writers", study=STUDY, dataset="synthetic_paysim", data_paths=TEST, split="none",
        seeds=[], model=MODEL, config={"artifact": str(RES / "log_interleave.json"),
                                       "threads": li["results"][0]["threads"],
                                       "rows_per_writer": li["results"][0]["rows_per_writer"]},
        metrics={"trials": len(li["results"]), "unparseable_lines": sum(r["unparseable"] for r in li["results"]),
                 "lines_lost": sum(r["expected"] - r["lines"] for r in li["results"])}))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["before", "after", "static", "secrets"], required=True)
    a = p.parse_args()
    paths = (record_static() if a.phase == "static" else record_secrets() if a.phase == "secrets"
             else record_phase(a.phase))
    for path in paths:
        print("recorded", path)


if __name__ == "__main__":
    main()
