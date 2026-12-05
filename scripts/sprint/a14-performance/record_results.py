"""Register the headline measurements of the performance audit with `fraud_detection.tracking`.

    $PY scripts/sprint/a14-performance/record_results.py
    $PY scripts/sprint/a14-performance/record_results.py --extra    # the eight-thread fit and the thread-limit scope

Reads the result files under experiments/results/a14-performance/ (written by the scripts next to this one) and
writes one record each to experiments/registry/a14-performance/. Run it after committing the code that produced
the results, so the recorded commit describes them. A record is never overwritten.
"""

import json
import sys
from pathlib import Path

from fraud_detection import config, tracking

RES = config.ROOT / "experiments" / "results" / "a14-performance"
STUDY = "a14-performance"
DATA = ["data/processed/train.parquet", "data/processed/test.parquet"]


def load(name: str):
    path = RES / name
    return json.loads(path.read_text()) if path.exists() else None


def main():
    written = []
    extra_only = "--extra" in sys.argv  # only the results added after the first six records were written

    def rec(name, metrics, **kw):
        kw.setdefault("dataset", "synthetic_paysim")
        kw.setdefault("data_paths", [p for p in DATA if (config.ROOT / p).exists()])
        kw.setdefault("split", "random 70/15/15")
        written.append(tracking.record(name, study=STUDY, metrics=metrics, **kw))

    b8 = load("binning_8_threads.json")
    if b8 and extra_only:
        rec("weighted_binning_shim_fit_8_threads",
            {**b8["summary"], **b8["equality"]["shipped_configuration"],
             "single_pass_equals_1_9_1": b8["single_pass_without_resorting"]["shipped_configuration"]
             ["thresholds_equal"]},
            seeds=[42, 1, 2, 3], model="hist_gradient_boosting", config={"fits": b8["fits"], "threads": b8["threads"]},
            artifacts=[RES / "binning_8_threads.json"],
            notes="OMP_NUM_THREADS=8 LOKY_MAX_CPU_COUNT=8 compare_binning.py --reps 2 --out ...; load average 12.7")
    scope = (load("extras.json") or {}).get("thread_limit_scope")
    if scope and extra_only:
        rec("runtime_thread_limit_scope", scope, dataset="not_applicable", data_paths=[], split=None,
            artifacts=[RES / "extras.json"],
            notes="scripts/sprint/a14-performance/extras.py thread_limit_scope")
    if extra_only:
        for p in written:
            print("recorded", Path(p).relative_to(config.ROOT))
        return
    b = load("binning.json")
    if b:
        rec("weighted_binning_shim_fit", {**b["summary"], **b["equality"]["shipped_configuration"],
            "stock_refit_equals_shipped_model_on_test": b["equality"]["stock_refit_equals_shipped_model_on_test"],
            "other_seeds_all_equal": all(o["thresholds_equal"] and o["test_scores_equal"]
                                         for o in b["equality"]["other_seeds_and_subsamples"])},
            seeds=[42, 1, 2, 3], model="hist_gradient_boosting",
            config={"rows_binned": b["rows_binned"], "subsample_threshold": b["bin_mapper_subsample_threshold"],
                    "fits": b["fits"], "sklearn_source_sha256": b["sklearn_source_sha256"]},
            artifacts=[RES / "binning.json"],
            notes="scripts/sprint/a14-performance/compare_binning.py --reps 3; equality is exact (np.array_equal)")
    s = load("steps_summary.json")
    if s:
        rec("pipeline_step_profile", {**s["totals"], "baseline_total_s": s["baseline_total_s"]},
            model="hist_gradient_boosting", config={"steps": s["profiled"]}, artifacts=[RES / "steps_summary.json"],
            notes="cProfile of each step's main(); scripts/sprint/a14-performance/profile_pipeline.sh")
    o = load("shim_outputs.json")
    if o:
        metrics = {}
        for step, v in o.items():
            metrics[f"{step}_stock_wall_s"] = v.get("stock_wall_s")
            metrics[f"{step}_shim_wall_s"] = v.get("shim_wall_s")
            metrics[f"{step}_all_json_artifacts_equal"] = v.get("all_json_artifacts_equal")
        rec("pipeline_steps_with_binning_shim", {k: v for k, v in metrics.items() if v is not None},
            model="hist_gradient_boosting", config={"steps": list(o)}, artifacts=[RES / "shim_outputs.json"],
            notes="scripts/sprint/a14-performance/shim_pipeline.py; unprofiled runs, artifacts compared leaf by leaf")
    f = load("fast_paths.json")
    if f:
        t = f["timing"]
        metrics = {"all_equal": f["all_equal"], "equality_checks": sum(isinstance(v, bool) for v in
                                                                      f["equality"].values())}
        for key in ("api_score_1_row", "api_score_100_rows", "api_score_1000_rows", "api_score_1_row_with_reasons",
                    "predict_score_1_row", "predict_score_45000_rows", "ood_flag_1_row", "ood_flag_45000_rows",
                    "matrix_1_row", "matrix_1000_rows", "matrix_45000_rows", "matrix_raw_300k",
                    "add_history_dest_300k", "add_history_orig_300k"):
            for variant, d in (t.get(key) or {}).items():
                metrics[f"{key}.{variant}.median_ms"] = d["median_ms"]
        rec("serving_fast_paths", metrics, model="hist_gradient_boosting", config={"equality": f["equality"]},
            artifacts=[RES / "fast_paths.json"],
            notes="scripts/sprint/a14-performance/compare_fast_paths.py; paired alternating timings, exact equality")
    bench = load("bench.json")
    if bench:
        metrics = {f"single.{k}.p50_ms": v["p50_ms"] for k, v in bench["single"].items()}
        metrics.update({f"single.{k}.p95_ms": v["p95_ms"] for k, v in bench["single"].items()})
        metrics.update({f"batch.{x['n']}.rows_per_s": x["rows_per_s"] for x in bench["batch"]})
        for t in bench.get("threads") or []:
            if "error" in t:
                continue
            k = t["omp_num_threads"]
            metrics[f"omp{k}.single_p50_ms"] = t["single"]["predict"]["p50_ms"]
            metrics[f"omp{k}.single_p95_ms"] = t["single"]["predict"]["p95_ms"]
            metrics[f"omp{k}.batch_{t['batch'][-1]['n']}_ms"] = t["batch"][-1]["total_ms"]
            for c in t.get("concurrency") or []:
                metrics[f"omp{k}.concurrency{c['threads']}.decisions_per_s"] = c["decisions_per_s"]
        rec("serving_benchmark", metrics, data_paths=["data/processed/test.parquet"],
            model="hist_gradient_boosting", config={"machine": bench["machine"], "settings": bench["settings"]},
            artifacts=[RES / "bench.json"],
            notes="fraud-bench --repeats 60 --threads 1 2 8 --concurrency 1 4 8 --offline (shared, loaded machine)")
    e = load("extras.json")
    if e:
        metrics = {}
        for row in e.get("history_scale") or []:
            if "both_s" in row:
                metrics[f"add_history.{row['rows']}_rows.seconds"] = row["both_s"]
                metrics[f"add_history.{row['rows']}_rows.peak_rss_mb"] = row["peak_rss_mb"]
        for k, v in ((e.get("cold_start") or {}).get("median") or {}).items():
            metrics[f"cold_start.{k}"] = v
        for n, d in ((e.get("monitor_endpoint") or {}).get("sizes") or {}).items():
            metrics[f"monitor_endpoint.{n}.median_ms"] = d["endpoint"]["median_ms"]
        if metrics:
            rec("history_scale_cold_start_monitor", metrics, data_paths=["data/raw/synthetic.csv"], split=None,
                config={k: e.get(k) for k in ("bundle_anatomy", "tree_dispatch", "thread_env")},
                artifacts=[RES / "extras.json"], notes="scripts/sprint/a14-performance/extras.py")
    for p in written:
        print("recorded", Path(p).relative_to(config.ROOT))


if __name__ == "__main__":
    main()
