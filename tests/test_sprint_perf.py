"""Performance work from the sprint (docs/performance_audit.md, agent a14-performance).

Owned files:
- predict.score was rewritten to build its columns as arrays and to hand back the feature matrix it used
  (`score_with_matrix`). The frame must be identical to the shipped version's (scripts/sprint/a14-performance/legacy.py)
  for every kind of bundle, including the corner where the caller's frame already has a `decision` column.
- bench.run left FRAUD_LOG_REQUESTS=0 in the process environment, switching the request log off for whatever ran
  next (PERF-12, fixed); it now records the machine, times batches more than once and breaks one decision into steps.

Corrections after independent verification (docs/performance_audit.md, "Independent verification"):
- the part of a call the timed steps do not account for is reported as a remainder, not as "response objects", and
  is never listed among the largest steps;
- the benchmark report no longer concludes that reasons belong outside the request path from a cost that is mostly
  a per-call explainer (PERF-07);
- the benchmark report prints the load average at the end of the run and at the start of each thread setting's
  child process as well as at the start, and `--no-stages` reaches the thread sweep's children;
- predict.score cannot truncate "review" when the decision array it overrides is narrower than six characters.

Prototypes for files this agent does not own (scripts/sprint/a14-performance/fast_paths.py, binning_patch.py) are
held to exact equality with the shipped functions here on small data; the full-data checks are in
compare_fast_paths.py and compare_binning.py.

Pinned with strict expected failures (SPRINT-a14-performance), all in files this agent may not edit:
- api._score engineers every request twice (PERF-04);
- explain.attributions builds a new SHAP TreeExplainer on every call (PERF-07);
- scikit-learn's weighted bin thresholds call `_weighted_percentile` once per percentile, 254 times for each
  feature with more than 255 distinct values, on every HistGradientBoosting fit this repository runs (PERF-01).
"""

import importlib.util
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pandas.testing import assert_frame_equal
from sklearn.ensemble import HistGradientBoostingClassifier

from fraud_detection import api, bench, config, features, ood, predict
from fraud_detection.calibration import fit_calibrator
from fraud_detection.sequence import add_history
from fraud_detection.train import load_split

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "sprint" / "a14-performance"
RAW_COLS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
            "newbalanceDest"]


def _load(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(f"a14_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


legacy = _load("legacy")
fp = _load("fast_paths")
binning_patch = _load("binning_patch")


def _same(a: pd.DataFrame, b: pd.DataFrame):
    assert_frame_equal(a, b, check_exact=True, check_dtype=True, check_column_type=True, check_index_type=True)


@pytest.fixture(scope="module")
def raw_rows(trained_workspace):
    return pd.read_csv(trained_workspace[1]).drop(columns=["isFraud", "isFlaggedFraud"])


@pytest.fixture(scope="module")
def full_bundle(trained_workspace):
    """The workspace's gradient-boosting bundle with a calibrator, a review band and an OOD detector attached, built
    in memory so the shared workspace files are left alone."""
    bundle = dict(joblib.load(config.MODELS_DIR / "hist_gradient_boosting.joblib"))
    X_tr, _ = load_split("train")
    X_val, y_val = load_split("val")
    X_tr = X_tr.reindex(columns=bundle["columns"], fill_value=0).astype(float)
    X_val = X_val.reindex(columns=bundle["columns"], fill_value=0).astype(float)
    p_val = bundle["model"].predict_proba(X_val)[:, 1]
    bundle.update(threshold=0.4, calibrator=fit_calibrator(p_val, y_val.to_numpy()), cost_threshold=1 / 11,
                  review_band=(0.02, 0.9))
    return ood.attach(bundle, X_tr, X_val, n_estimators=25)


def _variants(bundle: dict) -> dict:
    return {"bare": {k: bundle[k] for k in ("name", "model", "columns")},
            "threshold only": {k: bundle[k] for k in ("name", "model", "columns", "threshold")},
            "calibrated": {k: v for k, v in bundle.items() if k != "ood"},
            "ood only": {k: v for k, v in bundle.items() if k not in ("calibrator", "cost_threshold", "review_band")},
            "full": bundle}


# --------------------------------------------------------------------------- predict.py (owned)
def test_score_is_identical_to_the_shipped_version_for_every_bundle_shape(full_bundle, raw_rows):
    frames = {"batch": raw_rows.iloc[:1500], "one row": raw_rows.iloc[[11]], "odd index": raw_rows.iloc[40:90:3]}
    for label, bundle in _variants(full_bundle).items():
        for name, df in frames.items():
            for threshold in (None, 0.15):
                try:
                    _same(legacy.legacy_score(df, bundle, threshold), predict.score(df, bundle, threshold))
                except AssertionError as e:
                    raise AssertionError(f"{label} / {name} / threshold {threshold}: {e}") from e
    scored = predict.score(raw_rows.iloc[:1500], full_bundle)
    assert scored["is_ood"].any() and (scored.loc[scored["is_ood"], "decision"] == "review").all()


def test_score_keeps_overriding_a_decision_column_the_caller_brought(full_bundle, raw_rows):
    df = raw_rows.iloc[:1500].copy()
    df["decision"] = "legit"
    ood_only = _variants(full_bundle)["ood only"]
    _same(legacy.legacy_score(df, ood_only), predict.score(df, ood_only))
    assert (predict.score(df, ood_only)["decision"] == "review").any()
    _same(legacy.legacy_score(df, full_bundle), predict.score(df, full_bundle))


def test_score_does_not_modify_its_input(full_bundle, raw_rows):
    df = raw_rows.iloc[:200].copy()
    before = df.copy(deep=True)
    predict.score(df, full_bundle)
    _same(df, before)


def test_score_with_matrix_returns_the_matrix_the_scores_came_from(full_bundle, raw_rows):
    df = raw_rows.iloc[:300]
    scored, X = predict.score_with_matrix(df, full_bundle)
    _same(X, features.matrix(full_bundle, df))
    _same(scored, predict.score(df, full_bundle))
    assert np.array_equal(scored["fraud_probability"].to_numpy(), full_bundle["model"].predict_proba(X)[:, 1])


def test_ood_override_is_not_truncated_when_the_decision_labels_are_short(full_bundle, raw_rows, monkeypatch):
    """The override used to be written into the array `calibration.decide` returned. numpy sizes a string array by
    its longest label and cuts longer assignments to fit, without a warning: with only "legit" and "fraud" in it
    (five characters) an out-of-distribution row came back as "revie". Today's `decide` always includes "review",
    so this was latent; the test supplies a `decide` that does not."""
    from fraud_detection import calibration

    def narrow(p_cal, t, band):
        return np.where(np.asarray(p_cal, dtype=float) >= t, "fraud", "legit")

    assert narrow([0.0, 1.0], 0.5, None).dtype == np.dtype("<U5")
    monkeypatch.setattr(calibration, "decide", narrow)
    scored = predict.score(raw_rows.iloc[:1500], full_bundle)
    assert scored["is_ood"].any() and not scored["is_ood"].all()
    assert set(scored.loc[scored["is_ood"], "decision"]) == {"review"}
    assert set(scored.loc[~scored["is_ood"], "decision"]) <= {"legit", "fraud"}


# --------------------------------------------------------------------------- bench.py (owned)
@pytest.fixture
def bench_api(trained_workspace, monkeypatch, tmp_path):
    monkeypatch.setattr(bench, "BENCH_PATH", tmp_path / "bench.md")
    api.get_bundle.cache_clear(); api.get_ensemble.cache_clear(); api.get_fingerprint.cache_clear()
    monkeypatch.setattr(api, "requests_log_path", lambda: tmp_path / "requests.jsonl")
    monkeypatch.delenv("FRAUD_API_KEY", raising=False)
    yield tmp_path
    api.get_bundle.cache_clear(); api.get_ensemble.cache_clear(); api.get_fingerprint.cache_clear()


@pytest.mark.parametrize("before", ["1", None])
def test_bench_leaves_request_logging_as_it_found_it(bench_api, monkeypatch, before):
    """PERF-12: run() set FRAUD_LOG_REQUESTS=0 and never put it back."""
    if before is None:
        monkeypatch.delenv("FRAUD_LOG_REQUESTS", raising=False)
    else:
        monkeypatch.setenv("FRAUD_LOG_REQUESTS", before)
    log = api.requests_log_path()
    bench.run(repeats=3, batch_sizes=(5,), warmup=1)
    assert os.environ.get("FRAUD_LOG_REQUESTS") == before
    assert api.requests_log_path() == log and not log.exists()  # nothing was appended to the real log either


def test_bench_records_the_machine_repeats_batches_and_splits_a_decision_into_steps(bench_api):
    res = bench.run(repeats=6, batch_sizes=(5, 20), warmup=2, concurrency=(1, 2))
    m = res["machine"]
    assert m["logical_cpus"] >= 1 and m["python"] and m["versions"]["scikit-learn"] and "OMP_NUM_THREADS" in \
        m["thread_env"] and m["time_utc"]
    for row in res["single"].values():
        assert row["n"] == 6 and row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"] <= row["max_ms"] and row["per_s"] > 0
    assert "predict, request log on" in res["single"]
    assert all(b["repeats"] >= 3 and b["total_ms"] <= b["p95_ms"] for b in res["batch"])
    one, many = res["stages"]
    assert one["rows"] == 1 and many["rows"] == 20
    steps = one["steps"]
    assert {"request validation", "request frame", "feature matrix", "model score", bench.REMAINDER} <= set(steps)
    # what the timed steps leave over is not the response loop (0.06 ms for one row when timed on its own), so it
    # must not carry that name
    assert "response objects" not in steps and "remainder" in bench.REMAINDER
    assert steps["feature matrix"]["calls_per_request"] == 2
    shares = [v["share_of_score_call"] for v in steps.values() if v["share_of_score_call"] is not None]
    # the steps are timed separately from the whole call; the remainder is what is left, never negative
    assert all(s >= 0 for s in shares) and sum(shares) >= 0.99 and steps["request validation"]["ms"] >= 0
    assert [c["threads"] for c in res["concurrency"]] == [1, 2] and all(c["decisions_per_s"] > 0
                                                                        for c in res["concurrency"])
    bench.write_report(res)
    text = bench.BENCH_PATH.read_text()
    assert "Machine:" in text and "Where the time goes" in text and "Decisions / s" in text


def _bench_result(remainder_ms: float) -> dict:
    """A hand-built benchmark result: a 30 ms call with three timed steps and whatever is left over."""
    def step(ms, calls=1, total=30.0):
        return {"ms": ms, "calls_per_request": calls, "ms_per_request": ms * calls,
                "share_of_score_call": ms * calls / total}

    steps = {"request validation": {**step(0.1), "share_of_score_call": None}, "feature matrix": step(3.0, 2),
             "model score": step(1.0), "ensemble disagreement": step(5.0), bench.REMAINDER: step(remainder_ms)}
    row = {"n": 5, "p50_ms": 30.0, "p95_ms": 33.0, "p99_ms": 34.0, "max_ms": 35.0, "per_s": 33.0}
    return {"attachments": {"calibrated": True, "ensemble": True, "ood_detector": True}, "model": "m",
            "settings": {"repeats": 5, "warmup": 1, "batch_repeats": 3},
            "single": {"predict": row, "predict + reasons": {**row, "p50_ms": 50.0}},
            "batch": [{"n": 10, "repeats": 3, "total_ms": 40.0, "p95_ms": 41.0, "per_row_ms": 4.0,
                       "rows_per_s": 250.0}],
            "stages": [{"rows": 1, "score_call_ms": 30.0, "steps": steps, "request_log_ms": 0.5}]}


def test_bench_report_does_not_rank_the_remainder_as_a_step(tmp_path):
    """The remainder is a difference of medians. On a loaded machine it can be the largest number in the table
    (79 ms in the verifier's eight-thread run), and the report then named it, as "response objects", among the
    largest steps of a decision."""
    bench.write_report(_bench_result(remainder_ms=18.0), tmp_path / "bench.md")
    text = (tmp_path / "bench.md").read_text()
    largest = next(s for s in text.split(". ") if "largest timed steps" in s)
    assert "feature matrix (20%)" in largest and "ensemble disagreement (17%)" in largest and "model score" in largest
    assert "remainder" not in largest and "response objects" not in text
    assert "60% of that call is not accounted for by the timed steps" in text
    assert f"| {bench.REMAINDER} | 18.000 |" in text  # still in the table, under its own name


def test_bench_report_does_not_draw_a_product_conclusion_from_the_cost_of_reasons(tmp_path):
    """PERF-07: the 20 ms reasons add is mostly a SHAP explainer rebuilt on every call. The report used to conclude
    from it that "reasons belong on the analyst's click, not in the hot path"."""
    bench.write_report(_bench_result(remainder_ms=2.0), tmp_path / "bench.md")
    text = (tmp_path / "bench.md").read_text()
    assert "SHAP reasons add 20 ms as currently implemented" in text and "PERF-07" in text
    assert "analyst" not in text and "hot path" not in text and "belong" not in text


def test_bench_report_shows_the_load_at_both_ends_of_the_run_and_for_each_thread_setting(tmp_path):
    """In the verification rerun a two-thread parent run measured 74 ms and its two-thread child 32 ms: the load
    changed in between, and the report printed only the load average at the start of the parent run."""
    res = _bench_result(remainder_ms=2.0)
    res["machine"] = {"cpu": "test", "logical_cpus": 8, "memory_gb": 8, "platform": "p", "python": "3.11",
                      "versions": {}, "thread_env": {}, "sklearn_openmp_threads": 2,
                      "load_average_1_5_15": [5.25, 6.0, 7.0], "load_average_after": [11.75, 8.0, 7.5]}
    child = {key: res[key] for key in ("single", "batch", "stages")}
    res["threads"] = [{"omp_num_threads": 1, "load_average": [9.5, 8.0, 7.0], **child},
                      {"omp_num_threads": 8, "load_average": None, **child}]
    bench.write_report(res, tmp_path / "bench.md")
    text = (tmp_path / "bench.md").read_text()
    assert "load average 5.25 when the run started, 11.75 when it ended." in text
    sweep = text.split("## OpenMP threads")[1].splitlines()
    assert "Load average at start" in sweep[2]
    assert sweep[4].startswith("| 1 | 9.5 | 30.0 |") and sweep[5].startswith("| 8 | n/a | 30.0 |")
    assert all(line.count("|") == sweep[2].count("|") for line in sweep[3:6])


def test_bench_thread_sweep_passes_no_stages_on_to_its_children(monkeypatch):
    """`--threads 1 8 --no-stages` used to run the step breakdown in every child process anyway."""
    commands = []

    def fake_run(cmd, **kwargs):
        commands.append((cmd, kwargs["env"]["OMP_NUM_THREADS"]))
        return type("Done", (), {"returncode": 1, "stderr": "not run"})()

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    out = bench.thread_sweep([1, 8], repeats=3, batch_sizes=(5,), warmup=1, stages=False)
    assert [c[1] for c in commands] == ["1", "8"] and all("--no-stages" in c[0] for c in commands)
    assert [o["omp_num_threads"] for o in out] == [1, 8] and all(o["error"] == "not run" for o in out)
    commands.clear()
    bench.thread_sweep([2], repeats=3, batch_sizes=(5,), warmup=1)
    assert len(commands) == 1 and "--no-stages" not in commands[0][0]


def test_bench_summary_statistics():
    s = bench.summarise([10.0, 20.0, 30.0, 40.0], rows_per_call=5)
    assert s["n"] == 4 and s["p50_ms"] == 25.0 and s["min_ms"] == 10.0 and s["max_ms"] == 40.0
    assert s["per_s"] == pytest.approx(5 * 4 * 1000 / 100.0)


# --------------------------------------------------------------------------- prototypes: features and history
def test_array_based_features_equal_the_shipped_ones(full_bundle, raw_rows, trained_workspace):
    splits = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")  # history columns already present
    for df in (raw_rows, raw_rows.iloc[[5]], raw_rows.iloc[100:164], splits, splits.drop(columns=["isFraud"])):
        _same(features.engineer(df), fp.engineer_fast(df))
        _same(features.matrix(full_bundle, df), fp.matrix_fast(full_bundle, df))
    for i in range(0, 300, 7):  # single transactions, as the API sends them
        one = raw_rows.iloc[[i]].reset_index(drop=True)
        _same(features.matrix(full_bundle, one), fp.matrix_fast(full_bundle, one))


def test_array_based_features_fall_back_on_frames_they_were_not_checked_on(full_bundle, raw_rows):
    odd = raw_rows.iloc[:50].copy()
    odd["amount"] = odd["amount"].astype("Float64")  # a nullable column: pandas arithmetic, not numpy's
    _same(features.engineer(odd), fp.engineer_fast(odd))
    partial = raw_rows.iloc[:50].copy()
    partial["dest_prior_txns"] = 3  # one history column present: the shipped function overwrites it in place
    _same(features.engineer(partial), fp.engineer_fast(partial))
    _same(features.matrix(full_bundle, partial), fp.matrix_fast(full_bundle, partial))


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 6), st.integers(0, 60), st.floats(0, 1e9, allow_nan=False)),
                min_size=1, max_size=40))
def test_history_prototype_equals_add_history_on_arbitrary_small_ledgers(rows):
    df = pd.DataFrame({"nameDest": [f"C{a}" for a, _, _ in rows], "step": [s for _, s, _ in rows],
                       "amount": [x for _, _, x in rows]})
    _same(add_history(df, "nameDest", "dest"), fp.add_history_fast(df, "nameDest", "dest"))


def test_history_prototype_handles_missing_accounts_ties_and_a_single_row():
    df = pd.DataFrame({"nameDest": ["C1", None, "C1", "C2", None, "C1", "C2", "C1"],
                       "step": [5, 5, 5, 1, 40, 30, 1, 29], "amount": [10.0, 1.0, 0.1, 7.0, 3.0, 1e15, 2.5, 0.3]})
    _same(add_history(df, "nameDest", "dest"), fp.add_history_fast(df, "nameDest", "dest"))
    assert fp.add_history_fast(df, "nameDest", "dest")["dest_prior_txns"].tolist() == \
        add_history(df, "nameDest", "dest")["dest_prior_txns"].tolist()
    one = df.iloc[[3]]
    _same(add_history(one, "nameDest", "dest"), fp.add_history_fast(one, "nameDest", "dest"))
    numeric_names = df.assign(nameDest=[1, 2, 1, 3, 2, 1, 3, 1])  # not strings: both cast with astype(str)
    _same(add_history(numeric_names, "nameDest", "dest"), fp.add_history_fast(numeric_names, "nameDest", "dest"))


# --------------------------------------------------------------------------- prototypes: OOD, API, log
def test_compiled_ood_detector_equals_ood_flag(full_bundle, raw_rows):
    compiled = fp.CompiledOOD(full_bundle)
    X = features.matrix(full_bundle, raw_rows)
    s0, f0 = ood.flag(full_bundle, X)
    s1, f1 = compiled.flag(X.to_numpy())
    assert np.array_equal(s0, s1) and np.array_equal(f0, f1) and f0.any() and not f0.all()
    far = X.iloc[:20].copy()
    far["amount"] = 1e13  # outside the training envelope
    assert np.array_equal(ood.flag(full_bundle, far)[1], compiled.flag(far.to_numpy())[1]) and \
        compiled.flag(far.to_numpy())[1].all()
    for i in range(0, 200, 9):
        a, b = ood.flag(full_bundle, X.iloc[[i]]), compiled.flag(X.iloc[[i]].to_numpy())
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.fixture
def served(full_bundle, trained_workspace, monkeypatch, tmp_path):
    """api._score reading the in-memory bundle and a three-member ensemble of the same model class."""
    X_tr, y_tr = load_split("train")
    members = [HistGradientBoostingClassifier(max_iter=15, random_state=s).fit(
        X_tr.sample(frac=0.6, random_state=s), y_tr.loc[X_tr.sample(frac=0.6, random_state=s).index])
        for s in range(3)]
    ens = {"members": members, "columns": list(X_tr.columns)}
    monkeypatch.setattr(api, "get_bundle", lambda: full_bundle)
    monkeypatch.setattr(api, "get_ensemble", lambda: ens)
    monkeypatch.setattr(api, "requests_log_path", lambda: tmp_path / "requests.jsonl")
    monkeypatch.setenv("FRAUD_LOG_REQUESTS", "0")
    return full_bundle, ens


def _txns(df: pd.DataFrame) -> list:
    return [api.Transaction(**{**r, "step": int(r["step"]), "type": str(r["type"])})
            for r in df[RAW_COLS].to_dict(orient="records")]


def test_patched_request_scoring_returns_what_the_api_returns(served, raw_rows):
    bundle, ens = served
    compiled, explainer = fp.CompiledOOD(bundle), fp.CachedExplainer()
    requests = [_txns(raw_rows.iloc[:400]), _txns(raw_rows.iloc[400:401]), _txns(raw_rows.iloc[900:910])]
    requests += [_txns(raw_rows.iloc[[i]]) for i in range(0, 120, 11)]
    for txns in requests:
        want = [s.model_dump() for s in api._score(txns, False)]
        assert fp.score_request(txns, False, bundle, ens)[0] == want
        assert fp.score_request(txns, False, bundle, ens, fast_features=True)[0] == want
        assert fp.score_request(txns, False, bundle, ens, compiled=compiled)[0] == want
        assert fp.score_request(txns, False, bundle, ens, compiled=compiled, fast_features=True)[0] == want
        assert fp.score_request(txns, False, bundle, None)[0] == \
            [{**w, "ensemble_std": None, "evasion_risk": None} for w in want]
    for txns in (requests[2], requests[3]):
        want = [s.model_dump() for s in api._score(txns, True)]
        assert want[0]["reasons"]
        assert fp.score_request(txns, True, bundle, ens)[0] == want
        assert fp.score_request(txns, True, bundle, ens, compiled=compiled, explainer=explainer,
                                fast_features=True)[0] == want


def test_log_line_prototype_writes_the_same_bytes(served, raw_rows, monkeypatch):
    import json

    bundle, ens = served
    monkeypatch.setenv("FRAUD_LOG_REQUESTS", "1")
    scored, X = fp.score_request(_txns(raw_rows.iloc[:60]), False, bundle, ens)
    api._log(X, scored)
    written = api.requests_log_path().read_text().splitlines(keepends=True)
    assert len(written) == 60
    assert written == fp.log_lines(X, scored, json.loads(written[0])["time"], None)


# --------------------------------------------------------------------------- prototype: weighted bin thresholds
def _weighted_problem(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.lognormal(8, 2, n), rng.integers(0, 40, n).astype(float), rng.normal(size=n),
                         np.where(rng.random(n) < 0.3, np.nan, rng.random(n)), np.round(rng.random(n), 2)])
    y = (rng.random(n) < 0.05).astype(int)
    y[:5] = 1
    return X, y


def test_vectorised_bin_thresholds_equal_scikit_learns():
    from sklearn.ensemble._hist_gradient_boosting import binning

    X, y = _weighted_problem()
    rng = np.random.default_rng(1)
    for weights in (np.where(y == 1, 19.0, 1.0), rng.random(len(y)), np.where(rng.random(len(y)) < 0.2, 0.0, 1.0),
                    None):
        for j in range(X.shape[1]):
            for max_bins in (255, 16):
                a = binning._find_binning_thresholds(X[:, j], max_bins, sample_weight=weights)
                b = binning_patch.find_binning_thresholds_vectorised(X[:, j], max_bins, sample_weight=weights)
                assert a.dtype == b.dtype and np.array_equal(a, b)


def test_model_fitted_with_the_vectorised_thresholds_is_the_same_model():
    X, y = _weighted_problem(6000, seed=3)
    kwargs = dict(max_iter=40, class_weight="balanced", early_stopping=True, validation_fraction=0.1,
                  n_iter_no_change=10, random_state=7)
    stock = HistGradientBoostingClassifier(**kwargs).fit(X, y)
    with binning_patch.installed():
        patched = HistGradientBoostingClassifier(**kwargs).fit(X, y)
    assert stock.n_iter_ == patched.n_iter_
    assert all(np.array_equal(a, b) for a, b in zip(stock._bin_mapper.bin_thresholds_,
                                                    patched._bin_mapper.bin_thresholds_, strict=True))
    assert np.array_equal(stock.predict_proba(X), patched.predict_proba(X))


def test_binning_shim_refuses_an_unchecked_scikit_learn(monkeypatch):
    monkeypatch.setattr(binning_patch, "CHECKED_SOURCE_SHA256", {"not the installed version"})
    with pytest.raises(RuntimeError, match="differs from the version"), binning_patch.installed():
        pass


# --------------------------------------------------------------------------- pinned: files this agent may not edit
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a14-performance: api._score calls features.matrix again after predict.score has "
                          "computed it, so every request is engineered twice (PERF-04); use predict.score_with_matrix")
def test_api_engineers_a_request_once(served, raw_rows, monkeypatch):
    calls = []
    original = features.engineer
    monkeypatch.setattr(features, "engineer", lambda df: calls.append(len(df)) or original(df))
    api._score(_txns(raw_rows.iloc[:3]), False)
    assert len(calls) == 1, f"features.engineer ran {len(calls)} times for one request"


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a14-performance: explain.attributions builds a new shap.TreeExplainer on every "
                          "call (PERF-07); cache one per model")
def test_shap_explainer_is_built_once_per_model(full_bundle, raw_rows, monkeypatch):
    shap = pytest.importorskip("shap")
    from fraud_detection import explain

    built = []
    original = shap.TreeExplainer

    class Counting(original):
        def __init__(self, *args, **kwargs):
            built.append(1)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(explain.shap, "TreeExplainer", Counting)
    for i in range(3):
        explain.explain_rows(full_bundle, raw_rows.iloc[[i]])
    assert len(built) == 1, f"{len(built)} explainers built for 3 explanations by one model"


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a14-performance: with sample weights and at most 200,000 rows scikit-learn 1.9 "
                          "computes the 254 bin edges of a feature with more than 255 distinct values with 254 "
                          "separate _weighted_percentile calls, each re-sorting the column (PERF-01); every "
                          "HistGradientBoosting fit here takes that path")
def test_weighted_binning_sorts_each_feature_once():
    from sklearn.ensemble._hist_gradient_boosting import binning

    X, y = _weighted_problem(3000, seed=5)
    calls = []
    original = getattr(binning, "_weighted_percentile", None)
    if original is not None:  # a release that no longer uses it has no loop to count: the test then passes, and
        # the strict marker reports that the shim in scripts/sprint/a14-performance/binning_patch.py can go
        def counting(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)

        binning._weighted_percentile = counting
    try:
        HistGradientBoostingClassifier(max_iter=2, class_weight="balanced").fit(X[:, :1], y)
    finally:
        if original is not None:
            binning._weighted_percentile = original
    assert len(calls) <= 1, f"_weighted_percentile called {len(calls)} times for one feature"
