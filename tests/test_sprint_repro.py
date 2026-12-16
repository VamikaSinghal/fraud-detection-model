"""Reproducibility audit (sprint A15, docs/reproducibility_audit.md): identifiers that depend on content only.

Regression tests for the fixes in `lineage.py` and `runlog.py`, plus strict expected-failure tests that pin what is
still open. All on tiny synthetic data.

Fixed here:
- `lineage.data_fingerprint` hashed file size and modification time, so byte-identical data got a new fingerprint
  whenever it was regenerated or copied (REP-05);
- there was no identifier of a model that survives a reload, a new process, a different PYTHONHASHSEED or a training
  machine with another thread count; `lineage.estimator_fingerprint` and `lineage.decision_fingerprint` are (REP-03,
  REP-04, and SEC-07 of docs/security_audit.md);
- `runlog.record` stamped a commit but not whether the tree was dirty, which data, which tuned parameters or which
  library versions (REP-08).
Open (strict xfail): the legacy `model_fingerprint`, which `/version` and the generated documents still quote,
changes with the training machine's thread count (REP-03); nothing records that xgboost was skipped (REP-01); no
report names the data it was computed from (REP-07); the SHAP summary figure is drawn with an unseeded generator
(REP-17).

Added after independent verification of the audit (section 11 of the document): the decision fingerprint is tested for
each of its six parts; an object whose pickled state is a plain number no longer crashes the walk; the documented
limits of the identifiers are pinned (`verbose` and `n_jobs` are left out, the data fingerprint identifies files and
not rows, the lineage report no longer says the identifiers are the same on every machine); the SHAP figure test
compares two fresh processes.
"""

import copy
import json
import os
import shutil
import subprocess
import sys

import joblib
import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from fraud_detection import config, lineage, runlog

PRINT_FINGERPRINTS = (
    "import joblib, json, sys; from fraud_detection import lineage; p = sys.argv[1]; "
    "a, b = joblib.load(p), joblib.load(p); "
    "print(json.dumps([lineage.estimator_fingerprint(a), lineage.estimator_fingerprint(b), "
    "lineage.decision_fingerprint(a), lineage.decision_fingerprint(b)]))"
)


def _in_fresh_process(code: str, *args: str, **env: str) -> str:
    out = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, check=True,
                         env={**os.environ, **env})
    return out.stdout.strip().splitlines()[-1]


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0.8).astype(int)
    return X, y


# ---- data fingerprint ------------------------------------------------------------------------------------------

def test_data_fingerprint_survives_a_copy_and_a_new_modification_time(trained_workspace, tmp_path, monkeypatch):
    before = lineage.data_fingerprint()
    assert before and len(before) == 16
    copy_dir = tmp_path / "processed"
    shutil.copytree(config.PROCESSED_DIR, copy_dir)
    for p in copy_dir.glob("*.parquet"):
        os.utime(p, (1_600_000_000, 1_600_000_000))  # same bytes, another time
    monkeypatch.setattr(config, "PROCESSED_DIR", copy_dir)
    assert lineage.data_fingerprint() == before


def test_data_fingerprint_changes_when_one_byte_changes(trained_workspace, tmp_path, monkeypatch):
    copy_dir = tmp_path / "processed"
    shutil.copytree(config.PROCESSED_DIR, copy_dir)
    monkeypatch.setattr(config, "PROCESSED_DIR", copy_dir)
    before = lineage.data_fingerprint()
    target = copy_dir / "val.parquet"
    stat = target.stat()
    raw = bytearray(target.read_bytes())
    raw[len(raw) // 2] ^= 0x01
    target.write_bytes(bytes(raw))
    os.utime(target, (stat.st_atime, stat.st_mtime))  # same size, same modification time: the old hash's blind spot
    assert target.stat().st_size == stat.st_size and int(target.stat().st_mtime) == int(stat.st_mtime)
    assert lineage.data_fingerprint() != before


def test_data_fingerprint_is_none_without_the_splits(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "nothing")
    assert lineage.data_fingerprint() is None


def test_data_fingerprint_identifies_the_files_not_the_rows(trained_workspace, tmp_path, monkeypatch):
    """The audit first said the data fingerprint "must be the same on any machine for the same code". It is a hash
    of Parquet files, and a Parquet file names the library versions that wrote it, so that was stronger than what
    the hash can promise: the same rows written another way get another fingerprint."""
    import pandas as pd
    import pyarrow

    raw = (config.PROCESSED_DIR / "val.parquet").read_bytes()
    assert f"parquet-cpp-arrow version {pyarrow.__version__}".encode() in raw
    assert f'"pandas_version": "{pd.__version__}"'.encode() in raw
    before = lineage.data_fingerprint()
    copy_dir = tmp_path / "processed"
    shutil.copytree(config.PROCESSED_DIR, copy_dir)
    rows = pd.read_parquet(copy_dir / "val.parquet")
    rows.to_parquet(copy_dir / "val.parquet", index=False, compression="gzip")  # same rows, other bytes
    pd.testing.assert_frame_equal(pd.read_parquet(copy_dir / "val.parquet"), rows)
    monkeypatch.setattr(config, "PROCESSED_DIR", copy_dir)
    assert lineage.data_fingerprint() != before


# ---- estimator and decision fingerprints -------------------------------------------------------------------------

def test_content_fingerprints_are_the_same_for_every_load_process_and_hash_seed(trained_workspace):
    path = str(config.MODELS_DIR / "hist_gradient_boosting.joblib")
    seen = {tuple(json.loads(_in_fresh_process(PRINT_FINGERPRINTS, path, PYTHONHASHSEED=seed)))
            for seed in ("0", "123")}
    assert len(seen) == 1
    first_est, second_est, first_dec, second_dec = seen.pop()
    assert first_est == second_est and first_dec == second_dec  # first and later loads in one process (SEC-07)
    assert first_est == lineage.estimator_fingerprint(joblib.load(path))  # and in this process


def test_forest_fingerprint_is_stable_although_its_pickle_is_not(tmp_path):
    """A reloaded forest's node table carries 7 padding bytes per node whose content differs between processes, so
    `pickle.dumps` and `joblib.hash` of one unchanged file differ from process to process. The content fingerprint
    reads the table field by field."""
    X, y = _toy()
    rf = RandomForestClassifier(n_estimators=8, max_depth=6, random_state=0).fit(X, y)
    path = tmp_path / "rf.joblib"
    joblib.dump({"name": "random_forest", "model": rf, "columns": list("abcd")}, path)
    seen = {_in_fresh_process(PRINT_FINGERPRINTS, str(path), PYTHONHASHSEED=seed) for seed in ("0", "0", "7")}
    assert len(seen) == 1
    assert json.loads(seen.pop())[0] == lineage.estimator_fingerprint(joblib.load(path))


def test_estimator_fingerprint_ignores_the_thread_count_recorded_at_fit_time(trained_workspace):
    b = joblib.load(config.MODELS_DIR / "hist_gradient_boosting.joblib")
    other = copy.deepcopy(b)
    other["model"]._bin_mapper.n_threads = b["model"]._bin_mapper.n_threads + 6  # as if fitted on a bigger machine
    assert lineage.estimator_fingerprint(other) == lineage.estimator_fingerprint(b)


FIT_AND_PRINT = (
    "import hashlib, json, numpy as np; from sklearn.ensemble import HistGradientBoostingClassifier; "
    "from fraud_detection import lineage; rng = np.random.default_rng(0); X = rng.normal(size=(600, 4)); "
    "y = (X[:, 0] + 0.5 * rng.normal(size=600) > 0.8).astype(int); "
    "m = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(X, y); "
    "b = {'model': m, 'columns': list('abcd')}; "
    "print(json.dumps([lineage.estimator_fingerprint(b), lineage.model_fingerprint(b), "
    "hashlib.sha256(m.predict_proba(X).tobytes()).hexdigest(), int(m._bin_mapper.n_threads)]))"
)


def _fit_with_threads(n: str) -> list:
    return json.loads(_in_fresh_process(FIT_AND_PRINT, OMP_NUM_THREADS=n))


def test_two_machines_that_learn_the_same_model_get_the_same_estimator_fingerprint():
    one, two = _fit_with_threads("1"), _fit_with_threads("2")
    if one[3] == two[3]:
        pytest.skip("this OpenMP build ignores OMP_NUM_THREADS; nothing to compare")
    assert one[2] == two[2]  # the two fits predict bit for bit the same
    assert one[0] == two[0]


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a15-reproducibility: lineage.model_fingerprint (what /version, X-Model-Fingerprint "
                          "and the generated documents quote) hashes pickle bytes, and a fitted histogram booster "
                          "stores the training machine's OpenMP thread count (_bin_mapper.n_threads), so two "
                          "machines give bit-identical models different fingerprints (32dbb8fc4dbd2364 with 8 "
                          "threads, d26f74f8446a19e3 with 2). The fix is one line, `return "
                          "estimator_fingerprint(bundle)`, and is not applied here only because it would turn the "
                          "strict xfail test_fingerprint_is_the_same_for_every_load_of_a_file in "
                          "tests/test_sprint_security.py, which this branch may not edit, into an unexpected pass")
def test_legacy_model_fingerprint_does_not_depend_on_the_training_machines_thread_count():
    one, two = _fit_with_threads("1"), _fit_with_threads("2")
    if one[3] == two[3]:
        raise AssertionError("OMP_NUM_THREADS ignored; cannot show the dependence (kept failing on purpose)")
    assert one[1] == two[1]


def test_estimator_fingerprint_changes_when_the_model_changes():
    X, y = _toy()
    cols = list("abcd")
    m = HistGradientBoostingClassifier(max_iter=10, random_state=0).fit(X, y)
    base = lineage.estimator_fingerprint({"model": m, "columns": cols})
    assert lineage.estimator_fingerprint({"model": copy.deepcopy(m), "columns": cols}) == base
    nudged = copy.deepcopy(m)
    nudged._predictors[0][0].nodes["value"][0] += 1e-9  # one leaf value, nine decimal places down
    assert lineage.estimator_fingerprint({"model": nudged, "columns": cols}) != base
    assert lineage.estimator_fingerprint({"model": m, "columns": list("abdc")}) != base
    other_seed = HistGradientBoostingClassifier(max_iter=10, random_state=1).fit(X, y)
    assert lineage.estimator_fingerprint({"model": other_seed, "columns": cols}) != base
    more_trees = HistGradientBoostingClassifier(max_iter=11, random_state=0).fit(X, y)
    assert lineage.estimator_fingerprint({"model": more_trees, "columns": cols}) != base


def test_xgboost_fingerprint_ignores_the_thread_count_in_the_pickled_booster():
    """A pickled xgboost Booster embeds its training configuration, `nthread` included, so the pickle of one model
    differs between machines; the raw model does not. Skipped where xgboost cannot load (a Mac without libomp)."""
    from fraud_detection import train

    if not train.HAS_XGB:
        pytest.skip("xgboost cannot load here (no OpenMP runtime)")
    from xgboost import XGBClassifier

    X, y = _toy(800)
    cols = list("abcd")

    def fit(**kw):
        params = {"n_estimators": 30, "max_depth": 3, "tree_method": "hist", "random_state": 0, **kw}
        return {"model": XGBClassifier(**params).fit(X, y), "columns": cols}

    one, two = fit(n_jobs=1), fit(n_jobs=2)
    assert (one["model"].predict_proba(X) == two["model"].predict_proba(X)).all()
    assert lineage.estimator_fingerprint(one) == lineage.estimator_fingerprint(two)
    assert lineage.estimator_fingerprint(fit(n_jobs=1, n_estimators=31)) != lineage.estimator_fingerprint(one)


def test_decision_fingerprint_covers_the_rule_and_the_estimator_fingerprint_does_not(trained_workspace):
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    est, dec = lineage.estimator_fingerprint(b), lineage.decision_fingerprint(b)
    moved = dict(b, threshold=0.999, review_band=(0.5, 0.6))
    assert lineage.estimator_fingerprint(moved) == est
    assert lineage.decision_fingerprint(moved) != dec
    assert lineage.decision_fingerprint(dict(b, cost_threshold=0.123)) != dec
    assert lineage.decision_fingerprint(dict(b)) == dec
    bare = {k: v for k, v in b.items() if k in ("name", "model", "columns")}
    assert lineage.decision_fingerprint(bare) != dec and lineage.estimator_fingerprint(bare) == est


def test_decision_fingerprint_changes_with_each_of_its_six_parts(trained_workspace):
    """Independent verification found that dropping calibrator, conformal and ood from `lineage.DECISION_KEYS` left
    the suite green: only threshold, cost_threshold and review_band were tested. Each part is nudged alone here."""
    from sklearn.isotonic import IsotonicRegression

    b = joblib.load(config.MODELS_DIR / "best.joblib")
    calibrator = IsotonicRegression(out_of_bounds="clip").fit([0.1, 0.4, 0.6, 0.9], [0.0, 0.0, 1.0, 1.0])
    full = dict(b, threshold=0.6, cost_threshold=1 / 11, review_band=[0.009, 0.9], calibrator=calibrator,
                conformal={"alpha": 0.02, "q_legit": 0.5, "q_fraud": 0.7, "n_legit": 900, "n_fraud": 18},
                ood={"detector": None, "cutoff": -0.1, "flag_rate": 0.01, "bounds": np.array([[0.0, 1.0]])})
    assert set(lineage.DECISION_KEYS) == {"threshold", "cost_threshold", "review_band", "calibrator", "conformal",
                                          "ood"}
    est, dec = lineage.estimator_fingerprint(full), lineage.decision_fingerprint(full)
    assert lineage.decision_fingerprint(copy.deepcopy(full)) == dec
    eps = 1e-9
    other_calibrator = copy.deepcopy(calibrator)
    other_calibrator.y_thresholds_[0] += eps
    other_bounds = full["ood"]["bounds"].copy()
    other_bounds[0, 1] += eps
    nudged = {
        "threshold": full["threshold"] + eps,
        "cost_threshold": full["cost_threshold"] + eps,
        "review_band": [full["review_band"][0] + eps, full["review_band"][1]],
        "calibrator": other_calibrator,
        "conformal": dict(full["conformal"], q_fraud=full["conformal"]["q_fraud"] + eps),
        "ood": dict(full["ood"], cutoff=full["ood"]["cutoff"] + eps),
    }
    assert set(nudged) == set(lineage.DECISION_KEYS)
    seen = {dec}
    for key, value in nudged.items():
        changed = dict(full, **{key: value})
        assert lineage.estimator_fingerprint(changed) == est, key
        assert lineage.decision_fingerprint(changed) not in seen, key  # moved, and not onto another part's value
        seen.add(lineage.decision_fingerprint(changed))
        removed = {k: v for k, v in full.items() if k != key}
        assert lineage.decision_fingerprint(removed) != dec, key
    assert lineage.decision_fingerprint(dict(full, ood=dict(full["ood"], bounds=other_bounds))) not in seen


class _StateIsANumber:
    """An object whose pickled state is a plain number: `__reduce_ex__` returns (constructor, (class,), 3.5)."""

    def __init__(self, value):
        self.value = value

    def __getstate__(self):
        return self.value

    def __setstate__(self, state):
        self.value = state


def test_fingerprints_handle_an_object_whose_pickled_state_is_not_a_container():
    """`lineage._feed` called `list()` on any state that was not a dict, tuple or list, so a state that is a number
    raised TypeError ('float' object is not iterable) and `fraud-lineage` would have crashed on such an estimator."""
    import hashlib
    import pickle

    assert pickle.loads(pickle.dumps(_StateIsANumber(3.5))).value == 3.5  # a legitimate, picklable object

    def digest(obj):
        h = hashlib.sha256()
        lineage._feed(h, obj)
        return h.hexdigest()

    assert digest(_StateIsANumber(3.5)) == digest(_StateIsANumber(3.5))
    assert len({digest(_StateIsANumber(v)) for v in (3.5, 4.5, 3, "3.5", b"3.5")}) == 5
    bundle = {"name": "odd", "model": _StateIsANumber(3.5), "columns": ["a", "b"]}
    other = dict(bundle, model=_StateIsANumber(7))
    assert lineage.estimator_fingerprint(bundle) != lineage.estimator_fingerprint(other)
    with_rule = dict(bundle, threshold=0.5, calibrator=_StateIsANumber(0.25))
    assert lineage.decision_fingerprint(with_rule) != lineage.decision_fingerprint(
        dict(with_rule, calibrator=_StateIsANumber(0.75)))


def test_estimator_fingerprint_leaves_out_verbose_and_n_jobs_and_nothing_else_among_the_parameters():
    """The names in `lineage.EXECUTION_ONLY` are skipped wherever they occur, and two of them are constructor
    parameters. The audit first said the fingerprint changes when "a hyperparameter" changes; it does, except for
    these two. Pinned so the documented limit and the code cannot drift apart unnoticed."""
    X, y = _toy()
    rf = RandomForestClassifier(n_estimators=4, max_depth=4, random_state=0, n_jobs=1).fit(X, y)
    base = lineage.estimator_fingerprint({"model": rf, "columns": list("abcd")})
    for name, value in (("n_jobs", 3), ("verbose", 2)):
        other = copy.deepcopy(rf)
        setattr(other, name, value)
        assert other.get_params()[name] != rf.get_params()[name]  # a real constructor parameter was changed
        assert lineage.estimator_fingerprint({"model": other, "columns": list("abcd")}) == base, name
    for name, value in (("max_depth", 5), ("min_samples_leaf", 2), ("random_state", 1), ("class_weight", "balanced")):
        other = copy.deepcopy(rf)
        setattr(other, name, value)
        assert lineage.estimator_fingerprint({"model": other, "columns": list("abcd")}) != base, name


def test_canonical_walk_ignores_dict_order_and_padding_and_reads_values():
    import hashlib

    def digest(obj):
        h = hashlib.sha256()
        lineage._feed(h, obj)
        return h.hexdigest()

    assert digest({"a": 1, "b": [1.5, None]}) == digest({"b": [1.5, None], "a": 1})
    assert digest({"a": 1}) != digest({"a": 2}) and digest([1, 2]) != digest([2, 1]) and digest(1) != digest(1.0)
    assert digest({"x", "y", "z"}) == digest({"z", "y", "x"})
    assert digest({"a": 1, "n_threads": 2}) == digest({"a": 1, "n_threads": 8})  # execution-only key
    padded = np.dtype({"names": ["i", "flag"], "formats": ["<i8", "u1"], "itemsize": 16})  # 7 padding bytes
    one, two = np.zeros(3, dtype=padded), np.zeros(3, dtype=padded)
    two.view(np.uint8).reshape(3, 16)[:, 9:] = 0xAB  # garbage in the padding only
    assert one.tobytes() != two.tobytes() and digest(one) == digest(two)
    two["flag"][1] = 1
    assert digest(one) != digest(two)
    assert digest(np.arange(3, dtype="<i4")) != digest(np.arange(3, dtype="<i8"))
    assert digest(np.array(["a", "b"], dtype=object)) != digest(np.array(["a", "c"], dtype=object))
    loop = [1]
    loop.append(loop)  # a container that contains itself must not recurse for ever
    assert digest(loop) == digest(loop) and digest(loop) != digest([1])


def test_lineage_audit_and_report_carry_the_content_identifiers(trained_workspace, tmp_path, monkeypatch):
    out = tmp_path / "lineage_repro.md"
    monkeypatch.setattr(lineage, "LINEAGE_PATH", out)
    res = lineage.audit()
    m = res["model"]
    b = joblib.load(config.MODELS_DIR / "best.joblib")
    assert m["estimator_fingerprint"] == lineage.estimator_fingerprint(b)
    assert m["decision_fingerprint"] == lineage.decision_fingerprint(b)
    assert m["file_sha256"] == lineage.file_sha256(config.MODELS_DIR / "best.joblib") and len(m["file_sha256"]) == 64
    assert res["data"]["fingerprint"] == lineage.data_fingerprint()
    lineage.write_report(res, out)
    text = out.read_text()
    assert m["estimator_fingerprint"] in text and m["decision_fingerprint"] in text and m["fingerprint"] in text


def test_lineage_report_does_not_promise_more_than_was_checked(trained_workspace, tmp_path):
    """The report used to print "Content identifiers, the same wherever and whenever they are computed" and "(content
    of the three splits)". Neither was shown: one machine was used, the data fingerprint hashes Parquet bytes that
    embed library versions, and the estimator fingerprint walks library-specific state."""
    out = tmp_path / "lineage_scope.md"
    lineage.write_report(lineage.audit(), out)
    text = " ".join(out.read_text().split())
    for overclaim in ("wherever and whenever", "any machine", "content of the three splits"):
        assert overclaim not in text
    assert lineage.CONTENT_ID_SCOPE in text
    for said in ("one machine", "tied to the library versions", "`verbose` and `n_jobs`"):
        assert said in lineage.CONTENT_ID_SCOPE
    assert "split files' bytes" in text and "pyarrow and pandas versions" in text and "not the rows" in text


# ---- run log -----------------------------------------------------------------------------------------------------

def test_run_log_entry_says_which_code_data_parameters_and_libraries(trained_workspace, tmp_path, monkeypatch):
    # a private models directory and log file: the session workspace is shared with every other test
    models = tmp_path / "models"
    models.mkdir()
    shutil.copyfile(config.MODELS_DIR / "best.joblib", models / "best.joblib")
    monkeypatch.setattr(config, "MODELS_DIR", models)
    monkeypatch.setattr(runlog, "runs_path", lambda: tmp_path / "runs" / "runs.jsonl")
    without = runlog.record(kind="repro-test")
    assert without["tuned_params_on_disk"] is None
    (models / "tuned_params.json").write_text(json.dumps({"hist_gradient_boosting": {"max_leaf_nodes": 15}}))
    entry = runlog.record(kind="repro-test")
    assert entry["tuned_params_on_disk"] == {"hist_gradient_boosting": {"max_leaf_nodes": 15}}
    assert entry["data_fingerprint"] == lineage.data_fingerprint() and entry["data_fingerprint"]
    best = joblib.load(models / "best.joblib")
    assert entry["best_model"] == {"name": best["name"], "estimator_fingerprint": lineage.estimator_fingerprint(best),
                                   "decision_fingerprint": lineage.decision_fingerprint(best)}
    assert "git_dirty" in entry and entry["git_dirty"] in (True, False, None)
    env = entry["environment"]
    assert env["python"] and env["scikit-learn"] and env["numpy"] and env["cpu_count"]
    assert runlog.load() == [json.loads(json.dumps(without)), json.loads(json.dumps(entry))]  # round-trips


def test_run_log_marks_a_dirty_tree_and_handles_a_directory_that_is_not_a_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    git_env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(tmp_path.parent)}
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    assert runlog.git_sha() == "unknown" and runlog.git_dirty() is None

    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false",
                        *args], cwd=tmp_path, check=True, capture_output=True, env=git_env)

    git("init", "-q")
    (tmp_path / "code.py").write_text("x = 1\n")
    git("add", "code.py")
    git("commit", "-q", "-m", "first")
    assert runlog.git_sha() != "unknown" and runlog.git_dirty() is False
    (tmp_path / "code.py").write_text("x = 2\n")
    assert runlog.git_dirty() is True
    entry = runlog.record(kind="repro-test")
    assert entry["git_dirty"] is True and entry["data_fingerprint"] is None and entry["tuned_params_on_disk"] is None
    assert entry["best_model"] is None
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "best.joblib").write_bytes(b"not a pickle")
    assert "unreadable" in runlog.record(kind="repro-test")["best_model"]  # logged, and the run is not failed


def test_fraud_runs_prints_old_and_new_entries(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(config, "ROOT", tmp_path)
    (tmp_path / "runs").mkdir()
    old = {"time": "2026-11-24T04:33:26+00:00", "git_sha": "767ad51", "data": "synthetic", "best": "hgb",
           "models": {"hgb": {"val_pr_auc": 0.8859}}, "n_train": 210000, "n_features": 28}
    new = {**old, "git_dirty": True, "data_fingerprint": "0123456789abcdef", "tuned_params_on_disk": None}
    promotion = {"time": "2026-11-25T00:00:00+00:00", "git_sha": "767ad51", "kind": "promotion"}
    (tmp_path / "runs" / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in (old, new, promotion)) + "\n")
    monkeypatch.setattr(sys, "argv", ["fraud-runs"])
    runlog.main()
    out = capsys.readouterr().out
    assert "767ad51*" in out and "0123456789abcdef" in out and "promotion" in out and "0.8859" in out
    assert "uncommitted changes" in out
    # the "tuned" column describes the disk when the entry was written, not what a --no-tuned run fitted
    assert "--no-tuned" in out and "when the entry was written" in out
    (tmp_path / "runs" / "runs.jsonl").write_text(json.dumps(old) + "\n")
    runlog.main()
    assert "--no-tuned" not in capsys.readouterr().out  # no legend for a log without the column


# ---- data ----------------------------------------------------------------------------------------------------------

COMMITTED_SYNTHETIC_SHA256 = "ccd154d720c0020e31ea15027f707cb1a696ae60da4a7d6f1c07cc709c98636d"


def _same_stack_as_the_recorded_run() -> bool:
    import platform

    import pandas as pd

    return (sys.platform == "darwin" and platform.machine() == "arm64"
            and np.__version__.startswith("2.4.") and pd.__version__.startswith("3.1."))


@pytest.mark.skipif(not _same_stack_as_the_recorded_run(),
                    reason="the hash was recorded on macOS arm64 with numpy 2.4 and pandas 3.1; whether another "
                           "platform or library version writes the same bytes has not been tested")
def test_default_synthetic_data_is_the_file_the_committed_numbers_were_computed_on():
    """Nothing in the pipeline checks this: the 300,000-row file every committed number rests on is identified only
    by the generator's code and seed. If a library upgrade or an edit to synth.py changes one byte, every report is
    about other data, and this is the test that says so."""
    import hashlib

    from fraud_detection import synth

    df = synth.generate(300_000, 0.0013, config.SEED)
    assert hashlib.sha256(df.to_csv(index=False).encode()).hexdigest() == COMMITTED_SYNTHETIC_SHA256
    assert int(df[config.TARGET].sum()) == 390


# ---- the reproduce target -------------------------------------------------------------------------------------------

def test_reproduce_target_tunes_first_names_the_candidates_and_cannot_run_in_parallel():
    """Read from the Makefile's text (make is never run by the tests). Under `make -j` the grouped sub-makes of
    `reproduce` would run studies that rewrite models/best.joblib at the same time; `.NOTPARALLEL` rules that out."""
    from pathlib import Path

    lines = (Path(__file__).resolve().parents[1] / "Makefile").read_text().splitlines()
    assert ".NOTPARALLEL:" in lines
    start = lines.index("reproduce:")
    recipe = []
    for line in lines[start + 1:]:
        if not line.startswith("\t"):
            break
        recipe.append(line.strip())
    assert recipe and all(line.startswith("$(MAKE) ") for line in recipe)
    # the words after $(MAKE) that are goals, not variable assignments such as INPUT=... or TRAIN_ARGS="... $(X)"
    goals = [word for line in recipe for word in line.split()[1:] if "=" not in word and not word.startswith("$")]
    assert goals.index("tune") < goals.index("train") < goals.index("evaluate")
    documents = [goals.index(g) for g in ("model-card", "threat-model", "report", "site")]
    studies = [goals.index(g) for g in ("attack", "calibrate", "conformal", "ood", "privacy", "release", "feedback",
                                        "poison", "experiments", "ablation")]
    assert max(studies) < min(documents) and goals[-1] == "lineage" and recipe[-1].endswith("STRICT=1")
    assert any('TRAIN_ARGS="--models $(REPRODUCE_MODELS)"' in line for line in recipe)
    models = next(line for line in lines if line.startswith("REPRODUCE_MODELS"))
    assert models.split("=")[1].split() == ["logistic_regression", "random_forest", "hist_gradient_boosting"]


# ---- open, in files this branch does not own ------------------------------------------------------------------------

@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a15-reproducibility: which model becomes models/best.joblib depends on whether the "
                          "xgboost library can load on the machine (train.HAS_XGB; it cannot on a Mac without "
                          "libomp). With it, xgboost wins validation (0.9100 vs 0.8859) and every headline number "
                          "describes another model. Nothing train.py writes records that a candidate was skipped")
def test_training_records_which_candidate_models_were_unavailable(trained_workspace):
    recorded = (config.MODELS_DIR / "metrics_val.json").read_text()
    assert "xgboost" in recorded  # as a trained model, or as a candidate that was requested or skipped


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a15-reproducibility: no report or JSON artifact names the commit, the data or the "
                          "model it was computed from (only reports/lineage.md does, by modification time), so a "
                          "number in reports/results.md cannot be tied to the splits and estimator that produced it")
def test_results_report_names_the_data_it_was_computed_from(trained_workspace):
    text = config.RESULTS_PATH.read_text() + (config.MODELS_DIR / "test_metrics.json").read_text()
    assert lineage.data_fingerprint() in text


DRAW_SHAP_FIGURES = (
    "import sys, joblib; from pathlib import Path; from fraud_detection import config, explain; "
    "config.PROCESSED_DIR = Path(sys.argv[1]); config.FIGURES_DIR = Path(sys.argv[3]); "
    "explain.global_figures(joblib.load(sys.argv[2]), n=300); print('done')"
)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a15-reproducibility: explain.global_figures calls shap.summary_plot without `rng`, "
                          "so shap orders and jitters the points with numpy's unseeded global generator and "
                          "reports/figures/shap_summary.png is a different file on every run of the same model and "
                          "data (three full-size runs, three files). Passing rng=np.random.default_rng(seed) fixes it")
def test_shap_summary_figure_is_the_same_file_on_every_run(trained_workspace, tmp_path):
    """Two fresh processes, as two runs of `fraud-explain --global` are. (The first version of this test drew the
    figure twice in one process, where the second call would differ even with a seeded global generator, so it did
    not pin the claim it states.)"""
    from fraud_detection import explain
    if not explain.HAS_SHAP:
        pytest.skip("shap is not installed")
    model = str(config.MODELS_DIR / "hist_gradient_boosting.joblib")
    written = []
    for name in ("first", "second"):
        _in_fresh_process(DRAW_SHAP_FIGURES, str(config.PROCESSED_DIR), model, str(tmp_path / name),
                          MPLBACKEND="Agg")
        written.append({f: (tmp_path / name / f).read_bytes()
                        for f in ("shap_bar.png", "shap_mean_abs.csv", "shap_summary.png")})
    if written[0]["shap_bar.png"] != written[1]["shap_bar.png"] or (
            written[0]["shap_mean_abs.csv"] != written[1]["shap_mean_abs.csv"]):
        raise RuntimeError("the attributions themselves changed between two runs; that is a different problem")
    assert written[0]["shap_summary.png"] == written[1]["shap_summary.png"]
