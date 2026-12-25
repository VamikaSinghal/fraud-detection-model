"""Tests added by the test-suite audit (sprint a12-testing, docs/test_suite_audit.md).

Each test was written against a hand-made bug (a "mutant", scripts/sprint/a12-testing/mutate.py) that the suite either
missed or caught only by luck, and each compares the code with an oracle that does not re-run the code under test: a
brute-force reference, a hand computation, exact finite-sample theory, a known-truth simulation, a stub whose output
is fixed by the test, or an invariance that must hold. Tests that run a module's `main()` do it in a private copy of
the session workspace, so they neither read nor change the bundle the other tests share.

All data here are synthetic (the generator in `fraud_detection.synth`, or arrays drawn in the test).
"""

import json
import math
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st
from sklearn.ensemble import HistGradientBoostingClassifier

import fraud_detection
from fraud_detection import (
    api,
    calibration,
    confidence,
    config,
    conformal,
    data,
    drift,
    evaluate,
    monitor,
    narrate,
    predict,
    sequence,
    synth,
    thresholds,
    train,
    uncertainty,
)
from fraud_detection.features import engineer, to_matrix

# derandomize: the same examples on every run, so a failure is reproducible and a mutation run is repeatable
PROPERTY = settings(max_examples=60, deadline=None, derandomize=True)


def open_issue(reason: str):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"SPRINT-a12-testing: {reason}")


# ------------------------------------------------------------------------------------------------ private workspace
def _private_workspace(ws: Path, tmp: Path, monkeypatch) -> Path:
    """Copy the session workspace's splits and trained models to `tmp` and point `config` at the copy until the test
    ends. Only what `train` wrote is copied (not `best.joblib`, which other tests keep changing), so what a test
    sees does not depend on which tests ran before it."""
    tmp.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ws / "processed_dir", tmp / "processed_dir")
    (tmp / "models_dir").mkdir()
    val_metrics = json.loads((ws / "models_dir" / "metrics_val.json").read_text())
    for name in ["metrics_val.json", *(f"{n}.joblib" for n in val_metrics if n != "best")]:
        shutil.copy2(ws / "models_dir" / name, tmp / "models_dir" / name)
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp / "processed_dir")
    monkeypatch.setattr(config, "MODELS_DIR", tmp / "models_dir")
    monkeypatch.setattr(config, "FIGURES_DIR", tmp / "figures_dir")
    monkeypatch.setattr(config, "RESULTS_PATH", tmp / "results.md")
    monkeypatch.setattr(config, "ROOT", tmp)
    monkeypatch.setattr(calibration, "CALIBRATION_PATH", tmp / "reports" / "calibration.md")
    monkeypatch.setattr(conformal, "CONFORMAL_PATH", tmp / "reports" / "conformal.md")
    monkeypatch.setattr(uncertainty, "UNCERTAINTY_PATH", tmp / "reports" / "uncertainty.md")
    # permutation importance is a figure, not a rule; skipping it saves a process pool per call
    monkeypatch.setattr(evaluate, "feature_importance", lambda bundle, X, y, **k: pd.DataFrame(
        {"native": 0.0, "permutation": 0.0}, index=bundle["columns"]))
    return tmp


def _run(monkeypatch, main, *argv: str):
    monkeypatch.setattr(sys, "argv", list(argv))
    main()


# ------------------------------------------------------------------------------------------------ leakage of labels
def _rules_and_test_numbers(models_dir: Path) -> tuple[dict, dict]:
    """(every decision rule the three modules save, every number they report about the test split)."""
    b = joblib.load(models_dir / "best.joblib")
    rules = {"thresholds": json.loads((models_dir / "thresholds.json").read_text()), "threshold": b["threshold"],
             "calibrator": b["calibrator"].predict(np.linspace(0, 1, 2001)).tolist(),
             "cost_threshold": b["cost_threshold"], "review_band": b["review_band"], "conformal": b["conformal"]}
    cal = json.loads((models_dir / "calibration.json").read_text())
    numbers = {"test_metrics": json.loads((models_dir / "test_metrics.json").read_text()),
               "calibration": {k: cal[k] for k in ("brier_raw", "brier_cal")},
               "conformal": json.loads((models_dir / "conformal.json").read_text())["rows"]}
    return rules, numbers


def test_decision_rules_do_not_depend_on_test_labels(trained_workspace, tmp_path, monkeypatch):
    """Replace the test labels with garbage (a permutation) and re-run evaluate, calibrate and conformal: every rule
    they save (each model's threshold, the calibrator, the review band, the conformal quantiles and alpha) must be
    identical, and every number they report about the test split must change, which shows the labels did reach the
    code. A threshold tuned on test, or a calibrator fitted on test, fails the first half."""
    out = {}
    for name in ("clean", "garbled"):
        ws = _private_workspace(trained_workspace[0], tmp_path / name, monkeypatch)
        if name == "garbled":
            path = ws / "processed_dir" / "test.parquet"
            test = pd.read_parquet(path)
            test[config.TARGET] = np.random.default_rng(0).permutation(test[config.TARGET].to_numpy())
            test.to_parquet(path, index=False)
        _run(monkeypatch, evaluate.main, "evaluate")
        _run(monkeypatch, calibration.main, "calibrate")
        _run(monkeypatch, conformal.main, "conformal")
        out[name] = _rules_and_test_numbers(ws / "models_dir")
    (rules, numbers), (rules_g, numbers_g) = out["clean"], out["garbled"]
    for key in rules:
        assert rules[key] == rules_g[key], f"{key} changed when only the test labels changed"
    for key in numbers:
        assert numbers[key] != numbers_g[key], f"{key} did not change: the garbled labels never reached the code"


# ------------------------------------------------------------------------------------------------ account history
def _brute_force_history(rows: list[tuple[int, str, int]], window: int) -> list[tuple[int, float, int]]:
    """(prior transactions, prior amount, prior transactions in the trailing window) of each row, one row at a time:
    the same account's rows with a strictly smaller step; the window is [step - window, step)."""
    out = []
    for step, account, _ in rows:
        prior = [(s, a) for s, acc, a in rows if acc == account and s < step]
        out.append((len(prior), float(sum(a for _, a in prior)), sum(1 for s, _ in prior if s >= step - window)))
    return out


@PROPERTY
@given(rows=st.lists(st.tuples(st.integers(0, 60), st.sampled_from("ABC"), st.integers(1, 1000)), min_size=1,
                     max_size=25))
@example(rows=[(0, "A", 5), (24, "A", 7), (25, "A", 11), (25, "B", 1), (24, "A", 2)])  # the window's edge
def test_history_matches_a_brute_force_reference(rows):
    """Integer amounts, so both sums are exact and the comparison is equality, not a tolerance."""
    df = pd.DataFrame(rows, columns=["step", "nameDest", "amount"]).astype({"amount": "float64"})
    got = sequence.add_history(df, "nameDest", "dest")
    cols = ["dest_prior_txns", "dest_prior_amount", f"dest_prior_txns_{sequence.WINDOW}h"]
    assert [tuple(r) for r in got[cols].itertuples(index=False)] == _brute_force_history(rows, sequence.WINDOW)


def test_history_window_boundary_is_pinned():
    """The trailing window is [step - 24, step): a transaction exactly 24 steps earlier counts, one at the same step
    does not. Written out by hand so that a change to either edge is a deliberate change to this table."""
    df = pd.DataFrame({"step": [0, 24, 25, 48, 49, 49], "nameDest": ["A"] * 6, "amount": [1.0] * 6})
    got = sequence.add_history(df, "nameDest", "dest")
    #                     step:   0  24  25  48  49  49
    assert got["dest_prior_txns_24h"].tolist() == [0, 1, 1, 2, 2, 2]
    assert got["dest_prior_txns"].tolist() == [0, 1, 2, 3, 4, 4]


# ------------------------------------------------------------------------------------------------ splits
def test_temporal_split_windows_are_disjoint_and_in_time_order():
    """drift.temporal_split feeds the "temporal split" PR-AUC: train, validation and test must partition the rows
    and every training step must precede every validation step, which must precede every test step."""
    df = pd.DataFrame({"step": np.repeat(np.arange(1, 101), 3), "row": np.arange(300)})
    tr, va, te = drift.temporal_split(df.sample(frac=1.0, random_state=0))
    assert (len(tr), len(va), len(te)) == (210, 45, 45)  # steps 1-70, 71-85, 86-100
    assert sorted([*tr.row, *va.row, *te.row]) == list(range(300))
    assert tr.step.max() < va.step.min() and va.step.max() < te.step.min()


def test_stratified_split_puts_the_expected_fraud_count_in_each_part():
    """At a realistic base rate (0.5%: 100 frauds in 20,000 rows) a stratified 70/15/15 split puts 70, 15 and 15
    frauds in the parts, give or take one for rounding. Unstratified, the test split's count has a standard
    deviation of 3.6, so five seeds all landing within one is not something chance does."""
    n, frauds = 20_000, 100
    y = np.zeros(n, dtype="int8")
    y[np.random.default_rng(0).choice(n, frauds, replace=False)] = 1
    df = pd.DataFrame({"x": np.arange(n), config.TARGET: y})
    for seed in range(5):
        parts = data.split(df, seed=seed)
        assert sorted(np.concatenate([p["x"].to_numpy() for p in parts]).tolist()) == list(range(n))
        for part, rows, expected in zip(parts, (14_000, 3_000, 3_000), (70, 15, 15), strict=True):
            assert abs(len(part) - rows) <= 1
            assert abs(int(part[config.TARGET].sum()) - expected) <= 1, (seed, rows, int(part[config.TARGET].sum()))


# ------------------------------------------------------------------------------------------------ reproducibility
def _small_matrix(rows: int = 1500, seed: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    raw = synth.generate(rows=rows, fraud_rate=0.03, seed=seed).drop(columns=config.LEAKAGE_COLS)
    X, y = to_matrix(engineer(raw))
    return X.astype(float), y


def test_same_seed_gives_identical_predictions_and_the_seed_matters():
    """Same seed: bit-identical scores. A different seed must give different scores, otherwise "deterministic for a
    seed" would also be true of a pipeline that ignores its seed, and a seed-variance study would report zero."""
    X, y = _small_matrix(rows=500)

    def scores(seed: int) -> np.ndarray:
        model = train.build_models(pos_weight=1.0, seed=seed)["hist_gradient_boosting"]
        return model.fit(X, y).predict_proba(X)[:, 1]

    first, again, other = scores(3), scores(3), scores(4)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_seed_variance_study_retrains_with_each_seed(monkeypatch):
    """confidence.seed_variance backs "PR-AUC varies by X across training seeds"; each retrain must get its seed."""
    X, y = _small_matrix(rows=600)
    seen = []

    def spy(model, name, X_tr, y_tr, X_val, y_val):
        seen.append(model.get_params()["random_state"])
        model.fit(X_tr, y_tr)

    monkeypatch.setattr(confidence, "fit", spy)
    bundle = {"name": "hist_gradient_boosting", "model": HistGradientBoostingClassifier(max_iter=3, random_state=0)}
    out = confidence.seed_variance(bundle, X, y, X, y, X, y, seeds=(11, 12, 13))
    assert seen == [11, 12, 13] and out["seed"].tolist() == [11, 12, 13]


_HASHSEED_SCRIPT = textwrap.dedent("""
    import hashlib

    import numpy as np

    from fraud_detection import calibration, config, data, synth, train
    from fraud_detection.evaluate import tune_threshold
    from fraud_detection.features import engineer, to_matrix
    from fraud_detection.predict import score
    from fraud_detection.sequence import add_account_history

    def digest(a):
        return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

    raw = synth.generate(rows=1500, fraud_rate=0.03, seed=11).drop(columns=config.LEAKAGE_COLS)
    tr, va, te = data.split(add_account_history(raw))
    (X_tr, y_tr), (X_va, y_va) = to_matrix(engineer(tr)), to_matrix(engineer(va))
    cols = list(X_tr.columns)
    X_va = X_va.reindex(columns=cols, fill_value=0)
    models = train.build_models(pos_weight=1.0)
    lr = models["logistic_regression"].fit(X_tr, y_tr)
    hgb = models["hist_gradient_boosting"].fit(X_tr, y_tr)
    p_va = hgb.predict_proba(X_va)[:, 1]
    cal = calibration.fit_calibrator(p_va, y_va.to_numpy())
    t = calibration.cost_threshold()
    band = calibration.choose_band(calibration.selective_table(y_va.to_numpy(), cal.predict(p_va), t), 0.02)
    bundle = {"name": "hist_gradient_boosting", "model": hgb, "columns": cols,
              "threshold": tune_threshold(y_va, p_va)[0], "calibrator": cal, "cost_threshold": t,
              "review_band": [float(band.lo), float(band.hi)]}
    out = score(te.drop(columns=[config.TARGET]), bundle)
    print("columns", ",".join(cols))
    print("features", digest(X_tr.to_numpy(dtype=float)))
    print("logistic", digest(lr.predict_proba(X_va)[:, 1]))
    print("booster", digest(out["fraud_probability"].to_numpy()))
    print("rule", repr(bundle["threshold"]), bundle["review_band"])
    print("decisions", hashlib.sha256(",".join(out["decision"]).encode()).hexdigest())
""")


def test_predictions_do_not_depend_on_pythonhashseed():
    """Two fresh interpreters with different PYTHONHASHSEED values must produce the same features, scores, rule and
    decisions: nothing may depend on the iteration order of a set or on a string hash."""
    src = str(Path(fraud_detection.__file__).resolve().parents[1])
    outputs = []
    for seed in ("1", "123"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "MPLBACKEND": "Agg",
               "PYTHONPATH": os.pathsep.join([src, *filter(None, [os.environ.get("PYTHONPATH")])])}
        res = subprocess.run([sys.executable, "-c", _HASHSEED_SCRIPT], capture_output=True, text=True, env=env,
                             timeout=600)
        assert res.returncode == 0, res.stderr[-2000:]
        outputs.append(res.stdout)
    assert len(outputs[0].splitlines()) == 6
    assert outputs[0] == outputs[1]


# ------------------------------------------------------------------------------------------------ numerical
def _true_cost(y: np.ndarray, p: np.ndarray, t: float, c_fn: float, c_fp: float) -> float:
    return c_fn * int(((p < t) & (y == 1)).sum()) + c_fp * int(((p >= t) & (y == 0)).sum())


@PROPERTY
@given(rows=st.lists(st.tuples(st.booleans(), st.integers(0, 20)), min_size=2, max_size=40),
       c_fn=st.integers(1, 20), c_fp=st.integers(1, 20))
def test_cost_tuned_threshold_is_the_brute_force_optimum(rows, c_fn, c_fp):
    """Scores on a coarse grid (so ties are common). Where the top score belongs to a fraud, every threshold flags at
    least one fraud; there the returned cost must be the true cost of the returned threshold and the minimum over
    all thresholds. (Without that condition the function is wrong: see the expected failure below.)"""
    y = np.array([int(label) for label, _ in rows])
    p = np.array([s / 20 for _, s in rows])
    y[int(np.argmax(p))] = 1
    assume((y == 0).any())
    thr, cost = evaluate.tune_threshold(y, p, c_fn, c_fp)
    assert math.isclose(cost, _true_cost(y, p, thr, c_fn, c_fp), abs_tol=1e-6)
    assert math.isclose(cost, min(_true_cost(y, p, t, c_fn, c_fp) for t in np.unique(p)), abs_tol=1e-6)


@open_issue("TST-03: evaluate.tune_threshold sets false positives to 0 wherever precision is 0 (evaluate.py:37), "
            "i.e. at every threshold that flags legitimate rows and no fraud, so it can return a threshold that "
            "blocks legitimate traffic, catches nothing, and is reported at the cost of flagging nothing")
def test_tune_threshold_counts_false_positives_where_no_fraud_is_flagged():
    y, p = np.array([1, 0, 0, 0]), np.array([0.1, 0.9, 0.8, 0.7])
    thr, cost = evaluate.tune_threshold(y, p, c_fn=1.0, c_fp=1.0)
    # today: thr 0.7, reported cost 1.0; at 0.7 three legitimate rows are blocked and the fraud is missed (cost 4)
    assert cost == _true_cost(y, p, thr, 1.0, 1.0)


def test_balance_error_and_delta_features_by_hand():
    """One transfer of 600 from an account holding 1,000 to one holding 50 that ends at 700 (50 more than booked)."""
    row = pd.DataFrame([{"step": 30, "type": "TRANSFER", "amount": 600.0, "nameOrig": "C1", "oldbalanceOrg": 1000.0,
                         "newbalanceOrig": 400.0, "nameDest": "C2", "oldbalanceDest": 50.0, "newbalanceDest": 700.0}])
    f = engineer(row).iloc[0]
    assert f["errorBalanceOrig"] == 0.0        # 400 + 600 - 1000
    assert f["errorBalanceDest"] == -50.0      # 50 + 600 - 700
    assert f["deltaOrig"] == 600.0 and f["deltaDest"] == 650.0
    assert f["amountToOrigBalance"] == 600.0 / 1001.0 and math.isclose(f["logAmount"], math.log1p(600.0), rel_tol=1e-12)
    assert (f["hourOfDay"], f["dayOfMonth"]) == (6, 1)
    assert not f["origEmptiedOut"] and not f["destIsMerchant"] and f["destIsNew"]


def test_psi_by_hand_uses_the_reference_deciles():
    """Reference: 0..99, so its deciles hold 10 values each. New sample: 100 values below 10, all in the first
    reference bin. PSI = (1 - 0.1) ln(1 / 0.1) + 9 (1e-6 - 0.1) ln(1e-6 / 0.1), with empty bins clipped to 1e-6.
    Binning on the new sample's deciles instead gives 3.65."""
    reference, new = np.arange(100.0), np.tile(np.arange(10.0), 10)
    by_hand = 0.9 * math.log(10.0) + 9 * (1e-6 - 0.1) * math.log(1e-5)
    assert math.isclose(by_hand, 12.43386, abs_tol=1e-4)
    assert math.isclose(drift.psi(reference, new), by_hand, rel_tol=1e-9)
    assert drift.psi(reference, reference) == 0.0


class _ColumnModel:
    """A stand-in model whose fraud score is a column of the feature matrix, scaled: the test fixes every score."""

    def __init__(self, column: str, scale: float = 1.0):
        self.column, self.scale = column, scale

    def predict_proba(self, X):
        p = X[self.column].to_numpy(dtype=float) / self.scale
        return np.column_stack([1 - p, p])


def test_monitor_alert_rate_z_uses_the_batch_size():
    """Reference: 10,000 rows, alert rate 10%. Batch: 400 rows with 64 alerts (16%). The two-sample z by hand: pooled
    rate (64 + 1,000) / 10,400, standard error sqrt(pooled (1 - pooled) (1/400 + 1/10,000)), z = 0.06 / se = 3.88.
    The batch is 25 times smaller than the reference on purpose: a z that takes its sample size from the reference
    gives 14.0 here. (The two hand-valued checks of the z in test_sprint_observability.py use a window as large as
    the reference, where the two sizes cannot be told apart; that file catches such a bug through a comparison with
    the observability study's own implementation instead.) A reference that records no row count falls back to the
    one-sample form, 0.06 / sqrt(0.1 * 0.9 / 400) = 4.0."""
    scores = np.r_[np.full(64, 0.9), np.full(336, 0.2)]
    ref = {"n": 10_000, "threshold": 0.5, "alert_rate": 0.10, "mean_score": 0.27, "features": {},
           "score_hist": monitor.score_hist(np.r_[np.full(1000, 0.9), np.full(9000, 0.2)])}
    batch = pd.DataFrame({"s": scores})
    out = monitor.check_features({"model": _ColumnModel("s")}, batch, ref)
    assert out["n"] == 400 and math.isclose(out["alert_rate"], 0.16)
    pooled = 1064 / 10_400
    by_hand = 0.06 / math.sqrt(pooled * (1 - pooled) * (1 / 400 + 1 / 10_000))
    assert math.isclose(by_hand, 3.88281, abs_tol=1e-5)
    assert math.isclose(out["alert_rate_z"], by_hand, rel_tol=1e-9)
    assert out["verdict"] == "alert"
    no_count = {k: v for k, v in ref.items() if k != "n"}
    assert math.isclose(monitor.check_features({"model": _ColumnModel("s")}, batch, no_count)["alert_rate_z"], 4.0,
                        rel_tol=1e-9)


def test_monitor_is_quiet_on_a_batch_like_its_reference_and_names_the_feature_that_moved():
    """A monitor that cannot say "ok" detects nothing. The suite's other check of that accepts "ok" or "warn" on
    1,500 workspace rows (test_trust.py::test_monitor_flags_shifted_batch); this one fixes the truth. 20,000
    reference rows and two batches of 5,000 (large enough that PSI noise, about bins / n, is far below the 0.10
    warning level), one from the same distribution and one with a feature moved by one standard deviation while
    the scores stay put. The first must be "ok" with no reasons; the second must alert and name the feature."""
    rng = np.random.default_rng(0)

    def frame(n: int, shift: float = 0.0) -> pd.DataFrame:
        return pd.DataFrame({"s": rng.beta(1, 9, n), "f": rng.normal(shift, 1.0, n)})

    bundle = {"model": _ColumnModel("s"), "threshold": 0.3}
    ref = monitor.build_reference(bundle, frame(20_000))
    assert set(ref["features"]) == {"s", "f"}
    same = monitor.check_features(bundle, frame(5_000), ref)
    assert same["verdict"] == "ok" and same["reasons"] == []
    assert abs(same["alert_rate_z"]) < monitor.Z_ALERT and same["score_psi"] < monitor.PSI_WARN
    moved = monitor.check_features(bundle, frame(5_000, shift=1.0), ref)
    assert moved["verdict"] == "alert" and moved["score_psi"] < monitor.PSI_WARN
    assert [r for r in moved["reasons"] if r.startswith("feature ")] and all("feature f " in r
                                                                             for r in moved["reasons"])


def _facts(features: dict) -> dict:
    return {"transaction": {"step": 10, "type": "TRANSFER", "amount": 5000.0, "oldbalanceOrg": 5000.0,
                            "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "hour_of_day": 10},
            "model_probability": 0.97, "calibrated_probability": 0.95, "decision": "fraud",
            "evidence": [{"feature": f, "value": v, "contribution": 1.0, "direction": "toward fraud"}
                         for f, v in features.items()]}


@pytest.mark.parametrize("claimed, faithful", [
    ("5000.00", True),    # the fact itself
    ("5004.00", True),    # 0.08% off: inside the gate's stated 0.1% tolerance (rounding of a displayed number)
    ("5010.00", False),   # 0.2% off
    ("5400.00", False),   # 8% above: a different amount
    ("4600.00", False),   # 8% below
])
def test_faithfulness_gate_number_tolerance(claimed, faithful):
    """Both sides of the number tolerance, with the only nearby fact at 5,000."""
    note = narrate.CaseNarrative(summary=f"deltaOrig is {claimed} and the origin was emptied.",
                                 key_signals=["deltaOrig"], recommended_action="block", confidence="high")
    violations = narrate.faithfulness_check(note, _facts({"deltaOrig": 5000.0}))
    assert (violations == []) is faithful, violations


# ------------------------------------------------------------------------------------------------ statistical
def test_isotonic_calibration_repairs_class_weight_inflation():
    """Known truth: true probabilities with mean 0.02, labels drawn from them, and a raw score whose odds are 50
    times the true odds (what class weighting does to a booster at a 2% base rate). The calibrator fitted on one
    sample must, on a second, remove nearly all of the raw score's Brier excess over the truth, cut ECE several
    fold and match the base rate. An identity "calibrator" passes none of these."""
    rng = np.random.default_rng(0)

    def sample(n: int):
        p = rng.beta(0.2, 9.8, n)                       # mean 0.02, heavily skewed, like fraud scores
        return p, (rng.random(n) < p).astype(int), 50 * p / (1 + 49 * p)

    _, y_fit, raw_fit = sample(40_000)
    p, y, raw = sample(40_000)
    cal = calibration.fit_calibrator(raw_fit, y_fit).predict(raw)

    def brier(q):
        return float(np.mean((q - y) ** 2))

    excess_raw, excess_cal = brier(raw) - brier(p), brier(cal) - brier(p)
    assert excess_raw > 0.05                            # the inflation is large, so the test has something to see
    assert excess_cal < 0.05 * excess_raw
    ece = calibration.expected_calibration_error
    assert ece(y, cal) < ece(y, raw) / 5
    assert abs(cal.mean() - y.mean()) < 4 * math.sqrt(y.mean() * (1 - y.mean()) / len(y))


@pytest.mark.parametrize("n, alpha", [(10, 0.2), (20, 0.1), (49, 0.05)])
def test_conformal_coverage_matches_finite_sample_theory(n, alpha):
    """With n exchangeable calibration scores per class and continuous scores, split conformal covers a new point of
    that class with probability exactly ceil((n + 1)(1 - alpha)) / (n + 1), over calibration sets and test points.
    Monte Carlo over 6,000 calibration sets (20 test points each), both classes, two-sided: under-coverage breaks
    the guarantee, over-coverage sends traffic to review for nothing. Without the n + 1 correction coverage is one
    rank lower: 8/11 instead of 9/11 at (10, 0.2)."""
    rng = np.random.default_rng(n)
    expected = math.ceil((n + 1) * (1 - alpha)) / (n + 1)
    assert 1 - alpha <= expected < 1
    y_cal = np.r_[np.zeros(n, int), np.ones(n, int)]
    hits = {"legit": [], "fraud": []}
    for _ in range(6000):
        q = conformal.fit_quantiles(rng.random(2 * n), y_cal, alpha)
        in_legit, in_fraud = conformal.prediction_sets(rng.random(20), q)
        hits["legit"].append(in_legit.mean())
        hits["fraud"].append(in_fraud.mean())
    for name, per_set in hits.items():
        mean, se = float(np.mean(per_set)), float(np.std(per_set) / math.sqrt(len(per_set)))
        assert abs(mean - expected) < 4 * se, (name, mean, expected, se)
        assert abs(mean - expected) < 0.01  # at most half the distance to the uncorrected rank (0.02 at n = 49)


# ------------------------------------------------------------------------------------------------ deployed decision
class _Halve:
    """A stand-in calibrator: the calibrated probability is half the raw score, so the two are never confused."""

    @staticmethod
    def predict(p):
        return np.asarray(p, dtype=float) / 2


class _StepIsNovelty:
    """A stand-in novelty detector: the out-of-distribution score of a row is its step (column 1)."""

    @staticmethod
    def score_samples(values):
        return -values[:, 1]


def _raw_rows(amounts: list[float], steps: list[int]) -> pd.DataFrame:
    n = len(amounts)
    return pd.DataFrame({"step": steps, "type": ["TRANSFER"] * n, "amount": amounts,
                         "nameOrig": [f"C{i}" for i in range(n)], "oldbalanceOrg": amounts, "newbalanceOrig": [0.0] * n,
                         "nameDest": [f"D{i}" for i in range(n)], "oldbalanceDest": [0.0] * n,
                         "newbalanceDest": amounts})


def _stub_bundle() -> dict:
    # raw score = amount / 1024, calibrated = raw / 2; every value below is a power-of-two fraction, so exact
    return {"name": "stub", "model": _ColumnModel("amount", scale=1024.0), "columns": ["amount", "step"],
            "threshold": 0.5, "calibrator": _Halve(), "cost_threshold": 0.1875, "review_band": [0.125, 0.25]}


def test_deployed_decision_is_the_calibrated_three_way_rule():
    """predict.score with stand-ins that fix every score: the band [lo, hi) and the cost threshold apply to the
    calibrated probability (not the raw score), lo is inclusive, hi is exclusive, and `is_fraud_pred` is the raw
    score against the bundle's raw threshold."""
    amounts = [64.0, 128.0, 256.0, 384.0, 448.0, 512.0, 896.0]
    out = predict.score(_raw_rows(amounts, [1] * 7), _stub_bundle())
    assert out["fraud_probability"].tolist() == [a / 1024 for a in amounts]
    assert out["calibrated_probability"].tolist() == [a / 2048 for a in amounts]
    #  calibrated:               0.03125  0.0625   0.125     0.1875    0.21875   0.25     0.4375
    assert out["decision"].tolist() == ["legit", "legit", "review", "review", "review", "fraud", "fraud"]
    assert out["is_fraud_pred"].tolist() == [0, 0, 0, 0, 0, 1, 1]  # raw 0.5 and 0.875 reach the raw threshold


def test_out_of_distribution_rows_are_always_reviewed():
    """A row the novelty detector flags goes to review whether the rule would have allowed or blocked it; rows it
    does not flag keep their decision."""
    bundle = _stub_bundle()
    unbounded = (float("-inf"), float("inf"))
    bundle["ood"] = {"detector": _StepIsNovelty(), "cutoff": 500.0, "bounds": {"amount": unbounded, "step": unbounded}}
    out = predict.score(_raw_rows([64.0, 896.0, 64.0, 896.0], [1, 1, 600, 600]), bundle)
    assert out["is_ood"].tolist() == [False, False, True, True]
    assert out["decision"].tolist() == ["legit", "fraud", "review", "review"]


@PROPERTY
@given(scores=st.lists(st.tuples(st.booleans(), st.integers(0, 100)), min_size=20, max_size=120),
       budget=st.sampled_from([0.0, 0.01, 0.05, 0.2, 0.5, 1.0]))
def test_chosen_review_band_respects_the_budget(scores, budget):
    """The band the chooser returns is checked against the table directly: within the review budget whenever some
    band is, at the lowest automatic cost among those; otherwise the band that reviews least."""
    y = np.array([int(label) for label, _ in scores])
    p = np.array([s / 100 for _, s in scores])
    table = calibration.selective_table(y, p, calibration.cost_threshold())
    chosen = calibration.choose_band(table, budget)
    feasible = table[table["review_rate"] <= budget]
    if len(feasible):
        assert chosen["review_rate"] <= budget
        assert chosen["auto_cost"] == feasible["auto_cost"].min()
    else:
        assert chosen["review_rate"] == table["review_rate"].min()


def test_ensemble_abstention_uses_the_ensembles_own_threshold(trained_workspace, tmp_path, monkeypatch):
    """AUD-30 (fixed without a test): the ensemble's abstention curve must be scored at the threshold tuned for the
    ensemble mean on validation, not at the single model's. The single model's threshold is set to a sentinel no
    tuning could return, and the threshold the curve receives is recomputed from the saved members."""
    ws = _private_workspace(trained_workspace[0], tmp_path / "ws", monkeypatch)
    best = json.loads((ws / "models_dir" / "metrics_val.json").read_text())["best"]
    sentinel = 0.123456789
    joblib.dump({**joblib.load(ws / "models_dir" / f"{best}.joblib"), "threshold": sentinel},
                ws / "models_dir" / "best.joblib")
    received = []
    real = uncertainty.abstain_by_std

    def spy(mean, std, y, threshold, *args, **kwargs):
        received.append(threshold)
        return real(mean, std, y, threshold, *args, **kwargs)

    monkeypatch.setattr(uncertainty, "abstain_by_std", spy)
    _run(monkeypatch, uncertainty.main, "uncertainty", "-k", "2")
    ens = joblib.load(ws / "models_dir" / "ensemble.joblib")
    X_val, y_val = train.load_split("val")
    mean_val = uncertainty.predict(ens["members"], X_val.reindex(columns=ens["columns"], fill_value=0))[0]
    own, _ = evaluate.tune_threshold(y_val.to_numpy(), mean_val)
    assert received == [own]
    assert own != sentinel


# ------------------------------------------------------------------------------------------------ integration
def test_cli_and_api_give_the_same_decisions(trained_workspace, tmp_path, monkeypatch):
    """The batch API and the CSV scorer are two ways into the same decision; on one batch they must agree row for
    row on the raw score, the calibrated probability and the three-way decision."""
    _private_workspace(trained_workspace[0], tmp_path / "ws", monkeypatch)
    _run(monkeypatch, evaluate.main, "evaluate")
    _run(monkeypatch, calibration.main, "calibrate")
    raw = pd.read_csv(trained_workspace[1])
    frauds, legit = raw[raw.isFraud == 1].head(15), raw[raw.isFraud == 0].head(45)
    rows = pd.concat([frauds, legit]).sort_values("step").drop(columns=["isFraud", "isFlaggedFraud"])
    rows.to_csv(tmp_path / "in.csv", index=False)
    _run(monkeypatch, predict.main, "predict", str(tmp_path / "in.csv"), str(tmp_path / "out.csv"))
    cli = pd.read_csv(tmp_path / "out.csv")

    for var in ("FRAUD_API_KEY", "FRAUD_REQUIRE_API_KEY", "FRAUD_MODEL_SHA256", "FRAUD_ENSEMBLE_SHA256"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FRAUD_LOG_REQUESTS", "0")
    caches = (api.get_bundle, api.get_ensemble, api.get_fingerprint)
    for cache in caches:
        cache.cache_clear()
    try:
        res = TestClient(api.app).post("/predict/batch", json=rows.to_dict(orient="records"))
    finally:
        for cache in caches:  # the API must not keep serving this test's private bundle to later tests
            cache.cache_clear()
    assert res.status_code == 200, res.text
    served = pd.DataFrame(res.json())
    assert len(served) == len(cli) == 60
    assert cli["decision"].nunique() >= 2  # the batch exercises more than one outcome
    assert served["decision"].tolist() == cli["decision"].tolist()
    assert np.allclose(served["fraud_probability"], cli["fraud_probability"], rtol=0, atol=1e-12)
    assert np.allclose(served["calibrated_probability"], cli["calibrated_probability"], rtol=0, atol=1e-12)


# ------------------------------------------------------------------------------------------------ open issues
# TST-14 was a strict pin here: thresholds.evaluate crashed when a policy had no false positive on the scored rows
# (fairness.audit then returns a summary with no columns, and `summary.segment` raised AttributeError at
# thresholds.py:95). a09's correction pass found the same crash (its FAIR-16) and made the change this audit proposed
# (thresholds.py:94-96, merged into worktree-sprint at 8afcea0), so the pin passed and failed the suite under strict
# mode. Only its marker was removed: the test is kept as a regression test.
def test_threshold_policy_report_survives_a_policy_with_no_false_positives():
    test = synth.generate(rows=1500, fraud_rate=0.02, seed=3)
    policies = {"global": {"__all__": 0.5}, "capped_fpr": {}, "per_segment_cost": {}}
    try:
        res = thresholds.evaluate(test, np.zeros(len(test)), "type", policies)
    except AttributeError as err:
        raise AssertionError(f"thresholds.evaluate crashed: {err}") from err
    assert res["fp"].tolist() == [0, 0, 0] and res["disparity_ratio"].isna().all()


@open_issue("TST-07 (AUD-32 seen from the suite): in the tests' workspace the label-free monitor alerts on every day "
            "before the replayed shift (about 30 rows a day against PSI thresholds meant for large samples), so "
            "'the monitor alerts on the day the shift starts', which test_replay_detects_population_shift asserts, "
            "says nothing about detection there")
def test_replay_monitor_is_not_already_alerting_before_the_shift(trained_workspace, tmp_path, monkeypatch):
    from fraud_detection import replay

    ws = _private_workspace(trained_workspace[0], tmp_path / "ws", monkeypatch)
    _run(monkeypatch, evaluate.main, "evaluate")
    bundle = joblib.load(ws / "models_dir" / "best.joblib")
    X_val, _ = train.load_split("val")
    ref = monitor.build_reference(bundle, X_val.reindex(columns=bundle["columns"], fill_value=0).astype(float))
    test = pd.read_parquet(ws / "processed_dir" / "test.parquet").reset_index(drop=True)
    days = sorted((test["step"] // 24).unique())
    shift_day = int(days[len(days) // 2])  # replay.main's default
    df = replay.replay(bundle, test, ref, "population", shift_day)
    before = df[~df.shifted]
    assert len(before) >= 10 and (df[df.shifted].verdict == "alert").all()  # the shift itself is seen
    assert (before.verdict != "alert").mean() >= 0.5, f"{int((before.verdict == 'alert').sum())} of {len(before)}"


@open_issue("TST-05: tests/test_trust.py::test_runlog_records_training reads the LAST line of the run log and expects "
            "a training run, but test_release_gate_compares_and_promotes (later in that file) appends a promotion "
            "record to the same log (release.py:186). In file order the first runs before the second; in any order "
            "that puts it after, it fails with KeyError 'best' (seen in three of the four shuffled runs: within_1, "
            "within_2 and all_1 in experiments/results/a12-testing/isolation.json)")
def test_runlog_test_does_not_depend_on_running_before_the_release_test(trained_workspace, tmp_path, monkeypatch):
    import importlib.util

    from fraud_detection import runlog

    # the defect is in that test, so this pin calls the test itself (loaded by path: tests/ is not a package)
    spec = importlib.util.spec_from_file_location("_their_test_trust", Path(__file__).with_name("test_trust.py"))
    theirs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(theirs)
    # a private run log holding only the training runs of the session workspace, whatever ran before this test
    lines = (trained_workspace[0] / "runs" / "runs.jsonl").read_text().splitlines()
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "runs.jsonl").write_text("".join(ln + "\n" for ln in lines if "best" in json.loads(ln)))
    monkeypatch.setattr(config, "ROOT", tmp_path)
    theirs.test_runlog_records_training(trained_workspace)  # holds on the log as training left it
    runlog.record(kind="promotion", challenger="a.joblib", champion="best.joblib", verdict="promote",
                  pr_auc=0.9, recall=0.9, attack_recall=0.9)  # the record release.main writes on a promotion
    try:
        theirs.test_runlog_records_training(trained_workspace)
    except KeyError as err:
        raise AssertionError(f"after a promotion record the test fails with KeyError {err}") from err
