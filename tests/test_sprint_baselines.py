"""Sprint A18 (baseline comparison, docs/baseline_comparison.md): tests for `fraud_detection.baselines` and
regression tests for the experiments.py class-weighting bug it fixed. Synthetic data only."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detection import baselines, config, evaluate, experiments, synth
from fraud_detection.data import split
from fraud_detection.features import engineer, to_matrix
from fraud_detection.sequence import add_account_history

# models/tuned_params.json as shipped (the session fixture moves config.MODELS_DIR, so tests do not read the file)
TUNED = {"l2_regularization": 0.1, "learning_rate": 0.05, "max_iter": 1000, "max_leaf_nodes": 15,
         "min_samples_leaf": 10}


@pytest.fixture(scope="module")
def tiny():
    raw = add_account_history(synth.generate(6_000, 0.03, seed=11).drop(columns=config.LEAKAGE_COLS))
    parts = [p.reset_index(drop=True) for p in split(raw, seed=11)]
    X_tr, y_tr = to_matrix(engineer(parts[0]))
    cols = list(X_tr.columns)
    mats = [(X_tr.astype(float), y_tr.to_numpy().astype(int))]
    for df in parts[1:]:
        X, y = to_matrix(engineer(df))
        mats.append((X.reindex(columns=cols, fill_value=0).astype(float), y.to_numpy().astype(int)))
    return parts, mats, cols


def _frame(**cols) -> pd.DataFrame:
    base = {"amount": 0.0, "oldbalanceOrg": 0.0, "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0,
            "errorBalanceOrig": 0.0, "errorBalanceDest": 0.0, "destIsMerchant": 0.0}
    n = max(len(v) for v in cols.values())
    return pd.DataFrame({k: np.asarray(cols.get(k, [v] * n), dtype=float) for k, v in {**base, **cols}.items()})


# ------------------------------------------------------------------------------------------------ operating points
def test_cost_threshold_agrees_with_tune_threshold_when_flagging_pays():
    rng = np.random.default_rng(0)
    y = (rng.random(20_000) < 0.01).astype(int)
    s = rng.normal(size=y.size) + 3.0 * y
    thr, cost = baselines.cost_threshold(y, s)
    ref_thr, ref_cost = evaluate.tune_threshold(y, s)
    assert thr == pytest.approx(ref_thr) and cost == pytest.approx(ref_cost)


def test_cost_threshold_can_choose_to_flag_nothing():
    """A constant score has one threshold, which flags every row; flagging nothing is cheaper."""
    y = np.r_[np.ones(10), np.zeros(5_000)].astype(int)
    s = np.zeros(y.size)
    assert baselines.cost_threshold(y, s) == (float("inf"), 10 * config.COST_FALSE_NEGATIVE)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a18-baselines: evaluate.tune_threshold only considers the distinct scores as "
                          "thresholds, never 'flag nothing', so a constant score flags every row (cost 5,000 here "
                          "instead of 100); no shipped model is affected (each beats flagging nothing)")
def test_tune_threshold_can_choose_to_flag_nothing():
    y = np.r_[np.ones(10), np.zeros(5_000)].astype(int)
    _, cost = evaluate.tune_threshold(y, np.zeros(y.size))
    assert cost <= 10 * config.COST_FALSE_NEGATIVE


def test_fpr_threshold_is_tie_aware():
    y = np.r_[np.ones(50), np.zeros(10_000)].astype(int)
    rule = np.r_[np.ones(50), np.ones(200), np.zeros(9_800)]  # flags 2% of legit rows, all tied at 1.0
    assert baselines.fpr_threshold(y, rule, 0.001) == float("inf")  # flagging the tie block would overshoot
    assert baselines.fpr_threshold(y, rule, 0.05) == 1.0
    rng = np.random.default_rng(1)
    s = rng.random(y.size)
    for target in (0.001, 0.01):
        t = baselines.fpr_threshold(y, s, target)
        fpr = ((s >= t) & (y == 0)).sum() / (y == 0).sum()
        lower = np.max(s[s < t])  # the next distinct score below: one more legit row would exceed the target
        assert fpr <= target and ((s >= lower) & (y == 0)).sum() / (y == 0).sum() > target


def test_operating_points_use_validation_thresholds_only():
    rng = np.random.default_rng(2)
    y_val = (rng.random(5_000) < 0.02).astype(int)
    s_val = rng.normal(size=y_val.size) + 2 * y_val
    y_te = (rng.random(5_000) < 0.02).astype(int)
    s_te = rng.normal(size=y_te.size) + 2 * y_te
    ops = baselines.operating_points(y_val, s_val, y_te, s_te)
    assert ops["thresholds"]["cost"] == pytest.approx(baselines.cost_threshold(y_val, s_val)[0])
    assert ops["thresholds"]["fpr0.01"] == baselines.fpr_threshold(y_val, s_val, 0.01)
    assert ops["cost"] == baselines.point(y_te, s_te, ops["thresholds"]["cost"])


# ------------------------------------------------------------------------------------------------ paired bootstrap
def test_paired_bootstrap_is_paired_and_matches_sklearn():
    rng = np.random.default_rng(3)
    y = (rng.random(4_000) < 0.03).astype(int)
    scores = {"hgb_tuned": rng.normal(size=y.size) + 2 * y, "other": rng.normal(size=y.size) + 1 * y,
              "copy": None, "flat": np.zeros(y.size)}
    scores["copy"] = scores["hgb_tuned"].copy()
    thresholds = {m: {"cost": 1.0, "fpr0.01": 2.0} for m in scores}
    out = baselines.paired_bootstrap(y, scores, thresholds, n_boot=60, seed=7, chunk=25)
    for m in scores:
        assert out["observed"][m]["pr_auc"] == pytest.approx(average_precision_score(y, scores[m]))
    for k in out["metrics"]:
        assert np.all(out["delta"]["hgb_tuned"][k]["draws"] == 0)
        assert np.all(out["delta"]["copy"][k]["draws"] == 0)  # same scores, same rows: no difference at all
    # the first draw is the first row resample of the generator: rebuild it and check against sklearn's weighted AP
    w = np.bincount(np.random.default_rng(7).integers(0, y.size, y.size), minlength=y.size)
    expected = (average_precision_score(y, scores["other"], sample_weight=w)
                - average_precision_score(y, scores["hgb_tuned"], sample_weight=w))
    assert out["delta"]["other"]["pr_auc"]["draws"][0] == pytest.approx(expected)
    flag_o, flag_r = scores["other"] >= 1.0, scores["hgb_tuned"] >= 1.0
    cost = lambda f: 10 * (w * y * ~f).sum() + (w * (1 - y) * f).sum()  # noqa: E731
    assert out["delta"]["other"]["cost_cost"]["draws"][0] == pytest.approx(cost(flag_o) - cost(flag_r))


def test_pooled_draws_and_t_interval():
    a, b = np.full(100, 1.0), np.full(100, 3.0)
    pooled = baselines.pooled_draws([a, b])
    assert pooled["mean"] == 2.0 and pooled["ci95"] == [2.0, 2.0] and pooled["replicates"] == 2
    t = baselines.t_interval([1.0, 2.0, 3.0])
    assert t["mean"] == 2.0 and t["ci95"][0] < 2.0 < t["ci95"][1] and t["n"] == 3


# ------------------------------------------------------------------------------------------------ rules
def test_predicates_on_hand_made_rows():
    X = _frame(type_TRANSFER=[1, 0, 0, 1], amount=[100.0, 50.0, 10.0, 0.0], oldbalanceOrg=[100.0, 80.0, 0.0, 5.0],
               newbalanceOrig=[0.0, 30.0, 0.0, 5.0], oldbalanceDest=[7.0, 0.0, 3.0, 2.0],
               newbalanceDest=[7.0, 50.0, 13.0, 2.0], errorBalanceOrig=[0.0, 0.0, 10.0, 0.0])
    P = baselines.PREDICATES
    assert P["out_type"](X).tolist() == [True, False, False, True]  # no type_CASH_OUT column: treated as absent
    assert P["drained"](X).tolist() == [True, False, False, False]
    assert P["half_or_more"](X).tolist() == [True, True, False, False]
    assert P["dest_unchanged"](X).tolist() == [True, False, False, False]  # a zero amount does not count
    assert P["origin_error"](X).tolist() == [False, False, True, False]
    assert (P["origin_error"](X) != P["origin_consistent"](X)).all()


def test_rule_count_levels_and_gate():
    X = _frame(type_CASH_OUT=[1, 1, 1, 0], amount=[100.0, 100.0, 40.0, 100.0],
               oldbalanceOrg=[100.0, 500.0, 100.0, 100.0], oldbalanceDest=[1.0, 1.0, 1.0, 1.0],
               newbalanceDest=[1.0, 101.0, 1.0, 1.0])
    m = baselines.RuleCount(rules=("drained", "dest_unchanged"), gate=("out_type",)).fit(X, None)
    assert m.predict_proba(X)[:, 1].tolist() == [1.0, 0.0, 0.5, 0.0]  # the last row fails the gate


def test_cost_aware_rule_finds_the_planted_conjunction_or_flags_nothing():
    rng = np.random.default_rng(4)
    n = 20_000
    X = _frame(type_TRANSFER=(rng.random(n) < 0.3).astype(float), amount=rng.lognormal(7, 2, n),
               oldbalanceOrg=rng.lognormal(8, 1, n), destIsMerchant=(rng.random(n) < 0.4).astype(float))
    X["oldbalanceDest"] = rng.lognormal(6, 1, n)
    X["newbalanceDest"] = np.where(rng.random(n) < 0.5, X["oldbalanceDest"], X["oldbalanceDest"] + X["amount"])
    P = baselines.PREDICATES
    y = (P["out_type"](X) & P["dest_unchanged"](X) & P["amount_ge_10k"](X)).astype(int)
    rule = baselines.CostAwareRule().fit(X, y)
    assert rule.train_cost_ == 0.0 and set(rule.rule_) == {"out_type", "dest_unchanged", "amount_ge_10k"}
    assert (rule.predict_proba(X)[:, 1] == y).all()
    noise = (rng.random(n) < 0.002).astype(int)  # labels unrelated to any red flag: no rule beats flagging nothing
    flat = baselines.CostAwareRule().fit(X, noise)
    assert flat.rule_ == () and (flat.predict_proba(X)[:, 1] == 0).all()


def test_e21_rule_matches_the_earlier_audit_definition(tiny):
    parts, (_, (X_va, _), _), _ = tiny
    va = parts[1]
    out = va.type.astype(str).isin(["TRANSFER", "CASH_OUT"])
    expected = (out & (va.oldbalanceOrg > 0) & (va.amount >= 0.5 * va.oldbalanceOrg)
                & ((va.newbalanceDest == va.oldbalanceDest) | (va.newbalanceOrig == 0))).to_numpy()
    assert (baselines.e21_rule(X_va) == expected).all()


def test_posthoc_rules_match_the_data_realism_audit_definitions(tiny):
    """R_dest (DR-01) and H1 as docs/data_realism_audit.md writes them on the raw columns."""
    parts, (_, (X_va, _), _), _ = tiny
    va = parts[1]
    r_dest = ((va.oldbalanceDest > 0) & (va.newbalanceDest == va.oldbalanceDest)).to_numpy()
    h1 = (va.type.astype(str).isin(["TRANSFER", "CASH_OUT"]) & (va.oldbalanceOrg > 0)
          & (va.amount >= 0.5 * va.oldbalanceOrg) & (va.newbalanceOrig + va.amount - va.oldbalanceOrg).abs().le(0.005)
          & (va.newbalanceDest == va.oldbalanceDest) & (va.amount > 0)).to_numpy()
    assert r_dest.any() and h1.any()
    assert (baselines.POSTHOC_PREDICATES["dest_funded_unchanged"](X_va) == r_dest).all()
    assert (baselines.POSTHOC_PREDICATES["h1"](X_va) == h1).all()
    s = baselines.build("heuristic_identity").fit(X_va, None).predict_proba(X_va)[:, 1]
    out = va.type.astype(str).isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    assert np.array_equal(s, out * (h1.astype(float) + r_dest) / 2)
    assert "rule_dest_identity" not in baselines.REGISTRY  # post hoc: the registered study is unchanged


# ------------------------------------------------------------------------------------------------ estimators
def test_signed_log1p_is_monotone_and_keeps_linear_columns():
    X = pd.DataFrame({"amount": [-1e6, -1.0, 0.0, 1.0, 1e6], "step": [1.0, 2.0, 3.0, 4.0, 5.0]})
    A = baselines.SignedLog1p().fit(X).transform(X)
    assert np.all(np.diff(A[:, 0]) > 0) and A[2, 0] == 0.0 and A[0, 0] == -A[4, 0]
    assert A[:, 1].tolist() == X["step"].tolist()


def test_drop_columns_removes_exactly_the_named_columns(tiny):
    _, ((X_tr, y_tr), (X_va, _), _), cols = tiny
    from sklearn.tree import DecisionTreeClassifier

    m = baselines.DropColumns(DecisionTreeClassifier(max_depth=2), baselines.ABSOLUTE_TIME_FEATURES).fit(X_tr, y_tr)
    assert m.dropped_ == ["step", "dayOfMonth"]
    assert list(m.estimator_.feature_names_in_) == [c for c in cols if c not in ("step", "dayOfMonth")]
    assert m.predict_proba(X_va).shape == (len(X_va), 2)
    assert clone(m).drop == baselines.ABSOLUTE_TIME_FEATURES


def test_every_registered_baseline_fits_and_scores(tiny):
    _, ((X_tr, y_tr), (X_va, _), _), _ = tiny
    for name in baselines.REGISTRY:
        ok, why = baselines.available(name)
        if not ok:
            assert name == "xgboost" and why  # the only optional baseline, with its reason recorded
            continue
        est = baselines.build(name, seed=0, tuned=TUNED)
        params = est.get_params()
        for key in ("n_estimators", "estimator__n_estimators"):
            if key in params:
                est.set_params(**{key: 10})  # keep the test fast; the configuration is otherwise the registered one
        for key in ("max_iter", "estimator__max_iter"):  # boosting rounds of the HistGradientBoosting variants
            if key in params:
                est.set_params(**{key: 40})
        p = est.fit(X_tr, y_tr).predict_proba(X_va)
        assert p.shape == (len(X_va), 2) and np.all((p >= 0) & (p <= 1)), name
    with pytest.raises(ValueError, match="tuned"):
        baselines.build("hgb_tuned", seed=0, tuned=None)
    assert baselines.build("hgb_tuned", seed=0, tuned=TUNED).get_params()["max_leaf_nodes"] == 15
    assert baselines.build("hgb_default", seed=0, tuned=TUNED).get_params()["max_leaf_nodes"] == 63


def test_attacked_frames_reproduce_recall_under_attack(tiny):
    from fraud_detection import adversarial

    parts, ((X_tr, y_tr), (X_va, y_va), _), cols = tiny
    est = baselines.build("rule_scorecard").fit(X_tr, y_tr)
    bundle = {"name": "rule_scorecard", "model": est, "columns": cols}
    thr = baselines.cost_threshold(y_va, est.predict_proba(X_va)[:, 1])[0]
    frauds = parts[2][parts[2][config.TARGET] == 1].reset_index(drop=True)
    expected = adversarial.recall_under_attack(bundle, frauds, thr, seed=5)
    got = baselines.caught(bundle, baselines.attacked_frames(frauds, seed=5), thr)
    assert set(got) == set(expected)
    for k, v in expected.items():
        assert got[k].mean() == pytest.approx(v["recall"]) and len(got[k]) == v["n"], k


# ------------------------------------------------------------------------------------------------ experiments.py fix
def _lr_pipeline():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", C=0.5, max_iter=2000))


def test_weighting_none_switches_off_class_weight_inside_a_pipeline():
    """train.py's logistic regression is a Pipeline; `"class_weight" in pipeline.get_params()` is False, so the
    'none' row of the weighting study silently kept balanced weights."""
    m = experiments._configured(_lr_pipeline(), "none")
    assert m.get_params()["logisticregression__class_weight"] is None
    assert experiments._configured(_lr_pipeline(), "balanced").get_params()[
        "logisticregression__class_weight"] == "balanced"


def test_cost_weighting_reaches_the_final_step_of_a_pipeline(tiny):
    """Pipeline.fit rejects an unprefixed sample_weight (ValueError), so the 'cost' row crashed for a pipeline."""
    _, ((X_tr, y_tr), _, _), _ = tiny
    fitted = experiments._fit(experiments._configured(_lr_pipeline(), "cost"), X_tr, y_tr, "cost")
    w = np.where(y_tr == 1, config.COST_FALSE_NEGATIVE, config.COST_FALSE_POSITIVE)
    manual = make_pipeline(StandardScaler(), LogisticRegression(class_weight=None, C=0.5, max_iter=2000))
    manual.fit(X_tr, y_tr, logisticregression__sample_weight=w)
    assert np.allclose(fitted[-1].coef_, manual[-1].coef_)


def test_weighting_study_refuses_a_model_it_cannot_reweight():
    """Before the fix such a model was reported under 'none' and 'balanced' with the same (its own) weighting."""
    from sklearn.naive_bayes import GaussianNB

    with pytest.raises(ValueError, match="class_weight"):
        experiments._configured(make_pipeline(StandardScaler(), GaussianNB()), "none")


def test_learning_curve_still_runs_for_a_model_without_class_weight(tiny):
    """Only the weighting study refuses such a model. The learning curve compares training sizes, not weightings,
    and kept the model's own weighting before the Pipeline fix; the first version of the fix (5ebeed9) made it raise
    too, which stopped a learning curve that had been valid (independent verification of A18-08)."""
    from sklearn.naive_bayes import GaussianNB

    _, ((X_tr, y_tr), (X_val, y_val), (X_te, y_te)), _ = tiny
    bundle = {"model": make_pipeline(StandardScaler(), GaussianNB())}
    lc = experiments.learning_curve(bundle, X_tr, pd.Series(y_tr, index=X_tr.index), X_val, y_val, X_te, y_te,
                                    fractions=(0.5, 1.0))
    assert list(lc.fraction) == [0.5, 1.0]
    assert lc.n_train.iloc[1] == len(X_tr) and lc.test_pr_auc.between(0, 1).all()
    with pytest.raises(ValueError, match="class_weight"):  # the weighting study still refuses it
        experiments.weighting_study(bundle, X_tr, y_tr, X_val, y_val, X_te, y_te)
