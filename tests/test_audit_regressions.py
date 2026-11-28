"""Regression tests for the bugs found in the independent audit (docs/independent_audit.md), and strict
expected-failure tests for the methodological issues the audit found but did not fix.

A passing test here means a fixed bug stays fixed. An `xfail(strict=True)` test documents an open issue: it fails
today by construction, and the day someone resolves the issue it starts passing, strict mode turns that into a
failure, and the marker has to be removed together with the matching entry in docs/audit_findings.json.
"""

import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection import calibration, config, conformal, narrate


def open_issue(reason: str):
    """A strict expected failure that only an assertion may satisfy, so a refactor crash is not mistaken for the
    documented issue."""
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason)


def _best():
    return joblib.load(config.MODELS_DIR / "best.joblib")


# ------------------------------------------------------------------------------------------------ fixed bugs
def test_aud01_review_band_is_chosen_on_validation(trained_workspace, monkeypatch):
    """AUD-01: the band used to be chosen with test labels."""
    from fraud_detection.train import load_split

    monkeypatch.setattr(calibration, "CALIBRATION_PATH", trained_workspace[0] / "calibration.md")
    monkeypatch.setattr(sys, "argv", ["calibrate"])
    calibration.main()
    b = _best()
    X_val, y_val = load_split("val")
    p_val = b["calibrator"].predict(b["model"].predict_proba(X_val.reindex(columns=b["columns"], fill_value=0))[:, 1])
    expected = calibration.choose_band(calibration.selective_table(y_val.to_numpy(), p_val, b["cost_threshold"]), 0.005)
    assert b["review_band"] == [float(expected.lo), float(expected.hi)]


def test_aud02_conformal_scores_do_not_use_the_validation_fitted_calibrator(trained_workspace):
    """AUD-02: conformal quantiles and the isotonic calibrator were both fitted on validation."""
    b = _best()
    X = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").head(50)
    from fraud_detection.features import matrix

    Xm = matrix(b, X)
    assert np.array_equal(conformal._probs(b, Xm), b["model"].predict_proba(Xm)[:, 1])


def test_aud03_conformal_quantile_with_too_few_points_always_includes_the_class():
    """AUD-03: with n calibration frauds and alpha < 1/(n+1) the quantile was clamped to the largest score."""
    y = np.r_[np.zeros(500), np.ones(10)]
    p = np.r_[np.linspace(0, 0.3, 500), np.linspace(0.2, 0.9, 10)]
    q = conformal.fit_quantiles(p, y, alpha=0.01)  # ceil(11 * 0.99) = 11 > 10
    assert q["q_fraud"] == 1.0
    _, in_fraud = conformal.prediction_sets(np.array([0.0, 0.001]), q)
    assert in_fraud.all()  # a class with too few calibration points is never excluded


def test_aud03_conformal_alpha_is_chosen_on_validation(trained_workspace, monkeypatch):
    from fraud_detection.train import load_split

    monkeypatch.setattr(conformal, "CONFORMAL_PATH", trained_workspace[0] / "conformal.md")
    monkeypatch.setattr(sys, "argv", ["conformal"])
    conformal.main()
    b = _best()
    X_val, y_val = load_split("val")
    p_val = b["model"].predict_proba(X_val.reindex(columns=b["columns"], fill_value=0))[:, 1]
    y = y_val.to_numpy()
    val_rows = [conformal.evaluate(p_val, y, conformal.fit_quantiles(p_val, y, a)) for a in conformal.ALPHAS]
    within = [r for r in val_rows if r["review_rate"] <= 0.005] or [min(val_rows, key=lambda r: r["review_rate"])]
    assert b["conformal"]["alpha"] == min(within, key=lambda r: r["auto_cost"])["alpha"]


def test_aud04_ood_envelope_does_not_flag_traffic_after_the_training_window(trained_workspace, monkeypatch):
    """AUD-04: `step` and `dayOfMonth` were in the range envelope, so every later transaction was out of range."""
    from fraud_detection import ood
    from fraud_detection.drift import EXPECTED_SHIFT
    from fraud_detection.features import matrix

    monkeypatch.setattr(ood, "OOD_PATH", trained_workspace[0] / "ood.md")
    monkeypatch.setattr(sys, "argv", ["ood", "--trees", "50"])
    ood.main()
    b = _best()
    for c in EXPECTED_SHIFT:
        if c in b["ood"]["bounds"]:
            assert b["ood"]["bounds"][c] == (float("-inf"), float("inf"))
    rows = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").head(300)
    later = rows.copy(); later["step"] = later["step"] + 744  # one month after the training window
    v0 = ood.range_violations(b["ood"]["bounds"], matrix(b, rows)).any(axis=1).mean()
    v1 = ood.range_violations(b["ood"]["bounds"], matrix(b, later)).any(axis=1).mean()
    assert v1 <= v0 + 1e-9


def _facts_with(features: dict) -> dict:
    return {"transaction": {"step": 10, "type": "TRANSFER", "amount": 5000.0, "oldbalanceOrg": 5000.0,
                            "newbalanceOrig": 0.0, "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "hour_of_day": 10},
            "model_probability": 0.97, "calibrated_probability": 0.95, "decision": "fraud",
            "evidence": [{"feature": f, "value": v, "contribution": 1.0, "direction": "toward fraud"}
                         for f, v in features.items()]}


def test_aud05_gate_does_not_read_digits_inside_feature_names():
    facts = _facts_with({"dest_prior_txns_24h": 3.0, "deltaOrig": 5000.0})
    note = narrate.CaseNarrative(summary="dest_prior_txns_24h is 3.00 and the origin was emptied.",
                                 key_signals=["dest_prior_txns_24h"], recommended_action="block", confidence="high")
    assert narrate.faithfulness_check(note, facts) == []
    # the project's own template must pass its own gate
    assert narrate.faithfulness_check(narrate.template_narrative(facts), facts) == []


def test_aud05_gate_allows_history_words_only_when_history_is_in_the_evidence():
    note = narrate.CaseNarrative(summary="The destination had 3.00 prior transfers in the last day.",
                                 key_signals=["dest_prior_txns_24h"], recommended_action="block", confidence="high")
    assert narrate.faithfulness_check(note, _facts_with({"dest_prior_txns_24h": 3.0})) == []
    no_history = _facts_with({"deltaOrig": 5000.0})
    invented = note.model_copy(update={"key_signals": ["deltaOrig"]})
    assert any("prior" in v for v in narrate.faithfulness_check(invented, no_history))
    # invented context is still rejected even when history evidence exists
    bad = narrate.CaseNarrative(summary="The customer has prior chargebacks and logged in from a new device.",
                                key_signals=["dest_prior_txns_24h"], recommended_action="block", confidence="high")
    v = narrate.faithfulness_check(bad, _facts_with({"dest_prior_txns_24h": 3.0}))
    assert any("chargeback" in x for x in v) and any("device" in x for x in v)


# ------------------------------------------------------------------------------------------------ open issues
@open_issue(reason="AUD-07 open: the model uses the absolute time index `step` and `dayOfMonth`")
def test_aud07_model_does_not_use_absolute_time(trained_workspace):
    cols = set(_best()["columns"])
    assert not {"step", "dayOfMonth"} & cols


@open_issue(reason="AUD-08 open: random split lets mule destinations appear in train and test")
def test_aud08_test_frauds_go_to_destinations_unseen_in_training(trained_workspace):
    tr = pd.read_parquet(config.PROCESSED_DIR / "train.parquet")
    te = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    seen = set(tr.loc[tr[config.TARGET] == 1, "nameDest"])
    assert not te.loc[te[config.TARGET] == 1, "nameDest"].isin(seen).any()


@open_issue(reason="AUD-10 open: ECE cannot tell a useless constant predictor from a good one")
def test_aud10_ece_penalises_a_constant_base_rate_predictor():
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.002).astype(int)
    good = np.where(y == 1, rng.uniform(0.6, 1.0, len(y)), rng.uniform(0.0, 0.01, len(y)))
    constant = np.full(len(y), y.mean())
    assert calibration.expected_calibration_error(y, constant) > calibration.expected_calibration_error(y, good)


@open_issue(reason="AUD-12 open: with a 31-day test window and a 14-day label lag the replay "
                                       "cannot observe enough labelled days after the shift to detect anything")
def test_aud12_replay_leaves_room_for_label_based_detection(trained_workspace):
    te = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    days = int(te.step.max() // 24 - te.step.min() // 24 + 1)
    shift_day, label_lag = days // 2, 14
    assert days - shift_day - label_lag >= 7


@open_issue(reason="AUD-09 open: headline recall is for the raw threshold, not the deployed "
                                       "three-way decision")
def test_aud09_reported_recall_is_the_deployed_auto_block_recall(trained_workspace):
    from fraud_detection.predict import score

    b = _best()
    if "calibrator" not in b:
        pytest.skip("needs calibration")
    te = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    y = te[config.TARGET].to_numpy()
    s = score(te.drop(columns=[config.TARGET]), b)
    reported = json.loads((config.MODELS_DIR / "test_metrics.json").read_text())[b["name"]]["recall"]
    auto_block = float((s["decision"].to_numpy() == "fraud")[y == 1].mean())
    raw = float((s["fraud_probability"].to_numpy() >= b["threshold"])[y == 1].mean())
    assert abs(raw - reported) < 1e-3  # the reported number is the raw rule ...
    assert abs(auto_block - reported) < 0.05  # ... and it is not what the deployed decision achieves


# ------------------------------------------------------------------------------------------------ second-round fixes
def test_aud28_promotion_does_not_carry_score_dependent_attachments(trained_workspace, tmp_path):
    """AUD-28: the champion's calibrator, band and conformal quantiles were copied onto the challenger."""
    import shutil

    from fraud_detection import release

    champ, chal = tmp_path / "champion.joblib", tmp_path / "challenger.joblib"
    shutil.copy(config.MODELS_DIR / "best.joblib", champ)
    b = joblib.load(champ)
    b.setdefault("calibrator", "sentinel"); b.setdefault("review_band", [0.1, 0.9]); b.setdefault("ood", {"x": 1})
    joblib.dump(b, champ)
    joblib.dump({k: b[k] for k in ("name", "model", "columns", "threshold")}, chal)
    new = release.promote(chal, champ)
    assert "calibrator" not in new and "review_band" not in new and "conformal" not in new
    assert set(new["ood"]) == set(b["ood"])  # the feature-space attachment moves (objects reload as new instances)
    assert {"calibrator", "review_band"} <= set(new["needs_refit"])


def test_aud29_policy_bands_are_chosen_on_validation_data():
    """AUD-29: the policy sweep chose each band on the rows it scored."""
    from fraud_detection import policy

    rng = np.random.default_rng(0)
    y_val = (rng.random(4000) < 0.02).astype(int); p_val = np.clip(y_val * 0.5 + rng.random(4000) * 0.5, 0, 1)
    y_te = (rng.random(4000) < 0.02).astype(int); p_te = np.clip(y_te * 0.5 + rng.random(4000) * 0.5, 0, 1)
    sel = policy.cost_ratio_sweep(y_te, p_te, ratios=(10,), review_budget=0.05, y_val=y_val, p_val=p_val)
    expected = calibration.choose_band(calibration.selective_table(y_val, p_val, 1 / 11, c_fn=10.0, c_fp=1.0), 0.05)
    assert (sel.band_lo.iloc[0], sel.band_hi.iloc[0]) == (float(expected.lo), float(expected.hi))


def test_aud31_zero_history_does_not_license_history_claims():
    """AUD-31: with dest_prior_txns = 0 in the evidence, 'previously flagged' used to pass."""
    text = "The sender was previously flagged and has a history of fraudulent transfers."
    claim = narrate.CaseNarrative(summary=text, key_signals=["dest_prior_txns"], recommended_action="block",
                                  confidence="high")
    assert narrate.faithfulness_check(claim, _facts_with({"dest_prior_txns": 0.0}))
    ok = narrate.CaseNarrative(summary="The destination had 2.00 prior transfers.", key_signals=["dest_prior_txns"],
                               recommended_action="block", confidence="high")
    assert narrate.faithfulness_check(ok, _facts_with({"dest_prior_txns": 2.0})) == []


@open_issue(reason="AUD-24 open: the gate is lexical; a fabricated claim that avoids its word "
                                       "lists passes")
def test_aud24_gate_rejects_fabrication_without_banned_words():
    note = narrate.CaseNarrative(summary="The customer is a long-standing account holder who has never had fraud "
                                         "before.", key_signals=["deltaOrig"], recommended_action="block",
                                 confidence="high")
    assert narrate.faithfulness_check(note, _facts_with({"deltaOrig": 5000.0}))
