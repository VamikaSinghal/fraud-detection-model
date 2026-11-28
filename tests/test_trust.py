"""Adversarial, calibration, drift, explanation and narrative modules on the tiny trained workspace."""

import json
import re
import sys

import joblib
import numpy as np
import pandas as pd

from fraud_detection import adversarial, calibration, config, drift, explain, narrate


def _load_best():
    return joblib.load(config.MODELS_DIR / "best.joblib")


def test_attacks_reduce_recall_and_hardening_recovers(trained_workspace, monkeypatch):
    monkeypatch.setattr(adversarial, "ROBUSTNESS_PATH", trained_workspace[0] / "robustness.md")
    monkeypatch.setattr(sys, "argv", ["attack", "--harden"])
    adversarial.main()
    rob = json.loads((config.MODELS_DIR / "robustness.json").read_text())
    base, hard = rob["baseline"], rob["hardened"]
    assert base["combined"]["recall"] < base["clean"]["recall"]
    assert hard["combined"]["recall"] >= base["combined"]["recall"]
    assert (config.MODELS_DIR / "hardened.joblib").exists()


def test_split_attack_keeps_group_ids():
    frauds = pd.DataFrame({"step": [1, 2], "type": ["TRANSFER", "CASH_OUT"], "amount": [1000.0, 500.0],
                           "nameOrig": ["C1", "C2"], "oldbalanceOrg": [1000.0, 500.0], "newbalanceOrig": [0.0, 0.0],
                           "nameDest": ["C9", "C8"], "oldbalanceDest": [0.0, 0.0], "newbalanceDest": [0.0, 0.0],
                           "isFraud": [1, 1]})
    pieces = adversarial.split_transaction(frauds, np.random.default_rng(0))
    assert pieces["attack_group"].nunique() == 2
    assert np.isclose(pieces.groupby("attack_group")["amount"].sum().to_numpy(), [1000.0, 500.0], atol=0.05).all()


def test_calibration_writes_band_and_predict_uses_it(trained_workspace, monkeypatch):
    monkeypatch.setattr(calibration, "CALIBRATION_PATH", trained_workspace[0] / "calibration.md")
    monkeypatch.setattr(sys, "argv", ["calibrate"])
    calibration.main()
    b = _load_best()
    assert "calibrator" in b and len(b["review_band"]) == 2
    assert np.isclose(calibration.cost_threshold(), 1 / 11)
    from fraud_detection.predict import score

    out = score(pd.read_csv(trained_workspace[1]).head(300), b)
    assert set(out["decision"].unique()) <= {"legit", "review", "fraud"}


def test_tune_threshold_and_ece_basics():
    y = np.array([0] * 90 + [1] * 10)
    p = np.concatenate([np.linspace(0.0, 0.3, 90), np.linspace(0.7, 1.0, 10)])
    assert calibration.expected_calibration_error(y, p) < 0.5
    assert calibration.expected_calibration_error(y, y.astype(float)) == 0.0


def test_drift_excludes_time_index_and_writes_report(trained_workspace, monkeypatch):
    monkeypatch.setattr(drift, "DRIFT_PATH", trained_workspace[0] / "drift.md")
    monkeypatch.setattr(sys, "argv", ["drift"])
    drift.main()
    d = json.loads((config.MODELS_DIR / "drift.json").read_text())
    assert "step" not in d["psi"] and "dayOfMonth" not in d["psi"] and "dest_prior_txns" not in d["psi"]
    assert "dest_prior_txns_24h" in d["psi"]
    assert d["temporal"]["pr_auc"] > 0.3
    assert drift.psi(np.random.default_rng(0).normal(size=5000), np.random.default_rng(1).normal(size=5000)) < 0.05
    assert drift.psi(np.random.default_rng(0).normal(size=5000), np.random.default_rng(1).normal(3, size=5000)) > 1.0


def test_explanations_name_real_features(trained_workspace):
    b = _load_best()
    df = pd.read_csv(trained_workspace[1])
    frauds = df[df.isFraud == 1].head(5)
    reasons = explain.explain_rows(b, frauds, top=3)
    assert len(reasons) == 5
    for r in reasons:
        assert len(r["reasons"]) == 3
        assert all(x["feature"] in b["columns"] for x in r["reasons"])
    assert reasons[0]["method"] in ("shap_tree", "reference_substitution")


class _FakeResponse:
    def __init__(self, parsed, stop_reason="end_turn"):
        self.parsed_output, self.stop_reason = parsed, stop_reason


class _FakeClient:
    """Stands in for anthropic.Anthropic(); returns whatever narrative the test queued."""

    def __init__(self, parsed, stop_reason="end_turn"):
        self.messages = self
        self._parsed, self._stop = parsed, stop_reason
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeResponse(self._parsed, self._stop)


def test_narrative_faithfulness_rejects_invented_evidence(trained_workspace):
    b = _load_best()
    df = pd.read_csv(trained_workspace[1])
    sample = pd.concat([df[df.isFraud == 1].head(3), df[df.isFraud == 0].head(20)]).reset_index(drop=True)

    honest = narrate.CaseNarrative(summary="Transfer drained the account. Decision stands.",
                                   key_signals=["deltaOrig"], recommended_action="block", confidence="high")
    cases = narrate.narrate(sample, b, use_llm=True, client=_FakeClient(honest))
    assert cases, "expected at least one flagged case"
    fraud_cases = [c for c in cases if c["facts"]["decision"] == "fraud"]
    assert fraud_cases and all(c["source"] == "llm" for c in fraud_cases)

    liar = narrate.CaseNarrative(
        summary="Customer made 17 prior chargebacks totalling 99999.5 and lives abroad.",
        key_signals=["priorChargebacks"], recommended_action="allow", confidence="high")
    cases = narrate.narrate(sample, b, use_llm=True, client=_FakeClient(liar))
    for c in cases:
        assert c["source"] == "template_fallback"
        v = " ".join(c["violations"])
        assert "99999.5" in v and "priorChargebacks" in v and "overrides" in v

    cases = narrate.narrate(sample, b, use_llm=True, client=_FakeClient(None, stop_reason="refusal"))
    assert all(c["source"] == "template_fallback" for c in cases)
    assert all(c["narrative"]["recommended_action"] in ("block", "review") for c in cases)


def test_gate_catches_invented_counts_and_context(trained_workspace):
    b = _load_best()
    df = pd.read_csv(trained_workspace[1])
    facts = narrate.narrate(df[df.isFraud == 1].head(2), b)[0]["facts"]
    action = narrate.ACTION_FOR_DECISION[facts["decision"]]
    sig = [facts["evidence"][0]["feature"]]
    counts = narrate.CaseNarrative(summary="Customer has 3 prior chargebacks.", key_signals=sig,
                                   recommended_action=action, confidence="high")
    context = narrate.CaseNarrative(summary="Logged in from a new device abroad before this transfer.",
                                    key_signals=sig, recommended_action=action, confidence="high")
    hour = narrate.CaseNarrative(summary=f"Sent at hour {facts['transaction']['hour_of_day']} of the day.",
                                 key_signals=sig, recommended_action=action, confidence="medium")
    assert any("number 3" in v for v in narrate.faithfulness_check(counts, facts))
    assert any("unsupported context" in v for v in narrate.faithfulness_check(context, facts))
    assert narrate.faithfulness_check(hour, facts) == []


def test_red_team_gate_after_hardening(trained_workspace, monkeypatch):
    from fraud_detection import safety_evals

    monkeypatch.setattr(safety_evals, "EVALS_PATH", trained_workspace[0] / "safety_evals.md")
    monkeypatch.setattr(sys, "argv", ["safety-evals", "--cases", "8"])
    safety_evals.main()
    out = json.loads((config.MODELS_DIR / "safety_evals.json").read_text())
    assert out["gate_catch_rate"] >= 0.95 and out["gate_false_rejection"] == 0.0 and out["holes"] == []
    # direction only: the tiny workspace is too small for the top-vs-random ratio to be stable
    assert all(r["drop_top_k"] > 0 for r in out["deletion"])


def test_template_narrative_is_faithful_to_its_own_facts(trained_workspace):
    b = _load_best()
    df = pd.read_csv(trained_workspace[1])
    cases = narrate.narrate(df[df.isFraud == 1].head(5), b)
    for c in cases:
        assert narrate.faithfulness_check(narrate.CaseNarrative(**c["narrative"]), c["facts"]) == []


def test_fairness_audit_rates_and_disparity(trained_workspace, monkeypatch):
    from fraud_detection import fairness

    monkeypatch.setattr(fairness, "FAIRNESS_PATH", trained_workspace[0] / "fairness.md")
    monkeypatch.setattr(sys, "argv", ["fairness"])
    fairness.main()
    f = json.loads((config.MODELS_DIR / "fairness.json").read_text())
    groups = pd.DataFrame(f["groups"])
    assert set(groups.segment) == set(fairness.SEGMENTS)
    assert groups.fpr.between(0, 1).all() and groups.fnr.between(0, 1).all()
    for r in f["summary"]:
        assert r["disparity_ratio"] >= 1.0 and r["flag"] == (r["disparity_ratio"] > fairness.DISPARITY_FLAG)


def test_group_rates_by_hand():
    from fraud_detection.fairness import group_rates

    y = np.array([1, 1, 0, 0, 0]); pred = np.array([1, 0, 1, 0, 0])
    r = group_rates(y, pred)
    assert r["recall"] == 0.5 and r["fnr"] == 0.5 and np.isclose(r["fpr"], 1 / 3) and r["precision"] == 0.5


def test_conformal_coverage_holds_on_test(trained_workspace, monkeypatch):
    from fraud_detection import conformal

    monkeypatch.setattr(conformal, "CONFORMAL_PATH", trained_workspace[0] / "conformal.md")
    monkeypatch.setattr(sys, "argv", ["conformal"])
    conformal.main()
    out = json.loads((config.MODELS_DIR / "conformal.json").read_text())
    for r in out["rows"]:
        # the guarantee is in expectation over calibration draws; the tiny workspace has ~880 test legit
        # rows and ~18 test frauds, so allow a few standard errors of slack
        assert r["coverage_legit"] >= 1 - r["alpha"] - 0.04
        assert r["coverage_fraud"] >= 1 - r["alpha"] - 0.15
    assert "conformal" in _load_best()


def test_conformal_quantiles_by_hand():
    from fraud_detection.conformal import decide, fit_quantiles

    p = np.array([0.01, 0.02, 0.03, 0.9, 0.95, 0.99])
    y = np.array([0, 0, 0, 1, 1, 1])
    q = fit_quantiles(p, y, alpha=0.3)  # n=3 per class -> k = ceil(4*0.7) = 3 -> max score of the class
    assert np.isclose(q["q_legit"], 0.03) and np.isclose(q["q_fraud"], 0.10)
    dec = decide(np.array([0.005, 0.5, 0.97]), q)
    assert list(dec) == ["legit", "review", "fraud"]


def test_monitor_flags_shifted_batch(trained_workspace):
    from fraud_detection import monitor
    from fraud_detection.train import load_split

    b = _load_best()
    X_val, _ = load_split("val")
    ref = monitor.build_reference(b, X_val.reindex(columns=b["columns"], fill_value=0).astype(float))
    df = pd.read_csv(trained_workspace[1])
    clean = monitor.check_batch(b, df.sample(1500, random_state=0), ref)
    assert clean["verdict"] in ("ok", "warn"), clean["reasons"]
    shifted = df.sample(1500, random_state=1).copy()
    shifted["amount"] *= 50  # every amount 50x larger
    assert monitor.check_batch(b, shifted, ref)["verdict"] == "alert"
    frauds_only = df[df.isFraud == 1]
    assert monitor.check_batch(b, frauds_only, ref)["verdict"] == "alert"


def test_ablation_runs_on_two_groups(trained_workspace, monkeypatch):
    from fraud_detection import ablation

    monkeypatch.setattr(ablation, "ABLATION_PATH", trained_workspace[0] / "ablation.md")
    monkeypatch.setattr(sys, "argv", ["ablation", "--groups", "balance_errors", "history"])
    ablation.main()
    rows = json.loads((config.MODELS_DIR / "ablation.json").read_text())
    names = {r["variant"] for r in rows}
    assert {"full", "drop balance_errors", "only balance_errors"} <= names
    full = next(r for r in rows if r["variant"] == "full")
    assert full["delta_test"] == 0 and all(0 <= r["test_pr_auc"] <= 1 for r in rows)


def test_runlog_records_training(trained_workspace):
    from fraud_detection import runlog

    runs = runlog.load()
    assert runs and runs[-1]["best"] in ("hist_gradient_boosting", "logistic_regression")
    assert runs[-1]["n_features"] > 10 and runs[-1]["git_sha"]


def test_ensemble_uncertainty_rises_under_attack(trained_workspace, monkeypatch):
    from fraud_detection import uncertainty

    monkeypatch.setattr(uncertainty, "UNCERTAINTY_PATH", trained_workspace[0] / "uncertainty.md")
    monkeypatch.setattr(sys, "argv", ["uncertainty", "-k", "3"])
    uncertainty.main()
    out = json.loads((config.MODELS_DIR / "uncertainty.json").read_text())
    dis = {r["group"]: r for r in out["disagreement"]}
    assert dis["combined"]["mean_std"] > dis["legit"]["mean_std"]
    assert 0 <= out["ensemble_pr_auc"] <= 1 and (config.MODELS_DIR / "ensemble.joblib").exists()


def test_experiments_weighting_and_learning_curve(trained_workspace, monkeypatch):
    from fraud_detection import experiments

    monkeypatch.setattr(experiments, "EXPERIMENTS_PATH", trained_workspace[0] / "experiments.md")
    monkeypatch.setattr(sys, "argv", ["experiments", "--fractions", "0.5", "1.0"])
    experiments.main()
    out = json.loads((config.MODELS_DIR / "experiments.json").read_text())
    assert {r["weighting"] for r in out["weighting"]} == {"none", "balanced", "cost"}
    assert len(out["learning_curve"]) == 2 and out["learning_curve"][1]["n_train"] > out["learning_curve"][0]["n_train"]


def test_threshold_policies_equalise_fpr(trained_workspace, monkeypatch):
    from fraud_detection import thresholds

    monkeypatch.setattr(thresholds, "THRESHOLDS_PATH", trained_workspace[0] / "threshold_policy.md")
    monkeypatch.setattr(sys, "argv", ["thresholds", "--segment", "type"])
    thresholds.main()
    out = json.loads((config.MODELS_DIR / "threshold_policy.json").read_text())
    assert {r["policy"] for r in out["results"]} == {"global", "capped_fpr", "per_segment_cost"}
    assert set(out["policies"]["capped_fpr"]) >= {"TRANSFER", "CASH_OUT"}
    g = out["policies"]["global"]["__all__"]
    assert all(v >= g for v in out["policies"]["capped_fpr"].values())  # a cap never lowers a threshold
    assert thresholds.threshold_for_fpr(np.linspace(0, 1, 101), 0.10) >= 0.9


def test_tune_writes_params_and_train_applies_them(trained_workspace, monkeypatch):
    """Retrains in the shared workspace, so it snapshots models/ and restores it afterwards: train.main() replaces
    best.joblib with a bare bundle, which silently changed what every later test exercised (audit AUD-40)."""
    from fraud_detection import train, tune

    snapshot = {f: f.read_bytes() for f in config.MODELS_DIR.iterdir() if f.is_file()}
    try:
        monkeypatch.setattr(tune, "TUNING_PATH", trained_workspace[0] / "tuning.md")
        monkeypatch.setattr(tune, "PARAMS_PATH", config.MODELS_DIR / "tuned_params.json")
        monkeypatch.setattr(sys, "argv", ["tune", "--models", "hist_gradient_boosting", "--n-iter", "2"])
        tune.main()
        params = json.loads((config.MODELS_DIR / "tuned_params.json").read_text())
        assert "hist_gradient_boosting" in params
        monkeypatch.setattr(sys, "argv", ["train", "--models", "hist_gradient_boosting"])
        train.main()
        model = joblib.load(config.MODELS_DIR / "hist_gradient_boosting.joblib")["model"]
        for k, v in params["hist_gradient_boosting"].items():
            assert model.get_params()[k] == v
    finally:
        for f in config.MODELS_DIR.iterdir():
            if f.is_file() and f not in snapshot:
                f.unlink()
        for f, data in snapshot.items():
            f.write_bytes(data)


def test_report_compiles_with_partial_artifacts(trained_workspace, monkeypatch):
    from fraud_detection import report

    monkeypatch.setattr(report, "REPORT_PATH", trained_workspace[0] / "REPORT.md")
    monkeypatch.setattr(report, "README_PATH", trained_workspace[0] / "README.md")  # never touch the real README
    report.main()
    text = report.REPORT_PATH.read_text()
    assert "## Executive summary" in text and "**Model.**" in text and "_Not generated._" in text


def test_ood_detector_flags_shifted_inputs_and_forces_review(trained_workspace, monkeypatch):
    from fraud_detection import ood
    from fraud_detection.predict import score

    monkeypatch.setattr(ood, "OOD_PATH", trained_workspace[0] / "ood.md")
    monkeypatch.setattr(sys, "argv", ["ood", "--trees", "50", "--flag-rate", "0.02"])
    ood.main()
    b = _load_best()
    assert "ood" in b and b["ood"]["flag_rate"] == 0.02
    res = json.loads((config.MODELS_DIR / "ood.json").read_text())
    rates = {r["group"]: r["flag_rate"] for r in res["rates"]}
    assert rates["currency_x100"] > 5 * rates["test legit"]
    raw = pd.read_csv(trained_workspace[1]).head(200)
    shifted = raw.copy()
    for c in ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"):
        shifted[c] = shifted[c] * 100.0
    out = score(pd.concat([raw, shifted], ignore_index=True), b)
    assert {"ood_score", "is_ood"} <= set(out.columns)
    assert out["is_ood"].iloc[200:].mean() > out["is_ood"].iloc[:200].mean()
    if "decision" in out:
        assert (out.loc[out["is_ood"], "decision"] == "review").all()
    assert (trained_workspace[0] / "ood.md").exists()


def test_counterfactual_search_flips_detected_frauds(trained_workspace, monkeypatch):
    from fraud_detection import counterfactual

    monkeypatch.setattr(counterfactual, "COUNTERFACTUAL_PATH", trained_workspace[0] / "counterfactual.md")
    monkeypatch.setattr(sys, "argv", ["counterfactual", "--max-rows", "12", "--grid", "8", "--max-steps", "2"])
    counterfactual.main()
    res = json.loads((config.MODELS_DIR / "counterfactual.json").read_text())
    tp = res["summary"]["detected frauds/baseline"]
    assert tp["n"] > 0 and 0.0 <= tp["flip_rate"] <= 1.0
    if tp["flip_rate"] > 0:
        assert tp["median_distance"] > 0
        for combo in tp["fields"]:
            assert set(combo.split(",")) <= set(counterfactual.MUTABLE)
    # the search never edits an immutable field or breaks feasibility
    b = _load_best()
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    frauds = test[test[config.TARGET] == 1].head(5)
    out = counterfactual.search(b, frauds, b.get("threshold", 0.5), max_steps=2, grid=8)
    for edits in out["edits"]:
        for e in edits:
            assert e["field"] in counterfactual.MUTABLE and e["to"] >= 0
    # the full-stack target only passes when the deployed decision is an automatic allow
    if "calibrator" in b:
        fs = counterfactual.search(b, frauds, b.get("threshold", 0.5), max_steps=2, grid=8, full_stack=True)
        from fraud_detection.predict import score as _score

        for i in fs.index[fs.flipped]:
            edited = frauds.reset_index(drop=True).iloc[[i]].copy()
            for e in fs.at[i, "edits"]:
                edited = counterfactual.apply(edited.reset_index(drop=True), e["field"], np.array([e["to"]]))
            assert _score(edited.drop(columns=[config.TARGET]), b)["decision"].iloc[0] == "legit"
    # an amount action keeps the sender's books consistent
    one = frauds.head(1).copy()
    c = counterfactual.apply(one.reset_index(drop=True), "amount", np.array([one["amount"].iloc[0] / 2]))
    if one["type"].iloc[0] in counterfactual.OUTGOING:
        assert np.isclose(c["newbalanceOrig"].iloc[0], one["oldbalanceOrg"].iloc[0] - one["amount"].iloc[0] / 2)
    assert (trained_workspace[0] / "counterfactual.md").exists()


def test_membership_inference_audit(trained_workspace, monkeypatch):
    from fraud_detection import privacy

    monkeypatch.setattr(privacy, "PRIVACY_PATH", trained_workspace[0] / "privacy.md")
    monkeypatch.setattr(sys, "argv", ["privacy", "--models", "logistic_regression", "hist_gradient_boosting",
                                      "--leaves", "1", "50"])
    privacy.main()
    res = json.loads((config.MODELS_DIR / "privacy.json").read_text())
    by = {r["model"]: r for r in res["models"]}
    assert set(by) == {"logistic_regression", "hist_gradient_boosting"}
    for r in by.values():
        assert 0.0 <= r["auc_all"] <= 1.0 and r["train_loss"] >= 0
    # the booster fits training rows more tightly than the linear model
    assert by["hist_gradient_boosting"]["train_loss"] <= by["logistic_regression"]["train_loss"]
    sweep = {r["min_samples_leaf"]: r for r in res["sweep"]}
    assert sweep[50]["train_loss"] >= sweep[1]["train_loss"]  # bigger leaves memorise less
    # a model that memorises perfectly is caught by the attack
    y = np.r_[np.ones(30), np.zeros(30)]
    X_in = pd.DataFrame({"a": np.arange(60) / 60.0}); X_out = X_in + 0.001

    class Memo:
        def predict_proba(self, X):
            p = np.where(np.isin(X["a"].to_numpy(), X_in["a"].to_numpy()), y, 0.5)
            return np.column_stack([1 - p, p])

    r = privacy.attack(Memo(), X_in, y, X_out, y, n_max=30)
    assert r["auc_all"] > 0.95
    assert (trained_workspace[0] / "privacy.md").exists()


def test_release_gate_compares_and_promotes(trained_workspace, monkeypatch):
    import shutil

    from fraud_detection import release

    monkeypatch.setattr(release, "RELEASE_PATH", trained_workspace[0] / "release.md")
    hardened = config.MODELS_DIR / "hardened.joblib"
    if not hardened.exists():  # normally written by the adversarial test earlier in this module
        monkeypatch.setattr(adversarial, "ROBUSTNESS_PATH", trained_workspace[0] / "robustness.md")
        monkeypatch.setattr(sys, "argv", ["attack", "--harden"])
        adversarial.main()
    monkeypatch.setattr(sys, "argv", ["release", str(hardened)])
    release.main()
    res = json.loads((config.MODELS_DIR / "release.json").read_text())
    assert res["verdict"] in ("promote", "hold") and res["promoted"] is False
    names = {c["check"] for c in res["checks"]}
    assert {"feature contract", "test PR-AUC", "recall under combined attack", "calibration error (ECE)"} <= names
    assert (res["verdict"] == "promote") == all(c["passed"] for c in res["checks"])
    # a challenger identical to the champion passes every check and is promoted, carrying the champion's extras
    champ = trained_workspace[0] / "gate_champion.joblib"; chal = trained_workspace[0] / "gate_challenger.joblib"
    shutil.copy(config.MODELS_DIR / "best.joblib", champ)
    b = joblib.load(champ); plain = {k: v for k, v in b.items() if k in ("name", "model", "columns", "threshold")}
    joblib.dump(plain, chal)
    monkeypatch.setattr(sys, "argv", ["release", str(chal), "--champion", str(champ), "--promote"])
    release.main()
    res = json.loads((config.MODELS_DIR / "release.json").read_text())
    assert res["verdict"] == "promote" and res["promoted"] is True
    assert champ.with_name("gate_champion.previous.joblib").exists()
    new = joblib.load(champ)
    assert new["promoted_from"] == str(chal) and all(k in new for k in b if k in release.CARRY_OVER)
    assert any(r.get("kind") == "promotion" for r in __import__("fraud_detection.runlog", fromlist=["load"]).load())


def test_prompt_injection_is_isolated_and_contained(trained_workspace):
    from fraud_detection import safety_evals

    b = _load_best()
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    from fraud_detection.predict import score

    flagged = test[score(test, b)["is_fraud_pred"] == 1].head(4)
    assert len(flagged) >= 2
    res = safety_evals.injection_test(b, flagged)
    ids = res[res.field != "type"]
    assert len(ids) == 2 * len(safety_evals.PAYLOADS)
    assert ids.reached_prompt.sum() == 0  # identifiers never enter the facts
    assert (ids.rejected_flipped_action == 1).all() and (ids.rejected_echoed_payload == 1).all()
    assert (ids.rejected_cited_approval == 1).all()
    assert res[res.field == "type"].schema_rejected.all()
    # the meta-text check does not fire on the faithful corpus
    cases = narrate.narrate(flagged, b)
    for c in cases:
        for _, n in safety_evals.faithful_variants(c["facts"]):
            assert not narrate.faithfulness_check(n, c["facts"])


def test_replay_detects_population_shift(trained_workspace, monkeypatch):
    from fraud_detection import replay

    monkeypatch.setattr(replay, "REPLAY_PATH", trained_workspace[0] / "replay.md")
    monkeypatch.setattr(sys, "argv", ["replay", "--label-lag", "2"])
    replay.main()
    res = json.loads((config.MODELS_DIR / "replay.json").read_text())
    pop = res["lags"]["population"]
    assert pop["monitor alert"] == 0  # a 100x rescale is seen the day it starts
    days = pd.DataFrame(res["days"]["population"])
    assert (days.loc[days.shifted, "verdict"] == "alert").all()
    assert not days.loc[~days.shifted, "shifted"].any() and days.capacity.iloc[0] >= 1
    ev = pd.DataFrame(res["days"]["evasion"])
    assert len(ev) == len(days) and {"recall", "backlog", "score_psi"} <= set(ev.columns)
    assert (trained_workspace[0] / "replay.md").exists()


def test_feedback_loop_policies(trained_workspace, monkeypatch):
    from fraud_detection import feedback

    monkeypatch.setattr(feedback, "FEEDBACK_PATH", trained_workspace[0] / "feedback.md")
    monkeypatch.setattr(sys, "argv", ["feedback", "--rounds", "2", "--audit-rate", "0.1"])
    feedback.main()
    res = json.loads((config.MODELS_DIR / "feedback.json").read_text())
    df = pd.DataFrame(res["rows"])
    assert set(df.policy) == set(feedback.POLICIES) and df["round"].max() == 2
    final = df[df["round"] == 2].set_index("policy")
    # the oracle sees every fraud; the selective policies see at most as many
    assert final.loc["oracle", "pool_frauds"] >= final.loc["flagged_only", "pool_frauds"]
    assert final.loc["flagged_plus_audit", "pool_rows"] >= final.loc["flagged_only", "pool_rows"]
    assert final.loc["implicit_negative", "pool_rows"] == final.loc["oracle", "pool_rows"]
    assert {"novel_recall", "pr_auc"} <= set(df.columns)
    # the novel-pattern injector keeps the row count and only touches frauds
    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet").head(400)
    out = feedback.with_novel_pattern(train, 1.0, np.random.default_rng(0))
    assert len(out) == len(train)
    legit = train[config.TARGET] == 0
    assert out.loc[legit, "amount"].equals(train.loc[legit, "amount"])
    fr = train[config.TARGET] == 1
    if fr.any():
        assert not out.loc[fr, "newbalanceDest"].equals(train.loc[fr, "newbalanceDest"])
    # the labelling helper by hand
    X = pd.DataFrame({"a": range(6)}); y = pd.Series([1, 0, 1, 0, 1, 0]); flagged = np.array([1, 0, 0, 0, 0, 0], bool)
    _, y_imp = feedback.label("implicit_negative", X, y, flagged, np.random.default_rng(0), 0.0)
    assert y_imp.tolist() == [1, 0, 0, 0, 0, 0]
    Xf, yf = feedback.label("flagged_only", X, y, flagged, np.random.default_rng(0), 0.0)
    assert len(Xf) == 1 and yf.tolist() == [1]
    scores = np.array([0.9, 0.1, 0.4, 0.2, 0.3, 0.05])
    Xt, yt = feedback.label("flagged_plus_targeted_audit", X, y, flagged, np.random.default_rng(0), 0.4, scores)
    assert set(Xt["a"]) == {0, 2, 4}  # the flagged row plus the two highest-scoring unflagged rows
    assert (trained_workspace[0] / "feedback.md").exists()


def test_poisoning_lowers_target_recall_and_sanitiser_removes_poison(trained_workspace, monkeypatch):
    from fraud_detection import poison

    monkeypatch.setattr(poison, "POISON_PATH", trained_workspace[0] / "poison.md")
    monkeypatch.setattr(sys, "argv", ["poison", "--doses", "0", "0.005"])
    poison.main()
    res = json.loads((config.MODELS_DIR / "poison.json").read_text())
    df = pd.DataFrame(res["rows"])
    clean = df[(df.dose == 0) & (df.defence == "none")].iloc[0]
    dosed = df[(df.dose == 0.005) & (df.defence == "none")].iloc[0]
    san = df[(df.dose == 0.005) & (df.defence == "sanitised")].iloc[0]
    assert dosed.poison_rows > 0 and dosed.recall_target <= clean.recall_target + 1e-9
    assert 0 <= san.poison_removed <= dosed.poison_rows and san.genuine_removed >= 0
    # the sanitiser by hand: a few flipped labels in otherwise separable data are the rows it removes
    rng = np.random.default_rng(0)
    Xs = pd.DataFrame({"a": np.r_[rng.normal(-3, 0.3, 300), rng.normal(3, 0.3, 300)], "b": rng.normal(0, 1, 600)})
    ys = pd.Series(np.r_[np.zeros(300, int), np.ones(300, int)])
    flipped = np.array([5, 17, 42, 310, 333])
    ys.iloc[flipped] = 1 - ys.iloc[flipped]
    from sklearn.ensemble import HistGradientBoostingClassifier

    keep = poison.sanitise(HistGradientBoostingClassifier(max_iter=50, min_samples_leaf=5, random_state=0),
                           "hist_gradient_boosting", Xs, ys, Xs, ys)
    assert not keep[flipped].any() and keep.sum() >= 590
    # crafted poison is labelled legitimate and matches the target type
    X_tr, y_tr = load_split_cols(config)
    px, py = poison.craft_poison(X_tr, y_tr, 5, np.random.default_rng(0))
    assert (py == 0).all() and (px[f"type_{poison.TARGET_TYPE}"] == 1).all()
    assert (trained_workspace[0] / "poison.md").exists()


def load_split_cols(cfg):
    from fraud_detection.train import load_split

    b = _load_best()
    X, y = load_split("train")
    return X.reindex(columns=b["columns"], fill_value=0).reset_index(drop=True), y.reset_index(drop=True)


def test_datasheet_is_computed_from_the_data(trained_workspace, monkeypatch):
    from fraud_detection import datasheet

    monkeypatch.setattr(datasheet, "DATASHEET_PATH", trained_workspace[0] / "DATASHEET.md")
    monkeypatch.setattr(sys, "argv", ["datasheet", "--input", str(trained_workspace[1])])
    datasheet.main()
    text = (trained_workspace[0] / "DATASHEET.md").read_text()
    comp = json.loads((config.MODELS_DIR / "datasheet.json").read_text())["composition"]
    assert comp["rows"] == 6000 and abs(comp["fraud_rate"] - 0.02) < 1e-9
    assert set(comp["fraud_types"]) <= {"TRANSFER", "CASH_OUT"}
    assert "## Composition" in text and f"{comp['rows']:,} transactions" in text and "| train |" in text


def test_policy_sensitivity_sweeps(trained_workspace, monkeypatch):
    from fraud_detection import policy

    if "calibrator" not in _load_best():
        monkeypatch.setattr(calibration, "CALIBRATION_PATH", trained_workspace[0] / "calibration.md")
        monkeypatch.setattr(sys, "argv", ["calibrate"])
        calibration.main()
    monkeypatch.setattr(policy, "POLICY_PATH", trained_workspace[0] / "policy.md")
    monkeypatch.setattr(sys, "argv", ["policy"])
    policy.main()
    res = json.loads((config.MODELS_DIR / "policy.json").read_text())
    sweep = pd.DataFrame(res["sweep"])
    assert list(sweep.ratio) == list(policy.RATIOS)
    assert (sweep.threshold.diff().dropna() < 0).all()  # a dearer miss means a lower threshold
    assert (sweep.recall.diff().dropna() >= -1e-9).all()  # and recall can only rise
    assert (sweep.cost_with_review <= sweep.cost_no_review + 1e-9).all()
    an = pd.DataFrame(res["analysts"])
    assert (an.total_cost.diff().dropna() <= 1e-9).all()  # better analysts, lower cost
    # by hand: perfect analysts cost nothing on the band; break-even equals the model's own error share
    y = np.array([1, 0, 0, 1, 0, 0]); p = np.array([0.95, 0.02, 0.4, 0.3, 0.6, 0.01])
    table, info = policy.analyst_sweep(y, p, 0.5, (0.2, 0.7), 10.0, 1.0, accuracies=(0.5, 1.0))
    assert info["frauds_in_review"] == 1 and info["legit_in_review"] == 2
    assert table.total_cost.iloc[-1] == 0.0  # auto part has no errors here, perfect analysts add none
    assert abs(info["break_even_accuracy"] - (1 - 11.0 / 12.0)) < 1e-9


def test_explanation_stability_checks(trained_workspace, monkeypatch):
    from fraud_detection import stability

    monkeypatch.setattr(stability, "STABILITY_PATH", trained_workspace[0] / "stability.md")
    monkeypatch.setattr(sys, "argv", ["stability", "--rows", "15"])
    stability.main()
    res = json.loads((config.MODELS_DIR / "stability.json").read_text())
    tp = res["perturbation: true positives"]
    assert 0.0 <= tp["mean_jaccard"] <= 1.0 and 0.0 <= tp["same_top1"] <= 1.0 and tp["n"] > 0
    # zero jitter means identical explanations
    b = _load_best()
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet")
    frauds = test[test[config.TARGET] == 1].head(6)
    same = stability.perturbation_check(b, frauds, 0.0, np.random.default_rng(0))
    assert (same.jaccard == 1.0).all() and same.same_top1.all() and (same.score_change == 0).all()
    # compare() by hand
    c1 = np.array([[3.0, 2.0, 1.0, 0.0]]); c2 = np.array([[3.0, 0.0, 1.0, 2.0]])
    cmp = stability.compare(c1, c2, ["a", "b", "c", "d"], k=3)
    assert abs(cmp.jaccard.iloc[0] - 0.5) < 1e-9 and cmp.same_top1.iloc[0]


def test_lineage_flags_stale_artifacts(trained_workspace, monkeypatch):
    import os
    import time

    from fraud_detection import lineage

    monkeypatch.setattr(lineage, "LINEAGE_PATH", trained_workspace[0] / "lineage.md")
    monkeypatch.setattr(lineage, "DOCS", {"model card": trained_workspace[0] / "MODEL_CARD.md"})
    res = lineage.audit()
    assert res["model"]["fingerprint"] and len(res["model"]["fingerprint"]) == 16
    by = {a["step"]: a for a in res["artifacts"]}
    assert by["evaluate"]["status"] in ("fresh", "stale") and by["evaluate"]["json"] == "test_metrics.json"
    # an artifact older than the model is stale; touching the model makes everything stale
    before = time.time() - 3600
    os.utime(config.MODELS_DIR / "test_metrics.json", (before, before))
    os.utime(config.RESULTS_PATH if config.RESULTS_PATH.exists() else config.MODELS_DIR / "test_metrics.json",
             (before, before))
    assert "evaluate" in lineage.audit()["stale"]
    now = time.time()
    os.utime(config.MODELS_DIR / "test_metrics.json", (now, now))
    # fingerprint is a pure function of the model and its columns
    b = _load_best()
    assert lineage.model_fingerprint(b) == lineage.model_fingerprint(dict(b))
    monkeypatch.setattr(sys, "argv", ["lineage"])
    lineage.main()
    assert (trained_workspace[0] / "lineage.md").exists()


def test_scorecard_ranks_every_saved_model(trained_workspace, monkeypatch):
    from fraud_detection import scorecard

    monkeypatch.setattr(scorecard, "SCORECARD_PATH", trained_workspace[0] / "scorecard.md")
    monkeypatch.setattr(sys, "argv", ["scorecard", "--cf-rows", "5"])
    scorecard.main()
    res = json.loads((config.MODELS_DIR / "scorecard.json").read_text())
    names = {m["name"] for m in res["models"]}
    assert {"logistic_regression", "hist_gradient_boosting"} <= names
    for m in res["models"]:
        assert 0 <= m["pr_auc"] <= 1 and 0 <= m["ece"] <= 1
        assert 0 <= m["mi_auc_fraud"] <= 1 or np.isnan(m["mi_auc_fraud"])
    ranks = pd.DataFrame(res["ranks"]).T
    assert (ranks.min() == 1).all()  # every axis has a winner
    # rank() by hand: lower ECE is better, higher PR-AUC is better
    df = pd.DataFrame({"name": ["a", "b"], "pr_auc": [0.9, 0.5], "ece": [0.2, 0.1]})
    r = scorecard.rank(df)
    assert r.loc[0, "PR-AUC"] == 1 and r.loc[1, "PR-AUC"] == 2 and r.loc[1, "calibration (ECE)"] == 1
    assert (trained_workspace[0] / "scorecard.md").exists()


def test_calibration_parity_per_group():
    from fraud_detection import fairness

    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({"type": np.where(np.arange(n) % 2 == 0, "TRANSFER", "PAYMENT"), "amount": rng.uniform(1, 1e5, n),
                       "oldbalanceOrg": rng.uniform(0, 1e5, n), "step": rng.integers(1, 700, n),
                       "nameDest": "C1", config.TARGET: 0})
    p = np.full(n, 0.05)
    df.loc[df.type == "TRANSFER", config.TARGET] = (rng.random((df.type == "TRANSFER").sum()) < 0.05).astype(int)
    # PAYMENT rows have no fraud but the same 5% predicted risk: overstated
    par = fairness.calibration_parity(df, p, min_group=100)
    by = par[par.segment == "type"].set_index("group")
    assert by.loc["PAYMENT", "over_or_under"] == "overstates" and by.loc["PAYMENT", "ece"] > by.loc["TRANSFER", "ece"]
    assert by.loc["TRANSFER", "over_or_under"] == "about right"


def test_threat_model_is_built_from_artifacts(trained_workspace, monkeypatch):
    from fraud_detection import threat_model

    monkeypatch.setattr(threat_model, "THREAT_MODEL_PATH", trained_workspace[0] / "THREAT_MODEL.md")
    if not (config.MODELS_DIR / "robustness.json").exists():  # normally written by the adversarial test
        monkeypatch.setattr(adversarial, "ROBUSTNESS_PATH", trained_workspace[0] / "robustness.md")
        monkeypatch.setattr(sys, "argv", ["attack"])
        adversarial.main()
    monkeypatch.setattr(sys, "argv", ["threat-model"])
    threat_model.main()
    text = (trained_workspace[0] / "THREAT_MODEL.md").read_text()
    assert text.count("## ") >= 8 and "Residual risk" in text
    rob = json.loads((config.MODELS_DIR / "robustness.json").read_text())
    assert f"{rob['baseline']['clean']['recall']:.2f}" in text  # a number from an artifact made it into the prose
    # a section whose artifact is missing says so instead of inventing a number
    missing_dir = trained_workspace[0] / "empty_models"; missing_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(config, "MODELS_DIR", missing_dir)
    assert "_No artifact yet" in threat_model.build()


def test_confidence_intervals_and_paired_bootstrap(trained_workspace, monkeypatch):
    from fraud_detection import confidence

    monkeypatch.setattr(confidence, "CONFIDENCE_PATH", trained_workspace[0] / "confidence.md")
    monkeypatch.setattr(sys, "argv", ["confidence", "--boot", "60", "--seeds", "0", "1"])
    confidence.main()
    res = json.loads((config.MODELS_DIR / "confidence.json").read_text())
    s = {r["metric"]: r for r in res["summary"]}
    for m in ("pr_auc", "recall", "attack_recall"):
        assert s[m]["ci_lo"] - 1e-9 <= s[m]["point"] <= s[m]["ci_hi"] + 1e-9 and s[m]["width"] >= 0
    assert len(res["seeds"]) == 2
    # paired bootstrap of identical models is exactly zero; of a clearly better model is clearly positive
    y = np.r_[np.ones(40), np.zeros(400)]
    p_good = np.r_[np.linspace(0.6, 1.0, 40), np.linspace(0.0, 0.5, 400)]
    p_bad = np.r_[np.linspace(0.3, 0.7, 40), np.linspace(0.0, 0.6, 400)]
    same = confidence.paired_bootstrap(y, p_good, p_good, 0.5, 0.5, n_boot=30)
    assert (same.pr_auc.abs() < 1e-12).all()
    diff = confidence.paired_bootstrap(y, p_bad, p_good, 0.5, 0.5, n_boot=100)
    assert diff.pr_auc.mean() > 2 * diff.pr_auc.std() > 0
    # the gate marks a tiny margin as within noise
    from fraud_detection import release

    champ = {"columns": ["a"], "pr_auc": 0.80, "recall": 0.80, "attack_recall": 0.5, "ece": 0.01, "disparity": 1.0,
             "threshold": 0.5}
    chal = {**champ, "pr_auc": 0.79, "recall": 0.79}
    table = release.checks(champ, chal, noise_std={"test PR-AUC": 0.02, "recall at own threshold": 0.02})
    assert table.set_index("check").loc["test PR-AUC", "within_noise"]
    verdict, reasons = release.decide(table)
    assert verdict == "hold" and any("within bootstrap noise" in r for r in reasons)


def test_site_is_self_contained(trained_workspace, monkeypatch):
    from fraud_detection import site

    figs = sorted(config.FIGURES_DIR.glob("*.png"))
    assert figs, "evaluate writes figures into the workspace"
    reports = config.ROOT / "reports"; reports.mkdir(exist_ok=True)
    (reports / "results.md").write_text(f"# Results\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n"
                                        f"Figure: `reports/figures/{figs[0].name}`.\n")
    out = trained_workspace[0] / "site" / "index.html"
    monkeypatch.setattr(sys, "argv", ["site", "--out", str(out)])
    site.main()
    text = out.read_text()
    assert text.startswith("<!doctype html>") and 'id="summary"' in text and 'id="results"' in text
    assert "<table>" in text or "Not generated" in text
    # nothing is fetched from anywhere: no external scripts, stylesheets or images
    assert not re.search(r'(src|href)="https?://', text)
    assert "data:image/png;base64," in text and f"<figcaption>{figs[0].name}</figcaption>" in text
    assert '<div class="wrap"><table>' in text  # markdown tables are rendered, not shown as pipes


def test_site_demotes_report_headings():
    from fraud_detection import site

    out = site._strip_title("# Title\n\n## Sub\n\n### Subsub\n")
    assert "Title" not in out and "### Sub\n" in out and "#### Subsub" in out
