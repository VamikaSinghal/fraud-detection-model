"""Orchestrator follow-ups handed over by the sprint's correction agents (security A13, fairness A09, the orch-docs
review, defenses A05 and novelty A17), each pinned here.

- Makefile docker hint: the image fails closed without a key (FRAUD_REQUIRE_API_KEY=1), so the printed run command
  binds to localhost and passes FRAUD_API_KEY (docs/security_audit.md SEC-02).
- .gitignore covers common secret files besides kaggle.json and .env (SEC-13).
- THREAT_MODEL.md states what the API returns and that it has no rate limit, instead of "No raw score returned to end
  customers" (SEC-02, SEC-10), and says the served fingerprint is the decision fingerprint (SEC-07, fixed).
- README.md calls the request log pseudonymous, not privacy-safe (SEC-05, AUD-21).
- reports/safety_evals.md labels the gate's rates in-sample next to the independent corpus (LLM-00), and the
  summary's independent-corpus sentence gives the after-fix all-bad-notes rate too (28%).
- The summary's Segments and Thresholds lines carry the population and out-of-sample results (FAIR-05, FAIR-07,
  FAIR-09, FAIR-10).
- The release gate and the scorecard measure disparity with training-fitted groups, as fairness.py does (AUD-37).
- The A05 decision study's per-type thresholds fall back to the global threshold for a type validation never saw.
- reports/uncertainty.md gives the ensemble's disagreement ratio and the independent audit's verdict on it, instead of
  concluding from a ratio above 3 that spread is "a usable attack signal" (AUD-11: the ratio is a proxy for the score;
  docs/defense_effectiveness_audit.md section 5, A17-07). The golden copies carry the new sentence.
"""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection import config, fairness, release, report, safety_evals, scorecard, uncertainty

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "experiments" / "results" / "a11-architecture" / "golden"
DOCS = ROOT / "docs"


def test_docker_hint_binds_to_localhost_and_passes_an_api_key():
    lines = (ROOT / "Makefile").read_text().splitlines()
    hint = [x for x in lines if "docker run" in x]
    assert hint, "no docker run hint in the Makefile"
    assert all("127.0.0.1:8000:8000" in x and "FRAUD_API_KEY=" in x for x in hint), hint


@pytest.mark.parametrize("name", [".env.local", "server.pem", "api.key", "id_rsa", "id_rsa.pub", "credentials.json",
                                  ".netrc", "kaggle.json", ".env"])
def test_gitignore_covers_common_secret_files(name):
    try:
        r = subprocess.run(["git", "check-ignore", "-q", "--no-index", name], cwd=ROOT, capture_output=True)
    except FileNotFoundError:
        pytest.skip("git not available")
    if r.returncode == 128:
        pytest.skip("not a git checkout")
    assert r.returncode == 0, f"{name} is not ignored"


def test_threat_model_says_what_the_api_returns_and_that_it_has_no_rate_limit():
    tm = (GOLDEN / "THREAT_MODEL.md").read_text()  # equal to threat_model.build() on the frozen artifacts (golden test)
    assert "No raw score returned to end customers" not in tm
    for part in ("the raw probability", "the ensemble spread and the OOD score when those components are loaded",
                 "SHAP reasons on request", "no rate or concurrency limit", "`FRAUD_REQUIRE_API_KEY=1`",
                 "SEC-02, SEC-10"):
        assert part in tm, part


def test_threat_model_says_the_served_fingerprint_is_the_decision_fingerprint():
    tm = (GOLDEN / "THREAT_MODEL.md").read_text()
    assert "tie every decision to a model" not in tm
    assert "serve the decision fingerprint" in tm and "`FRAUD_MODEL_SHA256`" in tm


def test_readme_calls_the_request_log_pseudonymous():
    readme = (ROOT / "README.md").read_text()
    assert "privacy-safe request log" not in readme
    assert "pseudonymous request log" in readme


def _gate_frames():
    gate = pd.DataFrame({"kind": ["adversarial", "faithful"], "variant": ["invented_amount", "evidence_value"],
                         "rejection_rate": [1.0, 0.0], "n": [4, 4]})
    deletion = pd.DataFrame({"k": [1], "drop_top_k": [2.0], "drop_random_k": [0.5], "ratio": [4.0],
                             "method": ["tree"]})
    return gate, deletion


def test_safety_report_labels_the_gate_rates_in_sample(tmp_path):
    gate, deletion = _gate_frames()
    out = tmp_path / "safety_evals.md"
    safety_evals.write_report(gate, deletion, 4, None, path=out)
    text = out.read_text()
    assert f"These rates are {report.GATE_SCOPE}." in text
    assert "real flagged cases" not in text and "4 transactions the model flags in the test split" in text


def test_gate_scope_gives_the_after_fix_rate_for_all_bad_notes():
    assert "15% of all bad notes (28% after the fixes)" in report.GATE_SCOPE
    assert "297/1,074 = 27.7%" in (DOCS / "llm_safety_red_team.md").read_text()


# the figures SEGMENT_SCOPE and THRESHOLD_SCOPE quote, each with the fairness audit's text it rounds
FAIRNESS_FIGURES = {"2.4M-row population": "2.4M rows", "4 of 5 segments (hour band 1.16)": "hour band 1.16",
                    "+40 [23, 57]": "+40.3 [23.2, 57.4]", "(median +28)": "median +27.9",
                    "cheaper in 4 of 25 draws": "cheaper in only 4 of 25 draws", "at most 1% to gain": "(1%)",
                    "1 to 4% across the segments": "could save at most 1 to 4%"}


def test_segment_and_threshold_lines_carry_the_out_of_sample_results():
    audit_text = (DOCS / "fairness_deep_audit.md").read_text()
    scopes = report.SEGMENT_SCOPE + " " + report.THRESHOLD_SCOPE
    for quoted, source in FAIRNESS_FIGURES.items():
        assert quoted in scopes, quoted
        assert source in audit_text, source
    summary = (GOLDEN / "README_summary.md").read_text()
    assert report.SEGMENT_SCOPE in summary and report.THRESHOLD_SCOPE in summary


def test_threshold_scope_is_printed_only_for_a_policy_built_on_type(tmp_path, monkeypatch):
    # its figures are the type segment's; a policy rebuilt with --segment amount_band must not quote them
    shutil.copytree(GOLDEN / "models", tmp_path / "models")
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setattr(config, "RAW_CSV", tmp_path / "no-kaggle-file.csv")
    assert any(report.THRESHOLD_SCOPE in line for line in report.executive_summary())
    path = tmp_path / "models" / "threshold_policy.json"
    pol = json.loads(path.read_text())
    path.write_text(json.dumps({**pol, "segment": "amount_band"}))
    lines = [line for line in report.executive_summary() if line.startswith("**Thresholds.**")]
    assert lines and report.THRESHOLD_SCOPE not in lines[0]


def test_release_gate_measures_disparity_with_training_fitted_groups(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 400
    frame = pd.DataFrame({"amount": rng.lognormal(8, 1.5, n), "oldbalanceOrg": rng.choice([0.0, 1e3, 1e5], n),
                          "type": rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT"], n), "step": rng.integers(1, 700, n),
                          "nameDest": rng.choice(["C1", "M1"], n), config.TARGET: (rng.random(n) < 0.1).astype(int)})
    processed = tmp_path / "processed"
    processed.mkdir()
    train = frame.assign(amount=frame.amount * 3)  # different quintiles from the test frame's own
    train.to_parquet(processed / "train.parquet")
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    seen = {}

    def fake_audit(df, pred, min_group=fairness.MIN_GROUP, edges=None):
        seen["edges"] = edges
        return None, pd.DataFrame({"disparity_ratio": [1.0]})

    monkeypatch.setattr(release, "audit", fake_audit)
    monkeypatch.setattr(release, "recall_under_attack", lambda *a, **k: {"combined": {"recall": 0.0}})
    p = rng.random(n)
    release._measure({"name": "m", "columns": []}, frame, frame[config.TARGET].to_numpy(), p, 0.5, 0)
    assert seen["edges"] == fairness.fit_edges(train)
    assert seen["edges"] != fairness.fit_edges(frame)


def test_train_edges_is_none_without_a_training_split(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)
    assert fairness.train_edges() is None



def test_scorecard_measure_passes_the_edges_it_is_given_to_the_audit(monkeypatch):
    seen = {}

    def fake_audit(df, pred, min_group=fairness.MIN_GROUP, edges=None):
        seen["edges"] = edges
        return None, pd.DataFrame()

    class _Model:
        def predict_proba(self, X):
            p = np.linspace(0, 1, len(X))
            return np.c_[1 - p, p]

    monkeypatch.setattr(scorecard, "audit", fake_audit)
    monkeypatch.setattr(scorecard, "attack", lambda *a, **k: {"auc_fraud": 0.5})
    monkeypatch.setattr(scorecard, "recall_under_attack", lambda *a, **k: {"combined": {"recall": 0.0}})
    monkeypatch.setattr(scorecard, "expected_calibration_error", lambda *a, **k: 0.0)
    monkeypatch.setattr(scorecard, "search", lambda *a, **k: pd.DataFrame({"distance": [1.0], "flipped": [True]}))
    n = 20
    X = pd.DataFrame({"a": np.arange(n, dtype=float)})
    y = pd.Series([0] * 15 + [1] * 5)
    test = pd.DataFrame({"a": X["a"], config.TARGET: y})
    edges = {"amount_band": [1.0, 2.0, 3.0, 4.0], "origin_balance": 5.0}
    scorecard.measure({"name": "m", "columns": ["a"], "model": _Model()}, 0.5, test, test, X, y, X, y, cf_rows=2,
                      edges=edges)
    assert seen["edges"] == edges


def test_scorecard_main_fits_the_groups_on_the_training_split(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n = 300
    frame = pd.DataFrame({"amount": rng.lognormal(8, 1.5, n), "oldbalanceOrg": rng.choice([0.0, 1e3, 1e5], n),
                          config.TARGET: (rng.random(n) < 0.1).astype(int)})
    train, test = frame.assign(amount=frame.amount * 3), frame
    processed, models = tmp_path / "processed", tmp_path / "models"
    processed.mkdir(); models.mkdir()
    train.to_parquet(processed / "train.parquet"); test.to_parquet(processed / "test.parquet")
    (models / "thresholds.json").write_text(json.dumps({"m": {"threshold": 0.5, "val_cost": 1.0}}))
    (models / "metrics_val.json").write_text(json.dumps({"best": "m"}))
    joblib.dump({"name": "m"}, models / "m.joblib")
    monkeypatch.setattr(config, "PROCESSED_DIR", processed)
    monkeypatch.setattr(config, "MODELS_DIR", models)
    monkeypatch.setattr(scorecard, "engineer", lambda df: df)
    monkeypatch.setattr(scorecard, "to_matrix", lambda df: (df.drop(columns=[config.TARGET]), df[config.TARGET]))
    monkeypatch.setattr(sys, "argv", ["fraud-scorecard", "--models", "m"])
    seen = {}

    class _Stop(Exception):
        pass

    def fake_measure(*a, **k):
        seen["edges"] = k.get("edges")
        raise _Stop

    monkeypatch.setattr(scorecard, "measure", fake_measure)
    with pytest.raises(_Stop):
        scorecard.main()
    assert seen["edges"] == fairness.fit_edges(train)
    assert seen["edges"] != fairness.fit_edges(test)


def _decisions():
    path = ROOT / "scripts" / "sprint" / "a05-defenses" / "decisions.py"
    name = "a05_decisions"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_decision_study_gives_an_unseen_type_the_global_threshold():
    got = _decisions().seg_thresholds({"TRANSFER": 0.9}, np.array(["TRANSFER", "DEBIT"]), 0.4)
    assert got.tolist() == [0.9, 0.4]


# ------------------------------------------------------------------------------------- ensemble disagreement (AUD-11)
def _disagreement(ratio: float) -> pd.DataFrame:
    """The groups uncertainty.write_report reads, the `combined` attack's mean spread `ratio` times the legit one."""
    return pd.DataFrame({"group": ["legit", "clean fraud", "combined"], "n": [20_000, 58, 58],
                         "mean_score": [0.002, 0.87, 0.52], "mean_std": [0.001, 0.04, 0.001 * ratio],
                         "share_std_over_0.1": [0.003, 0.14, 0.33]})


@pytest.mark.parametrize("ratio", [80.0, 2.0])
def test_uncertainty_report_gives_the_ratio_and_the_audits_verdict_and_no_conclusion_of_its_own(tmp_path, ratio):
    """The old text called spread "a usable attack signal" above a ratio of 3 and "not a reliable attack signal"
    below it. AUD-11 found the ratio mostly reflects the score, whatever its size, so the report now states the ratio
    and that verdict, in the audit's terms."""
    finding = next(f for f in json.loads((DOCS / "audit_findings.json").read_text())["findings"] if f["id"] == "AUD-11")
    assert "the ratio mostly reflects that attacked frauds get intermediate scores" in finding["problem"]
    assert "adds little information beyond the score itself" in finding["impact"]
    summary = {"k": 5, "model": "hist_gradient_boosting", "single_pr_auc": 0.89, "single_roc_auc": 0.98,
               "ensemble_pr_auc": 0.89, "ensemble_roc_auc": 0.99}
    abst = pd.DataFrame([{"review_rate": 0.001, "std_cutoff": 0.24, "frauds_in_review": 4, "auto_fn": 5,
                          "auto_fp": 19, "auto_cost": 69.0}])
    out = tmp_path / "uncertainty.md"
    uncertainty.write_report(summary, _disagreement(ratio), abst, {}, path=out)
    text = out.read_text()
    assert f"is {ratio:.0f}x the disagreement on legitimate traffic. {uncertainty.SPREAD_VERDICT}\n" in text
    assert "usable attack signal" not in text and "reliable attack signal" not in text
    assert uncertainty.SPREAD_VERDICT.endswith("(audit AUD-11, on the project's synthetic data).")


@pytest.mark.parametrize("name", ["reports/uncertainty.md", "REPORT.md"])
def test_golden_copies_carry_the_disagreement_verdict(name):
    text = (GOLDEN / name).read_text()
    assert f"80x the disagreement on legitimate traffic. {uncertainty.SPREAD_VERDICT}" in text
    assert "usable attack signal" not in text
