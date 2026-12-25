"""Orchestrator follow-ups handed over by the sprint's correction agents (security A13, fairness A09, the orch-docs
review), each pinned here.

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
"""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_detection import config, fairness, release, report, safety_evals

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
    for part in ("the raw and calibrated probabilities", "the ensemble spread", "the OOD score", "SHAP reasons",
                 "no rate or concurrency limit", "`FRAUD_REQUIRE_API_KEY=1`", "SEC-02, SEC-10"):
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
                    "cheaper in 4 of 25 draws": "cheaper in only 4 of 25 draws", "at most 1% to gain": "(1%)"}


def test_segment_and_threshold_lines_carry_the_out_of_sample_results():
    audit_text = (DOCS / "fairness_deep_audit.md").read_text()
    scopes = report.SEGMENT_SCOPE + " " + report.THRESHOLD_SCOPE
    for quoted, source in FAIRNESS_FIGURES.items():
        assert quoted in scopes, quoted
        assert source in audit_text, source
    summary = (GOLDEN / "README_summary.md").read_text()
    assert report.SEGMENT_SCOPE in summary and report.THRESHOLD_SCOPE in summary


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
