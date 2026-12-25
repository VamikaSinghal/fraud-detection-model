"""Regression tests for fixes the sprint orchestrator made after the owning specialist had finished (each test fails
without its fix)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import config, scorecard, threat_model


class _Model:
    def predict_proba(self, X):
        p = np.linspace(0, 1, len(X))
        return np.c_[1 - p, p]


def test_scorecard_asks_the_membership_attack_for_no_bootstrap(monkeypatch):
    # privacy.attack draws 500 bootstrap replicates unless told otherwise; the scorecard keeps only the point AUC
    # (which does not depend on n_boot: the intervals use their own random stream), so it must ask for none.
    seen = {}

    def fake_attack(*args, **kwargs):
        seen.update(kwargs)
        return {"auc_fraud": 0.5}

    monkeypatch.setattr(scorecard, "attack", fake_attack)
    monkeypatch.setattr(scorecard, "recall_under_attack", lambda *a, **k: {"combined": {"recall": 0.0}})
    monkeypatch.setattr(scorecard, "expected_calibration_error", lambda *a, **k: 0.0)
    monkeypatch.setattr(scorecard, "audit", lambda *a, **k: (None, pd.DataFrame()))
    monkeypatch.setattr(scorecard, "search", lambda *a, **k: pd.DataFrame({"distance": [1.0], "flipped": [True]}))
    n = 20
    X = pd.DataFrame({"a": np.arange(n, dtype=float)})
    y = pd.Series([0] * 15 + [1] * 5)
    test = pd.DataFrame({"a": X["a"], config.TARGET: y})
    out = scorecard.measure({"name": "m", "columns": ["a"], "model": _Model()}, 0.5, test, test, X, y, X, y, cf_rows=2)
    assert out["mi_auc_fraud"] == 0.5
    assert seen.get("n_boot") == 0


def test_threat_model_does_not_call_the_request_log_free_of_identifiers():
    # The privacy audit (P-12) re-identified 97.7% of 300 logged rows from their features alone, and a caller-chosen
    # request id can carry an account id, so the log is no privacy mitigation.
    section = threat_model._privacy(None)
    text = " ".join(section["mitigations"]) + " " + section["residual"]
    assert "never identifiers" not in text
    assert "not anonymous" in section["residual"]


def _builder():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "sprint" / "orchestrator" / "build_sprint_results.py"
    spec = importlib.util.spec_from_file_location("build_sprint_results", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sprint_results_report_the_corrected_findings_next_to_the_original_report(tmp_path, monkeypatch):
    """The results file must state each finding as it stands after verification and correction (the digest of the
    final document), and keep the specialist's pre-verification report apart, labelled as such."""
    b = _builder()
    reports, digests = tmp_path / "agent_reports", tmp_path / "digests"
    reports.mkdir()
    digests.mkdir()
    (reports / "a99-x.report.json").write_text(json.dumps({"discoveries": [
        {"id": "X-1", "title": "t", "severity": "HIGH", "status": "statistically convincing", "new": True}],
        "claims_invalidated": ["original wording"]}))
    (digests / "a99-x.json").write_text(json.dumps({"summary": "s", "findings": [
        {"id": "X-1", "title": "t", "severity": "MEDIUM", "verification": "partially_confirmed", "new": True}],
        "invalidated": [{"claim": "corrected wording"}]}))
    monkeypatch.setattr(b, "REPORTS", reports)
    monkeypatch.setattr(b, "DIGESTS", digests)
    monkeypatch.setattr(b, "git", lambda *a: "")
    entry = b.agent_entry("A99", "a99-x", "role", "docs/none.md")
    assert entry["final"]["available"] is True
    assert entry["final"]["findings"][0]["severity"] == "MEDIUM"
    assert entry["final"]["claims_invalidated"] == [{"claim": "corrected wording"}]
    assert entry["findings"][0]["severity"] == "HIGH"
    assert "before independent verification" in entry["original_report_note"]
    missing = b.agent_entry("A98", "a98-none", "role", "docs/none.md")
    assert missing["final"]["available"] is False and missing["final"]["findings"] == []


def test_sprint_results_count_a_finished_document_without_a_structured_report_as_completed(tmp_path, monkeypatch):
    """A12 and A20 committed their documents but stopped at a usage limit before returning a structured report; their
    documents were then verified, corrected and digested. The results file must count that work as completed and say
    that no structured report exists, and must not count an agent whose document does not exist."""
    b = _builder()
    reports, digests = tmp_path / "agent_reports", tmp_path / "digests"
    reports.mkdir()
    digests.mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "done.md").write_text("final document")
    (digests / "a97-done.json").write_text(json.dumps({"summary": "s", "findings": []}))
    (digests / "a96-nodoc.json").write_text(json.dumps({"summary": "s", "findings": []}))
    (reports / "a97-done.fix.json").write_text(json.dumps({"tests_status": "707 passed"}))
    monkeypatch.setattr(b, "ROOT", tmp_path)
    monkeypatch.setattr(b, "REPORTS", reports)
    monkeypatch.setattr(b, "DIGESTS", digests)
    monkeypatch.setattr(b, "git", lambda *a: "")
    done = b.agent_entry("A97", "a97-done", "role", "docs/done.md")
    assert done["completed"] is True and done["structured_report"] is False
    assert done["fix_tests_status"] == "707 passed"
    nodoc = b.agent_entry("A96", "a96-nodoc", "role", "docs/missing.md")
    assert nodoc["completed"] is False
