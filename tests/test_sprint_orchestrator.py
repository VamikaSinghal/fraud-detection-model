"""Regression tests for fixes the sprint orchestrator made after the owning specialist had finished (each test fails
without its fix)."""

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
