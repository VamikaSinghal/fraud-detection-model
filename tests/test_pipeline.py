"""End-to-end smoke test on a tiny synthetic dataset in a temp directory."""

import sys

import pandas as pd
import pytest

from fraud_detection import config, data, evaluate, predict, synth, train


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    for attr in ("RAW_DIR", "PROCESSED_DIR", "MODELS_DIR", "FIGURES_DIR"):
        monkeypatch.setattr(config, attr, tmp_path / attr.lower())
    monkeypatch.setattr(config, "RESULTS_PATH", tmp_path / "results.md")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    raw = tmp_path / "raw.csv"
    synth.generate(rows=6000, fraud_rate=0.02, seed=1).to_csv(raw, index=False)
    return tmp_path, raw


def test_full_pipeline(workspace, monkeypatch):
    tmp, raw = workspace
    monkeypatch.setattr(sys, "argv", ["data", "--input", str(raw)])
    data.main()
    assert (config.PROCESSED_DIR / "test.parquet").exists()

    monkeypatch.setattr(sys, "argv", ["train", "--models", "logistic_regression", "hist_gradient_boosting"])
    train.main()
    assert (config.MODELS_DIR / "best.joblib").exists()

    monkeypatch.setattr(sys, "argv", ["evaluate"])
    evaluate.main()
    results = config.RESULTS_PATH.read_text()
    assert "hist_gradient_boosting" in results and "logistic_regression" in results
    assert (config.FIGURES_DIR / "pr_curve.png").exists()

    out = tmp / "scored.csv"
    monkeypatch.setattr(sys, "argv", ["predict", str(raw), str(out)])
    predict.main()
    scored = pd.read_csv(out)
    assert {"fraud_probability", "is_fraud_pred"} <= set(scored.columns)
    # the synthetic fraud pattern is easy; the booster should catch most of it
    recall = scored.loc[scored.isFraud == 1, "is_fraud_pred"].mean()
    assert recall > 0.7


def test_tune_threshold_prefers_recall_when_fn_is_costly():
    import numpy as np

    y = np.array([0] * 90 + [1] * 10)
    p = np.concatenate([np.linspace(0.0, 0.6, 90), np.linspace(0.4, 1.0, 10)])
    thr, _ = evaluate.tune_threshold(y, p, c_fn=10, c_fp=1)
    assert ((p >= thr) & (y == 1)).sum() == 10  # all frauds caught
