"""End-to-end smoke test on a tiny synthetic dataset in a temp directory."""

import sys

import pandas as pd

from fraud_detection import config, evaluate, predict


def test_full_pipeline(trained_workspace, monkeypatch):
    tmp, raw = trained_workspace
    assert (config.PROCESSED_DIR / "test.parquet").exists()
    assert (config.MODELS_DIR / "best.joblib").exists()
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
