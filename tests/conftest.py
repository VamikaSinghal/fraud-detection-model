import sys

import pytest

from fraud_detection import config, data, evaluate, synth, train


@pytest.fixture(scope="session")
def trained_workspace(tmp_path_factory):
    """Tiny synthetic dataset, splits, two trained models and evaluation, built once per test session."""
    tmp_path = tmp_path_factory.mktemp("workspace")
    mp = pytest.MonkeyPatch()
    for attr in ("RAW_DIR", "PROCESSED_DIR", "MODELS_DIR", "FIGURES_DIR"):
        mp.setattr(config, attr, tmp_path / attr.lower())
    mp.setattr(config, "RESULTS_PATH", tmp_path / "results.md")
    mp.setattr(config, "ROOT", tmp_path)
    raw = tmp_path / "raw.csv"
    synth.generate(rows=6000, fraud_rate=0.02, seed=1).to_csv(raw, index=False)
    mp.setattr(sys, "argv", ["data", "--input", str(raw)])
    data.main()
    mp.setattr(sys, "argv", ["train", "--models", "logistic_regression", "hist_gradient_boosting"])
    train.main()
    mp.setattr(sys, "argv", ["evaluate"])
    evaluate.main()
    yield tmp_path, raw
    mp.undo()
