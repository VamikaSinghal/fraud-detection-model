"""Regression tests for the seeded SHAP summary figure (REP-17 of docs/reproducibility_audit.md), fixed at the sprint's
integration stage: `explain.global_figures` hands `shap.summary_plot` a new generator seeded from its `seed` argument.
Without one, shap shuffles the dots and breaks ties in their placement with numpy's unseeded global generator, and
`reports/figures/shap_summary.png` was a different file on every run.

`test_sprint_repro.py::test_shap_summary_figure_is_the_same_file_on_every_run` compares two fresh processes, which
cannot tell a generator made for each call from one made once per process. These two tests can: two calls in one
process, with the global generator moved on in between, write the same file, and each call's generator starts where
`np.random.default_rng(seed)` starts. Both fail without the fix. Tiny synthetic data (the session's trained workspace).
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from fraud_detection import config, explain

pytestmark = pytest.mark.skipif(not explain.HAS_SHAP, reason="shap is not installed")


def _model():
    return joblib.load(config.MODELS_DIR / "hist_gradient_boosting.joblib")


def test_two_calls_in_one_process_write_the_same_shap_summary_figure(trained_workspace, tmp_path, monkeypatch):
    bundle = _model()
    plt.close("all")  # shap draws on the current figure: one another test left open would end up in the file
    written = []
    for name in ("first", "second"):
        np.random.random(3)  # move numpy's global generator on; the figure must not depend on it
        monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / name)
        explain.global_figures(bundle, n=300)
        written.append((tmp_path / name / "shap_summary.png").read_bytes())
    assert written[0] == written[1]


def test_summary_plot_gets_a_new_generator_seeded_from_the_seed_argument(trained_workspace, tmp_path, monkeypatch):
    real, states = explain.shap.summary_plot, []

    def spy(*args, rng=None, **kwargs):
        # the state the plot starts from; shap passes any `rng` that is not None through np.random.default_rng
        states.append(None if rng is None else np.random.default_rng(rng).bit_generator.state)
        return real(*args, rng=rng, **kwargs)

    monkeypatch.setattr(explain.shap, "summary_plot", spy)
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path)
    bundle = _model()
    for _ in range(2):  # twice: a generator shared between calls would not start from the seed the second time
        explain.global_figures(bundle, n=300, seed=7)  # not config.SEED, so the seed must come from the argument
    assert config.SEED != 7
    assert states == [np.random.default_rng(7).bit_generator.state] * 2
