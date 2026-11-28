"""Regression tests for statistics bugs found in the a03-statistics sprint audit.

Fixed bugs (confidence.py, release.py) get an ordinary test that fails without the fix. Bugs in files this sprint
does not own get a strict expected-failure test, so they start failing loudly on the day they are fixed.
"""

import json
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from fraud_detection import config, stats

WITHIN = config.ROOT / "benchmarks" / "results" / "benchmark-v1" / "within.json"


def _benchmark_conclusions():
    from fraud_detection.benchmark import report

    within = pd.DataFrame(json.loads(WITHIN.read_text()))
    return within, report.conclusions(within).set_index(["dataset", "conclusion"]).verdict


C1 = "C1 random split overstates PR-AUC vs temporal"
C7 = "C7 PR-AUC is stable across seeds (sd < 0.02)"


@pytest.mark.skipif(not WITHIN.exists(), reason="benchmark-v1 results not present")
@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "SPRINT-a03-statistics: benchmark C1 is decided by whether two 95% intervals overlap (about alpha 0.006, "
    "benchmark/report.py _unpaired). On baf_base a z-test of the difference (SE from the two interval widths) gives "
    "p ~ 0.01 with temporal > random on all three seeds, so the verdict should be 'contradicted', not 'inconclusive'."))
def test_benchmark_c1_verdict_uses_a_test_of_the_difference():
    within, verdict = _benchmark_conclusions()
    g = within[(within.dataset == "baf_base") & (within.featureset == "native") & (within.seed == 0)]
    (rl, rh), (tl, th) = (g[g.split == s].pr_auc_ci95.iloc[0] for s in ("random", "temporal"))
    d = g[g.split == "random"].pr_auc.iloc[0] - g[g.split == "temporal"].pr_auc.iloc[0]
    se = np.hypot((rh - rl) / (2 * stats.Z975), (th - tl) / (2 * stats.Z975))
    assert 2 * st.norm.sf(abs(d) / se) < 0.05 and d < 0  # the difference test is decisive...
    assert verdict[("baf_base", C1)] == "contradicted"  # ...and the published verdict should say so


@pytest.mark.skipif(not WITHIN.exists(), reason="benchmark-v1 results not present")
@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "SPRINT-a03-statistics: benchmark C7 compares a 3-seed sample SD with 0.02 without an interval. On "
    "ulb_creditcard sd = 0.0213 and its chi-square 95% interval is about [0.011, 0.134], so 'contradicted' (and the "
    "README's 'PR-AUC is not stable across seeds on the real data') is not supported; the verdict should be "
    "'inconclusive'."))
def test_benchmark_c7_verdict_accounts_for_three_seed_uncertainty():
    within, verdict = _benchmark_conclusions()
    tt = within[(within.dataset == "ulb_creditcard") & (within.featureset == "native")
                & (within.split == "temporal")].pr_auc.to_numpy()
    s, k = np.std(tt, ddof=1), len(tt) - 1
    lo, hi = s * np.sqrt(k / st.chi2.ppf(0.975, k)), s * np.sqrt(k / st.chi2.ppf(0.025, k))
    assert lo < 0.02 < hi  # three seeds cannot tell sd 0.0213 from 0.02...
    assert verdict[("ulb_creditcard", C7)] == "inconclusive"  # ...so neither should the verdict


def test_confidence_report_states_the_resample_count_actually_used(trained_workspace, monkeypatch, tmp_path):
    """confidence.md said '300 bootstrap resamples' whatever --boot was (it printed the module constant)."""
    from fraud_detection import confidence

    model = config.MODELS_DIR / "best.joblib"
    out_models = tmp_path / "models"
    out_models.mkdir()
    monkeypatch.setattr(config, "MODELS_DIR", out_models)
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "figures")
    report = trained_workspace[0] / "sprint_a03_confidence.md"  # inside config.ROOT, which main() prints relative to
    monkeypatch.setattr(confidence, "CONFIDENCE_PATH", report)
    monkeypatch.setattr(sys, "argv", ["confidence", "--model", str(model), "--boot", "37", "--no-seeds"])
    confidence.main()
    text = report.read_text()
    assert "37 bootstrap resamples" in text
    assert f"{confidence.B} bootstrap resamples" not in text
    assert joblib.load(model)["name"]  # the shared workspace model was only read
