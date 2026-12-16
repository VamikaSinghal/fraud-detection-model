"""Regression tests for statistics bugs found in the a03-statistics sprint audit.

The one bug fixed in this sprint (confidence.py, STAT-11) gets an ordinary test that fails without the fix. Bugs in
files this sprint does not own get a strict expected-failure test, so they start failing loudly on the day they are
fixed (STAT-06, benchmark C7).

The strict expected-failure test for benchmark C1 on baf_base was withdrawn after the independent verification:
it asserted that the verdict should be 'contradicted', and that conclusion was refuted (the gap does not survive
Holm or Benjamini-Hochberg across the four C1 tests, the two test sets differ in fraud prevalence, and ROC-AUC points
the other way). An ordinary test now pins that evidence instead.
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
def test_benchmark_c1_baf_base_gap_is_not_evidence_that_temporal_beats_random():
    """STAT-05 as corrected after the independent verification. C1 decides by whether two 95% intervals overlap, a
    test at about alpha 0.006; a z-test of the difference gives baf_base p ~ 0.013. That alone does not make the
    published 'inconclusive' wrong: the gap fails Holm and BH across the four C1 tests, the temporal test set has a
    higher fraud prevalence (PR-AUC rises with prevalence) while the prevalence-free ROC-AUC favours the random
    split, and the benchmark's three seeds are scored on the same two test sets."""
    from fraud_detection.benchmark import runner

    within = pd.DataFrame(json.loads(WITHIN.read_text()))
    nat = within[(within.featureset == "native") & within.pr_auc.notna()]
    p = {}
    for ds, g in nat.groupby("dataset", sort=False):
        r0, t0 = (g[(g.split == s) & (g.seed == g.seed.min())] for s in ("random", "temporal"))
        (rl, rh), (tl, th) = r0.pr_auc_ci95.iloc[0], t0.pr_auc_ci95.iloc[0]
        se = np.hypot((rh - rl) / (2 * stats.Z975), (th - tl) / (2 * stats.Z975))
        p[ds] = 2 * st.norm.sf(abs(r0.pr_auc.iloc[0] - t0.pr_auc.iloc[0]) / se)
    assert 2 * st.norm.sf(stats.Z975 * np.sqrt(2)) < 0.006  # the non-overlap rule for equal widths
    assert len(p) == 4 and p["baf_base"] < 0.05  # nominally significant on its own...
    assert min(stats.holm(list(p.values()))) > 0.05  # ...but not after Holm across the four C1 tests
    assert (stats.benjamini_hochberg(list(p.values())) > 0.05).all()  # ...nor after Benjamini-Hochberg
    baf = nat[nat.dataset == "baf_base"]
    r, t = (baf[baf.split == s].sort_values("seed") for s in ("random", "temporal"))
    assert len(r) == len(t) == 3
    assert (t.prevalence.to_numpy() > r.prevalence.to_numpy()).all()  # about 1.40% vs 1.10% fraud
    assert (r.roc_auc.to_numpy() > t.roc_auc.to_numpy()).all()  # the prevalence-free metric favours random
    assert runner.split_spec("random", {}).seed == 0  # frozen random split: seeds change only the model
    assert r.n.nunique() == t.n.nunique() == 1 and r.frauds.nunique() == t.frauds.nunique() == 1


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
