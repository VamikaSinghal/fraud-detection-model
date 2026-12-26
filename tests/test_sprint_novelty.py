"""Sprint A17 (research novelty audit): tests for the two re-analyses in docs/research_novelty_audit.md.

N1 (scripts/sprint/a17-novelty/calibration_by_construction.py) asks whether benchmark conclusion C3 ("isotonic
calibration improves Brier on every dataset") follows from training with class_weight="balanced". These tests pin
the two pieces of that argument that do not need the benchmark data: the prior-shift correction undoes class
weighting (checked on a well-specified logistic model, where the theory is exact up to sampling error), and C6's
risk reduction can be predicted from calibrated probabilities without labels.

N2 (scripts/sprint/a17-novelty/seed_stability_uncertainty.py) asks whether C7 ("PR-AUC is stable across seeds")
has the evidence behind its verdicts. The strict expected-failure test pins the verdict rule in
src/fraud_detection/benchmark/report.py, which this branch does not own.

The summary-table tests (scripts/sprint/a17-novelty/summarize.py) pin the corrections made after independent
verification: the tables must show what isotonic regression does for the pre-specified unweighted comparators B and
B2 (not only the post-hoc B3), how B2's raw probabilities compare with the calibrated benchmark model (not only
B3's), which contrasts are significant on one seed only, the C5 runs where tuning is ahead, and the N1b gap in log
loss as well as Brier. One more test checks that the document copies the generated N1 tables.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from fraud_detection.benchmark import metrics, report

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts" / "sprint" / "a17-novelty"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"a17_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


calib = _load("calibration_by_construction")
seeds = _load("seed_stability_uncertainty")
mi = _load("mi_low_fpr")
summ = _load("summarize")


# ------------------------------------------------------------------------------------------------ N1 helpers
def test_prior_correction_inverts_class_weighting_exactly():
    p = np.array([1e-6, 1e-4, 0.01, 0.2, 0.5, 0.9, 0.999])
    r = 473.7  # n0 / n1 of the ULB temporal training partition
    q = r * p / (r * p + 1 - p)  # what a model fitted with weights w1 / w0 = r estimates
    np.testing.assert_allclose(calib.prior_correct(q, r), p, rtol=1e-9)
    assert np.all(np.diff(calib.prior_correct(np.sort(q), r)) > 0)  # monotone: ranking metrics unchanged


def test_prior_correction_recovers_an_unweighted_logistic_model():
    """For a correctly specified logistic model, balanced class weights shift the intercept by log(n0 / n1); the
    label-free correction should give back probabilities as good as the unweighted fit, and far better than the
    raw weighted scores."""
    rng = np.random.default_rng(0)
    n = 40_000
    x = rng.normal(size=(n, 2))
    logit = -6.0 + 1.5 * x[:, 0] - 1.0 * x[:, 1]
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    weighted = LogisticRegression(class_weight="balanced", C=1e6, max_iter=2000).fit(x, y)
    plain = LogisticRegression(C=1e6, max_iter=2000).fit(x, y)
    r = (y == 0).sum() / (y == 1).sum()
    q = weighted.predict_proba(x)[:, 1]
    corrected = calib.prior_correct(q, r)
    brier = {name: float(np.mean((v - y) ** 2)) for name, v in
             (("raw", q), ("corrected", corrected), ("plain", plain.predict_proba(x)[:, 1]))}
    assert brier["raw"] > 5 * brier["plain"]
    assert abs(brier["corrected"] - brier["plain"]) < 0.02 * brier["plain"]
    assert abs(corrected.mean() - y.mean()) < 0.1 * y.mean()


def test_expected_selective_risk_matches_observed_risk_on_calibrated_scores():
    """If scores are calibrated, metrics.selective's risk reduction is predictable without labels."""
    rng = np.random.default_rng(1)
    p = np.concatenate([rng.beta(0.3, 60.0, 195_000), rng.beta(5.0, 1.0, 5_000)])
    y = (rng.random(len(p)) < p).astype(int)
    t = 1 / 11
    observed = metrics.selective(y, p, t, (1.0, 0.95))
    predicted = calib.expected_selective_risk(p, t)
    for c in ("risk_at_1.00", "risk_at_0.95"):
        assert abs(observed[c] - predicted[c]) < 0.1 * predicted[c]
    d_obs = observed["risk_at_0.95"] - observed["risk_at_1.00"]
    d_pred = predicted["risk_at_0.95"] - predicted["risk_at_1.00"]
    assert d_pred < 0 and d_obs < 0 and abs(d_obs - d_pred) < 0.25 * abs(d_pred)


def test_paired_bootstrap_is_paired():
    rng = np.random.default_rng(2)
    a = rng.random(500)
    out = calib.paired_bootstrap({"a": a, "b": a.copy(), "c": a + 0.1}, {"same": ("a", "b"), "shift": ("c", "a")},
                                 n_boot=200, seed=0)
    assert out["same"]["ci95"] == [0.0, 0.0] and not out["same"]["excludes_zero"]
    assert out["shift"]["ci95"][0] == pytest.approx(0.1) and out["shift"]["excludes_zero"]


# ------------------------------------------------------------------------------------------------ N1 summary tables
def test_significance_counts_count_intervals_that_exclude_zero():
    toy = {"1": {"paired_bootstrap": {"k": {"delta": -1.0, "ci95": [-2.0, 0.5], "excludes_zero": False}}},
           "0": {"paired_bootstrap": {"k": {"delta": -1.0, "ci95": [-2.0, -0.5], "excludes_zero": True}}}}
    assert summ.n_sig(toy, "k") == "1 of 2"
    runs = {"a": {"meta": {}, "seeds": toy}, "b": {"meta": {}, "seeds": {"0": toy["0"]}}}
    assert summ.significance_counts(runs, ["k"]) == {"k": (2, 3)}
    assert summ.ci_sig(toy["0"]["paired_bootstrap"]["k"], fmt="+.1f") == "-1.0 [-2.0, -0.5] *"
    assert summ.ci_sig(toy["1"]["paired_bootstrap"]["k"], fmt="+.1f") == "-1.0 [-2.0, +0.5]"


def test_unweighted_table_shows_isotonic_for_the_prespecified_comparators():
    """Independent verification: isotonic regression improves Brier for B and B2, the pre-specified unweighted
    comparators, on every dataset and seed; the table used to show only the post-hoc B3."""
    table = "\n".join(summ.unweighted_rows(summ.load_n1()))
    assert "| B isotonic - raw [95% CI] | B2 isotonic - raw [95% CI] |" in table
    assert "-0.000110 [-0.000228, -0.000006] (3 of 3)" in table  # ulb_creditcard, B2, seed 0
    assert "-0.000143 [-0.000185, -0.000103] (1 of 1)" in table  # handbook_sim, B


def test_per_run_table_shows_which_contrasts_hold_on_one_seed_only():
    """'B3's raw Brier beats the calibrated benchmark model on ULB' holds on seed 0 only; isotonic regression beyond
    the label-free correction, and on B and B2, holds in every run, and so does B2's raw Brier being above the
    calibrated benchmark model's."""
    rows = summ.per_run_rows(summ.load_n1())
    ulb = [r for r in rows if r.startswith("| `ulb_creditcard`")]
    last = [r.rstrip(" |").rsplit("|", 1)[-1].strip() for r in ulb]
    assert [cell.endswith("*") for cell in last] == [True, False, False]
    assert rows[-1] == "| runs excluding zero | | 8 of 8 | 8 of 8 | 8 of 8 | 8 of 8 | 2 of 8 | 5 of 8 |"


def test_unweighted_tables_show_the_prespecified_raw_model_against_the_calibrated_benchmark():
    """The tables showed only the post-hoc B3's 'raw minus benchmark calibrated', which favours B3 on ULB seed 0. The
    pre-specified B2's version of the same contrast is recorded too, and its raw Brier is higher than the benchmark
    model's after isotonic regression in every run (second correction pass)."""
    runs = summ.load_n1()
    table = "\n".join(summ.unweighted_rows(runs))
    assert "| B2 isotonic - raw [95% CI] | B2 raw - A isotonic [95% CI] |" in table
    assert "+0.000449 [+0.000247, +0.000666] (3 of 3)" in table  # ulb_creditcard, seed 0
    assert "+0.001473 [+0.001190, +0.001762] (3 of 3)" in table  # synthetic_paysim, seed 0
    header = summ.per_run_rows(runs)[0]
    assert "| B2 isotonic - raw [95% CI] | B2 raw - A isotonic [95% CI] | B3 isotonic - raw [95% CI] |" in header


def test_document_copies_the_generated_n1_tables():
    """docs/research_novelty_audit.md section 5.1 copies the N1 tables that summarize.py writes. A row the script
    prints but the document lacks means the document was not updated after the tables were corrected."""
    doc = (REPO / "docs" / "research_novelty_audit.md").read_text()
    runs = summ.load_n1()
    for rows in (summ.c3_rows(runs), summ.unweighted_rows(runs), summ.per_run_rows(runs), summ.c5_rows(runs),
                 summ.c5_per_seed_rows(runs), summ.c6_rows(runs)):
        missing = [r for r in rows if r not in doc]
        assert not missing, missing


def test_c5_per_seed_table_shows_the_runs_where_tuning_is_ahead():
    rows = "\n".join(summ.c5_per_seed_rows(summ.load_n1()))
    assert "| `handbook_sim` | 0 | 0.847 | 8780 | 8851 | +71 [-14, +149] |" in rows
    assert "| `synthetic_paysim` | 0 | 0.963 | 121 | 144 | +23 [-8, +61] |" in rows
    assert "| `ulb_creditcard` | 1 | 0.790 | 201 | 216 | +15 [-16, +57] |" in rows
    assert "| `synthetic_paysim` | 1 | 0.984 | 137 | 104 | -33 [-76, -1] * |" in rows


def test_n1b_gap_is_reported_for_log_loss_as_well_as_brier():
    """'The unweighted refit is as good as the served model after isotonic regression' rests on Brier; in log loss
    the point estimate favours the served isotonic model by about a fifth of the isotonic gain."""
    r = json.loads((REPO / "experiments" / "results" / "a17-novelty" / "main_pipeline_calibration.json").read_text())
    line = summ.n1b_gap_line(r)
    assert "brier +0.01 [-0.18, +0.19]" in line and "logloss +0.21 [-0.08, +0.57]" in line


# ------------------------------------------------------------------------------------------------ N3 helper
def test_tpr_at_low_fpr():
    member = np.r_[np.ones(4), np.zeros(4)]
    perfect = np.r_[[5.0, 6, 7, 8], [1.0, 2, 3, 4]]
    assert mi.tpr_at_fpr(member, perfect)["tpr_at_fpr_0"] == 1.0
    tied = np.r_[[1.0, 1, 1, 9], [1.0, 1, 1, 1]]  # only one member beats every non-member
    assert mi.tpr_at_fpr(member, tied)["tpr_at_fpr_0"] == 0.25
    rng = np.random.default_rng(3)
    noise = mi.tpr_at_fpr(np.r_[np.ones(20_000), np.zeros(20_000)], rng.random(40_000))
    assert abs(noise["tpr_at_fpr_0.05"] - 0.05) < 0.01  # no signal: TPR equals FPR


# ------------------------------------------------------------------------------------------------ N2: C7 verdicts
def test_three_seed_sd_interval_is_wide():
    lo, hi = seeds.sd_interval(1.0, 3)
    assert lo == pytest.approx(0.5207, abs=1e-3) and hi == pytest.approx(6.2847, abs=1e-3)
    assert seeds.interval_verdict(*seeds.sd_interval(0.0213, 3)) == "inconclusive"
    assert seeds.interval_verdict(*seeds.sd_interval(0.0514, 3)) == "contradicted"
    assert seeds.point_verdict(0.0213) == "contradicted"


def test_published_real_data_c7_sd_is_consistent_with_the_threshold():
    """The README's 'contradicted on the real data' rests on sd 0.0213 over 3 seeds; its interval contains 0.02."""
    w = pd.read_json(REPO / "benchmarks" / "results" / "benchmark-v1" / "within.json")
    g = w[(w.dataset == "ulb_creditcard") & (w.split == "temporal") & (w.featureset == "native")]
    s = float(g.pr_auc.std(ddof=1))
    assert len(g) == 3 and s == pytest.approx(0.0213, abs=5e-4)
    lo, hi = seeds.sd_interval(s, len(g))
    assert lo < 0.02 < hi


def _within_frame(pr_aucs) -> pd.DataFrame:
    rows = []
    for seed, pr in enumerate(pr_aucs):
        rows.append({"dataset": "toy", "nature": "real-anonymized", "split": "temporal", "featureset": "native",
                     "seed": seed, "pr_auc": pr, "pr_auc_ci95": [pr - 0.09, pr + 0.08] if seed == 0 else None,
                     "brier_raw": 0.0016, "brier_cal": 0.0005, "ece_raw": 0.014, "ece_cal": 0.0003,
                     "cost_at_0.5": 222.0, "cost": 228.0, "risk_at_1.00": 0.0007, "risk_at_0.95": 0.0004,
                     "pr_auc_test_early": 0.83, "pr_auc_test_late": 0.64,
                     "brier_delta_ci95": [-0.0011, -0.0009] if seed == 0 else None,
                     "cost_delta_ci95": [-29.0, 73.0] if seed == 0 else None,
                     "risk_delta_ci95": [-0.0006, -0.0003] if seed == 0 else None,
                     "late_minus_early_ci95": [-0.43, 0.03] if seed == 0 else None})
    return pd.DataFrame(rows)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a17-novelty: benchmark C7 compares a 3-seed point sd with 0.02 and ignores its "
                          "uncertainty (src/fraud_detection/benchmark/report.py:126-129); the 95% interval for "
                          "sd 0.021 over 3 seeds is [0.011, 0.13], so the verdict should be inconclusive")
def test_c7_verdict_reflects_seed_uncertainty():
    frame = _within_frame([0.745, 0.768, 0.787])  # sd 0.021, like the published ULB temporal run
    res = report.conclusions(frame)
    verdict = res[res.conclusion.str.startswith("C7")].verdict.iloc[0]
    assert verdict == "inconclusive"
