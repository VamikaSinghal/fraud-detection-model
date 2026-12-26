"""Integration fix orch-c7: benchmark conclusion C7 ("PR-AUC is stable across seeds, sd < 0.02") is decided by a
chi-square 95% interval for the standard deviation over seeds, not by the point sd (STAT-06 in
docs/statistical_reliability_audit.md, section 5.6 and P5; A17-04 in docs/research_novelty_audit.md).

The old rule was "holds if sd < 0.02, else contradicted" on three seeds. Three seeds give an interval from 0.52 to
6.28 times the sample sd, so the published real-data verdict (ulb_creditcard, sd 0.0213, interval [0.011, 0.134]) is
'inconclusive'. With fewer than five seeds a verdict other than 'inconclusive' needs an interval that excludes 0.02;
more seeds narrow the interval until the same spread is decided.
"""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from fraud_detection import config
from fraud_detection.benchmark import report, runner

# Paths are fixed at import: the session fixture trained_workspace (conftest.py) points config.ROOT at a temporary
# workspace for every test that runs after it, so config.ROOT read inside a test may not be the repository.
RESULTS = config.ROOT / "benchmarks" / "results" / "benchmark-v1"
WITHIN = RESULTS / "within.json"
CONFIG = config.ROOT / "benchmarks" / "configs" / "benchmark.toml"
COMMITTED_REPORT = config.ROOT / "reports" / "benchmark_datasets.md"
C1 = "C1 random split overstates PR-AUC vs temporal"
C7 = "C7 PR-AUC is stable across seeds (sd < 0.02)"
needs_v1 = pytest.mark.skipif(not WITHIN.exists(), reason="benchmark-v1 results not present")


def _frame(pr_aucs) -> pd.DataFrame:
    """within.json-shaped rows for one dataset's temporal split, native features, one row per seed; only seed 0
    carries the bootstrap intervals, as in a real run."""
    rows = []
    for seed, pr in enumerate(pr_aucs):
        first = seed == 0
        rows.append({"dataset": "toy", "nature": "real-anonymized", "split": "temporal", "featureset": "native",
                     "seed": seed, "pr_auc": pr, "pr_auc_ci95": [pr - 0.09, pr + 0.08] if first else None,
                     "brier_raw": 0.0016, "brier_cal": 0.0005, "ece_raw": 0.014, "ece_cal": 0.0003,
                     "cost_at_0.5": 222.0, "cost": 228.0, "risk_at_1.00": 0.0007, "risk_at_0.95": 0.0004,
                     "pr_auc_test_early": 0.83, "pr_auc_test_late": 0.64,
                     "brier_delta_ci95": [-0.0011, -0.0009] if first else None,
                     "cost_delta_ci95": [-29.0, 73.0] if first else None,
                     "risk_delta_ci95": [-0.0006, -0.0003] if first else None,
                     "late_minus_early_ci95": [-0.43, 0.03] if first else None})
    return pd.DataFrame(rows)


def _with_sd(sd: float, n: int) -> np.ndarray:
    """n PR-AUC values whose sample sd (ddof 1) is exactly sd."""
    z = np.linspace(-1.0, 1.0, n)
    return 0.5 + sd * z / np.std(z, ddof=1)


def _c7(pr_aucs) -> tuple[str, str]:
    c = report.conclusions(_frame(pr_aucs)).set_index("conclusion")
    return c.loc[C7, "verdict"], c.loc[C7, "value"]


# ------------------------------------------------------------------------------------------------ the interval
def test_sd_interval_is_the_chi_square_interval_of_a_normal_sd():
    s, lo, hi = report.sd_interval(_with_sd(0.0213, 3))
    assert s == pytest.approx(0.0213)
    assert lo == pytest.approx(0.0213 * np.sqrt(2 / st.chi2.ppf(0.975, 2)))
    assert hi == pytest.approx(0.0213 * np.sqrt(2 / st.chi2.ppf(0.025, 2)))
    assert report.sd_interval_factors(3) == pytest.approx((0.5207, 6.2847), abs=1e-4)  # a factor of twelve
    assert report.sd_interval([0.7, np.nan, 0.74]) == pytest.approx(report.sd_interval([0.7, 0.74]))
    assert report.sd_interval([0.7]) is None and report.sd_interval([0.7, np.nan]) is None


@pytest.mark.parametrize("n", [3, 5])
def test_sd_interval_covers_the_true_sd_95_percent_of_the_time(n):
    """Under the normal model the interval misses the true sd 2.5% of the time on each side."""
    sigma, draws = 0.02, 40_000
    s = np.random.default_rng(n).normal(0.75, sigma, size=(draws, n)).std(axis=1, ddof=1)
    f_lo, f_hi = report.sd_interval_factors(n)
    below, above = np.mean(s * f_hi < sigma), np.mean(s * f_lo > sigma)  # SE of each rate about 0.0008
    assert abs(below - 0.025) < 0.004 and abs(above - 0.025) < 0.004


# ------------------------------------------------------------------------------------------------ the verdict
@pytest.mark.parametrize("sd, expected", [
    (0.0213, "inconclusive"),  # ULB's spread: the old rule said contradicted; the interval [0.011, 0.134] contains 0.02
    (0.0150, "inconclusive"),  # under 0.02, which the old rule called holds; the interval reaches 0.094
    (0.0514, "contradicted"),  # synthetic_paysim's spread: the whole interval [0.027, 0.323] is above 0.02
    (0.0031, "holds"),  # baf_base's spread: the whole interval [0.0016, 0.0195] is below 0.02
])
def test_c7_verdict_on_three_seeds_comes_from_the_interval(sd, expected):
    values = _with_sd(sd, 3)
    verdict, value = _c7(values)
    _, lo, hi = report.sd_interval(values)
    assert verdict == expected
    assert value == f"sd {sd:.4f} over 3 seeds, 95% CI [{lo:.4f}, {hi:.4f}]"


@pytest.mark.parametrize("n", [2, 3, 4])
def test_with_fewer_than_five_seeds_only_an_interval_excluding_the_bound_decides(n):
    f_lo, f_hi = report.sd_interval_factors(n)
    for sd in (0.012, 0.018, 0.022, 0.03):  # point sds on both sides of 0.02, all with intervals containing it
        assert _c7(_with_sd(sd, n))[0] == "inconclusive", sd
    assert _c7(_with_sd(0.9 * report.SD_BOUND / f_hi, n))[0] == "holds"  # whole interval below 0.02
    assert _c7(_with_sd(1.1 * report.SD_BOUND / f_lo, n))[0] == "contradicted"  # whole interval above 0.02


def test_more_seeds_decide_what_three_cannot():
    assert _c7(_with_sd(0.012, 3))[0] == "inconclusive"
    assert _c7(_with_sd(0.012, 30))[0] == "holds"  # interval [0.0096, 0.0161]
    assert _c7(_with_sd(0.030, 3))[0] == "inconclusive"
    assert _c7(_with_sd(0.030, 30))[0] == "contradicted"  # interval [0.0239, 0.0403]


def test_one_seed_has_no_spread_to_estimate():
    assert _c7([0.75]) == ("n/a", "1 seed: no spread to estimate")
    assert "n/a" in report.c7_note(1)


def test_c7_note_names_the_five_seed_minimum_only_below_it():
    """The statistics audit asks for C7's interval over at least 5 seeds (P5); benchmark-v1 has 3. Below 5 the note
    says so and gives the narrower interval 5 seeds would give; from 5 seeds on it does not."""
    assert report.MIN_SEEDS == 5
    assert report.sd_interval_factors(5) == pytest.approx((0.5991, 2.8736), abs=1e-4)
    for n in (2, 3, 4):
        note = report.c7_note(n)
        assert "asks for at least 5 seeds" in note and "from 0.60 to 2.87 times the sample sd" in note, n
    assert "from 0.52 to 6.28 times the sample sd, so C7 holds" in report.c7_note(3)
    for n in (5, 10):
        assert "asks for" not in report.c7_note(n), n


# ------------------------------------------------------------------------------------------------ benchmark-v1
@needs_v1
def test_benchmark_v1_c7_verdict_on_every_dataset_and_c1_unchanged():
    within = pd.DataFrame(json.loads(WITHIN.read_text()))
    c = report.conclusions(within).set_index(["dataset", "conclusion"])
    expected = {"ulb_creditcard": ("inconclusive", "sd 0.0213 over 3 seeds, 95% CI [0.0111, 0.1337]"),
                "synthetic_paysim": ("contradicted", "sd 0.0514 over 3 seeds, 95% CI [0.0268, 0.3233]"),
                "baf_base": ("holds", "sd 0.0031 over 3 seeds, 95% CI [0.0016, 0.0197]"),
                "handbook_sim": ("holds", "sd 0.0009 over 3 seeds, 95% CI [0.0005, 0.0055]")}
    for ds, (verdict, value) in expected.items():
        assert (c.loc[(ds, C7), "verdict"], c.loc[(ds, C7), "value"]) == (verdict, value), ds
    c1 = c.xs(C1, level="conclusion").verdict
    assert len(c1) == 4 and (c1 == "inconclusive").all()  # C1 untouched; 'inconclusive' stands for baf_base


@needs_v1
def test_benchmark_v1_report_states_the_c7_rule_and_intervals(tmp_path):
    lines = report.datasets_report(RESULTS, tmp_path / "benchmark_datasets.md").read_text().splitlines()
    row = next(ln for ln in lines if ln.startswith(f"| {C7} |"))
    assert "**inconclusive**: sd 0.0213 over 3 seeds, 95% CI [0.0111, 0.1337]" in row
    assert "**contradicted**: sd 0.0514 over 3 seeds, 95% CI [0.0268, 0.3233]" in row
    bullet = next(ln for ln in lines if ln.startswith("- **PR-AUC is stable across seeds"))
    for part in ("holds on 2", "contradicted on 1", "inconclusive on 1", "On real data: inconclusive."):
        assert part in bullet
    assert report.c7_note(3) in lines and "from 0.52 to 6.28 times the sample sd" in report.c7_note(3)


@needs_v1
def test_committed_report_carries_the_regenerated_c7_lines(tmp_path):
    """reports/benchmark_datasets.md is not rebuilt by the central regeneration, so the committed file must already hold
    the C7 row, the C7 note and the C7 summary bullet exactly as the report command writes them from benchmark-v1."""
    def c7_lines(text):
        return [ln for ln in text.splitlines()
                if ln.startswith((f"| {C7} |", "C7 is decided", "- **PR-AUC is stable across seeds"))]
    fresh = c7_lines(report.datasets_report(RESULTS, tmp_path / "benchmark_datasets.md").read_text())
    assert len(fresh) == 3
    assert c7_lines(COMMITTED_REPORT.read_text()) == fresh


@needs_v1
def test_c7_note_describes_how_the_runner_uses_seeds():
    """The note says the seeds change only the model's random state and every seed is scored on the same test set."""
    assert "seeds change only the model's random state and every seed is scored on the same test set" in (
        report.c7_note(3))
    cfg = runner.load_config(CONFIG)
    p0, p1 = runner.make_model(cfg, 0).get_params(), runner.make_model(cfg, 1).get_params()
    assert {k for k in p0 if p0[k] != p1[k]} == {"random_state"}
    within = pd.DataFrame(json.loads(WITHIN.read_text()))
    ran = within[within.pr_auc.notna()].groupby(["dataset", "split", "featureset"])
    assert (ran.n.nunique() == 1).all() and (ran.frauds.nunique() == 1).all() and (ran.seed.nunique() == 3).all()
    assert runner.split_spec("random", {}).seed == 0  # the random split is frozen, not drawn per seed
