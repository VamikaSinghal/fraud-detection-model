"""Tests for fraud_detection.stats (sprint a03-statistics).

Two kinds of test: exactness against a reference implementation (scikit-learn, brute-force leave-one-out, hand
computations) and Monte-Carlo or exact coverage on distributions whose answer is known. Every random test is seeded,
so the realised numbers are fixed; the bounds are set from the known theory, not tuned to the realisation.
"""

import numpy as np
import pytest
from scipy import stats as st
from sklearn.metrics import average_precision_score

from fraud_detection import stats


def _tied_sample(rng, n, rate, lift=0.35, decimals=2):
    y = (rng.random(n) < rate).astype(int)
    y[:2] = [1, 0]
    s = np.round(rng.random(n) * 0.5 + lift * y, decimals)  # rounding creates many ties, including mixed ones
    return y, s


# ------------------------------------------------------------------------------------------------ exactness
def test_ranked_scores_match_sklearn_on_resampled_rows():
    rng = np.random.default_rng(0)
    y, s = _tied_sample(rng, 1500, 0.05)
    rs = stats.RankedScores(y, s)
    assert rs.average_precision() == pytest.approx(average_precision_score(y, s), abs=1e-12)
    for _ in range(10):
        idx = rng.integers(0, len(y), len(y))
        w = np.bincount(idx, minlength=len(y))
        yi, si = y[idx], s[idx]
        assert rs.average_precision(w) == pytest.approx(average_precision_score(yi, si), abs=1e-12)
        assert rs.recall_at(0.6, w) == pytest.approx((si[yi == 1] >= 0.6).mean(), abs=1e-12)
        assert rs.precision_at(0.6, w) == pytest.approx(yi[si >= 0.6].mean(), abs=1e-12)
        assert rs.fpr_at(0.6, w) == pytest.approx((si[yi == 0] >= 0.6).mean(), abs=1e-12)
    W = np.vstack([np.bincount(rng.integers(0, len(y), len(y)), minlength=len(y)) for _ in range(4)])
    many = rs.average_precision(W)
    assert many.shape == (4,) and all(many[i] == pytest.approx(rs.average_precision(W[i]), abs=1e-14)
                                      for i in range(4))


def test_cell_bootstrap_metrics_equal_reference_for_any_weights_and_are_paired():
    rng = np.random.default_rng(1)
    y, s1 = _tied_sample(rng, 2500, 0.03)
    s2 = np.round(0.6 * s1 + 0.4 * rng.random(len(y)), 2)
    cb = stats.CellBootstrap(y, [s1, s2], [0.6, 0.5])
    refs = [(stats.RankedScores(y, s1), 0.6), (stats.RankedScores(y, s2), 0.5)]
    assert cb.n_cells < 0.5 * cb.n_neg  # the point of the cells: far fewer than rows
    for _ in range(10):
        w = rng.poisson(1.0, len(y)).astype(float)  # any non-negative weights, not only bootstrap counts
        got = cb.metrics(*cb.aggregate(w))
        for m, (r, t) in zip(got, refs, strict=True):
            assert m["pr_auc"][0] == pytest.approx(r.average_precision(w), abs=1e-12)
            assert m["recall"][0] == pytest.approx(r.recall_at(t, w), abs=1e-12)
            assert m["precision"][0] == pytest.approx(r.precision_at(t, w), abs=1e-12)
            assert m["fpr"][0] == pytest.approx(r.fpr_at(t, w), abs=1e-12)
    # identical models give an identically zero paired difference in every resample
    same = stats.CellBootstrap(y, [s1, s1], [0.6, 0.6])
    a, b = same.metrics(*same.sample(rng, 50))
    assert np.abs(a["pr_auc"] - b["pr_auc"]).max() == 0 and np.abs(a["recall"] - b["recall"]).max() == 0


def test_cell_bootstrap_draws_have_bootstrap_moments():
    rng = np.random.default_rng(2)
    y, s = _tied_sample(rng, 800, 0.05)
    cb = stats.CellBootstrap(y, [s], [0.6])
    pw, nc = cb.sample(rng, 4000)
    assert np.allclose(pw.sum(axis=1) + nc.sum(axis=1), len(y))  # every resample has n rows
    assert abs(pw.mean() - 1) < 0.02 and abs(pw.var() - (1 - 1 / len(y))) < 0.05  # Binomial(n, 1/n) per row
    assert np.allclose(nc.mean(axis=0), cb.cell_sizes, rtol=0.1, atol=0.5)
    pw_s, nc_s = cb.sample(rng, 200, stratified=True)
    assert (pw_s.sum(axis=1) == cb.n_pos).all() and (nc_s.sum(axis=1) == cb.n_neg).all()


def test_bootstrap_weights_reproduce_the_project_resamples():
    """Row weights consume the generator like confidence.bootstrap, so its intervals can be reproduced exactly."""
    from fraud_detection import confidence

    rng = np.random.default_rng(3)
    y, s = _tied_sample(rng, 1200, 0.04)
    project = confidence.bootstrap(y, s, 0.6, n_boot=25, seed=11)
    gen = np.random.default_rng(11)
    rs = stats.RankedScores(y, s)
    ours = [rs.average_precision(stats.bootstrap_weights(len(y), gen)) for _ in range(25)]
    assert np.allclose(project.pr_auc.to_numpy(), ours, atol=1e-12)
    w = stats.bootstrap_weights(len(y), np.random.default_rng(0), strata=y)
    assert w.sum() == len(y) and w[y == 1].sum() == y.sum()


def test_jackknife_average_precision_matches_brute_force():
    rng = np.random.default_rng(4)
    y, s = _tied_sample(rng, 250, 0.1, decimals=1)
    vals, counts = stats.jackknife_average_precision(y, s)
    brute = np.array([average_precision_score(np.delete(y, i), np.delete(s, i)) for i in range(len(y))])
    assert counts.sum() == len(y)
    assert np.allclose(np.sort(np.repeat(vals, counts.astype(int))), np.sort(brute), atol=1e-12)
    v, c = stats.jackknife_proportion(53, 58)
    assert np.allclose(v, [52 / 57, 53 / 57]) and list(c) == [53, 5]


def test_counts_summary_gives_population_ap():
    rng = np.random.default_rng(5)
    y, s = _tied_sample(rng, 3000, 0.02)
    half = len(y) // 2
    merged = stats.merge_score_counts(stats.score_counts(y[:half], s[:half]), stats.score_counts(y[half:], s[half:]))
    assert stats.average_precision_from_counts(*merged) == pytest.approx(average_precision_score(y, s), abs=1e-12)


# ------------------------------------------------------------------------------------------------ intervals
def test_binomial_intervals_known_values_and_exact_coverage():
    lo, hi = stats.wilson_interval(53, 58)
    assert lo == pytest.approx(0.8139, abs=1e-3) and hi == pytest.approx(0.9626, abs=1e-3)
    lo, hi = stats.clopper_pearson_interval(53, 58)
    assert lo == pytest.approx(0.8099, abs=1e-3) and hi == pytest.approx(0.9714, abs=1e-3)
    assert stats.clopper_pearson_interval(0, 6) == (0.0, pytest.approx(0.4593, abs=1e-3))
    # exact coverage over a grid of true proportions, n = 58 as on the test split
    n, k = 58, np.arange(59)
    wil = np.array([stats.wilson_interval(int(i), n) for i in k])
    cp = np.array([stats.clopper_pearson_interval(int(i), n) for i in k])

    def coverage(ci, p):
        return float(st.binom.pmf(k, n, p)[(ci[:, 0] <= p) & (p <= ci[:, 1])].sum())

    grid = np.linspace(0.05, 0.95, 181)
    cov_cp = np.array([coverage(cp, p) for p in grid])
    cov_w = np.array([coverage(wil, p) for p in grid])
    assert cov_cp.min() >= 0.95  # Clopper-Pearson is never below nominal
    assert abs(cov_w.mean() - 0.95) < 0.01  # Wilson is close to nominal on average


def test_percentile_and_bca_coverage_on_known_distributions():
    """Coverage by simulation: the mean of a normal sample (near nominal) and the plug-in variance, a biased,
    skewed statistic. There the percentile interval misses mostly on one side (the truth lies above it); BCa's bias
    and acceleration corrections are known to move the interval up and balance the two tails."""
    rng = np.random.default_rng(6)
    reps, n, B = 300, 25, 400
    hits, miss = 0, {"pct_lo": 0, "pct_hi": 0, "bca_lo": 0, "bca_hi": 0}
    for _ in range(reps):
        x = rng.normal(0.0, 1.0, n)
        idx = rng.integers(0, n, (B, n))
        bm, bv = x[idx].mean(axis=1), x[idx].var(axis=1)
        lo, hi = stats.percentile_interval(bm)
        hits += lo <= 0.0 <= hi
        lo, hi = stats.percentile_interval(bv)
        miss["pct_lo"] += 1.0 < lo
        miss["pct_hi"] += 1.0 > hi
        jack = np.array([np.delete(x, i).var() for i in range(n)])
        lo, hi = stats.bca_interval(x.var(), bv, jack)
        miss["bca_lo"] += 1.0 < lo
        miss["bca_hi"] += 1.0 > hi
    rate = {k: v / reps for k, v in miss.items()}
    assert 0.90 <= hits / reps <= 0.98
    assert rate["pct_hi"] > 0.10  # nominal is 0.025 per tail: the percentile interval sits too low
    assert rate["pct_hi"] - rate["bca_hi"] > 0.03
    assert abs(rate["bca_hi"] - rate["bca_lo"]) < abs(rate["pct_hi"] - rate["pct_lo"])


def test_cell_bootstrap_percentile_interval_covers_binormal_ap():
    """58 positives, binormal scores with a known population AP: the row-bootstrap percentile interval covers it at
    about the nominal rate. (On the project's model the same procedure is checked against fresh data in the audit.)"""
    rng = np.random.default_rng(7)
    mu, n_pos, n_neg = 3.0, 58, 5000
    t = np.linspace(-8, mu + 8, 200001)
    tpr, fpr = st.norm.sf(t - mu), st.norm.sf(t)
    pi = n_pos / (n_pos + n_neg)
    truth = float(np.trapezoid(pi * tpr / (pi * tpr + (1 - pi) * fpr) * st.norm.pdf(t - mu), t))
    reps, hits = 150, 0
    for _ in range(reps):
        s = np.r_[rng.normal(mu, 1, n_pos), rng.normal(0, 1, n_neg)]
        y = np.r_[np.ones(n_pos), np.zeros(n_neg)]
        cb = stats.CellBootstrap(y, [s])
        lo, hi = stats.percentile_interval(cb.metrics(*cb.sample(rng, 500))[0]["pr_auc"])
        hits += lo <= truth <= hi
    assert 0.88 <= hits / reps <= 0.99


# ------------------------------------------------------------------------------------------------ tests, multiplicity
def test_mcnemar_and_bootstrap_p_values():
    assert stats.mcnemar_exact(6, 0) == pytest.approx(2 * 0.5 ** 6)
    assert stats.mcnemar_exact(8, 2) == pytest.approx(2 * 56 / 1024)
    assert stats.mcnemar_exact(0, 0) == 1.0 and stats.mcnemar_exact(3, 3) == 1.0
    assert stats.bootstrap_p_value(np.full(999, 0.5)) == pytest.approx(2 / 1000)
    assert stats.bootstrap_p_value(np.r_[-np.ones(500), np.ones(500)]) == 1.0
    assert stats.p_from_interval(0.0, -1, 1) == pytest.approx(1.0)
    assert stats.p_from_interval(1.96, 0.0, 3.92) == pytest.approx(0.05, abs=1e-3)


def test_holm_and_bh_known_values_and_error_control():
    p = [0.01, 0.04, 0.03, 0.005]
    assert np.allclose(stats.holm(p), [0.03, 0.06, 0.06, 0.02])
    assert np.allclose(stats.benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])
    rng = np.random.default_rng(8)
    null = rng.random((4000, 10))  # ten true nulls per family
    fwer = np.mean([(stats.holm(row) <= 0.05).any() for row in null])
    assert fwer <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 4000)
    # BH controls the false discovery rate when some hypotheses are false
    fdp = []
    for _ in range(2000):
        pv = np.r_[rng.random(8), st.norm.sf(rng.normal(3.0, 1.0, 4))]
        rej = stats.benjamini_hochberg(pv) <= 0.05
        fdp.append(rej[:8].sum() / max(rej.sum(), 1))
    assert np.mean(fdp) <= 0.05 + 3 * np.std(fdp) / np.sqrt(len(fdp))


# ------------------------------------------------------------------------------------------------ power
def test_power_and_minimum_detectable_effects():
    se = 0.03
    assert stats.power_normal(stats.mde_normal(se), se) == pytest.approx(0.8, abs=1e-3)
    assert stats.power_normal(0.0, se) == pytest.approx(0.05, abs=1e-9)
    assert stats.mcnemar_power(58, 0.05, 0.05) <= 0.05  # the exact test is conservative under the null
    assert stats.mcnemar_power(58, 0.20, 0.0) > 0.95
    gen = np.random.default_rng(10)
    mc = np.mean([stats.mcnemar_exact(*gen.multinomial(58, [0.12, 0.02, 0.86])[:2]) <= 0.05 for _ in range(1000)])
    assert stats.mcnemar_power(58, 0.12, 0.02) == pytest.approx(mc, abs=0.045)
    mde = stats.mde_mcnemar(58, 0.25)
    assert 0.0 < mde <= 0.25 and stats.mcnemar_power(58, (0.25 + mde) / 2, (0.25 - mde) / 2) >= 0.8
    # with 58 pairs and 10% discordance (about 6 discordant frauds) no difference reaches 80% power
    assert np.isnan(stats.mde_mcnemar(58, 0.10))


def test_nested_variance_components_recover_known_values():
    rng = np.random.default_rng(9)
    a, b, c = 40, 6, 6
    top, mid, bot = 0.02, 0.03, 0.01
    v = (rng.normal(0, top, (a, 1, 1)) + rng.normal(0, mid, (a, b, 1)) + rng.normal(0, bot, (a, b, c)))
    out = stats.nested_variance_components(v)
    comp = out["components"]
    assert out["df"] == {"top": a - 1, "middle": a * (b - 1), "bottom": a * b * (c - 1)}
    assert comp["bottom"] == pytest.approx(bot ** 2, rel=0.1)
    assert comp["middle"] == pytest.approx(mid ** 2, rel=0.2)
    assert comp["top"] == pytest.approx(top ** 2, rel=0.5)
    with pytest.raises(ValueError):
        stats.nested_variance_components(np.zeros((3, 3)))
