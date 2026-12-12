"""Sprint a19-calibration: regression tests for three fixes in calibration.py and tests that pin the properties the
calibration study (docs/calibration_research.md, scripts/sprint/a19-calibration/) relies on.

Fixes (each test fails on the code before the fix):
- CAL-B1: selective_table scored an unrounded review band and main() stored the rounded one.
- CAL-B2: decide() auto-allowed a NaN probability.
- CAL-B3: the report printed fraud counts as floats ("29.0 test frauds").

Properties:
- isotonic 'p >= c_fp / (c_fn + c_fp)' is the cost-minimising threshold of the calibration set itself (so the
  calibrated 'Bayes' rule and evaluate.tune_threshold are one rule when fitted on the same rows);
- isotonic gives exactly zero probability to everything below its lowest positive, parametric maps never do;
- the parametric calibrators recover known maps, the label-free prior correction inverts class weighting, the
  label-shift correction and EM recover a shifted prior;
- the study's metric helpers (cluster sums, compression, oracle cost, slope) compute what they say.

All data here is synthetic and tiny; no test trains a model.
"""

import importlib.util
import sys

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from fraud_detection import calibration, config
from fraud_detection.evaluate import tune_threshold

SCRIPTS = config.ROOT / "scripts" / "sprint" / "a19-calibration"


def _load(name: str):
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(f"a19_{name}", SCRIPTS / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod  # dataclasses look the module up while the class body runs
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.remove(str(SCRIPTS))


lib = _load("lib")


def _scores(n=40_000, rate=0.004, seed=0, a=1.0, b=0.0):
    """Raw scores s of a 'class-weighted' model whose true probability is expit(a * logit(s) + b)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < rate).astype(int)
    z = np.where(y == 1, rng.normal(3.0, 2.0, n), rng.normal(-5.0, 1.5, n))
    s = expit(z)
    if a != 1.0 or b != 0.0:  # redraw labels from the stated map so that it is the truth
        y = (rng.random(n) < expit(a * z + b)).astype(int)
    return s, y


# ------------------------------------------------------------------------------------------------ fixes
def test_cal_b1_selective_table_scores_the_band_it_names():
    """CAL-B1. Every row of the table must describe the rule decide() applies with that row's (lo, hi): main()
    stores those two numbers as the deployed band. Before the fix the masks used the unrounded bounds, so rows
    between a bound and its four-decimal rounding were counted on the wrong side (which side depends on the
    digit; the probabilities below sit on both sides of every candidate bound)."""
    t = calibration.cost_threshold()
    rng = np.random.default_rng(1)
    # probabilities concentrated around each candidate bound, on both sides of its four-decimal rounding
    bounds = np.array([t * f for f in (1, 0.75, 0.5, 0.25, 0.1, 0.02, 2, 4, 8)] + [0.5, 0.7, 0.9])
    p = np.clip(np.concatenate([bnd + rng.uniform(-6e-5, 6e-5, 400) for bnd in bounds]), 0, 1)
    y = (rng.random(len(p)) < 0.3).astype(int)
    table = calibration.selective_table(y, p, t)
    for row in table.itertuples():
        d = calibration.decide(p, t, (row.lo, row.hi))
        assert row.review_rate == pytest.approx(float(np.mean(d == "review")), abs=1e-12), (row.lo, row.hi)
        assert row.auto_fn == int(np.sum((d == "legit") & (y == 1)))
        assert row.auto_fp == int(np.sum((d == "fraud") & (y == 0)))
        assert row.frauds_in_review == int(np.sum((d == "review") & (y == 1)))


def test_cal_b1_high_cost_ratio_band_is_not_silently_widened():
    """CAL-B1 at a 1000:1 cost ratio: the candidate lower bound t * 0.02 = 0.00002 is stored as 0.0. The table
    must then report the review rate of the band [0, hi) that would be deployed (here: everything below hi), not
    the rate of the unrounded band, so that a review budget can reject it."""
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1.9e-5, 20_000)  # all below t * 0.02: an honest [0.00002, hi) band reviews nothing
    y = np.zeros(len(p), dtype=int)
    t = calibration.cost_threshold(1000.0, 1.0)
    table = calibration.selective_table(y, p, t, c_fn=1000.0, c_fp=1.0)
    zero_lo = table[table.lo == 0.0]
    assert len(zero_lo) and (zero_lo.review_rate == 1.0).all()
    chosen = calibration.choose_band(table, review_budget=0.005)
    assert float(np.mean(calibration.decide(p, t, (chosen.lo, chosen.hi)) == "review")) <= 0.005


def test_cal_b2_decide_does_not_auto_allow_an_undefined_probability():
    """CAL-B2. NaN compares False with everything, so decide() returned 'legit' for it."""
    out = calibration.decide(np.array([np.nan, 0.0, 0.05, 0.95]), 1 / 11, (0.0091, 0.9))
    assert list(out) == ["review", "legit", "review", "fraud"]


def test_cal_b3_report_prints_counts_as_integers(tmp_path):
    """CAL-B3. 'it contains 29.0 test frauds' and '| 30.0 | 2.0 | 0.0 |' in reports/calibration.md."""
    s, y = _scores(seed=3)
    t = calibration.cost_threshold()
    table = calibration.selective_table(y, s, t)
    chosen = calibration.choose_band(table, 0.01)
    path = tmp_path / "calibration.md"
    calibration.write_report({"brier_raw": 0.1, "brier_cal": 0.05, "ece_raw": 0.1, "ece_cal": 0.01}, t, chosen,
                             table, path=path)
    text = path.read_text()
    assert f"contains {int(chosen.frauds_in_review)} test frauds" in text
    rows = [ln for ln in text.splitlines() if ln.startswith("| 0.")]
    assert rows
    for ln in rows:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        assert all(c.isdigit() for c in cells[3:6]), ln  # frauds in review, auto FN, auto FP


# ------------------------------------------------------------------------------------------------ properties
@pytest.mark.parametrize("seed", range(6))
def test_isotonic_bayes_rule_is_the_cost_tuned_threshold_of_its_own_calibration_set(seed):
    """The pool-adjacent-violators solution's level set {p >= t} minimises c_fn * FN + c_fp * FP over all upper
    sets of the score, for every t at once. So on the rows it was fitted on, 'isotonic p >= 1/11' costs exactly
    what evaluate.tune_threshold's best threshold costs: the calibrated rule is the validation-tuned raw
    threshold in other words, with the same sampling noise, not an independent, more principled rule."""
    s, y = _scores(n=20_000, rate=0.01, seed=seed)
    iso = calibration.fit_calibrator(s, y)
    t = calibration.cost_threshold()
    flagged = iso.predict(s) >= t
    cost_iso = config.COST_FALSE_NEGATIVE * np.sum((y == 1) & ~flagged) + config.COST_FALSE_POSITIVE * np.sum(
        (y == 0) & flagged)
    _, cost_tuned = tune_threshold(y, s)
    assert cost_iso == pytest.approx(cost_tuned)


def test_isotonic_gives_zero_probability_below_its_lowest_positive_and_parametric_maps_do_not():
    s, y = _scores(seed=4)
    lowest_fraud = s[y == 1].min()
    probe = np.array([lowest_fraud * 0.5, lowest_fraud * 0.9])
    cals = lib.fit_all(s, y, (int((y == 0).sum()), int((y == 1).sum())))
    assert (cals["isotonic"].predict(probe) == 0).all()
    for m in ("prior", "bias", "platt", "beta"):
        assert (cals[m].predict(probe) > 0).all(), m


def test_zero_fraud_part_of_the_log_loss_is_what_the_clip_charges_for_exact_zeros():
    """The document separates isotonic's log loss into the frauds it maps to exactly 0 (priced at the clip) and
    the rest; this pins that arithmetic to the log loss the study computes."""
    s, y = _scores(seed=4)
    fit_rows = np.arange(len(s)) < 4_000  # a small calibration set, so some of the other frauds fall below the map
    p = lib.fit("isotonic", s[fit_rows], y[fit_rows]).predict(s[~fit_rows])
    ye = y[~fit_rows]
    zero = (ye == 1) & (p == 0)
    assert zero.sum() > 0
    draw = np.zeros(len(p), dtype=int)
    full = lib.summarise(lib.per_draw_sums(p, ye, draw, 1))
    part = lib.zero_fraud_logloss(full["share_frauds_p0"], fraud_rate=ye.mean())
    rest = lib.summarise(lib.per_draw_sums(p[~zero], ye[~zero], draw[~zero], 1))["logloss"] * (~zero).sum() / len(p)
    assert full["logloss"] - part == pytest.approx(rest)
    # the part is set by the clip alone: pricing a zero at 1e-3 instead of 1e-6 halves it
    assert lib.zero_fraud_logloss(0.015, eps=1e-3) == pytest.approx(lib.zero_fraud_logloss(0.015) / 2)


def test_parametric_calibrators_recover_a_known_map():
    a, b = 0.7, -4.0
    s, y = _scores(n=400_000, seed=5, a=a, b=b)
    truth = expit(a * lib.logit(s) + b)
    platt = lib.fit("platt", s, y)
    assert platt.params["a"] == pytest.approx(a, rel=0.05) and platt.params["b"] == pytest.approx(b, abs=0.15)
    beta = lib.fit("beta", s, y)  # beta with a == b is Platt on the logit
    assert beta.params["a"] == pytest.approx(a, rel=0.1) and beta.params["b"] == pytest.approx(a, rel=0.1)
    for c in (platt, beta):
        assert np.mean((c.predict(s) - truth) ** 2) < 1e-5
    # one-parameter maps: temperature is right only when the level is already right, bias only when the slope is
    s2, y2 = _scores(n=400_000, seed=6, a=1.0, b=-3.0)
    assert lib.fit("bias", s2, y2).params["b"] == pytest.approx(-3.0, abs=0.1)
    s3, y3 = _scores(n=400_000, seed=7, a=0.5, b=0.0)
    assert lib.fit("temperature", s3, y3).params["T"] == pytest.approx(2.0, rel=0.05)


def test_platt_stays_finite_on_a_separable_calibration_set():
    """Ten frauds all scored above every legitimate row: an unsmoothed logistic fit diverges."""
    s = np.r_[np.linspace(0.001, 0.2, 5_000), np.linspace(0.9, 0.99, 10)]
    y = np.r_[np.zeros(5_000, dtype=int), np.ones(10, dtype=int)]
    for m in ("platt", "beta", "bias", "temperature"):
        c = lib.fit(m, s, y)
        assert all(np.isfinite(v) and abs(v) < 1e3 for v in c.params.values()), (m, c.params)
        p = c.predict(np.array([0.5, 0.95]))
        assert 0 < p[0] < p[1] < 1


def test_prior_calibrator_inverts_balanced_class_weights():
    n0, n1 = 209_727, 273
    p = np.array([1e-6, 1e-4, 0.01, 0.3, 0.9])
    r = n0 / n1
    q = r * p / (r * p + 1 - p)  # what a model fitted with balanced weights estimates
    np.testing.assert_allclose(lib.fit("prior", q, np.zeros(5, dtype=int), (n0, n1)).predict(q), p, rtol=1e-9)


def test_prior_shift_and_em_recover_a_new_prevalence():
    rng = np.random.default_rng(8)
    n, pi = 400_000, 0.002
    z = np.where(rng.random(n) < pi, rng.normal(2.0, 1.0, n), rng.normal(-2.0, 1.0, n))
    like = np.exp(4.0 * z)  # density ratio fraud / legit for these two unit-variance normals
    p_cal = pi * like / (pi * like + 1 - pi)  # exactly calibrated at prevalence pi
    for k in (0.5, 5.0, 10.0):
        pi_new = k * pi / (k * pi + 1 - pi)
        y = (rng.random(n) < pi_new).astype(int)
        z2 = np.where(y == 1, rng.normal(2.0, 1.0, n), rng.normal(-2.0, 1.0, n))
        like2 = np.exp(4.0 * z2)
        stale = pi * like2 / (pi * like2 + 1 - pi)
        est = lib.em_prior(stale, pi)
        assert est == pytest.approx(pi_new, rel=0.08), k
        fixed = lib.prior_shift(stale, (pi_new / (1 - pi_new)) / (pi / (1 - pi)))
        assert fixed.sum() == pytest.approx(y.sum(), rel=0.08)
        assert abs(stale.sum() / y.sum() - 1) > 0.2  # the stale probabilities miss the new level
    assert np.array_equal(lib.prior_shift(np.array([0.0, 1.0]), 7.0), np.array([0.0, 1.0]))  # fixed points
    assert p_cal.mean() == pytest.approx(pi, rel=0.05)


def test_raw_cut_is_the_score_at_which_the_calibrated_rule_switches():
    s, y = _scores(seed=9)
    for m in ("platt", "beta", "isotonic"):
        c = lib.fit(m, s, y)
        cut = c.raw_cut(1 / 11)
        assert c.predict(np.array([cut]))[0] >= 1 / 11
        below = s[s < cut]
        assert (c.predict(below) < 1 / 11 + 1e-9).mean() > 0.999, m


def test_cluster_sums_reproduce_plain_metrics_and_the_bootstrap_reweights_draws():
    s, y = _scores(n=30_000, rate=0.02, seed=10)
    draw = np.repeat(np.arange(6), 5_000)
    sums = lib.per_draw_sums(s, y, draw, 6)
    est = lib.summarise(sums)
    assert est["brier"] == pytest.approx(np.mean((s - y) ** 2))
    flagged = s >= lib.T_BAYES
    cost = config.COST_FALSE_NEGATIVE * np.sum((y == 1) & ~flagged) + config.COST_FALSE_POSITIVE * np.sum(
        (y == 0) & flagged)
    assert est["cost_per_45k"] == pytest.approx(cost / len(y) * 45_000)
    assert est["expected_over_observed"] == pytest.approx(s.sum() / y.sum())
    only_first = lib.summarise(sums, np.array([6.0, 0, 0, 0, 0, 0]))
    assert only_first["brier"] == pytest.approx(np.mean((s[:5_000] - y[:5_000]) ** 2))
    W = lib.boot_weights(6, 50, 0)
    assert W.shape == (50, 6) and (W.sum(axis=1) == 6).all()


def test_compression_preserves_the_sums_the_study_reports():
    s, y = _scores(n=200_000, seed=11)
    es, ey, ew = lib.compress(s, y, cut=0.05, n_bins=2000)  # about 90% of these legitimate scores are below 0.05
    assert ew.sum() == len(s) and ey.sum() == y.sum() and len(es) < len(s) / 3
    for m in ("platt", "isotonic"):
        c = lib.fit(m, s, y)
        exact = lib.summarise(lib.per_draw_sums(c.predict(s), y, np.zeros(len(s), dtype=np.int64), 1))
        approx = lib.weighted_metrics(c.predict(es), ey, ew)
        for k in ("brier", "logloss", "cost_per_45k", "expected_over_observed", "mean_p_fraud"):
            assert approx[k] == pytest.approx(exact[k], rel=1e-3), (m, k)


def test_oracle_cost_is_the_minimum_over_thresholds():
    s, y = _scores(n=20_000, rate=0.01, seed=12)
    best, thr = lib.oracle_cost(s, y)
    _, cost_tuned = tune_threshold(y, s)
    assert best == pytest.approx(cost_tuned / len(y) * 45_000)
    flagged = s >= thr
    cost = config.COST_FALSE_NEGATIVE * np.sum((y == 1) & ~flagged) + config.COST_FALSE_POSITIVE * np.sum(
        (y == 0) & flagged)
    assert cost == pytest.approx(cost_tuned)


def test_slope_and_intercept_detect_overconfidence_and_a_wrong_level():
    rng = np.random.default_rng(13)
    z = rng.normal(-4, 2, 300_000)
    y = (rng.random(len(z)) < expit(z)).astype(int)
    ok, _ = lib.slope_intercept(expit(z), y)
    assert ok["slope"] == pytest.approx(1.0, abs=0.03) and ok["intercept_in_the_large"] == pytest.approx(0, abs=0.05)
    over, _ = lib.slope_intercept(expit(2 * z + 4), y)  # twice as spread out as the truth: slope 0.5
    assert over["slope"] == pytest.approx(0.5, abs=0.03)
    high, _ = lib.slope_intercept(expit(z + 1), y)  # odds e times too high
    assert high["intercept_in_the_large"] == pytest.approx(-1.0, abs=0.05)


def test_equal_mass_ece_sees_what_equal_width_ece_cannot():
    """AUD-10 on synthetic data: at a 0.2% base rate a calibrator that is wrong by a factor of two everywhere has
    an equal-width ECE near the prevalence itself, because one bin holds nearly every row; the equal-mass ECE
    inside the top 1% of scores is orders of magnitude larger and separates it from the calibrated map."""
    rng = np.random.default_rng(14)
    n = 400_000
    z = rng.normal(-8, 2.2, n)
    truth = expit(z)
    y = (rng.random(n) < truth).astype(int)
    draw = np.zeros(n, dtype=np.int64)
    doubled = lib.prior_shift(truth, 2.0)
    top = truth >= np.quantile(truth, 0.99)
    good, _ = lib.adaptive_ece(truth, y, draw, 1, mask=top)
    bad, _ = lib.adaptive_ece(doubled, y, draw, 1, mask=top)
    assert bad > 3 * good
    assert calibration.expected_calibration_error(y, doubled) < 0.01  # looks fine to the repository's metric


def test_three_way_shares_match_calibration_decide():
    s, y = _scores(seed=15)
    c = lib.fit("isotonic", s, y)
    p = c.predict(s)
    band = (0.0091, 0.9)
    d = calibration.decide(p, lib.T_BAYES, band)
    tw = lib.three_way(p, y, np.ones(len(p)), band)
    f = y == 1
    assert tw["fraud_blocked"] == pytest.approx(np.mean(d[f] == "fraud"))
    assert tw["fraud_review"] == pytest.approx(np.mean(d[f] == "review"))
    assert tw["fraud_allowed"] == pytest.approx(np.mean(d[f] == "legit"))
    assert tw["review_rate"] == pytest.approx(np.mean(d == "review"))


def test_stratified_chunks_are_disjoint_with_the_requested_composition():
    y = np.r_[np.ones(390, dtype=int), np.zeros(299_610, dtype=int)]
    chunks = lib.stratified_chunks(y, np.random.default_rng(0), 59, 6)
    assert len(chunks) == 6
    assert all(y[c].sum() == 59 and len(c) == round(59 / 0.0013) for c in chunks)
    assert len(np.unique(np.concatenate(chunks))) == sum(len(c) for c in chunks)
    assert len(lib.stratified_chunks(y, np.random.default_rng(0), 100, 6)) == 3  # only 390 frauds in a file


def test_results_files_carry_the_numbers_the_document_quotes():
    """Guards the document against drifting from its result files (skipped until the experiments have run)."""
    path = config.ROOT / "experiments" / "results" / "a19-calibration" / "e1_methods.json"
    if not path.exists():
        pytest.skip("run scripts/sprint/a19-calibration/e1_methods.py")
    import json

    r = json.loads(path.read_text())
    pop = r["population"]
    assert r["fit"]["isotonic_equals_served"] is True
    assert pop["frauds"] > 10_000
    iso, platt = pop["methods"]["isotonic"]["estimate"], pop["methods"]["platt"]["estimate"]
    assert iso["share_frauds_p0"] > 0 and platt["share_frauds_p0"] == 0
    # Brier cannot separate isotonic from Platt on the population. Platt's clipped log loss is lower, but by less
    # than what the clip charges for isotonic's exact-zero frauds, so log loss does not rank the two either
    d = pop["minus_isotonic"]["platt"]
    assert d["brier"]["ci95"][0] < 0 < d["brier"]["ci95"][1]
    assert d["logloss"]["ci95"][1] < 0
    assert lib.zero_fraud_logloss(iso["share_frauds_p0"]) > -d["logloss"]["delta"]
    assert isinstance(pd.DataFrame(pop["methods"]).T, pd.DataFrame)
    # the label-free prior correction leaves probabilities that account for about half the frauds
    assert pop["methods"]["prior"]["ci95"]["expected_over_observed"][1] < 0.6

    results = path.parent
    if (results / "e2_small_sets.json").exists():
        paired = json.loads((results / "e2_small_sets.json").read_text())["paired"]
        # at the shipped size isotonic is worse than Platt on the cost of the 1/11 rule and on Brier, and wins on
        # Brier with 1,170 frauds
        assert paired["59"]["isotonic_minus_platt.cost_per_45k"]["ci95"][0] > 0
        assert paired["59"]["isotonic_minus_platt.brier"]["ci95"][0] > 0
        assert paired["1170"]["isotonic_minus_platt.brier"]["ci95"][1] < 0
        # its higher clipped log loss is not separate evidence: at 59 frauds the exact-zero frauds, priced at the
        # clip, are most of the gap, and what is left is positive in about half the sets
        fits = pd.read_csv(results / "e2_small_sets_fits.csv")
        g = fits[fits["size"] == 59]
        iso = g[g.method == "isotonic"].set_index(["file", "set"])
        platt = g[g.method == "platt"].set_index(["file", "set"]).reindex(iso.index)
        gap = iso.logloss - platt.logloss
        zero = lib.zero_fraud_logloss(iso.share_frauds_p0)
        assert paired["59"]["isotonic_minus_platt.logloss"]["mean"] == pytest.approx(gap.mean())
        assert zero.mean() > 0.8 * gap.mean()
        assert 0.4 < ((gap - zero) > 0).mean() < 0.6
    if (results / "e8_threshold.json").exists():
        e8 = json.loads((results / "e8_threshold.json").read_text())["sizes"]
        assert e8["59"]["tuned_vs_isotonic_in_sample_cost_equal_share"] == 1.0
        assert e8["59"]["paired_cost"]["tuned_minus_platt"]["ci95"][0] > 0
        assert e8["59"]["optimism_in_sample"]["tuned"]["ci95"][0] > 0
    if (results / "e3_prevalence.json").exists():
        k5 = json.loads((results / "e3_prevalence.json").read_text())["by_k"]["5.0"]
        by_k = json.loads((results / "e3_prevalence.json").read_text())["by_k"]
        assert k5["known_prior_isotonic_minus_platt"]["cost_per_45k"]["ci95"][0] > 0
        # the plateau penalty against Platt is not general: at 2x and 10x corrected isotonic ties or is cheaper
        for k in ("2.0", "10.0"):
            assert by_k[k]["known_prior_isotonic_minus_platt"]["cost_per_45k"]["ci95"][0] < 0
            assert by_k[k]["known_prior_isotonic_minus_platt"]["cost_per_45k"]["delta"] < 0
        assert k5["methods"]["platt"]["stale"]["regret"] > 10 * k5["methods"]["platt"]["known_prior"]["regret"]
    if (results / "e4_adversarial.json").exists():
        # under attack isotonic emits exact zeros and Platt does not, but neither is worse on a decision: the share
        # of frauds allowed unseen is the same, and isotonic's 1/11 rule costs more under one attack of five
        attacks = {k: v["methods"] for k, v in json.loads((results / "e4_adversarial.json").read_text())["scenarios"]
                   .items() if k != "clean"}
        assert len(attacks) == 5
        for m in attacks.values():
            assert m["isotonic"]["share_frauds_p0"] > 0 and m["platt"]["share_frauds_p0"] == 0
            assert abs(m["isotonic"]["share_frauds_below_band"] - m["platt"]["share_frauds_below_band"]) < 0.0015
        dearer = [k for k, m in attacks.items() if m["isotonic"]["cost_per_45k"] > m["platt"]["cost_per_45k"] + 0.5]
        assert dearer == ["small_amounts"]
    if (results / "e7_retrained.json").exists():
        # the four retrained models agree on (clip-driven) log loss only: isotonic costs more than Platt in two
        d7 = json.loads((results / "e7_retrained.json").read_text())["paired_per_replicate"]
        d7 = d7["val.isotonic_minus_val.platt"]
        assert sum(x > 0 for x in d7["logloss"]) == 4
        assert sum(x > 0 for x in d7["cost_per_45k"]) == 2
        assert 0 < sum(x > 0 for x in d7["brier"]) < 4
    verification = results / "independent_verification" / "verify_a19.json"
    if verification.exists():
        # the figures the document quotes as "independent verification" are in the verifier's raw output
        v = json.loads(verification.read_text())
        sets = v["sets"]
        assert len(sets) == 60 and v["eval"]["frauds"] == 3900

        def mean(fn):
            return float(np.mean([fn(x) for x in sets]))

        assert mean(lambda x: x["iso"]["cost45k"] - x["platt"]["cost45k"]) == pytest.approx(3.9, abs=0.05)
        assert mean(lambda x: x["iso"]["brier"] - x["platt"]["brier"]) == pytest.approx(4.7e-6, abs=0.05e-6)
        gap = np.array([x["iso"]["logloss"] - x["platt"]["logloss"] for x in sets])
        zero = lib.zero_fraud_logloss(np.array([x["iso"]["p0_frauds"] for x in sets]),
                                      fraud_rate=v["eval"]["frauds"] / v["eval"]["rows"])
        assert (gap > 0).all() and gap.mean() == pytest.approx(0.30e-3, abs=0.005e-3)
        assert (gap - zero).mean() == pytest.approx(-0.02e-3, abs=0.005e-3)  # level once the zeros are set aside
        assert all(np.isclose(x["tuned_in_cost45k"], x["iso_in_cost45k"]) for x in sets)
        # under the served band the unsmoothed Platt blocks fewer frauds than isotonic on average (0.43, 0.55)
        assert mean(lambda x: x["platt"]["fraud_blocked"]) == pytest.approx(0.43, abs=0.005)
        assert mean(lambda x: x["iso"]["fraud_blocked"]) == pytest.approx(0.55, abs=0.005)
        # and its own probabilities under-predict the cost of its rule, like isotonic's (CAL-12)
        e1v = v["e1"]
        assert e1v["platt"]["cost45k"] / e1v["platt"]["self_pred_cost45k"] == pytest.approx(1.13, abs=0.005)
        assert e1v["isotonic"]["cost45k"] / e1v["isotonic"]["self_pred_cost45k"] == pytest.approx(1.18, abs=0.005)
        assert v["platt_shipped_params"][0] == pytest.approx(0.846, abs=0.0005)
