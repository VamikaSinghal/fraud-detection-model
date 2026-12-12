"""Regression tests for the fairness deep audit (sprint a09-fairness, docs/fairness_deep_audit.md).

Each test pins a bug fixed in fairness.py or thresholds.py and fails on the code before the fix:
- FAIR-01: threshold_for_fpr flagged one legit row more than its target allowed (off by one).
- FAIR-02: a group the threshold policy had no threshold for got 1.0, so it was never flagged (fail-open).
- FAIR-03 (AUD-37): amount and origin-balance bins were recomputed on every frame, so a row's group, and the
  per-segment threshold applied to it, depended on the other rows it was scored with.
- FAIR-04 (AUD-18): calibration parity called a group with no fraud and a predicted rate of 1e-7 "overstates".
- FAIR-13: the report printed "FNR 0.00%, precision 0.000, recall 0.000" for groups with no fraud or no alert.

Two strict expected-failure tests pin open findings that are not fixed here:
- FAIR-05: the disparity ratio flags a segment whose fraud-bearing groups are treated identically (a methodology
  change, proposed in the document).
- FAIR-08: the OOD detector (ood.py, not owned by this task) sends a rare legitimate type to review about ten times
  as often as legitimate traffic overall.
"""

import numpy as np
import pandas as pd
import pytest

from fraud_detection import config, fairness, thresholds


def _frame(n, rng, types=("CASH_OUT", "TRANSFER", "PAYMENT"), fraud_types=("CASH_OUT", "TRANSFER"), fraud_share=0.02):
    typ = rng.choice(list(types), n)
    y = (np.isin(typ, list(fraud_types)) & (rng.random(n) < fraud_share)).astype(int)
    return pd.DataFrame({"type": typ, "amount": rng.lognormal(7, 1.5, n).round(2),
                         "oldbalanceOrg": np.where(rng.random(n) < 0.3, 0.0, rng.lognormal(9, 1.5, n)).round(2),
                         "nameDest": np.where(typ == "PAYMENT", "M1", "C1"), "step": rng.integers(1, 744, n),
                         config.TARGET: y})


def _scores(df, rng):
    """Frauds score high, legit rows low with a TRANSFER-heavy upper tail (so a cap has something to remove)."""
    y = df[config.TARGET].to_numpy()
    p = rng.beta(1, 30, len(df))
    p = np.where(df["type"].to_numpy() == "TRANSFER", np.minimum(p * 6, 0.99), p)
    return np.where(y == 1, rng.uniform(0.3, 1.0, len(df)), p)


# ------------------------------------------------------------------------------------------------------ FAIR-01
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("target", [0.0005, 0.001, 0.01, 0.1, 0.37])
def test_threshold_for_fpr_meets_its_target_and_is_the_smallest_that_does(seed, target):
    rng = np.random.default_rng(seed)
    p = rng.random(int(rng.integers(50, 5000)))
    if seed % 2:
        p = p.round(2)  # many ties, as tree-model scores have
    t = thresholds.threshold_for_fpr(p, target)
    assert (p >= t).mean() <= target + 1e-12
    lower = p[p < t]
    if len(lower):  # the next candidate below t (the largest unflagged score) would break the target
        assert (p >= lower.max()).mean() > target


def test_threshold_for_fpr_on_the_documented_example():
    p = np.linspace(0, 1, 101)
    t = thresholds.threshold_for_fpr(p, 0.10)
    assert (p >= t).sum() == 10 and t >= 0.9  # floor(0.10 * 101) = 10 rows may be flagged; the old code flagged 11


def test_threshold_for_fpr_without_legit_rows_does_not_block_the_group():
    assert thresholds.threshold_for_fpr(np.array([]), 0.01) == 0.0


def test_capped_policy_meets_its_cap_on_the_validation_rows_it_was_fitted_on():
    rng = np.random.default_rng(3)
    val = _frame(20_000, rng)
    p = _scores(val, rng)
    pols = thresholds.policies(val, p, "type")
    y = val[config.TARGET].to_numpy()
    groups = val["type"].to_numpy()
    raised = [g for g, t in pols["capped_fpr"].items() if t > pols["global"]["__all__"]]
    assert raised, "the fixture should make at least one group need a cap"
    for g in raised:
        legit = (groups == g) & (y == 0)
        assert (p[legit] >= pols["capped_fpr"][g]).mean() <= pols["_global_fpr"] + 1e-12


# ------------------------------------------------------------------------------------------------------ FAIR-02
def test_a_group_missing_from_validation_gets_the_global_threshold_not_one():
    rng = np.random.default_rng(4)
    val = _frame(10_000, rng)  # no DEBIT rows
    p_val = _scores(val, rng)
    pols = thresholds.policies(val, p_val, "type")
    test = pd.concat([_frame(5_000, rng), pd.DataFrame({"type": ["DEBIT"] * 10, "amount": 100.0, "oldbalanceOrg": 1e3,
                                                        "nameDest": "M1", "step": 5, config.TARGET: 0})],
                     ignore_index=True)
    p_te = np.r_[_scores(test.iloc[:5_000], rng), np.full(10, 0.99)]
    res = thresholds.evaluate(test, p_te, "type", pols).set_index("policy")
    flagged_debit = 10  # p = 0.99 is above every threshold the policies chose, so the global one applies
    expected_fp = {name: int((thresholds.apply(pols[name], test["type"].to_numpy()[:5_000], p_te[:5_000],
                                               default=pols["global"]["__all__"]) == 1)[
                                 test[config.TARGET].to_numpy()[:5_000] == 0].sum()) + flagged_debit
                   for name in ("capped_fpr", "per_segment_cost")}
    for name, fp in expected_fp.items():
        assert res.loc[name, "fp"] == fp


def test_apply_refuses_an_unseen_group_without_a_default():
    with pytest.raises(ValueError, match="DEBIT"):
        thresholds.apply({"CASH_OUT": 0.5}, np.array(["CASH_OUT", "DEBIT"]), np.array([0.9, 0.9]))
    out = thresholds.apply({"CASH_OUT": 0.5}, np.array(["CASH_OUT", "DEBIT"]), np.array([0.9, 0.9]), default=0.6)
    assert out.tolist() == [1, 1]


# ------------------------------------------------------------------------------------------------------ FAIR-03
def test_fitted_bins_reproduce_the_within_frame_quintiles_on_the_frame_they_were_fitted_on():
    df = _frame(7_000, np.random.default_rng(5))
    edges = fairness.fit_edges(df)
    for seg in ("amount_band", "origin_balance"):
        legacy = fairness.SEGMENTS[seg](df).astype(str).to_numpy()
        fitted = fairness.SEGMENTS[seg](df, edges).astype(str).to_numpy()
        assert (legacy == fitted).all(), seg


def test_a_rows_group_does_not_depend_on_the_other_rows_it_is_scored_with():
    rng = np.random.default_rng(6)
    train, rows = _frame(20_000, rng), _frame(2_000, rng)
    edges = fairness.fit_edges(train)
    crowd = rows.assign(amount=rows["amount"] * 50, oldbalanceOrg=rows["oldbalanceOrg"] * 50)  # shifts frame quantiles
    for seg in ("amount_band", "origin_balance"):
        alone = fairness.SEGMENTS[seg](rows, edges).astype(str).to_numpy()
        mixed = fairness.SEGMENTS[seg](pd.concat([rows, crowd], ignore_index=True), edges).astype(str).to_numpy()
        assert (alone == mixed[:len(rows)]).all(), seg


def test_threshold_policy_groups_test_rows_with_the_validation_bins():
    """Per-amount-band thresholds chosen on validation must be applied to the band each test row falls in under the
    validation (or training) edges. With per-frame quintiles a test frame whose amounts run larger got other edges, so
    the same transaction was judged against another band's threshold."""
    rng = np.random.default_rng(7)
    val = _frame(30_000, rng, fraud_share=0.05)
    y = val[config.TARGET].to_numpy()
    p_val = np.where(y == 1, rng.uniform(0.3, 1.0, len(val)), rng.beta(1, 30, len(val)) * (val["amount"] > 3000) * 8)
    p_val = np.clip(p_val, 0, 0.99)
    pols = thresholds.policies(val, p_val, "amount_band")
    test = _frame(5_000, rng, fraud_share=0.05)
    test["amount"] = test["amount"] * 3  # this frame's own quintile edges are 3x the validation edges
    p_te = np.clip(rng.beta(1, 30, len(test)) * 8, 0, 0.99)
    res = thresholds.evaluate(test, p_te, "amount_band", pols).set_index("policy")
    bands = fairness.SEGMENTS["amount_band"](test, pols["_edges"]).astype(str).to_numpy()
    own = fairness.SEGMENTS["amount_band"](test).astype(str).to_numpy()
    assert (bands != own).mean() > 0.2  # the scenario matters: the frame's own quintiles put rows in other bands
    for name in ("capped_fpr", "per_segment_cost"):
        flags = thresholds.apply(pols[name], bands, p_te, default=pols["global"]["__all__"])
        legit = test[config.TARGET].to_numpy() == 0
        assert res.loc[name, "fp"] == int((flags == 1)[legit].sum())


# ------------------------------------------------------------------------------------------------------ FAIR-04
def test_parity_gives_no_verdict_for_a_group_without_frauds():
    rng = np.random.default_rng(8)
    n = 4_000
    df = pd.DataFrame({"type": np.where(np.arange(n) % 2 == 0, "TRANSFER", "PAYMENT"), "amount": rng.uniform(1, 1e5, n),
                       "oldbalanceOrg": rng.uniform(0, 1e5, n), "step": rng.integers(1, 700, n), "nameDest": "C1",
                       config.TARGET: 0})
    is_t = (df.type == "TRANSFER").to_numpy()
    df.loc[is_t, config.TARGET] = (rng.random(is_t.sum()) < 0.05).astype(int)
    p = np.where(is_t, 0.05, 1e-7)  # PAYMENT: nothing observed, nothing (0.0002 frauds) expected
    by = fairness.calibration_parity(df, p, min_group=100).query("segment == 'type'").set_index("group")
    assert by.loc["PAYMENT", "over_or_under"] == "too few frauds"
    assert by.loc["TRANSFER", "over_or_under"] == "about right"
    p2 = np.where(is_t, 0.05, 0.05)  # PAYMENT now expects 100 frauds and has none: a real overstatement
    by2 = fairness.calibration_parity(df, p2, min_group=100).query("segment == 'type'").set_index("group")
    assert by2.loc["PAYMENT", "over_or_under"] == "overstates"


# ------------------------------------------------------------------------------------------------------ FAIR-13
def test_report_shows_no_rate_for_a_group_without_frauds_or_alerts(tmp_path):
    """A group with no fraud has no FNR or recall, and a group with no alert no precision. The report printed
    "FNR 0.00% | precision 0.000 | recall 0.000" for them (8 of the 19 shipped test groups)."""
    rng = np.random.default_rng(10)
    df = _frame(6_000, rng)
    y = df[config.TARGET].to_numpy()
    pred = ((y == 1) | ((df["type"] == "TRANSFER").to_numpy() & (rng.random(len(df)) < 0.02))).astype(int)
    table, summary = fairness.audit(df, pred)
    out = tmp_path / "fairness.md"
    fairness.write_report(table, summary, 0.5, path=out)
    rows = {ln.split("|")[1].strip(): [c.strip() for c in ln.split("|")] for ln in out.read_text().splitlines()
            if ln.startswith("| ") and ln.count("|") == 9}
    assert rows["PAYMENT"][6:9] == ["n/a", "n/a", "n/a"]  # no fraud and never flagged: FNR, precision, recall
    assert rows["TRANSFER"][6] == "0.00%" and rows["TRANSFER"][8] == "1.000"  # frauds, all caught: measured values


# ------------------------------------------------------------------------------------------------------ FAIR-05
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a09-fairness: FAIR-05 the disparity ratio divides the worst group's FPR by the "
                          "overall FPR, so a segment whose fraud-bearing groups are treated identically is flagged "
                          "whenever other groups can never be flagged (ratio = 1 / their share of legit rows); "
                          "proposal in docs/fairness_deep_audit.md, not changed because it is a methodology change")
def test_a_segment_whose_fraud_bearing_groups_have_the_same_fpr_is_not_flagged():
    rng = np.random.default_rng(9)
    df = _frame(30_000, rng)  # PAYMENT never carries fraud; a model that learned this never flags it
    y, typ = df[config.TARGET].to_numpy(), df["type"].to_numpy()
    pred = y.copy()
    for t in ("CASH_OUT", "TRANSFER"):  # the same 1% false-positive rate in both fraud-bearing types
        legit = np.flatnonzero((typ == t) & (y == 0))
        pred[legit[: len(legit) // 100]] = 1
    _, summary = fairness.audit(df, pred)
    row = summary.set_index("segment").loc["type"]
    if not 1.4 < row["disparity_ratio"] < 1.6:  # 1 / (share of legit rows that are CASH_OUT or TRANSFER) = about 1.5
        pytest.fail(f"the fixture should give a ratio near 1.5, got {row['disparity_ratio']}")
    assert not row["flag"]


# ------------------------------------------------------------------------------------------------------ FAIR-08
@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="SPRINT-a09-fairness: FAIR-08 ood.py's isolation forest isolates the rare one-hot type_DEBIT "
                          "column, so legitimate DEBIT transactions (1% of traffic, never fraud) are forced to review "
                          "about ten times as often as legitimate traffic overall (12.2% vs 1.17% on 2.4M fresh rows "
                          "for the shipped bundle); ood.py is not owned by this sprint task, see "
                          "docs/fairness_deep_audit.md")
def test_ood_detector_does_not_hold_a_rare_legitimate_type_many_times_more_often():
    from fraud_detection import ood, sequence, synth
    from fraud_detection.features import engineer, matrix, to_matrix

    df = synth.generate(100_000, 0.0013, seed=11).drop(columns=config.LEAKAGE_COLS)
    df = sequence.add_account_history(df).reset_index(drop=True)
    train, val, test = df.iloc[:60_000], df.iloc[60_000:80_000], df.iloc[80_000:]
    bundle = {"columns": list(to_matrix(engineer(train))[0].columns)}  # to_matrix pops the label
    ood.attach(bundle, matrix(bundle, train), matrix(bundle, val))
    _, is_ood = ood.flag(bundle, matrix(bundle, test))
    legit = (test[config.TARGET] == 0).to_numpy()
    debit = legit & (test["type"] == "DEBIT").to_numpy()
    if debit.sum() < 100:
        pytest.fail(f"the fixture should hold at least 100 legitimate DEBIT rows, got {debit.sum()}")
    assert is_ood[debit].mean() <= 3 * is_ood[legit].mean()
