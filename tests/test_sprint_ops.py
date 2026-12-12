"""Tests for the operational simulator (`fraud_detection.ops_sim`), sprint a06-operations.

The simulator's three invariants: every transaction ends in exactly one terminal state, the queue never reviews
more than its daily capacity, and no label is visible before the day it arrives. Plus agreement with the project's
own analytic break-even (`policy.analyst_sweep`) in the limit where its assumptions hold."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection import ops_sim as ops
from fraud_detection import policy


def _frame(n=4000, days=10, seed=0, fraud_rate=0.05):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < fraud_rate).astype(int)
    p_raw = np.clip(rng.beta(0.5, 8, n) + 0.6 * y * rng.random(n), 0, 1)
    day = np.sort(rng.integers(0, days, n))
    return pd.DataFrame({"day": day, "arrival": day * 24 + rng.random(n) * 24, "y": y,
                         "amount": rng.lognormal(7, 1.5, n), "p_raw": p_raw, "p_cal": p_raw,
                         "ood": rng.random(n) < 0.02})


PARAMS = ops.PolicyParams(raw_threshold=0.5, cost_threshold=1 / 11, band=(0.02, 0.6))


def _run(frame, pol, queue, share=0.05, seed=0, params=PARAMS):
    return ops.simulate_policy(frame, pol, params, queue, share, seed=seed)


@pytest.mark.parametrize("pol", ops.POLICIES)
@pytest.mark.parametrize("overflow", ops.OVERFLOW_RULES)
@pytest.mark.parametrize("capacity,max_wait", [(None, 0), (0, 0), (7, 0), (7, 2), (40, 1)])
def test_every_transaction_ends_in_exactly_one_state_and_capacity_holds(pol, overflow, capacity, max_wait):
    f = _frame()
    q = _run(f, pol, ops.Queue(capacity=capacity, tpr=0.8, tnr=0.9, overflow=overflow, max_wait=max_wait))
    state = q["state"]
    assert len(state) == len(f) and state.min() >= 0 and state.max() < len(ops.STATES)
    counts = np.bincount(state, minlength=len(ops.STATES))
    assert counts.sum() == len(f)  # conserved: one terminal state each
    executed, declined = np.isin(state, ops.EXECUTED), np.isin(state, ops.DECLINED)
    assert not (executed & declined).any() and (executed | declined).all()
    reviewed = q["reviewed"]
    assert (reviewed == np.isin(state, (ops.REVIEW_RELEASE, ops.REVIEW_BLOCK))).all()
    if capacity is not None:  # never more reviews on a day than the capacity
        per_day = np.bincount(q["review_day"][reviewed]) if reviewed.any() else np.zeros(1)
        assert per_day.max() <= capacity
    wait = q["decided_day"] - f["day"].to_numpy()
    assert wait.min() >= 0 and wait.max() <= max_wait  # nobody waits longer than allowed
    assert (wait[~reviewed & ~np.isin(state, (ops.OVERFLOW_ALLOW, ops.OVERFLOW_BLOCK))] == 0).all()


def test_priority_queue_reviews_the_days_highest_priorities():
    f = _frame(n=3000, days=5)
    dec = ops.actions("deployed_risk", f, PARAMS)
    q = ops.run_queue(f["day"].to_numpy(), dec, f["y"].to_numpy(), ops.Queue(capacity=5), np.zeros(len(f)))
    for _, g in f.assign(rev=q["reviewed"], prio=dec.priority, cand=dec.action == ops.REVIEW).groupby("day"):
        cand = g[g.cand]
        assert g.rev.sum() == min(5, len(cand))
        assert set(cand.nlargest(5, "prio").index) == set(cand[cand.rev].index)


def test_fifo_reviews_the_earliest_arrivals():
    f = _frame(n=3000, days=5)
    dec = ops.actions("deployed_fifo", f, PARAMS)
    q = ops.run_queue(f["day"].to_numpy(), dec, f["y"].to_numpy(), ops.Queue(capacity=4), np.zeros(len(f)))
    for _, g in f.assign(rev=q["reviewed"], cand=dec.action == ops.REVIEW).groupby("day"):
        cand = g[g.cand]
        assert set(cand.nsmallest(4, "arrival").index) == set(cand[cand.rev].index)


def test_overflow_rules_with_no_analysts():
    f = _frame()
    dec = ops.actions("deployed_fifo", f, PARAMS)
    held = dec.action == ops.REVIEW
    for rule, want in (("allow", ops.OVERFLOW_ALLOW), ("block", ops.OVERFLOW_BLOCK)):
        q = ops.run_queue(f["day"].to_numpy(), dec, f["y"].to_numpy(), ops.Queue(capacity=0, overflow=rule),
                          np.zeros(len(f)))
        assert (q["state"][held] == want).all() and q["timed_out"][held].all() and not q["reviewed"].any()
    q = ops.run_queue(f["day"].to_numpy(), dec, f["y"].to_numpy(), ops.Queue(capacity=0, overflow="fallback"),
                      np.zeros(len(f)))
    fb_block = f["p_cal"].to_numpy() >= PARAMS.cost_threshold
    assert (q["state"][held & fb_block] == ops.OVERFLOW_BLOCK).all()
    assert (q["state"][held & ~fb_block] == ops.OVERFLOW_ALLOW).all()


def test_unreviewed_audits_and_unselected_ranked_rows_use_their_fallback():
    f = _frame()
    params = ops.PolicyParams(**{**PARAMS.__dict__, "audit_rate": 0.2})
    q = _run(f, "random_audit", ops.Queue(capacity=0, overflow="block"), params=params)
    dec = ops.actions("random_audit", f, params, u=np.random.default_rng(0).random(len(f)))
    audit = dec.always_fallback
    assert audit.sum() > 0 and (q["state"][audit] == ops.OVERFLOW_ALLOW).all()  # an audit never declines anyone
    assert not q["timed_out"][audit].any()
    q = _run(f, "topk", ops.Queue(capacity=3, overflow="block"))
    assert q["timed_out"].sum() == 0  # unselected rows are not "overflow"
    assert (q["state"] == ops.OVERFLOW_BLOCK).sum() == ((f["p_cal"] >= PARAMS.cost_threshold).to_numpy()
                                                        & ~q["reviewed"]
                                                        & (f["p_cal"] < PARAMS.band[1]).to_numpy()).sum()


def test_novelty_escalates_but_never_unblocks_under_escalate_risk():
    f = _frame(n=5000)
    f.loc[f.index[:200], "ood"] = True
    dep = ops.actions("deployed_fifo", f, PARAMS).action
    esc = ops.actions("escalate_risk", f, PARAMS).action
    band = ops.actions("band_only", f, PARAMS).action
    ood = f["ood"].to_numpy()
    assert (dep[ood] == ops.REVIEW).all()  # the deployed override: every novel row goes to review
    assert (esc[ood & (band == ops.BLOCK)] == ops.BLOCK).all() and (esc[ood & (band == ops.ALLOW)] == ops.REVIEW).all()
    assert (esc[~ood] == band[~ood]).all()


def test_topk_fills_the_capacity_every_day():
    f = _frame(n=4000, days=8)
    q = _run(f, "topk", ops.Queue(capacity=11))
    per_day = pd.Series(q["reviewed"]).groupby(f["day"].to_numpy()).sum()
    assert (per_day == 11).all()


def test_unlimited_perfect_review_loses_only_the_auto_allowed_frauds():
    f = _frame()
    q = _run(f, "deployed_fifo", ops.Queue(capacity=None))
    y = f["y"].to_numpy()
    dec = ops.actions("deployed_fifo", f, PARAMS)
    s = ops.summarize(q, y, f["amount"].to_numpy(), f["day"].to_numpy(), ops.MONEY, ops.Queue())
    auto_allowed_fraud = (dec.action == ops.ALLOW) & (y == 1)
    assert s["frauds_executed"] == auto_allowed_fraud.sum()
    assert np.isclose(s["fraud_loss"], f["amount"].to_numpy()[auto_allowed_fraud].sum())
    assert s["overflow"] == 0


@pytest.mark.parametrize("a", [0.6, 0.85, 1.0])
def test_expected_cost_matches_the_projects_analyst_break_even(a):
    """With unlimited capacity, the band alone, symmetric analysts and the 10:1 count costs, the simulator is
    `policy.analyst_sweep`: the same total cost for every analyst accuracy."""
    f = _frame(n=6000)
    y, p = f["y"].to_numpy(), f["p_cal"].to_numpy()
    queue = ops.Queue(capacity=None, tpr=a, tnr=a)
    q = _run(f, "band_only", queue)
    s = ops.summarize(q, y, f["amount"].to_numpy(), f["day"].to_numpy(), ops.COUNT, queue)
    table, _ = policy.analyst_sweep(y, p, PARAMS.cost_threshold, PARAMS.band, 10.0, 1.0, accuracies=(a,))
    assert np.isclose(s["total_cost"], table.total_cost.iloc[0])


def test_summary_grid_matches_summarize():
    f = _frame(n=3000)
    y, amt, day = f["y"].to_numpy(), f["amount"].to_numpy(), f["day"].to_numpy()
    costs = {"count": ops.COUNT, "money": ops.MONEY, "capped": ops.Costs(loss_cap=500.0, wait=3.0)}
    for pol, mw in (("deployed_fifo", 0), ("expected_loss", 0), ("deployed_risk", 2)):
        q = _run(f, pol, ops.Queue(capacity=20, overflow="allow", max_wait=mw))
        for model in ("flat", "clear_cases"):
            h = ops.difficulty(f["p_cal"].to_numpy(), model)
            for row in ops.summary_grid(q, y, amt, day, costs, (0.7, 1.0), hardness=h):
                queue = ops.Queue(capacity=20, tpr=row["accuracy"], tnr=row["accuracy"])
                ref = ops.summarize(q, y, amt, day, costs[row["cost_model"]], queue, hardness=h)
                for k in ("total_cost", "fraud_loss", "decline_cost", "review_cost", "friction_cost", "loss_share",
                          "frauds_executed_expected", "false_declines_expected", "reviews", "overflow"):
                    assert np.isclose(row[k], ref[k]), (pol, model, k)


def test_clear_case_analysts_never_err_on_certain_cases():
    p = np.array([0.0, 1.0, 0.5, 0.1])
    assert np.allclose(ops.difficulty(p, "clear_cases"), [0.0, 0.0, 1.0, 0.6])
    assert np.allclose(ops.difficulty(p, "flat"), 1.0)
    with pytest.raises(ValueError):
        ops.difficulty(p, "psychic")


@pytest.mark.parametrize("model", ["flat", "clear_cases"])
def test_expected_costs_are_the_mean_of_sampled_costs(model):
    f = _frame(n=3000)
    y, amt, day = f["y"].to_numpy(), f["amount"].to_numpy(), f["day"].to_numpy()
    h = ops.difficulty(f["p_cal"].to_numpy(), model)
    queue = ops.Queue(capacity=30, tpr=0.7, tnr=0.8, overflow="fallback")
    exp = ops.summarize(_run(f, "deployed_risk", queue, seed=0), y, amt, day, ops.COUNT, queue, hardness=h)
    sampled = [ops.summarize(ops.simulate_policy(f, "deployed_risk", PARAMS, queue, 0.05, seed=s, hardness=h),
                             y, amt, day, ops.COUNT, queue, expected=False)["total_cost"] for s in range(200)]
    # policy uniforms differ by seed but deployed_risk uses none, so only the analyst draws vary
    assert abs(np.mean(sampled) - exp["total_cost"]) < 4 * np.std(sampled) / np.sqrt(len(sampled)) + 1e-9


def test_expected_loss_policy_takes_the_cheapest_action_when_capacity_is_free():
    f = _frame(n=2000)
    params = ops.PolicyParams(**{**PARAMS.__dict__, "assumed_tpr": 0.9, "assumed_tnr": 0.9})
    dec = ops.actions("expected_loss", f, params)
    ca, cb, cr = ops.expected_action_costs(f["p_cal"].to_numpy(), f["amount"].to_numpy(), params.el_costs, 0.9, 0.9)
    best = np.argmin(np.column_stack([ca, cr, cb]), axis=1)  # ALLOW=0, REVIEW=1, BLOCK=2
    assert (dec.action == best).all()


def _labels_case(regime, delay=30, maturity=60):
    f = _frame(n=5000, days=40)
    q = _run(f, "deployed_risk", ops.Queue(capacity=8, tpr=0.8, tnr=0.9, overflow="allow"))
    rng = np.random.default_rng(3)
    lp = ops.LabelProcess(regime=regime, delay=delay, maturity=maturity)
    ev = ops.label_events(q["state"], f["day"].to_numpy(), q["decided_day"], f["y"].to_numpy(), lp,
                          rng.random(len(f)), rng.random(len(f)))
    return f, q, lp, ev


@pytest.mark.parametrize("regime", ops.LABEL_REGIMES)
def test_no_label_is_known_before_it_arrives(regime):
    f, q, lp, ev = _labels_case(regime)
    v1, d1, v2, d2 = ev
    day = f["day"].to_numpy()
    assert (d1[v1 >= 0] >= day[v1 >= 0]).all() and (d2[v2 >= 0] >= d1[v2 >= 0]).all()
    for as_of in (0, 5, 17, 39, 80, 200):
        lab = ops.known_labels(ev, as_of)
        known = lab >= 0
        first_day = np.where(d2 <= as_of, d2, d1)
        assert (first_day[known] <= as_of).all()  # nothing from the future
        assert not known[day > as_of].any()  # in particular nothing about transactions that have not happened
    if regime == "realistic":  # an executed fraud is reported exactly `delay` days after it went through
        y, state = f["y"].to_numpy(), q["state"]
        exec_fraud = (y == 1) & np.isin(state, (ops.AUTO_ALLOW, ops.OVERFLOW_ALLOW)) & (v1 == 1)
        assert exec_fraud.any() and (d1[exec_fraud] == q["decided_day"][exec_fraud] + lp.delay).all()
        legit_allowed = (y == 0) & np.isin(state, (ops.AUTO_ALLOW, ops.OVERFLOW_ALLOW))
        assert (d1[legit_allowed] == q["decided_day"][legit_allowed] + lp.maturity).all()
        assert (v1[legit_allowed] == 0).all()


def test_late_reports_and_late_complaints_correct_the_first_label():
    state = np.array([ops.AUTO_ALLOW, ops.AUTO_BLOCK, ops.REVIEW_RELEASE, ops.REVIEW_BLOCK, -1])
    y = np.array([1, 0, 1, 0, 1])
    day = np.array([3, 3, 3, 3, 9])
    lp = ops.LabelProcess(delay=90, maturity=60, complaint_delay=10, confirm_window=7)
    ev = ops.label_events(state, day, day, y, lp, np.zeros(5), np.zeros(5))  # everyone reports / complains
    assert list(ops.known_labels(ev, 3)) == [-1, -1, 0, 1, -1]  # analyst verdicts on review day
    assert list(ops.known_labels(ev, 10)) == [-1, 1, 0, 1, -1]  # undisputed decline recorded as fraud
    assert list(ops.known_labels(ev, 13)) == [-1, 0, 0, 0, -1]  # the complaints arrive
    assert list(ops.known_labels(ev, 63)) == [0, 0, 0, 0, -1]  # no news: legitimate at maturity
    assert list(ops.known_labels(ev, 93)) == [1, 0, 1, 0, -1]  # the reports arrive and correct both frauds
    assert ev[0][4] == -1 and ev[2][4] == -1  # an undecided transaction has no label at all


def test_undisputed_declines_stay_unlabelled_when_not_confirmed():
    state = np.array([ops.AUTO_BLOCK, ops.AUTO_BLOCK, ops.OVERFLOW_BLOCK, ops.REVIEW_BLOCK])
    y = np.array([1, 0, 0, 0])
    day = np.zeros(4, dtype=int)
    u_complaint = np.array([0.9, 0.9, 0.1, 0.9])  # only the third customer complains
    on = ops.label_events(state, day, day, y, ops.LabelProcess(), np.ones(4), u_complaint)
    off = ops.label_events(state, day, day, y, ops.LabelProcess(confirm_declines=False), np.ones(4), u_complaint)
    assert list(ops.known_labels(on, 30)) == [1, 1, 0, 1]  # the silent legitimate customer is recorded as fraud
    assert list(ops.known_labels(off, 30)) == [-1, -1, 0, 1]  # silence is not evidence; an analyst's verdict is


def test_training_rows_use_only_labels_known_that_day():
    f, q, lp, ev = _labels_case("realistic")
    day = f["day"].to_numpy()
    for as_of in (12, 25, 39):
        for train_on in ("known", "matured"):
            rows, lab = ops.training_rows(day, q["state"], ev, as_of, lp, train_on, None, warmup=10)
            dep = day[rows] >= 10
            assert (lab[~dep] == -1).all()  # warm-up rows: the caller supplies their truth
            assert (lab[dep] >= 0).all() and (day[rows][dep] < as_of).all()
            assert (ops.known_labels(ev, as_of)[rows[dep]] == lab[dep]).all()
            if train_on == "matured":
                assert (day[rows][dep] <= as_of - lp.maturity).all()


def test_feedback_regimes_reproduce_feedback_py():
    f, q, lp, ev = _labels_case("flagged_only")
    allowed = np.isin(q["state"], (ops.AUTO_ALLOW, ops.OVERFLOW_ALLOW))
    v1, d1, _, _ = ev
    assert (v1[allowed] == -1).all() and (v1[~allowed] == f["y"].to_numpy()[~allowed]).all()
    f, q, lp, ev = _labels_case("implicit_negative")
    allowed = np.isin(q["state"], (ops.AUTO_ALLOW, ops.OVERFLOW_ALLOW))
    assert (ev[0][allowed] == 0).all() and (ev[1][allowed] == q["decided_day"][allowed]).all()


def test_merchant_collusion_rows_are_schema_valid_payments():
    from fraud_detection import synth
    from fraud_detection.schema import validate_or_raise

    df = synth.generate(3000, 0.05, seed=4)
    fr = df[df.isFraud == 1]
    out = ops.merchant_collusion(fr, np.random.default_rng(0))
    validate_or_raise(out)
    assert (out["type"] == "PAYMENT").all() and out["nameDest"].str.startswith("M").all()
    kept = ["amount", "oldbalanceOrg", "newbalanceOrig"]
    assert (out[kept] == fr[kept]).all().all()


def test_dynamic_run_is_conserved_and_retrains_on_known_labels_only():
    sc = ops.Scenario(days=48, warmup=20, rows_per_day=400, fraud_rate=0.02, seed=3, novel_start=30, novel_share=0.5)
    op = ops.Operation(policy="deployed_risk", capacity_share=0.02, retrain_every=10)
    lp = ops.LabelProcess(regime="realistic", delay=5, maturity=12)
    res = ops.run_dynamic(sc, op, lp)
    rows = res.rows
    assert (rows.state >= 0).all() and rows.day.min() == 20 and rows.day.max() == 47
    per_day = rows.assign(rev=rows.state.isin([ops.REVIEW_RELEASE, ops.REVIEW_BLOCK])).groupby("day").rev.sum()
    assert per_day.max() <= round(0.02 * 400)
    assert [r["day"] for r in res.retrains] == [20, 30, 40]
    assert (rows.archetype[rows.day < 30] == "base").all()
    novel = (rows.y == 1) & (rows.day >= 30)
    assert 0 < (rows.archetype[novel] == "merchant_collusion").mean() < 1
    # the same scenario under another operation sees the same transactions
    res2 = ops.run_dynamic(sc, ops.Operation(policy="threshold", capacity_share=None, retrain_every=None), lp)
    assert res2.rows[["day", "y", "archetype", "amount"]].equals(rows[["day", "y", "archetype", "amount"]])
    assert len(res2.retrains) == 1


def test_dynamic_runs_are_deterministic():
    """`dynamic_labels.py --resume` keeps finished runs and the audit compares reruns row by row (section 6.11): both
    rely on a run being a function of the scenario, the operation and the label process alone."""
    sc = ops.Scenario(days=44, warmup=20, rows_per_day=400, fraud_rate=0.02, seed=5, novel_start=30, novel_share=0.5)
    op = ops.Operation(policy="deployed_risk", capacity_share=0.02, tpr=0.75, tnr=0.75, retrain_every=10,
                       train_on="matured")
    lp = ops.LabelProcess(regime="realistic", delay=5, maturity=8)
    a, b = ops.run_dynamic(sc, op, lp), ops.run_dynamic(sc, op, lp)
    assert len(a.retrains) == 3
    pd.testing.assert_frame_equal(a.rows, b.rows, check_exact=True)
    assert pd.DataFrame(a.retrains).astype(str).equals(pd.DataFrame(b.retrains).astype(str))


class _Certain:
    """A model and calibrator that call every transaction certain fraud."""

    def predict_proba(self, X):
        return np.column_stack([np.zeros(len(X)), np.ones(len(X))])

    def predict(self, p):
        return np.ones(len(p))


class _NovelEverything:
    def score_samples(self, X):
        return np.full(len(X), -1.0)  # ood_score = 1.0, above any cutoff below it


@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "SPRINT-a06-operations: predict.score lets the OOD flag turn a confident automatic block into a review "
    "(predict.py:44-47, 'novelty overrides either automatic decision'). On seven fresh synthetic months the flagged "
    "frauds carry about 80% of fraud value, and 63-82 frauds a month that the model calls certain (calibrated "
    "p >= 0.9; 98% of such flagged rows are fraud) go to review instead of being blocked: the deployed rule "
    "auto-blocks 8% of fraud value (4-14%) where the band alone blocks 58% (40-80%), and each of those frauds then "
    "depends on review capacity and analyst accuracy. Novelty should only escalate (allow -> review), never "
    "de-escalate (docs/operational_realism_audit.md, OPS-01)."))
def test_novelty_never_turns_a_confident_block_into_a_review():
    from fraud_detection import predict, synth
    from fraud_detection.features import engineer, to_matrix

    df = synth.generate(400, 0.05, seed=2).drop(columns=["isFlaggedFraud"])
    X, _ = to_matrix(engineer(df.drop(columns=["isFraud"])))
    bundle = {"name": "fake", "model": _Certain(), "columns": list(X.columns), "threshold": 0.5,
              "calibrator": _Certain(), "cost_threshold": 1 / 11, "review_band": [0.0091, 0.9],
              "ood": {"detector": _NovelEverything(), "cutoff": 0.5, "flag_rate": 0.01,
                      "bounds": {c: (float("-inf"), float("inf")) for c in X.columns}}}
    out = predict.score(df.drop(columns=["isFraud"]), bundle)
    assert (out["calibrated_probability"] >= 0.9).all() and out["is_ood"].all()
    assert (out["decision"] == "fraud").all()  # certain fraud stays blocked whether or not it looks novel


def test_adaptive_fraudsters_move_towards_what_gets_through():
    sc = ops.Scenario(days=62, warmup=20, rows_per_day=300, fraud_rate=0.03, seed=5, novel_start=None, adaptive=True,
                      adapt_eta=6.0)
    res = ops.run_dynamic(sc, ops.Operation(policy="threshold", capacity_share=None, retrain_every=None),
                          ops.LabelProcess(regime="oracle"))
    mix = pd.DataFrame(res.mix).set_index("period_start")
    assert np.allclose(mix.sum(axis=1), 1.0, atol=1e-3)  # the logged mix is rounded to 4 decimals
    rows = res.rows[res.rows.y == 1]
    got = rows.assign(ok=rows.state.isin(ops.EXECUTED)).groupby("archetype").ok.mean()
    best = got.idxmax()
    assert best != "base" and got[best] > got["base"] + 0.3  # a static threshold model misses a new archetype
    assert mix[best].iloc[-1] > mix[best].iloc[0] + 0.3  # and the fraudsters move to it
    assert mix["base"].iloc[0] > 0.9


def test_fraudsters_rewards_count_approvals_or_money():
    arch = np.array(["base"] * 4 + ["small_amounts"] * 4 + ["merchant_collusion"] * 4)
    got = np.array([1, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0], dtype=bool)
    amount = np.array([1000.0] * 4 + [10.0] * 4 + [5000.0] * 4)
    seen, by_count = ops.adapt_rewards(arch, got, amount, "success")
    assert dict(zip(ops.ARCHETYPES, seen, strict=True)) == {"base": True, "partial_drain": False,
                                                           "small_amounts": True, "merchant_collusion": True}
    assert dict(zip(ops.ARCHETYPES, by_count, strict=True)) == {"base": 0.25, "partial_drain": 0.0,
                                                               "small_amounts": 1.0, "merchant_collusion": 0.5}
    _, by_value = ops.adapt_rewards(arch, got, amount, "value")  # 250, -, 10 and 2,500 taken per attempt
    assert np.allclose(by_value, [0.1, 0.0, 0.004, 1.0])
    _, nothing = ops.adapt_rewards(arch, np.zeros(12, dtype=bool), amount, "value")
    assert (nothing == 0).all()  # nothing went through: no division by zero
    with pytest.raises(ValueError, match="adapt_objective"):
        ops.adapt_rewards(arch, got, amount, "profit")


def test_money_seeking_fraudsters_see_the_same_stream_and_part_ways():
    base = dict(days=62, warmup=20, rows_per_day=300, fraud_rate=0.03, seed=5, novel_start=None, adaptive=True,
                adapt_eta=6.0)
    op, lp = ops.Operation(policy="threshold", capacity_share=None, retrain_every=None), ops.LabelProcess("oracle")
    by_count = ops.run_dynamic(ops.Scenario(**base), op, lp)
    by_value = ops.run_dynamic(ops.Scenario(**base, adapt_objective="value"), op, lp)
    m_count = pd.DataFrame(by_count.mix).set_index("period_start")
    m_value = pd.DataFrame(by_value.mix).set_index("period_start")
    assert m_count.iloc[0].equals(m_value.iloc[0])  # nothing has been observed yet
    assert not m_count.iloc[-1].equals(m_value.iloc[-1])
    assert np.allclose(m_value.sum(axis=1), 1.0, atol=1e-3)
    first = by_count.rows.day < 34  # the first period after the warm-up: the same mix, hence the same transactions
    assert by_count.rows[first][["y", "archetype", "amount"]].equals(by_value.rows[first][["y", "archetype", "amount"]])
    with pytest.raises(ValueError, match="adapt_objective"):
        ops.Scenario(adapt_objective="profit")


@pytest.mark.parametrize("a,lo,hi", [(0.85, 0.0173, 0.362), (0.90, 0.0110, 0.474), (0.95, 0.0052, 0.655),
                                     (0.99, 0.0010, 0.908)])
def test_review_is_the_cheapest_action_only_inside_the_closed_form_region(a, lo, hi):
    """Under the project's 10:1 costs and its flat analyst model, review beats both automatic actions exactly for
    (1 - a) / (1 + 9a) < p < a / (10 - 9a): the table in docs/operational_realism_audit.md, section 3. The deployed
    band's upper edge (0.9) is inside that region only for analysts above 98.9% accuracy."""
    assert (1 - a) / (1 + 9 * a) == pytest.approx(lo, abs=5e-5) and a / (10 - 9 * a) == pytest.approx(hi, abs=5e-4)
    p = np.linspace(0.0005, 0.9995, 4000)
    c_allow, c_block, c_review = ops.expected_action_costs(p, np.ones_like(p), ops.COUNT, a, a)
    cheapest = (c_review < c_allow) & (c_review < c_block)
    assert np.array_equal(cheapest, (p > (1 - a) / (1 + 9 * a)) & (p < a / (10 - 9 * a)))
    at_band_top = ops.expected_action_costs(np.array([0.9]), np.ones(1), ops.COUNT, a, a)
    assert (at_band_top[2][0] < at_band_top[1][0]) == (a > 9 / 9.1)
