"""Attack-validity tests for the red-team study (src/fraud_detection/redteam).

The validator is the study's referee: an attack only counts if its transactions could exist. So these tests check
both directions. Everything the simulator builds must pass, in both worlds, for every plan. Each specific impossible
edit, including the ones the legacy attacks make, must be caught and named."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection import adversarial
from fraud_detection.features import engineer, to_matrix
from fraud_detection.redteam import attacks as A
from fraud_detection.redteam import constraints as C
from fraud_detection.redteam import harness as H
from fraud_detection.redteam import simulator as sim
from fraud_detection.redteam import systems as S
from fraud_detection.sequence import add_history


def _profiles(rng, n=50):
    cols = list(sim.MULE_COLS)
    reused = pd.DataFrame(np.column_stack([rng.integers(1, 6, n), rng.uniform(1e3, 5e4, n), rng.integers(0, 2, n),
                                           rng.uniform(0, 1e4, n)]), columns=cols)
    aged = pd.DataFrame(np.column_stack([rng.integers(1, 40, n), rng.uniform(1e3, 1e5, n), rng.integers(0, 3, n),
                                         rng.uniform(0, 5e4, n)]), columns=cols)
    return {"reused": reused, "aged": aged}


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(3)
    V = sim.draw_victims(12, rng)
    M = sim.draw_mules(len(V), _profiles(rng), rng)
    return V, M


def _check(rows, world_name, V, M):
    return C.validate(rows, world_name, sim.victim_registry(V), sim.mule_registry(V, M, rows))


@pytest.mark.parametrize("world_name", C.WORLDS)
def test_every_simulated_campaign_is_a_valid_transaction(world, world_name):
    V, M = world
    camps = pd.concat([sim.campaigns(V, sim.plan_grid()), sim.naive_campaigns(V)], ignore_index=True)
    rows = sim.build(V, M, camps, world_name)
    viol = _check(rows, world_name, V, M)
    assert C.summarise(viol)["valid_share"] == 1.0, C.summarise(viol)["violations"]
    # each piece's recording variants are a probability distribution
    w = rows.groupby(["campaign", "piece"])["weight"].sum()
    assert np.allclose(w, 1.0)
    # the theft never exceeds the balance and never goes negative
    assert (rows["newbalanceOrig"] >= -C.TOL).all()
    taken = rows.drop_duplicates(["campaign", "piece"]).groupby("campaign")["amount"].sum()
    bal = V["balance"].to_numpy()[camps["victim"].to_numpy()]
    assert (taken.to_numpy() <= bal + C.TOL).all()


def test_simulated_history_matches_the_training_feature_definition(world):
    """The simulator's history columns must equal what `sequence.add_history` computes on the same transactions,
    for a fresh mule and a victim with no past, so the model sees exactly the features it was trained on."""
    V, M = world
    for gap in sim.GAPS:
        plan = sim.Plan("TRANSFER", 1.0, 10_000.0, gap, "fresh", False)
        rows = sim.build(V, M, sim.campaigns(V, [plan]), "ledger")
        for cid, g in rows.groupby("campaign"):
            del cid
            ref = add_history(add_history(g.drop(columns=list(C.HISTORY)), "nameDest", "dest"), "nameOrig", "orig")
            for c in C.HISTORY:
                assert np.allclose(g[c].to_numpy(), ref[c].to_numpy()), (gap, c)


def test_realtime_counts_include_the_same_hour():
    V = sim.draw_victims(1, np.random.default_rng(0))
    V["balance"] = 100_000.0
    M = sim.draw_mules(1, _profiles(np.random.default_rng(0)), np.random.default_rng(0))
    for gap, expect in ((0, [0, 1, 2, 3]), (1, [0, 1, 2, 3]), (25, [0, 0, 0, 0])):
        rows = sim.build(V, M, sim.campaigns(V, [sim.Plan("CASH_OUT", 0.4, 10_000.0, gap, "fresh")]), "ledger")
        assert rows["rt_orig_txns_24h"].tolist() == expect, gap
    # the hourly history the model sees misses same-hour pieces: that is the blind spot S5 closes
    rows = sim.build(V, M, sim.campaigns(V, [sim.Plan("CASH_OUT", 0.4, 10_000.0, 0, "fresh")]), "ledger")
    assert (rows["orig_prior_txns"] == 0).all() and rows["rt_orig_txns_24h"].max() == 3


@pytest.mark.parametrize("tamper, code", [
    (lambda r: r.assign(oldbalanceDest=r["oldbalanceDest"] + 500, newbalanceDest=r["newbalanceDest"] + 500),
     "V11_mule_state"),
    (lambda r: r.assign(dest_prior_txns=np.where(r["piece"] > 0, 0, r["dest_prior_txns"])), "V10_history"),
    (lambda r: r.assign(orig_prior_txns=r["orig_prior_txns"] + 1), "V10_history"),
    (lambda r: r.assign(step=r["step"] - 1000), "V8_no_time_travel"),
    (lambda r: r.assign(type="PAYMENT"), "V5_theft_type"),
    (lambda r: r.assign(nameDest="M123"), "V6_destination_is_customer"),
    (lambda r: r.assign(amount=r["oldbalanceOrg"] * 2, newbalanceOrig=0.0), "V2_amount_within_balance"),
    (lambda r: r.assign(newbalanceOrig=r["newbalanceOrig"] + 10), "V3_origin_ledger"),
    (lambda r: r.assign(oldbalanceOrg=r["oldbalanceOrg"] * 1.5,
                        newbalanceOrig=r["oldbalanceOrg"] * 1.5 - r["amount"]), "V7_victim_balance"),
    (lambda r: r.assign(newbalanceDest=r["oldbalanceDest"] + 1), "V4_destination_record"),
])
def test_validator_catches_each_impossible_edit(world, tamper, code):
    V, M = world
    rows = sim.build(V, M, sim.campaigns(V, [sim.Plan("TRANSFER", 1.0, 50_000.0, 1, "reused")]), "ledger")
    registry = sim.mule_registry(V, M, rows)
    viol = C.validate(tamper(rows.copy()), "ledger", sim.victim_registry(V), registry)
    assert any(code in v for v in viol), C.summarise(viol)["violations"]


def test_continuity_break_is_caught_across_recording_variants(world):
    V, M = world
    rows = sim.build(V, M, sim.campaigns(V, [sim.Plan("TRANSFER", 1.0, 20_000.0, 1, "fresh")]), "recorded")
    bad = rows.copy()
    sel = bad["piece"] == 1
    bad.loc[sel, "oldbalanceOrg"] += 5
    bad.loc[sel, "newbalanceOrig"] += 5
    viol = _check(bad, "recorded", V, M)
    flagged = bad[[("V9_origin_continuity" in v) for v in viol]]
    # both recording variants of the broken piece are flagged, not just the first row
    assert len(flagged) and (flagged.groupby(["campaign", "piece"]).size() == 2).all()


def _legacy_input(n=60, seed=0):
    """Fraud rows recorded as the generator records them, with their (zero) history."""
    rng = np.random.default_rng(seed)
    bal = rng.lognormal(10, 1.6, n).round(2)
    old_d = rng.uniform(0, 1e4, n).round(2)
    unchanged = rng.random(n) < C.P_DEST_UNCHANGED
    df = pd.DataFrame({"step": rng.integers(1, 700, n), "type": "TRANSFER", "amount": bal,
                       "nameOrig": [f"C{i}" for i in range(n)], "oldbalanceOrg": bal, "newbalanceOrig": 0.0,
                       "nameDest": [f"CD{i}" for i in range(n)], "oldbalanceDest": old_d,
                       "newbalanceDest": np.where(unchanged, old_d, old_d + bal).round(2), "isFraud": 1})
    for c in C.HISTORY:
        df[c] = 0.0
    return df


def _legacy(name, df, seed=0):
    att = adversarial.ATTACKS[name](df.copy(), np.random.default_rng(seed))
    if "attack_group" in att:
        att["campaign"] = att.pop("attack_group")
        att["piece"] = att.groupby("campaign").cumcount()
    return att


def test_legacy_attacks_are_judged_by_what_they_edit():
    df = _legacy_input()
    victims = df.set_index("nameOrig")[["oldbalanceOrg", "step"]].rename(columns={"oldbalanceOrg": "balance"})
    _, clean = C.validate_attack(df, "recorded", victims)
    assert clean["valid_share"] == 1.0
    # consistent_dest: every row is individually possible, but the attacker has chosen the ledger's recording
    _, s = C.validate_attack(_legacy("consistent_dest", df), "recorded", victims)
    assert s["valid_share"] == 0.0 and "V13_recording_not_chosen" in s["violations"]
    # ... and in a correct-ledger world it is simply the world, not an attack
    _, s = C.validate_attack(_legacy("consistent_dest", df), "ledger", victims)
    assert s["valid_share"] == 1.0
    # split_transaction: the pieces copy the parent's history instead of counting each other
    _, s = C.validate_attack(_legacy("split_transaction", df), "recorded", victims)
    assert s["violations"].get("V10_history", 0) > 0
    # partial_drain changes the amount but not an updated destination record: those rows are stale
    att = _legacy("partial_drain", df)
    viol, s = C.validate_attack(att, "recorded", victims)
    was_updated = (df["newbalanceDest"] != df["oldbalanceDest"]).to_numpy()
    stale = np.array(["V4_destination_record" in v for v in viol])
    assert (stale == was_updated).all() and "V13_recording_not_chosen" not in s["violations"]


def test_recording_test_is_one_sided():
    df = _legacy_input(200)
    assert C.recording_test(df.assign(newbalanceDest=df["oldbalanceDest"] + df["amount"]))["ok"] is False
    assert C.recording_test(df.assign(newbalanceDest=df["oldbalanceDest"]))["ok"] is True


def test_feature_edits_are_detected():
    df = _legacy_input(10)
    X, _ = to_matrix(engineer(df))
    edited = X.astype(float).copy()
    edited.loc[3, "errorBalanceDest"] = 0.0
    bad = C.validate_features(edited, X.astype(float))
    assert bad.tolist() == [i == 3 for i in range(10)] or bad[3]


def test_engineer_keeps_the_simulators_history(world):
    """`engineer` must use the history columns the simulator supplies, not recompute them within the batch."""
    V, M = world
    rows = sim.build(V, M, sim.campaigns(V, [sim.Plan("TRANSFER", 1.0, 20_000.0, 1, "reused")]), "ledger")
    eng = engineer(rows[[c for c in S.RAW if c in rows]])
    assert np.allclose(eng["dest_prior_txns"].to_numpy(), rows["dest_prior_txns"].to_numpy())


def test_campaign_outcome_arithmetic():
    """Two pieces: the first reviewed for sure, the second allowed. With catch rate c the campaign evades with
    probability 1 - c, and the money is the first piece's share times (1 - c) plus the second's times (1 - c)."""
    pieces = pd.DataFrame({"campaign": [0, 0], "piece": [0, 1], "amount": [100.0, 50.0], "step": [10, 10],
                           "n_pieces": [2, 2], "start": [0, 1]})
    probs = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    camps = pd.DataFrame({"victim": [0], "plan": ["p"], "mule": ["fresh"], "rotate": [False]})
    out = H.outcomes(pieces, probs, camps, np.array([200.0]), catch=0.8, hazard=0.0)
    r = out.iloc[0]
    assert r["evade"] == pytest.approx(0.2)
    assert r["flagged"] == pytest.approx(1.0)
    assert r["money"] == pytest.approx(150 * 0.2)
    assert r["net"] == pytest.approx(150 * 0.2 - sim.MULE_COST["fresh"])
    # a block on the first piece stops everything
    out = H.outcomes(pieces, np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]), camps, np.array([200.0]))
    assert out.iloc[0]["money"] == 0 and out.iloc[0]["stop_block"] == pytest.approx(1.0)


class _Stub:
    """A model whose fraud score is the share of the balance moved: enough to test decision logic."""

    def predict_proba(self, X):
        p = np.clip(X["amountToOrigBalance"].to_numpy(float), 0, 1)
        return np.column_stack([1 - p, p])


class _Identity:
    def predict(self, p):
        return np.asarray(p)


class _Detector:
    def score_samples(self, X):
        return -np.zeros(len(X))


@pytest.fixture(scope="module")
def stub_stack(world):
    V, M = world
    rows = sim.build(V, M, sim.campaigns(V, [sim.Plan()]), "ledger")
    cols = list(to_matrix(engineer(rows[[c for c in S.RAW if c in rows]]))[0].columns)
    cols = sorted(set(cols) | {"type_CASH_OUT", "type_TRANSFER", "type_PAYMENT", "type_CASH_IN", "type_DEBIT"})
    ood = {"detector": _Detector(), "cutoff": 1.0, "bounds": {c: (-np.inf, np.inf) for c in cols}}
    best = {"name": "stub", "model": _Stub(), "columns": cols, "threshold": 0.5, "calibrator": _Identity(),
            "cost_threshold": 0.5, "review_band": [0.3, 0.9], "ood": ood}
    hard = {"name": "stub", "model": _Stub(), "columns": cols, "threshold": 0.6}
    return S.Stack(best, hard, None, _Identity(), (0.3, 0.9), 0.5)


def test_system_decisions_follow_their_definitions(world, stub_stack):
    V, M = world
    plans = [sim.Plan("TRANSFER", 1.0), sim.Plan("CASH_OUT", 0.5), sim.Plan("CASH_OUT", 0.9, 10_000.0, 0, "fresh")]
    rows = sim.build(V, M, sim.campaigns(V, plans), "ledger")
    comp = S.components(stub_stack, rows)
    share = (rows["amount"] / (rows["oldbalanceOrg"] + 1)).to_numpy()
    d0, _ = S.decisions(stub_stack, comp, "S0_model")
    assert ((d0 == "block") == (share >= 0.5)).all()
    d2, _ = S.decisions(stub_stack, comp, "S2_deployed")
    assert ((d2 == "review") == ((share >= 0.3) & (share < 0.9))).all()
    d5, r5 = S.decisions(stub_stack, comp, "S5_proposed")
    rt = rows["rt_orig_txns_24h"].to_numpy() + 1 >= S.RT_COUNT
    assert (d5[rt & (d2 == "allow")] == "review").all()  # the real-time rule catches what the score missed
    d4, r4 = S.decisions(stub_stack, comp, "S4_rules")
    assert set(d4) <= {"allow", "review"}
    big = (rows["type"] == "TRANSFER").to_numpy() & (rows["amount"] > 200_000).to_numpy()
    assert (d4[big] == "review").all()


def test_threat_models_are_complete():
    for name, tm in A.THREAT_MODELS.items():
        for k in ("tier", "family", "knowledge", "access", "adaptivity", "capabilities", "realism",
                  "constraint_aware"):
            assert k in tm, (name, k)
        assert tm["tier"] in ("realistic", "organised", "insider", "impossible")
        assert not (tm["tier"] == "impossible" and tm["constraint_aware"]), name
    # every non-impossible attack searches the same plan space, so the fixed plans must be in it
    keys = {p.key for p in sim.plan_grid()}
    assert sim.FOLK.key in keys and sim.INFORMED.key in keys
    assert all(p.key in keys for p in A.ONLINE_ARMS)


def test_white_box_never_does_worse_than_any_fixed_plan(world, stub_stack):
    V, M = world
    arena = H.make_arena(stub_stack, V, M, sim.plan_grid(), "recorded", systems=["S2_deployed"])
    out = arena.outcome("S2_deployed")
    wb = A.best_per_victim(out, A.grid_mask(out)).set_index("victim")["net"]
    for key in (sim.FOLK.key, sim.INFORMED.key):
        fixed = A.by_plan(out, key).set_index("victim")["net"]
        assert (wb >= fixed - 1e-6).all()
    # and the black-box attacker's chosen plan is one it actually tried
    rng = np.random.default_rng(0)
    bb = A.blackbox(arena, "S2_deployed", [p.key for p in sim.plan_grid()], 40, rng)
    assert bb["queries"] <= 40 and bb["plan"] in {p.key for p in sim.plan_grid()}


def test_cap_per_transaction_is_honoured(world):
    """A plan's cap is the most the attacker sends in one transaction. With at most MAX_PIECES pieces, a small cap
    limits how much can be taken; it never makes a piece larger than the cap."""
    V, M = world
    plans = [p for p in sim.plan_grid() if p.cap != sim.NO_CAP]
    camps = sim.campaigns(V, plans)
    rows = sim.build(V, M, camps, "ledger").drop_duplicates(["campaign", "piece"])
    cap = camps["cap"].to_numpy(float)[rows["campaign"].to_numpy()]
    assert (rows["amount"].to_numpy() <= cap + C.TOL).all()
    assert rows.groupby("campaign")["piece"].size().max() <= sim.MAX_PIECES
    taken = rows.groupby("campaign")["amount"].sum()
    bal = V["balance"].to_numpy(float)[camps["victim"].to_numpy()]
    want = np.minimum(np.round(bal * camps["take"].to_numpy(float), 2), camps["cap"].to_numpy(float) * sim.MAX_PIECES)
    assert np.allclose(taken.reindex(range(len(camps))).to_numpy(), want, atol=0.05)


def test_paired_difference_is_on_the_pooled_money_share():
    rng = np.random.default_rng(1)
    bal = rng.lognormal(10, 1.6, 400)
    ma, mb = bal * rng.uniform(0, 1, 400), bal * rng.uniform(0, 1, 400)
    d = H.paired_ratio_diff(ma, mb, bal)
    assert d["diff"] == pytest.approx(ma.sum() / bal.sum() - mb.sum() / bal.sum())
    assert d["ci"][0] <= d["diff"] <= d["ci"][1]
    same = H.paired_ratio_diff(ma, ma, bal)
    assert same["diff"] == 0 and same["verdict"] == "not distinguishable"


def test_velocity_only_system_uses_only_the_velocity_rule(world, stub_stack):
    V, M = world
    plans = [sim.Plan("CASH_OUT", 0.9, 10_000.0, 0, "fresh"), sim.Plan("TRANSFER", 1.0)]
    rows = sim.build(V, M, sim.campaigns(V, plans), "ledger")
    comp = S.components(stub_stack, rows)
    d3, _ = S.decisions(stub_stack, comp, "S3_full_hardened")
    dv, rv = S.decisions(stub_stack, comp, "S5v_velocity")
    d5, _ = S.decisions(stub_stack, comp, "S5_proposed")
    vel, drain = comp["rt_velocity"].to_numpy(bool), comp["rt_drain"].to_numpy(bool)
    assert (dv[vel & (d3 == "allow")] == "review").all()
    only_drain = drain & ~vel & (d3 == "allow")
    assert (dv[only_drain] == "allow").all() and (d5[only_drain] == "review").all()
    # S5v never escalates beyond S5, and never relaxes S3
    order = {"allow": 0, "review": 1, "block": 2}
    rank = np.vectorize(order.get)
    assert (rank(dv) <= rank(d5)).all() and (rank(dv) >= rank(d3)).all()


def test_structuring_is_the_online_attackers_recipe():
    keys = {p.key for p in sim.plan_grid()}
    assert sim.STRUCTURING.key in keys
    assert sim.STRUCTURING.key in {p.key for p in A.ONLINE_ARMS}
    tm = A.THREAT_MODELS["structuring"]
    assert tm["tier"] == "realistic" and tm["constraint_aware"]


def test_online_arms_share_random_numbers_until_the_blocklist_acts(stub_stack):
    """With and without the blocklist the attacker sees identical draws, so the two runs match exactly until the
    blocklist first blocks something."""
    from fraud_detection.redteam import online

    prof = _profiles(np.random.default_rng(5))
    specs = [{"system": "S2_deployed", "world": "recorded", "seed": 1, "blocklist": b} for b in (False, True)]
    off, on = online.run_many(stub_stack, specs, prof, n_victims=30, epsilon=0.3)
    hits = np.flatnonzero(on["blocklist_hit"].to_numpy())
    upto = hits[0] if len(hits) else len(on)
    cols = ["arm", "plan", "mule", "money", "detected", "pieces_executed"]
    pd.testing.assert_frame_equal(off[cols].iloc[:upto], on[cols].iloc[:upto])


def test_black_box_spends_its_budget_and_returns_a_survivor(world, stub_stack):
    V, M = world
    arena = H.make_arena(stub_stack, V, M, sim.plan_grid(), "recorded", systems=["S2_deployed"])
    keys = [p.key for p in sim.plan_grid()]
    for q in (20, 57, 200):
        bb = A.blackbox(arena, "S2_deployed", keys, q, np.random.default_rng(q))
        assert bb["queries"] == q and bb["plan"] in keys


def test_two_stage_interval_carries_between_seed_variation():
    rng = np.random.default_rng(0)
    seeds = np.repeat(np.arange(5), 200)
    # every victim in a seed shares that seed's level (one plan chosen per seed)
    level = rng.uniform(0, 1, 5)[seeds]
    money, bal = level * 100.0, np.full(len(seeds), 100.0)
    naive = H.ratio_ci(money, bal)  # victims only
    two = H.ratio_ci(money, bal, seeds)
    assert (two[1] - two[0]) > 5 * (naive[1] - naive[0])
    one = H.ratio_ci(money[:200], bal[:200], seeds[:200])
    assert one[0] == pytest.approx(one[1])  # one seed, no within-seed variation


def test_white_box_never_does_worse_than_the_naive_theft(world, stub_stack):
    V, M = world
    arena = H.make_arena(stub_stack, V, M, sim.plan_grid(), "recorded", systems=["S2_deployed"])
    out = arena.outcome("S2_deployed")
    wb = A.best_per_victim(out, A.whitebox_mask(out)).set_index("victim")["net"]
    naive = A.by_plan(out, "naive").set_index("victim")["net"]
    assert (wb >= naive - 1e-6).all()


def test_fresh_mules_are_empty_and_the_naive_destination_has_its_own_slot():
    rng = np.random.default_rng(2)
    V = sim.draw_victims(40, rng)
    assert set(V["naive_mule"]) <= {"reused", "new"}
    own = np.tile([0.0, 0.0, 0.0, 1234.0], (40, 1))
    M = sim.draw_mules(40, _profiles(rng), rng, own=own, own_kind=np.array(["new"] * 40))
    assert not M["fresh"].any()
    assert (M["new"][:, 0, 3] == 1234.0).all() and not M["new"][:, 0, :3].any()
