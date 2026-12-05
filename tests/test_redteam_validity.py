"""Validator fixes from the attack-validity review (src/fraud_detection/redteam/constraints.py).

Each test tampers with transactions the simulator built and checks the validator names the impossibility, and that
the simulator's own output still passes. Findings covered: recording variants that disagree or carry the wrong
weights (V14, V15), accounts the ledger has never seen (V16), the recording test counting each piece once and the
per-row parent check (V13), the pre-campaign 24-hour count expiring after 24 hours (V10), and plan conformance
(`validate_plan`, P0-P4)."""

import numpy as np
import pandas as pd
import pytest

from fraud_detection import adversarial
from fraud_detection.redteam import constraints as C
from fraud_detection.redteam import simulator as sim


def _profiles(n=50, seed=1):
    r = np.random.default_rng(seed)
    cols = list(sim.MULE_COLS)
    reused = pd.DataFrame(np.column_stack([r.integers(2, 6, n), r.uniform(1e3, 5e4, n), r.integers(0, 3, n),
                                           r.uniform(0, 1e4, n)]), columns=cols)
    aged = pd.DataFrame(np.column_stack([r.integers(3, 40, n), r.uniform(1e3, 1e5, n), r.integers(1, 3, n),
                                         r.uniform(0, 5e4, n)]), columns=cols)
    return {"reused": reused, "aged": aged}


@pytest.fixture(scope="module")
def world():
    rng = np.random.default_rng(3)
    V = sim.draw_victims(12, rng)
    V.loc[:5, "balance"] = 100_000.0  # several multi-piece campaigns for every capped plan
    M = sim.draw_mules(len(V), _profiles(), rng)
    return V, M


def _check(rows, world_name, V, M):
    return C.validate(rows, world_name, sim.victim_registry(V), sim.mule_registry(V, M, rows))


def _codes(viol):
    return C.summarise(viol)["violations"]


def _build(V, M, plan, world_name):
    return sim.build(V, M, sim.campaigns(V, [plan]), world_name)


@pytest.mark.parametrize("world_name", C.WORLDS)
def test_simulator_output_passes_every_check(world, world_name):
    V, M = world
    camps = pd.concat([sim.campaigns(V, sim.plan_grid()), sim.naive_campaigns(V)], ignore_index=True)
    rows = sim.build(V, M, camps, world_name)
    assert C.summarise(_check(rows, world_name, V, M))["valid_share"] == 1.0, _codes(_check(rows, world_name, V, M))
    assert C.summarise(C.validate_plan(rows, camps))["valid_share"] == 1.0
    # the population test counts each piece once, so the simulator's two weighted variants pass it
    _, s = C.validate_attack(rows, world_name, sim.victim_registry(V), sim.mule_registry(V, M, rows))
    assert s["valid_share"] == 1.0, s


# ------------------------------------------------------------------------------------------- V14, V15: variants
def _recorded(world):
    V, M = world
    return _build(V, M, sim.Plan("TRANSFER", 1.0, 20_000.0, 1, "fresh"), "recorded")


def _flagged_pieces(rows, viol, code):
    hit = rows[[code in v for v in viol]]
    return hit.groupby(["campaign", "piece"]).size()


@pytest.mark.parametrize("piece, edit", [
    # the first piece's second variant claims a 5M balance (V7 used to check only the first row)
    (0, lambda r, s: r.assign(oldbalanceOrg=np.where(s, 5e6, r["oldbalanceOrg"]),
                              newbalanceOrig=np.where(s, 5e6 - r["amount"], r["newbalanceOrig"]))),
    # a later piece's second variant moves a cent, with balances kept consistent
    (2, lambda r, s: r.assign(amount=np.where(s, 0.01, r["amount"]),
                              newbalanceOrig=np.where(s, r["oldbalanceOrg"] - 0.01, r["newbalanceOrig"]),
                              newbalanceDest=np.where(s, r["oldbalanceDest"] + 0.01, r["newbalanceDest"]))),
    (1, lambda r, s: r.assign(type=np.where(s, "CASH_OUT", r["type"]))),
])
def test_recording_variants_must_be_one_transaction(world, piece, edit):
    V, M = world
    rows = _recorded(world)
    sel = ((rows["piece"] == piece) & (rows["variant"] == "updated")).to_numpy()
    bad = edit(rows.copy(), sel)
    viol = _check(bad, "recorded", V, M)
    per_piece = _flagged_pieces(bad, viol, "V14_variants_agree")
    assert len(per_piece) and (per_piece == 2).all()  # both variants of each broken piece
    assert set(per_piece.index.get_level_values("piece")) == {piece}


@pytest.mark.parametrize("weights", [(0.01, 0.99), (0.8, 0.3), (1.2, -0.2), (0.5, 0.5)])
def test_variant_weights_must_be_the_worlds_probabilities(world, weights):
    V, M = world
    rows = _recorded(world)
    bad = rows.assign(weight=np.where(rows["variant"] == "unchanged", *weights))
    viol = _check(bad, "recorded", V, M)
    assert all("V15_variant_weights" in v for v in viol)
    # in the ledger world a single variant must carry weight 1
    ledger = _build(V, M, sim.Plan("TRANSFER", 1.0, 20_000.0, 1, "fresh"), "ledger")
    assert "V15_variant_weights" in _codes(_check(ledger.assign(weight=0.7), "ledger", V, M))


# ------------------------------------------------------------------------------------------- V16: unknown accounts
def test_accounts_unknown_to_the_registry_are_rejected(world):
    V, M = world
    rows = _build(V, M, sim.Plan("TRANSFER", 1.0, 20_000.0, 1, "fresh"), "ledger")
    reg_v, reg_m = sim.victim_registry(V), sim.mule_registry(V, M, rows)
    # an unregistered mule with an invented aged history, at a fresh mule's cost
    bad = rows.assign(nameDest=rows["nameDest"] + "_x", dest_prior_txns=rows["dest_prior_txns"] + 40,
                      dest_prior_amount=rows["dest_prior_amount"] + 250_000,
                      dest_prior_txns_24h=rows["dest_prior_txns_24h"] + 2,
                      oldbalanceDest=rows["oldbalanceDest"] + 50_000, newbalanceDest=rows["newbalanceDest"] + 50_000)
    viol = C.validate(bad, "ledger", reg_v, reg_m)
    assert all("V16_known_account" in v for v in viol)
    # an unregistered victim with an invented balance and a step before any takeover
    bad = rows.assign(nameOrig=rows["nameOrig"] + "_x", oldbalanceOrg=rows["oldbalanceOrg"] + 1e6,
                      newbalanceOrig=rows["newbalanceOrig"] + 1e6, step=rows["step"] - 500)
    assert all("V16_known_account" in v for v in C.validate(bad, "ledger", reg_v, reg_m))
    # without registries nothing changes: the check needs a ledger to compare with
    assert "V16_known_account" not in _codes(C.validate(bad, "ledger"))


# ------------------------------------------------------------------------------------------- V13: recording
def _legacy_input(n=500, seed=0):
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
    df["campaign"] = np.arange(n)
    return df


def _victims(df):
    return df.set_index("nameOrig")[["oldbalanceOrg", "step"]].rename(columns={"oldbalanceOrg": "balance"})


def test_recording_test_counts_each_piece_once(world):
    V, M = world
    rows = sim.build(V, M, sim.naive_campaigns(V), "recorded")
    rec = C.recording_test(rows)
    assert rec["ok"] and rec["n"] == rows.drop_duplicates(["campaign", "piece"]).shape[0]
    assert rec["updated_share"] == pytest.approx(1 - C.P_DEST_UNCHANGED)
    # without weights each row is a piece: an all-updated population still fails
    df = _legacy_input(200)
    assert not C.recording_test(df.assign(newbalanceDest=df["oldbalanceDest"] + df["amount"]))["ok"]


def test_parent_check_catches_a_chosen_recording_the_binomial_misses():
    df = _legacy_input()
    victims, parents = _victims(df), df.set_index("campaign")
    _, clean = C.validate_attack(df, "recorded", victims, parents=parents)
    assert clean["valid_share"] == 1.0 and clean["recording"]["method"] == "parents"
    # the attacker gives the consistent record to the largest 20% of thefts: the share is right, the choice is not
    top = (df["amount"].rank(ascending=False) <= 0.2 * len(df)).to_numpy()
    att = df.assign(newbalanceDest=np.where(top, df["oldbalanceDest"] + df["amount"], df["oldbalanceDest"]).round(2))
    _, s = C.validate_attack(att, "recorded", victims)
    assert s["valid_share"] == 1.0  # the population test cannot see which rows were chosen
    viol, s = C.validate_attack(att, "recorded", victims, parents=parents)
    p_unchanged = (df["newbalanceDest"] == df["oldbalanceDest"]).to_numpy()
    p_updated = ~p_unchanged
    v13 = np.array(["V13_recording_not_chosen" in v for v in viol])
    assert (v13 == ((top & p_unchanged) | (~top & p_updated))).all()
    # consistent_dest: only the rows whose parent was left unchanged chose their recording
    viol, _ = C.validate_attack(adversarial.consistent_dest(df, None), "recorded", victims, parents=parents)
    assert (np.array(["V13_recording_not_chosen" in v for v in viol]) == p_unchanged).all()
    # a campaign without a parent cannot be checked, so it fails
    viol, _ = C.validate_attack(df, "recorded", victims, parents=parents.iloc[1:])
    assert "V13_recording_not_chosen" in viol.iloc[0] and not any("V13" in c for v in viol.iloc[1:] for c in v)


def test_parent_check_follows_split_pieces_to_their_parent():
    df = _legacy_input(40)
    victims, parents = _victims(df), df.set_index("campaign")
    att = adversarial.split_transaction(df.drop(columns="campaign"), np.random.default_rng(0))
    att["campaign"] = att.pop("attack_group").astype(int)
    att["piece"] = att.groupby("campaign").cumcount()
    viol, _ = C.validate_attack(att, "recorded", victims, parents=parents)
    parent_updated = (df["newbalanceDest"] != df["oldbalanceDest"]).to_numpy()[att["campaign"].to_numpy()]
    # the pieces copy the parent's record, which is stale for every piece of an updated parent
    assert (np.array(["V13_recording_not_chosen" in v for v in viol]) == parent_updated).all()


# ------------------------------------------------------------------------------------------- V10: 24-hour state
@pytest.mark.parametrize("gap, rotate", [(25, False), (25, True), (1, False)])
def test_pre_campaign_24h_count_expires_after_24_hours(gap, rotate):
    V = sim.draw_victims(1, np.random.default_rng(0))
    V["balance"] = 100_000.0
    M = {k: np.zeros((1, sim.MAX_PIECES, 4)) for k in sim.MULE_KINDS}
    M["reused"][0, :] = [2, 5_000.0, 1, 100.0]  # two prior transactions, one of them in the last 24 hours
    rows = sim.build(V, M, sim.campaigns(V, [sim.Plan("CASH_OUT", 1.0, 10_000.0, gap, "reused", rotate)]), "ledger")
    viol = _check(rows, "ledger", V, M)
    assert C.summarise(viol)["valid_share"] == 1.0, _codes(viol)
    late = (rows["step"] - rows["step"].min() >= C.WINDOW).to_numpy()
    if gap == 25:
        assert late[1:].all() and (rows.loc[late, "dest_prior_txns_24h"] == 0).all()
        # the old stationary state, still counting a transaction now more than 24 hours old, is impossible
        stale = rows.assign(dest_prior_txns_24h=np.where(late, 1.0, rows["dest_prior_txns_24h"]))
        v10 = np.array(["V10_history" in v for v in _check(stale, "ledger", V, M)])
        assert (v10 == late).all()
    else:
        assert not late.any()
        # within 24 hours the state's 24-hour count is still visible: dropping it is caught
        dropped = rows.assign(dest_prior_txns_24h=rows["dest_prior_txns_24h"] - 1)
        assert all("V10_history" in v for v in _check(dropped, "ledger", V, M))


# ------------------------------------------------------------------------------------------- plan conformance
PLAN = sim.Plan("TRANSFER", 1.0, 20_000.0, 1, "fresh")


def _plan_rows(world):
    V, M = world
    camps = pd.concat([sim.campaigns(V, [PLAN]), sim.naive_campaigns(V)], ignore_index=True)
    return sim.build(V, M, camps, "ledger"), camps


def test_plan_conformance_accepts_the_plans_own_rows(world):
    rows, camps = _plan_rows(world)
    assert C.summarise(C.validate_plan(rows, camps))["valid_share"] == 1.0


@pytest.mark.parametrize("edit, code", [
    (lambda r, s: r.assign(amount=np.where(s, 20_000.0 + 1, r["amount"])), "P1_plan_cap"),
    (lambda r, s: r.assign(type=np.where(s, "CASH_OUT", r["type"])), "P2_plan_type"),
    (lambda r, s: r.assign(step=np.where(s, r["step"] + 3, r["step"])), "P3_plan_gap"),
    (lambda r, s: r.assign(campaign=np.where(s, 10_000, r["campaign"])), "P0_plan_known"),
])
def test_plan_conformance_names_each_departure(world, edit, code):
    rows, camps = _plan_rows(world)
    sel = ((rows["campaign"] == 0) & (rows["piece"] == 2)).to_numpy()
    assert sel.any()
    viol = C.validate_plan(edit(rows.copy(), sel), camps)
    hit = np.array([code in v for v in viol])
    assert hit[sel].all()
    assert not hit[(rows["campaign"] != 0).to_numpy()].any()


def test_plan_conformance_piece_count_and_naive(world):
    rows, camps = _plan_rows(world)
    c0 = rows[rows["campaign"] == 0]
    last, k = c0.iloc[[-1]], int(c0["piece"].max())
    # continue campaign 0 at its own gap and cap until it has MAX_PIECES + 1 pieces
    more = pd.concat([last.assign(piece=p, step=last["step"] + p - k) for p in range(k + 1, sim.MAX_PIECES + 1)])
    big = pd.concat([rows, more], ignore_index=True)
    viol = C.validate_plan(big, camps)
    assert _codes(viol) == {"P4_plan_pieces": int((big["campaign"] == 0).sum())}
    # the naive plan has no cap and no gap: a one-transaction drain of any size conforms
    naive_ids = camps.index[camps["plan"] == "naive"]
    naive = rows[rows["campaign"].isin(naive_ids)]
    assert naive["amount"].max() > 20_000
    assert C.summarise(C.validate_plan(naive, camps))["valid_share"] == 1.0
    assert "P2_plan_type" in _codes(C.validate_plan(naive.assign(type="PAYMENT"), camps))
