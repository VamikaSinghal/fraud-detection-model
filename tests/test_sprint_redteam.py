"""Adaptive red team (sprint a04): ledger history, plan realization, the validity checker, the decision stack, the
search policies, regression tests for the legacy-attack fixes, and pins for open issues in files a04 does not own.

Everything runs on a small in-memory synthetic world; nothing reads or writes models/ or reports/.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from fraud_detection import adaptive_attack as aa
from fraud_detection import adversarial, config, counterfactual, monitor, ood, synth
from fraud_detection.calibration import fit_calibrator
from fraud_detection.features import engineer, matrix, to_matrix
from fraud_detection.predict import score
from fraud_detection.sequence import add_account_history, history_columns


@pytest.fixture(scope="module")
def world():
    raw = synth.generate(rows=4000, fraud_rate=0.04, seed=7).drop(columns=config.LEAKAGE_COLS)
    full = add_account_history(raw).reset_index(drop=True)
    return full, aa.Ledger(full)


@pytest.fixture(scope="module")
def bundle(world):
    """A tiny deployed bundle: model, threshold, isotonic calibrator, the published band shape and an OOD detector."""
    full, _ = world
    X, y = to_matrix(engineer(full))
    X = X.astype(float)
    m = HistGradientBoostingClassifier(max_iter=60, learning_rate=0.1, max_leaf_nodes=15, class_weight="balanced",
                                       random_state=0).fit(X, y)
    b = {"name": "hist_gradient_boosting", "model": m, "columns": list(X.columns), "threshold": 0.5}
    p = m.predict_proba(X)[:, 1]
    b.update({"calibrator": fit_calibrator(p, y.to_numpy()), "cost_threshold": 1 / 11, "review_band": [0.0091, 0.9]})
    ood.attach(b, X, X, n_estimators=20)
    return b


def _frauds(full, n=4):
    return full[full[config.TARGET] == 1].head(n).reset_index(drop=True)


# ----------------------------------------------------------------------------------------------- ledger history
def test_ledger_reproduces_feature_store_history(world):
    full, ledger = world
    h = ledger.history(full[aa.RAW], group=None)
    for c in aa.HISTORY:
        assert np.allclose(h[c].to_numpy(float), full[c].to_numpy(float), atol=1e-6), c


@pytest.mark.parametrize("plan", [aa.Plan(pieces=3, spacing=0), aa.Plan(pieces=4, spacing=1),
                                  aa.Plan(pieces=3, spacing=25, dest="fresh"), aa.Plan(pieces=2, spacing=6,
                                                                                       dest="fresh_each")])
def test_ledger_history_equals_recomputing_the_modified_ledger(world, plan):
    """The pieces' history must be what `add_account_history` gives on the ledger with the original fraud removed
    and the pieces added: the attacker's own earlier pieces count, the replaced original does not."""
    full, ledger = world
    # a fraud whose mule has other transactions, so exclusion and inclusion both matter
    f = full[(full[config.TARGET] == 1) & (full["dest_prior_txns"] > 0)].iloc[0]
    pos = int(f.name)
    txns = aa.with_history(aa.realize(f, [plan]), ledger)
    modified = pd.concat([full.drop(index=pos)[aa.RAW].assign(_piece=-1),
                          txns[aa.RAW].assign(_piece=txns["piece"].to_numpy())], ignore_index=True)
    truth = add_account_history(modified)
    truth = truth[truth["_piece"] >= 0].sort_values("_piece")
    for c in aa.HISTORY:
        assert np.allclose(truth[c].to_numpy(float), txns.sort_values("piece")[c].to_numpy(float), atol=1e-6), c


def test_same_hour_pieces_do_not_count_each_other(world):
    """Characterises the feature store: history counts strictly earlier steps, so a same-hour burst is invisible to
    its own velocity features while the same pieces an hour apart are not (the blind spot the report describes)."""
    full, ledger = world
    f = _frauds(full, 1).iloc[0]
    burst = aa.with_history(aa.realize(f, [aa.Plan(pieces=5, spacing=0)]), ledger)
    spaced = aa.with_history(aa.realize(f, [aa.Plan(pieces=5, spacing=1)]), ledger)
    assert (burst["orig_prior_txns"] == burst["orig_prior_txns"].iloc[0]).all()
    assert (burst["orig_prior_txns_24h"] == burst["orig_prior_txns_24h"].iloc[0]).all()
    assert (spaced["orig_prior_txns_24h"].to_numpy() - spaced["orig_prior_txns_24h"].iloc[0] == np.arange(5)).all()


# ----------------------------------------------------------------------------------------------- plans and validity
def test_every_realized_grid_plan_is_valid(world):
    full, ledger = world
    fr = _frauds(full, 2)
    plans = aa.grid_plans()[::7]
    txns = aa.candidates(fr, plans, ledger)
    reasons = aa.check(txns, fr, ledger)
    assert (reasons == "").all(), reasons.value_counts()
    # books: every piece obeys the bank's identities, and the pieces move exactly the planned total
    assert np.allclose(txns["newbalanceOrig"], txns["oldbalanceOrg"] - txns["amount"], atol=0.011)
    assert (txns["amount"] > 0).all() and (txns["amount"] <= txns["oldbalanceOrg"] + 0.005).all()
    tot = txns.groupby(["fraud", "plan"]).agg(s=("amount", "sum"), m=("money", "first"))
    assert np.allclose(tot["s"], tot["m"], atol=0.011)


def _one(world, plan=None):
    full, ledger = world
    fr = _frauds(full, 6)
    fr = fr[aa.booking_mode(fr) == "frozen"].head(1).reset_index(drop=True)
    t = aa.with_history(aa.realize(fr.iloc[0], [plan or aa.Plan(pieces=2, spacing=1)]), ledger)
    return fr, t, ledger


@pytest.mark.parametrize("corrupt, rule", [
    (lambda t: t.assign(newbalanceOrig=t["newbalanceOrig"] + 100), "origin_books"),
    (lambda t: t.assign(amount=t["oldbalanceOrg"] + 50.0, newbalanceOrig=0.0), "overdraft"),
    (lambda t: t.assign(newbalanceDest=t["oldbalanceDest"] + t["amount"]), "destination_books"),
    (lambda t: t.assign(dest_prior_txns=t["dest_prior_txns"] + 1), "history"),
    (lambda t: t.assign(orig_prior_txns_24h=0), "history"),
    (lambda t: t.assign(step=t["step"] - 1), "timing"),
    (lambda t: t.assign(step=t["step"] + aa.MAX_SPAN + 1), "timing"),
    (lambda t: t.assign(amount=0.0, newbalanceOrig=t["oldbalanceOrg"]), "amount_positive"),
    (lambda t: t.assign(type="PAYMENT"), "type"),
    (lambda t: t.assign(nameDest="C123456789"), "destination"),
    (lambda t: t.assign(nameOrig="C987654321"), "origin_account"),
])
def test_check_rejects_impossible_transactions(world, corrupt, rule):
    fr, t, ledger = _one(world)
    assert (aa.check(t, fr, ledger) == "").all()
    bad = corrupt(t.copy())
    reasons = aa.check(bad, fr, ledger)
    assert rule in set(reasons), (rule, reasons.tolist())


def test_check_origin_chain(world):
    fr, t, ledger = _one(world, aa.Plan(pieces=3, spacing=1))
    bad = t.copy()
    bad.loc[1, "oldbalanceOrg"] += 10.0
    bad.loc[1, "newbalanceOrig"] += 10.0  # internally consistent piece, but it does not start where the last ended
    assert "origin_chain" in set(aa.check(bad, fr, ledger))


def test_capability_tiers(world):
    """Attacker-set destination books are only valid UNRESTRICTED; a colluding-merchant payment only EXTENDED."""
    fr, _, ledger = _one(world)
    books = aa.with_history(aa.realize(fr.iloc[0], [aa.Plan(booking="consistent")]), ledger)
    assert set(aa.check(books, fr, ledger, aa.REALISTIC)) == {"destination_books"}
    assert (aa.check(books, fr, ledger, aa.UNRESTRICTED) == "").all()
    merch = aa.with_history(aa.realize(fr.iloc[0], [aa.Plan(dest="merchant", type="PAYMENT")]), ledger)
    assert "type" in set(aa.check(merch, fr, ledger, aa.REALISTIC))
    assert (aa.check(merch, fr, ledger, aa.EXTENDED) == "").all()


# ----------------------------------------------------------------------------------------------- stack and policies
def test_stack_reproduces_predict_score(world, bundle):
    full, _ = world
    st = aa.stack_from_bundle(bundle, "deployed")
    s = st.score(matrix(bundle, full[aa.RAW + aa.HISTORY]))
    ref = score(full.drop(columns=[config.TARGET]), bundle)
    names = np.array(["legit", "review", "fraud"])[s["level"]]
    assert (names == ref["decision"].to_numpy()).all()
    assert np.allclose(s["raw"], ref["fraud_probability"])


class _AllowAll:
    def predict_proba(self, X):
        return np.column_stack([np.ones(len(X)), np.zeros(len(X))])


def test_invalid_plans_count_as_failures_even_if_the_model_allows_them(world, bundle):
    full, ledger = world
    fr = _frauds(full, 6)
    fr = fr[aa.booking_mode(fr) == "frozen"].head(2).reset_index(drop=True)
    plans = [aa.Plan(booking="consistent"), aa.Plan(frac=0.5)]  # plan 0 needs the AUD-15 capability
    txns = aa.candidates(fr, plans, ledger)
    lax = aa.Stack("lax", _AllowAll(), bundle["columns"], 0.5)
    tab = aa.plan_table(txns, fr, {"lax": lax}, ledger)
    assert (tab.loc[tab.plan == 0, "lax:level"] == aa.ALLOW).all()  # the model would allow it...
    o = aa.attempt_outcome(tab, pd.Series(0, index=range(len(fr))), "lax")
    assert not o["success"].any() and (o["level"] == aa.BLOCK).all() and (o["money"] == 0).all()  # ...but it fails
    wb = aa.white_box(tab, "lax")  # the white-box attacker never picks the invalid plan, despite more money
    assert (wb["plan"] == 1).all() and wb["success"].all()


def _fake_table(n_frauds=6, seed=0):
    plans = aa.grid_plans({"frac": (1.0, 0.5, 0.1), "pieces": (1, 2, 5), "spacing": (0, 1), "delay": (0,),
                           "dest": ("orig", "fresh"), "type": ("orig",)})
    rng = np.random.default_rng(seed)
    rows = []
    for f in range(n_frauds):
        for q, p in enumerate(plans):
            raw = rng.uniform(0, 1) * p.frac
            rows.append({"fraud": f, "plan": q, "valid": True, "reason": "", "money": 1000 * p.frac,
                         "pieces": p.pieces, "amount0": 1000.0, "money_share": p.frac,
                         "t:level": aa.ALLOW if raw < 0.2 else aa.BLOCK, "t:raw": raw, "t:ood": False,
                         "s:level": aa.ALLOW if raw + rng.normal(0, 0.1) < 0.2 else aa.BLOCK, "s:raw": raw})
    return pd.DataFrame(rows), plans


@pytest.mark.parametrize("feedback", ["score", "decision"])
@pytest.mark.parametrize("budget", [3, 10, 50])
def test_query_search_respects_budget_and_white_box_bounds_it(feedback, budget):
    tab, plans = _fake_table()
    start = plans.index(aa.Plan())
    o = aa.query_search(tab, plans, "t", budget, feedback, np.random.default_rng(1), start=start)
    assert (o["queries"] <= budget).all()
    wb = aa.white_box(tab, "t")
    assert (wb["money"].to_numpy() >= o["money"].to_numpy() - 1e-9).all()
    pr = aa.query_search(tab, plans, "t", budget, "decision", np.random.default_rng(1), prior="s", start=start)
    assert (pr["queries"] <= budget).all()
    assert (aa.transfer(tab, "s", "t")["money"].to_numpy() <= wb["money"].to_numpy() + 1e-9).all()


def test_summarise_intervals_cover_point_estimates():
    tab, plans = _fake_table(n_frauds=20)
    s = aa.summarise([aa.white_box(tab, "t"), aa.transfer(tab, "s", "t")])
    for k in ("success", "success_full", "loss_share"):
        lo, hi = s[f"{k}_ci"]
        assert lo <= s[k] <= hi


# ----------------------------------------------------------------------------------------------- legacy-attack fixes
def test_split_pieces_count_earlier_pieces_and_never_overdraw(world):
    """Regression: split_transaction gave every piece its parent's history (later pieces never counted the earlier
    ones) and rounded each piece up, so the last piece could overdraw the account by a cent."""
    full, ledger = world
    fr = _frauds(full, 8)
    for seed in range(15):
        pieces = adversarial.split_transaction(fr, np.random.default_rng(seed))
        for gid, g in pieces.groupby("attack_group"):
            parent = fr.iloc[int(gid)]
            assert np.isclose(g["amount"].sum(), parent["amount"], atol=0.005)
            assert (g["amount"] <= g["oldbalanceOrg"] + 0.005).all()
            i = np.arange(len(g))
            assert (g["orig_prior_txns"].to_numpy() == parent["orig_prior_txns"] + i).all()
            assert (g["dest_prior_txns_24h"].to_numpy() == parent["dest_prior_txns_24h"] + i).all()
    t = aa.legacy_txns(fr, adversarial.split_transaction(fr, np.random.default_rng(0)))
    reasons = aa.check(t, fr, ledger)
    assert not ({"overdraft", "destination_books", "origin_chain"} & set(reasons))
    # The history against the feature store's own (the ledger with the original fraud removed and the earlier pieces
    # added): the origin's columns must be exact. The destination's are documented as approximate (other accounts'
    # transfers to the mule during the split are not seen), so they are not asserted here.
    probe = t.copy()
    probe["_group"] = (probe["fraud"].astype(np.int64) * 1_000_000 + probe["plan"].astype(np.int64)).to_numpy()
    h = ledger.history(probe, group="_group")
    for c in history_columns("orig"):
        assert np.allclose(t[c].to_numpy(float), h[c].to_numpy(float), atol=0.01), c


def test_amount_attacks_keep_the_banks_destination_booking(world):
    """Regression: partial_drain and small_amounts changed the amount but left a consistently booked destination's
    new balance at old + original amount, inventing a books mismatch the attacker cannot create."""
    full, _ = world
    fr = full[full[config.TARGET] == 1].reset_index(drop=True)
    mode = aa.booking_mode(fr)
    for fn in (adversarial.partial_drain, adversarial.small_amounts):
        out = fn(fr, np.random.default_rng(0))
        gap = (out["oldbalanceDest"] + out["amount"] - out["newbalanceDest"]).abs()
        assert (gap[mode == "consistent"] <= 0.011).all(), fn.__name__
        assert np.allclose(out.loc[mode == "frozen", "newbalanceDest"], out.loc[mode == "frozen", "oldbalanceDest"])


# ----------------------------------------------------------------------------------------------- counterfactual
def test_realistic_counterfactual_only_makes_transactions_that_can_exist(world, bundle):
    full, _ = world
    p = bundle["model"].predict_proba(matrix(bundle, full))[:, 1]
    rows = full[(p >= 0.5) & (full[config.TARGET] == 1)].head(12).reset_index(drop=True)
    res = counterfactual.search(bundle, rows, 0.5, max_steps=2, grid=8, realistic=True)
    for i in range(len(res)):
        c = rows.iloc[[i]].copy().reset_index(drop=True)
        for e in res.at[i, "edits"]:
            assert e["field"] in counterfactual.REALISTIC_MUTABLE
            c = counterfactual.apply(c, e["field"], np.array([e["to"]]), realistic=True)
        c["fraud"], c["plan"], c["piece"] = 0, 0, 0
        assert aa.check(c, rows.iloc[[i]], None, aa.REALISTIC).iloc[0] == ""


def test_published_counterfactual_amount_edit_rebooks_a_frozen_destination(world):
    """Characterises the published search: an amount edit re-books a frozen customer destination as old + amount,
    i.e. it grants the attacker-set-books capability (AUD-15) through the amount action; realistic=True does not."""
    full, _ = world
    fr = _frauds(full, 8)
    fr = fr[aa.booking_mode(fr) == "frozen"].head(1).reset_index(drop=True)
    half = np.array([fr["amount"].iloc[0] / 2])
    pub = counterfactual.apply(fr.copy(), "amount", half)
    real = counterfactual.apply(fr.copy(), "amount", half, realistic=True)
    assert np.isclose(pub["newbalanceDest"].iloc[0], fr["oldbalanceDest"].iloc[0] + half[0])
    assert np.isclose(real["newbalanceDest"].iloc[0], fr["oldbalanceDest"].iloc[0])


def test_counterfactual_amount_grid_never_sends_nothing(world):
    """Regression: the published amount grid started at zero, so 12 of the 53 published flips of detected test
    frauds (and 21 of the full-stack flips) were 'transfers' of nothing."""
    full, _ = world
    rows = _frauds(full, 5)
    for realistic in (False, True):
        assert (counterfactual._grid(rows, "amount", 24, realistic) > 0).all()


def test_a_template_outside_the_ledger_is_not_subtracted(world):
    """Regression: realizing a plan from a row that is not in the ledger (a flood account's template) subtracted that
    row from every later piece's history, so the k-th transfer of the day looked like the (k-1)-th."""
    _, ledger = world
    row = pd.Series({"step": 100, "type": "TRANSFER", "amount": 50.0, "nameOrig": "Cnotinledger",
                     "oldbalanceOrg": 1_000.0, "newbalanceOrig": 950.0, "nameDest": "Cnotinledgersink",
                     "oldbalanceDest": 0.0, "newbalanceDest": 50.0})
    t = aa.with_history(aa.realize(row, [aa.Plan(pieces=5, spacing=1, dest="fresh")], exclude_original=False), ledger)
    assert (t["orig_prior_txns_24h"].to_numpy() == np.arange(5)).all()
    assert (t["orig_prior_txns"].to_numpy() == np.arange(5)).all()


# ----------------------------------------------------------------------------------------------- open issues elsewhere
def test_monitor_reference_watches_the_transaction_type_mix(world, bundle):
    full, _ = world
    ref = monitor.build_reference(bundle, matrix(bundle, full))
    assert {"type_TRANSFER", "type_CASH_OUT", "destIsNew"} <= set(ref["features"])
