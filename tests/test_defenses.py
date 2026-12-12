"""Tests for the unified defense framework: each one checks a property a reported claim depends on."""

import itertools
import pathlib

import numpy as np
import pandas as pd
import pytest

from fraud_detection.benchmark import loaders
from fraud_detection.benchmark import registry as dreg
from fraud_detection.defenses import attacks, design, featurize, stats, surfaces, system


@pytest.fixture(scope="module")
def paysim():
    df = loaders.load("synthetic_paysim", rows=20000, fraud_rate=0.02, seed=5)
    return df, featurize.make(dreg.get("synthetic_paysim"), df)


@pytest.fixture(scope="module")
def handbook():
    df = loaders.load("handbook_sim", n_customers=150, n_terminals=300, n_days=45, seed=6)
    return df, featurize.make(dreg.get("handbook_sim"), df)


def _same(a: pd.DataFrame, b: pd.DataFrame) -> float:
    return float(np.max(np.abs(np.nan_to_num(a.to_numpy(float), nan=-7) - np.nan_to_num(b.to_numpy(float), nan=-7))))


@pytest.mark.parametrize("which", ["paysim", "handbook"])
def test_featurizer_reproduces_benchmark_features(which, request):
    df, f = request.getfixturevalue(which)
    assert _same(f.transform(df), f.base_X) == 0.0


@pytest.mark.parametrize("which", ["paysim", "handbook"])
def test_identity_plan_changes_nothing(which, request):
    df, f = request.getfixturevalue(which)
    s = surfaces.surface_for(f.spec.key, df, salt=1)
    fr = df[df.label == 1].head(40)
    assert _same(f.transform(s.apply(fr, s.identity())), f.base_X.loc[fr.index]) == 0.0


def test_split_pieces_see_earlier_pieces_and_not_the_original(paysim):
    df, f = paysim
    s = surfaces.surface_for("synthetic_paysim", df, salt=1)
    fr = df[df.label == 1].head(5)
    X = f.transform_full(s.apply(fr, {**s.identity(), "pieces": 3}))
    base = f.base_X.loc[fr.index, "orig_prior_txns_24h"].to_numpy()
    got = X["orig_prior_txns_24h"].to_numpy().reshape(3, len(fr))
    assert np.array_equal(got, base[None, :] + np.arange(3)[:, None])  # piece i sees exactly i earlier pieces
    # delaying a fraud must not let it count its own original transaction as history
    late = f.transform_full(s.apply(fr, {**s.identity(), "delay_h": 6}))
    assert np.all(late["orig_prior_txns_24h"].to_numpy() == base)


def test_paysim_plans_respect_the_ledger(paysim):
    df, _ = paysim
    s = surfaces.surface_for("synthetic_paysim", df, salt=1)
    fr = df[df.label == 1].head(30)
    for plan in s.plans(realistic_only=True)[::7]:
        r = s.apply(fr, plan)
        moved = r.groupby("unit")["amount"].sum().to_numpy()
        assert np.all(moved <= fr["raw__oldbalanceOrg"].to_numpy() + 0.05 * s.pieces(plan) + 1e-6)
        assert np.allclose(np.maximum(r["raw__oldbalanceOrg"] - r["amount"], 0), r["raw__newbalanceOrig"], atol=0.02)
        assert (r["raw__newbalanceOrig"] >= 0).all() and (r["value_share"] <= 1 + 1e-9).all()
        assert set(r["piece"]) == set(range(s.pieces(plan)))


def test_unrealistic_capabilities_are_marked():
    s = surfaces.SURFACES["synthetic_paysim"]
    plans = s.plans()
    assert all(s.is_realistic(p) == (p["dest_consistent"] == 0) for p in plans)
    assert len(s.plans(realistic_only=True)) == len(plans) // 2


def _toy_grid(k_list, n=3):
    plans = [{"pieces": k} for k in k_list]
    rows, start, pos = [], [], 0
    for i, k in enumerate(k_list):
        start.append(pos)
        for j in range(k):
            rows.append(pd.DataFrame({"plan": i, "piece": j, "value_share": 1.0 / k, "unit": np.arange(n)}))
        pos += k * n
    return attacks.Grid(plans=plans, effort=np.zeros(len(k_list)), realistic=np.ones(len(k_list), bool),
                        k=np.array(k_list), n=n, rows=pd.concat(rows, ignore_index=True), start=np.array(start),
                        scripted={})


def test_outcomes_are_sequential():
    g = _toy_grid([1, 2])
    block = np.zeros(len(g.rows), bool)
    defer = np.zeros(len(g.rows), bool)
    # plan 1 (two pieces), fraud 0: the second piece is blocked -> only the first half moves
    block[g.start[1] + 1 * g.n + 0] = True
    # plan 1, fraud 1: the first piece is deferred and review stops half of deferred frauds
    defer[g.start[1] + 0 * g.n + 1] = True
    out = attacks.outcomes(g, block, defer, stop_deferred=0.5)
    assert out["stolen"][1, 0] == pytest.approx(0.5) and out["catch"][1, 0] == pytest.approx(1.0)
    assert out["stolen"][1, 1] == pytest.approx(0.5 * 0.5 + 0.5 * 0.5)  # each half moves only if piece 1 passed
    assert out["deferred"][1, 1] == pytest.approx(1.0) and out["blocked"][1, 0] == pytest.approx(1.0)
    assert out["stolen"][0, 2] == pytest.approx(1.0) and out["catch"][0, 2] == 0.0


def test_stronger_threats_never_do_worse():
    rng = np.random.default_rng(0)
    surf = surfaces.SURFACES["synthetic_paysim"]
    plans = surf.plans()
    n = 50
    grid = attacks.Grid(plans=plans, effort=np.array([surf.effort(p) for p in plans]),
                        realistic=np.array([surf.is_realistic(p) for p in plans]),
                        k=np.array([surf.pieces(p) for p in plans]), n=n, rows=pd.DataFrame(),
                        start=np.zeros(len(plans), int), scripted={"a": 1, "b": 2})
    for _ in range(20):
        u_t = rng.random((len(plans), n))
        u_s = u_t + rng.normal(0, 0.5, u_t.shape)  # an imperfect surrogate
        ch = attacks.choose_all(grid, u_s, u_t, {"small": 0.2, "realistic": 0.5},
                                {"limited_budget": 1, "realistic": 5, "adaptive": 20}, rng.choice([1, 2], n))
        val = {k: u_t[c, np.arange(n)] for k, c in ch.items()}
        assert np.all(val["whitebox"] >= val["adaptive"] - 1e-12)
        assert np.all(val["adaptive"] >= val["realistic"] - 1e-12)
        assert np.all(val["realistic"] >= val["limited_budget"] - 1e-12)
        assert np.all(val["realistic"] >= val["defense_aware"] - 1e-12)
        assert grid.realistic[ch["realistic"]].all() and (grid.effort[ch["realistic"]] <= 0.5 + 1e-9).all()
        # the limited-budget attacker is realistic too: bank-side levers are only for the unconstrained attacker
        assert grid.realistic[ch["limited_budget"]].all() and (grid.effort[ch["limited_budget"]] <= 0.2 + 1e-9).all()


def _signals(n, rng, fraud_rate=0.05):
    y = (rng.random(n) < fraud_rate).astype(int)
    p = np.clip(rng.beta(1, 12, n) + 0.55 * y * rng.random(n), 0, 1)
    return {"p": p, "std": rng.random(n) * 0.1 + 0.2 * p, "ood": rng.random(n), "seg": rng.integers(0, 3, n), "y": y}


CFG = {"budget": 0.02, "cost": {"fraud": 10.0, "false_block": 1.0},
       "review": {"fraud_catch": 0.9, "legit_clear": 0.98, "cost": 0.3, "friction": 0.2},
       "stepup": {"fraud_stop": 0.5, "legit_pass": 0.95, "cost": 0.02, "friction": 0.1}}


@pytest.mark.parametrize("cell", ["B", "BE", "BEO", "QBEO", "QSBEOH", "CSBQEOH"])
def test_all_deferral_sources_share_one_budget(cell):
    rng = np.random.default_rng(1)
    val, cal = _signals(20000, rng), _signals(20000, rng)
    pol = system.fit_policy(frozenset(cell), val, cal, CFG)
    _, defer = pol.decide(val)
    assert sum(pol.shares.values()) <= CFG["budget"] + 1e-12
    assert defer.mean() <= sum(pol.shares.values()) + 1e-12  # exactly capped: no overlap, no tie overshoot
    # every sixth the allocation added changed what is deferred (an exhausted pool cannot hold unused share)
    unit = CFG["budget"] / system.UNITS
    assert defer.mean() >= sum(pol.shares.values()) - unit - 1e-12


def test_ties_at_a_cut_off_never_push_a_source_past_its_share():
    """Regression: scores are heavily tied (HGB), and a tie block straddling the cut-off was deferred whole; a
    constant disagreement signal deferred 95% of traffic for a 1% budget."""
    rng = np.random.default_rng(21)
    val = _signals(20000, rng)
    val = {**val, "p": np.round(val["p"], 2), "std": np.zeros(len(val["p"])), "u": rng.random(len(val["p"]))}
    pol = system.Policy(cell=frozenset("BE"), thr={None: 0.5}, shares={"B": 0.01, "E": 0.01})
    _, defer = pol.decide(val)
    assert defer.sum() == 2 * int(0.01 * len(val["p"]))


def test_deferral_sources_never_count_the_same_row_twice():
    """Regression: B, E and O each took their share from the same pool, so their selections overlapped and a
    multi-source cell reviewed less than its shares said (0.67-0.81 of the budget in the saved run)."""
    rng = np.random.default_rng(22)
    val = _signals(20000, rng)
    val = {**val, "std": val["p"] + 1e-3 * rng.random(len(val["p"]))}  # disagreement tracks the score: overlap
    pol = system.Policy(cell=frozenset("BEO"), thr={None: 0.5}, shares={"B": 0.004, "E": 0.004, "O": 0.002})
    _, defer = pol.decide(val)
    assert defer.sum() == sum(int(np.floor(s * len(val["p"]) + 1e-9)) for s in pol.shares.values())


def test_deferral_that_does_not_pay_is_not_forced():
    """Regression: every deferral cell except conformal ones had to spend the whole budget, so 'OOD detection hurts'
    measured a forced review volume, and conformal cells could decline it. The budget is a capacity now."""
    rng = np.random.default_rng(23)
    val, cal = _signals(20000, rng), _signals(20000, rng)
    val = {**val, "ood": rng.random(len(val["p"]))}  # pure noise: reviewing it never pays
    pricey = {**CFG, "stepup": {**CFG["stepup"], "cost": 3.0, "friction": 3.0}}
    pol = system.fit_policy(frozenset("O"), val, cal, pricey)
    assert sum(pol.shares.values()) == 0 and not pol.decide(val)[1].any()


def test_capacity_is_planned_on_validation_and_never_exceeded_or_refilled_with_hindsight():
    rng = np.random.default_rng(9)
    val, cal, test = (_signals(30000, rng, 0.02) for _ in range(3))
    fitted = system.fit_policy(frozenset("BEOH"), val, cal, CFG)
    assert 0 < sum(fitted.shares.values()) <= CFG["budget"] + 1e-12
    pol = system.Policy(cell=frozenset("EOH"), thr=dict(fitted.thr), shares={"E": 0.01, "O": 0.01})
    system._plan(pol, val, None)
    share = sum(pol.shares.values())
    flood = {**test, "std": test["std"] * 3 + 0.2, "ood": test["ood"] + 1.0}  # a shift that floods two signals
    assert pol.decide(flood, cut=pol.cutoffs(flood, cap=False))[1].mean() <= share + 1e-12
    assert pol.decide(flood, cut=pol.plan)[1].mean() > 3 * share  # the validation plan alone would overflow review
    assert pol.decide(flood, ref=flood)[1].mean() <= share + 1e-12  # capacity enforced on the decided traffic
    quiet = {**test, "std": test["std"] * 0.0, "ood": test["ood"] - 1.0}  # a shift that silences them
    assert pol.decide(quiet, ref=quiet)[1].mean() < 0.9 * share  # unused capacity is not refilled with hindsight


def test_calibration_with_segments_uses_each_segments_own_calibration():
    """Regression: with C and S, segments with their own threshold were cost-tuned on the plateaus of one global
    isotonic map instead of getting C's Bayes threshold; now each gets the Bayes threshold of its own map."""
    rng = np.random.default_rng(24)
    val, cal = _signals(40000, rng, 0.03), _signals(40000, rng, 0.03)
    for d in (val, cal):  # segment 2's scores run hot: its calibration differs from the pooled one
        d["p"] = np.where(d["seg"] == 2, np.clip(d["p"] * 1.6, 0, 1), d["p"])
    pol = system.fit_policy(frozenset("CS"), val, cal, CFG)
    bayes = CFG["cost"]["false_block"] / (CFG["cost"]["fraud"] + CFG["cost"]["false_block"])
    from sklearn.isotonic import IsotonicRegression
    for g in (0, 1, 2):
        mc, mv = cal["seg"] == g, val["seg"] == g
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(cal["p"][mc], cal["y"][mc])
        assert pol.thr[g] == system._raw_threshold(iso, bayes, val["p"][mv])
    assert pol.thr[2] > pol.thr[0]


def test_cost_threshold_counts_false_positives_and_can_block_nothing():
    """Regression: evaluate.tune_threshold costs every threshold above the best-scored fraud as blocking nothing,
    and returned one that blocked 803 legitimate rows and no fraud; it never offers blocking nothing."""
    from fraud_detection.evaluate import tune_threshold

    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(2000), np.ones(12)]
    p = np.r_[rng.uniform(0, 1, 2000), rng.uniform(0.3, 0.6, 12)]
    assert system.cost_threshold(y, p, 10, 1) == np.inf
    y2 = (rng.random(20000) < 0.01).astype(int)
    p2 = np.clip(rng.normal(0.2 + 0.5 * y2, 0.15), 0, 1)
    assert system.cost_threshold(y2, p2, 10, 1) == pytest.approx(tune_threshold(y2, p2, 10, 1)[0])


def test_conformal_sets_cover_frauds_at_the_chosen_level():
    rng = np.random.default_rng(2)
    cal, test = _signals(30000, rng, 0.1), _signals(30000, rng, 0.1)
    pol = system.fit_policy(frozenset("Q"), cal, cal, {**CFG, "budget": 0.5})
    pv = system._pvalues(pol.tables, test)
    for alpha in (0.05, 0.1, 0.2):
        covered = (pv[1] > alpha)[test["y"] == 1].mean()
        assert covered >= 1 - alpha - 0.02


def test_human_review_only_matters_with_something_to_review():
    rng = np.random.default_rng(3)
    val, cal = _signals(5000, rng), _signals(5000, rng)
    a = system.fit_policy(frozenset(), val, cal, CFG).actions(val)
    b = system.fit_policy(frozenset("H"), val, cal, CFG).actions(val)
    assert np.array_equal(a, b)
    assert system.resolution(frozenset("H"), CFG).name == "human"
    assert system.resolution(frozenset("B"), CFG).name == "stepup"


def test_design_is_resolution_vi_with_every_two_factor_interaction_clear():
    runs, X = design.factorial()
    assert len(runs) == 128 and design.resolution() == 6
    assert frozenset() in runs
    assert (X.sum(axis=0) == 0).all() and np.allclose(X.T @ X, 128 * np.eye(9))
    assert all(len(a) > 2 for e in design.effects() for a in design.aliases(e))


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])


def test_a_pair_that_significantly_raises_cost_is_never_called_redundant():
    """Regression: the redundant branch ran first and also caught pairs where adding one factor to the other
    significantly raised cost (the docstring's harmful combination)."""
    from fraud_detection.defenses.report import classify_pair

    def s(lo, hi, p=0.001):
        return {"point": (lo + hi) / 2, "ci95": [lo, hi], "p_holm": p}

    both_helped = (s(-0.21, -0.14), s(-4.55, -3.91))
    assert classify_pair(*both_helped, s(0.06, 0.09), s(-0.02, 0.01), s(0.10, 0.16)) == "harmful combination"
    assert classify_pair(*both_helped, s(-0.02, 0.01), s(-0.03, 0.02), s(0.10, 0.16)) == "redundant"
    flaky = {**s(0.10, 0.16), "verdict": "inconsistent across seeds"}
    assert classify_pair(*both_helped, s(0.06, 0.09), s(-0.02, 0.01), flaky) == ""


def _seed_outcome(diff_per_legit: float, seed: int, n_legit=4000, n_fraud=200, test_hash=None):
    rng = np.random.default_rng(seed)
    cells = ["-", "B"]
    act = np.zeros((2, n_legit), np.int8)
    act[:, rng.random(n_legit) < 0.01] = system.BLOCK
    extra = rng.random(n_legit) < diff_per_legit
    act[1, extra & (act[1] == 0)] = system.BLOCK
    arrays = {"cells": np.array(cells), "legit_action": act, "shift.legit_action": act,
              "legit_time": rng.random(n_legit), "fraud_time": rng.random(n_fraud)}
    stolen = (rng.random(n_fraud) < 0.3).astype(np.float32)
    for pre in [*attacks.THREATS, "shift"]:
        arrays[f"{pre}.stolen"] = np.vstack([stolen, stolen])
        arrays[f"{pre}.catch"] = 1 - arrays[f"{pre}.stolen"]
        arrays[f"{pre}.deferred"] = np.zeros((2, n_fraud), np.float32)
    meta = {"n_legit": n_legit, "n_fraud_total": n_fraud, "test_hash": test_hash}
    return stats.SeedOutcome("toy", seed, "screen", cells, meta, arrays)


def test_bootstrap_detects_a_planted_effect_and_not_a_null_one():
    cfg = {**CFG, "shift": {"prevalence_factor": 3.0}}
    planted = [_seed_outcome(0.02, s) for s in range(3)]
    cells, rep, _ = stats.pooled(planted, cfg, 400, "none")
    d = stats.compare(rep, cells, "B", "-")["cost"]
    assert d["ci95"][0] > 0 and stats.verdict(d, True) == "hurts"
    null_hits = 0
    for s in range(20):
        cells, rep, _ = stats.pooled([_seed_outcome(0.0, 100 + s)], cfg, 200, "none")
        null_hits += stats.verdict(stats.compare(rep, cells, "B", "-")["cost"], True) != "no measurable effect"
    assert null_hits == 0  # identical systems: the paired difference is exactly zero


def test_registry_covers_every_factor_and_the_requested_defenses():
    from fraud_detection.defenses import registry

    assert {d.factor for d in registry.DECISION} == set(system.FACTORS)
    assert len(registry.DEFENSES) == 13
    for d in registry.DEFENSES.values():
        assert all(getattr(d, k) for k in ("threat", "assumptions", "information", "at_inference"))


def test_every_cell_code_round_trips():
    for r in range(len(system.FACTORS) + 1):
        for combo in itertools.islice(itertools.combinations(system.FACTORS, r), 20):
            assert system.parse(system.code(frozenset(combo))) == frozenset(combo)


def test_conformal_does_not_flood_legitimate_traffic_under_imbalance():
    """Regression: one significance level for both classes blocked 10-16% of legitimate traffic on three datasets
    (the level excludes about that share of legitimate rows from the "legitimate" set). With a level per class and
    the threshold rule for overflow, conformal sets must stay near the threshold rule's false-block rate."""
    rng = np.random.default_rng(4)
    val, cal, test = (_signals(60000, rng, 0.002) for _ in range(3))
    base = system.fit_policy(frozenset(), val, cal, CFG).actions(test)
    conf = system.fit_policy(frozenset("Q"), val, cal, CFG).actions(test)
    legit = test["y"] == 0
    base_fp = (base[legit] == system.BLOCK).mean()
    conf_fp = (conf[legit] == system.BLOCK).mean()
    assert conf_fp <= max(3 * base_fp, 0.002)
    assert (conf[legit] == system.DEFER).mean() <= CFG["budget"] + 0.005


def test_seeds_that_reuse_test_rows_do_not_shrink_intervals():
    """Regression: ULB reuses one test set on every seed; independent weights per seed made its intervals about
    sqrt(n_seeds) too narrow. Same test hash, same weights, same interval as one seed."""
    cfg = {**CFG, "shift": {"prevalence_factor": 3.0}}
    one = _seed_outcome(0.003, 7, test_hash="h")
    copies = [stats.SeedOutcome("toy", k, "screen", one.cells, one.meta, one.arrays) for k in range(3)]
    se = {}
    for name, seeds in (("one", [one]), ("shared", copies)):
        cells, rep, _ = stats.pooled(seeds, cfg, 300, "none")
        se[name] = stats.compare(rep, cells, "B", "-")["cost"]["se"]
    assert se["shared"] == pytest.approx(se["one"], rel=1e-6)
    fresh = [_seed_outcome(0.003, 7, test_hash=f"h{k}") for k in range(3)]  # same rows, but claimed different
    cells, rep, _ = stats.pooled(fresh, cfg, 300, "none")
    assert stats.compare(rep, cells, "B", "-")["cost"]["se"] < 0.75 * se["one"]


def test_psi_sees_binary_and_out_of_range_shifts():
    from fraud_detection.defenses.process import _edges, _psi

    rng = np.random.default_rng(8)
    ref = (rng.random(5000) < 0.1).astype(float)
    assert _psi(ref, (rng.random(2000) < 0.9).astype(float), _edges(ref)) > 1.0
    assert _psi(ref, (rng.random(2000) < 0.1).astype(float), _edges(ref)) < 0.02
    zero = np.zeros(5000)
    assert _psi(zero, np.ones(2000), _edges(zero)) > 1.0 and _psi(zero, np.zeros(2000), _edges(zero)) == 0.0


def test_abstention_can_move_borderline_blocks_into_review():
    rng = np.random.default_rng(10)
    val, cal, test = (_signals(40000, rng, 0.02) for _ in range(3))
    legit = test["y"] == 0
    base = system.fit_policy(frozenset(), val, cal, CFG)
    pol = system.fit_policy(frozenset("BH"), val, cal, CFG)
    pol.rho, pol.shares = 1.0, {"B": CFG["budget"]}  # the mechanism: the band taken entirely from would-be blocks
    system._plan(pol, val, None)
    assert (pol.actions(test)[legit] == system.BLOCK).mean() < (base.actions(test)[legit] == system.BLOCK).mean()
    # the optimiser uses it where it pays: false blocks expensive relative to fraud, review cheap and accurate
    costly_fp = {**CFG, "cost": {"fraud": 2.0, "false_block": 1.0},
                 "review": {**CFG["review"], "cost": 0.01, "friction": 0.01, "legit_clear": 1.0, "fraud_catch": 1.0}}
    tuned = system.fit_policy(frozenset("BH"), val, cal, costly_fp)
    assert tuned.rho > 0


def test_the_attacker_reproduces_the_defenders_operating_point():
    rng = np.random.default_rng(11)
    dval, dcal, aval, acal = (_signals(40000, rng, 0.02) for _ in range(4))
    aval = {**aval, "p": np.clip(aval["p"] * 0.7, 0, 1)}  # a surrogate on a different score scale
    d = system.fit_policy(frozenset("SBQ"), dval, dcal, CFG)
    a = system.fit_policy(frozenset("SBQ"), aval, acal, CFG, template=d)
    own = [k for k in d.thr if k is not None]
    for g in d.thr:
        m_d = ~np.isin(dval["seg"], own) if g is None else dval["seg"] == g
        m_a = ~np.isin(aval["seg"], own) if g is None else aval["seg"] == g
        if m_d.any() and m_a.any():
            assert a._rule(aval)[m_a].mean() == pytest.approx(d._rule(dval)[m_d].mean(), abs=0.002)
    assert a.alpha == d.alpha and a.shares == d.shares and a.rho == d.rho


def test_the_unaware_attacker_chooses_from_the_undefended_view():
    rng = np.random.default_rng(12)
    surf = surfaces.SURFACES["synthetic_paysim"]
    plans = surf.plans()
    n = 30
    grid = attacks.Grid(plans=plans, effort=np.array([surf.effort(p) for p in plans]),
                        realistic=np.array([surf.is_realistic(p) for p in plans]),
                        k=np.array([surf.pieces(p) for p in plans]), n=n, rows=pd.DataFrame(),
                        start=np.zeros(len(plans), int), scripted={"a": 1})
    u_t, u_s, u_b = (rng.random((len(plans), n)) for _ in range(3))
    budgets = {"small": 0.2, "realistic": 0.5}
    probes = {"unaware": 1, "realistic": 1, "limited_budget": 1, "adaptive": 1}
    ch = attacks.choose_all(grid, u_s, u_t, budgets, probes, np.ones(n, int), u_b)
    ok = grid.realistic & (grid.effort <= 0.5 + 1e-9)
    small = grid.realistic & (grid.effort <= 0.2 + 1e-9)
    ub = np.where(ok[:, None], u_b, -np.inf)
    from_view = {int(np.argmax(ub.mean(axis=1)))}  # every candidate comes from the undefended view
    for i in range(n):
        cands = from_view | {int(np.argmax(ub[:, i])), int(np.argmax(np.where(small, u_b[:, i], -np.inf)))}
        assert ch["unaware"][i] in cands


def test_knowing_the_defenses_is_the_only_difference_between_unaware_and_realistic():
    """Regression: the realistic attacker probed up to 7 plans and the unaware one 5, so 'value of knowledge' was
    positive even when both saw the same thing. With the same view they must choose identically."""
    rng = np.random.default_rng(13)
    surf = surfaces.SURFACES["synthetic_paysim"]
    plans = surf.plans()
    n = 40
    grid = attacks.Grid(plans=plans, effort=np.array([surf.effort(p) for p in plans]),
                        realistic=np.array([surf.is_realistic(p) for p in plans]),
                        k=np.array([surf.pieces(p) for p in plans]), n=n, rows=pd.DataFrame(),
                        start=np.zeros(len(plans), int), scripted={"a": 1})
    probes = {"unaware": 5, "realistic": 5, "limited_budget": 1, "adaptive": 20}
    for _ in range(10):
        u_t = rng.random((len(plans), n))
        u_s = u_t + rng.normal(0, 0.5, u_t.shape)
        ch = attacks.choose_all(grid, u_s, u_t, {"small": 0.2, "realistic": 0.5}, probes, np.ones(n, int), u_s)
        assert np.array_equal(ch["unaware"], ch["realistic"])
        u_b = u_t + rng.normal(0, 0.5, u_t.shape)
        ch = attacks.choose_all(grid, u_s, u_t, {"small": 0.2, "realistic": 0.5}, probes, np.ones(n, int), u_b)
        f = np.arange(n)
        assert np.all(u_t[ch["adaptive"], f] >= u_t[ch["unaware"], f] - 1e-12)  # adaptive also tries its plans


def test_allow_all_reference_is_the_cost_of_letting_every_fraud_through():
    cfg = {**CFG, "shift": {"prevalence_factor": 3.0}}
    so = _seed_outcome(0.0, 3, n_legit=4000, n_fraud=200)
    cells, rep, _ = stats.pooled([so], cfg, 50, "none")
    i = cells.index(stats.ALLOW_ALL)
    assert rep["cost"][0, i] == pytest.approx(10.0 * 200 / 4200 * 1000)
    assert rep["loss"][0, i] == pytest.approx(1.0) and rep["legit_blocked"][0, i] == 0.0


def test_config_schema_rejects_typos_and_accepts_the_shipped_configs(tmp_path):
    from fraud_detection.defenses import runner

    for cfg in ("defenses/configs/defense.toml", "defenses/configs/smoke.toml"):
        path = pathlib.Path(__file__).resolve().parents[1] / cfg
        assert runner.validate_config(__import__("tomllib").loads(path.read_text())) == []
    bad = tmp_path / "bad.toml"
    bad.write_text('name = "x"\nbudjet = 0.01\n[review]\nfraud_catch = "high"\n[datasets.nope]\n')
    with pytest.raises(ValueError) as e:
        runner.load_config(bad)
    msg = str(e.value)
    assert "budjet: unknown key" in msg and "review.fraud_catch: expected float" in msg and "datasets.nope" in msg
    worse = tmp_path / "worse.toml"
    worse.write_text('name = "x"\nseeds = [0, 1]\nconfirm_seeds = [1]\nbudget = 3.0\nbootstrap = 0\n'
                     '[review]\nfraud_catch = 1.7\n[model]\nmax_iterr = 5\n[process]\nwindow = "big"\n'
                     '[datasets.synthetic_paysim]\nparams = { rowz = 10 }\n')
    msg = "\n".join(runner.validate_config(__import__("tomllib").loads(worse.read_text())))
    for needle in ("confirm_seeds: overlap", "budget: must be <= 0.5", "bootstrap: must be >= 20",
                   "review.fraud_catch: must be <= 1", "model.max_iterr: unknown key", "process.window: expected int",
                   "params.rowz: not a parameter"):
        assert needle in msg, needle
    assert "datasets: needs" in "\n".join(runner.validate_config({"name": "x"}))
    msg = "\n".join(runner.validate_config({"name": "x", "datasets": {"synthetic_paysim": {}}, "bootstrap": 1,
                                             "model": {"class_weight": "banana"},
                                             "process": {"report_rates": [1.5], "audit_budget": 2.0, "boot": 1,
                                                         "campaign_shares": [2.0], "gate_margin": -1}}))
    for needle in ("bootstrap: must be >= 20", "class_weight: must be 'balanced'", "process.report_rates",
                   "process.audit_budget", "process.boot", "process.campaign_shares", "process.gate_margin"):
        assert needle in msg, needle


def test_the_code_hash_covers_what_results_depend_on_and_is_taken_at_import():
    from fraud_detection.defenses import runner

    assert runner.IMPORT_CODE_HASH == runner.code_hash()
    assert "defenses/report.py" not in runner.CODE_FILES and "defenses/cli.py" not in runner.CODE_FILES
    for needed in ("sequence.py", "config.py", "benchmark/runner.py", "defenses/system.py", "defenses/stats.py"):
        assert needed in runner.CODE_FILES


def _fake_seed(run_dir, cfg, key, seed, phase="screen", **over):
    import json

    p = run_dir / key / f"seed{seed}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"dataset": key, "seed": seed, "phase": phase, "skipped": "too few frauds",
                             "config_hash": cfg["_hash"], "code_hash": cfg["_code_hash"], **over}))


def test_selection_refuses_missing_stale_or_misfiled_screening_seeds(tmp_path):
    from fraud_detection.defenses import runner

    cfg = runner.load_config(pathlib.Path(__file__).resolve().parents[1] / "defenses/configs/smoke.toml")
    keys = list(cfg["datasets"])
    for k in keys:
        for s in cfg["seeds"]:
            _fake_seed(tmp_path, cfg, k, s)
    assert runner.screening_seeds(tmp_path, cfg, keys) == {}  # all skipped: nothing to select from, no error
    _fake_seed(tmp_path, cfg, keys[0], cfg["seeds"][0], code_hash="old")
    with pytest.raises(RuntimeError, match="other code"):
        runner.screening_seeds(tmp_path, cfg, keys)
    _fake_seed(tmp_path, cfg, keys[0], cfg["seeds"][0], phase="confirm")
    with pytest.raises(RuntimeError, match="phase"):
        runner.screening_seeds(tmp_path, cfg, keys)
    (tmp_path / keys[0] / f"seed{cfg['seeds'][0]}.json").unlink()
    with pytest.raises(RuntimeError, match="no saved result"):
        runner.screening_seeds(tmp_path, cfg, keys)


def test_an_unavailable_dataset_is_retried_not_reused(tmp_path, monkeypatch):
    from fraud_detection.defenses import runner

    cfg = runner.load_config(pathlib.Path(__file__).resolve().parents[1] / "defenses/configs/smoke.toml")
    key = list(cfg["datasets"])[0]
    calls = []

    def unavailable(*a, **k):
        calls.append(1)
        raise loaders.DatasetUnavailable("not downloaded")

    monkeypatch.setattr(runner, "prepare", unavailable)
    runner.run_seed(key, cfg, 0, "screen", [], tmp_path, log=lambda *_: None)
    runner.run_seed(key, cfg, 0, "screen", [], tmp_path, log=lambda *_: None)
    assert len(calls) == 2


def test_bootstrap_units_move_together():
    so = _seed_outcome(0.0, 5, n_legit=600, n_fraud=40)
    so.arrays["legit_cluster"] = np.repeat(np.arange(60, dtype=np.int64), 10)  # ten rows per customer
    so.arrays["fraud_cluster_all"] = np.repeat(np.arange(1000, 1008, dtype=np.int64), 5)  # five frauds per campaign
    so.arrays["fraud_cluster_all"][:5] = 0  # the first campaign is customer 0's: it shares that customer's unit
    W, li, fi = stats.cluster_weights(so, 0, 200)
    w_l, w_f = W[:, li], W[:, fi]
    assert all((w_l[:, k * 10:(k + 1) * 10] == w_l[:, [k * 10]]).all() for k in range(60))
    assert (w_f[:, :5] == w_l[:, [0]]).all() and (w_f[:, 5:10] == w_f[:, [5]]).all()
    assert not (w_f[1:, 5] == w_f[1:, 10]).all()


def test_amount_weighting_scales_value_moved_but_not_review_cost():
    """Regression: the amount ratio multiplied the per-attempt review cost of deferred frauds too."""
    cfg = {**CFG, "shift": {"prevalence_factor": 3.0}}
    so = _seed_outcome(0.0, 8, n_legit=2000, n_fraud=100)
    so.arrays["fraud_index"] = np.arange(100)
    so.arrays["fraud_amount_all"] = np.linspace(0.2, 5.0, 100)
    for pre in [*attacks.THREATS, "shift"]:  # cell B defers every fraud once; both cells move the same value
        so.arrays[f"{pre}.deferred"] = np.vstack([np.zeros(100), np.ones(100)]).astype(np.float32)
    diff = {}
    for how in ("unit", "amount"):
        r = stats.replicates(so, cfg, 5, "none", metrics=("cost",), fraud_weight=how)["cost"][0]
        diff[how] = r[1] - r[0]
    assert diff["amount"] == pytest.approx(diff["unit"], rel=1e-9)


def test_analysts_on_the_step_up_band_keep_the_band():
    """Regression: with the capacity cap, abstention tuned for analysts and for step-up challenges can choose
    different bands (or none), so the human-review comparison also needs analysts on exactly the step-up band."""
    rng = np.random.default_rng(14)
    val, cal, test = (_signals(30000, rng, 0.02) for _ in range(3))
    b = system.fit_policy(frozenset("B"), val, cal, CFG)
    bh = system.fit_policy(frozenset({"B", "h"}), val, cal, CFG)
    assert bh.shares == b.shares and bh.rho == b.rho and bh.thr == b.thr
    assert np.array_equal(bh.actions(test, ref=test), b.actions(test, ref=test))
    assert system.resolution(bh.cell, CFG).name == "human" and system.resolution(b.cell, CFG).name == "stepup"
    assert system.parse(system.code(frozenset({"B", "h"}))) == frozenset({"B", "h"})


def test_selection_uses_only_the_canonical_screening_files(tmp_path):
    """Regression: a stale copy or a misfiled outcome was pooled into the selection beside the canonical file."""
    import json

    from fraud_detection.defenses import runner

    cfg = runner.load_config(pathlib.Path(__file__).resolve().parents[1] / "defenses/configs/smoke.toml")
    keys = list(cfg["datasets"])
    for k in keys:
        for s in cfg["seeds"]:
            _fake_seed(tmp_path, cfg, k, s)
    (tmp_path / keys[0] / "backup").mkdir()
    (tmp_path / keys[0] / "backup" / f"seed{cfg['seeds'][0]}.json").write_text(json.dumps(
        {"dataset": keys[0], "seed": cfg["seeds"][0], "phase": "screen", "code_hash": "old", "config_hash": "old"}))
    assert runner.screening_seeds(tmp_path, cfg, keys) == {}  # the stale copy is never read
    _fake_seed(tmp_path, cfg, keys[1], cfg["seeds"][0], dataset=keys[0])  # misfiled: records another dataset
    with pytest.raises(RuntimeError, match="the file records"):
        runner.screening_seeds(tmp_path, cfg, keys)


def test_every_hashed_source_is_imported_before_the_hash():
    import sys

    from fraud_detection.defenses import runner

    for name in runner.CODE_FILES:
        mod = "fraud_detection." + name[:-3].replace("/", ".")
        assert mod in sys.modules, mod


def test_amount_weighting_counts_large_frauds_for_more():
    cfg = {**CFG, "shift": {"prevalence_factor": 3.0}}
    so = _seed_outcome(0.0, 6, n_legit=2000, n_fraud=100)
    so.arrays["fraud_index"] = np.arange(100)
    so.arrays["fraud_amount_all"] = np.where(so.arrays["none.stolen"][0] > 0, 9.0, 1.0)  # the stolen ones are big
    unit = stats.replicates(so, cfg, 10, "none", metrics=("loss",))["loss"][0, 0]
    amount = stats.replicates(so, cfg, 10, "none", metrics=("loss",), fraud_weight="amount")["loss"][0, 0]
    assert amount > unit


def test_test_hashes_are_content_based(tmp_path):
    from fraud_detection.defenses import runner

    cfg = runner.load_config(pathlib.Path(__file__).resolve().parents[1] / "defenses/configs/smoke.toml")
    key = "synthetic_paysim"
    h = [runner.prepare(key, cfg["datasets"][key], cfg, s, "screen", frozen_path=tmp_path / "f.json").meta["test_hash"]
         for s in (0, 1)]
    assert h[0] != h[1]


def test_a_seed_where_the_defense_changed_nothing_is_neutral():
    from fraud_detection.defenses import report

    s = {"point": -2.0, "ci95": [-3.0, -1.0], "p": 1e-6, "p_holm": 1e-5}  # significant reduction
    assert report._verdict(s, [-1.0, 0.0, 0.0, -2.0, -3.0], True) == "helps"  # zeros neither support nor contradict
    assert report._verdict(s, [-1.0, 0.0, 0.0, 0.0, 0.0], True) == "inconsistent across seeds"  # one active seed
    assert report._verdict(s, [-1.0, 0.5, 0.0, -2.0, -3.0], True) == "inconsistent across seeds"  # a real reversal
    assert report._verdict(s, [-1.0, -2.0], True) == "helps"
    assert report._verdict(s, [-1.0, 0.0], True) == "inconsistent across seeds"  # two seeds: both must be active
    weak = {**s, "p_holm": 0.2}
    assert report._verdict(weak, [-1.0, -2.0, -3.0], True) == "no measurable effect"
    r = {"seed_diff": {"cost": [-1.0, 0.0, 0.0, -2.0, -3.0]}, "inactive_seeds": 2, "verdict": {"cost": "helps"}}
    assert report._active_tag(r) == " 3/5"
    assert report._active_tag({**r, "verdict": {"cost": "no measurable effect"}}) == ""
    assert report._active_tag({**r, "inactive_seeds": 0}) == ""
    assert report._or(["a"]) == "a" and report._or(["a", "b", "c"]) == "a, b or c"


def test_price_sheet_recommends_only_what_its_verdicts_support():
    from fraud_detection.defenses import report

    def row(cell, d, v, allow="helps"):
        return {"cell": cell, "cost_rel": {"point": d}, "vs_allow": {"verdict": allow},
                "diff": {"cost": {"point": d, "ci95": [d - 1, d + 1]}, "legit_blocked": {"point": 0.0, "ci95": [0, 0]}},
                "verdict": {"cost": v, "legit_blocked": "no measurable effect"}}

    names = {"full stack": "ARCSBQEOH", "best screened run (none)": "B", "best screened run (realistic)": "AB"}
    good = {n: row(c, -1.0, "helps") for n, c in names.items()}
    allow = {"cost": {"point": 5.0, "ci95": [4.0, 6.0]}}  # allowing everything minus the baseline: dearer
    threats = {th: {"rows": dict(good), "allow_minus_baseline": allow} for th in report.PRICE_THREATS}
    threats["realistic"]["rows"]["best screened run (none)"] = row("B", 0.2, "no measurable effect")
    scen = {sc: {"rows": dict(good)} for sc in report.SCENARIOS}
    scen["amount_shift"]["rows"]["best screened run (realistic)"] = row("AB", 3.0, "hurts")
    rec = {"attack_inert": False, "stage3": {"in_sample": False, "targets": names, "threats": threats,
                                             "scenarios": scen}}
    rows = {r["cell"]: r for r in report._price_rows(rec, {})}
    assert rows["B"]["recommendation"].startswith("use it")  # cheaper where selected, dearer nowhere
    assert rows["AB"]["recommendation"].startswith("priced") and "amounts +50%" in rows["AB"]["recommendation"]
    assert rows["ARCSBQEOH"]["recommendation"] is None  # the full stack is shown for comparison only
    threats["none"]["rows"]["best screened run (none)"] = row("B", -1.0, "inconsistent across seeds")
    keep = report._price_rows(rec, {})[0]["recommendation"]
    assert keep.startswith("keep the baseline") and "seeds disagree" in keep and "allowing every" not in keep
    threats["none"]["allow_minus_baseline"] = {"cost": {"point": -2.0, "ci95": [-3.0, -1.0]}}  # baseline dearer
    assert "baseline itself is not cheaper than allowing" in report._price_rows(rec, {})[0]["recommendation"]
    rec["stage3"]["in_sample"] = True
    assert report._price_rows(rec, {})[0]["recommendation"] == "unconfirmed (in-sample)"
    assert report._price_rows(rec, {"realistic": {"best_run": "-"}})[0]["kinds"]  # baseline selected: still listed


def test_report_text_helpers():
    from fraud_detection.defenses import report

    assert report._lc("OOD detection") == "OOD detection" and report._lc("Human review") == "human review"
    xs = [{"dataset": "d", "scenario": "later_half", "rel": 6.2}, {"dataset": "d", "scenario": "amount_shift",
                                                                   "rel": 1.0}]
    assert report._shift_list(xs) == "d (later half: +6%, amounts +50%: +1%)"
    la = {"A0R0": {"model": {"single_ms_p50": 2.0}, "ensemble": {"single_ms_p50": 20.0},
                   "ood": {"single_ms_p50": 10.0}},
          "A1R0": {"model": {"single_ms_p50": 3.0}}, "decision_us_per_row": {"AE": 500.0, "-": 10.0}}
    assert abs(report._system_latency("AE", la) - (3.0 + 20.0 + 0.5)) < 1e-9
    assert abs(report._system_latency("-", la) - 2.01) < 1e-9
    assert report._system_latency("ALLOW", la) is None
