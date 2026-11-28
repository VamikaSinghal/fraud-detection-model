"""Tests for the unified defense framework: each one checks a property a reported claim depends on."""

import itertools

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
        assert np.all(val["adaptive"] >= val["limited_budget"] - 1e-12)
        assert np.all(val["realistic"] >= val["defense_aware"] - 1e-12)
        assert grid.realistic[ch["realistic"]].all() and (grid.effort[ch["realistic"]] <= 0.5 + 1e-9).all()
        assert (grid.effort[ch["limited_budget"]] <= 0.2 + 1e-9).all()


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
    assert defer.mean() <= CFG["budget"] + 0.002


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


def test_design_is_resolution_iv_with_only_the_planned_aliases():
    runs, X = design.factorial()
    assert len(runs) == 64 and design.resolution() == 4
    assert frozenset() in runs
    assert (X.sum(axis=0) == 0).all() and np.allclose(X.T @ X, 64 * np.eye(9))
    for e in design.effects():
        al = [a for a in design.aliases(e) if len(a) <= 2]
        if len(e) == 1:
            assert al == []
        elif al:
            assert {frozenset(e), *al} <= {frozenset(p) for p in ("AR", "SH", "AS", "RH", "AH", "RS")}


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.09, 0.09, 0.5])


def _seed_outcome(diff_per_legit: float, seed: int, n_legit=4000, n_fraud=200):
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
    meta = {"n_legit": n_legit, "n_fraud_total": n_fraud}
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
