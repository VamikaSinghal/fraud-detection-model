"""Tests for the process-layer defenses: each one checks a property a reported process result depends on."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from fraud_detection.defenses import attacks, featurize, process, report, runner, system


# ------------------------------------------------------------------------------------------------ small pieces
def _eval(rows: dict, frauds: dict, attacked: dict) -> process._Eval:
    e = object.__new__(process._Eval)
    e.rows, e.frauds, e.attacked = rows, frauds, attacked
    return e


def _boot(n_rows: int, fraud_cols, attacked_cols, n_boot=400, seed=0) -> process._Boot:
    b = object.__new__(process._Boot)
    b.W = np.random.default_rng(seed).poisson(1.0, (n_boot, n_rows)).astype(np.float32)
    b.cols = {"frauds": np.asarray(fraud_cols), "attacked": np.asarray(attacked_cols)}
    b.n = n_rows
    return b


def test_refits_are_deterministic_so_identical_variants_differ_by_exactly_zero():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(3000, 6)), columns=list("abcdef"))
    y = (X["a"] + rng.normal(scale=0.5, size=3000) > 2.0).astype(int).to_numpy()
    ctx = SimpleNamespace(cfg={"model": runner.DEFAULTS["model"]}, seed=3)
    m1, _ = process._fit(ctx, X, y, list(X.columns), n_iter=25)
    m2, _ = process._fit(ctx, X, y, list(X.columns), n_iter=25)
    assert np.array_equal(m1.predict_proba(X), m2.predict_proba(X))  # no early-stopping split to redraw
    cost = np.where(rng.random(3000) < 0.1, 1.0, 0.0)
    a = _eval({"cost_per_1000": cost}, {"recall": np.ones(40)}, {"whitebox_success": np.full(20, 0.5)})
    b = _eval({"cost_per_1000": cost.copy()}, {"recall": np.ones(40)}, {"whitebox_success": np.full(20, 0.5)})
    d = _boot(3000, np.arange(40), np.arange(20)).diff(a, b)
    assert all(v["point"] == 0.0 and v["se"] == 0.0 and v["ci95"] == [0.0, 0.0] for v in d.values())


def test_paired_bootstrap_finds_a_planted_difference_and_pairing_shrinks_its_error():
    rng = np.random.default_rng(2)
    n = 20000
    base = np.where(rng.random(n) < 0.05, 10.0, 0.0)  # noisy per-row costs shared by both variants
    better = base.copy()
    better[rng.choice(np.flatnonzero(base > 0), 200, replace=False)] = 0.0  # 200 fewer misses
    a, b = _eval({"cost_per_1000": better}, {}, {}), _eval({"cost_per_1000": base}, {}, {})
    d = _boot(n, [], []).diff(a, b)["cost_per_1000"]
    assert d["point"] == pytest.approx(-200 * 10 / n * 1000)
    assert d["ci95"][1] < 0
    W = np.random.default_rng(0).poisson(1.0, (400, n)).astype(np.float32)
    unpaired = np.std(W @ better / n * 1000 - np.random.default_rng(9).poisson(1.0, (400, n)) @ base / n * 1000)
    assert d["se"] < 0.5 * unpaired


def test_audit_policies_spend_the_same_budget_and_the_targeted_one_takes_the_top_scores():
    rng = np.random.default_rng(3)
    n = 5000
    truth = (rng.random(n) < 0.03).astype(int)
    score = rng.random(n) * 0.5 + 0.4 * truth
    flagged = score > 0.85
    observed = np.where(flagged, truth, 0)
    order = rng.random(n)
    allowed = np.flatnonzero(~flagged)
    labels, found = {}, {}
    for pol in ("no_audit", "random_audit", "targeted_audit"):
        labels[pol], found[pol] = process._audit(observed, truth, score, flagged, pol, order, 0.02)
    budget = int(round(0.02 * len(allowed)))
    assert found["no_audit"] == 0 and np.array_equal(labels["no_audit"], observed)
    for pol in ("random_audit", "targeted_audit"):
        changed = np.flatnonzero(labels[pol] != observed)
        assert len(changed) == found[pol] and found[pol] <= budget
        assert np.all(labels[pol][changed] == 1) and not flagged[changed].any()
    top = allowed[np.argsort(-score[allowed])[:budget]]
    assert np.array_equal(np.sort(np.flatnonzero(labels["targeted_audit"] != observed)),
                          np.sort(top[(truth[top] == 1)]))
    assert found["targeted_audit"] > found["random_audit"]  # frauds score higher: targeting finds more


def _toy_grid(n: int = 3) -> attacks.Grid:
    """Three plans: 0 identity (1 piece), 1 a 2-piece split, 2 a 3-piece split; every piece moves its share."""
    k = np.array([1, 2, 3])
    start = np.concatenate([[0], np.cumsum(k * n)[:-1]])
    value = np.concatenate([np.full(kk * n, 1.0 / kk) for kk in k])
    return attacks.Grid(plans=[{"p": 0}, {"p": 1}, {"p": 2}], effort=np.array([0.0, 0.1, 0.2]),
                        realistic=np.ones(3, bool), k=k, n=n, rows=pd.DataFrame({"value_share": value}),
                        start=start, scripted={})


def test_the_audit_aware_attacker_hides_below_the_audit_cut_or_falls_back_to_its_best_plan():
    grid = _toy_grid()
    ctx = SimpleNamespace(cfg={"budgets": {"realistic": 0.5}})
    s = np.zeros(len(grid.rows))
    s[grid.index(np.array([0]), 1)] = [[[0.9, 0.3, 0.9]]]  # identity: fraud 0 blocked, fraud 1 hides at 0.3
    s[grid.index(np.array([1]), 2)] = [[[0.2, 0.6, 0.7], [0.2, 0.6, 0.7]]]  # split 2: fraud 0 hides at 0.2
    s[grid.index(np.array([2]), 3)] = [[[0.6, 0.6, 0.7]] * 3]  # split 3: never hides
    hidden = process._hidden_plans(ctx, grid, s, t=0.8, audit_cut=0.5)
    best = process._best_plans(ctx, grid, s >= 0.8)
    assert hidden[0] == 1 and hidden[1] == 0  # the best plan whose every piece scores below the audit cut
    assert hidden[2] == best[2]  # no plan hides fraud 2: it takes its best plan
    assert np.all(process._max_piece(grid, s)[hidden[:2], [0, 1]] < 0.5)


def test_gate_rules_promote_on_shown_non_inferiority_or_hold_on_shown_inferiority():
    inside, straddles, beyond = (0.0, -1.0, 0.5), (0.5, -0.5, 2.0), (3.0, 2.0, 4.0)  # (point, lo, hi); margin 1
    dec = process.gate_decisions(inside, inside, 1.0, 1.0)
    assert dec["strict"] and dec["lenient"] and dec["no_gate"] and not dec["always_hold"]
    dec = process.gate_decisions(straddles, inside, 1.0, 1.0)  # inconclusive cost: strict holds, lenient promotes
    assert not dec["strict"] and dec["lenient"]
    dec = process.gate_decisions(inside, beyond, 1.0, 1.0)  # attack check fails: only clean-only rules promote
    assert not dec["strict"] and not dec["lenient"] and dec["strict_clean_only"] and dec["lenient_clean_only"]
    assert process.truly_worse(1.5, 0.0, 1.0, 0.05) and process.truly_worse(0.0, 0.06, 1.0, 0.05)
    assert not process.truly_worse(0.9, 0.04, 1.0, 0.05)


def test_drift_histograms_match_numpy_including_ties_and_out_of_range_values():
    rng = np.random.default_rng(4)
    ref = np.round(rng.normal(size=4000), 1)
    cur = np.concatenate([np.round(rng.normal(0.3, 1.2, size=1500), 1), [-50.0, 50.0]])
    e = process._edges(ref)
    assert np.allclose(process._hist(cur, e), np.histogram(cur, e)[0] / len(cur))
    a, b = np.clip(np.histogram(ref, e)[0] / len(ref), 1e-4, None), np.clip(np.histogram(cur, e)[0] / len(cur), 1e-4,
                                                                             None)
    assert process._psi(ref, cur, e) == pytest.approx(float(np.sum((b - a) * np.log(b / a))))


def test_intervals_across_seeds_and_the_three_seed_rule():
    pts, ses = [1.0, 2.0, 3.0, 2.0], [0.1] * 4
    fresh = report._across_seeds(pts, ses, fixed=False)
    from scipy.stats import t

    assert fresh["point"] == 2.0 and fresh["n_seeds"] == 4
    assert fresh["ci95"][1] - 2.0 == pytest.approx(t.ppf(0.975, 3) * np.std(pts, ddof=1) / 2)
    fixed = report._across_seeds(pts, [5.0] * 4, fixed=True)  # shared test rows: their error does not average out
    assert fixed["ci95"][1] - 2.0 > 1.96 * 5.0 and fixed["fixed_data"]
    assert report._process_verdict(report._across_seeds([-3.0, -2.5, -3.5], [0, 0, 0], False), True) == "helps"
    assert report._process_verdict(report._across_seeds([-3.0, -2.5], [0, 0], False), True) == "inconclusive"
    assert report._across_seeds([1.0], [0.1], False)["ci95"] is None


# ------------------------------------------------------------------------------------------------ end to end
@pytest.fixture(scope="module")
def ctx(tmp_path_factory):
    """A small synthetic PaySim context with the decision-layer fields the process experiments read."""
    key = "synthetic_paysim"
    dcfg = {"params": {"rows": 12000, "fraud_rate": 0.04, "seed": 11}}
    raw = {"name": "process-test", "datasets": {key: dcfg}, "model": {"max_iter": 25},
           "attacker": {"max_frauds": 30, "redteam_frauds": 30},
           "process": {"windows": 20, "null_windows": 40, "boot": 60, "gate_redteam_frauds": 25,
                       "campaign_shares": [0.01, 0.2]}}
    cfg = runner._merge(runner.DEFAULTS, raw)
    cfg["_raw"], cfg["_hash"] = raw, "process-test"
    c = runner.prepare(key, dcfg, cfg, 0, "screen", frozen_path=tmp_path_factory.mktemp("frozen") / "f.json")
    assert not isinstance(c, dict), c
    cols, y = c.cols[0], c.y
    fitted = {}
    for s, seed in (("def", 0), ("atk", 7919)):
        tr = c.idx[s]["train"]
        base = system.hgb(cfg["model"], seed).fit(c.X.iloc[tr][cols], y[tr])
        fitted[s] = {(0, 0): SimpleNamespace(base=base, cols=cols)}
    test = c.idx["test"]
    test_l, test_f = test[y[test] == 0], test[y[test] == 1]
    att = np.sort(np.random.default_rng(1).choice(test_f, min(len(test_f), 30), replace=False))
    grid = attacks.build_grid(c.surfaces["atk"], c.rows(att))
    c._fitted, c._grid, c._Xg, c._att, c._test_l = fitted, grid, c.feat.transform_full(grid.rows), att, test_l
    df_s = runner.shift_frame(key, c.df, c.t >= c.t[test].min(), 1.5)
    feat_s = featurize.make(c.feat.spec, df_s)
    c._X_shift_legit, c._X_shift_fraud = feat_s.transform_full(df_s.iloc[test_l]), feat_s.transform_full(df_s.iloc[att])
    p = grid.scripted["split_3"]
    c._poison_plan = int(grid.scripted["fresh_mule"])
    ok = grid.realistic & (grid.effort <= cfg["budgets"]["realistic"] + 1e-9)
    ok[sorted(grid.scripted.values())], ok[0] = False, False
    c._gate_aware_plan = int(np.flatnonzero(ok)[0])  # a realistic evasion outside the playbook
    c._campaign_rows = np.array([grid.start[p] + j * grid.n + i for i in range(grid.n) for j in range(grid.k[p])])
    return c


@pytest.fixture(scope="module")
def results(ctx):
    return process.run_all(ctx, log=lambda *a: None)


def test_every_process_experiment_runs_and_reports_paired_differences(results):
    for name in ("poisoning", "audits", "drift", "gates"):
        assert "error" not in results[name], results[name]
    p = results["poisoning"]
    for kind in ("unreported", "evasion"):
        comp = p[kind]["comparisons"]["(poisoned + reference cleaning) minus poisoned"]
        assert {"cost_per_1000", "plan_success", "recall"} <= set(comp) and comp["cost_per_1000"]["se"] >= 0
        assert p[kind]["poison_rows_validation"] > 0  # the routine validation window is poisoned too
    assert set(results["drift"]["scenarios"]) >= {"clean_later", "amount_shift", "campaign_0.01"}
    g = results["gates"]
    assert {"evasion_poisoned", "gate_aware_poisoned", "poisoned+reference_cleaning"} <= set(g["challengers"])
    assert g["rules"]["no_gate"]["promoted"] == g["n_challengers"] and g["rules"]["always_hold"]["promoted"] == 0
    for rec in g["challengers"].values():  # truth on cost, the gate's playbook, and the attack the gate cannot see
        assert set(rec["truly_worse_by"]) == {"cost", "playbook", "whitebox"}
        assert rec["truly_worse"] == any(rec["truly_worse_by"].values())
    assert "production_model" in g and "gate_aware" in p and p["gate_aware"]["adaptive_poison_rows_train"] is None


def test_validation_poison_sits_in_the_validation_window(ctx):
    plan = ctx._grid.plans[int(ctx._poison_plan)]
    va = ctx.idx["def"]["val"]
    lo, hi = float(ctx.t[va].min()), float(ctx.t[va].max())
    rows, orig = process._poison_rows(ctx, plan, 2, window=(lo, hi), units=15, rng=np.random.default_rng(0))
    assert rows["unit"].nunique() == 15 and len(rows) == len(orig)
    t = rows["event_time"].to_numpy(float)
    assert lo <= t.min() and t.max() <= hi + 24 * 3600  # later pieces run at most a few hours past the window
    assert np.all(ctx.y[orig] == 1) and np.isin(orig, ctx.idx["pool"]).all()
    train, _ = process._poison_rows(ctx, plan, 2)
    first = train[train["unit"] < len(process._pool_frauds(ctx))]
    assert np.all(train["event_time"].to_numpy(float)[len(first):] - first["event_time"].to_numpy(float)
                  == pytest.approx(2 * 86400.0))  # training copies sit two days apart
    Xq, _ = process._poison(ctx, plan, 2, window=(lo, hi), units=15, rng=np.random.default_rng(0))
    assert len(Xq) == len(rows) and set(ctx.cols[0]) <= set(Xq.columns)


def test_the_process_summary_and_its_section_render_from_several_seeds(results):
    from fraud_detection.defenses import stats

    seeds = []
    for i in range(3):
        meta = {"dataset": "synthetic_paysim", "seed": i, "phase": "screen" if i < 2 else "confirm",
                "test_hash": f"h{i}", "process": results if i else {**results, "audits": {"error": "boom"}}}
        seeds.append(stats.SeedOutcome("synthetic_paysim", i, meta["phase"], [], meta))
    ps = report.process_summary(seeds)
    assert ps["seeds"] == 3 and not ps["fixed_data"] and ps["errors"]["audits"] == ["seed 0: boom"]
    assert ps["audits"]["n_seeds"] == 2  # a failed seed drops out of that experiment only
    v = ps["verdicts"]["data_cleaning"]["synthetic_paysim"]
    assert v and all(r["n_seeds"] == 3 and r["verdict"] in report.PROCESS_MARK for r in v.values())
    assert set(ps["verdicts"]) == {"data_cleaning", "targeted_audits", "drift_detection", "release_gates"}
    a = {"datasets": {"synthetic_paysim": {"process": ps}}}
    report._holm_process(a)  # as analyse does: Holm across each defense's comparisons, then the measured answers
    assert all("p_holm" in r and "verdict_unadjusted" in r for r in v.values() if r.get("p") is not None)
    ps["questions"] = report._process_questions(ps, "synthetic_paysim")
    assert all(q for q in ps["questions"].values())
    roles = {r["role"] for d in ps["verdicts"].values() for r in d["synthetic_paysim"].values()}
    assert {"primary", "control", "side_effect", "threat"} <= roles  # controls never count for the defense
    gates = ps["verdicts"]["release_gates"]["synthetic_paysim"]
    assert gates["always_hold: errors minus no gate"]["role"] == "control"
    lines = []
    report._process_md(a, lines.append)
    text = "\n".join(lines)
    assert "### Release gates" in text and "seed 0: boom" in text and "Not measured" in text


def test_training_poison_is_downsampled_like_legitimate_rows(ctx):
    """Regression: with negative downsampling of legitimate training rows, the poison (labelled legitimate) was
    kept whole, so the model trained on about 1/keep times the poison share the validation window carried."""
    plan = ctx._grid.plans[int(ctx._poison_plan)]
    full, _ = process._poison(ctx, plan, 3)
    half, _ = process._poison(ctx, plan, 3, keep=0.5)
    assert 0.3 * len(full) < len(half) < 0.7 * len(full)


def test_across_seed_verdicts_need_every_seed_and_honest_intervals():
    """Regression: a seed pointing the other way still gave 'helps'; identical seeds gave a zero-width interval and a
    verdict; the fixed-data interval used z and came out narrower than the fresh-data t-interval."""
    agg = report._across_seeds([-3, -3, -3, -3, 0.5], [0.0] * 5, False)
    assert agg["ci95"][1] < 0 and report._process_verdict(agg, True) == "no measurable effect"
    same = report._across_seeds([-2.0] * 5, [0.0] * 5, False)
    assert same["all_equal"] and same["p"] == pytest.approx(2 * 0.5 ** 5)
    assert report._process_verdict(same, True) == "no measurable effect"  # 5 unanimous seeds: p = 0.0625
    fresh = report._across_seeds([-1.0, -2.0, 0.0, -1.0, -2.0], [0.0] * 5, False)
    fixed = report._across_seeds([-1.0, -2.0, 0.0, -1.0, -2.0], [0.0] * 5, True)
    assert fixed["ci95"][1] - fixed["ci95"][0] >= fresh["ci95"][1] - fresh["ci95"][0] - 1e-12
    assert report._process_verdict(report._across_seeds([-3.0, -2.5, -3.5], [0.0] * 3, False), True) == "helps"
