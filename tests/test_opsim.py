"""Unit tests for the operations simulator (`fraud_detection.opsim`), one component at a time.

The engine-level checks (conservation, capacity, label timing, retraining, the replica against the model's test
split) are in `test_opsim_validation.py`. Both files build a hermetic reference from the session's tiny trained
workspace (`conftest.trained_workspace`), with the bundle pieces the simulator needs added in a separate folder.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

from fraud_detection import config as repo_config
from fraud_detection import conformal, ood, synth
from fraud_detection.features import matrix
from fraud_detection.opsim import analysis, fraudsters, labels, policies
from fraud_detection.opsim.config import (
    FRAUD_PER_MONTH,
    MONTH_DAYS,
    ReviewConfig,
    deep_merge,
    get_dotted,
    make_config,
    set_dotted,
    to_dict,
)
from fraud_detection.opsim.reviewers import (
    OVERFLOW_APPROVE,
    OVERFLOW_DECLINE,
    REVIEW_APPROVE,
    REVIEW_DECLINE,
    ReviewTeam,
)
from fraud_detection.opsim.traffic import (
    RAW_COLUMNS,
    build_legit,
    fast_matrix,
    fraud_history,
    fraud_history_fast,
    history_cols,
    legit_month,
    ramp,
)
from fraud_detection.train import load_split

# The simulator scores numpy arrays (built column by column in the model's own feature order, tested equal to
# `features.matrix`) with models fitted on named DataFrame columns; sklearn warns about the missing names.
pytestmark = pytest.mark.filterwarnings("ignore:X does not have valid feature names")


# --------------------------------------------------------------------------- hermetic reference
def build_reference(tmp_path_factory, workspace):
    """Bundles for the simulator from the tiny workspace: best.joblib plus conformal quantiles, an OOD detector and
    a two-member ensemble, written to their own folder so other tests' bundles are untouched."""
    from fraud_detection.opsim.models import Reference

    d = tmp_path_factory.mktemp("opsim_models")
    best = joblib.load(repo_config.MODELS_DIR / "best.joblib")
    cols = list(best["columns"])
    X_tr, y_tr = load_split("train")
    X_val, y_val = load_split("val")
    X_tr, X_val = X_tr.reindex(columns=cols, fill_value=0).astype(float), X_val.reindex(columns=cols,
                                                                                         fill_value=0).astype(float)
    p_val = best["model"].predict_proba(X_val)[:, 1]
    best["conformal"] = conformal.fit_quantiles(p_val, y_val.to_numpy(), 0.05)
    ood.attach(best, X_tr, X_val, n_estimators=25)
    joblib.dump(best, d / "best.joblib")
    rng = np.random.default_rng(0)
    members = []
    for i in range(2):
        idx = rng.integers(0, len(X_tr), len(X_tr))
        members.append(HistGradientBoostingClassifier(max_iter=30, random_state=i).fit(X_tr.iloc[idx],
                                                                                       y_tr.iloc[idx]))
    joblib.dump({"name": "ens", "members": members, "columns": cols}, d / "ensemble.joblib")
    return Reference.load(models_dir=d)


@pytest.fixture(scope="module")
def ref(trained_workspace, tmp_path_factory):
    return build_reference(tmp_path_factory, trained_workspace)


# --------------------------------------------------------------------------- config
def test_config_rejects_unknown_keys_and_bad_enums():
    with pytest.raises(ValueError, match="unknown key"):
        make_config({"review": {"capacity": 0.1}})
    with pytest.raises(ValueError, match="not in"):
        make_config({"review": {"overflow": "maybe"}})
    with pytest.raises(ValueError, match="not in"):
        make_config({"policy": {"hybrid_fill": "everything"}})


def test_config_layers_and_dotted_access():
    cfg = make_config({"review": {"tpr": 0.8}}, set_dotted({}, "review.fpr", 0.07))
    assert cfg.review.tpr == 0.8 and cfg.review.fpr == 0.07
    assert get_dotted(to_dict(cfg), "review.fpr") == 0.07
    merged = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}})
    assert merged == {"a": {"b": 1, "c": 3}}
    # lists replace whole; archetypes given in a scenario replace the default population
    cfg = make_config({"fraud": {"archetypes": {"solo": {"share": 1.0, "strategies": {"drain": 1.0}}}}})
    assert list(fraudsters.archetypes(cfg)) == ["solo"]
    assert set(fraudsters.archetypes(make_config())) == set(fraudsters.DEFAULT_ARCHETYPES)


def test_drift_speed_overrides_every_wave():
    cfg = make_config({"drift": {"novel_ramp_days": 9, "novel": [{"start_day": 4, "ramp_days": 1}]}})
    assert cfg.drift.novel_waves()[0].ramp_days == 9
    assert cfg.drift.novel[0].ramp_days == 1  # the stored wave is unchanged
    assert ramp(np.array([3, 4, 8, 20]), 4, 9).tolist() == pytest.approx([0.0, 1 / 9, 5 / 9, 1.0])


def test_capacity_and_volume_follow_scale():
    cfg = make_config({"traffic": {"scale": 0.5}, "review": {"capacity_share": 0.01}})
    assert cfg.capacity_per_day() == round(0.01 * 299_610 * 0.5 / MONTH_DAYS)
    assert fraudsters.base_daily_frauds(cfg) == pytest.approx(FRAUD_PER_MONTH * 0.5 / MONTH_DAYS)


# --------------------------------------------------------------------------- traffic
def test_legit_month_reproduces_synth_generate():
    n = 3000
    ours = legit_month(np.random.default_rng(5), n)
    theirs = synth.generate(n, 0.0, seed=5)
    theirs = theirs[theirs["isFraud"] == 0][RAW_COLUMNS]
    key = ["step", "amount", "nameOrig"]
    a = ours.sort_values(key).reset_index(drop=True)
    b = theirs.sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


def test_fast_fraud_history_and_features_match_the_repo_pipeline(ref):
    cfg = make_config({"traffic": {"scale": 0.02, "months": 1}, "fraud": {"prevalence": 30.0},
                       "drift": {"novel": [{"start_day": 2, "share": 0.5}]}})
    L = build_legit(cfg, ref.best, 0)
    pop = fraudsters.FraudPopulation(cfg, 0)
    prior, book, rows = None, {}, 0
    for d in range(6):
        fr = pop.generate(d)
        if not fraudsters.n_rows(fr):
            continue
        df = fraudsters.frame(fr)
        if prior is None:
            prior = df.iloc[:0][["step", "nameDest", "nameOrig", "amount"]]
        slow = fraud_history(df, L.month_frames[0], prior)
        prior = pd.concat([prior, df[["step", "nameDest", "nameOrig", "amount"]]], ignore_index=True)
        fast = fraud_history_fast(fr, L.month_index[0], book)
        for c in history_cols():
            np.testing.assert_allclose(np.asarray(fast[c], float), slow[c].to_numpy(float), rtol=1e-12, atol=1e-6)
        X_slow = matrix(ref.best, slow[RAW_COLUMNS + history_cols()]).to_numpy()
        # equal up to the last bits of the prior-amount sums (summed per account instead of by cumulative sum)
        np.testing.assert_allclose(fast_matrix(ref.columns, fast), X_slow, rtol=1e-12, atol=1e-6)
        rows += len(X_slow)
    assert rows > 20
    assert max(len(v) for v in book["nameDest"].values()) > 1, "mule destinations should repeat within the month"


def test_legit_stream_is_time_ordered_with_month_reset(ref):
    cfg = make_config({"traffic": {"scale": 0.01, "months": 2}})
    L = build_legit(cfg, ref.best, 3)
    assert np.all(np.diff(L.t) >= 0)
    assert L.day_start[0] == 0 and L.day_start[-1] == len(L)
    assert L.customer.max() < L.n_customers
    # history restarts each month: the first hour of month two has no destination history from month one
    step_col, prior_col = ref.columns.index("step"), ref.columns.index("dest_prior_txns")
    m2 = L.X[L.day >= MONTH_DAYS]
    first = m2[:, step_col] == m2[:, step_col].min()
    assert first.any() and np.all(m2[first, prior_col] == 0)
    assert L.X[L.day < MONTH_DAYS][:, prior_col].max() > 0


# --------------------------------------------------------------------------- fraudsters
def test_fraud_generation_is_deterministic_and_seeded():
    cfg = make_config({"traffic": {"scale": 0.2}})
    a = fraudsters.FraudPopulation(cfg, 1).generate(3)
    b = fraudsters.FraudPopulation(cfg, 1).generate(3)
    c = fraudsters.FraudPopulation(cfg, 2).generate(3)
    assert fraudsters.n_rows(a) > 0
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    assert fraudsters.n_rows(a) != fraudsters.n_rows(c) or not np.array_equal(a["amount"], c["amount"])


def test_adaptation_moves_weight_toward_what_gets_through_and_eta_zero_never_moves():
    cfg = make_config({"fraud": {"archetypes": {
        "learner": {"share": 0.5, "strategies": {"classic": 0.5, "mimic": 0.5}, "eta": 1.0},
        "stubborn": {"share": 0.5, "strategies": {"classic": 0.5, "mimic": 0.5}, "eta": 0.0}}}})
    pop = fraudsters.FraudPopulation(cfg, 0)
    for _ in range(10):
        for name in ("learner", "stubborn"):
            src = np.array([name] * 40)
            idx = np.array([0, 1] * 20)
            pop.observe(src, idx, idx == 1)  # mimic always succeeds, classic always fails
    w = pop.strategy_weights()
    assert w["learner"]["mimic"] > 0.8
    assert w["stubborn"] == {"classic": 0.5, "mimic": 0.5}


def test_novel_wave_is_silent_before_its_start_day():
    cfg = make_config({"traffic": {"scale": 1.0}, "fraud": {"archetypes": {"x": {"share": 0.01}}},
                       "drift": {"novel": [{"start_day": 5, "ramp_days": 1, "share": 5.0}]}})
    pop = fraudsters.FraudPopulation(cfg, 0)
    before = sum(pop.generate(d)["novel"].sum() for d in range(5))
    after = sum(pop.generate(d)["novel"].sum() for d in range(5, 8))
    assert before == 0 and after > 50
    rows = pop.generate(6)
    nov = rows["novel"]
    assert set(rows["type"][nov]) == {"PAYMENT"} and all(str(x).startswith("M") for x in rows["nameDest"][nov])


# --------------------------------------------------------------------------- reviewers
def _team(**kw):
    return ReviewTeam(ReviewConfig(**{"shift_start": 8, "shift_hours": 12, "headcount": 2, **kw}), 24)


def test_review_team_never_exceeds_capacity_and_only_works_on_shift():
    team = _team(sla_hours=1000)
    n = 200
    team.submit(np.arange(n), np.zeros(n), np.random.default_rng(0).random(n), np.zeros(n, bool), np.ones(n))
    worked = {}
    for h in range(72):
        r = team.run_hour(h)
        worked[h] = int(np.isin(r.kind, (REVIEW_APPROVE, REVIEW_DECLINE)).sum())
    for day in range(3):
        assert team.reviewed_by_day.get(day, 0) <= 24
        assert sum(worked[h] for h in range(24 * day, 24 * day + 8)) == 0  # before the shift
        assert sum(worked[h] for h in range(24 * day + 20, 24 * day + 24)) == 0  # after it
    assert sum(team.reviewed_by_day.values()) == 72


def test_review_queue_order_and_overflow_rules():
    team = _team(sla_hours=10, overflow="approve")
    pri = np.array([0.1, 0.9, 0.5])
    team.submit(np.array([10, 11, 12]), np.full(3, 7.0), pri, np.zeros(3, bool), np.ones(3))
    r = team.run_hour(8)  # 2 per hour of capacity: the two highest priorities go first
    assert list(r.ref) == [11, 12]
    team = _team(sla_hours=2, overflow="decline")
    team.submit(np.array([1]), np.array([0.0]), np.array([1.0]), np.array([True]), np.array([0.0]))
    kinds = np.concatenate([team.run_hour(h).kind for h in range(3)])
    assert list(kinds) == [OVERFLOW_DECLINE] and len(team) == 0
    team = _team(sla_hours=2, overflow="decline")  # a per-case fallback overrides the global rule
    team.submit(np.array([1]), np.array([0.0]), np.array([1.0]), np.array([True]), np.array([0.0]),
                fallback=np.array([0]))
    kinds = np.concatenate([team.run_hour(h).kind for h in range(3)])
    assert list(kinds) == [OVERFLOW_APPROVE]


def test_reviewer_accuracy_and_fatigue():
    rng = np.random.default_rng(1)
    team = ReviewTeam(ReviewConfig(tpr=0.9, fpr=0.0, fatigue_tpr=0.0, fatigue_fpr=0.0, sla_hours=1e6, headcount=1,
                                   shift_hours=24), 100_000)
    n = 4000
    team.submit(np.arange(n), np.zeros(n), np.zeros(n), np.ones(n, bool), rng.random(n))
    kinds = np.concatenate([team.run_hour(h).kind for h in range(24)])
    assert abs(np.mean(kinds == REVIEW_DECLINE) - 0.9) < 0.03
    tired = ReviewTeam(ReviewConfig(tpr=0.9, fpr=0.0, fatigue_tpr=0.5, fatigue_fpr=0.0, sla_hours=1e6, headcount=1,
                                    shift_hours=24), n)
    tired.submit(np.arange(n), np.zeros(n), -np.arange(n, dtype=float), np.ones(n, bool), rng.random(n))
    res = [tired.run_hour(h) for h in range(24)]
    kinds = np.concatenate([r.kind for r in res])
    late = np.concatenate([r.fatigue for r in res]) > 0.75
    assert np.mean(kinds[late] == REVIEW_DECLINE) < np.mean(kinds[~late] == REVIEW_DECLINE) - 0.1


# --------------------------------------------------------------------------- labels
def test_label_store_timing_and_latest_label():
    store = labels.LabelStore()
    store.add([1, 2], [1, 0], [10.0, 30.0], [5.0, 6.0], "review")
    store.add([1], [0], [20.0], [5.0], "audit")
    with pytest.raises(AssertionError):
        store.add([3], [1], [1.0], [2.0], "chargeback")
    a = store.available(15.0)
    assert a["ref"].tolist() == [1] and a["label"].tolist() == [1]
    a = store.available(25.0).set_index("ref")
    assert a.loc[1, "label"] == 0 and 2 not in a.index  # the later audit overrides; ref 2 not yet arrived
    assert store.counts()["review"] == 2


def test_label_regimes_resolve_and_noise_flips_at_the_set_rate():
    oracle = labels.resolve(make_config({"labels": {"regime": "oracle"}}).labels)
    assert oracle.oracle
    reviewed = labels.resolve(make_config({"labels": {"regime": "reviewed_only"}}).labels)
    assert reviewed.review and not reviewed.chargebacks
    custom = labels.resolve(make_config({"labels": {"regime": "production", "report_prob": 0.1}}).labels)
    assert custom.report_prob == 0.1
    u = np.random.default_rng(0).random(20_000)
    flipped = labels.flip_labels(np.zeros(20_000, np.int8), u, 0.05)
    assert abs(flipped.mean() - 0.05) < 0.01


# --------------------------------------------------------------------------- policies
def _ctx(p, cfg, capacity=10, u=None):
    from fraud_detection.opsim.models import ModelState, Scores

    n = len(p)
    s = Scores(p, p, np.ones(n, bool), p > 0.5, p > 0.9, p, p, np.full(n, 0.01))
    st = ModelState(0, None, 0.5, None, 0.09, (0.05, 0.5), {"alpha": 0.1, "q_legit": 0.3, "q_fraud": 0.6}, None,
                    ens_threshold=0.5, std_cutoff=0.5, audit_cutoff=0.3)
    return policies.DayContext(0, s, st, cfg, capacity, float(n), np.linspace(0, 1, n) if u is None else u)


def test_decision_costs_and_abstention_rule():
    cfg = make_config()
    p = np.linspace(0, 1, 101)
    decline, approve, review = policies.decision_costs(p, cfg)
    assert np.all(np.diff(approve) > 0) and np.all(np.diff(decline) < 0)
    d = policies.make("abstention", cfg).decide(_ctx(p, cfg))
    reviewed = d.action == policies.REVIEW
    assert reviewed.any() and not reviewed[0] and not reviewed[-1]
    assert np.all(review[reviewed] < np.minimum(decline, approve)[reviewed])
    assert np.all(d.action[~reviewed] == np.where(decline < approve, policies.DECLINE, policies.APPROVE)[~reviewed])


def test_every_policy_returns_one_action_per_transaction():
    cfg = make_config()
    p = np.random.default_rng(0).random(500) ** 3
    for name in policies.POLICIES:
        d = policies.make(name, cfg).decide(_ctx(p, cfg))
        assert d.action.shape == p.shape and d.priority.shape == p.shape
        assert set(np.unique(d.action)) <= {policies.APPROVE, policies.DECLINE, policies.REVIEW}
    with pytest.raises(ValueError):
        policies.make("magic", cfg)


def test_random_audit_rate_and_hybrid_budget():
    cfg = make_config()
    p = np.zeros(10_000)
    d = policies.make("random_audit", cfg).decide(_ctx(p, cfg, capacity=100, u=np.random.default_rng(0).random(10_000)))
    assert abs((d.action == policies.REVIEW).sum() - 100) < 35
    hy = policies.make("hybrid", make_config({"policy": {"hybrid_fill": "near_miss", "hybrid_target_fill": 0.5}}))
    rng = np.random.default_rng(1)
    counts = []
    for _ in range(8):
        q = rng.random(2000) ** 6
        counts.append(int((hy.decide(_ctx(q, cfg, capacity=40, u=rng.random(2000))).action == policies.REVIEW).sum()))
    assert all(abs(c - 20) <= 12 for c in counts[1:]), counts  # after the first day, about half the capacity


# --------------------------------------------------------------------------- analysis
def test_pareto_mask_and_weight_map():
    pts = np.array([[1, 5, 1], [2, 2, 2], [3, 3, 3], [5, 1, 1]], float)
    assert analysis.pareto_mask(pts).tolist() == [True, True, False, True]
    means = pd.DataFrame({"policy": ["a", "b"], "cost_operating": [10.0, 0.0], "cost_fraud": [0.0, 5.0],
                          "cost_friction": [0.0, 0.0]})
    wm = analysis.weight_map(means, step=0.5)
    eq = wm[(wm["w_cost_operating"] - 1 / 3).abs() < 1e-9]
    assert eq.empty  # a 0.5 grid has no equal-weight point
    assert set(wm["winner"]) == {"a", "b"}


def test_paired_comparison_finds_the_cheapest_and_ties():
    rows = []
    for seed in range(5):
        rows += [{"variant": "v", "seed": seed, "policy": "a", "cost_total": 100 + seed},
                 {"variant": "v", "seed": seed, "policy": "b", "cost_total": 130 + seed},
                 {"variant": "v", "seed": seed, "policy": "c", "cost_total": 100 + seed + (-1) ** seed}]
    pv = analysis.paired_vs_best(pd.DataFrame(rows)).set_index("policy")
    assert pv.loc["a", "best"] == "a" or pv.loc["c", "best"] == "c"
    assert not pv.loc["b", "tied"] and pv.loc["b", "diff"] == pytest.approx(30.0)
    assert pv.loc["c", "tied"] and pv.loc["a", "tied"]
