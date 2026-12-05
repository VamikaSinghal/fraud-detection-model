"""Validation of the operations simulator as a whole: invariants every run must satisfy, and the replica check.

- conservation: every transaction ends in exactly one outcome;
- capacity: no day's reviews exceed the team's capacity;
- label timing: no label arrives before its event or before the review label delay;
- retraining: a refit only ever sees labels that had arrived by the end of its day;
- determinism and common random numbers;
- the replica: on traffic built like the training data (classic fraud only, no adaptation, no drift), the static
  threshold's recall and decline precision match what the repository's own pipeline gives on a fresh draw of the
  same synthetic generator;
- label-free monitoring reacts to a shift in legitimate behaviour;
- an end-to-end run of the experiment runner, storage and report on a tiny design.
"""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pytest
from test_opsim import build_reference

from fraud_detection import synth
from fraud_detection.features import matrix
from fraud_detection.opsim import engine, experiments, report
from fraud_detection.opsim.config import LEGIT_PER_MONTH, make_config
from fraud_detection.opsim.policies import POLICIES
from fraud_detection.sequence import add_account_history

# The simulator scores numpy arrays (built column by column in the model's own feature order, tested equal to
# `features.matrix`) with models fitted on named DataFrame columns; sklearn warns about the missing names.
pytestmark = pytest.mark.filterwarnings("ignore:X does not have valid feature names")


SMALL = {"traffic": {"scale": 0.02, "months": 1}, "fraud": {"prevalence": 10.0},
         "retrain": {"first_day": 8, "every_days": 8, "ensemble_k": 2, "base_negatives": 3000},
         "review": {"capacity_share": 0.01, "label_delay_hours": 30.0},
         "drift": {"novel": [{"start_day": 6, "share": 0.5, "ramp_days": 1}]}}


@pytest.fixture(scope="module")
def ref(trained_workspace, tmp_path_factory):
    return build_reference(tmp_path_factory, trained_workspace)


@pytest.fixture(scope="module")
def runs(ref):
    cfg = make_config(SMALL)
    shared = engine.prepare(cfg, ref, 0, POLICIES)
    return shared, {p: engine.simulate(shared, ref, p, keep_tx=True) for p in POLICIES}


def test_every_transaction_ends_in_exactly_one_outcome(runs):
    shared, res = runs
    n = len(shared.legit)
    for p, r in res.items():
        lo, fo = r.tx["legit"]["outcome"], r.tx["fraud"]["outcome"]
        assert len(lo) == n and lo.min() >= 0 and lo.max() <= engine.SKIPPED, p
        assert len(fo) == r.summary["frauds"] and fo.min() >= 0 and fo.max() < engine.SKIPPED, p
        s = r.summary
        assert s["legit"] + s["legit_skipped"] == n
        assert s["fraud_caught"] + s["fraud_missed"] == s["frauds"]
        approved = np.isin(lo, engine.APPROVED).sum()
        declined = np.isin(lo, engine.DECLINED).sum()
        assert approved + declined + (lo == engine.SKIPPED).sum() == n
        # held cases are resolved by a reviewer or by the overflow rule, never left pending
        held = np.isin(lo, engine.HELD)
        assert np.all(~np.isnan(r.tx["legit"]["resolve_time"][held]))


def test_review_capacity_is_never_exceeded(runs):
    shared, res = runs
    cap = shared.cfg.capacity_per_day()
    for p, r in res.items():
        assert max(r.tx["reviewed_by_day"].values(), default=0) <= cap, p
        assert (r.daily["reviews_done"] <= cap).all()
    assert any(r.summary["reviews"] > 0 for r in res.values())


def test_labels_never_arrive_before_their_event_or_delay(runs):
    shared, res = runs
    n = len(shared.legit)
    delay = shared.cfg.review.label_delay_hours
    for p, r in res.items():
        lab = r.tx["labels"]
        assert (lab["arrival"] >= lab["event_time"] - 1e-9).all(), p
        rv = lab[lab["source"] == "review"]
        refs = rv["ref"].to_numpy()
        resolve = np.where(refs < n, r.tx["legit"]["resolve_time"][np.minimum(refs, n - 1)],
                           r.tx["fraud"]["resolve_time"][np.maximum(refs - n, 0)])
        assert np.all(rv["arrival"].to_numpy() >= resolve + delay - 1e-9), p


def test_retraining_only_sees_labels_that_had_arrived(runs):
    _, res = runs
    seen = 0
    for r in res.values():
        lab = r.tx["labels"]
        for e in r.events:
            if e["kind"] != "retrain":
                continue
            seen += 1
            assert e["max_label_arrival"] is None or e["max_label_arrival"] <= e["T"]
            arrived = lab[lab["arrival"] <= e["T"]]["ref"].nunique()
            assert e["labels"] == arrived  # one label per transaction known at T, nothing from later
    assert seen >= 10


def test_runs_are_deterministic_and_share_random_numbers(runs, ref):
    shared, res = runs
    again = engine.simulate(shared, ref, "review_band", keep_tx=True)
    a = {k: v for k, v in res["review_band"].summary.items() if k != "wall_seconds"}
    b = {k: v for k, v in again.summary.items() if k != "wall_seconds"}
    assert json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)
    # every policy faces the same fraud attempts on the first day (before any adaptation can differ)
    day0 = [r.tx["fraud"]["amount"][r.tx["fraud"]["day"] == 0] for r in res.values()]
    assert all(np.array_equal(day0[0], d) for d in day0[1:])


def test_novel_wave_and_retraining_are_recorded(runs):
    _, res = runs
    for r in res.values():
        nv = r.summary["novel"]["merchant_drain"]
        assert nv["start_day"] == 6 and nv["attempts"] > 0
        for k in ("ttd_first_catch", "ttd_first_label", "ttd_reliable"):
            assert nv[k] is None or nv[k] >= 0
        assert [e["day"] for e in r.events if e["kind"] == "retrain"] == [8, 16, 24]
    assert any(r.summary["novel"]["merchant_drain"]["caught"] > 0 for r in res.values())


def _replica_cfg(seed_frauds: int = 120, rows: int = 6000):
    """The workspace's own generator: synth.generate(6000, 0.02): 5,880 legit rows and 120 frauds in a month,
    synth's pool sizes, classic fraud only."""
    scale = (rows - seed_frauds) / LEGIT_PER_MONTH
    return make_config({"traffic": {"scale": scale, "months": 1, "scale_pools": False},
                        "fraud": {"prevalence": seed_frauds / (390 * scale),
                                  "archetypes": {"replica": {"share": 1.0, "strategies": {"classic": 1.0},
                                                             "eta": 0.0}}},
                        "retrain": {"mode": "none"}})


def test_replica_matches_the_repo_pipeline_on_a_fresh_synthetic_draw(ref):
    cfg = _replica_cfg()
    sim = np.zeros(3)  # caught, frauds, declined legit
    for seed in range(4):
        shared = engine.prepare(cfg, ref, 100 + seed, ["static_threshold"])
        s = engine.simulate(shared, ref, "static_threshold").summary
        sim += (s["fraud_caught"], s["frauds"], s["legit_declined"])
    pipe = np.zeros(3)
    for seed in range(4):
        df = add_account_history(synth.generate(6000, 0.02, seed=200 + seed))
        p = ref.best["model"].predict_proba(matrix(ref.best, df))[:, 1]
        dec, y = p >= ref.best["threshold"], df["isFraud"].to_numpy() == 1
        pipe += ((dec & y).sum(), y.sum(), (dec & ~y).sum())
    rec_s, rec_p = sim[0] / sim[1], pipe[0] / pipe[1]
    prec_s, prec_p = sim[0] / (sim[0] + sim[2]), pipe[0] / (pipe[0] + pipe[2])
    se_rec = np.sqrt(rec_p * (1 - rec_p) * (1 / sim[1] + 1 / pipe[1]))
    se_prec = np.sqrt(prec_p * (1 - prec_p) * (1 / (sim[0] + sim[2]) + 1 / (pipe[0] + pipe[2])))
    assert abs(sim[1] - 480) < 80  # 120 frauds a month per seed
    assert abs(rec_s - rec_p) <= 3 * se_rec + 0.02, (rec_s, rec_p)
    assert abs(prec_s - prec_p) <= 3 * se_prec + 0.02, (prec_s, prec_p)


def test_monitor_reacts_to_a_legitimate_behaviour_shift(ref):
    cfg = make_config({"traffic": {"scale": 0.05, "months": 1}, "retrain": {"mode": "none"},
                       "drift": {"legit": [{"kind": "amount_scale", "start_day": 12, "ramp_days": 1,
                                            "magnitude": 4.0}]}})
    shared = engine.prepare(cfg, ref, 0, ["static_threshold"])
    d = engine.simulate(shared, ref, "static_threshold").daily
    before, after = d[d["day"] < 12], d[d["day"] >= 12]
    assert after["max_feature_psi"].mean() > 3 * before["max_feature_psi"].mean()
    assert (after["verdict"] == "alert").mean() > (before["verdict"] == "alert").mean()


def test_runner_storage_and_report_end_to_end(ref, tmp_path, monkeypatch):
    toml = """
[run]
name = "tiny"
policies = ["static_threshold", "abstention", "hybrid"]
[base]
traffic = { scale = 0.02, months = 1 }
retrain = { mode = "none" }
fraud = { prevalence = 5.0 }
[scenarios.a]
[scenarios.b]
review = { capacity_share = 0.002 }
[comparison]
scenarios = ["a", "b"]
seeds = [0, 1]
[sensitivity]
center = "a"
seeds = [0, 1]
factors = { "costs.c_fn" = [10.0, 30.0] }
[factorial]
center = "a"
seeds = [0]
factors = { "review.capacity_share" = [0.002, 0.01], "fraud.prevalence" = [1.0, 5.0] }
"""
    path = tmp_path / "tiny.toml"
    path.write_text(toml)
    exp = experiments.load_experiment(path)
    us = experiments.units(exp)
    assert sum(u.experiment == "sensitivity" for u in us) == 4  # the centre (c_fn = 10) runs once per seed
    monkeypatch.setitem(experiments._REF, "best", ref)
    run_dir = tmp_path / "results"
    con = experiments.connect(run_dir)
    with con:
        con.execute("insert into meta values ('config_path', ?)", (str(path),))
        con.execute("insert into meta values ('config', ?)", (toml,))
    for u in us:
        experiments.store(con, experiments.run_unit(exp, u), "test")
    assert experiments.done_keys(con) == {u.key for u in us}
    runs = experiments.load_runs(run_dir)
    assert len(runs) == 3 * len(us)
    daily = experiments.load_daily(run_dir, "comparison", "a")
    assert len(daily) == 2 * 3 * 31
    out = report.write_report(run_dir)
    text = out.read_text()
    for heading in ("Policy comparison", "Pareto frontiers", "Sensitivity", "Decision map"):
        assert heading in text
    summary = json.loads((run_dir / "summary.json").read_text())
    assert {"comparison", "sensitivity", "factorial"} <= set(summary)
    assert (run_dir / "figures" / "decision_map.png").exists()
    sqlite3.connect(run_dir / "results.sqlite").close()
