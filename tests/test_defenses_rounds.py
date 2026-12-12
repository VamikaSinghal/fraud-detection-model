"""Tests for adversarial training in several rounds (`rounds.py`) and its report section: each one checks a property a
reported claim depends on."""

import json

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from fraud_detection import config

SMOKE = config.ROOT / "defenses/configs/smoke.toml"


def test_rounds_end_to_end_round_one_is_the_main_studys_adversarial_training(tmp_path, monkeypatch):
    from fraud_detection.defenses import rounds, runner, system

    key, quiet = "synthetic_paysim", (lambda *_: None)
    out = rounds.run(SMOKE, only=[key], seeds=[0], n_rounds=2, results_dir=tmp_path, frozen_dir=tmp_path / "frozen",
                     log=quiet)
    assert out == tmp_path / "defense-smoke-rounds"
    m = json.loads((out / key / "seed0.json").read_text())
    pr = m["per_round"]
    assert m["rounds"] == 2 and [r["round"] for r in pr] == [0, 1, 2] and m["rounds_hash"] == rounds.ROUNDS_HASH
    assert pr[0]["examples"] == 0
    for a, b in zip(pr[:-1], pr[1:], strict=True):  # the union of evasions: a round adds only new ones
        assert b["examples"] == a["examples"] + a["new_examples"] and a["new_examples"] <= a["redteam"]["examples"]
    for r in pr:  # the white-box attacker may always send the clean fraud, so it never moves less than it
        assert r["value_moved"] >= r["value_moved_clean"] - 1e-12 and 0.0 <= r["recall"] <= 1.0
    assert (tmp_path / "frozen" / "defense-smoke-rounds" / f"{key}.json").exists()  # never the main run's file
    # round 0 is fit_system's plain model and round 1 its adversarial training: the same red team, the same refit
    cfg = runner.load_config(SMOKE)
    with threadpool_limits(int(cfg["threads"])):
        ctx = runner.prepare(key, cfg["datasets"][key], cfg, 0, "screen", frozen_path=tmp_path / "f.json")
        models, info = runner.fit_system(ctx, "def")
    assert info["R0"]["redteam"] == pr[0]["redteam"]
    va, c = ctx.idx["def"]["val"], cfg["cost"]
    for k, v in ((0, (0, 0)), (1, (1, 0))):
        mod = models[v]
        thr = system.cost_threshold(ctx.y[va], mod.base.predict_proba(ctx.X.iloc[va][mod.cols])[:, 1], c["fraud"],
                                    c["false_block"])
        assert mod.n_adversarial == pr[k]["examples"] and int(mod.base.n_iter_) == pr[k]["n_iter"]
        assert thr == pytest.approx(pr[k]["threshold"])
    # a saved seed is reused when it has at least the rounds asked for; more rounds recompute it

    class Recomputed(Exception):
        pass

    def recompute(*a, **k):
        raise Recomputed

    monkeypatch.setattr(runner, "prepare", recompute)
    for n in (1, 2):
        rounds.run(SMOKE, only=[key], seeds=[0], n_rounds=n, results_dir=tmp_path, frozen_dir=tmp_path / "frozen",
                   log=quiet)
    with pytest.raises(Recomputed):
        rounds.run(SMOKE, only=[key], seeds=[0], n_rounds=3, results_dir=tmp_path, frozen_dir=tmp_path / "frozen",
                   log=quiet)


def test_rounds_skip_attack_inert_datasets_unless_named(tmp_path, monkeypatch):
    from fraud_detection.defenses import rounds, runner

    cfg = runner.load_config(SMOKE)
    run_dir = tmp_path / cfg["name"]
    calls = []
    monkeypatch.setattr(rounds, "run_seed", lambda key, c, seed, *a, **k: calls.append((key, seed)))
    # the report's marks, when its analysis was made under this configuration
    run_dir.mkdir()
    (run_dir / "analysis.json").write_text(json.dumps({"stamp": {"config_hash": cfg["_hash"]}, "datasets": {
        "synthetic_paysim": {"attack_inert": False}, "handbook_sim": {"attack_inert": True}}}))
    assert rounds.attack_inert(run_dir, cfg) == {"synthetic_paysim": False, "handbook_sim": True}
    rounds.run(SMOKE, results_dir=tmp_path, frozen_dir=tmp_path, log=lambda *_: None)
    every = cfg["seeds"] + cfg["confirm_seeds"]
    assert calls == [("synthetic_paysim", s) for s in every]
    calls.clear()
    rounds.run(SMOKE, only=["handbook_sim"], seeds=every[:1], results_dir=tmp_path, frozen_dir=tmp_path,
               log=lambda *_: None)
    assert calls == [("handbook_sim", every[0])]
    # without an analysis of this configuration: the report's rule on the run's saved seeds
    (run_dir / "analysis.json").write_text(json.dumps({"stamp": {"config_hash": "other"}, "datasets": {}}))
    for ds, gap in (("synthetic_paysim", 0.5), ("handbook_sim", 0.0)):
        (run_dir / ds).mkdir()
        (run_dir / ds / "seed0.json").write_text(json.dumps({"config_hash": cfg["_hash"]}))
        np.savez(run_dir / ds / "seed0.npz", cells=np.array(["-", "A"]), **{
            "none.stolen": np.full((2, 4), 0.1, np.float32), "whitebox.stolen": np.full((2, 4), 0.1 + gap, np.float32)})
    assert rounds.attack_inert(run_dir, cfg) == {"synthetic_paysim": False, "handbook_sim": True}
    with pytest.raises(ValueError, match="not configured"):
        rounds.run(SMOKE, only=["paysim"], results_dir=tmp_path, frozen_dir=tmp_path, log=lambda *_: None)
    with pytest.raises(ValueError, match="not configured"):
        rounds.run(SMOKE, seeds=[99], results_dir=tmp_path, frozen_dir=tmp_path, log=lambda *_: None)
    with pytest.raises(ValueError, match="at least 1"):
        rounds.run(SMOKE, n_rounds=0, results_dir=tmp_path, frozen_dir=tmp_path, log=lambda *_: None)


def test_cli_rounds_passes_its_arguments(monkeypatch):
    from fraud_detection.defenses import cli, rounds

    got = {}
    monkeypatch.setattr(rounds, "run", lambda config, **k: got.update(config=config, **k) or "out")
    cli.main(["rounds", "x.toml", "--only", "synthetic_paysim", "--seeds", "5", "6", "--rounds", "2"])
    assert got == {"config": "x.toml", "only": ["synthetic_paysim"], "seeds": [5, 6], "n_rounds": 2, "force": False}
    cli.main(["rounds", "x.toml"])
    assert got["only"] is None and got["seeds"] is None and got["n_rounds"] == 3


def _seed(d, ds, seed, takes, costs, config_hash="cfg", code_hash="code", rounds_hash=None):
    from fraud_detection.defenses import rounds

    per = [{"round": k, "examples": 100 * k, "cost_per_1000": c, "recall": 0.9, "value_moved": t,
            "redteam": {"frauds": 50, "missed_clean": 0, "evasions": 50 - 10 * k, "examples": 80}}
           for k, (t, c) in enumerate(zip(takes, costs, strict=True))]
    p = d / ds / f"seed{seed}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"dataset": ds, "seed": seed, "config_hash": config_hash, "code_hash": code_hash,
                             "rounds_hash": rounds_hash or rounds.ROUNDS_HASH, "redteam_frauds": 50, "seconds": 1.0,
                             "rounds": len(per) - 1, "per_round": per}))


NOISE = (-0.01, 0.0, 0.01, 0.005, -0.004)


def _summary(tmp_path, paths: dict, inert=()):
    from fraud_detection.defenses import report

    d = tmp_path / "run-rounds"
    for ds, path in paths.items():
        for s, e in enumerate(NOISE):
            _seed(d, ds, s, [x + e * (k > 1) for k, x in enumerate(path)], [3.0, 3.5, 3.5 + e, 3.5 + 2 * e])
    out = {"stamp": {"config_hash": "cfg", "code_hash": "code"},
           "datasets": {ds: {"attack_inert": ds in inert, "fixed_data": False} for ds in paths}}
    return report.rounds_summary(tmp_path / "run", out, {}, {})


def test_rounds_summary_classifies_the_take_after_round_one(tmp_path):
    from fraud_detection.defenses import report

    assert report.rounds_summary(tmp_path / "run", {"stamp": {}, "datasets": {}}, {}, {}) is None  # no folder
    paths = {"falls": [0.9, 0.5, 0.4, 0.3], "back_up": [0.9, 0.5, 0.55, 0.7], "dip": [0.9, 0.5, 0.3, 0.5],
             "flat": [0.9, 0.5, 0.5, 0.5], "inert": [0.0, 0.0, 0.0, 0.0], "rise_fall": [0.9, 0.5, 0.7, 0.3],
             "fall_rise": [0.9, 0.5, 0.3, 0.7]}
    r = _summary(tmp_path, paths, inert=("inert",))
    assert list(r["datasets"]) == list(paths)  # the run's dataset order, not the folder's
    trend = {ds: report._rounds_trend(rec) for ds, rec in r["datasets"].items()}
    assert trend["falls"] == "keeps falling after round 1"
    assert trend["back_up"].startswith("comes back: it is higher")
    # a round between the first and the last with a mark the last does not share is named, with both directions
    assert trend["dip"] == ("is measurably lower than after round 1 by round 2, but not measurably different after "
                            "the last round")
    assert trend["rise_fall"] == "is measurably higher than after round 1 by round 2, then lower after the last round"
    assert trend["fall_rise"] == "is measurably lower than after round 1 by round 2, then higher after the last round"
    assert trend["flat"].startswith("shows no measurable change")
    assert trend["inert"].startswith("says nothing about robustness")
    rec = r["datasets"]["falls"]
    assert rec["seeds"] == list(range(len(NOISE))) and rec["rounds"] == 3 and rec["redteam_frauds"] == 50
    r0, r1, r3 = (rec["per_round"][k] for k in (0, 1, 3))
    assert r1["vs_round1"] == {} and r0["mean"]["value_moved"] == pytest.approx(0.9)
    v = r3["vs_round1"]["value_moved"]
    assert v["point"] == pytest.approx(-0.2 + np.mean(NOISE)) and v["ci95"][1] < 0 and v["p_holm"] >= v["p"]
    # Holm across the dataset's comparisons with round 1 (rounds 0, 2 and 3); an attack-inert dataset gets no verdict
    assert v["family_size"] == 3 and "verdict" not in r["datasets"]["inert"]["per_round"][3]["vs_round1"]["value_moved"]
    assert r3["mean"]["evasions"] == 20 and r3["mean"]["examples"] == 300


def test_a_significant_change_the_seeds_disagree_on_is_unsettled(tmp_path):
    from fraud_detection.defenses import report

    d = tmp_path / "run-rounds"
    for s, last in enumerate((0.2, 0.2, 0.22, 0.18, 0.19, 0.51)):  # one seed moves the other way
        _seed(d, "ds", s, [0.9, 0.5, 0.4, last], [3.0, 3.5, 3.5, 3.5])
    out = {"stamp": {"config_hash": "cfg", "code_hash": "code"}, "datasets": {"ds": {"attack_inert": False}}}
    rec = report.rounds_summary(tmp_path / "run", out, {}, {})["datasets"]["ds"]
    v = rec["per_round"][3]["vs_round1"]["value_moved"]
    assert v["p_holm"] < 0.05 and v["ci95"][1] < 0 and v["verdict"] == "inconsistent across seeds"
    assert report._rounds_trend(rec).startswith("is unsettled")
    assert rec["per_round"][3]["vs_round1"]["cost_per_1000"]["verdict"] == "no measurable effect"  # all seeds equal


def test_rounds_summary_needs_three_seeds_and_the_runs_stamps(tmp_path):
    from fraud_detection.defenses import report

    d = tmp_path / "run-rounds"
    for s in (0, 1):
        _seed(d, "ds", s, [0.9, 0.5, 0.3 + 0.01 * s], [3.0, 3.5, 3.5])
    _seed(d, "ds", 2, [0.9, 0.5, 0.2], [3.0, 3.5, 3.5], config_hash="old")  # another configuration: left out
    _seed(d, "ds", 3, [0.9, 0.5], [3.0, 3.5])
    (d / "ds" / "seed4.json").write_text(json.dumps({"dataset": "ds", "seed": 4, "skipped": "too few frauds"}))
    _seed(d, "ds", 5, [0.9, 0.5, 0.2], [3.0, 3.5, 3.5], rounds_hash="old")  # another rounds.py: left out
    out = {"stamp": {"config_hash": "cfg", "code_hash": "code"}, "datasets": {"ds": {"attack_inert": False}}}
    r = report.rounds_summary(tmp_path / "run", out, {}, {})
    rec = r["datasets"]["ds"]
    assert r["excluded"] == ["ds seed 2", "ds seed 5"] and rec["seeds"] == [0, 1, 3]
    assert rec["rounds"] == 1  # the rounds every seed has
    assert report._rounds_trend(rec).startswith("is not measured after round 1")
    for s in (2, 3, 5):
        (d / "ds" / f"seed{s}.json").unlink()
    r = report.rounds_summary(tmp_path / "run", out, {}, {})
    assert report._rounds_trend(r["datasets"]["ds"]) == "is inconclusive: fewer than three seeds"


def test_rounds_are_checked_against_the_main_study_only_on_the_same_test_rows(monkeypatch):
    from types import SimpleNamespace

    from fraud_detection.defenses import report, stats

    monkeypatch.setattr(stats, "replicates", lambda so, cfg, n, th, metrics: {"cost": np.array([[4.0, 3.0, 9.0]])})
    main = [SimpleNamespace(seed=0, meta={"test_hash": "h0"}, cells=["-", "A"]),
            SimpleNamespace(seed=1, meta={"test_hash": "other"}, cells=["-", "A"])]
    ms = [{"seed": s, "test_hash": f"h{s}", "per_round": [{"cost_per_1000": 4.0}, {"cost_per_1000": 3.5}]}
          for s in (0, 1, 2)]
    assert report._rounds_match(ms, main, {}) == {"seeds": 1, "baseline": 1, "adversarial": 0}


def test_rounds_section_is_written_only_when_the_experiment_ran(tmp_path):
    from fraud_detection.defenses import report, rounds

    lines = []
    report._rounds_md({"datasets": {}}, lines.append)
    assert lines == []
    a = {"rounds": _summary(tmp_path, {"falls": [0.9, 0.5, 0.4, 0.3]})}
    report._rounds_md(a, lines.append)
    text = "\n".join(lines)
    assert text.startswith("## Adversarial training in several rounds")
    assert f"results in `defenses/results/run-rounds/` from `rounds.py` `{rounds.ROUNDS_HASH}`)" in text
    assert "- falls (5 seeds, 3 rounds): the take keeps falling after round 1. The attacker moves 30.0%" in text
    assert "No seed of this experiment shares its test rows with the main study" in text
    rows = [x for x in lines if x.startswith("| falls") or x.startswith("|  |")]
    assert len(rows) == 4 and "| 0 (plain model) |" in rows[0] and "| 1 (main study) |" in rows[1]
    assert "−20.0 (" in rows[3] and rows[3].rstrip(" |").endswith("20 of 50")


def test_question_nine_reports_the_attacker_that_re_adapts_once_the_experiment_has_results(tmp_path):
    from fraud_detection.defenses import report

    none = " No attacker here adapts over time to the retrained model."
    assert report._rounds_q9({"datasets": {}}) == none and report._rounds_q9({"rounds": {"datasets": {}}}) == none
    paths = {"falls": [0.9, 0.5, 0.4, 0.3], "flat": [0.9, 0.5, 0.5, 0.5], "also_falls": [0.9, 0.5, 0.4, 0.2],
             "dip": [0.9, 0.5, 0.3, 0.5], "rise_fall": [0.9, 0.5, 0.7, 0.3]}
    text = report._rounds_q9({"rounds": _summary(tmp_path, paths)})
    assert "No attacker" not in text and "(#adversarial-training-in-several-rounds)" in text
    assert text.endswith("against after the first: keeps falling on falls, also_falls; no measurable change on flat; "
                         "falls, then is not measurably different from round 1 by the last round on dip; rises, then "
                         "falls below its round-1 level on rise_fall.")
