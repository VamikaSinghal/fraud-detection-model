"""Tests for the sweep of the review assumptions (defenses/sweep.py) and its report section."""

import json
import pathlib
import tomllib

import numpy as np
import pytest

from fraud_detection.defenses import attacks, report, runner, stats, sweep, system

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG, SMOKE = ROOT / "defenses/configs/defense.toml", ROOT / "defenses/configs/smoke.toml"


def test_every_variant_is_a_valid_configuration_that_changes_one_assumption(tmp_path):
    for path in (CONFIG, SMOKE):
        raw = tomllib.loads(path.read_text())
        assert tomllib.loads(sweep.to_toml(raw)) == raw
    raw, base = tomllib.loads(CONFIG.read_text()), runner.load_config(CONFIG)
    hashes = {base["_hash"]}
    for name, (key, value) in sweep.VARIANTS.items():
        cfg = sweep.variant_config(raw, name, tmp_path / name / "config.toml")
        assert cfg["_hash"] == runner.load_config(tmp_path / name / "config.toml")["_hash"]
        hashes.add(cfg["_hash"])
        assert cfg["name"] == f"{base['name']}-sweep-{name}" and cfg["process"]["enabled"] is False
        a, b = report._sweep_flat(runner.effective(base)), report._sweep_flat(runner.effective(cfg))
        assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == {"name", "process.enabled", key}
        assert b[key] == value
    assert len(hashes) == len(sweep.VARIANTS) + 1
    assert [system.code(c) for c in sweep.CELLS] == ["-", *(report.DEPLOY[f] for f in report.SWEEP_DEFENSES)]


def test_the_sweep_runs_every_variant_dataset_and_seed_into_files_of_its_own(tmp_path, monkeypatch):
    calls = []

    def record(key, cfg, seed, phase, cells, run_dir, refreeze=False, force=False, frozen_path=None, log=print):
        calls.append((key, cfg, seed, phase, cells, run_dir, frozen_path))
        return {}

    monkeypatch.setattr(runner, "run_seed", record)
    quiet = {"results_dir": tmp_path, "log": lambda *_: None}
    out = sweep.run(SMOKE, only=["synthetic_paysim"], variants=["budget-0.02", "fraud_catch-0.5"], **quiet)
    assert out == tmp_path / "defense-smoke-sweep"
    assert [(c[0], c[2], c[3], c[5].name) for c in calls] == [("synthetic_paysim", 0, "screen", "budget-0.02"),
                                                              ("synthetic_paysim", 0, "screen", "fraud_catch-0.5")]
    assert calls[0][1]["budget"] == 0.02 and calls[1][1]["review"]["fraud_catch"] == 0.5
    assert all(c[1]["process"]["enabled"] is False and c[4] == sweep.CELLS for c in calls)
    assert calls[0][6] == out / "frozen" / "budget-0.02" / "synthetic_paysim-seed0.json" != calls[1][6]
    assert (out / "budget-0.02" / "config.toml").exists()
    for bad in ({"variants": ["budget-0.5"]}, {"only": ["nope"]}, {"seeds": [1]}):  # seed 1 is a confirmation seed
        with pytest.raises(ValueError):
            sweep.run(SMOKE, **bad, **quiet)
    same = tmp_path / "same.toml"  # a run that already has a variant's value is that variant: nothing to run
    same.write_text(SMOKE.read_text() + "\n[review]\nfraud_catch = 0.5\n")
    calls.clear()
    sweep.run(same, only=["synthetic_paysim"], variants=["fraud_catch-0.5"], **quiet)
    assert calls == []


CELLS = ["-", "B", "Q", "E", "O", "BH"]


def _config(**over) -> dict:
    cfg = runner._merge(runner.DEFAULTS, {"name": "toy", "bootstrap": 200, "datasets": {"synthetic_paysim": {}}})
    return runner._merge(cfg, over)


def _outcome(seed: int, helps: set, nudge: set = frozenset(), n_legit=4000, n_fraud=200):
    """A screening seed of the six sweep systems: those in `helps` stop half the frauds the baseline lets through;
    those in `nudge` block one more legitimate transaction on seed 0 only; the rest decide like the baseline."""
    rng = np.random.default_rng(seed)
    act = np.zeros((len(CELLS), n_legit), np.int8)
    act[:, rng.random(n_legit) < 0.01] = system.BLOCK
    stolen = np.tile((rng.random(n_fraud) < 0.3).astype(np.float32), (len(CELLS), 1))
    for c in helps:
        stolen[CELLS.index(c)] *= rng.random(n_fraud) < 0.5
    for c in nudge:
        act[CELLS.index(c), np.flatnonzero(act[0] == 0)[0]] = system.BLOCK if seed == 0 else 0
    arrays = {"cells": np.array(CELLS), "legit_action": act, "shift.legit_action": act,
              "legit_time": rng.random(n_legit), "fraud_time": rng.random(n_fraud)}
    for pre in [*attacks.THREATS, "shift"]:
        arrays[f"{pre}.stolen"], arrays[f"{pre}.catch"] = stolen, 1 - stolen
        arrays[f"{pre}.deferred"] = np.zeros_like(stolen)
    meta = {"dataset": "synthetic_paysim", "seed": seed, "phase": "screen", "n_legit": n_legit,
            "n_fraud_total": n_fraud, "test_hash": f"t{seed}"}
    return stats.SeedOutcome("synthetic_paysim", seed, "screen", CELLS, meta, arrays)


def _save(run_dir, so, cfg, code="c0"):
    meta = {**so.meta, "effective_config": cfg, "config": {"name": cfg["name"]}, "code_hash": code,
            "config_hash": json.dumps(runner._merge(cfg, {"name": ""}), sort_keys=True)}
    p = run_dir / so.dataset / f"seed{so.seed}"
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p.with_suffix(".npz"), **so.arrays)
    p.with_suffix(".json").write_text(json.dumps(meta))


def test_the_report_reads_a_sweep_only_where_one_exists_and_counts_only_verdicts_that_change(tmp_path):
    cfg = _config(seeds=[0, 1])
    by = {"synthetic_paysim": [_outcome(s, helps={"Q"}, nudge={"E"}) for s in (0, 1)]}
    out = {"datasets": {"synthetic_paysim": {"attack_inert": False}}, "stamp": {"code_hash": "c0"}}
    run = tmp_path / "toy"
    assert report._review_sweep(run, by, cfg, out) == {}  # no sweep folder: nothing added, nothing written
    lines = []
    report._review_sweep_md({"datasets": {}}, lines.append)
    report._review_sweep_note({}, lines.append)
    assert lines == []
    sdir = tmp_path / "toy-sweep"
    wide = _config(seeds=[0, 1], budget=0.02, process={"enabled": False})
    for s in (0, 1):  # more capacity: abstention now helps, ensemble disagreement now defers nothing
        _save(sdir / "budget-0.02", _outcome(s, helps={"Q", "B"}), {**wide, "name": "toy-sweep-budget-0.02"})
        _save(sdir / "budget-0.02-copy", _outcome(s, helps={"Q"}), {**wide, "name": "toy-sweep-budget-0.02"})
        _save(sdir / "two-keys", _outcome(s, helps={"Q"}), _config(seeds=[0, 1], budget=0.02, cost={"fraud": 5.0}))
        _save(sdir / "cost-only", _outcome(s, helps={"Q"}), _config(seeds=[0, 1], cost={"fraud": 5.0}))
        _save(sdir / "old-code", _outcome(s, helps={"Q"}), _config(seeds=[0, 1], budget=0.005), code="c1")
    _save(sdir / "fraud_stop-0.2", _outcome(0, helps={"Q"}), _config(seeds=[0, 1], stepup={"fraud_stop": 0.2}))
    (sdir / "started").mkdir()  # a variant that saved nothing yet, and one caught writing a file
    _save(sdir / "half-written", _outcome(0, helps={"Q"}), _config(seeds=[0, 1], budget=0.005))
    (sdir / "half-written" / "synthetic_paysim" / "seed0.json").write_text('{"dataset": "synth')
    sw = report._review_sweep(run, by, cfg, out)["sweep"]
    assert list(sw["variants"]) == ["fraud_stop-0.2", "budget-0.02"]  # in the order of the assumptions
    assert set(sw["excluded"]) == {"two-keys", "cost-only", "old-code", "started", "half-written", "budget-0.02-copy"}
    assert sw["excluded"]["budget-0.02-copy"] == "the same setting as `budget-0.02`"  # one column per setting
    assert sw["excluded"]["cost-only"].endswith("in cost.fraud, not in exactly one review assumption")
    assert "cost.fraud" in sw["excluded"]["two-keys"] and sw["excluded"]["started"] == "no saved screening seeds yet"
    assert sw["excluded"]["half-written"] == "unreadable (JSONDecodeError)"
    assert sw["variants"]["fraud_stop-0.2"]["incomplete"] == {"synthetic_paysim": "1 of its 2 screening seeds saved"}
    v = sw["variants"]["budget-0.02"]
    assert (v["parameter"], v["value"], v["configured"]) == ("budget", 0.02, 0.01)
    base, var = sw["base"]["synthetic_paysim"]["threats"], v["datasets"]["synthetic_paysim"]["threats"]
    for th in report.SWEEP_THREATS:
        assert [base[th][f]["verdict"] for f in "BQEO"] == ["identical", "helps", "no measurable effect", "identical"]
        assert [var[th][f]["verdict"] for f in "BQEO"] == ["helps", "helps", "identical", "identical"]
    ch = sw["changes"]
    assert ch["budget"]["compared"] == 10 and ch["stepup.fraud_stop"]["compared"] == 0
    assert [(x["defense"], x["threat"]) for x in ch["budget"]["changed"]] == [("B", "none"), ("B", "realistic")]
    out["datasets"]["synthetic_paysim"]["attack_inert"] = True  # attack columns of an inert dataset are not counted
    assert report._sweep_changes(sw, out)["budget"]["compared"] == 5
    out["datasets"]["synthetic_paysim"]["attack_inert"] = False
    a = json.loads(json.dumps({"datasets": out["datasets"], **report._review_sweep(run, by, cfg, out)},
                              default=report._np))  # rendered from the stored analysis, as the reports are
    lines = []
    report._review_sweep_md(a, lines.append)
    text = "\n".join(lines)
    assert "## Sensitivity to the review assumptions" in text and "| capacity 2% |" in text
    assert "the review capacity (2%; configured 1%) changes 2 of the 10 verdicts compared: abstention on " \
           "synthetic_paysim, no attack (1% (configured) =, 2% ✓)" in text
    assert "the step-up challenge's stop rate (20%; configured 50%): no dataset has results for it yet" in text
    assert "`old-code` (produced by code c1, this run by c0)" in text
    assert "every variant reproduces it on every dataset and threat compared" in text
    for r in a["sweep"]["variants"]["budget-0.02"]["datasets"]["synthetic_paysim"]["threats"]["realistic"].values():
        r["baseline_cost"] += 0.01  # a rerun whose baseline differs from the run's is named
    lines = []
    report._review_sweep_md(a, lines.append)
    assert "not reproduced by `budget-0.02` on synthetic_paysim, realistic adaptive, so" in "\n".join(lines)
    lines = []
    report._review_sweep_note(a, lines.append)
    assert lines and "2 variants" in lines[0]


def test_a_verdict_changes_only_between_an_effect_and_none_and_holm_only_changes_are_told_apart():
    def rows(**spec):  # defense -> (difference, verdict); the same rows under both sweep threats
        return {"threats": {th: {f: {"diff": {"point": d, "ci95": [d - 1, d + 1], "p": 0.01}, "seed_diff": [d, d],
                                     "verdict": v} for f, (d, v) in spec.items()} for th in report.SWEEP_THREATS}}

    none, helps, incons = "no measurable effect", "helps", "inconsistent across seeds"
    sw = {"threats": list(report.SWEEP_THREATS), "defenses": ["B", "Q", "E"],
          "base": {"d": rows(B=(-2.0, helps), Q=(0.1, none), E=(0.0, "identical"))}, "variants": {
              "budget-0.005": {"parameter": "budget", "value": 0.005, "configured": 0.01,
                               "datasets": {"d": rows(B=(-3.0, helps), Q=(0.1, none), E=(-1.0, helps))}},
              "budget-0.02": {"parameter": "budget", "value": 0.02, "configured": 0.01,
                              "datasets": {"d": rows(B=(-2.0, none), Q=(0.3, incons), E=(0.0, "identical"))}},
              "fraud_stop-0.2": {"parameter": "stepup.fraud_stop", "value": 0.2, "configured": 0.5,
                                 "datasets": {"d": rows(B=(-2.0, none), Q=(0.1, none), E=(0.0, "identical"))}}}}
    out = {"datasets": {"d": {"attack_inert": False}}}
    ch = report._sweep_changes(sw, out)
    assert ch["budget"]["compared"] == 6 and ch["budget"]["values"] == [0.005, 0.02]
    got = {(x["defense"], x["threat"]): x for x in ch["budget"]["changed"]}
    assert set(got) == {(f, th) for f in "BE" for th in report.SWEEP_THREATS}  # · ~ · is no change
    assert got[("B", "none")]["verdicts"] == [(0.005, helps), (0.01, helps), (0.02, none)]
    assert not any(x["holm_only"] for x in got.values())
    stop = ch["stepup.fraud_stop"]["changed"]  # the same difference at both values: only the correction moved it
    assert [(x["defense"], x["holm_only"]) for x in stop] == [("B", True), ("B", True)]
    out["datasets"]["d"]["attack_inert"] = True
    assert report._sweep_changes(sw, out)["budget"]["compared"] == 3


def test_restricting_a_seed_to_some_cells_changes_none_of_their_numbers():
    so = _outcome(3, helps={"Q", "B"}, nudge={"E"})
    keep = ["-", "Q", "E"]
    cfg = _config()
    full, part = stats.pooled([so], cfg, 50, "none"), stats.pooled([report._sweep_cells(so, keep)], cfg, 50, "none")
    for m in stats.METRICS:
        idx = [full[0].index(c) for c in [*keep, stats.ALLOW_ALL]]
        assert np.allclose(full[1][m][:, idx], part[1][m], rtol=1e-12, atol=1e-12)


def test_the_status_listing_survives_a_seed_being_written(tmp_path):
    lines = sweep.describe(SMOKE, results_dir=tmp_path)
    assert len(lines) == 1 + len(sweep.VARIANTS) and all("synthetic_paysim 0/1" in x for x in lines[1:])
    seed = tmp_path / "defense-smoke-sweep" / "budget-0.02" / "synthetic_paysim" / "seed0.json"
    seed.parent.mkdir(parents=True)
    seed.write_text('{"dataset": "synth')  # caught while a running sweep writes it: not saved, no error
    assert sweep.describe(SMOKE, results_dir=tmp_path) == lines


def test_the_cli_lists_the_variants(capsys):
    from fraud_detection.defenses import cli

    cli.main(["sweep", "list"])
    shown = capsys.readouterr().out
    assert all(name in shown for name in sweep.VARIANTS)


def test_a_variant_runs_end_to_end_and_resumes(tmp_path):
    """The smallest real run: one variant, one dataset, one seed of a cut-down smoke configuration."""
    cfg = tmp_path / "tiny.toml"
    raw = tomllib.loads(SMOKE.read_text())
    raw["datasets"] = {"synthetic_paysim": {"params": {"rows": 20000, "fraud_rate": 0.02}, "fresh_per_seed": True}}
    raw["model"], raw["ensemble"] = {"max_iter": 30}, {"members": 2, "max_iter": 20}
    cfg.write_text(sweep.to_toml(raw))
    logs = []
    out = sweep.run(cfg, variants=["budget-0.02"], results_dir=tmp_path, log=logs.append)
    meta = json.loads((out / "budget-0.02" / "synthetic_paysim" / "seed0.json").read_text())
    assert not meta.get("skipped") and meta["phase"] == "screen" and "process" not in meta
    assert meta["cells"] == [system.code(c) for c in sweep.CELLS] and meta["effective_config"]["budget"] == 0.02
    assert (out / "frozen" / "budget-0.02" / "synthetic_paysim-seed0.json").exists()
    assert any(x.strip().startswith("budget-0.02") and x.endswith("synthetic_paysim 1/1")
               for x in sweep.describe(cfg, results_dir=tmp_path))
    logs.clear()
    sweep.run(cfg, variants=["budget-0.02"], results_dir=tmp_path, log=logs.append)
    assert any("reusing saved results" in str(x) for x in logs)
