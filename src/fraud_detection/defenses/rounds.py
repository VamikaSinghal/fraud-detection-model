"""Adversarial training in several rounds: `fraud-defense rounds defenses/configs/defense.toml`.

Adversarial training in the main study is one round: the defender's red team attacks the plain model, the model is
refitted once with the evasions found, and its threshold is re-tuned. This experiment tests the assumption that one
round is enough, against an attacker that re-adapts to every retrained model. Per dataset and seed, with the context
prepared like a screening seed of the main run (same data, split, featurizer and surfaces; no process layer):

- round 0 is the defender's plain model (robust features off) with its cost-tuned threshold: the main study's baseline;
- in round k = 1..K the defender's red team (`runner.red_team`: per training fraud, the best realistic plan within
  the realistic budget against the round k-1 model, white-box, on the training frauds `runner.fit_system` samples)
  finds evasions; the model is refitted with the union of every round's evasions so far (`system.fit_models`; an
  evasion found again is not added twice) and its threshold re-tuned on validation (`system.cost_threshold`), as
  `fit_system` does for its one round. Round 1 is the main study's adversarial training. The ensemble members are not
  fitted: the plain model's decision does not use them, and the base model does not depend on them.

Every round is evaluated on the test window, decided like the baseline system (block at the threshold, nothing
deferred) and costed as `stats.replicates` costs systems (its point estimate: every legitimate test row, and the main
study's attacked test frauds scaled to the full fraud count): clean cost per 1,000 transactions, recall (share of the
test window's frauds blocked), and the value an attacker moves when it re-adapts to that round's model: per attacked
test fraud, the best realistic plan within the realistic effort budget against the true model (white-box within the
realistic budget, the red team's search) on the attacker's own surface, as in the main study's attack grid. Also
recorded: how many training frauds the red team still turns into evasions against each round's model (the last
round's included, which no refit uses).

Results go to defenses/results/<name>-rounds/<dataset>/seed<k>.json, stamped with the configuration and experiment
code hashes (as the main run's seeds are) and this module's hash; a seed saved with the same stamps and at least the
requested rounds is reused, so an interrupted run resumes. Test-set hashes are recorded in
defenses/frozen/<name>-rounds/, never in the main run's file. Datasets the main run's report marks attack-inert are
skipped unless named with --only.
"""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fraud_detection.benchmark import loaders
from fraud_detection.defenses import attacks, runner, system

ROUNDS_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]  # this module is not in runner.CODE_FILES


def _current(meta: dict, cfg: dict) -> bool:
    return runner.current(meta, cfg) and meta.get("rounds_hash") == ROUNDS_HASH


def _save(path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(meta, indent=1, default=runner._json_default))
    os.replace(tmp, path)  # a stopped run never leaves half a file


def _evaluate(model: system.Models, thr: float, ev: dict, cfg: dict) -> dict:
    """One round's model at its threshold on the test window (see the module docstring)."""
    grid, cols = ev["grid"], model.cols
    c_fn, c_fp = cfg["cost"]["fraud"], cfg["cost"]["false_block"]
    blocked = int((model.base.predict_proba(ev["X_legit"][cols])[:, 1] >= thr).sum())
    recall = float((model.base.predict_proba(ev["X_fraud"][cols])[:, 1] >= thr).mean())
    pg = model.base.predict_proba(ev["Xg"][cols])[:, 1]
    out = attacks.outcomes(grid, pg >= thr, np.zeros(len(pg), bool), 0.0)
    best = np.argmax(np.where(ev["ok"][:, None], attacks.utility(grid, out["stolen"]), -np.inf), axis=0)
    f = np.arange(grid.n)
    clean, take = out["stolen"][0], out["stolen"][best, f]  # plan 0 is the identity plan: the clean frauds
    n = ev["n_legit"] + ev["n_fraud"]
    scale = ev["n_fraud"] / max(grid.n, 1)

    def per_1000(stolen):
        return (c_fp * blocked + c_fn * scale * float(stolen.sum())) / n * 1000.0

    ident, levers = grid.plans[0], {}
    for p in best:
        for k, v in grid.plans[int(p)].items():
            if v != ident[k]:
                levers[f"{k}={v}"] = levers.get(f"{k}={v}", 0) + 1
    return {"cost_per_1000": per_1000(clean), "legit_blocked_per_1000": blocked / n * 1000.0, "recall": recall,
            "value_moved_clean": float(clean.mean()), "value_moved": float(take.mean()),
            "cost_per_1000_attacked": per_1000(take), "frauds_stopped": float(out["catch"][best, f].mean()),
            "levers": {k: v / grid.n for k, v in sorted(levers.items(), key=lambda kv: -kv[1])}}


def experiment(ctx: runner.Context, n_rounds: int, log=print) -> dict:
    """Rounds 0..n_rounds of one prepared dataset and seed: a list of per-round records and the setup."""
    cfg, y = ctx.cfg, ctx.y
    t_start = time.perf_counter()
    fit_cfg = {**cfg, "ensemble": {**cfg["ensemble"], "members": 0}}
    tr, va, cols = ctx.idx["def"]["train"], ctx.idx["def"]["val"], ctx.cols[0]
    X_tr, y_tr, X_va, y_va = ctx.X.iloc[tr], y[tr], ctx.X.iloc[va], y[va]
    rng = np.random.default_rng(ctx.seed + 5)  # fit_system's draw of the red team's training frauds
    train_frauds = tr[y[tr] == 1]
    red = np.sort(rng.choice(train_frauds, min(len(train_frauds), cfg["attacker"]["redteam_frauds"]), replace=False))
    test = ctx.idx["test"]
    test_l, test_f = test[y[test] == 0], test[y[test] == 1]
    rng = np.random.default_rng(ctx.seed + 101)  # evaluate_seed's draw of the attacked test frauds
    att = np.sort(rng.choice(test_f, min(len(test_f), cfg["attacker"]["max_frauds"]), replace=False))
    grid = attacks.build_grid(ctx.surfaces["atk"], ctx.rows(att), realistic_only=True)
    ev = {"grid": grid, "Xg": ctx.feat.transform_full(grid.rows), "X_legit": ctx.X.iloc[test_l],
          "X_fraud": ctx.X.iloc[test_f], "n_legit": len(test_l), "n_fraud": len(test_f),
          "ok": grid.realistic & (grid.effort <= cfg["budgets"]["realistic"] + 1e-9)}
    c = cfg["cost"]
    adv, rounds = None, []
    for k in range(n_rounds + 1):
        t0 = time.perf_counter()
        model = system.fit_models(X_tr, y_tr, cols, fit_cfg, ctx.seed, None, adv)
        thr = system.cost_threshold(y_va, model.base.predict_proba(X_va[cols])[:, 1], c["fraud"], c["false_block"])
        t1 = time.perf_counter()
        rec = _evaluate(model, thr, ev, cfg)
        t2 = time.perf_counter()
        X_red, rinfo = runner.red_team(ctx, "def", model, thr, red)
        t3 = time.perf_counter()
        new = X_red if adv is None else X_red[~X_red.index.isin(adv.index)]  # grid positions: the same evasion
        rounds.append({"round": k, "examples": 0 if adv is None else len(adv), "n_iter": int(model.base.n_iter_),
                       "threshold": float(thr) if np.isfinite(thr) else None, **rec, "redteam": rinfo,
                       "new_examples": len(new), "seconds": {"fit": t1 - t0, "evaluate": t2 - t1, "redteam": t3 - t2}})
        log(f"  {ctx.key} seed {ctx.seed} round {k}: {rounds[-1]['examples']} adversarial examples, clean cost "
            f"{rec['cost_per_1000']:.2f} per 1,000, recall {rec['recall']:.1%}, white-box realistic take "
            f"{rec['value_moved']:.1%}, red team {rinfo['evasions']}/{rinfo['frauds']} evasions "
            f"({time.perf_counter() - t_start:.0f}s)")
        adv = new if adv is None else pd.concat([adv, new])
    return {"redteam_frauds": len(red), "n_legit": len(test_l), "n_fraud_total": len(test_f), "n_fraud_sub": grid.n,
            "grid": {"plans": len(grid.plans), "within_budget": int(ev["ok"].sum()), "rows": len(grid.rows)},
            "rounds": n_rounds, "per_round": rounds, "seconds": time.perf_counter() - t_start}


def run_seed(key: str, cfg: dict, seed: int, n_rounds: int, out_dir: Path, frozen_dir: Path, force: bool = False,
             log=print) -> dict:
    path = out_dir / key / f"seed{seed}.json"
    if path.exists() and not force:
        old = json.loads(path.read_text())
        reusable_skip = old.get("skipped") and not str(old["skipped"]).startswith("unavailable")
        if _current(old, cfg) and (reusable_skip or (not old.get("skipped") and old.get("rounds", -1) >= n_rounds)):
            log(f"  {key} seed {seed}: reusing saved rounds")
            return old
    stamp = {**runner._stamp(cfg), "rounds_hash": ROUNDS_HASH}
    t0 = time.perf_counter()
    try:
        ctx = runner.prepare(key, cfg["datasets"][key], cfg, seed, "screen", frozen_path=frozen_dir / f"{key}.json")
    except loaders.DatasetUnavailable as e:
        meta = {"dataset": key, "seed": seed, "skipped": f"unavailable: {e}", **stamp}
        log(f"  {key} seed {seed}: skipped ({meta['skipped']})")
        _save(path, meta)
        return meta
    if isinstance(ctx, dict):
        log(f"  {key} seed {seed}: skipped ({ctx['skipped']})")
        _save(path, {**ctx, **stamp})
        return ctx
    log(f"  {key} seed {seed}: data prepared ({time.perf_counter() - t0:.0f}s)")
    meta = {**{k: v for k, v in ctx.meta.items() if k != "columns"}, "experiment": "rounds",
            "prepare_seconds": time.perf_counter() - t0, **experiment(ctx, n_rounds, log), **stamp}
    _save(path, meta)
    return meta


def attack_inert(run_dir: Path, cfg: dict) -> dict[str, bool]:
    """Which datasets the main run's report marks attack-inert: from its analysis.json when that was made under this
    configuration, else by the report's rule (the baseline's white-box value moved minus its clean value moved, mean
    over the run's saved seeds of this configuration, below report.INERT_GAP). Datasets with neither are left out."""
    p = run_dir / "analysis.json"
    if p.exists():
        a = json.loads(p.read_text())
        if a.get("stamp", {}).get("config_hash") == cfg["_hash"]:
            return {ds: bool(r.get("attack_inert")) for ds, r in a.get("datasets", {}).items()}
    from fraud_detection.defenses.report import INERT_GAP

    out = {}
    for ds in cfg["datasets"]:
        gaps = []
        for mp in sorted((run_dir / ds).glob("seed*.json")):
            meta = json.loads(mp.read_text())
            if meta.get("skipped") or meta.get("config_hash") != cfg["_hash"] or not mp.with_suffix(".npz").exists():
                continue
            with np.load(mp.with_suffix(".npz"), allow_pickle=False) as z:
                i = list(z["cells"]).index("-")
                gaps.append(float(z["whitebox.stolen"][i].mean()) - float(z["none.stolen"][i].mean()))
        if gaps:
            out[ds] = float(np.mean(gaps)) < INERT_GAP
    return out


def run(config_path, only: list[str] | None = None, seeds: list[int] | None = None, n_rounds: int = 3,
        force: bool = False, results_dir: Path | None = None, frozen_dir: Path | None = None, log=print) -> Path:
    """Every configured dataset (attack-inert ones only when `only` names them) and seed (screening and
    confirmation: there is no selection step here), each for rounds 0..n_rounds."""
    if n_rounds < 1:
        raise ValueError("--rounds must be at least 1 (round 1 is the main study's adversarial training)")
    cfg = runner.load_config(config_path)
    if runner.code_hash() != cfg["_code_hash"]:
        raise RuntimeError("source files changed since this process imported them; start a new process")
    results = Path(results_dir or runner.RESULTS_DIR)
    out_dir = results / f"{cfg['name']}-rounds"
    frozen = Path(frozen_dir or runner.FROZEN_DIR) / f"{cfg['name']}-rounds"
    unknown = set(only or ()) - set(cfg["datasets"])
    if unknown:
        raise ValueError(f"datasets {sorted(unknown)} are not configured ({', '.join(cfg['datasets'])})")
    every = cfg["seeds"] + cfg["confirm_seeds"]
    if set(seeds or ()) - set(every):
        raise ValueError(f"seeds {sorted(set(seeds) - set(every))} are not configured screening or confirmation seeds")
    keys = [k for k in cfg["datasets"] if not only or k in only]
    if not only:
        inert = attack_inert(results / cfg["name"], cfg)
        for k in keys:
            if inert.get(k):
                log(f"  {k}: attack-inert in the main run's report, skipped (name it with --only to run it)")
            elif k not in inert:
                log(f"  {k}: no report or saved seed of the main run tells whether it is attack-inert; running it")
        keys = [k for k in keys if not inert.get(k)]
    pick = [s for s in every if seeds is None or s in seeds]
    log(f"adversarial training in {n_rounds} rounds, run {cfg['name']}: datasets {keys}, seeds {pick}, "
        f"results in {out_dir}")
    with threadpool_limits(int(cfg["threads"])):
        for key in keys:
            for seed in pick:
                run_seed(key, cfg, seed, n_rounds, out_dir, frozen, force, log)
    return out_dir
