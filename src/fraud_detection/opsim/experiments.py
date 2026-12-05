"""Experiment designs and the parallel runner.

An experiment file (TOML, see `opsim/configs/`) has:

- `[run]`: name, worker count, policies (default: all ten);
- `[base]`: overrides applied to every simulation (e.g. traffic scale and horizon);
- `[scenarios.<name>]`: the scenario library, each a set of overrides on top of `[base]`;
- `[validation]`: the replica check (static threshold on synth-shaped traffic vs the model's test-split numbers);
  built from the defaults plus its own overrides, never from `[base]` (which may add drift);
- `[comparison]`: scenarios x seeds, every policy;
- `[sensitivity]`: one factor at a time around a centre scenario, each level x seeds (the centre itself runs once,
  as variant `center`, and stands for every factor's centre level);
- `[factorial]`: a full factorial over a few factors around a centre scenario, each cell x seeds.

The unit of work is one (variant, seed): it builds the legitimate stream once and runs every policy on it, so all
policies in a unit see the same customers and the same fraud draws (common random numbers) and the comparison
between them is paired. Units run in a process pool with one BLAS/OpenMP thread each. Results go to
`opsim/results/<name>/results.sqlite` as they finish (a rerun skips units already stored, so an interrupted run
resumes), with progress lines in `progress.log`.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import sqlite3
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import config as repo_config
from fraud_detection.opsim.config import deep_merge, get_dotted, load_toml, make_config, set_dotted, to_dict
from fraud_detection.opsim.policies import POLICIES

OPSIM_DIR = repo_config.ROOT / "opsim"
RESULTS_DIR = OPSIM_DIR / "results"
SCALAR_TYPES = (int, float, np.integer, np.floating, str, bool, type(None))
REPORTING_MODULES = {"report.py", "cli.py", "analysis.py"}


@dataclass
class Unit:
    experiment: str
    variant: str  # scenario name, or "<scenario>|<factor>=<level>" / factorial cell id
    scenario: str
    seed: int
    overrides: dict  # layered on top of base + scenario
    factors: dict  # factor -> level, for sensitivity / factorial units
    policies: list[str]

    @property
    def key(self) -> str:
        return f"{self.experiment}|{self.variant}|{self.seed}"


def code_hash() -> str:
    h = hashlib.sha256()
    for p in sorted((repo_config.ROOT / "src" / "fraud_detection" / "opsim").glob("*.py")):
        if p.name not in REPORTING_MODULES:  # only code that changes simulated outcomes
            h.update(p.read_bytes())
    return h.hexdigest()[:12]


def load_experiment(path: str | Path) -> dict:
    exp = load_toml(path)
    unknown = set(exp) - {"run", "base", "scenarios", "validation", "comparison", "sensitivity", "factorial"}
    if unknown:
        raise ValueError(f"{path}: unknown top-level table(s) {sorted(unknown)}")
    exp.setdefault("run", {})
    exp.setdefault("base", {})
    exp.setdefault("scenarios", {})
    exp["_path"] = str(path)
    for ov in exp["scenarios"].values():  # fail fast on a bad scenario
        make_config(exp["base"], ov)
    return exp


def scenario_overrides(exp: dict, name: str) -> dict:
    if name not in exp["scenarios"]:
        raise ValueError(f"unknown scenario {name!r}; defined: {sorted(exp['scenarios'])}")
    return exp["scenarios"][name]


def fmt_level(v) -> str:
    return json.dumps(v, sort_keys=True) if isinstance(v, dict | list) else str(v)


def units(exp: dict, only: set[str] | None = None) -> list[Unit]:
    pols = exp["run"].get("policies", list(POLICIES))
    out: list[Unit] = []
    if "comparison" in exp and (not only or "comparison" in only):
        c = exp["comparison"]
        for sc in c["scenarios"]:
            for seed in c["seeds"]:
                out.append(Unit("comparison", sc, sc, seed, {}, {}, pols))
    if "sensitivity" in exp and (not only or "sensitivity" in only):
        s = exp["sensitivity"]
        center = s["center"]
        for seed in s["seeds"]:  # the centre once; a level equal to the centre value reuses it
            out.append(Unit("sensitivity", "center", center, seed, {}, {}, pols))
        for factor, levels in s["factors"].items():
            c_val = center_value(exp, factor)
            for level in levels:
                if level == c_val:
                    continue
                for seed in s["seeds"]:
                    out.append(Unit("sensitivity", f"{factor}={fmt_level(level)}", center, seed,
                                    set_dotted({}, factor, level), {factor: level}, pols))
    if "factorial" in exp and (not only or "factorial" in only):
        f = exp["factorial"]
        names = list(f["factors"])
        for combo in itertools.product(*(f["factors"][n] for n in names)):
            ov: dict = {}
            for n, v in zip(names, combo, strict=True):
                ov = deep_merge(ov, set_dotted({}, n, v))
            cell = ";".join(f"{n}={fmt_level(v)}" for n, v in zip(names, combo, strict=True))
            for seed in f["seeds"]:
                out.append(Unit("factorial", cell, f["center"], seed, ov, dict(zip(names, combo, strict=True)), pols))
    if "validation" in exp and (not only or "validation" in only):
        v = exp["validation"]
        for seed in v.get("seeds", [0]):
            out.append(Unit("validation", "replica", "replica", seed, v.get("overrides", {}), {},
                            v.get("policies", ["static_threshold"])))
    return out


def center_value(exp: dict, factor: str):
    """The sensitivity centre's value of a dotted factor (e.g. `review.capacity_share`)."""
    return get_dotted(to_dict(make_config(exp["base"], scenario_overrides(exp, exp["sensitivity"]["center"]))),
                      factor)


def unit_config(exp: dict, u: Unit):
    if u.experiment == "validation":  # the replica starts from the defaults, not from [base]
        return make_config(u.overrides)
    return make_config(exp["base"], scenario_overrides(exp, u.scenario), u.overrides)


# --------------------------------------------------------------------------- worker side
_REF = {}


def _init_worker():
    import warnings

    warnings.filterwarnings("ignore")


def _reference(primary: str):
    from fraud_detection.opsim.models import Reference

    if primary not in _REF:
        _REF[primary] = Reference.load(primary)
    return _REF[primary]


def run_unit(exp: dict, u: Unit) -> dict:
    from fraud_detection.opsim import engine

    t0 = time.time()
    cfg = unit_config(exp, u)
    ref = _reference(exp["run"].get("primary_model", "best"))
    shared = engine.prepare(cfg, ref, u.seed, u.policies)
    rows, daily = [], []
    for p in u.policies:
        r = engine.simulate(shared, ref, p)
        rows.append(r.summary)
        daily.append(r.daily.assign(policy=p))
    return {"unit": u, "summaries": rows, "daily": pd.concat(daily, ignore_index=True),
            "seconds": time.time() - t0, "prepare_seconds": shared.prepare_seconds, "config": to_dict(cfg)}


def _safe_run(exp, u):
    try:
        return run_unit(exp, u)
    except Exception:  # noqa: BLE001 - reported to the parent with the traceback
        return {"unit": u, "error": traceback.format_exc()}


# --------------------------------------------------------------------------- storage
SCHEMA = """
create table if not exists units (key text primary key, experiment text, variant text, scenario text, seed int,
    factors text, seconds real, prepare_seconds real, config text, code_hash text, finished real);
create table if not exists runs (key text, experiment text, variant text, scenario text, seed int, policy text,
    factors text, scalars text, nested text);
create table if not exists daily (key text, experiment text, variant text, scenario text, seed int, policy text,
    data blob);
create table if not exists meta (k text primary key, v text);
"""


def connect(run_dir: Path) -> sqlite3.Connection:
    run_dir.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(run_dir / "results.sqlite")
    con.executescript(SCHEMA)
    return con


def store(con: sqlite3.Connection, res: dict, chash: str) -> None:
    u: Unit = res["unit"]
    factors = json.dumps(u.factors, default=str)
    with con:
        con.execute("delete from runs where key = ?", (u.key,))
        con.execute("delete from daily where key = ?", (u.key,))
        for s in res["summaries"]:
            scalars = {k: v for k, v in s.items() if isinstance(v, SCALAR_TYPES)}
            nested = {k: v for k, v in s.items() if not isinstance(v, SCALAR_TYPES)}
            con.execute("insert into runs values (?,?,?,?,?,?,?,?,?)",
                        (u.key, u.experiment, u.variant, u.scenario, u.seed, s["policy"], factors,
                         json.dumps(scalars, default=float), json.dumps(nested, default=_jsonable)))
        for p, g in res["daily"].groupby("policy"):
            con.execute("insert into daily values (?,?,?,?,?,?,?)",
                        (u.key, u.experiment, u.variant, u.scenario, u.seed, p,
                         zlib.compress(g.drop(columns=["policy"]).to_json(orient="split").encode(), 6)))
        con.execute("insert or replace into units values (?,?,?,?,?,?,?,?,?,?,?)",
                    (u.key, u.experiment, u.variant, u.scenario, u.seed, factors, res["seconds"],
                     res["prepare_seconds"], json.dumps(res["config"], default=str), chash, time.time()))


def _jsonable(o):
    if isinstance(o, np.integer | np.floating | np.bool_):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def done_keys(con: sqlite3.Connection) -> set[str]:
    return {r[0] for r in con.execute("select key from units")}


def run(path: str | Path, only: set[str] | None = None, workers: int | None = None, log=print) -> Path:
    exp = load_experiment(path)
    name = exp["run"].get("name", Path(path).stem)
    run_dir = RESULTS_DIR / name
    con = connect(run_dir)
    chash = code_hash()
    with con:
        con.execute("insert or replace into meta values ('config_path', ?)", (str(path),))
        con.execute("insert or replace into meta values ('config', ?)", (Path(path).read_text(),))
    todo = [u for u in units(exp, only) if u.key not in done_keys(con)]
    n_workers = workers or exp["run"].get("workers", 2)
    logf = open(run_dir / "progress.log", "a")

    def say(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        log(line)
        logf.write(line + "\n"); logf.flush()

    say(f"{name}: {len(todo)} units to run ({len(units(exp, only)) - len(todo)} already stored), "
        f"{n_workers} workers, code {chash}")
    if not todo:
        return run_dir
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    t0, n_done, failures, restarts = time.time(), 0, 0, 0
    # costlier units first: more days and larger traffic scale
    todo.sort(key=lambda u: -_cost_hint(exp, u))
    while todo:
        try:
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
                futs = {pool.submit(_safe_run, exp, u): u for u in todo}
                for fut in as_completed(futs):
                    res = fut.result()
                    u = res["unit"]
                    n_done += 1
                    if "error" in res:
                        failures += 1
                        say(f"FAILED {u.key}\n{res['error']}")
                        continue
                    store(con, res, chash)
                    el = time.time() - t0
                    left = len(todo) - n_done
                    eta = el / n_done * left
                    best = min(res["summaries"], key=lambda s: s["cost_total"])
                    say(f"[{n_done}/{len(todo)}] {u.key} in {res['seconds']:.0f}s (prepare "
                        f"{res['prepare_seconds']:.0f}s); cheapest {best['policy']} {best['cost_total']:.0f}; "
                        f"elapsed {el / 60:.1f} min, eta {eta / 60:.1f} min")
            todo = []
        except BrokenProcessPool:  # a worker was killed (e.g. by the OS under memory pressure): resume
            restarts += 1
            if restarts > 20:
                raise
            stored = done_keys(con)
            todo = [u for u in todo if u.key not in stored]
            n_done, t0 = 0, time.time()
            say(f"a worker died; restarting the pool ({restarts}) with {len(todo)} units left")
            time.sleep(30)
    say(f"done: {n_done - failures} stored, {failures} failed, {(time.time() - t0) / 60:.1f} min")
    logf.close()
    return run_dir


def _cost_hint(exp: dict, u: Unit) -> float:
    try:
        cfg = unit_config(exp, u)
    except Exception:  # noqa: BLE001
        return 0.0
    return cfg.days * cfg.traffic.scale * len(u.policies)


# --------------------------------------------------------------------------- loading results
def load_runs(run_dir: Path, experiment: str | None = None) -> pd.DataFrame:
    con = sqlite3.connect(run_dir / "results.sqlite")
    q = "select experiment, variant, scenario, seed, policy, factors, scalars, nested from runs"
    where = (" where experiment = ?", (experiment,)) if experiment else ("", ())
    rows = con.execute(q + where[0], where[1]).fetchall()
    recs = []
    for exp_, var, sc, seed, p, factors, scalars, nested in rows:
        r = {"experiment": exp_, "variant": var, "scenario": sc, "seed": seed, "policy": p}
        r.update(json.loads(scalars))
        r["factors"] = json.loads(factors)
        r["nested"] = json.loads(nested)
        recs.append(r)
    return pd.DataFrame(recs)


def load_daily(run_dir: Path, experiment: str, variant: str | None = None) -> pd.DataFrame:
    con = sqlite3.connect(run_dir / "results.sqlite")
    q = "select variant, seed, policy, data from daily where experiment = ?"
    args: tuple = (experiment,)
    if variant is not None:
        q += " and variant = ?"
        args += (variant,)
    parts = []
    for var, seed, p, data in con.execute(q, args):
        from io import StringIO

        text = zlib.decompress(data).decode() if isinstance(data, bytes) else data
        parts.append(pd.read_json(StringIO(text), orient="split").assign(variant=var, seed=seed, policy=p))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
