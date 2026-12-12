"""Sweep of the review assumptions the main run fixes: `fraud-defense sweep defenses/configs/defense.toml`.

The main run holds three assumptions fixed: the share of deferred frauds human analysts stop (`review.fraud_catch`),
the share the automated step-up challenge stops (`stepup.fraud_stop`) and the review capacity (`budget`). Each variant
changes one of them and keeps every other key. A variant is a run configuration of its own: the run's TOML with that
one change, the process layer off and the name `<name>-sweep-<variant>`, written to `<variant>/config.toml` and
validated and hashed by `runner.load_config`. On every configured dataset and screening seed, `runner.run_seed` runs
the baseline and the deployable single of every deferral defense (abstention, conformal prediction, ensemble
disagreement, OOD detection, and human review as abstention re-tuned for analysts), so every defense's deferral
shares, cut-offs and conformal level are tuned for the variant's value (the block threshold depends on none of the
three). Outcomes go to `defenses/results/<name>-sweep/<variant>/`, where `fraud-defense report <name>` finds them
(`report.analyse` adds a `sweep` block when that folder exists).

`runner.run_seed` saves every dataset and seed on its own and reuses one saved by the same code and configuration,
so an interrupted sweep resumes and datasets, seeds and variants can run in separate processes. Every variant,
dataset and seed freezes its test rows in a file of its own (`<name>-sweep/frozen/`), so no two processes write the
same file. The swept values do not enter model fitting, but every variant refits the models (the runner has no cache).
"""

import copy
import json
import os
import re
import tempfile
import time
import tomllib
from pathlib import Path

from threadpoolctl import threadpool_limits

from fraud_detection.defenses import design, runner, system

# one-at-a-time variants around the configured values: name -> (dotted configuration key, value)
VARIANTS = {
    "fraud_catch-0.5": ("review.fraud_catch", 0.5), "fraud_catch-0.7": ("review.fraud_catch", 0.7),
    "fraud_stop-0.2": ("stepup.fraud_stop", 0.2), "fraud_stop-0.8": ("stepup.fraud_stop", 0.8),
    "budget-0.005": ("budget", 0.005), "budget-0.02": ("budget", 0.02),
}
DEFENSES = (*system.DEFERRAL, "H")  # the deferral sources, and human review to resolve them
CELLS = [frozenset(), *(design.single(f) for f in DEFENSES)]  # the baseline and each defense's deployable single
_BARE = re.compile(r"[A-Za-z0-9_-]+")


def _key(k: str) -> str:
    return k if _BARE.fullmatch(k) else json.dumps(k)


def _value(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int | float):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, list):
        return "[" + ", ".join(map(_value, v)) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_key(k)} = {_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(f"cannot write a {type(v).__name__} as TOML")


def to_toml(raw: dict) -> str:
    """A raw configuration as TOML text that tomllib reads back equal (checked)."""
    lines = []

    def table(d: dict, path: tuple):
        subs = [(k, v) for k, v in d.items() if isinstance(v, dict)]
        scalars = [(k, v) for k, v in d.items() if not isinstance(v, dict)]
        if path and (scalars or not subs):
            lines.append(f"\n[{'.'.join(map(_key, path))}]")
        lines.extend(f"{_key(k)} = {_value(v)}" for k, v in scalars)
        for k, v in subs:
            table(v, (*path, k))

    table(raw, ())
    text = "\n".join(lines).lstrip("\n") + "\n"
    if tomllib.loads(text) != raw:
        raise ValueError("the configuration does not survive a TOML round trip")
    return text


def _get(cfg: dict, key: str):
    for k in key.split("."):
        cfg = cfg[k]
    return cfg


def variant_raw(raw: dict, name: str) -> dict:
    """A variant's raw configuration: the run's, with the variant's one change, the process layer off and its own
    name."""
    key, value = VARIANTS[name]
    out = copy.deepcopy(raw)
    *tables, leaf = key.split(".")
    d = out
    for t in tables:
        d = d.setdefault(t, {})
    d[leaf] = value
    out["process"] = {**out.get("process", {}), "enabled": False}
    out["name"] = f"{raw['name']}-sweep-{name}"
    return out


def variant_config(raw: dict, name: str, path: Path) -> dict:
    """Write a variant's configuration to `path` (atomically: parallel processes write the same text) and load it with
    runner.load_config, which validates and hashes it."""
    key, value = VARIANTS[name]
    text = (f"# fraud-defense sweep: {raw['name']} with {key} = {value} and the process layer off\n"
            + to_toml(variant_raw(raw, name)))
    path = Path(path)
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}")
        tmp.write_text(text)
        os.replace(tmp, path)
    return runner.load_config(path)


def sweep_dir(cfg: dict, results_dir: Path | None = None) -> Path:
    """Where a run's sweep goes: next to the run, so its report finds it."""
    return Path(results_dir or runner.RESULTS_DIR) / f"{cfg['name']}-sweep"


def run(config_path, only: list[str] | None = None, seeds: list[int] | None = None,
        variants: list[str] | None = None, results_dir: Path | None = None, log=print) -> Path:
    """Run the variants (default: all) on the configured screening seeds (default: all) of the configured datasets
    (default: all). Returns the sweep folder."""
    raw = tomllib.loads(Path(config_path).read_text())
    base = runner.load_config(config_path)
    if runner.code_hash() != base["_code_hash"]:
        raise RuntimeError("source files changed since this process imported them; start a new process")
    names = list(variants or VARIANTS)
    problems = [f"unknown variant {v!r} (known: {', '.join(VARIANTS)})" for v in names if v not in VARIANTS]
    problems += [f"unknown dataset {k!r} (configured: {', '.join(base['datasets'])})" for k in only or ()
                 if k not in base["datasets"]]
    problems += [f"seed {s} is not a screening seed of {base['name']} ({base['seeds']})" for s in seeds or ()
                 if s not in base["seeds"]]
    if problems:
        raise ValueError("; ".join(problems))
    keys = [k for k in base["datasets"] if not only or k in only]
    out = sweep_dir(base, results_dir)
    log(f"sweep of {base['name']}: variants {', '.join(names)}; datasets {', '.join(keys)}; screening seeds "
        f"{[s for s in base['seeds'] if seeds is None or s in seeds]}; systems "
        f"{', '.join(system.code(c) for c in CELLS)}; code {base['_code_hash']}")
    with threadpool_limits(int(base["threads"])):
        for name in names:
            key, value = VARIANTS[name]
            if _get(base, key) == value:
                log(f"sweep {name}: {base['name']} already has {key} = {value}; the run itself is this variant")
                continue
            cfg = variant_config(raw, name, out / name / "config.toml")
            for k in keys:
                for seed in [s for s in cfg["seeds"] if seeds is None or s in seeds]:
                    t0 = time.perf_counter()
                    runner.run_seed(k, cfg, seed, "screen", CELLS, out / name,
                                    frozen_path=out / "frozen" / name / f"{k}-seed{seed}.json", log=log)
                    log(f"sweep {name}: {k} seed {seed} ({time.perf_counter() - t0:.0f}s)")
    return out


def _saved(path: Path, cfg: dict) -> bool:
    """A seed `run` would reuse: saved as a screening seed by this code and configuration with every sweep system,
    or skipped for a reason other than missing data."""
    try:
        meta = json.loads(path.read_text())
    except (OSError, ValueError):  # not saved yet, or being written by a running sweep
        return False
    skipped = str(meta.get("skipped") or "")
    return bool(runner.current(meta, cfg) and meta.get("phase") == "screen" and (
        (skipped and not skipped.startswith("unavailable"))
        or (not skipped and {system.code(c) for c in CELLS} <= set(meta.get("cells", [])))))


def describe(config_path=None, results_dir: Path | None = None) -> list[str]:
    """The variants; with a configuration, each variant's run name and, per dataset, how many of its screening seeds
    are saved by this code and that configuration."""
    if config_path is None:
        return [f"{n:16} {k} = {v}" for n, (k, v) in VARIANTS.items()]
    raw = tomllib.loads(Path(config_path).read_text())
    base = runner.load_config(config_path)
    out = sweep_dir(base, results_dir)
    lines = [f"sweep of {base['name']} in {out}: systems {', '.join(system.code(c) for c in CELLS)}, screening seeds "
             f"{base['seeds']}"]
    with tempfile.TemporaryDirectory() as tmp:
        for n, (k, v) in VARIANTS.items():
            if _get(base, k) == v:
                lines.append(f"  {n:16} {k} = {v}: the configured value (the run itself)")
                continue
            cfg = variant_config(raw, n, Path(tmp) / "config.toml")
            done = {ds: sum(_saved(out / n / ds / f"seed{s}.json", cfg) for s in cfg["seeds"])
                    for ds in cfg["datasets"]}
            lines.append(f"  {n:16} {k} = {v} (configured {_get(base, k)}), run {cfg['name']}: saved "
                         + ", ".join(f"{ds} {d}/{len(cfg['seeds'])}" for ds, d in done.items()))
    return lines
