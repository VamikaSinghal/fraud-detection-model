"""Command line: run an experiment, write its report, or print a stored run's tables.

    python -m fraud_detection.opsim.cli run    --config opsim/configs/smoke.toml [--only comparison,sensitivity]
                                               [--workers 4]
    python -m fraud_detection.opsim.cli report --config opsim/configs/smoke.toml
    python -m fraud_detection.opsim.cli show   --config opsim/configs/smoke.toml [--experiment comparison]
    python -m fraud_detection.opsim.cli once   --config opsim/configs/smoke.toml --scenario baseline --seed 0
                                               [--policy abstention]

`run` is resumable: units already stored in `opsim/results/<name>/results.sqlite` are skipped. `report` writes
`report.md`, `summary.json`, CSV tables and figures next to it. `once` runs one scenario and seed in-process and
prints each policy's headline numbers (for exploring a scenario without storing anything).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd


def _run_dir(config: str) -> Path:
    from fraud_detection.opsim.experiments import RESULTS_DIR, load_experiment

    exp = load_experiment(config)
    return RESULTS_DIR / exp["run"].get("name", Path(config).stem)


def cmd_run(args) -> None:
    from fraud_detection.opsim.experiments import run

    only = set(args.only.split(",")) if args.only else None
    run(args.config, only=only, workers=args.workers, log=lambda m: print(m, flush=True))


def cmd_report(args) -> None:
    from fraud_detection.opsim.report import write_report

    out = write_report(_run_dir(args.config))
    print(f"wrote {out}")


def cmd_show(args) -> None:
    from fraud_detection.opsim import analysis
    from fraud_detection.opsim.experiments import load_runs

    runs = load_runs(_run_dir(args.config), args.experiment)
    if runs.empty:
        print("no stored runs")
        return
    cols = ["cost_total", "cost_fraud", "cost_friction", "cost_operating", "recall", "declines_per_1k_legit",
            "reviews", "utilisation"]
    tab = analysis.summarize_metrics(runs, cols)
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.precision", 3):
        for var, g in tab.groupby("variant"):
            print(f"\n== {var} ({int(g['seeds'].max())} seeds)")
            print(g.drop(columns=["variant"]).sort_values("cost_total").to_string(index=False))


def cmd_once(args) -> None:
    from fraud_detection.opsim import engine
    from fraud_detection.opsim.config import make_config
    from fraud_detection.opsim.experiments import load_experiment, scenario_overrides
    from fraud_detection.opsim.models import Reference
    from fraud_detection.opsim.policies import POLICIES

    exp = load_experiment(args.config)
    cfg = make_config(exp["base"], scenario_overrides(exp, args.scenario))
    pols = args.policy or exp["run"].get("policies", list(POLICIES))
    ref = Reference.load(exp["run"].get("primary_model", "best"))
    shared = engine.prepare(cfg, ref, args.seed, pols)
    print(f"prepared {len(shared.legit)} legitimate transactions in {shared.prepare_seconds:.1f}s", flush=True)
    keys = ["cost_total", "recall", "fraud_caught", "frauds", "legit_declined", "legit_held", "reviews",
            "utilisation", "overflow_approved", "churned_customers", "wall_seconds"]
    for p in pols:
        s = engine.simulate(shared, ref, p).summary
        print(json.dumps({"policy": p, **{k: round(s[k], 3) if isinstance(s[k], float) else s[k] for k in keys},
                          "novel": s["novel"]}, default=str), flush=True)


def main(argv: list[str] | None = None) -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(prog="fraud-opsim", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run (or resume) an experiment")
    r.add_argument("--config", required=True)
    r.add_argument("--only", help="comma-separated subset of: comparison, sensitivity, factorial, validation")
    r.add_argument("--workers", type=int)
    r.set_defaults(func=cmd_run)
    rp = sub.add_parser("report", help="write report.md, summary.json, tables and figures for a stored run")
    rp.add_argument("--config", required=True)
    rp.set_defaults(func=cmd_report)
    sh = sub.add_parser("show", help="print per-variant policy tables of a stored run")
    sh.add_argument("--config", required=True)
    sh.add_argument("--experiment", default="comparison")
    sh.set_defaults(func=cmd_show)
    o = sub.add_parser("once", help="run one scenario and seed in-process, print headline numbers")
    o.add_argument("--config", required=True)
    o.add_argument("--scenario", required=True)
    o.add_argument("--seed", type=int, default=0)
    o.add_argument("--policy", action="append", help="repeatable; default: the experiment's policies")
    o.set_defaults(func=cmd_once)
    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    sys.exit(main())
