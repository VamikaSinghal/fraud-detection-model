"""`fraud-defense`: list the registries, run an experiment, compare two systems, write the reports.

    fraud-defense list
    fraud-defense schema
    fraud-defense run defenses/configs/defense.toml [--only DATASET ...] [--phase screen|confirm|all] [--force]
    fraud-defense compare RUN --dataset synthetic_paysim --a BH --b - [--threat realistic] [--phase confirm]
    fraud-defense report RUN [--docs docs]

RUN is a results directory or a run name under defenses/results. Systems are written as factor letters in the order
ARCSBQEOH ("-" is the baseline): A adversarial training, R robust features, C calibration, S segment thresholds,
B abstention, Q conformal, E ensemble disagreement, O OOD detection, H human review.
"""

import argparse
import json
from pathlib import Path

from fraud_detection.defenses import attacks, design, registry, runner, stats, system


def _run_dir(name: str) -> Path:
    p = Path(name)
    return p if p.exists() else runner.RESULTS_DIR / name


def cmd_list(_args):
    print("Defenses (questions 1-4; 5-12 are measured):")
    for d in registry.DEFENSES.values():
        tag = f"[{d.factor}]" if d.factor else "[process]"
        print(f"  {tag:10} {d.title}: {d.threat}")
        print(f"             needs: {d.information} At inference: {d.at_inference}")
    print("\nThreat models:")
    for t in attacks.THREATS.values():
        print(f"  {t.key:15} {t.title}: {t.summary}")
    runs, _ = design.factorial()
    print(f"\nDesign: {len(design.prespecified()['singles'])} singles, a {len(runs)}-run resolution "
          f"{design.resolution()} fraction, the full stack and {len(system.FACTORS)} leave-one-out ablations "
          f"({len(design.all_cells())} pre-specified systems), plus the systems selected for confirmation.")


def cmd_schema(_args):
    print("Run configuration keys (TOML); anything else is rejected:")
    for k, (t, doc) in runner.SCHEMA.items():
        print(f"  {k:40} {getattr(t, '__name__', 'any'):6} {doc}")


def cmd_run(args):
    phases = ("screen", "confirm") if args.phase == "all" else (args.phase,)
    out = runner.run(args.config, only=args.only, refreeze=args.refreeze, force=args.force, phases=phases)
    print(f"results in {out}")


def cmd_compare(args):
    by = stats.load_run(_run_dir(args.run))
    seeds = [s for s in by[args.dataset] if s.phase == args.phase]
    cfg = runner._merge(runner.DEFAULTS, json.loads((_run_dir(args.run) / "manifest.json").read_text())["config"]) \
        if (_run_dir(args.run) / "manifest.json").exists() else runner.DEFAULTS
    cells, rep, pts = stats.pooled(seeds, cfg, args.boot, args.threat, args.scenario)
    for c in (args.a, args.b):
        if c not in cells:
            raise SystemExit(f"system {c!r} not in this run's {args.phase} seeds; have {', '.join(cells)}")
    res = stats.compare(rep, cells, args.a, args.b)
    print(f"{args.dataset}, {args.threat}, {args.scenario}, {args.phase} seeds {[s.seed for s in seeds]}: "
          f"{args.a} minus {args.b}")
    for m, s in res.items():
        unit = " per 1,000" if m in stats.PER_1000 else " (share)"
        print(f"  {m:14}{unit:11} {s['point']:+.4f}  95% CI [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]  "
              f"p={s['p']:.3f}  {stats.verdict(s, stats.LOWER_IS_BETTER[m])}")


def cmd_report(args):
    from fraud_detection.defenses import report

    a = report.write_all(_run_dir(args.run), Path(args.docs), Path(args.config) if args.config else None)
    print(f"wrote {args.docs}/defense_comparison.md, {args.docs}/defense_ablation_report.md and "
          f"{_run_dir(args.run)}/analysis.json ({len(a['datasets'])} datasets)")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fraud-defense", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    sub.add_parser("schema").set_defaults(fn=cmd_schema)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--only", nargs="*")
    r.add_argument("--phase", choices=("screen", "confirm", "all"), default="all")
    r.add_argument("--force", action="store_true", help="recompute seeds whose results already exist")
    r.add_argument("--refreeze", action="store_true", help="accept changed test sets (records the new hashes)")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("run")
    c.add_argument("--dataset", required=True)
    c.add_argument("--a", required=True)
    c.add_argument("--b", default="-")
    c.add_argument("--threat", default="realistic", choices=list(attacks.THREATS))
    c.add_argument("--scenario", default="clean", choices=stats.SCENARIOS)
    c.add_argument("--phase", default="screen", choices=("screen", "confirm"))
    c.add_argument("--boot", type=int, default=1000)
    c.set_defaults(fn=cmd_compare)
    p = sub.add_parser("report")
    p.add_argument("run")
    p.add_argument("--docs", default="docs")
    p.add_argument("--config")
    p.set_defaults(fn=cmd_report)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
