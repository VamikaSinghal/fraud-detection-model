"""`fraud-defense`: list the registries, run an experiment, compare two systems, write the reports.

    fraud-defense list
    fraud-defense schema
    fraud-defense run defenses/configs/defense.toml [--only DATASET ...] [--phase screen|confirm|all] [--force]
    fraud-defense rounds defenses/configs/defense.toml [--only DATASET ...] [--seeds K ...] [--rounds N] [--force]
    fraud-defense compare RUN --dataset synthetic_paysim --a BH --b - [--threat realistic] [--phase confirm]
    fraud-defense compare RUN --run-b OTHER_RUN --dataset synthetic_paysim --a BH --b BH   (across runs)
    fraud-defense report RUN [--docs docs] [--allow-other-code]
    fraud-defense show RUN --dataset synthetic_paysim --section stage2|stage3|process [--threat realistic]
    fraud-defense sweep defenses/configs/defense.toml [--only DATASET ...] [--seeds SEED ...] [--variants NAME ...]
    fraud-defense sweep list   (the variants; `sweep CONFIG --list` also shows which of their seeds are saved)

RUN is a results directory or a run name under defenses/results. Systems are written as factor letters in the order
ARCSBQEOH ("-" is the baseline): A adversarial training, R robust features, C calibration, S segment thresholds,
B abstention, Q conformal, E ensemble disagreement, O OOD detection, H human review. A comparison across runs is
paired only when both runs scored the same test rows (same seeds and data); otherwise it is refused.
"""

import argparse
import json
from pathlib import Path

from fraud_detection.defenses import attacks, design, registry, runner, stats, surfaces, system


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
    print("\nAttack surfaces (lever: values; realistic or bank-side; effort per non-identity value):")
    for key, surf in surfaces.SURFACES.items():
        print(f"  {key}{' (approximate)' if surf.approximate else ''}: robust features drop "
              f"{', '.join(surf.robust_drop) or 'nothing'}; held out from the control's red team: "
              f"{surfaces.HOLDOUT.get(key, '-')}")
        for p in surf.params:
            print(f"    {p.name:16} {', '.join(map(str, p.values)):28} {'realistic' if p.realistic else 'bank-side':10}"
                  f" effort {p.cost}")
        for name, plan in surf.scripted.items():
            print(f"    playbook {name}: {plan}")
    runs, _ = design.factorial()
    print(f"\nDesign: {len(design.prespecified()['singles'])} singles, a {len(runs)}-run resolution "
          f"{design.resolution()} fraction, the full stack and {len(system.FACTORS)} leave-one-out ablations "
          f"({len(design.all_cells())} pre-specified systems), plus the systems selected for confirmation.")


def cmd_schema(_args):
    print("Run configuration keys (TOML); anything else, a wrong type or a value out of range is rejected:")
    for k, (t, doc, check) in runner.SCHEMA.items():
        allowed = getattr(check, "text", "") if check else ""
        print(f"  {k:40} {getattr(t, '__name__', 'any'):6} {allowed:22} {doc}")


def cmd_run(args):
    phases = ("screen", "confirm") if args.phase == "all" else (args.phase,)
    out = runner.run(args.config, only=args.only, refreeze=args.refreeze, force=args.force, phases=phases,
                     seeds=args.seeds)
    print(f"results in {out}")


def cmd_rounds(args):
    from fraud_detection.defenses import rounds

    out = rounds.run(args.config, only=args.only, seeds=args.seeds, n_rounds=args.rounds, force=args.force)
    print(f"results in {out}")


def _load(run: str, dataset: str, phase: str):
    from fraud_detection.defenses import report

    d = _run_dir(run)
    manifest = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
    by = stats.load_run(d)
    cfg = report.recorded_config(by, manifest)  # the configuration recorded with the outcomes
    by, _ = report.consistent_seeds(by, cfg)
    seeds = sorted((s for s in by.get(dataset, []) if s.phase == phase), key=lambda s: s.seed)
    if not seeds:
        raise SystemExit(f"{run}: no {phase} seeds for {dataset} (have: {', '.join(by) or 'nothing'})")
    return seeds, cfg


def cmd_compare(args):
    from fraud_detection.defenses import report

    seeds, cfg = _load(args.run, args.dataset, args.phase)
    boot = args.boot or int(cfg["bootstrap"])
    cells, rep, pts = stats.pooled(seeds, cfg, boot, args.threat, args.scenario)
    if args.run_b:  # across runs: paired only when both runs scored the same test rows
        seeds_b, cfg_b = _load(args.run_b, args.dataset, args.phase)
        ha = [(s.seed, s.meta.get("test_hash")) for s in seeds]
        hb = [(s.seed, s.meta.get("test_hash")) for s in seeds_b]
        if ha != hb or any(h is None for _, h in ha):
            raise SystemExit(f"the runs scored different test rows ({ha} vs {hb}); an unpaired comparison of two runs "
                             "is not supported")
        # each run is costed with the configuration that produced it (a run with other costs compares as such)
        cells_b, rep_b, pts_b = stats.pooled(seeds_b, cfg_b, boot, args.threat, args.scenario)
        if args.a not in cells or args.b not in cells_b:
            raise SystemExit(f"system {args.a!r} or {args.b!r} missing; have {', '.join(cells)} / {', '.join(cells_b)}")
        ia, ib = cells.index(args.a), cells_b.index(args.b)
        diff = {m: rep[m][:, ia] - rep_b[m][:, ib] for m in stats.METRICS}
        seed_diff = {m: (pts[m][:, ia] - pts_b[m][:, ib]).tolist() for m in stats.METRICS}
        label = f"{args.a} in {args.run} minus {args.b} in {args.run_b}"
    else:
        for c in (args.a, args.b):
            if c not in cells:
                raise SystemExit(f"system {c!r} not in this run's {args.phase} seeds; have {', '.join(cells)}")
        ia, ib = cells.index(args.a), cells.index(args.b)
        diff = {m: rep[m][:, ia] - rep[m][:, ib] for m in stats.METRICS}
        seed_diff = {m: (pts[m][:, ia] - pts[m][:, ib]).tolist() for m in stats.METRICS}
        label = f"{args.a} minus {args.b}"
    print(f"{args.dataset}, {args.threat}, {args.scenario}, {args.phase} seeds {[s.seed for s in seeds]}, "
          f"{boot} replicates: {label} (no multiplicity correction: one comparison)")
    for m in stats.METRICS:
        s = stats.summarise(diff[m])
        unit = " per 1,000" if m in stats.PER_1000 else " (share)"
        print(f"  {m:14}{unit:11} {s['point']:+.4f}  95% CI [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]  "
              f"p={s['p']:.3f}  seeds {[round(x, 4) for x in seed_diff[m]]}  "
              f"{report._verdict(s, seed_diff[m], stats.LOWER_IS_BETTER[m])}")


def cmd_show(args):
    """Print one part of a reported run (analysis.json): stage-2 factorial effects, stage-3 confirmations or the
    process-layer verdicts, for one dataset and threat."""
    from fraud_detection.defenses import report

    path = _run_dir(args.run) / "analysis.json"
    if not path.exists():
        raise SystemExit(f"{path}: no analysis yet; run `fraud-defense report {args.run}` first")
    a = json.loads(path.read_text())
    if args.dataset not in a["datasets"]:
        raise SystemExit(f"{args.dataset}: not in this run ({', '.join(a['datasets'])})")
    rec = a["datasets"][args.dataset]
    if args.section == "stage2":
        s2 = rec.get("stage2" if args.phase == "screen" else "stage2_confirm")
        if not s2:
            raise SystemExit(f"{args.dataset}: no stage 2 on the {args.phase} seeds in this analysis")
        e = s2[args.threat]["effects"]
        print(f"{args.dataset}, {args.threat}: {'screening' if args.phase == 'screen' else 'confirmation-seed'} main "
              "effects and two-factor interactions on cost per 1,000")
        for k, v in sorted(e.items(), key=lambda kv: (len(kv[0]), kv[1]["point"])):
            print(f"  {k:3} {v['point']:+9.3f} [{v['ci95'][0]:+9.3f}, {v['ci95'][1]:+9.3f}] p_holm={v['p_holm']:.3f} "
                  f"seeds {[round(x, 3) for x in v.get('seeds', [])]} {v['verdict']}")
    elif args.section == "stage3":
        s3 = rec.get("stage3")
        if not s3:
            raise SystemExit(f"{args.dataset}: no confirmation seeds")
        t = s3["threats"][args.threat]
        print(f"{args.dataset}, {args.threat}: confirmation seeds{' (in-sample)' if s3['in_sample'] else ''}; "
              "cost per 1,000 minus the baseline's")
        for fam in ("rows", "confirmatory", "ablation"):
            for name, r in t[fam].items():
                d = r["diff"]["cost"]
                print(f"  [{fam}] {name} ({report._cell_label(r['cell'])}): {d['point']:+.3f} "
                      f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] {r['verdict']['cost']}")
    else:
        for defense, per in (rec.get("process", {}).get("verdicts") or {}).items():
            for name, v in (per.get(args.dataset) or {}).items():
                ci = v.get("ci95") or [None, None]
                lo = "–" if ci[0] is None else f"{ci[0]:+.4f}"
                hi = "–" if ci[1] is None else f"{ci[1]:+.4f}"
                print(f"  {defense:16} [{v.get('role', 'primary')}] {name}: {v['point']:+.4f} [{lo}, {hi}] "
                      f"p_holm={v.get('p_holm')} {v['verdict']}")


def cmd_report(args):
    from fraud_detection.defenses import report

    a = report.write_all(_run_dir(args.run), Path(args.docs), Path(args.config) if args.config else None,
                         allow_other_code=args.allow_other_code)
    print(f"wrote {args.docs}/defense_comparison.md, {args.docs}/defense_ablation_report.md and "
          f"{_run_dir(args.run)}/analysis.json ({len(a['datasets'])} datasets)")


def cmd_sweep(args):
    from fraud_detection.defenses import sweep

    if args.config == "list" or args.list:
        print("\n".join(sweep.describe(None if args.config == "list" else args.config)))
        return
    out = sweep.run(args.config, only=args.only, seeds=args.seeds, variants=args.variants)
    print(f"results in {out}; `fraud-defense report` on the run reads them from there")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fraud-defense", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list").set_defaults(fn=cmd_list)
    sub.add_parser("schema").set_defaults(fn=cmd_schema)
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--only", nargs="*", help="datasets to run (default: every configured dataset)")
    r.add_argument("--seeds", nargs="*", type=int, help="seeds to run in this process (default: every configured "
                                                          "seed); the selection still uses every screening seed")
    r.add_argument("--phase", choices=("screen", "confirm", "all"), default="all")
    r.add_argument("--force", action="store_true", help="recompute seeds whose results already exist")
    r.add_argument("--refreeze", action="store_true", help="accept changed test sets (records the new hashes)")
    r.set_defaults(fn=cmd_run)
    rd = sub.add_parser("rounds", help="adversarial training in several rounds against an attacker that re-adapts")
    rd.add_argument("config")
    rd.add_argument("--only", nargs="*", help="datasets (default: every configured dataset the run's report does not "
                                              "mark attack-inert)")
    rd.add_argument("--seeds", nargs="*", type=int, help="seeds (default: every screening and confirmation seed)")
    rd.add_argument("--rounds", type=int, default=3, help="retraining rounds after the plain model (default 3)")
    rd.add_argument("--force", action="store_true", help="recompute seeds whose results already exist")
    rd.set_defaults(fn=cmd_rounds)
    c = sub.add_parser("compare")
    c.add_argument("run")
    c.add_argument("--run-b", help="a second run whose system --b is compared with --a of the first (same test rows)")
    c.add_argument("--dataset", required=True)
    c.add_argument("--a", required=True)
    c.add_argument("--b", default="-")
    c.add_argument("--threat", default="realistic", choices=list(attacks.THREATS))
    c.add_argument("--scenario", default="clean", choices=stats.SCENARIOS)
    c.add_argument("--phase", default="screen", choices=("screen", "confirm"))
    c.add_argument("--boot", type=int, default=None, help="bootstrap replicates (default: the run's configuration)")
    c.set_defaults(fn=cmd_compare)
    sh = sub.add_parser("show", help="print stage-2 effects, stage-3 confirmations or process verdicts of a run")
    sh.add_argument("run")
    sh.add_argument("--dataset", required=True)
    sh.add_argument("--section", choices=("stage2", "stage3", "process"), default="stage2")
    sh.add_argument("--threat", default="realistic", choices=list(attacks.THREATS))
    sh.add_argument("--phase", default="screen", choices=("screen", "confirm"),
                    help="stage 2 on the screening seeds, or re-estimated on the confirmation seeds")
    sh.set_defaults(fn=cmd_show)
    p = sub.add_parser("report")
    p.add_argument("run")
    p.add_argument("--docs", default="docs")
    p.add_argument("--config")
    p.add_argument("--allow-other-code", action="store_true",
                   help="report outcomes produced by other code (both hashes are printed in the reports)")
    p.set_defaults(fn=cmd_report)
    sw = sub.add_parser("sweep", help="vary the review assumptions one at a time (the baseline and the deferral "
                                      "defenses, screening seeds) into defenses/results/<name>-sweep/")
    sw.add_argument("config", help="the run's configuration, or 'list' to print the variants")
    sw.add_argument("--only", nargs="*", help="datasets to run (default: every configured dataset)")
    sw.add_argument("--seeds", nargs="*", type=int, help="screening seeds to run in this process (default: all)")
    sw.add_argument("--variants", nargs="*", help="variants to run (default: all; `fraud-defense sweep list`)")
    sw.add_argument("--list", action="store_true", help="print the variants and which of their seeds are saved")
    sw.set_defaults(fn=cmd_sweep)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
