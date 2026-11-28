"""Unified report generator: docs/defense_comparison.md, docs/defense_ablation_report.md and analysis.json.

Every number comes from the per-row outcomes the runner stored; every verdict from a paired bootstrap interval
(`stats`). Conclusions are computed by fixed rules stated in the reports, not written by hand, so rerunning the
experiment rewrites them.
"""

import json
from pathlib import Path

import numpy as np

from fraud_detection.defenses import attacks, design, registry, stats, system
from fraud_detection.defenses.runner import load_config

THREATS = list(attacks.THREATS)
SINGLE = {f: system.code(design.single(f)) for f in system.FACTORS}
FULL = system.code(frozenset(system.FACTORS))
DRIFT = ("later_half", "prevalence", "amount_shift")
MARK = {"helps": "✓", "hurts": "✗", "no measurable effect": "·"}
TITLE = {f: registry.BY_FACTOR[f].title for f in system.FACTORS}


# ------------------------------------------------------------------------------------------------ analysis
def _rel(rep_cost: np.ndarray, i: int, b: int) -> dict:
    return stats.summarise((rep_cost[:, i] - rep_cost[:, b]) / np.maximum(rep_cost[:, b], 1e-12) * 100)


def _vs_baseline(cells, rep, pts, targets: dict[str, str]) -> dict:
    """Every target system minus the baseline, all metrics, Holm on cost across the family of targets."""
    b = cells.index("-")
    rows = {}
    for name, c in targets.items():
        if c not in cells:
            continue
        i = cells.index(c)
        rows[name] = {"cell": c, "abs": {m: float(rep[m][0, i]) for m in stats.METRICS},
                      "diff": {m: stats.summarise(rep[m][:, i] - rep[m][:, b]) for m in stats.METRICS},
                      "cost_rel": _rel(rep["cost"], i, b), "seed_cost": pts["cost"][:, i].tolist()}
    names = list(rows)
    adj = stats.holm([rows[n]["diff"]["cost"]["p"] for n in names]) if names else []
    for n, a in zip(names, adj, strict=True):
        rows[n]["diff"]["cost"]["p_holm"] = a
        rows[n]["cost_rel"]["p_holm"] = a
        for m in stats.METRICS:
            rows[n].setdefault("verdict", {})[m] = stats.verdict(
                {**rows[n]["diff"][m], "p_holm": a if m == "cost" else rows[n]["diff"][m]["p"]},
                stats.LOWER_IS_BETTER[m])
    base = {"abs": {m: float(rep[m][0, b]) for m in stats.METRICS},
            "ci95": {m: stats.summarise(rep[m][:, b])["ci95"] for m in stats.METRICS},
            "seed_cost": pts["cost"][:, b].tolist()}
    return {"baseline": base, "systems": rows}


def stage1(screen, cfg, B) -> dict:
    out = {"threats": {}, "drift": {}}
    for th in THREATS:
        cells, rep, pts = stats.pooled(screen, cfg, B, th)
        out["threats"][th] = _vs_baseline(cells, rep, pts, SINGLE)
    for sc in DRIFT:
        cells, rep, pts = stats.pooled(screen, cfg, B, "none", scenario=sc)
        out["drift"][sc] = _vs_baseline(cells, rep, pts, SINGLE)
    return out


def _pair_table(C: np.ndarray, X: np.ndarray, f: str, g: str) -> dict:
    """Mean cost replicates of the 2x2 table of factors f and g (16 runs per cell, others averaged)."""
    xf, xg = X[:, system.FACTORS.index(f)], X[:, system.FACTORS.index(g)]
    return {(a, b): C[:, (xf == a) & (xg == b)].mean(axis=1) for a in (-1, 1) for b in (-1, 1)}


def stage2(screen, cfg, B, threats) -> dict:
    runs, X = design.factorial()
    codes = [system.code(r) for r in runs]
    out = {}
    for th in threats:
        cells, rep, _ = stats.pooled(screen, cfg, B, th, metrics=("cost",))
        C = rep["cost"][:, [cells.index(c) for c in codes]]
        effects = {}
        for e in design.effects():
            key = "".join(f for f in system.FACTORS if f in e)
            effects[key] = {**stats.summarise(C @ design.contrast(X, e)),
                            "aliases": ["".join(f for f in system.FACTORS if f in a) for a in design.aliases(e)]}
        for group in ("main", "pair"):
            keys = [k for k in effects if (len(k) == 1) == (group == "main")]
            for k, a in zip(keys, stats.holm([effects[k]["p"] for k in keys]), strict=True):
                effects[k]["p_holm"] = a
                effects[k]["verdict"] = stats.verdict(effects[k], lower_is_better=True)
        pairs = {}
        for k in [k for k in effects if len(k) == 2]:
            f, g = k
            t = _pair_table(C, X, f, g)
            none = t[(-1, -1)]
            f_alone, g_alone, both = t[(1, -1)] - none, t[(-1, 1)] - none, t[(1, 1)] - none
            better_alone = np.where(f_alone[0] <= g_alone[0], f_alone, g_alone)
            pairs[k] = {"f_alone": stats.summarise(f_alone), "g_alone": stats.summarise(g_alone),
                        "both": stats.summarise(both), "both_minus_best_alone": stats.summarise(both - better_alone),
                        "interaction": effects[k]}
            s_f, s_g = pairs[k]["f_alone"], pairs[k]["g_alone"]
            bb = pairs[k]["both_minus_best_alone"]
            helps_alone = s_f["ci95"][1] < 0 and s_g["ci95"][1] < 0
            sig_int = effects[k]["p_holm"] < 0.05
            if bb["ci95"][0] > 0:
                kind = "harmful combination"
            elif helps_alone and sig_int and effects[k]["point"] > 0 and bb["ci95"][1] >= 0:
                kind = "redundant"
            elif sig_int and effects[k]["point"] < 0:
                kind = "synergistic"
            else:
                kind = ""
            pairs[k]["kind"] = kind
        out[th] = {"effects": effects, "pairs": pairs,
                   "run_cost": {c: float(C[0, j]) for j, c in enumerate(codes)}}
    return out


def stage3(confirm, cfg, B, sel: dict, ds: str) -> dict:
    targets = {"full stack": FULL}
    for f in system.FACTORS:
        targets[f"full minus {TITLE[f].lower()}"] = system.code(frozenset(system.FACTORS) - {f})
    rec = sel.get("per_dataset", {}).get(ds, {})
    for th, r in rec.items():
        targets[f"best single ({th})"] = r["best_single"]
        targets[f"best screened run ({th})"] = r["best_run"]
        targets[f"minimal combination ({th})"] = r["minimal"]
    for th, c in sel.get("global_minimal", {}).items():
        targets[f"cross-dataset minimal ({th})"] = c
    targets = {k: v for k, v in targets.items() if v != "-"}
    out = {"targets": targets, "threats": {}}
    for th in THREATS:
        cells, rep, pts = stats.pooled(confirm, cfg, B, th)
        res = _vs_baseline(cells, rep, pts, targets)
        if FULL in cells:
            i_full = cells.index(FULL)
            res["ablation"] = {}
            for f in system.FACTORS:
                c = system.code(frozenset(system.FACTORS) - {f})
                if c in cells:
                    j = cells.index(c)
                    res["ablation"][f] = {m: stats.summarise(rep[m][:, i_full] - rep[m][:, j]) for m in stats.METRICS}
            adj = stats.holm([res["ablation"][f]["cost"]["p"] for f in res["ablation"]])
            for f, a in zip(res["ablation"], adj, strict=True):
                res["ablation"][f]["cost"]["p_holm"] = a
                res["ablation"][f]["verdict"] = stats.verdict(res["ablation"][f]["cost"], True)
        out["threats"][th] = res
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else None


def process_summary(seeds) -> dict:
    exps = [s.meta.get("process", {}) for s in seeds if s.phase == "screen"]
    exps = [e for e in exps if e]
    out = {"seeds": len(exps)}
    if not exps:
        return out

    def avg(path):
        vals = []
        for e in exps:
            v = e
            for p in path:
                v = v.get(p) if isinstance(v, dict) else None
            vals.append(v if isinstance(v, int | float) else None)
        return _mean(vals)

    rows = ("clean", "poisoned", "poisoned+cleaning", "poisoned+reference_cleaning", "adaptive_poisoned",
            "adaptive_poisoned+cleaning", "adaptive_poisoned+reference_cleaning")
    out["poisoning"] = {r: {m: avg(("poisoning", r, m)) for m in ("cost_per_1000", "recall", "legit_blocked_per_1000",
                                                                  "plan_success", "adaptive_success",
                                                                  "poison_removed", "legit_removed")} for r in rows}
    out["poisoning"]["poison_rows"] = avg(("poisoning", "poison_rows"))
    out["poisoning"]["adaptive_poison_rows"] = avg(("poisoning", "adaptive_poison_rows"))
    out["poisoning"]["errors"] = [e["poisoning"]["error"] for e in exps if "error" in e.get("poisoning", {})]
    rows = ("deployed", "no_audit", "random_audit", "targeted_audit", "oracle")
    rates = [k for k in exps[0].get("audits", {}) if k.startswith("report_")]
    out["audits"] = {rate: {**{r: {m: avg(("audits", rate, r, m)) for m in ("cost_per_1000", "recall", "replay_success",
                                                                            "adaptive_success",
                                                                            "frauds_found_by_audit")} for r in rows},
                            "label_errors_no_audit": avg(("audits", rate, "label_errors_no_audit")),
                            "audits": avg(("audits", rate, "audits"))} for rate in rates}
    out["audits"]["errors"] = [e["audits"]["error"] for e in exps if "error" in e.get("audits", {})]
    scen = [k for k in exps[0].get("drift", {}) if isinstance(exps[0]["drift"][k], dict) and "either" in
            exps[0]["drift"][k]]
    out["drift"] = {k: {m: avg(("drift", k, m)) for m in ("score_psi", "feature_psi", "either")} for k in scen}
    out["drift"]["errors"] = [e["drift"]["error"] for e in exps if "error" in e.get("drift", {})]
    chall = [k for k in exps[0].get("gates", {}) if isinstance(exps[0]["gates"][k], dict) and "promoted" in
             exps[0]["gates"][k]]
    out["gates"] = {}
    for k in chall:
        recs = [e["gates"][k] for e in exps if k in e.get("gates", {})]
        g = {"decisions": len(recs), "truly_worse": sum(r["truly_worse"] for r in recs)}
        for rule in ("promoted", "promoted_clean_only", "promoted_lenient", "promoted_lenient_clean_only"):
            g[rule] = sum(r[rule] for r in recs)
            g["correct_" + rule] = sum(r[rule] != r["truly_worse"] for r in recs)
        out["gates"][k] = g
    out["gates"]["errors"] = [e["gates"]["error"] for e in exps if "error" in e.get("gates", {})]
    return out


def diagnostics(seeds) -> dict:
    def avg(fn):
        return _mean([fn(s.meta) for s in seeds])

    out = {"seeds": {"screen": sorted(s.seed for s in seeds if s.phase == "screen"),
                     "confirm": sorted(s.seed for s in seeds if s.phase == "confirm")},
           "rows": avg(lambda m: m["rows"]), "test_legit": avg(lambda m: m["n_legit"]),
           "test_frauds": avg(lambda m: m["n_fraud_total"]), "attacked_frauds": avg(lambda m: m["n_fraud_sub"]),
           "grid_plans": len(seeds[0].meta["grid"]["plans"]), "grid_rows": avg(lambda m: m["grid"]["rows"]),
           "seconds": avg(lambda m: m["seconds"]), "models": {}, "latency": {}}
    for v in ("A0R0", "A1R0", "A0R1", "A1R1"):
        out["models"][v] = {k: avg(lambda m, v=v, k=k: m["models"][v][k]) for k in
                            ("pr_auc", "surrogate_pr_auc", "surrogate_spearman", "brier_raw", "brier_cal",
                             "n_adversarial")}
    for v in ("A0R0", "A0R1"):
        out["latency"][v] = {k: avg(lambda m, v=v, k=k: m["latency_ms_per_1000"][v][k])
                             for k in ("model", "ensemble", "ood")}
    out["latency"]["features"] = avg(lambda m: m["latency_ms_per_1000"]["features"])
    out["latency"]["decision"] = avg(lambda m: m["latency_ms_per_1000"]["decision_per_cell_ms_per_1000"])
    fit = {}
    for part, fn in (("base", lambda m: m["fit"]["def"]["R0"]["fit_seconds"]["A0"]["base"]),
                     ("members", lambda m: m["fit"]["def"]["R0"]["fit_seconds"]["A0"]["members"]),
                     ("ood", lambda m: m["fit"]["def"]["R0"]["ood_seconds"]),
                     ("redteam", lambda m: m["fit"]["def"]["R0"]["redteam_seconds"]),
                     ("adversarial_refit", lambda m: m["fit"]["def"]["R0"]["fit_seconds"]["A1"]["base"])):
        fit[part] = avg(fn)
    out["fit_seconds"] = fit
    out["redteam"] = {k: avg(lambda m, k=k: m["fit"]["def"]["R0"]["redteam"][k])
                      for k in ("frauds", "missed_clean", "evasions", "examples")}
    out["approximate"] = bool(seeds[0].meta["dataset"] == "ulb_creditcard")
    return out


def threat_usage(seeds, threat: str, cell: str = "-") -> dict:
    """What the attacker did against a system: share of frauds per non-identity plan parameter."""
    plans = seeds[0].meta["grid"]["plans"]
    counts, n = {}, 0
    for s in seeds:
        if cell not in s.cells:
            continue
        ch = s.arrays[f"{threat}.plan"][s.cells.index(cell)]
        n += len(ch)
        for p in ch:
            for k, v in plans[int(p)].items():
                if v != plans[0][k]:
                    counts[f"{k}={v}"] = counts.get(f"{k}={v}", 0) + 1
    return {k: v / max(n, 1) for k, v in sorted(counts.items(), key=lambda kv: -kv[1])}


def analyse(run_dir: Path, config_path: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text()) if (run_dir / "manifest.json").exists() else {}
    cfg = load_config(config_path) if config_path else None
    if cfg is None:
        from fraud_detection.defenses.runner import DEFAULTS, _merge
        cfg = _merge(DEFAULTS, manifest.get("config", {}))
    B = int(cfg["bootstrap"])
    sel_path = run_dir / "selection.json"
    sel = json.loads(sel_path.read_text()) if sel_path.exists() else {}
    by = stats.load_run(run_dir)
    out = {"run": run_dir.name, "config": manifest.get("config", {}), "selection": sel, "datasets": {}}
    for ds, seeds in by.items():
        screen = [s for s in seeds if s.phase == "screen"]
        confirm = [s for s in seeds if s.phase == "confirm"]
        if not screen:
            continue
        rec = {"diagnostics": diagnostics(seeds), "stage1": stage1(screen, cfg, B),
               "stage2": stage2(screen, cfg, B, THREATS), "process": process_summary(seeds),
               "usage": {th: threat_usage(screen, th) for th in THREATS if th != "none"},
               "usage_full": {th: threat_usage(confirm or screen, th, FULL) for th in ("adaptive", "realistic")}}
        if confirm:
            rec["stage3"] = stage3(confirm, cfg, B, sel, ds)
        out["datasets"][ds] = rec
    out["cards"] = cards(out)
    out["conclusions"] = conclusions(out)
    return out


# ------------------------------------------------------------------------------------------------ cards
def _count(out, ds_rec_fn) -> tuple[int, int, int]:
    h = x = n = 0
    for rec in out["datasets"].values():
        v = ds_rec_fn(rec)
        if v is None:
            continue
        n += 1
        h += v == "helps"
        x += v == "hurts"
    return h, x, n


def cards(out: dict) -> dict:
    res = {}
    for f in system.FACTORS:
        d = registry.BY_FACTOR[f]

        def v(th, metric="cost", drift=None, f=f):
            def get(dsrec):
                st = dsrec["stage1"]["drift"][drift] if drift else dsrec["stage1"]["threats"].get(th)
                if not st or f not in st["systems"]:
                    return None
                return st["systems"][f]["verdict"][metric]
            return get

        c = {"defense": d.to_dict(), "measured": {}}
        m = c["measured"]
        for th in THREATS:
            m[f"cost_{th}"] = _count(out, v(th))
        m["catch_none"] = _count(out, v("none", "catch"))
        m["legit_blocked_none"] = _count(out, v("none", "legit_blocked"))
        m["friction_none"] = _count(out, v("none", "friction"))
        for sc in DRIFT:
            m[f"cost_{sc}"] = _count(out, v(None, drift=sc))
        per = {}
        for ds, rec in out["datasets"].items():
            s1 = rec["stage1"]["threats"]
            row = {}
            for th in THREATS:
                if f in s1[th]["systems"]:
                    r = s1[th]["systems"][f]
                    row[th] = {"cost_rel": r["cost_rel"], "verdict": r["verdict"]["cost"],
                               "catch": r["diff"]["catch"], "legit_blocked": r["diff"]["legit_blocked"],
                               "deferred": r["diff"]["deferred"], "friction": r["diff"]["friction"]}
            per[ds] = row
        c["per_dataset"] = per
        res[f] = c
    return res


# ------------------------------------------------------------------------------------------------ conclusions
def conclusions(out: dict) -> dict:
    """Fixed rules, applied per threat over datasets:
    - best defense for a threat: the single that helps (Holm-significant cost reduction) on the most datasets,
      ties broken by mean relative cost change; none if no single helps anywhere;
    - no measurable benefit: never helps on any dataset under any threat;
    - unacceptable trade-off: on some dataset, significantly raises cost under the clean or realistic threat, or
      significantly raises legitimate transactions blocked by more than 25% of the baseline's rate without a
      significant cost reduction under the clean threat in exchange;
    - best combination: per dataset, among confirmation systems, the lowest point cost under the realistic threat,
      reported with its interval against the baseline and against the best single;
    - simplest model is better: per dataset, no confirmation system beats the baseline under the realistic threat;
    - unresolved vulnerabilities: per dataset, the share of fraud value the adaptive attacker still moves against
      the best confirmed system, and the white-box bound.
    """
    best = {}
    for th in THREATS:
        scores = []
        for f in system.FACTORS:
            helps, rels = 0, []
            for rec in out["datasets"].values():
                r = rec["stage1"]["threats"][th]["systems"].get(f)
                if r:
                    helps += r["verdict"]["cost"] == "helps"
                    rels.append(r["cost_rel"]["point"])
            scores.append((helps, -(_mean(rels) or 0), f))
        scores.sort(reverse=True)
        best[th] = {"defense": scores[0][2] if scores[0][0] > 0 else None, "datasets_helped": scores[0][0],
                    "ranking": [(f, h, -r) for h, r, f in scores]}
    never, tradeoff = [], []
    for f in system.FACTORS:
        any_help = any(rec["stage1"]["threats"][th]["systems"].get(f, {}).get("verdict", {}).get("cost") == "helps"
                       for rec in out["datasets"].values() for th in THREATS)
        if not any_help:
            never.append(f)
        hurt = [ds for ds, rec in out["datasets"].items() for th in ("none", "realistic")
                if rec["stage1"]["threats"][th]["systems"].get(f, {}).get("verdict", {}).get("cost") == "hurts"]
        fp = []
        for ds, rec in out["datasets"].items():
            st = rec["stage1"]["threats"]["none"]
            r = st["systems"].get(f)
            if not r:
                continue
            base_rate = st["baseline"]["abs"]["legit_blocked"]
            material = r["diff"]["legit_blocked"]["point"] > 0.25 * max(base_rate, 1e-9)
            if r["verdict"]["legit_blocked"] == "hurts" and material and r["verdict"]["cost"] != "helps":
                fp.append(ds)
        if hurt or fp:
            tradeoff.append({"defense": f, "cost_hurts_on": sorted(set(hurt)), "more_false_blocks_on": fp})
    combos, simplest, vuln = {}, {}, {}
    for ds, rec in out["datasets"].items():
        s3 = rec.get("stage3")
        if not s3:
            continue
        t = s3["threats"]["realistic"]
        if not t["systems"]:
            continue
        name = min(t["systems"], key=lambda n: t["systems"][n]["abs"]["cost"])
        r = t["systems"][name]
        combos[ds] = {"system": name, "cell": r["cell"], "cost": r["abs"]["cost"],
                      "baseline_cost": t["baseline"]["abs"]["cost"], "vs_baseline": r["diff"]["cost"],
                      "verdict": r["verdict"]["cost"]}
        simplest[ds] = not any(s["verdict"]["cost"] == "helps" for s in t["systems"].values())
        a = s3["threats"]["adaptive"]
        wb = s3["threats"]["whitebox"]
        best_cell = r["cell"]
        sysrow = next((s for s in a["systems"].values() if s["cell"] == best_cell), None)
        wrow = next((s for s in wb["systems"].values() if s["cell"] == best_cell), None)
        vuln[ds] = {"system": name, "adaptive_loss": sysrow["abs"]["loss"] if sysrow else None,
                    "adaptive_catch": sysrow["abs"]["catch"] if sysrow else None,
                    "whitebox_loss": wrow["abs"]["loss"] if wrow else None,
                    "baseline_adaptive_loss": a["baseline"]["abs"]["loss"],
                    "baseline_whitebox_loss": wb["baseline"]["abs"]["loss"]}
    return {"best_defense_per_threat": best, "no_measurable_benefit": never, "unacceptable_tradeoffs": tradeoff,
            "best_combination": combos, "simplest_is_best": simplest, "unresolved": vuln}


# ------------------------------------------------------------------------------------------------ markdown
def _f(x, nd=1, pct=False):
    if x is None:
        return "–"
    s = f"{x:+.{nd}f}" if pct else f"{x:.{nd}f}"
    return s.replace("-", "−")


def _ci(s, nd=1, pct=False):
    if s is None:
        return "–"
    lo, hi = s["ci95"]
    unit = "%" if pct else ""
    return f"{_f(s['point'], nd, pct)}{unit} ({_f(lo, nd, pct)}, {_f(hi, nd, pct)})"


def _cell_label(c: str) -> str:
    if c == "-":
        return "baseline"
    return " + ".join(TITLE[f].lower() for f in c)


def _dataset_title(ds: str) -> str:
    from fraud_detection.benchmark import registry as dreg

    spec = dreg.get(ds)
    return f"{spec.title} ({spec.nature})"


def write_comparison(a: dict, path: Path):
    L = []
    w = L.append
    C = a["conclusions"]
    w("# Defense comparison\n")
    w("Generated by `fraud-defense report` from run `" + a["run"] + "`; every number below is recomputed from the "
      "stored per-row outcomes, and every verdict is a paired bootstrap interval (Holm-corrected within its family). "
      "The goal was to find out which defenses work, which fail, which are redundant and which only work under "
      "unrealistic assumptions, not to show that defenses work.\n")
    w("## Conclusions\n")
    w("Rules are fixed in `report.conclusions` and stated with each item.\n")
    w("**Best single defense per threat** (helps on the most datasets, Holm-significant cost reduction):\n")
    w("| Threat | Best defense | Datasets where it helps |\n|---|---|---|")
    for th in THREATS:
        b = C["best_defense_per_threat"][th]
        name = TITLE[b["defense"]] if b["defense"] else "none helps anywhere"
        w(f"| {attacks.THREATS[th].title} | {name} | {b['datasets_helped']} of {len(a['datasets'])} |")
    w("")
    w("**Best combination** (lowest cost under the realistic adaptive attacker among confirmation systems, on "
      "confirmation seeds that the selection never saw):\n")
    w("| Dataset | System | Cost per 1,000 | Baseline | Difference (95% CI) | Verdict | Simplest is best? |")
    w("|---|---|---|---|---|---|---|")
    for ds, r in C["best_combination"].items():
        simple = "yes: nothing beats the baseline" if C["simplest_is_best"].get(ds) else "no"
        w(f"| {ds} | {_cell_label(r['cell'])} | {_f(r['cost'], 2)} | {_f(r['baseline_cost'], 2)} | "
          f"{_ci(r['vs_baseline'], 2)} | {r['verdict']} | {simple} |")
    w("")
    never = ", ".join(TITLE[f] for f in C["no_measurable_benefit"]) or "none"
    w(f"**No measurable benefit** (never a significant cost reduction on any dataset under any threat): {never}.\n")
    if C["unacceptable_tradeoffs"]:
        w("**Unacceptable trade-offs** (significantly raises cost under the clean or realistic threat somewhere, or "
          "blocks over 25% more legitimate transactions than the baseline without a cost reduction in exchange):\n")
        for t in C["unacceptable_tradeoffs"]:
            parts = []
            if t["cost_hurts_on"]:
                parts.append("raises cost on " + ", ".join(t["cost_hurts_on"]))
            if t["more_false_blocks_on"]:
                parts.append("blocks more legitimate transactions on " + ", ".join(t["more_false_blocks_on"]))
            w(f"- {TITLE[t['defense']]}: " + "; ".join(parts) + ".")
        w("")
    w("**Unresolved vulnerabilities** (share of attacked fraud value still moved against the best confirmed "
      "system; the white-box bound is what unlimited probing would reach):\n")
    w("| Dataset | Best system | Adaptive: value moved | Adaptive: frauds stopped | White-box: value moved | "
      "Baseline, adaptive | Baseline, white-box |")
    w("|---|---|---|---|---|---|---|")
    for ds, v in C["unresolved"].items():
        w(f"| {ds} | {v['system']} | {_pct(v['adaptive_loss'])} | {_pct(v['adaptive_catch'])} | "
          f"{_pct(v['whitebox_loss'])} | {_pct(v['baseline_adaptive_loss'])} | {_pct(v['baseline_whitebox_loss'])} |")
    w("")
    _setup(a, w)
    _effectiveness(a, w)
    _cards_md(a, w)
    _system_metrics(a, w)
    _process_md(a, w)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


def _pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def _setup(a, w):
    cfg = a.get("config", {})
    w("## Setup\n")
    w("**Datasets.** Each dataset's nature follows `docs/dataset_provenance.md`; nothing synthetic is called real.\n")
    w("| Dataset | Rows | Test legit | Test frauds | Attacked frauds | Grid plans | Seeds (screen / confirm) | "
      "Baseline PR-AUC | Surrogate PR-AUC |")
    w("|---|---|---|---|---|---|---|---|---|")
    for ds, rec in a["datasets"].items():
        d = rec["diagnostics"]
        w(f"| {_dataset_title(ds)} | {d['rows']:.0f} | {d['test_legit']:.0f} | {d['test_frauds']:.0f} | "
          f"{d['attacked_frauds']:.0f} | {d['grid_plans']} | {len(d['seeds']['screen'])} / "
          f"{len(d['seeds']['confirm'])} | {_f(d['models']['A0R0']['pr_auc'], 3)} | "
          f"{_f(d['models']['A0R0']['surrogate_pr_auc'], 3)} |")
    w("")
    w("**Threat models** (progressively stronger; the attacker knows the model family, feature transformations, "
      "threshold rules, defense mechanisms and monitoring logic, and does not know the training data, the "
      "defender's seeds, or individual review outcomes):\n")
    for th, t in attacks.THREATS.items():
        w(f"- **{t.title}** (`{th}`): {t.summary}")
    b = cfg.get("budgets", {"small": 0.2, "realistic": 0.5})
    w(f"\nEffort budgets: small {b.get('small', 0.2)}, realistic {b.get('realistic', 0.5)} (a fresh mule account "
      "costs 0.3, each extra piece of a split 0.1, a 24-hour delay 0.05, a fabricated application field group "
      "0.1 to 0.2). Gray-box attackers never query the true system.\n")
    c = cfg.get("cost", {"fraud": 10.0, "false_block": 1.0})
    r = cfg.get("review", {})
    s = cfg.get("stepup", {})
    w(f"**Costs.** A fraud that goes through costs {c.get('fraud', 10)} (scaled by the share of its value moved), "
      f"a declined legitimate transaction {c.get('false_block', 1)}. Human review costs {r.get('cost', 0.3)} per "
      f"case plus {r.get('friction', 0.2)} friction per legitimate customer held, and stops "
      f"{r.get('fraud_catch', 0.9):.0%} of deferred frauds while clearing {r.get('legit_clear', 0.98):.0%} of "
      f"deferred legitimate transactions. Without human review, deferred transactions get an automated step-up "
      f"challenge: cost {s.get('cost', 0.02)}, friction {s.get('friction', 0.1)}, stops "
      f"{s.get('fraud_stop', 0.5):.0%} of frauds, passes {s.get('legit_pass', 0.95):.0%} of legitimate customers. "
      f"All deferral sources together may defer {cfg.get('budget', 0.01):.0%} of validation traffic.\n")
    w("**Design.** Stage 1: each defense alone against every threat (human review is tested as the abstention "
      "band resolved by analysts, since it needs something to review). Stage 2: a 2^(9-3) resolution IV "
      "fractional factorial, 64 runs, for main effects and two-factor interactions "
      "(`docs/defense_ablation_report.md`). "
      "Stage 3: the baseline, the full stack, every leave-one-out ablation and the systems selected from stages 1 and "
      "2, on confirmation seeds. Intervals are 95% paired bootstrap intervals over test transactions and attacked "
      "frauds, averaged over seeds.\n")


def _effectiveness(a, w):
    w("## Defense effectiveness\n")
    w("Change in total cost per 1,000 transactions relative to the baseline, each defense alone, screening seeds: "
      "percent change (95% CI), ✓ significant reduction, ✗ significant increase, · no measurable effect (Holm "
      "across the nine defenses within each column). Negative is better.\n")
    for ds, rec in a["datasets"].items():
        s1 = rec["stage1"]["threats"]
        w(f"### {_dataset_title(ds)}\n")
        if rec["diagnostics"].get("approximate"):
            w("Approximation: only the amount can be attacked on this dataset (PCA components held fixed).\n")
        w("| Defense | " + " | ".join(attacks.THREATS[t].title for t in THREATS) + " |")
        w("|---|" + "---|" * len(THREATS))
        w("| Baseline cost per 1,000 | " + " | ".join(_f(s1[t]["baseline"]["abs"]["cost"], 2) for t in THREATS) + " |")
        for f in system.FACTORS:
            cells = []
            for t in THREATS:
                r = s1[t]["systems"].get(f)
                cells.append("–" if not r else f"{_ci(r['cost_rel'], 0, True)} {MARK[r['verdict']['cost']]}")
            w(f"| {TITLE[f]} | " + " | ".join(cells) + " |")
        w("")
        dr = rec["stage1"]["drift"]
        w("Under distribution shift (no attack): later half of the test window, fraud rate tripled, amounts "
          "inflated 50% in the test window.\n")
        w("| Defense | Later half | Prevalence ×3 | Amount shift |\n|---|---|---|---|")
        w("| Baseline cost per 1,000 | " + " | ".join(_f(dr[sc]["baseline"]["abs"]["cost"], 2) for sc in DRIFT) + " |")
        for f in system.FACTORS:
            cells = []
            for sc in DRIFT:
                r = dr[sc]["systems"].get(f)
                cells.append("–" if not r else f"{_ci(r['cost_rel'], 0, True)} {MARK[r['verdict']['cost']]}")
            w(f"| {TITLE[f]} | " + " | ".join(cells) + " |")
        w("")
    w("### Across datasets\n")
    w("Number of datasets where the defense alone significantly reduces (✓) or increases (✗) cost.\n")
    w("| Defense | " + " | ".join(attacks.THREATS[t].title for t in THREATS) + " | "
      + " | ".join(("Later half", "Prevalence ×3", "Amount shift")) + " |")
    w("|---|" + "---|" * (len(THREATS) + len(DRIFT)))
    for f in system.FACTORS:
        m = a["cards"][f]["measured"]
        cells = [f"{m[f'cost_{t}'][0]}✓ {m[f'cost_{t}'][1]}✗ / {m[f'cost_{t}'][2]}" for t in THREATS]
        cells += [f"{m[f'cost_{sc}'][0]}✓ {m[f'cost_{sc}'][1]}✗ / {m[f'cost_{sc}'][2]}" for sc in DRIFT]
        w(f"| {TITLE[f]} | " + " | ".join(cells) + " |")
    w("")


def _cards_md(a, w):
    w("## The twelve questions, per defense\n")
    w("Questions 1 to 4 come from the defense's design (`defenses/registry.py`); 5 to 12 are measured. Counts are "
      "datasets where the effect is significant out of datasets run.\n")
    lat = {ds: rec["diagnostics"]["latency"] for ds, rec in a["datasets"].items()}
    fit = {ds: rec["diagnostics"]["fit_seconds"] for ds, rec in a["datasets"].items()}
    for f in system.FACTORS:
        c = a["cards"][f]
        d, m = c["defense"], c["measured"]
        n = len(a["datasets"])
        w(f"### {d['title']}\n")
        w(f"1. **Threat.** {d['threat']}")
        w(f"2. **Assumptions.** {d['assumptions']}")
        w(f"3. **Information.** {d['information']}")
        w(f"4. **Available at inference?** {d['at_inference']}")
        w(f"5. **Latency.** {_latency_text(f, lat)}")
        w(f"6. **Operational cost.** {_opcost_text(f, a, fit)}")
        w(f"7. **False positives.** Legitimate transactions blocked, clean traffic: significantly fewer on "
          f"{m['legit_blocked_none'][0]}, more on {m['legit_blocked_none'][1]} of {n}; customers held for "
          f"deferral: more on {m['friction_none'][1]} of {n}. {_range_text(c, 'none', 'legit_blocked')}")
        w(f"8. **Recall.** Share of frauds stopped, clean traffic: higher on {m['catch_none'][0]}, lower on "
          f"{m['catch_none'][1]} of {n}. {_range_text(c, 'none', 'catch', pct=True)}")
        w(f"9. **Adaptive adversary.** Cost reduction under the adaptive attacker on {m['cost_adaptive'][0]} of {n} "
          f"datasets, under the realistic adaptive attacker on {m['cost_realistic'][0]} of {n} "
          f"(clean traffic: {m['cost_none'][0]} of {n}).")
        w(f"10. **Multiple datasets.** Helps on clean traffic on {m['cost_none'][0]} of {n} datasets and hurts on "
          f"{m['cost_none'][1]}.")
        w(f"11. **Distribution shift.** Helps on {m['cost_later_half'][0]} (later half), "
          f"{m['cost_prevalence'][0]} (prevalence ×3) and {m['cost_amount_shift'][0]} (amount shift) of {n}; hurts "
          f"on {m['cost_later_half'][1]}, {m['cost_prevalence'][1]} and {m['cost_amount_shift'][1]}.")
        w(f"12. **Attacker knows the defense.** Helps against the non-adaptive attacker on "
          f"{m['cost_non_adaptive'][0]} of {n}, against the defense-aware attacker on {m['cost_defense_aware'][0]} "
          f"of {n}.\n")
    proc = registry.PROCESS
    for d in proc:
        w(f"### {d.title}\n")
        w(f"1. **Threat.** {d.threat}")
        w(f"2. **Assumptions.** {d.assumptions}")
        w(f"3. **Information.** {d.information}")
        w(f"4. **Available at inference?** {d.at_inference}")
        w("5-12. Measured in its own experiment; see [Process-layer defenses](#process-layer-defenses).\n")


def _latency_text(f, lat):
    def avg(k):
        return _mean([v["A0R0"][k] for v in lat.values()])

    if f == "E":
        return f"Five extra model evaluations: about {_f(avg('ensemble'), 1)} ms per 1,000 transactions against " \
               f"{_f(avg('model'), 1)} ms for the model (median over datasets, single thread, loaded machine)."
    if f == "O":
        return f"One isolation-forest evaluation: about {_f(avg('ood'), 1)} ms per 1,000 transactions."
    if f in ("A",):
        return "None at inference (same model size)."
    if f == "R":
        return f"Model {_f(_mean([v['A0R1']['model'] for v in lat.values()]), 1)} ms per 1,000 (robust variant) " \
               f"against {_f(avg('model'), 1)} ms; the extra aggregates use the same history store."
    if f == "H":
        return "Minutes to hours for the deferred transactions (analyst queue); none for the rest."
    return "Negligible: a lookup or comparison per transaction."


def _opcost_text(f, a, fit):
    def avg(k):
        return _mean([v[k] for v in fit.values()])

    defer = []
    for rec in a["datasets"].values():
        r = rec["stage1"]["threats"]["none"]["systems"].get(f)
        if r:
            defer.append(r["abs"]["deferred"])
    review = f" Deferrals on clean traffic: {_f(_mean(defer), 1)} per 1,000 transactions on average." if defer else ""
    if f == "A":
        return f"Training: red-team search {_f(avg('redteam'), 0)} s and a refit {_f(avg('adversarial_refit'), 0)} s " \
               f"per model (base fit {_f(avg('base'), 0)} s).{review}"
    if f == "E":
        return f"Training: {_f(avg('members'), 0)} s for the members (base fit {_f(avg('base'), 0)} s).{review}"
    if f == "O":
        return f"Training: {_f(avg('ood'), 1)} s for the isolation forest.{review}"
    if f == "H":
        return "Analyst time for every deferred transaction (the review cost is in the system cost)." + review
    return "None beyond the decision layer." + review


def _range_text(c, th, metric, pct=False):
    vals = []
    for ds, row in c["per_dataset"].items():
        if th in row:
            s = row[th][metric]
            scale = 100 if pct else 1
            vals.append(f"{ds} {_f(s['point'] * scale, 1, True)}{'pp' if pct else ''}")
    return ("Change by dataset: " + ", ".join(vals) + ".") if vals else ""


def _system_metrics(a, w):
    w("## System metrics\n")
    w("Confirmation seeds. Per 1,000 transactions unless marked; *stopped* and *value moved* are shares of "
      "attacked frauds. Robustness columns give cost under the realistic and adaptive attackers and under the amount "
      "shift.\n")
    for ds, rec in a["datasets"].items():
        s3 = rec.get("stage3")
        if not s3:
            continue
        w(f"### {_dataset_title(ds)}\n")
        w("| System | Frauds stopped (clean) | Value moved (clean) | Legit blocked | Deferred | Friction | "
          "Review cost | Cost (clean) | Cost (realistic) | Cost (adaptive) | Frauds stopped (adaptive) |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        t0, tr, ta = (s3["threats"][k] for k in ("none", "realistic", "adaptive"))
        rows = [("baseline", t0["baseline"]["abs"], tr["baseline"]["abs"], ta["baseline"]["abs"], "-")]
        for name in t0["systems"]:
            if name.startswith("full minus"):
                continue
            rows.append((name, t0["systems"][name]["abs"], tr["systems"][name]["abs"], ta["systems"][name]["abs"],
                         t0["systems"][name]["cell"]))
        for name, r0, rr, ra, cell in rows:
            res = system.resolution(system.parse(cell), a.get("config") and _cfg(a) or _cfg(a))
            w(f"| {name} ({_cell_label(cell)}) | {_pct(r0['catch'])} | {_pct(r0['loss'])} | "
              f"{_f(r0['legit_blocked'], 2)} | {_f(r0['deferred'], 2)} | {_f(r0['friction'], 2)} | "
              f"{_f(r0['deferred'] * res.unit_cost, 2)} | {_f(r0['cost'], 2)} | {_f(rr['cost'], 2)} | "
              f"{_f(ra['cost'], 2)} | {_pct(ra['catch'])} |")
        w("")
    w("Latency (ms per 1,000 transactions, single thread, loaded machine) and training compute (seconds):\n")
    w("| Dataset | Features | Model | Ensemble (5) | OOD | Decision layer | Base fit | Members | Red team + refit |")
    w("|---|---|---|---|---|---|---|---|---|")
    for ds, rec in a["datasets"].items():
        d = rec["diagnostics"]
        la, fi = d["latency"], d["fit_seconds"]
        w(f"| {ds} | {_f(la['features'], 1)} | {_f(la['A0R0']['model'], 1)} | {_f(la['A0R0']['ensemble'], 1)} | "
          f"{_f(la['A0R0']['ood'], 1)} | {_f(la['decision'], 3)} | {_f(fi['base'], 1)} | {_f(fi['members'], 1)} | "
          f"{_f((fi['redteam'] or 0) + (fi['adversarial_refit'] or 0), 1)} |")
    w("")


def _cfg(a):
    from fraud_detection.defenses.runner import DEFAULTS, _merge

    return _merge(DEFAULTS, a.get("config", {}))


def _process_md(a, w):
    w("## Process-layer defenses\n")
    w("Screening seeds, averaged. Each experiment is described in `src/fraud_detection/defenses/process.py`.\n")
    w("### Data cleaning against poisoning\n")
    w("| Dataset | Poison rows | Model | Cost per 1,000 | Recall | Poison plan: value moved | Adaptive: value moved | "
      "Poison removed | Legit removed |")
    w("|---|---|---|---|---|---|---|---|---|")
    for ds, rec in a["datasets"].items():
        p = rec["process"].get("poisoning")
        if not p:
            continue
        for r in ("clean", "poisoned", "poisoned+cleaning", "poisoned+reference_cleaning", "adaptive_poisoned",
                  "adaptive_poisoned+cleaning", "adaptive_poisoned+reference_cleaning"):
            x = p[r]
            rows = p["adaptive_poison_rows"] if r.startswith("adaptive") else p["poison_rows"]
            w(f"| {ds} | {_f(rows, 0) if r != 'clean' else '0'} | {r} | {_f(x['cost_per_1000'], 2)} | "
              f"{_pct(x['recall'])} | {_pct(x['plan_success'])} | {_pct(x['adaptive_success'])} | "
              f"{_pct(x['poison_removed'])} | {_f(x['legit_removed'], 0)} |")
    w("")
    w("### Targeted audits against selective labels\n")
    w("| Dataset | Retraining labels | Cost per 1,000 | Recall | Replayed campaign: value moved "
      "| Adaptive: value moved | Frauds found by audit |")
    w("|---|---|---|---|---|---|---|")
    for ds, rec in a["datasets"].items():
        p = rec["process"].get("audits")
        if not p:
            continue
        for rate, q in p.items():
            if rate == "errors":
                continue
            for r in ("deployed", "no_audit", "random_audit", "targeted_audit", "oracle"):
                x = q[r]
                w(f"| {ds} | {rate.replace('report_', 'victims report ')}: {r} | {_f(x['cost_per_1000'], 2)} | "
                  f"{_pct(x['recall'])} | {_pct(x['replay_success'])} | {_pct(x['adaptive_success'])} | "
                  f"{_f(x['frauds_found_by_audit'], 1)} |")
    w("")
    w("### Drift detection\n")
    w("Share of monitoring windows that raise an alarm (score PSI or the largest feature PSI above the 99th "
      "percentile of null windows). A good monitor alarms rarely on null windows and often on real shifts; an "
      "attacker who knows the monitor keeps its campaign below the share where alarms start.\n")
    ds_list = [ds for ds, rec in a["datasets"].items() if rec["process"].get("drift")]
    if ds_list:
        scen = [k for k in a["datasets"][ds_list[0]]["process"]["drift"] if k != "errors"]
        w("| Scenario | " + " | ".join(ds_list) + " |\n|---|" + "---|" * len(ds_list))
        for k in scen:
            w(f"| {k} | " + " | ".join(_pct(a["datasets"][ds]["process"]["drift"].get(k, {}).get("either"))
                                       for ds in ds_list) + " |")
    w("")
    w("### Release gates\n")
    w("Decisions over all screening seeds and datasets. A correct decision promotes a challenger that is not truly "
      "worse and holds one that is (truly worse: test cost significantly higher by paired bootstrap, or the realistic "
      "attacker moving more than 5 points more fraud value). Strict: promote only if the upper bound of the gate "
      "cost increase is within 10% of the champion's cost; lenient: hold only if the increase is significant; both "
      "also require the red-team catch rate within 5 points of the champion's unless marked clean metrics only.\n")
    w("| Challenger | Decisions | Truly worse | Strict gate: promoted / correct | Strict, clean metrics only | "
      "Lenient gate | Lenient, clean metrics only |")
    w("|---|---|---|---|---|---|---|")
    agg = {}
    for rec in a["datasets"].values():
        for k, v in rec["process"].get("gates", {}).items():
            if k == "errors":
                continue
            g = agg.setdefault(k, dict.fromkeys(v, 0))
            for kk, vv in v.items():
                g[kk] += vv
    for k, g in agg.items():
        cells = [f"{g[r]} / {g['correct_' + r]}" for r in ("promoted", "promoted_clean_only", "promoted_lenient",
                                                             "promoted_lenient_clean_only")]
        w(f"| {k} | {g['decisions']} | {g['truly_worse']} | " + " | ".join(cells) + " |")
    w("")


def write_ablation(a: dict, path: Path):
    L = []
    w = L.append
    w("# Defense ablation report\n")
    w("Generated by `fraud-defense report` from run `" + a["run"] + "`. Companion to `docs/defense_comparison.md`.\n")
    w("## Design\n")
    runs, X = design.factorial()
    w(f"Screening used a 2^(9-3) fraction: {len(runs)} runs of the nine decision-time factors, resolution "
      f"{design.resolution()}. Generators: " + ", ".join(
          f"{f} = {'−' if s < 0 else ''}{''.join(word)}" for f, (s, word) in design.GENERATORS.items())
      + ". Main effects are not aliased with any two-factor interaction. Aliased interaction pairs: "
      + ", ".join(sorted({" = ".join(sorted(["".join(sorted(e)), "".join(sorted(al))]))
                          for e in design.effects() if len(e) == 2 for al in design.aliases(e) if len(al) == 2}))
      + "; every other two-factor interaction is clear. Factors: "
      + ", ".join(f"{f} {TITLE[f].lower()}" for f in system.FACTORS) + ".\n")
    w("An effect is the mean cost per 1,000 transactions with the factor on minus with it off, averaged over the "
      "other factors (negative is better). For a pair, *alone* is the effect of one factor with the other off, "
      "*both* is both on against both off. A pair is called *redundant* when each helps alone, the interaction is "
      "significantly positive (Holm across the 36 pairs) and both together are not better than the better one "
      "alone; *harmful* when both together are significantly worse than the better one alone; *synergistic* when the "
      "interaction is significantly negative.\n")
    for ds, rec in a["datasets"].items():
        s2 = rec["stage2"]
        w(f"## {_dataset_title(ds)}\n")
        w("### Main effects\n")
        w("| Factor | " + " | ".join(attacks.THREATS[t].title for t in THREATS) + " |")
        w("|---|" + "---|" * len(THREATS))
        for f in system.FACTORS:
            cells = []
            for t in THREATS:
                e = s2[t]["effects"][f]
                cells.append(f"{_ci(e, 2)} {MARK[e['verdict']]}")
            w(f"| {TITLE[f]} | " + " | ".join(cells) + " |")
        w("")
        w("### Interactions that matter\n")
        found = False
        w("| Threat | Pair | Kind | First alone | Second alone | Both | Both minus better alone | Interaction | "
          "Aliased with |")
        w("|---|---|---|---|---|---|---|---|---|")
        for t in THREATS:
            for k, pr in s2[t]["pairs"].items():
                if not pr["kind"]:
                    continue
                found = True
                al = ", ".join(pr["interaction"]["aliases"]) or "clear"
                w(f"| {attacks.THREATS[t].title} | {TITLE[k[0]]} × {TITLE[k[1]]} | {pr['kind']} | "
                  f"{_ci(pr['f_alone'], 2)} | {_ci(pr['g_alone'], 2)} | {_ci(pr['both'], 2)} | "
                  f"{_ci(pr['both_minus_best_alone'], 2)} | {_ci(pr['interaction'], 2)} | {al} |")
        if not found:
            w("| – | none | | | | | | | |")
        w("")
        s3 = rec.get("stage3")
        if s3:
            w("### Leave-one-out ablation of the full stack (confirmation seeds)\n")
            w("Full stack minus the stack without the factor: the factor's contribution when everything else is on "
              "(negative: the factor lowers cost; Holm across the nine).\n")
            w("| Factor | " + " | ".join(attacks.THREATS[t].title for t in THREATS) + " |")
            w("|---|" + "---|" * len(THREATS))
            for f in system.FACTORS:
                cells = []
                for t in THREATS:
                    ab = s3["threats"][t].get("ablation", {}).get(f)
                    cells.append("–" if not ab else f"{_ci(ab['cost'], 2)} {MARK[ab['verdict']]}")
                w(f"| {TITLE[f]} | " + " | ".join(cells) + " |")
            w("")
            w("### Confirmation of selected systems\n")
            w("Cost per 1,000 minus the baseline's, confirmation seeds (Holm across the systems in each column).\n")
            names = [n for n in s3["targets"] if not n.startswith("full minus")]
            w("| System | Factors | " + " | ".join(attacks.THREATS[t].title for t in THREATS) + " |")
            w("|---|---|" + "---|" * len(THREATS))
            w("| baseline (cost) | – | " + " | ".join(_f(s3["threats"][t]["baseline"]["abs"]["cost"], 2)
                                                    for t in THREATS) + " |")
            for n in names:
                cells = []
                for t in THREATS:
                    r = s3["threats"][t]["systems"].get(n)
                    cells.append("–" if not r else f"{_ci(r['diff']['cost'], 2)} {MARK[r['verdict']['cost']]}")
                w(f"| {n} | {s3['targets'][n]} | " + " | ".join(cells) + " |")
            w("")
        u = rec.get("usage", {})
        if u:
            w("### What the attackers did against the baseline\n")
            w("Share of attacked frauds whose chosen plan used each action.\n")
            w("| Threat | Actions |\n|---|---|")
            for t, acts in u.items():
                w(f"| {attacks.THREATS[t].title} | " + ", ".join(f"{k} {v:.0%}" for k, v in list(acts.items())[:8])
                  + " |")
            w("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


def write_all(run_dir: Path, docs_dir: Path, config_path: Path | None = None) -> dict:
    a = analyse(run_dir, config_path)
    (Path(run_dir) / "analysis.json").write_text(json.dumps(a, indent=1, default=_np))
    write_comparison(a, Path(docs_dir) / "defense_comparison.md")
    write_ablation(a, Path(docs_dir) / "defense_ablation_report.md")
    return a


def _np(o):
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple | set | frozenset):
        return list(o)
    raise TypeError(type(o))
