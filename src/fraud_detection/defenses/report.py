"""Unified report generator: docs/defense_comparison.md, docs/defense_ablation_report.md and analysis.json.

Every number comes from the per-row outcomes the runner stored; every verdict from a paired bootstrap interval
(`stats`), Holm-corrected within its family and, where several seeds were run, required to have the same sign on
every seed. Conclusions are computed by fixed rules stated next to them, never written by hand, so rerunning the
experiment rewrites them.
"""

import json
from pathlib import Path

import numpy as np

from fraud_detection.defenses import attacks, design, registry, stats, system
from fraud_detection.defenses.runner import DEFAULTS, _merge, load_config

THREATS = list(attacks.THREATS)
ATTACKS = [t for t in THREATS if t != "none" and not attacks.THREATS[t].bound]
SCENARIOS = ("later_half", "prevalence", "prevalence_down", "amount_shift")
SCENARIO_TITLE = {"later_half": "Later half", "prevalence": "Fraud rate ×3", "prevalence_down": "Fraud rate ÷3",
                  "amount_shift": "Amounts +50%"}
FULL = system.code(frozenset(system.FACTORS))
TITLE = {f: registry.BY_FACTOR[f].title for f in system.FACTORS}
SINGLES = {f: (system.code(design.single(f)), system.code(design.reference(f))) for f in system.FACTORS}
CONTROLS = {"recency control (threshold tuned on the calibration partition)": ("c", "-"),
            "adversarial training, red team lacking one lever": ("a", "-"),
            "  ... minus adversarial training with the full red team": ("a", "A")}
MARK = {"helps": "✓", "hurts": "✗", "no measurable effect": "·", "inconsistent across seeds": "~"}
SHORT = {"none": "no attack", "non_adaptive": "non-adaptive", "defense_aware": "defense-aware",
         "unaware": "unaware adaptive", "limited_budget": "limited-budget adaptive", "realistic": "realistic adaptive",
         "adaptive": "unconstrained adaptive", "whitebox": "white-box bound"}  # comma-free names for tables and prose
INERT_GAP = 0.02  # white-box minus clean value moved below this: the attack surface cannot move value (ULB)


# ------------------------------------------------------------------------------------------------ comparisons
def _verdict(s: dict, seed_diffs: list[float], lower_is_better: bool) -> str:
    """A significant difference counts only if every seed points the same way."""
    v = stats.verdict(s, lower_is_better)
    if v in ("helps", "hurts") and len(seed_diffs) > 1:
        sign = np.sign(s["point"])
        if not all(np.sign(d) == sign for d in seed_diffs):
            return "inconsistent across seeds"
    return v


def _compare(cells, rep, pts, targets: dict) -> dict:
    """Each target (cell, reference) as a paired difference on every metric; Holm within each metric across the
    distinct pairs of the family."""
    rows = {}
    for name, (c, ref) in targets.items():
        if c not in cells or ref not in cells:
            continue
        i, j = cells.index(c), cells.index(ref)
        rel = (rep["cost"][:, i] - rep["cost"][:, j]) / np.maximum(rep["cost"][:, j], 1e-12) * 100
        rows[name] = {"cell": c, "ref": ref,
                      "abs": {m: float(rep[m][0, i]) for m in stats.METRICS},
                      "ref_abs": {m: float(rep[m][0, j]) for m in stats.METRICS},
                      "diff": {m: stats.summarise(rep[m][:, i] - rep[m][:, j]) for m in stats.METRICS},
                      "seed_diff": {m: (pts[m][:, i] - pts[m][:, j]).tolist() for m in stats.METRICS},
                      "cost_rel": stats.summarise(rel)}
    pairs = list(dict.fromkeys((r["cell"], r["ref"]) for r in rows.values()))
    for m in stats.METRICS:
        first = [next(r for r in rows.values() if (r["cell"], r["ref"]) == k)["diff"][m]["p"] for k in pairs]
        adj = dict(zip(pairs, stats.holm(first), strict=True)) if pairs else {}
        for r in rows.values():
            r["diff"][m]["p_holm"] = adj[(r["cell"], r["ref"])]
            r.setdefault("verdict", {})[m] = _verdict(r["diff"][m], r["seed_diff"][m], stats.LOWER_IS_BETTER[m])
        if m == "cost":
            for r in rows.values():
                r["cost_rel"]["p_holm"] = r["diff"]["cost"]["p_holm"]
    return rows


def _absolute(cells, rep, c) -> dict:
    i = cells.index(c)
    return {m: {"point": float(rep[m][0, i]), "ci95": stats.summarise(rep[m][:, i])["ci95"]} for m in stats.METRICS}


def _block(cells, rep, pts, targets) -> dict:
    b, a = "-", stats.ALLOW_ALL
    allow_vs_base = {m: stats.summarise(rep[m][:, cells.index(a)] - rep[m][:, cells.index(b)])
                     for m in stats.METRICS}
    return {"baseline": _absolute(cells, rep, b), "allow_all": _absolute(cells, rep, a),
            "allow_minus_baseline": allow_vs_base, "rows": _compare(cells, rep, pts, targets)}


def stage1(seeds, cfg, B) -> dict:
    """Each defense alone (and the controls), on every seed: the singles are pre-specified, so confirmation seeds
    add power without selection."""
    targets = {**SINGLES, **CONTROLS}
    out = {"threats": {}, "scenarios": {}}
    for th in THREATS:
        cells, rep, pts = stats.pooled(seeds, cfg, B, th)
        out["threats"][th] = _block(cells, rep, pts, targets)
    for sc in SCENARIOS:
        cells, rep, pts = stats.pooled(seeds, cfg, B, "none", scenario=sc)
        out["scenarios"][sc] = _block(cells, rep, pts, targets)
    return out


def _pair_table(C: np.ndarray, X: np.ndarray, f: str, g: str) -> dict:
    xf, xg = X[:, system.FACTORS.index(f)], X[:, system.FACTORS.index(g)]
    return {(a, b): C[:, (xf == a) & (xg == b)].mean(axis=1) for a in (-1, 1) for b in (-1, 1)}


def classify_pair(f_alone: dict, g_alone: dict, both_minus_f: dict, both_minus_g: dict, interaction: dict) -> str:
    """Labels need a Holm-significant interaction and comparisons with both singles (lower cost is better):
    - redundant: each factor alone lowers cost, the interaction is positive, and adding one to the other gains
      nothing significant;
    - harmful combination: the interaction is positive and both together cost significantly more than one of the
      factors alone, while neither factor alone significantly raises cost;
    - synergistic: the interaction is negative and both together cost significantly less than either alone."""
    sig = interaction["p_holm"] < 0.05
    if not sig:
        return ""
    lo = lambda s: s["ci95"][0]  # noqa: E731
    hi = lambda s: s["ci95"][1]  # noqa: E731
    if interaction["point"] > 0:
        if hi(f_alone) < 0 and hi(g_alone) < 0 and (hi(both_minus_f) >= 0 or hi(both_minus_g) >= 0):
            return "redundant"
        if (lo(both_minus_f) > 0 or lo(both_minus_g) > 0) and lo(f_alone) <= 0 and lo(g_alone) <= 0:
            return "harmful combination"
    elif hi(both_minus_f) < 0 and hi(both_minus_g) < 0:
        return "synergistic"
    return ""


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
            effects[key] = stats.summarise(C @ design.contrast(X, e))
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
            fa, ga, both = t[(1, -1)] - none, t[(-1, 1)] - none, t[(1, 1)] - none
            rec = {"f_alone": stats.summarise(fa), "g_alone": stats.summarise(ga), "both": stats.summarise(both),
                   "both_minus_f": stats.summarise(both - fa), "both_minus_g": stats.summarise(both - ga),
                   "interaction": effects[k]}
            rec["kind"] = classify_pair(rec["f_alone"], rec["g_alone"], rec["both_minus_f"], rec["both_minus_g"],
                                        effects[k])
            pairs[k] = rec
        out[th] = {"effects": effects, "pairs": pairs, "run_cost": {c: float(C[0, j]) for j, c in enumerate(codes)}}
    return out


def stage3(confirm, cfg, B, sel: dict, ds: str, in_sample: bool) -> dict:
    """Pre-specified systems and the systems selected on screening seeds, on confirmation seeds. Nothing is
    re-selected here: the best combination is the one screening chose, measured on new data."""
    targets = {"full stack": (FULL, "-")}
    for f in system.FACTORS:
        targets[f"full stack without {TITLE[f].lower()}"] = (system.code(frozenset(system.FACTORS) - {f}), "-")
    rec = sel.get("per_dataset", {}).get(ds, {})
    for th in stats.SELECTION_THREATS:
        r = rec.get(th)
        if not r:
            continue
        targets[f"best single ({th})"] = (r["best_single"], "-")
        targets[f"best screened run ({th})"] = (r["best_run"], "-")
        targets[f"minimal combination ({th})"] = (r["minimal"], "-")
    for th, c in sel.get("global_minimal", {}).items():
        targets[f"cross-dataset minimal ({th})"] = (c, "-")
    targets = {k: v for k, v in targets.items() if v[0] != "-"}
    confirmatory = {}
    for th in stats.SELECTION_THREATS:
        r = rec.get(th)
        if r and r["best_run"] != r["best_single"]:
            confirmatory[f"best screened run minus best single ({th})"] = (r["best_run"], r["best_single"])
        if r and r["minimal"] != "-":
            confirmatory[f"minimal combination minus full stack ({th})"] = (r["minimal"], FULL)
    out = {"targets": {k: v[0] for k, v in targets.items()}, "in_sample": in_sample, "threats": {}}
    for th in THREATS:
        cells, rep, pts = stats.pooled(confirm, cfg, B, th)
        res = _block(cells, rep, pts, targets)
        res["confirmatory"] = _compare(cells, rep, pts, confirmatory)
        abl = {f: (FULL, system.code(frozenset(system.FACTORS) - {f})) for f in system.FACTORS}
        res["ablation"] = _compare(cells, rep, pts, abl)
        out["threats"][th] = res
    return out


# ------------------------------------------------------------------------------------------------ process layer
def _vals(exps, path):
    vals = []
    for e in exps:
        v = e
        for p in path:
            v = v.get(p) if isinstance(v, dict) else None
        vals.append(float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None)
    return [v for v in vals if v is not None and np.isfinite(v)]


def _spread(exps, path) -> dict | None:
    v = _vals(exps, path)
    return {"mean": float(np.mean(v)), "min": float(min(v)), "max": float(max(v)), "n": len(v)} if v else None


def _wilson(k: float, n: float) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    z, p = 1.96, k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(max(0.0, c - h)), float(min(1.0, c + h))]


def process_summary(seeds) -> dict:
    exps = [s.meta.get("process", {}) for s in seeds if s.phase == "screen"]
    exps = [e for e in exps if e]
    out = {"seeds": len(exps)}
    if not exps:
        return out
    pm = ("cost_per_1000", "recall", "legit_blocked_per_1000", "plan_success", "adaptive_success", "poison_removed",
          "legit_removed")
    rows = ("clean", "poisoned", "poisoned+cleaning", "poisoned+reference_cleaning", "adaptive_poisoned",
            "adaptive_poisoned+cleaning", "adaptive_poisoned+reference_cleaning")
    out["poisoning"] = {kind: {**{r: {m: _spread(exps, ("poisoning", kind, r, m)) for m in pm} for r in rows},
                               "poison_rows": _spread(exps, ("poisoning", kind, "poison_rows")),
                               "adaptive_poison_rows": _spread(exps, ("poisoning", kind, "adaptive_poison_rows")),
                               "above_reference_cut": _spread(exps, ("poisoning", kind,
                                                                     "poison_scored_above_reference_cut"))}
                        for kind in ("unreported", "evasion")}
    out["poisoning"]["errors"] = [e["poisoning"]["error"] for e in exps if "error" in e.get("poisoning", {})]
    am = ("cost_per_1000", "recall", "replay_success", "adaptive_success", "frauds_found_by_audit")
    rates = [k for k in exps[0].get("audits", {}) if k.startswith("report_")]
    out["audits"] = {rate: {r: {m: _spread(exps, ("audits", rate, r, m)) for m in am}
                            for r in ("deployed", "no_audit", "random_audit", "targeted_audit", "oracle")}
                     for rate in rates}
    out["audits"]["errors"] = [e["audits"]["error"] for e in exps if "error" in e.get("audits", {})]
    d0 = next((e["drift"] for e in exps if "error" not in e.get("drift", {"error": 1})), {})
    scen = [k for k, v in d0.items() if isinstance(v, dict) and "either" in v]
    out["drift"] = {}
    for k in scen:
        recs = [e["drift"][k] for e in exps if k in e.get("drift", {})]
        n = sum(r["n"] for r in recs)
        hits = sum(r["either"] * r["n"] for r in recs)
        out["drift"][k] = {"either": hits / max(n, 1), "ci95": _wilson(hits, n), "n": n,
                           "excess": _spread(exps, ("drift", k, "excess_over_clean_later"))}
    out["drift"]["errors"] = [e["drift"]["error"] for e in exps if "error" in e.get("drift", {})]
    g0 = next((e["gates"] for e in exps if "error" not in e.get("gates", {"error": 1})), {})
    chall = [k for k, v in g0.items() if isinstance(v, dict) and "promoted" in v]
    out["gates"] = {}
    for k in chall:
        recs = [e["gates"][k] for e in exps if k in e.get("gates", {})]
        g = {"decisions": len(recs), "truly_worse": sum(r["truly_worse"] for r in recs)}
        for rule in ("promoted", "promoted_clean_only", "promoted_lenient", "promoted_lenient_clean_only"):
            g[rule] = sum(r[rule] for r in recs)
            g["correct_" + rule] = sum(r[rule] != r["truly_worse"] for r in recs)
        out["gates"][k] = g
    out["gates"]["errors"] = [e["gates"]["error"] for e in exps if "error" in e.get("gates", {})]
    out["gate_catch"] = {"scripted": _spread(exps, ("gates", "champion", "gate_redteam_catch")),
                         "adaptive": _spread(exps, ("gates", "champion", "gate_adaptive_catch"))}
    return out


# ------------------------------------------------------------------------------------------------ diagnostics
def _mean(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    return float(np.mean(xs)) if xs else None


def diagnostics(seeds) -> dict:
    def avg(fn):
        vals = []
        for s in seeds:
            try:
                vals.append(fn(s.meta))
            except (KeyError, TypeError):
                pass
        return _mean(vals)

    m0 = seeds[0].meta
    out = {"seeds": {"screen": sorted(s.seed for s in seeds if s.phase == "screen"),
                     "confirm": sorted(s.seed for s in seeds if s.phase == "confirm")},
           "rows": avg(lambda m: m["rows"]), "test_legit": avg(lambda m: m["n_legit"]),
           "test_frauds": avg(lambda m: m["n_fraud_total"]), "attacked_frauds": avg(lambda m: m["n_fraud_sub"]),
           "grid_plans": len(m0["grid"]["plans"]), "grid_rows": avg(lambda m: m["grid"]["rows"]),
           "seconds": avg(lambda m: m["seconds"]), "models": {}, "latency": {},
           "holdout_lever": m0.get("fit", {}).get("def", {}).get("holdout", {}).get("lever")}
    for v in ("A0R0", "A1R0", "A0R1", "A1R1", "AaR0"):
        out["models"][v] = {k: avg(lambda m, v=v, k=k: m["models"][v][k]) for k in
                            ("pr_auc", "surrogate_pr_auc", "surrogate_spearman", "brier_raw", "brier_cal",
                             "n_adversarial")}
    for v in ("A0R0", "A0R1"):
        out["latency"][v] = {k: avg(lambda m, v=v, k=k: m["latency_ms_per_1000"][v][k])
                             for k in ("model", "ensemble", "ood")}
    out["latency"]["features"] = avg(lambda m: m["latency_ms_per_1000"]["features"])
    out["latency"]["decision"] = avg(lambda m: m["latency_ms_per_1000"]["decision_per_cell_ms_per_1000"])
    out["fit_seconds"] = {
        "base": avg(lambda m: m["fit"]["def"]["R0"]["fit_seconds"]["A0"]["base"]),
        "members": avg(lambda m: m["fit"]["def"]["R0"]["fit_seconds"]["A0"]["members"]),
        "ood": avg(lambda m: m["fit"]["def"]["R0"]["ood_seconds"]),
        "redteam": avg(lambda m: m["fit"]["def"]["R0"]["redteam_seconds"]),
        "adversarial_refit": avg(lambda m: m["fit"]["def"]["R0"]["fit_seconds"]["A1"]["base"])}
    out["redteam"] = {k: avg(lambda m, k=k: m["fit"]["def"]["R0"]["redteam"][k])
                      for k in ("frauds", "missed_clean", "evasions", "examples")}
    out["approximate"] = m0["dataset"] == "ulb_creditcard"
    return out


def threat_usage(seeds, threat: str, cell: str = "-") -> dict:
    """What the attacker did against a system: share of attacked frauds whose plan used each action."""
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


SENSITIVITY = {  # one-way changes of the cost assumptions, evaluated on stored outcomes (decisions stay as tuned)
    "as configured": {},
    "fraud cost 5": {"cost": {"fraud": 5.0}},
    "fraud cost 25": {"cost": {"fraud": 25.0}},
    "review cost 0.1": {"review": {"cost": 0.1}},
    "review cost 1.0": {"review": {"cost": 1.0}},
    "friction x2.5": {"review": {"friction": 0.5}, "stepup": {"friction": 0.25}},
}


def sensitivity(seeds, cfg, B, targets: dict[str, str], threat: str) -> dict:
    """Cheapest system among the baseline and `targets` under each cost setting (descriptive: chosen and measured on
    the same data). Attack choices do not depend on the defender's costs; thresholds stay as tuned."""
    out = {}
    for name, over in SENSITIVITY.items():
        c2 = _merge(cfg, over)
        cells, rep, _ = stats.pooled(seeds, c2, B, threat, metrics=("cost",))
        cand = {"baseline": "-", **{k: v for k, v in targets.items() if v in cells}}
        point = {k: rep["cost"][0, cells.index(v)] for k, v in cand.items()}
        best = min(point, key=point.get)
        d = stats.summarise(rep["cost"][:, cells.index(cand[best])] - rep["cost"][:, cells.index("-")])
        out[name] = {"best": best, "cell": cand[best], "cost": float(point[best]),
                     "baseline_cost": float(point["baseline"]), "vs_baseline": d}
    return out


def analyse(run_dir: Path, config_path: Path | None = None) -> dict:
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text()) if (run_dir / "manifest.json").exists() else {}
    by = stats.load_run(run_dir)
    if config_path:
        cfg = load_config(config_path)
    else:  # the configuration recorded with the outcomes, never silent defaults
        recorded = manifest.get("config") or next((s.meta["config"] for ss in by.values() for s in ss
                                                   if "config" in s.meta), None)
        if recorded is None:
            raise ValueError(f"{run_dir}: no recorded configuration; pass the config file explicitly")
        cfg = _merge(DEFAULTS, recorded)
        cfg["_raw"] = recorded
    B = int(cfg["bootstrap"])
    sel_path = run_dir / "selection.json"
    sel = json.loads(sel_path.read_text()) if sel_path.exists() else {}
    out = {"run": run_dir.name, "config": cfg.get("_raw", {}), "selection": sel, "datasets": {}}
    for ds, seeds in by.items():
        screen = [s for s in seeds if s.phase == "screen"]
        confirm = [s for s in seeds if s.phase == "confirm"]
        if not screen:
            continue
        s1 = stage1(seeds, cfg, B)
        base = s1["threats"]
        inert = base["whitebox"]["baseline"]["loss"]["point"] - base["none"]["baseline"]["loss"]["point"] < INERT_GAP
        rec = {"diagnostics": diagnostics(seeds), "fixed_data": stats.fixed_data(seeds), "attack_inert": bool(inert),
               "stage1": s1, "stage2": stage2(screen, cfg, B, THREATS), "process": process_summary(seeds),
               "usage": {th: threat_usage(screen, th) for th in THREATS if th != "none"}}
        if confirm:
            in_sample = bool({s.meta.get("test_hash") for s in screen} & {s.meta.get("test_hash") for s in confirm}
                             - {None})
            rec["stage3"] = stage3(confirm, cfg, B, sel, ds, in_sample)
            tg = {k: v for k, v in rec["stage3"]["targets"].items() if not k.startswith("full stack without")}
            rec["sensitivity"] = {th: sensitivity(confirm, cfg, min(B, 400), tg, th) for th in ("none", "realistic")}
            rec["usage_full"] = {th: threat_usage(confirm, th, FULL) for th in ("adaptive", "realistic")}
        out["datasets"][ds] = rec
    out["cards"] = cards(out)
    out["conclusions"] = conclusions(out)
    return out


# ------------------------------------------------------------------------------------------------ cards
def _count(out: dict, get, attack: bool = False) -> tuple[int, int, int]:
    """(helps, hurts, datasets counted) for a verdict getter; attack threats skip attack-inert datasets."""
    h = x = n = 0
    for rec in out["datasets"].values():
        if attack and rec["attack_inert"]:
            continue
        v = get(rec)
        if v is None:
            continue
        n += 1
        h += v == "helps"
        x += v == "hurts"
    return h, x, n


def _getter(f: str, where: str, key: str, metric: str = "cost"):
    def get(rec):
        r = rec["stage1"][where][key]["rows"].get(f)
        return None if r is None else r["verdict"][metric]
    return get


def cards(out: dict) -> dict:
    res = {}
    for f in system.FACTORS:
        m = {}
        for th in THREATS:
            m[f"cost_{th}"] = _count(out, _getter(f, "threats", th), attack=th != "none")
        for sc in SCENARIOS:
            m[f"cost_{sc}"] = _count(out, _getter(f, "scenarios", sc))
        for metric in ("catch", "legit_blocked", "friction", "loss"):
            m[f"{metric}_none"] = _count(out, _getter(f, "threats", "none", metric))
        per = {}
        for ds, rec in out["datasets"].items():
            per[ds] = {th: {k: rec["stage1"]["threats"][th]["rows"][f][k] for k in ("cost_rel", "diff", "verdict",
                                                                                     "abs", "ref_abs")}
                       for th in THREATS if f in rec["stage1"]["threats"][th]["rows"]}
        res[f] = {"defense": registry.BY_FACTOR[f].to_dict(), "measured": m, "per_dataset": per}
    return res


# ------------------------------------------------------------------------------------------------ conclusions
def conclusions(out: dict) -> dict:
    """Fixed rules, applied per threat over datasets (attack threats skip datasets where no attack moves value):
    - best defense for a threat: the single that helps (Holm-significant cost reduction, same sign on every seed)
      on the most datasets, ties broken by the mean relative cost change; none if no single helps anywhere;
    - no measurable benefit: helps on no dataset under any threat or shift;
    - unacceptable trade-off, per dataset: raises cost under the realistic attacker (worse under the threat it is
      meant for), or raises cost on clean traffic and lowers it under no attack threat, or blocks over 25% more
      legitimate transactions than its reference with no cost reduction on clean traffic in exchange;
    - priced trade-off, per dataset: raises cost on clean traffic but lowers it under at least one attack threat;
    - best combination, per dataset: the screened run selected on screening seeds under the realistic attacker,
      measured on confirmation seeds against the baseline and against the selected best single;
    - simplest model is better, per dataset and threat: the selected best combination does not significantly beat
      the baseline on confirmation seeds;
    - no better than doing nothing: the baseline's cost interval against allowing everything includes zero or is
      worse (under a saturating attack, blocking nothing costs about as much);
    - knowledge defeats it: helps against the unaware adaptive attacker but not against the same attacker that knows
      the defenses;
    - unresolved vulnerabilities: per dataset, the share of fraud value the adaptive attacker and the white-box
      bound still move against the best confirmed system.
    """
    best = {}
    for th in THREATS:
        scores = []
        for f in system.FACTORS:
            helps, rels = 0, []
            for rec in out["datasets"].values():
                if th != "none" and rec["attack_inert"]:
                    continue
                r = rec["stage1"]["threats"][th]["rows"].get(f)
                if r:
                    helps += r["verdict"]["cost"] == "helps"
                    rels.append(r["cost_rel"]["point"])
            scores.append((helps, -(_mean(rels) or 0), f))
        scores.sort(reverse=True)
        best[th] = {"defense": scores[0][2] if scores[0][0] > 0 else None, "datasets_helped": scores[0][0],
                    "ranking": [(f, h, -r) for h, r, f in scores]}
    never, tradeoff, priced, knowledge = [], [], [], []
    for f in system.FACTORS:
        any_help = any(blk["rows"].get(f, {}).get("verdict", {}).get("cost") == "helps"
                       for rec in out["datasets"].values()
                       for blk in [*rec["stage1"]["threats"].values(), *rec["stage1"]["scenarios"].values()])
        if not any_help:
            never.append(f)
        hurt, paid, fp, defeated = [], [], [], []
        for ds, rec in out["datasets"].items():
            st = rec["stage1"]["threats"]

            def vc(th, rec=rec, f=f):
                return rec["stage1"]["threats"][th]["rows"].get(f, {}).get("verdict", {}).get("cost")

            helps_attack = [th for th in ATTACKS if vc(th) == "helps"]
            if vc("realistic") == "hurts" or (vc("none") == "hurts" and not helps_attack):
                hurt.append(ds)
            elif vc("none") == "hurts":
                paid.append({"dataset": ds, "helps_under": helps_attack})
            r = st["none"]["rows"].get(f)
            if r and r["verdict"]["legit_blocked"] == "hurts" and r["verdict"]["cost"] != "helps" and \
                    r["diff"]["legit_blocked"]["point"] > 0.25 * max(r["ref_abs"]["legit_blocked"], 1e-9):
                fp.append(ds)
            if not rec["attack_inert"] and vc("unaware") == "helps" and vc("realistic") != "helps":
                defeated.append(ds)
        if hurt or fp:
            tradeoff.append({"defense": f, "cost_hurts_on": hurt, "more_false_blocks_on": fp})
        if paid:
            priced.append({"defense": f, "where": paid})
        if defeated:
            knowledge.append({"defense": f, "defeated_on": defeated})
    combos, simplest, vuln, doing_nothing = {}, {}, {}, {}
    sel = out.get("selection", {}).get("per_dataset", {})
    for ds, rec in out["datasets"].items():
        doing_nothing[ds] = [th for th in ATTACKS + ["none"]
                             if rec["stage1"]["threats"][th]["allow_minus_baseline"]["cost"]["ci95"][0] <= 0]
        s3 = rec.get("stage3")
        if not s3 or ds not in sel:
            continue
        simplest[ds] = {}
        for th in stats.SELECTION_THREATS:
            pick = sel[ds].get(th, {}).get("best_run")
            if pick == "-":  # screening found nothing better than the baseline itself
                simplest[ds][th] = True
                if th == "realistic":
                    combos[ds] = {"cell": "-", "best_single": sel[ds][th]["best_single"], "cost": None,
                                  "baseline_cost": None, "vs_baseline": None, "verdict": "baseline selected",
                                  "vs_best_single": None, "verdict_vs_single": None,
                                  "in_sample": bool(s3.get("in_sample"))}
                continue
            t = s3["threats"].get(th)
            row = next((r for n, r in t["rows"].items() if n.startswith("best screened run (") and r["cell"] == pick),
                       None) if t else None
            if row is None:
                continue
            simplest[ds][th] = row["verdict"]["cost"] != "helps"
            if th == "realistic":
                single = sel[ds][th]["best_single"]
                conf = t["confirmatory"].get("best screened run minus best single (realistic)")
                combos[ds] = {"cell": pick, "best_single": single, "cost": row["abs"]["cost"],
                              "baseline_cost": row["ref_abs"]["cost"], "vs_baseline": row["diff"]["cost"],
                              "verdict": row["verdict"]["cost"],
                              "vs_best_single": conf["diff"]["cost"] if conf else None,
                              "verdict_vs_single": conf["verdict"]["cost"] if conf else None,
                              "in_sample": bool(s3.get("in_sample"))}
                a, wb = s3["threats"]["adaptive"], s3["threats"]["whitebox"]
                ar = next((r for r in a["rows"].values() if r["cell"] == pick), None)
                wr = next((r for r in wb["rows"].values() if r["cell"] == pick), None)
                vuln[ds] = {"cell": pick, "adaptive_loss": ar["abs"]["loss"] if ar else None,
                            "adaptive_catch": ar["abs"]["catch"] if ar else None,
                            "whitebox_loss": wr["abs"]["loss"] if wr else None,
                            "baseline_adaptive_loss": a["baseline"]["loss"]["point"],
                            "baseline_whitebox_loss": wb["baseline"]["loss"]["point"],
                            "inert": rec["attack_inert"]}
    return {"best_defense_per_threat": best, "no_measurable_benefit": never, "unacceptable_tradeoffs": tradeoff,
            "priced_tradeoffs": priced, "defeated_by_knowledge": knowledge, "best_combination": combos,
            "simplest_is_best": simplest, "no_better_than_nothing": doing_nothing, "unresolved": vuln}


# ------------------------------------------------------------------------------------------------ markdown helpers
def _f(x, nd=1, signed=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    s = f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    return s.replace("-", "−")


def _ci(s, nd=1, signed=True, unit=""):
    if s is None:
        return "–"
    lo, hi = s["ci95"]
    return f"{_f(s['point'], nd, signed)}{unit} ({_f(lo, nd, signed)}, {_f(hi, nd, signed)})"


def _pct(x):
    return "–" if x is None else f"{100 * x:.0f}%"


def _cell_label(c: str) -> str:
    """Readable name of a system: written out up to three defenses, factor letters beyond (legend in Setup)."""
    if c in ("-", None):
        return "baseline"
    if c == stats.ALLOW_ALL:
        return "allow everything"
    if c == "c":
        return "recency control"
    if c == "a":
        return "adversarial training (lever held out)"
    if c == FULL:
        return "full stack"
    if len(c) == len(system.FACTORS) - 1 and all(ch in system.FACTORS for ch in c):
        missing = next(f for f in system.FACTORS if f not in c)
        return f"full stack without {TITLE[missing].lower()}"
    if len(c) <= 3:
        return " + ".join(TITLE[f].lower() for f in c)
    return "+".join(c)


LEGEND = ("Systems with more than three defenses are written as factor letters: " + ", ".join(
    f"{f} {TITLE[f].lower()}" for f in system.FACTORS) + ".")


def _dataset_title(ds: str) -> str:
    from fraud_detection.benchmark import registry as dreg

    spec = dreg.get(ds)
    return f"{spec.title} ({spec.nature})"


def _cfg(a):
    return _merge(DEFAULTS, a.get("config", {}))


# ------------------------------------------------------------------------------------------------ comparison report
def write_comparison(a: dict, path: Path):
    L = []
    w = L.append
    C = a["conclusions"]
    n_ds = len(a["datasets"])
    w("# Defense comparison\n")
    w("Generated by `fraud-defense report` from run `" + a["run"] + "`. Every number below is recomputed from the "
      "stored per-row outcomes; every verdict is a paired bootstrap interval, Holm-corrected within its family, and "
      "a verdict needs the same sign on every seed. The goal was to find out which defenses work, which fail, which "
      "are redundant and which only work under unrealistic assumptions, not to show that defenses work.\n")
    w("## Conclusions\n")
    w("Rules are fixed in `report.conclusions` and stated with each item. Attack counts leave out datasets where no "
      "attack can move value (" + (", ".join(ds for ds, r in a["datasets"].items() if r["attack_inert"]) or "none")
      + ").\n")
    w("**Best single defense per threat** (helps on the most datasets: significant cost reduction):\n")
    w("| Threat | Best defense | Datasets where it helps |\n|---|---|---|")
    for th in THREATS:
        b = C["best_defense_per_threat"][th]
        name = TITLE[b["defense"]] if b["defense"] else "none helps anywhere"
        counted = sum(1 for r in a["datasets"].values() if th == "none" or not r["attack_inert"])
        w(f"| {SHORT[th]} | {name} | {b['datasets_helped']} of {counted} |")
    w("")
    w("**Best combination** (the screened run that screening seeds selected under the realistic adaptive attacker, "
      "measured on confirmation seeds the selection never saw):\n")
    w("| Dataset | System | Cost per 1,000 | Baseline | Difference (95% CI) | Verdict | Against the best single "
      "| Verdict |")
    w("|---|---|---|---|---|---|---|---|")
    for ds, r in C["best_combination"].items():
        tag = " (in-sample)" if r["in_sample"] else ""
        w(f"| {ds}{tag} | {_cell_label(r['cell'])} | {_f(r['cost'], 2)} | {_f(r['baseline_cost'], 2)} | "
          f"{_ci(r['vs_baseline'], 2)} | {r['verdict']} | {_cell_label(r['best_single'])}: "
          f"{_ci(r['vs_best_single'], 2)} | {r['verdict_vs_single'] or '–'} |")
    w("")
    if any(r["in_sample"] for r in C["best_combination"].values()):
        w("*In-sample*: that dataset is one fixed file, so its confirmation seeds score the rows the selection was "
          "made on; its best combination is optimistic and is not a confirmed result.\n")
    w("**Is the simplest model better?** Per dataset and selection threat: *yes* when the selected best combination "
      "does not significantly beat the baseline on confirmation seeds.\n")
    w("| Dataset | " + " | ".join(SHORT[t] for t in stats.SELECTION_THREATS) + " |")
    w("|---|" + "---|" * len(stats.SELECTION_THREATS))
    for ds, rec in C["simplest_is_best"].items():
        w(f"| {ds} | " + " | ".join({True: "yes", False: "no"}.get(rec.get(t), "–") for t in stats.SELECTION_THREATS)
          + " |")
    w("")
    nn = {ds: v for ds, v in C["no_better_than_nothing"].items() if v}
    if nn:
        w("**No better than doing nothing:** where the baseline's cost is not significantly below allowing every "
          "transaction (attacks that move nearly all fraud value make every system's cost approach that of blocking "
          "nothing, so 'helps' there can mean 'blocks less'):\n")
        for ds, ths in nn.items():
            w(f"- {ds}: " + ", ".join(SHORT[t] for t in ths) + ".")
        w("")
    never = ", ".join(TITLE[f] for f in C["no_measurable_benefit"]) or "none"
    w(f"**No measurable benefit** (no significant cost reduction on any dataset under any threat or shift): "
      f"{never}.\n")
    if C["unacceptable_tradeoffs"]:
        w("**Unacceptable trade-offs** (on a dataset: raises cost under the realistic attacker, or on clean traffic "
          "with no reduction under any attack, or blocks over 25% more legitimate transactions with no cost reduction "
          "in exchange):\n")
        for t in C["unacceptable_tradeoffs"]:
            parts = []
            if t["cost_hurts_on"]:
                parts.append("raises cost with nothing in return on " + ", ".join(t["cost_hurts_on"]))
            if t["more_false_blocks_on"]:
                parts.append("blocks more legitimate transactions on " + ", ".join(t["more_false_blocks_on"]))
            w(f"- {TITLE[t['defense']]}: " + "; ".join(parts) + ".")
        w("")
    if C["priced_tradeoffs"]:
        w("**Priced trade-offs** (more expensive on clean traffic, cheaper under some attack; worth it only if that "
          "attack is expected):\n")
        for t in C["priced_tradeoffs"]:
            where = [f"{x['dataset']} (pays off under " + ", ".join(SHORT[h]
                                                                     for h in x["helps_under"]) + ")"
                     for x in t["where"]]
            w(f"- {TITLE[t['defense']]}: " + "; ".join(where) + ".")
        w("")
    if C["defeated_by_knowledge"]:
        w("**Defeated by knowledge** (helps against the adaptive attacker that does not know the defenses, but not "
          "against the same attacker that does):\n")
        for t in C["defeated_by_knowledge"]:
            w(f"- {TITLE[t['defense']]}: " + ", ".join(t["defeated_on"]) + ".")
        w("")
    w("**Unresolved vulnerabilities** (share of attacked fraud value still moved against the best combination; the "
      "white-box bound is what unlimited probing would reach):\n")
    w("| Dataset | Best combination | Adaptive: value moved | Adaptive: frauds stopped | White-box: value moved | "
      "Baseline, adaptive | Baseline, white-box |")
    w("|---|---|---|---|---|---|---|")
    for ds, v in C["unresolved"].items():
        tag = " (attack inert)" if v["inert"] else ""
        w(f"| {ds}{tag} | {_cell_label(v['cell'])} | {_pct(v['adaptive_loss'])} | {_pct(v['adaptive_catch'])} | "
          f"{_pct(v['whitebox_loss'])} | {_pct(v['baseline_adaptive_loss'])} | {_pct(v['baseline_whitebox_loss'])} |")
    w("")
    _controls_md(a, w)
    _setup(a, w)
    _effectiveness(a, w, n_ds)
    _cards_md(a, w, n_ds)
    _system_metrics(a, w)
    _sensitivity_md(a, w)
    _process_md(a, w)
    _limitations(a, w)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


def _controls_md(a, w):
    w("**Controls** (each a paired difference in cost per 1,000 on all seeds; negative is better):\n")
    w("| Dataset | Recency control vs baseline (clean) | Lever held out vs baseline (realistic) | Lever held out vs "
      "full red team (realistic) | Lever held out vs full red team (adaptive) |")
    w("|---|---|---|---|---|")
    keys = list(CONTROLS)
    for ds, rec in a["datasets"].items():
        t = rec["stage1"]["threats"]
        lever = rec["diagnostics"].get("holdout_lever") or "?"
        cells = [t["none"]["rows"].get(keys[0]), t["realistic"]["rows"].get(keys[1]), t["realistic"]["rows"].get(
            keys[2]), t["adaptive"]["rows"].get(keys[2])]
        w(f"| {ds} (held out: {lever}) | " + " | ".join(
            "–" if r is None else f"{_ci(r['diff']['cost'], 2)} {MARK[r['verdict']['cost']]}" for r in cells) + " |")
    w("")


def _setup(a, w):
    cfg = _cfg(a)
    w("## Setup\n")
    w("**Datasets.** Each dataset's nature follows `docs/dataset_provenance.md`; nothing synthetic is called real.\n")
    w("| Dataset | Rows | Test legit | Test frauds | Attacked frauds | Grid plans | Seeds (screen / confirm) | "
      "Baseline PR-AUC | Surrogate PR-AUC | Same data every seed |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for ds, rec in a["datasets"].items():
        d = rec["diagnostics"]
        w(f"| {_dataset_title(ds)} | {_f(d['rows'], 0)} | {_f(d['test_legit'], 0)} | {_f(d['test_frauds'], 0)} | "
          f"{_f(d['attacked_frauds'], 0)} | {d['grid_plans']} | {len(d['seeds']['screen'])} / "
          f"{len(d['seeds']['confirm'])} | {_f(d['models']['A0R0']['pr_auc'], 3)} | "
          f"{_f(d['models']['A0R0']['surrogate_pr_auc'], 3)} | {'yes' if rec['fixed_data'] else 'no'} |")
    w("")
    w(LEGEND + "\n")
    w("**Threat models** (the attacker knows the model family, feature transformations, threshold rules, defense "
      "mechanisms and monitoring logic, and does not know the training data, the defender's seeds, or individual "
      "review outcomes; it reproduces the defender's operating points on its own surrogate):\n")
    for th, t in attacks.THREATS.items():
        w(f"- **{t.title}** (`{th}`): {t.summary}")
    b, pr = cfg["budgets"], cfg["probes"]
    w(f"\nEffort budgets: small {b['small']}, realistic {b['realistic']} (a fresh mule account costs 0.3, each extra "
      "piece of a split 0.1, a 24-hour delay 0.05, a fabricated application field group 0.1 to 0.2). Probes (plans "
      f"tried on the live system before committing): limited budget {pr['limited_budget']}, unaware "
      f"{pr.get('unaware', pr['realistic'])}, realistic {pr['realistic']}, adaptive {pr['adaptive']}.\n")
    c, r, s = cfg["cost"], cfg["review"], cfg["stepup"]
    w(f"**Costs.** A fraud that goes through costs {c['fraud']} (scaled by the share of its value moved), a declined "
      f"legitimate transaction {c['false_block']}. Human review costs {r['cost']} per case plus {r['friction']} "
      f"friction per legitimate customer held, and stops {r['fraud_catch']:.0%} of deferred frauds while clearing "
      f"{r['legit_clear']:.0%} of deferred legitimate transactions. Without human review, deferred transactions get "
      f"an automated step-up challenge: cost {s['cost']}, friction {s['friction']}, stops {s['fraud_stop']:.0%} of "
      f"frauds, passes {s['legit_pass']:.0%} of legitimate customers. Deferral sources share a budget of "
      f"{cfg['budget']:.0%} of traffic, enforced on the traffic actually decided.\n")
    w("**Design.** Stage 1: each defense alone against every threat and shift, on all seeds (human review is the "
      "abstention band resolved by analysts, compared with the same band resolved by the step-up challenge). Stage 2: "
      "a 2^(9-2) resolution VI fractional factorial, 128 runs, for main effects and two-factor interactions "
      "(`docs/defense_ablation_report.md`). Stage 3: the baseline, the full stack, every leave-one-out ablation and "
      "the systems selected on screening seeds, on confirmation seeds. Intervals are 95% paired bootstrap intervals "
      "over test transactions and attacked frauds, averaged over seeds (seeds that share test rows share weights).\n")


def _effectiveness(a, w, n_ds):
    w("## Defense effectiveness\n")
    w("Change in total cost per 1,000 transactions against each defense's reference (the baseline, or for human "
      "review the same band without analysts), all seeds: percent change (95% CI), ✓ significant reduction, ✗ "
      "significant increase, ~ significant but not on every seed, · no measurable effect (Holm across the defenses in "
      "each column). Negative is better. The allow-everything row is the cost of blocking and reviewing nothing.\n")
    for ds, rec in a["datasets"].items():
        s1 = rec["stage1"]["threats"]
        w(f"### {_dataset_title(ds)}\n")
        if rec["diagnostics"].get("approximate"):
            w("Approximation: only the amount can be attacked on this dataset (PCA components held fixed).\n")
        if rec["attack_inert"]:
            w("No attack moves more value than the clean fraud here, so every attack column repeats the clean one; "
              "this dataset is left out of all attack counts.\n")
        w("| Defense | " + " | ".join(SHORT[t] for t in THREATS) + " |")
        w("|---|" + "---|" * len(THREATS))
        w("| Baseline cost per 1,000 | " + " | ".join(_f(s1[t]["baseline"]["cost"]["point"], 2) for t in THREATS)
          + " |")
        w("| Allow everything | " + " | ".join(_f(s1[t]["allow_all"]["cost"]["point"], 2) for t in THREATS) + " |")
        for f in system.FACTORS:
            cells = []
            for t in THREATS:
                r = s1[t]["rows"].get(f)
                cells.append("–" if not r else f"{_ci(r['cost_rel'], 0, unit='%')} {MARK[r['verdict']['cost']]}")
            w(f"| {TITLE[f]} | " + " | ".join(cells) + " |")
        w("")
        w("Fraud value stopped, change in percentage points against the reference (positive is better):\n")
        w("| Defense | " + " | ".join(SHORT[t] for t in THREATS) + " |")
        w("|---|" + "---|" * len(THREATS))
        w("| Baseline: value stopped | " + " | ".join(_pct(1 - s1[t]["baseline"]["loss"]["point"]) for t in THREATS)
          + " |")
        for f in system.FACTORS:
            cells = []
            for t in THREATS:
                r = s1[t]["rows"].get(f)
                if not r:
                    cells.append("–")
                    continue
                d = r["diff"]["loss"]
                stop = {"point": -100 * d["point"], "ci95": [-100 * d["ci95"][1], -100 * d["ci95"][0]]}
                cells.append(_ci(stop, 1))
            w(f"| {TITLE[f]} | " + " | ".join(cells) + " |")
        w("")
        sc = rec["stage1"]["scenarios"]
        w("Under distribution shift (no attack): the later half of the test window, the fraud rate tripled or cut to a "
          "third, amounts inflated 50% in the test window.\n")
        w("| Defense | " + " | ".join(SCENARIO_TITLE[k] for k in SCENARIOS) + " |\n|---|" + "---|" * len(SCENARIOS))
        w("| Baseline cost per 1,000 | " + " | ".join(_f(sc[k]["baseline"]["cost"]["point"], 2) for k in SCENARIOS)
          + " |")
        for f in system.FACTORS:
            cells = []
            for k in SCENARIOS:
                r = sc[k]["rows"].get(f)
                cells.append("–" if not r else f"{_ci(r['cost_rel'], 0, unit='%')} {MARK[r['verdict']['cost']]}")
            w(f"| {TITLE[f]} | " + " | ".join(cells) + " |")
        w("")
    w("### Across datasets\n")
    w("Datasets where the defense alone significantly reduces (✓) or increases (✗) cost, out of those counted.\n")
    w("| Defense | " + " | ".join(SHORT[t] for t in THREATS) + " | "
      + " | ".join(SCENARIO_TITLE[k] for k in SCENARIOS) + " |")
    w("|---|" + "---|" * (len(THREATS) + len(SCENARIOS)))
    for f in system.FACTORS:
        m = a["cards"][f]["measured"]
        cells = [f"{m[f'cost_{t}'][0]}✓ {m[f'cost_{t}'][1]}✗ / {m[f'cost_{t}'][2]}" for t in THREATS]
        cells += [f"{m[f'cost_{k}'][0]}✓ {m[f'cost_{k}'][1]}✗ / {m[f'cost_{k}'][2]}" for k in SCENARIOS]
        w(f"| {TITLE[f]} | " + " | ".join(cells) + " |")
    w("")


def _cards_md(a, w, n_ds):
    w("## The twelve questions, per defense\n")
    w("Questions 1 to 4 come from the defense's design (`defenses/registry.py`); 5 to 12 are measured. Counts are "
      "datasets where the effect is significant, out of datasets counted (attack questions skip attack-inert "
      "datasets).\n")
    lat = {ds: rec["diagnostics"]["latency"] for ds, rec in a["datasets"].items()}
    fit = {ds: rec["diagnostics"]["fit_seconds"] for ds, rec in a["datasets"].items()}
    for f in system.FACTORS:
        c = a["cards"][f]
        d, m = c["defense"], c["measured"]
        ref = " (against the same band resolved by step-up challenges)" if f == "H" else ""
        w(f"### {d['title']}\n")
        w(f"1. **Threat.** {d['threat']}")
        w(f"2. **Assumptions.** {d['assumptions']}")
        w(f"3. **Information.** {d['information']}")
        w(f"4. **Available at inference?** {d['at_inference']}")
        w(f"5. **Latency.** {_latency_text(f, lat)}")
        w(f"6. **Operational cost.** {_opcost_text(f, a, fit)}")
        w(f"7. **False positives.** Legitimate transactions blocked on clean traffic{ref}: significantly fewer on "
          f"{m['legit_blocked_none'][0]}, more on {m['legit_blocked_none'][1]} of {m['legit_blocked_none'][2]}; "
          f"customers held for review or challenge: more on {m['friction_none'][1]}. "
          f"{_range_text(c, 'none', 'legit_blocked', 2)}")
        w(f"8. **Recall.** Frauds stopped on clean traffic: more on {m['catch_none'][0]}, fewer on "
          f"{m['catch_none'][1]} of {m['catch_none'][2]}. {_range_text(c, 'none', 'catch', 1, pct=True)}")
        w(f"9. **Adaptive adversary.** Cost reduction under the realistic adaptive attacker on "
          f"{m['cost_realistic'][0]} of {m['cost_realistic'][2]}, under the unconstrained adaptive attacker on "
          f"{m['cost_adaptive'][0]} of {m['cost_adaptive'][2]} (clean traffic: {m['cost_none'][0]} of "
          f"{m['cost_none'][2]}).")
        w(f"10. **Multiple datasets.** On clean traffic it helps on {m['cost_none'][0]} and hurts on "
          f"{m['cost_none'][1]} of {m['cost_none'][2]} datasets.")
        w("11. **Distribution shift.** Helps on " + ", ".join(
            f"{m[f'cost_{k}'][0]} ({SCENARIO_TITLE[k].lower()})" for k in SCENARIOS) + "; hurts on " + ", ".join(
            f"{m[f'cost_{k}'][1]}" for k in SCENARIOS) + " respectively.")
        w(f"12. **Attacker knows the defense.** Helps against the adaptive attacker that does not know the defenses "
          f"on {m['cost_unaware'][0]} of {m['cost_unaware'][2]}, against the same attacker that knows them on "
          f"{m['cost_realistic'][0]} of {m['cost_realistic'][2]} (non-adaptive playbook: {m['cost_non_adaptive'][0]}"
          f"; defense-aware single plan: {m['cost_defense_aware'][0]}).\n")
    for d in registry.PROCESS:
        w(f"### {d.title}\n")
        w(f"1. **Threat.** {d.threat}")
        w(f"2. **Assumptions.** {d.assumptions}")
        w(f"3. **Information.** {d.information}")
        w(f"4. **Available at inference?** {d.at_inference}")
        w("5-12. Measured in its own experiment; see [Process-layer defenses](#process-layer-defenses).\n")


def _latency_text(f, lat):
    def avg(v, k):
        return _mean([x[v][k] for x in lat.values()])

    if f == "E":
        return (f"Five extra model evaluations: about {_f(avg('A0R0', 'ensemble'), 1)} ms per 1,000 transactions "
                f"against {_f(avg('A0R0', 'model'), 1)} ms for the model (mean over datasets, single thread, loaded "
                "machine).")
    if f == "O":
        return f"One isolation-forest evaluation: about {_f(avg('A0R0', 'ood'), 1)} ms per 1,000 transactions."
    if f == "A":
        return "None at inference (same model size)."
    if f == "R":
        return (f"Model {_f(avg('A0R1', 'model'), 1)} ms per 1,000 (robust variant) against "
                f"{_f(avg('A0R0', 'model'), 1)} ms; the extra aggregates use the same history store.")
    if f == "H":
        return "Minutes to hours for the deferred transactions (analyst queue); none for the rest."
    return "Negligible: a lookup or comparison per transaction."


def _opcost_text(f, a, fit):
    def avg(k):
        return _mean([v[k] for v in fit.values()])

    defer = [rec["stage1"]["threats"]["none"]["rows"][f]["abs"]["deferred"]
             for rec in a["datasets"].values() if f in rec["stage1"]["threats"]["none"]["rows"]]
    review = f" Deferrals on clean traffic: {_f(_mean(defer), 1)} per 1,000 transactions on average." if defer else ""
    if f == "A":
        return (f"Training: red-team search {_f(avg('redteam'), 0)} s and a refit {_f(avg('adversarial_refit'), 0)} s "
                f"per model (base fit {_f(avg('base'), 0)} s).{review}")
    if f == "E":
        return f"Training: {_f(avg('members'), 0)} s for the members (base fit {_f(avg('base'), 0)} s).{review}"
    if f == "O":
        return f"Training: {_f(avg('ood'), 1)} s for the isolation forest.{review}"
    if f == "H":
        return "Analyst time for every deferred transaction (in the system cost)." + review
    return "None beyond the decision layer." + review


def _range_text(c, th, metric, nd, pct=False):
    vals = []
    for ds, row in c["per_dataset"].items():
        if th in row:
            s = row[th]["diff"][metric]
            scale = 100 if pct else 1
            vals.append(f"{ds} {_f(s['point'] * scale, nd, True)}{' pp' if pct else ''}")
    return ("Change by dataset: " + ", ".join(vals) + ".") if vals else ""


def _system_metrics(a, w):
    w("## System metrics\n")
    w("Confirmation seeds. Per 1,000 transactions unless marked; *stopped* and *value moved* are shares of "
      "attacked frauds.\n")
    cfg = _cfg(a)
    for ds, rec in a["datasets"].items():
        s3 = rec.get("stage3")
        if not s3:
            continue
        w(f"### {_dataset_title(ds)}" + (" (in-sample)" if s3.get("in_sample") else "") + "\n")
        w("| System | Frauds stopped (clean) | Value moved (clean) | Legit blocked | Deferred | Friction | "
          "Review cost | Cost (clean) | Cost (realistic) | Cost (adaptive) | Frauds stopped (adaptive) |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        t0, tr, ta = (s3["threats"][k] for k in ("none", "realistic", "adaptive"))
        rows = [("baseline", "-", {m: v["point"] for m, v in t0["baseline"].items()},
                 tr["baseline"]["cost"]["point"], ta["baseline"]["cost"]["point"], ta["baseline"]["catch"]["point"]),
                ("allow everything", stats.ALLOW_ALL, {m: v["point"] for m, v in t0["allow_all"].items()},
                 tr["allow_all"]["cost"]["point"], ta["allow_all"]["cost"]["point"], 0.0)]
        seen = set()
        for name, r in t0["rows"].items():
            if name.startswith("full stack without") or r["cell"] in seen:
                continue
            seen.add(r["cell"])
            rows.append((name, r["cell"], r["abs"], tr["rows"][name]["abs"]["cost"], ta["rows"][name]["abs"]["cost"],
                         ta["rows"][name]["abs"]["catch"]))
        for name, cell, r0, c_real, c_adapt, catch_adapt in rows:
            res = system.resolution(system.parse(cell) if cell not in ("-", stats.ALLOW_ALL) else frozenset(), cfg)
            w(f"| {name} ({_cell_label(cell)}) | {_pct(r0['catch'])} | {_pct(r0['loss'])} | "
              f"{_f(r0['legit_blocked'], 2)} | {_f(r0['deferred'], 2)} | {_f(r0['friction'], 2)} | "
              f"{_f(r0['deferred'] * res.unit_cost, 2)} | {_f(r0['cost'], 2)} | {_f(c_real, 2)} | {_f(c_adapt, 2)} | "
              f"{_pct(catch_adapt)} |")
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


def _sensitivity_md(a, w):
    if not any("sensitivity" in rec for rec in a["datasets"].values()):
        return
    w("## Sensitivity to the cost assumptions\n")
    w("Confirmation seeds. For each one-way change of a cost constant, the cheapest system among the baseline and the "
      "confirmation systems, with its difference from the baseline (95% CI). Descriptive only: the system is picked "
      "and measured on the same data. Decisions stay as tuned for the configured costs, so this asks whether the "
      "ranking survives the costs being misjudged.\n")
    for th, title in (("none", "no attack"), ("realistic", "realistic adaptive attacker")):
        ds_list = [ds for ds, rec in a["datasets"].items() if "sensitivity" in rec]
        w(f"**Under {title}:**\n")
        w("| Setting | " + " | ".join(ds_list) + " |\n|---|" + "---|" * len(ds_list))
        for name in SENSITIVITY:
            cells = []
            for ds in ds_list:
                r = a["datasets"][ds]["sensitivity"][th][name]
                cells.append("baseline" if r["best"] == "baseline" else
                             f"{_cell_label(r['cell'])}: {_ci(r['vs_baseline'], 2)}")
            w(f"| {name} | " + " | ".join(cells) + " |")
        w("")


def _sp(x, nd=2, pct=False):
    if not x:
        return "–"
    f = (lambda v: f"{100 * v:.0f}%") if pct else (lambda v: _f(v, nd))
    return f"{f(x['mean'])} ({f(x['min'])}–{f(x['max'])})"


def _process_md(a, w):
    w("## Process-layer defenses\n")
    w("Screening seeds: mean (lowest–highest seed). Each experiment is described in "
      "`src/fraud_detection/defenses/process.py`.\n")
    w("### Data cleaning against poisoning\n")
    w("Two poisons enter training labelled legitimate: the attacker's past frauds as they were (*unreported*, the "
      "positive control: the clean model catches this pattern) and frauds shaped like its planned evasion "
      "(*evasion*). *Plan: value moved* is the share of attacked fraud value moved with the poison's own plan; "
      "cleaning cut-offs come from clean validation scores.\n")
    w("| Dataset | Poison | Model | Cost per 1,000 | Recall | Plan: value moved | Adaptive: value moved | "
      "Poison removed | Legit removed |")
    w("|---|---|---|---|---|---|---|---|---|")
    for ds, rec in a["datasets"].items():
        p = rec["process"].get("poisoning")
        if not p:
            continue
        for kind in ("unreported", "evasion"):
            q = p.get(kind)
            if not q:
                continue
            for r in ("clean", "poisoned", "poisoned+cleaning", "poisoned+reference_cleaning", "adaptive_poisoned",
                      "adaptive_poisoned+cleaning", "adaptive_poisoned+reference_cleaning"):
                x = q[r]
                w(f"| {ds} | {kind} | {r} | {_sp(x['cost_per_1000'])} | {_sp(x['recall'], pct=True)} | "
                  f"{_sp(x['plan_success'], pct=True)} | {_sp(x['adaptive_success'], pct=True)} | "
                  f"{_sp(x['poison_removed'], pct=True)} | {_sp(x['legit_removed'], 0)} |")
    w("")
    w("### Targeted audits against selective labels\n")
    w("| Dataset | Victims report | Retraining labels | Cost per 1,000 | Recall | Replayed campaign: value moved | "
      "Adaptive: value moved | Frauds found by audit |")
    w("|---|---|---|---|---|---|---|---|")
    for ds, rec in a["datasets"].items():
        p = rec["process"].get("audits")
        if not p:
            continue
        for rate, q in p.items():
            if rate == "errors":
                continue
            for r in ("deployed", "no_audit", "random_audit", "targeted_audit", "oracle"):
                x = q[r]
                w(f"| {ds} | {rate.replace('report_', '')} | {r} | {_sp(x['cost_per_1000'])} | "
                  f"{_sp(x['recall'], pct=True)} | {_sp(x['replay_success'], pct=True)} | "
                  f"{_sp(x['adaptive_success'], pct=True)} | {_sp(x['frauds_found_by_audit'], 1)} |")
    w("")
    w("### Drift detection\n")
    w("Share of monitoring windows that alarm (score PSI or the largest feature PSI above the 99th percentile of null "
      "windows), with a 95% Wilson interval over all windows of all screening seeds. The reference is recent clean "
      "traffic (first half of the test window); *clean later* is the second half with no intervention, the "
      "background every other row should exceed.\n")
    ds_list = [ds for ds, rec in a["datasets"].items() if rec["process"].get("drift")]
    if ds_list:
        scen = [k for k in a["datasets"][ds_list[0]]["process"]["drift"] if k != "errors"]
        w("| Scenario | " + " | ".join(ds_list) + " |\n|---|" + "---|" * len(ds_list))
        for k in scen:
            cells = []
            for ds in ds_list:
                d = a["datasets"][ds]["process"]["drift"].get(k)
                cells.append("–" if not d else f"{_pct(d['either'])} ({_pct(d['ci95'][0])}–{_pct(d['ci95'][1])})")
            w(f"| {k} | " + " | ".join(cells) + " |")
    w("")
    w("### Release gates\n")
    w("Decisions over all screening seeds and datasets: promoted / correct. A correct decision promotes a challenger "
      "that is not truly worse and holds one that is (truly worse: test cost significantly higher by paired bootstrap, "
      "or the realistic attacker moving more than 5 points more fraud value). Strict: promote only if the upper bound "
      "of the gate cost increase is within 10% of the champion's cost; lenient: hold only if the increase is "
      "significant. Both also require the scripted-playbook catch rate within 5 points of the champion's, unless "
      "marked clean metrics only.\n")
    w("| Challenger | Decisions | Truly worse | Strict | Strict, clean metrics only | Lenient | Lenient, clean metrics "
      "only |")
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
    catches = {ds: rec["process"].get("gate_catch") for ds, rec in a["datasets"].items() if rec["process"].get(
        "gate_catch")}
    if catches:
        parts = [f"{ds} {_sp(c['scripted'], pct=True)} and {_sp(c['adaptive'], pct=True)}" for ds, c in catches.items()]
        w("Champion's catch rate on the gate's frauds: scripted playbook (what the gate uses) and the adaptive red "
          "team (which saturates): " + "; ".join(parts) + ".\n")


def _limitations(a, w):
    w("## Limitations\n")
    w("- **Synthetic data dominates.** Two of the four datasets are simulators and one is synthetic-from-real; only "
      "ULB is real, and on ULB only the amount can be attacked (its PCA components cannot be recomputed), so no attack "
      "beats the clean fraud there and ULB says nothing about defenses under attack.")
    w("- **Generous attackers.** Probes are free, exact and never noticed; the surrogate sees true history features. "
      "The realistic attacker therefore comes close to the white-box bound, and gray-box results are, if anything, "
      "too strong.")
    w("- **Fixed review assumptions.** Analysts stop 90% of deferred frauds even when the fraud was shaped to look "
      "legitimate, independently across the pieces of a split; the step-up challenge's 50% is never varied. A "
      "defense whose value comes from review inherits both numbers.")
    w("- **Enriched prevalence.** The PaySim-shaped data has 0.8% fraud against PaySim's 0.13%; the prevalence "
      "scenarios move it both ways, and cost-per-1,000 comparisons depend on it.")
    w("- **Cost constants.** The sensitivity table varies them with decisions frozen; re-tuning the systems for other "
      "constants could change the ranking.")
    w("- **Statistics.** Intervals condition on the seeds run (seed agreement is required for a verdict, but three "
      "to five seeds cannot estimate between-seed variance well); Holm across 36 interactions needs a normal tail "
      "beyond what 1,000 bootstrap replicates resolve; process-layer results are seed ranges, not intervals.")
    w("- **Not tested.** Attacks on the review process itself (flooding the queue), collusion across accounts, "
      "attacks that adapt over time to retraining (only the audits experiment has a second period), and defenses not "
      "listed (rules, graph features, velocity limits).\n")


# ------------------------------------------------------------------------------------------------ ablation report
def write_ablation(a: dict, path: Path):
    L = []
    w = L.append
    w("# Defense ablation report\n")
    w("Generated by `fraud-defense report` from run `" + a["run"] + "`. Companion to `docs/defense_comparison.md`.\n")
    w("## Design\n")
    runs, _ = design.factorial()
    w(f"Screening used a 2^(9-2) fraction: {len(runs)} runs of the nine decision-time factors, resolution "
      f"{design.resolution()}. Generators: " + ", ".join(
          f"{f} = {'−' if s < 0 else ''}{''.join(word)}" for f, (s, word) in design.GENERATORS.items())
      + ". Main effects are clear of every interaction up to four factors, and every two-factor interaction is clear "
      "of every other two- and three-factor interaction. Factors: "
      + ", ".join(f"{f} {TITLE[f].lower()}" for f in system.FACTORS) + ".\n")
    w("An effect is the mean cost per 1,000 transactions with the factor on minus with it off, averaged over the "
      "other factors (negative is better). For a pair, *alone* is one factor on with the other off, *both* both on, "
      "each against both off. A label needs a "
      "Holm-significant interaction (across the 36 pairs): *redundant* when each factor helps alone and adding one to "
      "the other gains nothing significant; *harmful* when both together cost significantly more than one alone "
      "although neither hurts alone; *synergistic* when both together beat each alone.\n")
    for ds, rec in a["datasets"].items():
        s2 = rec["stage2"]
        w(f"## {_dataset_title(ds)}\n")
        if rec["attack_inert"]:
            w("No attack moves more value than the clean fraud on this dataset; attack columns repeat the clean one.\n")
        w("### Main effects\n")
        w("| Factor | " + " | ".join(SHORT[t] for t in THREATS) + " |")
        w("|---|" + "---|" * len(THREATS))
        for f in system.FACTORS:
            cells = [f"{_ci(s2[t]['effects'][f], 2)} {MARK[s2[t]['effects'][f]['verdict']]}" for t in THREATS]
            w(f"| {TITLE[f]} | " + " | ".join(cells) + " |")
        w("")
        w("### Interactions that matter\n")
        w("| Threat | Pair | Kind | First alone | Second alone | Both | Both minus first | Both minus second | "
          "Interaction |")
        w("|---|---|---|---|---|---|---|---|---|")
        found = False
        for t in THREATS:
            for k, pr in s2[t]["pairs"].items():
                if not pr["kind"]:
                    continue
                found = True
                w(f"| {SHORT[t]} | {TITLE[k[0]]} × {TITLE[k[1]]} | {pr['kind']} | "
                  f"{_ci(pr['f_alone'], 2)} | {_ci(pr['g_alone'], 2)} | {_ci(pr['both'], 2)} | "
                  f"{_ci(pr['both_minus_f'], 2)} | {_ci(pr['both_minus_g'], 2)} | {_ci(pr['interaction'], 2)} |")
        if not found:
            w("| – | none | | | | | | | |")
        w("")
        s3 = rec.get("stage3")
        if s3:
            if s3.get("in_sample"):
                w("Stage 3 on this dataset is in-sample: the confirmation seeds reuse the test rows the selection was "
                  "made on (the dataset is one fixed file), so selected systems are scored optimistically.\n")
            w("### Leave-one-out ablation of the full stack (confirmation seeds)\n")
            w("Full stack minus the stack without the factor: the factor's contribution when everything else is on "
              "(negative: the factor lowers cost; Holm across the nine).\n")
            w("| Factor | " + " | ".join(SHORT[t] for t in THREATS) + " |")
            w("|---|" + "---|" * len(THREATS))
            for f in system.FACTORS:
                cells = []
                for t in THREATS:
                    ab = s3["threats"][t]["ablation"].get(f)
                    cells.append("–" if not ab else f"{_ci(ab['diff']['cost'], 2)} {MARK[ab['verdict']['cost']]}")
                w(f"| {TITLE[f]} | " + " | ".join(cells) + " |")
            w("")
            w("### Confirmation of selected systems\n")
            w("Cost per 1,000 minus the baseline's, confirmation seeds (Holm across the systems in each column), then "
              "the confirmatory head-to-head comparisons.\n")
            names = [n for n in s3["targets"] if not n.startswith("full stack without")]
            w("| System | Factors | " + " | ".join(SHORT[t] for t in THREATS) + " |")
            w("|---|---|" + "---|" * len(THREATS))
            w("| baseline (cost) | – | " + " | ".join(_f(s3["threats"][t]["baseline"]["cost"]["point"], 2)
                                                    for t in THREATS) + " |")
            w("| allow everything (cost) | – | " + " | ".join(_f(s3["threats"][t]["allow_all"]["cost"]["point"], 2)
                                                            for t in THREATS) + " |")
            for n in names:
                cells = []
                for t in THREATS:
                    r = s3["threats"][t]["rows"].get(n)
                    cells.append("–" if not r else f"{_ci(r['diff']['cost'], 2)} {MARK[r['verdict']['cost']]}")
                w(f"| {n} | {s3['targets'][n]} | " + " | ".join(cells) + " |")
            for n in s3["threats"]["none"]["confirmatory"]:
                cells = []
                for t in THREATS:
                    r = s3["threats"][t]["confirmatory"].get(n)
                    cells.append("–" if not r else f"{_ci(r['diff']['cost'], 2)} {MARK[r['verdict']['cost']]}")
                w(f"| {n} | | " + " | ".join(cells) + " |")
            w("")
        u = rec.get("usage", {})
        if u:
            w("### What the attackers did against the baseline\n")
            w("Share of attacked frauds whose chosen plan used each action.\n")
            w("| Threat | Actions |\n|---|---|")
            for t, acts in u.items():
                w(f"| {SHORT[t]} | " + ", ".join(f"{k} {v:.0%}" for k, v in list(acts.items())[:8])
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
