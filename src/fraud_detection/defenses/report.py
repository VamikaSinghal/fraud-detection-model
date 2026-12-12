"""Unified report generator: docs/defense_comparison.md, docs/defense_ablation_report.md and analysis.json.

Every number comes from the per-row outcomes the runner stored; every verdict from a paired bootstrap interval
(`stats`), Holm-corrected within its family and, where several seeds were run, required to have the same sign on
every seed where the system changed anything (at least two). Conclusions are computed by fixed rules stated next to
them, never written by hand, so rerunning the experiment rewrites them.
"""

import json
from pathlib import Path

import numpy as np

from fraud_detection.defenses import attacks, design, registry, stats, surfaces, system
from fraud_detection.defenses import process as process_layer
from fraud_detection.defenses.runner import DEFAULTS, _merge, load_config

THREATS = list(attacks.THREATS)
MAIN = [t for t in THREATS if not attacks.THREATS[t].bound]  # threat models; the white-box bound is reported apart
ATTACKS = [t for t in MAIN if t != "none"]
SCENARIOS = ("later_half", "prevalence", "prevalence_down", "amount_shift")
SCENARIO_TITLE = {"later_half": "Later half", "prevalence": "Fraud rate ×3", "prevalence_down": "Fraud rate ÷3",
                  "amount_shift": "Amounts +50%"}
FULL = system.code(frozenset(system.FACTORS))
TITLE = {f: registry.BY_FACTOR[f].title for f in system.FACTORS}
DEPLOY = {f: system.code(design.single(f)) for f in system.FACTORS}  # each defense's deployable single (H: BH)
# a defense's effect against its reference: for human review, abstention re-tuned for analysts against abstention
# tuned for the step-up challenge (what having analysts changes, band included)
SINGLES = {f: (DEPLOY[f], system.code(design.reference(f))) for f in system.FACTORS}
H_BASE = "H vs baseline"  # human review's deployable system against the baseline, in the singles' family: the ranking
SINGLES_FAMILY = {**SINGLES, H_BASE: (DEPLOY["H"], "-")}
H_SAME = "analysts on the step-up band (abstention's own band, resolved by analysts instead of step-up challenges)"
CONTROLS = {"recency control (threshold tuned on the calibration partition)": ("c", "-"),
            "calibration beyond recency (calibration minus the recency control)": ("C", "c"),
            "adversarial training, red team lacking one lever": ("a", "-"),
            "  ... minus adversarial training with the full red team": ("a", "A"),
            H_SAME: ("Bh", "B")}
MARK = {"helps": "✓", "hurts": "✗", "no measurable effect": "·", "inconsistent across seeds": "~",
        "identical": "="}  # identical: the system decides exactly like its reference on every seed (it is inactive)
ZERO = 1e-12  # a seed difference this small is a seed where the defense changed nothing
DEFER_ONLY = ("B", "E", "O")  # sources that act only by deferring (conformal sets also override the block rule)


def _active(seed_diffs) -> list[float]:
    """The seeds on which the defense changed something (a deferral defense that chose to defer nothing on a seed is
    identical to its reference there: that seed neither supports nor contradicts an effect)."""
    return [d for d in seed_diffs if abs(d) > ZERO]


SHORT = {"none": "no attack", "non_adaptive": "non-adaptive", "defense_aware": "defense-aware",
         "unaware": "unaware adaptive", "limited_budget": "limited-budget adaptive", "realistic": "realistic adaptive",
         "adaptive": "unconstrained adaptive", "whitebox": "white-box bound"}  # comma-free names for tables and prose
INERT_GAP = 0.02  # white-box minus clean value moved below this: the attack surface cannot move value (ULB)


# ------------------------------------------------------------------------------------------------ comparisons
def _verdict(s: dict, seed_diffs: list[float], lower_is_better: bool) -> str:
    """A significant difference counts only if every seed on which the defense changed anything points the same
    way, and at least two seeds (or every seed, when fewer were run) did change something. A seed where it changed
    nothing (difference exactly zero) is neutral, not a disagreement."""
    v = stats.verdict(s, lower_is_better)
    if v in ("helps", "hurts") and len(seed_diffs) > 1:
        sign = np.sign(s["point"])
        active = _active(seed_diffs)
        if len(active) < min(2, len(seed_diffs)) or not all(np.sign(d) == sign for d in active):
            return "inconsistent across seeds"
    return v


def _compare(cells, rep, pts, targets: dict, metrics=stats.METRICS) -> dict:
    """Each target (cell, reference) as a paired difference on every metric; Holm within each metric across the
    distinct pairs of the family."""
    rows = {}
    for name, (c, ref) in targets.items():
        if c not in cells or ref not in cells:
            continue
        i, j = cells.index(c), cells.index(ref)
        rel = (rep["cost"][:, i] - rep["cost"][:, j]) / np.maximum(rep["cost"][:, j], 1e-12) * 100
        rows[name] = {"cell": c, "ref": ref,
                      "abs": {m: float(rep[m][0, i]) for m in metrics},
                      "ref_abs": {m: float(rep[m][0, j]) for m in metrics},
                      "diff": {m: stats.summarise(rep[m][:, i] - rep[m][:, j]) for m in metrics},
                      "seed_diff": {m: (pts[m][:, i] - pts[m][:, j]).tolist() for m in metrics},
                      "cost_rel": stats.summarise(rel)}
    for r in rows.values():  # decides exactly like its reference on every seed and every metric: inactive
        r["identical"] = all(abs(r["diff"][m]["point"]) <= ZERO and r["diff"][m]["se"] <= ZERO for m in metrics)
        r["inactive_seeds"] = sum(abs(d) <= ZERO for d in r["seed_diff"]["cost"])
        if stats.ALLOW_ALL in cells and "cost" in metrics:  # unadjusted: is it cheaper than allowing everything?
            i, k = cells.index(r["cell"]), cells.index(stats.ALLOW_ALL)
            va = stats.summarise(rep["cost"][:, i] - rep["cost"][:, k])
            r["vs_allow"] = {**va, "seed_diff": (pts["cost"][:, i] - pts["cost"][:, k]).tolist()}
            r["vs_allow"]["verdict"] = _verdict(va, r["vs_allow"]["seed_diff"], True)
    # Holm over the distinct pairs that differ at all (an inactive system is not a test)
    pairs = list(dict.fromkeys((r["cell"], r["ref"]) for r in rows.values() if not r["identical"]))
    for m in metrics:
        first = [next(r for r in rows.values() if (r["cell"], r["ref"]) == k)["diff"][m]["p"] for k in pairs]
        adj = dict(zip(pairs, stats.holm(first), strict=True)) if pairs else {}
        for r in rows.values():
            r["diff"][m]["p_holm"] = adj.get((r["cell"], r["ref"]), 1.0)
            r.setdefault("verdict", {})[m] = ("identical" if r["identical"] else
                                              _verdict(r["diff"][m], r["seed_diff"][m], stats.LOWER_IS_BETTER[m]))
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


def _pairwise(cells, rep, pts) -> dict:
    """Every single against every other single on cost, Holm across the pairs: whether the best defense of a
    column actually beats the runner-up, rather than only winning a vote count."""
    singles = dict(DEPLOY)
    targets = {f"{f}>{g}": (singles[f], singles[g]) for i, f in enumerate(system.FACTORS)
               for g in system.FACTORS[i + 1:]}
    rows = _compare(cells, rep, pts, targets, metrics=("cost",))
    return {k: {"diff": r["diff"]["cost"], "verdict": r["verdict"]["cost"]} for k, r in rows.items()}


def stage1(seeds, cfg, B) -> dict:
    """Each defense alone, and the controls (their own Holm family), on every seed: the singles are pre-specified,
    so confirmation seeds add power without selection."""
    out = {"threats": {}, "scenarios": {}}
    kept = {}
    for th in THREATS:
        cells, rep, pts = stats.pooled(seeds, cfg, B, th)
        blk = _block(cells, rep, pts, SINGLES_FAMILY)
        blk["rows"].update(_compare(cells, rep, pts, CONTROLS))
        blk["pairwise"] = _pairwise(cells, rep, pts)
        blk["blind"] = _attack_blind(seeds, th)
        out["threats"][th] = blk
        if th in ("unaware", "realistic"):
            kept[th] = (cells, rep["cost"], pts["cost"])
    out["knowledge"] = _knowledge(kept)
    for sc in SCENARIOS:
        cells, rep, pts = stats.pooled(seeds, cfg, B, "none", scenario=sc)
        blk = _block(cells, rep, pts, SINGLES_FAMILY)
        blk["rows"].update(_compare(cells, rep, pts, CONTROLS))
        out["scenarios"][sc] = blk
    return out


def _knowledge(kept: dict) -> dict:
    """What knowing the defenses is worth to the attacker, per defense: its cost under the realistic attacker minus
    under the unaware one (the same search and probes, so only knowledge differs; one set of weights, so paired),
    Holm across the defenses. On the baseline the two attackers choose identically, so this is also how much of the
    defense's benefit knowledge takes away. 'hurts' means knowledge raises the defense's cost."""
    if set(kept) != {"unaware", "realistic"}:
        return {}
    cu, ru, pu = kept["unaware"]
    cr, rr, pr = kept["realistic"]
    out = {}
    for f in system.FACTORS:
        c = DEPLOY[f]
        if c in cu and c in cr:
            out[f] = {**stats.summarise(rr[:, cr.index(c)] - ru[:, cu.index(c)]),
                      "seed_diff": (pr[:, cr.index(c)] - pu[:, cu.index(c)]).tolist()}
    keys = [f for f in out if abs(out[f]["point"]) > ZERO or out[f]["se"] > ZERO]
    for f, a in zip(keys, stats.holm([out[f]["p"] for f in keys]) if keys else [], strict=True):
        out[f]["p_holm"] = a
    for f, v in out.items():
        v.setdefault("p_holm", 1.0)
        v["verdict"] = _verdict(v, v["seed_diff"], True) if f in keys else "identical"
    return out


def _attack_blind(seeds, threat) -> list[str]:
    """Singles whose outcomes under this attack equal their clean outcomes on every seed: the attack cannot move
    them at all (a defense that ignores every field the attacker controls, like robust features on BAF and ULB)."""
    if threat == "none":
        return []
    out = []
    for f in system.FACTORS:
        c = DEPLOY[f]
        same = [np.array_equal(s.arrays[f"{threat}.stolen"][s.cells.index(c)],
                               s.arrays["none.stolen"][s.cells.index(c)]) for s in seeds if c in s.cells]
        if same and all(same):
            out.append(f)
    return out


def _pair_table(C: np.ndarray, X: np.ndarray, f: str, g: str) -> dict:
    xf, xg = X[:, system.FACTORS.index(f)], X[:, system.FACTORS.index(g)]
    return {(a, b): C[:, (xf == a) & (xg == b)].mean(axis=1) for a in (-1, 1) for b in (-1, 1)}


def classify_pair(f_alone: dict, g_alone: dict, both_minus_f: dict, both_minus_g: dict, interaction: dict) -> str:
    """Labels need a Holm-significant interaction that every seed where it is not zero agrees on, and comparisons
    with both singles (lower cost is better); harm is checked first, so a pair is never called redundant when adding
    one factor to the other significantly raises cost:
    - harmful combination: the interaction is positive and both together cost significantly more than one of the
      factors alone, while neither factor alone significantly raises cost;
    - redundant: each factor alone lowers cost, the interaction is positive, adding one to the other gains nothing
      significant and loses nothing significant;
    - synergistic: the interaction is negative and both together cost significantly less than either alone."""
    if interaction.get("verdict") == "inconsistent across seeds" or interaction["p_holm"] >= 0.05:
        return ""
    lo = lambda s: s["ci95"][0]  # noqa: E731
    hi = lambda s: s["ci95"][1]  # noqa: E731
    if interaction["point"] > 0:
        if (lo(both_minus_f) > 0 or lo(both_minus_g) > 0) and lo(f_alone) <= 0 and lo(g_alone) <= 0:
            return "harmful combination"
        if (hi(f_alone) < 0 and hi(g_alone) < 0 and (hi(both_minus_f) >= 0 or hi(both_minus_g) >= 0)
                and lo(both_minus_f) <= 0 and lo(both_minus_g) <= 0):
            return "redundant"
    elif hi(both_minus_f) < 0 and hi(both_minus_g) < 0:
        return "synergistic"
    return ""


def stage2(screen, cfg, B, threats) -> dict:
    """Main effects and two-factor interactions from the screening fraction; every verdict needs Holm significance
    within its group (9 main effects, 36 pairs) and the same sign on every screening seed."""
    runs, X = design.factorial()
    codes = [system.code(r) for r in runs]
    out = {}
    for th in threats:
        cells, rep, pts = stats.pooled(screen, cfg, B, th, metrics=("cost",))
        idx = [cells.index(c) for c in codes]
        C, P = rep["cost"][:, idx], pts["cost"][:, idx]
        effects = {}
        for e in design.effects():
            key = "".join(f for f in system.FACTORS if f in e)
            w_ = design.contrast(X, e)
            effects[key] = {**stats.summarise(C @ w_), "seeds": (P @ w_).tolist()}
        for group in ("main", "pair"):
            keys = [k for k in effects if (len(k) == 1) == (group == "main")]
            for k, a in zip(keys, stats.holm([effects[k]["p"] for k in keys]), strict=True):
                effects[k]["p_holm"] = a
                effects[k]["verdict"] = _verdict(effects[k], effects[k]["seeds"], lower_is_better=True)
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
            if rec["kind"] == "redundant":  # which addition gains nothing (both_minus_f: adding g to f alone)
                adds_nothing = [x for x, y, b in ((g, f, rec["both_minus_f"]), (f, g, rec["both_minus_g"]))
                                if b["ci95"][1] >= 0]
                rec["redundant_detail"] = " and ".join(
                    f"{_lc(TITLE[x])} adds nothing to {_lc(TITLE[y])}"
                    for x, y in ((g, f), (f, g)) if x in adds_nothing) or None
            pairs[k] = rec
        out[th] = {"effects": effects, "pairs": pairs, "run_cost": {c: float(C[0, j]) for j, c in enumerate(codes)}}
    return out


def stage3(confirm, cfg, B, sel: dict, ds: str, in_sample: bool) -> dict:
    """Pre-specified systems and the systems selected on screening seeds, on confirmation seeds. Nothing is
    re-selected here: the best combination is the one screening chose, measured on new data. Families: the full
    stack and the selected systems against the baseline; the confirmatory head-to-heads; the leave-one-out
    ablation of the full stack (Holm within each). Also under every distribution shift, so combinations get a
    robustness-under-drift number too."""
    targets = {"full stack": (FULL, "-")}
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
    out = {"targets": {k: v[0] for k, v in targets.items()}, "in_sample": in_sample, "threats": {}, "scenarios": {}}
    abl = {f: (FULL, system.code(frozenset(system.FACTORS) - {f})) for f in system.FACTORS}
    for th in THREATS:
        cells, rep, pts = stats.pooled(confirm, cfg, B, th)
        res = _block(cells, rep, pts, targets)
        res["confirmatory"] = _compare(cells, rep, pts, confirmatory)
        res["ablation"] = _compare(cells, rep, pts, abl)
        out["threats"][th] = res
    for sc in SCENARIOS:
        cells, rep, pts = stats.pooled(confirm, cfg, B, "none", scenario=sc)
        out["scenarios"][sc] = _block(cells, rep, pts, targets)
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


PROCESS_EXPERIMENTS = ("poisoning", "audits", "drift", "gates")
PROCESS_LOWER_IS_BETTER = {"cost_per_1000": True, "legit_blocked_per_1000": True, "recall": False,
                           "plan_success": True, "whitebox_success": True, "scripted_success": True,
                           "replay_success": True, "alarm_excess": False, "gate_errors": True}


def _dig(d, path):
    for p in path:
        d = d.get(p) if isinstance(d, dict) else None
    return d


def _union(dicts) -> list:
    out = []
    for d in dicts:
        for k in d or {}:
            if k not in out:
                out.append(k)
    return out


def _across_seeds(points, ses, fixed: bool) -> dict | None:
    """Combine per-seed paired differences. Seeds with their own test data: the mean with a t-interval across seeds
    (refit, training-data and test-row variation all show there). Seeds that share one test set (a fixed file): a
    normal interval whose variance adds each seed's bootstrap error to the seed spread, because the shared test rows
    do not average out over seeds."""
    from scipy.stats import t as student_t

    pairs = [(float(p), s) for p, s in zip(points, ses, strict=True) if p is not None and np.isfinite(p)]
    n = len(pairs)
    if n == 0:
        return None
    pts = np.array([p for p, _ in pairs])
    mean = float(pts.mean())
    base = {"point": mean, "n_seeds": n, "fixed_data": bool(fixed), "seeds": pts.tolist()}
    if n < 2:
        return {**base, "ci95": None, "se": None, "p": None}
    sd = float(np.std(pts, ddof=1))
    boot = [float(s) ** 2 for _, s in pairs if s is not None and np.isfinite(s)] if fixed else []
    se = float(np.sqrt(sd ** 2 / n + (np.mean(boot) if boot else 0.0)))
    if se <= 1e-15:  # every seed gave the same value: no spread to estimate, so an exact sign test
        p = 1.0 if abs(mean) <= 1e-12 else float(min(1.0, 2 * 0.5 ** n))
        return {**base, "ci95": [mean, mean], "se": 0.0, "p": p, "all_equal": True}
    half = float(student_t.ppf(0.975, n - 1)) * se  # t with n - 1 df in both cases: few seeds, small samples
    p = float(2 * student_t.sf(abs(mean) / se, n - 1))
    return {**base, "ci95": [mean - half, mean + half], "se": se, "p": p}


def _process_verdict(agg: dict | None, lower_is_better: bool, p_key: str = "p") -> str:
    """'helps' / 'hurts' when the difference is significant (p from the across-seed t-test, or Holm-adjusted when
    `p_key` names that), its interval excludes zero and every seed points the same way; fewer than three seeds:
    'inconclusive'."""
    if not agg or agg["n_seeds"] < 3 or agg.get("ci95") is None or agg.get("saturated"):
        return "inconclusive"
    lo, hi = agg["ci95"]
    p = agg.get(p_key, agg.get("p"))
    sign = np.sign(agg["point"])
    seeds = agg.get("seeds", [agg["point"]])
    active = _active(seeds)
    agree = len(active) >= min(2, len(seeds)) and all(np.sign(x) == sign for x in active)
    if p is None or p >= 0.05 or not agree or sign == 0:
        return "no measurable effect"
    if hi < 0 or (agg.get("all_equal") and sign < 0):
        return "helps" if lower_is_better else "hurts"
    if lo > 0 or (agg.get("all_equal") and sign > 0):
        return "hurts" if lower_is_better else "helps"
    return "no measurable effect"


def _comparisons(exps, path, fixed: bool) -> dict:
    """{comparison: {metric: across-seed aggregate}} from per-seed {comparison: {metric: {point, se}}}."""
    per_seed = [_dig(e, path) or {} for e in exps]
    out = {}
    for name in _union(per_seed):
        recs = [r[name] for r in per_seed if name in r]
        out[name] = {m: _across_seeds([r[m]["point"] for r in recs if m in r], [r[m].get("se") for r in recs if m in r],
                                      fixed) for m in _union(recs)}
    return out


def _variant_spreads(exps, path, metrics) -> dict:
    return {v: {m: _spread(exps, (*path, v, m)) for m in metrics} for v in _union([_dig(e, path) for e in exps])}


def process_summary(seeds) -> dict:
    """Process-layer results of one dataset over every seed that ran them (screening and confirmation alike: there is
    no selection step, so each seed is a replication). Levels are means (lowest-highest seed); paired differences get
    an interval across seeds and, from three seeds up, a verdict (`_across_seeds`, `_process_verdict`). Also returned:
    `verdicts` {defense: {dataset: {comparison: {point, ci95, n_seeds, fixed_data, verdict}}}} for the conclusions,
    measured answers to questions 5-12 (`questions`), every experiment error, and the seed count behind each block."""
    import copy

    from fraud_detection.defenses import process

    runs, dup_seeds = [], []
    for s in seeds:
        p = s.meta.get("process")
        if not p:
            continue
        pois = p.get("poisoning") or {}
        if (isinstance(pois.get("evasion"), dict) and isinstance(pois.get("unreported"), dict)
                and pois["evasion"].get("plan_index") == pois["unreported"].get("plan_index")):
            # the attacker's evasion plan is the identity plan here: the "evasion" poison is the unreported poison
            # again, and its gate challengers are copies, so they are not counted twice
            p = copy.deepcopy(p)
            p["poisoning"].pop("evasion", None)
            ch = (p.get("gates") or {}).get("challengers") or {}
            for name in [n for n in ch if n.startswith("evasion_poisoned")]:
                ch.pop(name)
            if (p.get("gates") or {}).get("gate_aware_challenger", "").startswith("evasion_poisoned"):
                p["gates"]["gate_aware_challenger"] = None
            dup_seeds.append(int(s.seed))
        runs.append((s, p))
    ds = seeds[0].dataset if seeds else None
    hashes = {s.meta.get("test_hash") for s, _ in runs}
    fixed = len(runs) > 1 and len(hashes) == 1 and None not in hashes
    out = {"seeds": len(runs), "seed_list": [int(s.seed) for s, _ in runs], "fixed_data": fixed,
           "errors": {x: [f"seed {s.seed}: {p[x]['error']}" for s, p in runs if "error" in (p.get(x) or {})]
                      for x in PROCESS_EXPERIMENTS},
           "evasion_is_unreported_on_seeds": dup_seeds,
           "unmeasured": process.UNMEASURED, "verdicts": {d: {ds: {}} for d in
                                                          ("data_cleaning", "targeted_audits", "drift_detection",
                                                           "release_gates")}}
    ok = {x: [p for _, p in runs if isinstance(p.get(x), dict) and "error" not in p[x]] for x in PROCESS_EXPERIMENTS}
    V = out["verdicts"]

    def verdict(defense, name, agg, metric, role="primary"):
        """role: primary (counts for the defense), side_effect (its cost on clean data), control (a reference
        policy, never credited to the defense) or threat (the harm the defense is meant to undo)."""
        if agg is not None:
            V[defense][ds][name] = {**agg, "metric": metric, "role": role,
                                    "verdict": _process_verdict(agg, PROCESS_LOWER_IS_BETTER[metric])}

    pm = ("cost_per_1000", "recall", "legit_blocked_per_1000", "plan_success", "whitebox_success", "scripted_success",
          "poison_removed", "legit_removed", "fit_seconds", "cleaning_seconds", "train_rows", "validation_rows")
    if P := ok["poisoning"]:
        rec = {"n_seeds": len(P), "clean": _variant_spreads(P, ("poisoning", "clean"), pm),
               "clean_comparisons": _comparisons(P, ("poisoning", "clean_comparisons"), fixed), "kinds": {},
               **{k: _spread(P, ("poisoning", k)) for k in ("training_rows", "training_frauds", "validation_rows",
                                                            "validation_frauds", "n_iter", "seconds")}}
        for kind in _union([_dig(p, ("poisoning",)) for p in P]):
            if not any(isinstance(p["poisoning"].get(kind), dict) and "variants" in p["poisoning"][kind] for p in P):
                continue
            rec["kinds"][kind] = {
                "variants": _variant_spreads(P, ("poisoning", kind, "variants"), pm),
                "comparisons": _comparisons(P, ("poisoning", kind, "comparisons"), fixed),
                **{k: _spread(P, ("poisoning", kind, k)) for k in (
                    "poison_rows_train", "poison_rows_validation", "adaptive_poison_rows_train",
                    "adaptive_poison_rows_validation", "poison_share_of_training_rows",
                    "poison_scored_above_reference_cut")}}
            comps = rec["kinds"][kind]["comparisons"]
            for m in ("cost_per_1000", "scripted_success", "whitebox_success", "plan_success"):
                verdict("data_cleaning", f"{kind} poison: poisoned minus clean refit [{m}]",
                        comps.get("poisoned minus clean refit", {}).get(m), m, "threat")
            for comp in ("(poisoned + reference cleaning) minus poisoned", "(poisoned + out-of-fold cleaning) minus "
                         "poisoned", "(adaptive poisoned + reference cleaning) minus adaptive poisoned",
                         "(adaptive poisoned + out-of-fold cleaning) minus adaptive poisoned"):
                for m in ("cost_per_1000", "scripted_success", "whitebox_success", "plan_success"):
                    role = "primary" if kind in ("unreported", "evasion") and m in (
                        "cost_per_1000", "scripted_success") else "secondary"
                    verdict("data_cleaning", f"{kind} poison: {comp} [{m}]", comps.get(comp, {}).get(m), m, role)
        for comp in ("(clean + reference cleaning) minus clean refit", "(clean + out-of-fold cleaning) minus clean "
                     "refit"):
            for m in ("cost_per_1000", "legit_blocked_per_1000", "recall"):
                verdict("data_cleaning", f"side effect on clean data: {comp} [{m}]",
                        rec["clean_comparisons"].get(comp, {}).get(m), m, "side_effect")
        out["poisoning"] = rec

    am = ("cost_per_1000", "recall", "legit_blocked_per_1000", "replay_success", "whitebox_success",
          "frauds_found_by_audit", "validation_frauds_found_by_audit", "label_errors", "fit_seconds")
    if A := ok["audits"]:
        rec = {"n_seeds": len(A), "deployed": {m: _spread(A, ("audits", "deployed", m)) for m in am},
               "audit_cut": _spread(A, ("audits", "audit_cut")), "audit_budget": _spread(A, ("audits", "audit_budget")),
               "seconds": _spread(A, ("audits", "seconds")), "attackers": {}}
        for att in _union([_dig(p, ("audits", "attackers")) for p in A]):
            path = ("audits", "attackers", att)
            rates = sorted({k for p in A for k in (_dig(p, path) or {}) if k.startswith("report_")},
                           key=lambda k: -float(k.split("_", 1)[1]))
            r_att = {"oracle": {m: _spread(A, (*path, "oracle", m)) for m in am}, "rates": {},
                     **{k: _spread(A, (*path, k)) for k in ("period2_rows", "period2_frauds", "flagged_frauds",
                                                            "hidden_frauds", "deployed_replay_success")}}
            for r in rates:
                r_att["rates"][r] = {"policies": {pol: {m: _spread(A, (*path, r, pol, m)) for m in am}
                                                  for pol in ("no_audit", "random_audit", "targeted_audit")},
                                     "comparisons": _comparisons(A, (*path, r, "comparisons"), fixed)}
                for comp, role in (("targeted audit minus no audit", "primary"),
                                   ("random audit minus no audit", "control"),
                                   ("targeted audit minus random audit", "secondary")):
                    for m in ("cost_per_1000", "replay_success"):
                        verdict("targeted_audits", f"{att} attacker, victims report {r.split('_', 1)[1]}: {comp} [{m}]",
                                r_att["rates"][r]["comparisons"].get(comp, {}).get(m), m, role)
            rec["attackers"][att] = r_att
        out["audits"] = rec

    if D := ok["drift"]:
        rec = {"n_seeds": len(D), **{k: _spread(D, ("drift", k)) for k in (
            "window", "null_windows", "reference_rows", "null_pool_rows", "monitor_ms_per_window", "seconds")},
               "thresholds": {k: _spread(D, ("drift", "thresholds", k)) for k in ("score_psi", "feature_psi")},
               "scenarios": {}}
        for k in _union([_dig(p, ("drift", "scenarios")) for p in D]):
            sc = [_dig(p, ("drift", "scenarios")) or {} for p in D]
            pts = [s[k]["either"] - s["clean_later"]["either"] for s in sc if k in s and "clean_later" in s]
            ses = [0.0] * len(pts)  # window resampling error is inside the seed spread; nothing else is resampled
            clean = [s["clean_later"]["either"] for s in sc if "clean_later" in s]
            saturated = bool(clean) and all(c >= 1.0 - 1e-12 for c in clean)
            excess = _across_seeds(pts, ses, fixed) if k != "clean_later" else None
            if excess and excess.get("ci95") and clean:  # an alarm-rate difference is bounded by the background
                c = float(np.mean(clean))
                excess["ci95"] = [max(excess["ci95"][0], -c), min(excess["ci95"][1], 1.0 - c)]
            if excess is not None and saturated:  # the clean background alarms on every window: nothing to detect
                excess["saturated"] = True
            rec["scenarios"][k] = {"either": _spread(D, ("drift", "scenarios", k, "either")),
                                   "score_psi": _spread(D, ("drift", "scenarios", k, "score_psi")),
                                   "feature_psi": _spread(D, ("drift", "scenarios", k, "feature_psi")),
                                   "excess": excess}
            rec["background_saturated"] = saturated
            if k not in ("clean_later", "null_false_alarm"):
                verdict("drift_detection", f"alarm-rate excess over clean later: {k}", rec["scenarios"][k]["excess"],
                        "alarm_excess")
            elif k == "null_false_alarm":
                verdict("drift_detection", f"alarm-rate excess over clean later: {k}", rec["scenarios"][k]["excess"],
                        "alarm_excess", "control")
        out["drift"] = rec

    if G := ok["gates"]:
        rules = process.RULES
        rec = {"n_seeds": len(G), "champion": {k: _spread(G, ("gates", "champion", k)) for k in (
            "gate_cost_per_1000", "gate_scripted_value_moved", "gate_whitebox_value_moved")},
               "champion_test": {m: _spread(G, ("gates", "champion", "test", m)) for m in (
                   "cost_per_1000", "recall", "scripted_success", "whitebox_success")},
               "margins": {k: _spread(G, ("gates", "margins", k)) for k in (
                   "gate_cost_per_1000", "test_cost_per_1000", "value_moved")},
               "seconds": _spread(G, ("gates", "seconds")), "challengers": {}, "rules": {}}
        for name in _union([_dig(p, ("gates", "challengers")) for p in G]):
            recs = [p["gates"]["challengers"][name] for p in G if name in p["gates"]["challengers"]]
            c = {"decisions": len(recs), "truly_worse": sum(r["truly_worse"] for r in recs),
                 "gate_seconds": _spread(G, ("gates", "challengers", name, "gate_seconds"))}
            for r in rules:
                c[r] = sum(x["decisions"][r] for x in recs)
                c["correct_" + r] = sum(x["decisions"][r] != x["truly_worse"] for x in recs)
            rec["challengers"][name] = c
        # errors over the challengers every seed has (a seed whose poisoning failed has fewer), so differences
        # across seeds are over one set of decisions
        common = [n for n in rec["challengers"] if all(n in p["gates"]["challengers"] for p in G)]
        rec["common_challengers"] = common

        def errs(p, r):
            ch = p["gates"]["challengers"]
            return sum(ch[n]["decisions"][r] == ch[n]["truly_worse"] for n in common)

        for r in rules:
            err = [errs(p, r) for p in G]
            base = [errs(p, "no_gate") for p in G]
            agg = _across_seeds([e - b for e, b in zip(err, base, strict=True)], [0.0] * len(err), fixed)
            promoted = sum(p["gates"]["challengers"][n]["decisions"][r] for p in G for n in common)
            rec["rules"][r] = {"errors": int(sum(err)), "promoted": int(promoted),
                               "decisions": int(len(common) * len(G)), "errors_minus_no_gate": agg}
            if r != "no_gate":
                verdict("release_gates", f"{r}: errors minus no gate", agg, "gate_errors",
                        "control" if r == "always_hold" else "primary")
        # what the questions need: the gate's own evaluation time, its calls on the poisoned and gate-aware
        # challengers, and what the models each rule ships do to recall and false blocks on test
        rec["gate_seconds_per_seed"] = _spread(
            [{"s": sum(x.get("gate_seconds", 0.0) for x in p["gates"]["challengers"].values())} for p in G], ("s",))
        poisoned = [(p, n) for p in G for n in common if "poisoned" in n]
        rec["poisoned_calls"] = {r: {"promoted": sum(p["gates"]["challengers"][n]["decisions"][r] for p, n in poisoned),
                                     "decisions": len(poisoned),
                                     "truly_worse": sum(p["gates"]["challengers"][n]["truly_worse"]
                                                        for p, n in poisoned)} for r in rules}
        ga = [(p, p["gates"].get("gate_aware_challenger")) for p in G]
        ga = [p["gates"]["challengers"][n] for p, n in ga if n and n in p["gates"]["challengers"]]
        rec["gate_aware"] = {"decisions": len(ga), "truly_worse": sum(x["truly_worse"] for x in ga),
                             "missed_by_playbook": sum(bool(x.get("truly_worse_by", {}).get("whitebox"))
                                                       and not x["truly_worse_by"].get("playbook", True)
                                                       and not x["truly_worse_by"].get("cost", True) for x in ga),
                             **{r: sum(x["decisions"][r] for x in ga) for r in rules}}
        rec["promoted_effects"] = {}
        for r in ("strict", "lenient", "no_gate"):
            xs = [p["gates"]["challengers"][n]["test_vs_champion"] for p in G for n in common
                  if p["gates"]["challengers"][n]["decisions"][r]]
            rec["promoted_effects"][r] = {
                "n": len(xs), "recall": _mean([x.get("recall", {}).get("point") for x in xs]),
                "legit_blocked": _mean([x.get("legit_blocked_per_1000", {}).get("point") for x in xs])}
        out["gates"] = rec
    return out


def _agg_text(agg, nd=2, pct=False) -> str:
    if not agg:
        return "–"
    f = (lambda v: _f(100 * v, 1, True)) if pct else (lambda v: _f(v, nd, True))
    unit = " points" if pct else ""
    if agg.get("ci95") is None:
        return f"{f(agg['point'])}{unit} (one seed)"
    lo, hi = agg["ci95"]
    shared = ", shared test rows" if agg["fixed_data"] else ""
    return f"{f(agg['point'])}{unit} ({f(lo)} to {f(hi)}, {agg['n_seeds']} seeds{shared})"


def _process_questions(ps: dict, ds: str) -> dict:
    """Measured answers to questions 5-12 for the four process defenses on one dataset, as sentences (an empty dict
    where the experiment failed on every seed), from the final verdicts (Holm across each defense's comparisons);
    `unmeasured` in the summary lists what no experiment answers."""
    q = {d: {} for d in ("data_cleaning", "targeted_audits", "drift_detection", "release_gates")}
    V = ps.get("verdicts", {})
    ref, oof = "(clean + reference cleaning) minus clean refit", "(clean + out-of-fold cleaning) minus clean refit"
    if p := ps.get("poisoning"):
        cc = p["clean_comparisons"]
        secs = _dig(p, ("kinds", "unreported", "variants", "poisoned+cleaning", "cleaning_seconds", "mean"))

        def side(m, pct=False):
            return (f"reference cleaning {_agg_text(_dig(cc, (ref, m)), pct=pct)}, "
                    f"out-of-fold {_agg_text(_dig(cc, (oof, m)), pct=pct)}")

        def adaptive(kind, r):
            c = _dig(r, ("comparisons", "(adaptive poisoned + reference cleaning) minus adaptive poisoned"))
            kept, total = _dig(r, ("adaptive_poison_rows_train", "mean")), _dig(r, ("poison_rows_train", "mean"))
            return (f"{kind} poison: the adaptive poisoner keeps {_f(kept, 0)} of {_f(total, 0)} training rows, and "
                    f"reference cleaning then changes the value the scripted playbook moves by "
                    f"{_agg_text((c or {}).get('scripted_success'), pct=True)} and its own plan by "
                    f"{_agg_text((c or {}).get('plan_success'), pct=True)}")

        full = {k: r for k, r in p["kinds"].items() if k in ("unreported", "evasion")}
        q["data_cleaning"] = {
            "latency": "None at inference: cleaning runs before training.",
            "operational_cost": (f"Out-of-fold cleaning refits the model once per fold before every retraining "
                                 f"({_f(secs, 0)} s here); reference cleaning is one scoring pass of the production "
                                 "model. Both need an audited sample for their cut-offs."),
            "false_positives": f"On clean data, legitimate rows blocked per 1,000: {side('legit_blocked_per_1000')}.",
            "recall": f"On clean data, recall: {side('recall', pct=True)}.",
            "adaptive_adversary": "; ".join(adaptive(k, r) for k, r in full.items()) + ".",
            "knows_defense": "The adaptive poisoner knows both cleaning rules (see the adaptive adversary).",
            "shift": "Not measured."}
    if a := ps.get("audits"):
        rates = list(_dig(a, ("attackers", "adaptive", "rates")) or {})

        def per_rate(att, m, pct=False):
            name = "targeted audit minus no audit"
            return "; ".join(f"victims report {r.split('_', 1)[1]}: "
                             f"{_agg_text(_dig(a, ('attackers', att, 'rates', r, 'comparisons', name, m)), pct=pct)}"
                             for r in rates)

        q["targeted_audits"] = {
            "latency": "None at inference: audits run between deployment and retraining.",
            "operational_cost": (f"Investigating {_pct(_dig(a, ('audit_budget', 'mean')))} of allowed transactions per "
                                 "period, in the training and validation windows."),
            "false_positives": f"Legitimate rows blocked per 1,000, targeted minus no audit: "
                               f"{per_rate('adaptive', 'legit_blocked_per_1000')}.",
            "recall": f"Recall, targeted minus no audit: {per_rate('adaptive', 'recall', True)}.",
            "adaptive_adversary": f"Value moved by the adaptive attacker's replayed campaign, targeted minus no audit: "
                                  f"{per_rate('adaptive', 'replay_success', True)}.",
            "knows_defense": f"Value moved by the audit-aware attacker's replayed campaign, targeted minus no audit: "
                             f"{per_rate('audit_aware', 'replay_success', True)}.",
            "shift": "Not measured."}
    if d := ps.get("drift"):
        sc = d["scenarios"]
        dv = V.get("drift_detection", {}).get(ds, {})
        shares = sorted((float(k.split("_", 1)[1]), k) for k in sc if k.startswith("campaign_"))
        verdicts = [(s_, dv.get(f"alarm-rate excess over clean later: {k}", {}).get("verdict")) for s_, k in shares]
        if d.get("background_saturated"):
            fire_text = ("Not measurable here: the clean background already alarms on every window, so no campaign "
                         "can raise the alarm rate"
                         + (" (BAF's timestamps are months, so the monitor's reference and its later windows are two "
                            "different months)" if ds == "baf_base" else "") + ".")
        elif any(v == "inconclusive" for _, v in verdicts):
            fire_text = "Inconclusive: fewer than three seeds."
        else:  # the smallest tested share from which every larger share alarms measurably above background
            low = next((s_ for i, (s_, _) in enumerate(verdicts)
                        if all(v == "helps" for _, v in verdicts[i:])), None)
            if low is None:
                fire_text = "No campaign share tested, with every larger one, alarms measurably above background."
            else:
                fire_text = (f"Campaigns alarm measurably above background from {low:.1%} of traffic up (every "
                             "larger share tested does too); an attacker who knows the monitor stays below that.")
        q["drift_detection"] = {
            "latency": (f"{_f(_dig(d, ('monitor_ms_per_window', 'mean')), 1)} ms of computation per window of "
                        f"{_f(_dig(d, ('window', 'mean')), 0)} transactions; alarms arrive per window, not per "
                        "transaction."),
            "operational_cost": (f"Every alarm needs triage; the clean background alarms on "
                                 f"{_pct(_dig(sc, ('clean_later', 'either', 'mean')))} of windows here."),
            "false_positives": "Not applicable: an alarm triggers no action here.",
            "recall": "Not applicable: an alarm triggers no action here.",
            "adaptive_adversary": fire_text,
            "knows_defense": "See the adaptive adversary: the campaign-share sweep is the monitor-aware attacker.",
            "shift": (f"Amount shift: alarm-rate excess {_agg_text(_dig(sc, ('amount_shift', 'excess')), pct=True)}; "
                      f"tripled fraud rate: {_agg_text(_dig(sc, ('prevalence_x3', 'excess')), pct=True)}.")}
    if g := ps.get("gates"):
        ga, pc, pe = g.get("gate_aware", {}), g.get("poisoned_calls", {}), g.get("promoted_effects", {})
        rules = "; ".join(f"{r}: {_agg_text(g['rules'][r]['errors_minus_no_gate'])}" for r in ("strict", "lenient"))

        def shipped(key, nd, pct=False):
            out_ = []
            for r in ("strict", "lenient", "no_gate"):
                e = pe.get(r) or {}
                v = e.get(key)
                out_.append(f"{r.replace('_', ' ')} –" if v is None else
                            f"{r.replace('_', ' ')} {_f(v * (100 if pct else 1), nd, True)}{' points' if pct else ''} "
                            f"over {e.get('n', 0)} promoted")
            return "; ".join(out_)

        ps_, pl_ = pc.get("strict") or {}, pc.get("lenient") or {}
        gate_secs = _f(_dig(g, ("gate_seconds_per_seed", "mean")), 1)
        aware = (f"The gate-aware poisoner (its poison shaped outside the gate's playbook) was promoted by the strict "
                 f"rule {ga.get('strict', 0)} of {ga.get('decisions', 0)} times and by the lenient rule "
                 f"{ga.get('lenient', 0)} times; it was truly worse {ga.get('truly_worse', 0)} times, "
                 f"{ga.get('missed_by_playbook', 0)} of them only on the attack the gate cannot see.")
        q["release_gates"] = {
            "latency": "None at inference: runs once per candidate release.",
            "operational_cost": (f"{gate_secs} s per seed to evaluate every challenger on the gate partition and its "
                                 "red-team grid (fitting the challengers is the retraining's cost, not the gate's); "
                                 "needs an audited gate partition."),
            "false_positives": ("Legitimate rows blocked per 1,000 by the models each rule ships, against the "
                                "champion on test: " + shipped("legit_blocked", 2) + "."),
            "recall": ("Recall of the models each rule ships, against the champion on test: "
                       + shipped("recall", 1, True) + "."),
            "adaptive_adversary": (f"Errors minus deploying every challenger: {rules}. On the poisoned challengers "
                                   f"({ps_.get('decisions', 0)} decisions, {ps_.get('truly_worse', 0)} truly worse) "
                                   f"the strict rule promoted {ps_.get('promoted', 0)} and the lenient rule "
                                   f"{pl_.get('promoted', 0)}."),
            "knows_defense": aware if ga.get("decisions") else "Not measured.",
            "shift": "Not measured."}
    return q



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
                             "n_adversarial", "n_iter")}
    for v in ("A0R0", "A1R0", "A0R1", "A1R1"):
        out["latency"][v] = {sig: {k: avg(lambda m, v=v, sig=sig, k=k: m["latency"][v][sig][k])
                                   for k in ("batch_ms_per_1000", "single_ms_p50", "single_ms_p99")}
                             for sig in ("model", "ensemble", "ood")}
        out["latency"][v]["load"] = avg(lambda m, v=v: m["latency"][v]["load_average_1min"])
    out["latency"]["features"] = avg(lambda m: m["latency"]["features_batch_ms_per_1000"])
    for v in ("A0R0", "A1R0"):
        out["latency"][f"{v}_iter"] = out["models"][v]["n_iter"]
    per_cell: dict = {}
    for s in seeds:
        for c, x in s.meta.get("latency", {}).get("decision_us_per_row", {}).items():
            per_cell.setdefault(c, []).append(x)
    out["latency"]["decision_us_per_row"] = {c: _mean(v) for c, v in per_cell.items()}
    # the full stack's deferral split on each confirmation seed (a leave-one-out row for a source that defers
    # nothing in the full stack measures the re-tuning of the other sources, not that source)
    out["full_stack_shares"] = [s.meta["policies"][FULL]["def"]["shares"] for s in seeds
                                if s.phase == "confirm" and FULL in s.meta.get("policies", {})]
    out["realised_share"] = {}  # share of clean legitimate rows each single defers (all traffic: stage1 deferred)
    for f in system.FACTORS:
        c = DEPLOY[f]
        vals = [s.meta["policies"][c].get("realised_share") for s in seeds if c in s.meta.get("policies", {})]
        vals = [v for v in vals if v]
        if vals:
            out["realised_share"][c] = {k: _mean([v[k] for v in vals]) for k in ("clean", "shift")}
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
    "fraud cost by amount": {"_fraud_weight": "amount"},  # a fraud counts in proportion to its amount
}
SENSITIVITY_B = 400  # the sensitivity table's bootstrap replicates at most (each of its settings re-costs every seed)


def sensitivity(seeds, cfg, B, targets: dict[str, str], threat: str) -> dict:
    """Cheapest system among the baseline and `targets` under each cost setting (descriptive: chosen and measured on
    the same data). Attack choices do not depend on the defender's costs; thresholds stay as tuned. 'Fraud cost by
    amount' weights every fraud by its amount over the mean test-fraud amount (datasets without amounts: unchanged)."""
    out = {}
    for name, over in SENSITIVITY.items():
        over = dict(over)
        weight = over.pop("_fraud_weight", "unit")
        c2 = _merge(cfg, over)
        cells, rep, _ = stats.pooled(seeds, c2, B, threat, metrics=("cost",), fraud_weight=weight)
        cand = {"baseline": "-", **{k: v for k, v in targets.items() if v in cells}}
        point = {k: rep["cost"][0, cells.index(v)] for k, v in cand.items()}
        best = min(point, key=point.get)
        d = stats.summarise(rep["cost"][:, cells.index(cand[best])] - rep["cost"][:, cells.index("-")])
        out[name] = {"best": best, "cell": cand[best], "cost": float(point[best]),
                     "baseline_cost": float(point["baseline"]), "vs_baseline": d}
    return out


def recorded_config(by: dict, manifest: dict) -> dict:
    """The effective configuration the outcomes were produced with (recorded with every seed), never the current
    code's defaults merged into the raw file."""
    eff = manifest.get("effective_config") or next((s.meta["effective_config"] for ss in by.values() for s in ss
                                                    if "effective_config" in s.meta), None)
    if eff is not None:
        cfg = json.loads(json.dumps(eff))
        cfg["_raw"] = manifest.get("config") or next((s.meta.get("config") for ss in by.values() for s in ss), {})
        return cfg
    raw = manifest.get("config") or next((s.meta["config"] for ss in by.values() for s in ss if "config" in s.meta),
                                         None)
    if raw is None:
        raise ValueError("no recorded configuration; pass the config file explicitly")
    return {**_merge(DEFAULTS, raw), "_raw": raw}


def consistent_seeds(by: dict, cfg: dict) -> tuple[dict, dict]:
    """Keep the configured seeds (screening seeds saved as screening, confirmation seeds as confirmation) and check
    that every kept seed was produced by one code version and one configuration: a report never mixes them."""
    keep, stamps = {}, set()
    for ds, seeds in by.items():
        ok = [s for s in seeds if (s.phase == "screen" and s.seed in cfg["seeds"])
              or (s.phase == "confirm" and s.seed in cfg["confirm_seeds"])]
        keep[ds] = ok
        stamps |= {(s.meta.get("code_hash"), s.meta.get("config_hash")) for s in ok}
    if len(stamps) > 1:
        raise ValueError(f"the run mixes code or configuration versions {sorted(map(str, stamps))}; rerun the stale "
                         "seeds (the runner recomputes them) before reporting")
    code, conf = next(iter(stamps), (None, None))
    return keep, {"code_hash": code, "config_hash": conf}


def analyse(run_dir: Path, config_path: Path | None = None, allow_other_code: bool = False) -> dict:
    """Everything the reports print, from a run's stored outcomes. The outcomes are re-costed by stats.py,
    system.py and design.py as they are on disk now, so a run produced by other code is refused unless
    `allow_other_code` (then both hashes are printed in the reports)."""
    from fraud_detection.defenses import runner as _runner

    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text()) if (run_dir / "manifest.json").exists() else {}
    by = stats.load_run(run_dir)
    if config_path:
        cfg = load_config(config_path)
    else:
        cfg = recorded_config(by, manifest)
    by, stamp = consistent_seeds(by, cfg)
    stamp["report_code_hash"] = _runner.code_hash()
    stamp["report_rules_hash"] = _rules_hash()
    if stamp.get("code_hash") and stamp["code_hash"] != stamp["report_code_hash"]:
        if not allow_other_code:
            raise ValueError(f"the outcomes were produced by code {stamp['code_hash']} but would be re-costed by code "
                             f"{stamp['report_code_hash']}; rerun the experiment, or pass allow_other_code "
                             "(fraud-defense report --allow-other-code) to report anyway with both hashes printed")
        stamp["other_code"] = True
    B = int(cfg["bootstrap"])
    sel_path = run_dir / "selection.json"
    sel = json.loads(sel_path.read_text()) if sel_path.exists() else {}
    out = {"run": run_dir.name, "config": cfg.get("_raw", {}),
           "effective_config": {k: v for k, v in cfg.items() if not k.startswith("_")}, "selection": sel,
           "stamp": stamp, "datasets": {}}
    out["redteam_study"] = _redteam_xref()  # the red-team study's numbers the comparison cites (None: no summary)
    for ds, seeds in by.items():
        screen = [s for s in seeds if s.phase == "screen"]
        confirm = [s for s in seeds if s.phase == "confirm"]
        if not screen:
            continue
        s1 = stage1(seeds, cfg, B)
        base = s1["threats"]
        inert = base["whitebox"]["baseline"]["loss"]["point"] - base["none"]["baseline"]["loss"]["point"] < INERT_GAP
        rec = {"seeds": {"screen": sorted(s.seed for s in screen), "confirm": sorted(s.seed for s in confirm)},
               "diagnostics": diagnostics(seeds), "fixed_data": stats.fixed_data(seeds), "attack_inert": bool(inert),
               "stage1": s1, "stage2": stage2(screen, cfg, B, THREATS), "process": process_summary(seeds),
               "usage": {th: threat_usage(screen, th) for th in THREATS if th != "none"}}
        if confirm:
            in_sample = bool({s.meta.get("test_hash") for s in screen} & {s.meta.get("test_hash") for s in confirm}
                             - {None})
            rec["stage3"] = stage3(confirm, cfg, B, sel, ds, in_sample)
            rec["stage3"]["shares"] = _target_shares(confirm, rec["stage3"]["targets"])
            tg = {k: v for k, v in rec["stage3"]["targets"].items() if not k.startswith("full stack without")}
            rec["sensitivity"] = {th: sensitivity(confirm, cfg, min(B, SENSITIVITY_B), tg, th)
                                  for th in ("none", "realistic")}
            rec["usage_full"] = {th: threat_usage(confirm, th, FULL) for th in ("adaptive", "realistic")}
            rec["usage_selected"] = _usage_selected(confirm, sel, ds)
            rec["stage2_confirm"] = stage2(confirm, cfg, B, THREATS) if _ran_factorial(confirm) else {}
        out["datasets"][ds] = rec
    _holm_process(out)
    for ds, rec in out["datasets"].items():  # measured answers, from the final (Holm-adjusted) verdicts
        if rec.get("process", {}).get("seeds"):
            rec["process"]["questions"] = _process_questions(rec["process"], ds)
    out.update(_review_sweep(run_dir, by, cfg, out))  # the review assumptions varied, when <run>-sweep exists
    rounds = rounds_summary(run_dir, out, by, cfg)
    if rounds is not None:
        out["rounds"] = rounds
    out["cards"] = cards(out)
    out["conclusions"] = conclusions(out)
    return out


def _holm_process(out: dict) -> None:
    """Holm across each process defense's comparisons of one role on every dataset (the family the conclusions
    draw on: 'does data cleaning help anywhere' is one question over all its primary comparisons). Each record's
    final verdict uses the adjusted p, its interval and the seed-sign rule; the unadjusted one is kept beside it."""
    groups: dict = {}
    for rec in out["datasets"].values():
        for defense, per in (rec.get("process", {}).get("verdicts") or {}).items():
            for comps in per.values():
                for v in comps.values():
                    groups.setdefault((defense, v.get("role", "primary")), []).append(v)
    for rows in groups.values():
        idx = [i for i, v in enumerate(rows) if v.get("p") is not None and not v.get("saturated")]
        for i, a in zip(idx, stats.holm([rows[i]["p"] for i in idx]) if idx else [], strict=True):
            rows[i]["p_holm"] = a
        for v in rows:
            v["verdict_unadjusted"] = v["verdict"]
            v["family_size"] = len(idx)
            v["verdict"] = _process_verdict(v, PROCESS_LOWER_IS_BETTER[v["metric"]], "p_holm") \
                if v.get("p_holm") is not None else "inconclusive"


# ------------------------------------------------------------------------------------------------ cards
def _count(out: dict, get, attack: bool = False) -> tuple[int, int, int]:
    """(helps, hurts, datasets counted) for a verdict getter; attack threats skip attack-inert datasets."""
    h = x = n = 0
    for rec in out["datasets"].values():
        if attack and rec["attack_inert"]:
            continue
        v = get(rec)
        if v is None or v == "identical":  # an inactive system is not a test of the defense there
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
def _rank_row(rec: dict, th: str, f: str) -> dict | None:
    """A single's stage-1 row for ranking against the other defenses: human review against the baseline (its own
    row is against the abstention band without analysts, the other defenses' against the baseline)."""
    rows = rec["stage1"]["threats"][th]["rows"]
    return rows.get(H_BASE) if f == "H" else rows.get(f)


def _rank_row_shift(rec: dict, sc: str, f: str) -> dict | None:
    """The same row under a distribution shift (stage 1, no attack)."""
    rows = rec["stage1"]["scenarios"][sc]["rows"]
    return rows.get(H_BASE) if f == "H" else rows.get(f)


def _beats(rec: dict, th: str, f: str, g: str) -> str | None:
    """Verdict of single f against single g (lower cost is better), from the pairwise family of the column."""
    pw = rec["stage1"]["threats"][th].get("pairwise", {})
    if f"{f}>{g}" in pw:
        return pw[f"{f}>{g}"]["verdict"]
    v = pw.get(f"{g}>{f}", {}).get("verdict")
    return {"helps": "hurts", "hurts": "helps"}.get(v, v)


def _counted(rec: dict, th: str) -> bool:
    """Attack threats skip datasets where no attack moves value (their attack columns say nothing about attacks)."""
    return th == "none" or th in SCENARIOS or not rec["attack_inert"]


def conclusions(out: dict) -> dict:
    """Fixed rules, applied over datasets (attack threats skip datasets where no attack moves value; the white-box
    bound is never one of the threats a rule counts):
    - best defense for a threat, and for each distribution shift (clean traffic): the single with the most datasets
      where it helps minus datasets where it hurts (Holm-significant cost change against the baseline, same sign on
      every seed where it changed anything; human review ranked on its band against the baseline), then the most
      datasets helped, then the lowest mean relative cost change; named only if it helps on more datasets than it
      hurts. A dataset where its ranked row is identical (it decides exactly like the baseline) is no test of it: left
      out of its counts and its mean. Reported with whether it significantly beats the runner-up head to head, per
      dataset where the two differ (under the threats only: the shifts have no pairwise family);
    - no measurable benefit: no comparison of the defense against its reference, under any threat or shift on any
      dataset, survives Holm across that defense's own comparisons (and the seed-sign rule);
    - unacceptable trade-off, per dataset: raises cost under the realistic attacker (worse under the threat it is
      meant for), or raises cost on clean traffic and lowers it under no attack threat, or blocks over 25% more
      legitimate transactions than its reference with no cost reduction on clean traffic in exchange;
    - priced trade-off, per dataset: raises cost on clean traffic but lowers it under at least one attack threat;
    - best combination, per dataset and selection threat: the screened run selected on screening seeds under that
      threat, measured on confirmation seeds against the baseline and against the selected best single, and under
      the amount shift;
    - simplest model is better, per dataset and selection threat: the selected best combination does not
      significantly beat the baseline on confirmation seeds (in-sample on a fixed-data dataset);
    - redundant, harmful and synergistic pairs: the stage-2 labels (see the ablation report), per dataset and threat;
    - replication: a label replicates when the confirmation seeds, which ran the same screened runs, give the same
      pair under the same threat the same kind (so the same interaction sign) by the same rules; a significant main
      effect when its verdict there is the same; labels and significant main effects found there only are counted
      apart; datasets whose confirmation seeds reuse the screening rows are not counted;
    - no better than doing nothing: the baseline's cost interval against allowing everything includes zero or is
      worse (under a saturating attack, blocking nothing costs about as much);
    - knowledge defeats it: helps against the unaware adaptive attacker but not against the same attacker that knows
      the defenses (the two probe the same number of plans, so only knowledge differs);
    - attack-blind: on a dataset, no realistic attack moves value against it at all (it ignores every field the
      attacker controls): its robustness is by construction and comes with its clean-traffic cost;
    - unresolved vulnerabilities: per dataset, the share of fraud value the unconstrained adaptive attacker and the
      white-box bound of the grid still move against the selected best combination (or the baseline), next to the
      share the frauds move against it with no attack (what the attacks add is the difference).
    """
    dsets = out["datasets"]
    best = {}
    for th in (*MAIN, *SCENARIOS):  # the threats, then the distribution shifts (clean traffic, same rule)
        rank_row = _rank_row_shift if th in SCENARIOS else _rank_row
        scores = []
        for f in system.FACTORS:
            helps, hurts, rels = 0, 0, []
            for rec in dsets.values():
                if not _counted(rec, th):
                    continue
                r = rank_row(rec, th, f)
                if r:
                    helps += r["verdict"]["cost"] == "helps"
                    hurts += r["verdict"]["cost"] == "hurts"
                    if not r.get("identical"):  # an inactive system is not a test: its 0% stays out of the mean
                        rels.append(r["cost_rel"]["point"])
            scores.append((helps - hurts, helps, -(_mean(rels) or 0), hurts, f))
        scores.sort(reverse=True)
        top, runner = scores[0][4], scores[1][4]
        h2h = {} if th in SCENARIOS else {  # the shifts have no pairwise family; identical (or missing): no test
            ds: v for ds, rec in dsets.items()
            if _counted(rec, th) and (v := _beats(rec, th, top, runner)) not in (None, "identical")}
        not_allow = []
        for ds, rec in dsets.items():
            r = rank_row(rec, th, top) if _counted(rec, th) else None
            if r and r["verdict"]["cost"] == "helps" and (r.get("vs_allow") or {}).get("verdict") != "helps":
                not_allow.append(ds)
        support = {}  # active seeds behind each dataset the top defense helps on
        for ds, rec in dsets.items():
            r = rank_row(rec, th, top) if _counted(rec, th) else None
            if r and r["verdict"]["cost"] == "helps":
                n = len(r["seed_diff"]["cost"])
                support[ds] = [n - r.get("inactive_seeds", 0), n]
        tested = [ds for ds, rec in dsets.items()  # where the top defense is a test (not identical to the baseline)
                  if _counted(rec, th) and (r := rank_row(rec, th, top)) and not r.get("identical")]
        shift_hurts = [{"dataset": ds, "scenario": sc, "rel": r["cost_rel"]["point"]}
                       for ds, rec in dsets.items() for sc in SCENARIOS
                       if (r := _rank_row_shift(rec, sc, top)) and r["verdict"]["cost"] == "hurts"]
        named = top if scores[0][1] > 0 and scores[0][0] > 0 else None
        best[th] = {"defense": named,
                    "datasets_helped": scores[0][1], "datasets_hurt": scores[0][3], "datasets_tested": len(tested),
                    "active_seeds": support if named else {}, "shift_hurts": shift_hurts if named else [],
                    "runner_up": runner if scores[1][1] > 0 and scores[1][0] > 0 else None, "beats_runner_up": h2h,
                    "not_cheaper_than_allowing_everything_on": not_allow if named else [],
                    "ranking": [(f, h, x, -r) for _, h, r, x, f in scores]}
    never, tradeoff, priced, knowledge, blind = [], [], [], [], {}
    for f in system.FACTORS:
        tests = []  # every comparison of the defense against its own reference that changes anything: one family
        for rec in dsets.values():
            for th in MAIN:
                r = rec["stage1"]["threats"][th]["rows"].get(f)
                if _counted(rec, th) and r and not r.get("identical"):
                    tests.append(r)
            for sc in SCENARIOS:
                r = rec["stage1"]["scenarios"][sc]["rows"].get(f)
                if r and not r.get("identical"):
                    tests.append(r)
        adj = stats.holm([r["diff"]["cost"]["p"] for r in tests]) if tests else []
        survives = [r for r, p in zip(tests, adj, strict=True)
                    if p < 0.05 and r["diff"]["cost"]["ci95"][1] < 0
                    and len(_active(r["seed_diff"]["cost"])) >= min(2, len(r["seed_diff"]["cost"]))
                    and all(d < 0 for d in _active(r["seed_diff"]["cost"]))]
        if tests and not survives:
            never.append({"defense": f, "comparisons": len(tests),
                          "column_level_reductions": sum(r["verdict"]["cost"] == "helps" for r in tests)})
        hurt_real, hurt_clean, paid, fp, defeated = [], [], [], [], []
        for ds, rec in dsets.items():
            st = rec["stage1"]["threats"]

            def vc(th, rec=rec, f=f):
                return rec["stage1"]["threats"][th]["rows"].get(f, {}).get("verdict", {}).get("cost")

            attacks_counted = ATTACKS if not rec["attack_inert"] else []

            def beats_allow(th, rec=rec, f=f):
                r = rec["stage1"]["threats"][th]["rows"].get(f, {})
                return (r.get("vs_allow") or {}).get("verdict") == "helps"

            helps_attack = [th for th in attacks_counted if vc(th) == "helps" and beats_allow(th)]
            helps_but_not_allow = [th for th in attacks_counted if vc(th) == "helps" and not beats_allow(th)]
            realistic_hurts = not rec["attack_inert"] and vc("realistic") == "hurts"
            if realistic_hurts:
                hurt_real.append(ds)
            elif vc("none") == "hurts" and not helps_attack and not helps_but_not_allow:
                hurt_clean.append(ds)
            elif vc("none") == "hurts" and (helps_attack or helps_but_not_allow):
                paid.append({"dataset": ds, "helps_under": helps_attack,
                             "beats_baseline_not_allowing_everything_under": helps_but_not_allow})
            r = st["none"]["rows"].get(f)
            if r and r["verdict"]["legit_blocked"] == "hurts" and r["verdict"]["cost"] != "helps" and \
                    r["diff"]["legit_blocked"]["point"] > 0.25 * max(r["ref_abs"]["legit_blocked"], 1e-9):
                fp.append(ds)
            kv = (rec["stage1"].get("knowledge") or {}).get(f, {})
            if not rec["attack_inert"] and vc("unaware") == "helps" and kv.get("verdict") == "hurts":
                defeated.append({"dataset": ds, "effect": {k: kv[k] for k in ("point", "ci95", "p_holm")},
                                 "kind": "weakened" if vc("realistic") == "helps" else "defeated"})
            if not rec["attack_inert"] and f in st["realistic"].get("blind", []):
                blind.setdefault(f, []).append(ds)
        if hurt_real or hurt_clean or fp:
            def size(ds, th, metric="cost", f=f):
                r = dsets[ds]["stage1"]["threats"][th]["rows"][f]
                d, ref = r["diff"][metric], r["ref_abs"][metric]
                n = len(r["seed_diff"][metric])
                return {**d, "relative": d["point"] / ref if ref else None,
                        "active": [n - sum(abs(x) <= ZERO for x in r["seed_diff"][metric]), n]}

            tradeoff.append({"defense": f, "realistic_hurts_on": hurt_real, "clean_hurts_no_gain_on": hurt_clean,
                             "more_false_blocks_on": fp,
                             "effects": {"realistic": {ds: size(ds, "realistic") for ds in hurt_real},
                                         "clean": {ds: size(ds, "none") for ds in hurt_clean},
                                         "false_blocks": {ds: size(ds, "none", "legit_blocked") for ds in fp}}})
        if paid:
            priced.append({"defense": f, "where": paid})
        if defeated:
            knowledge.append({"defense": f, "defeated_on": defeated})
    unacceptable_on = {t["defense"]: set(t.get("realistic_hurts_on", []) + t.get("clean_hurts_no_gain_on", [])
                                         + t.get("more_false_blocks_on", [])) for t in tradeoff}
    combos, simplest, vuln, doing_nothing, pairs = {}, {}, {}, {}, []
    sel = out.get("selection", {}).get("per_dataset", {})
    allow_confirmed = {}  # confirmation seeds: which confirmed systems beat allowing everything under the attacks
    for ds, rec in dsets.items():
        ths = (ATTACKS if not rec["attack_inert"] else []) + ["none"]
        doing_nothing[ds] = [th for th in ths
                             if rec["stage1"]["threats"][th]["allow_minus_baseline"]["cost"]["ci95"][0] <= 0]
        s3 = rec.get("stage3")
        if s3 and not s3.get("in_sample") and not rec["attack_inert"]:
            for th in ("realistic", "adaptive"):
                rows = {r["cell"]: (r.get("vs_allow") or {}).get("verdict") for r in s3["threats"][th]["rows"].values()}
                allow_confirmed.setdefault(ds, {})[th] = {
                    "systems": len(rows), "cheaper": sorted(c for c, v in rows.items() if v == "helps"),
                    "dearer": sorted(c for c, v in rows.items() if v == "hurts")}
        for th in MAIN:
            if not _counted(rec, th):
                continue
            for k, pr in rec["stage2"][th]["pairs"].items():
                if pr["kind"]:
                    pairs.append({"dataset": ds, "threat": th, "pair": k, "kind": pr["kind"],
                                  "detail": pr.get("redundant_detail"), "interaction": pr["interaction"]["point"]})
        s3 = rec.get("stage3")
        if not s3 or ds not in sel:
            continue
        simplest[ds], combos[ds] = {}, {}
        in_sample = bool(s3.get("in_sample"))
        for th in stats.SELECTION_THREATS:
            pick = sel[ds].get(th, {}).get("best_run")
            if pick is None:
                continue
            t = s3["threats"].get(th)
            single = sel[ds][th]["best_single"]
            conf = t["confirmatory"].get(f"best screened run minus best single ({th})") if t else None
            inert = bool(rec["attack_inert"]) and th != "none"
            if pick == "-":  # screening found nothing better than the baseline itself
                row = None
                simplest[ds][th] = {"answer": "yes", "simplest": True, "in_sample": in_sample, "inert": inert,
                                    "why": "screening selected the baseline itself"}
            else:
                row = next((r for n, r in t["rows"].items()
                            if n.startswith("best screened run (") and r["cell"] == pick), None) if t else None
                if row is None:
                    continue
                d = row["diff"]["cost"]
                answer = ("no" if row["verdict"]["cost"] == "helps" else
                          "yes" if d["point"] >= 0 else
                          "not shown (seeds disagree)" if row["verdict"]["cost"] == "inconsistent across seeds" else
                          "not shown")  # not shown: cheaper, but not significantly
                simplest[ds][th] = {"answer": answer, "simplest": answer != "no", "in_sample": in_sample,
                                    "inert": inert, "diff": d, "p_holm": d.get("p_holm")}
            shift = next((r for r in s3.get("scenarios", {}).get("amount_shift", {}).get("rows", {}).values()
                          if r["cell"] == pick), None)
            combos[ds][th] = {"cell": pick, "best_single": single,
                              "cost": row["abs"]["cost"] if row else t["baseline"]["cost"]["point"],
                              "baseline_cost": t["baseline"]["cost"]["point"],
                              "vs_baseline": row["diff"]["cost"] if row else None,
                              "verdict": row["verdict"]["cost"] if row else "baseline selected",
                              "best_single_identical": bool((t["rows"].get(f"best single ({th})") or {}).get(
                                  "identical")) if t else False,
                              "vs_best_single": conf["diff"]["cost"] if conf else None,
                              "verdict_vs_single": conf["verdict"]["cost"] if conf else None,
                              "shift_vs_baseline": shift["diff"]["cost"] if shift else None,
                              "shift_verdict": shift["verdict"]["cost"] if shift else None,
                              "seed_diff": row["seed_diff"]["cost"] if row else None,
                              "vs_allow": (row.get("vs_allow") if row else
                                           {**{k: -v for k, v in t["allow_minus_baseline"]["cost"].items()
                                               if k == "point"},
                                            "ci95": [-x for x in t["allow_minus_baseline"]["cost"]["ci95"][::-1]]}),
                              "unacceptable_factors": sorted(
                                  f for f in system.FACTORS if f in pick and ds in unacceptable_on.get(f, set())),
                              "in_sample": in_sample, "inert": inert}
            if th == "realistic":
                n0, ra, a, wb = (s3["threats"][k] for k in ("none", "realistic", "adaptive", "whitebox"))
                nr = next((r for r in n0["rows"].values() if r["cell"] == pick), None)
                rr = next((r for r in ra["rows"].values() if r["cell"] == pick), None)
                ar = next((r for r in a["rows"].values() if r["cell"] == pick), None)
                wr = next((r for r in wb["rows"].values() if r["cell"] == pick), None)
                vuln[ds] = {"cell": pick,
                            "clean_loss": nr["abs"]["loss"] if nr else n0["baseline"]["loss"]["point"],
                            "realistic_loss": rr["abs"]["loss"] if rr else ra["baseline"]["loss"]["point"],
                            "realistic_catch": rr["abs"]["catch"] if rr else ra["baseline"]["catch"]["point"],
                            "adaptive_loss": ar["abs"]["loss"] if ar else a["baseline"]["loss"]["point"],
                            "adaptive_catch": ar["abs"]["catch"] if ar else a["baseline"]["catch"]["point"],
                            "whitebox_loss": wr["abs"]["loss"] if wr else wb["baseline"]["loss"]["point"],
                            "baseline_clean_loss": n0["baseline"]["loss"]["point"],
                            "baseline_realistic_loss": ra["baseline"]["loss"]["point"],
                            "baseline_adaptive_loss": a["baseline"]["loss"]["point"],
                            "baseline_whitebox_loss": wb["baseline"]["loss"]["point"],
                            "inert": rec["attack_inert"], "in_sample": in_sample}
    process = {}
    for ds, rec in dsets.items():
        for defense, per in (rec.get("process", {}).get("verdicts") or {}).items():
            for d, comps in per.items():
                if d != ds:
                    continue
                for name, v in comps.items():
                    process.setdefault(defense, []).append({"dataset": ds, "comparison": name, **v})
    cross = {}  # the cross-dataset minimal combination (factors helping on 3/4 of datasets), confirmed per dataset
    for th, c in (out.get("selection", {}).get("global_minimal") or {}).items():
        per = {}
        for ds, rec in dsets.items():
            s3 = rec.get("stage3")
            t = (s3 or {}).get("threats", {}).get(th)
            r = t["rows"].get(f"cross-dataset minimal ({th})") if t else None
            if r:
                per[ds] = {"verdict": r["verdict"]["cost"], "diff": r["diff"]["cost"],
                           "in_sample": bool(s3.get("in_sample")), "inert": bool(rec["attack_inert"]) and th != "none"}
        cross[th] = {"cell": c, "per_dataset": per,
                     "helps_on": sorted(ds for ds, v in per.items() if v["verdict"] == "helps"),
                     "hurts_on": sorted(ds for ds, v in per.items() if v["verdict"] == "hurts")}
    full = {}  # the full stack on confirmation seeds: against the baseline, the selected minimal combination against
    # it, and the factors whose leave-one-out row is significant inside it
    for ds, rec in dsets.items():
        s3 = rec.get("stage3")
        if not s3:
            continue
        shares = rec.get("diagnostics", {}).get("full_stack_shares") or []
        idle = sorted(f for f in DEFER_ONLY if shares and all((x or {}).get(f, 0.0) <= ZERO for x in shares))
        per = {}
        for th in stats.SELECTION_THREATS:
            t = s3["threats"].get(th)
            r = t["rows"].get("full stack") if t else None
            if not r:
                continue
            m = t["confirmatory"].get(f"minimal combination minus full stack ({th})")
            per[th] = {"verdict": r["verdict"]["cost"], "diff": r["diff"]["cost"],
                       "minimal_minus_full": m["diff"]["cost"] if m else None,
                       "minimal_verdict": m["verdict"]["cost"] if m else None,
                       "raise_cost": sorted(f for f, ab in t["ablation"].items() if ab["verdict"]["cost"] == "hurts"),
                       "lower_cost": sorted(f for f, ab in t["ablation"].items() if ab["verdict"]["cost"] == "helps")}
        full[ds] = {"in_sample": bool(s3.get("in_sample")), "inert": bool(rec["attack_inert"]), "idle": idle,
                    "threats": per}
    inconclusive, process_findings = [], {}
    for defense, rows in process.items():
        primary = [r for r in rows if r.get("role", "primary") == "primary"]
        side = [r for r in rows if r.get("role") == "side_effect"]
        threat = [r for r in rows if r.get("role") == "threat"]
        f = {"comparisons": len(primary), "family_size": max((r.get("family_size", 0) for r in primary), default=0),
             "helps_on": sorted({r["dataset"] for r in primary if r["verdict"] == "helps"}),
             "hurts_on": sorted({r["dataset"] for r in primary if r["verdict"] == "hurts"}),
             "decided_on": sorted({r["dataset"] for r in primary if r["verdict"] != "inconclusive"}),
             "side_effects_hurt": [{"dataset": r["dataset"], "comparison": r["comparison"]} for r in side
                                   if r["verdict"] == "hurts"],
             "threat_shown_on": sorted({r["dataset"] for r in threat if r["verdict"] == "hurts"}),
             "threat_decided_on": sorted({r["dataset"] for r in threat if r["verdict"] != "inconclusive"})}
        process_findings[defense] = f
        if f["side_effects_hurt"] or f["hurts_on"]:
            tradeoff.append({"defense": defense, "realistic_hurts_on": [], "clean_hurts_no_gain_on": f["hurts_on"],
                             "more_false_blocks_on": [], "side_effects": f["side_effects_hurt"], "process": True})
        if f["helps_on"]:
            continue
        if not f["decided_on"]:  # too few seeds (or failed experiments) to say anything
            inconclusive.append({"defense": defense, "comparisons": len(primary)})
        else:
            never.append({"defense": defense, "comparisons": len(primary), "process": True})
    price = {ds: _price_rows(rec, sel.get(ds, {})) for ds, rec in dsets.items() if rec.get("stage3")}
    fragile: dict = {}  # significantly dearer under a distribution shift: singles (all seeds), confirmed systems
    for f in system.FACTORS:
        for ds, rec in dsets.items():
            for sc in SCENARIOS:
                r = _rank_row_shift(rec, sc, f)
                if r and r["verdict"]["cost"] == "hurts":
                    fragile.setdefault(f, []).append({"dataset": ds, "scenario": sc, "diff": r["diff"]["cost"],
                                                      "rel": r["cost_rel"]["point"]})
    fragile_systems = [{"dataset": ds, "cell": r["cell"], "kinds": r["kinds"], "scenario": sc, **x}
                       for ds, rows in price.items() for r in rows if any(k != "best single" for k, _ in r["roles"])
                       for sc, x in r["shifts"].items() if x and x["verdict"] == "hurts"]
    inside: dict = {}  # raises cost inside combinations: screening main effect, or leave-one-out of the full stack
    for f in system.FACTORS:
        for ds, rec in dsets.items():
            s3 = rec.get("stage3") or {}
            for th in ("none", "realistic"):
                if not _counted(rec, th):
                    continue
                e = (rec.get("stage2", {}).get(th, {}).get("effects") or {}).get(f)
                if e and e.get("verdict") == "hurts":
                    inside.setdefault(f, []).append({"dataset": ds, "threat": th, "where": "main effect",
                                                     "effect": {k: e[k] for k in ("point", "ci95")}})
                ab = (s3.get("threats", {}).get(th, {}).get("ablation") or {}).get(f)
                if ab and ab["verdict"]["cost"] == "hurts":
                    shares = rec.get("diagnostics", {}).get("full_stack_shares") or []
                    idle = f in DEFER_ONLY and bool(shares) and all((x or {}).get(f, 0.0) <= ZERO for x in shares)
                    inside.setdefault(f, []).append({"dataset": ds, "threat": th, "where": "full stack", "idle": idle,
                                                     "effect": {k: ab["diff"]["cost"][k] for k in ("point", "ci95")}})
    process_threats = _process_threats(dsets, process_findings)
    _mark_idle(dsets, combos, price)  # deferral-only sources that defer nothing in a confirmed system (‡)
    recency = _recency_redundancy(dsets, tradeoff)  # calibration against re-tuning on its own partition
    return {"best_defense_per_threat": best, "no_measurable_benefit": never, "unacceptable_tradeoffs": tradeoff,
            "priced_tradeoffs": priced, "defeated_by_knowledge": knowledge, "attack_blind": blind,
            "best_combination": combos, "simplest_is_best": simplest, "pairs": pairs,
            "replication": _replication(dsets), "redundant_with_control": recency,
            "no_better_than_nothing": doing_nothing, "allow_confirmed": allow_confirmed, "unresolved": vuln,
            "process": process, "process_findings": process_findings, "inconclusive": inconclusive,
            "cross_dataset": cross, "full_stack": full, "price": price, "shift_fragile": fragile,
            "shift_fragile_systems": fragile_systems, "inside_combinations": inside,
            "process_threats": process_threats}


PRICE_THREATS = ("none", "non_adaptive", "realistic", "adaptive")


def _price_rows(rec: dict, sel: dict) -> list[dict]:
    """The confirmed systems of a dataset (every stage-3 target: each system screening selected, the minimal
    combinations, the best singles, the cross-dataset choices and the full stack), each against the baseline on
    confirmation seeds: cost on clean traffic, under the non-adaptive, realistic and unconstrained attackers and under
    every shift, and legitimate transactions blocked on clean traffic. A selected system gets a recommendation
    computed from those verdicts: *use it* when it is confirmed cheaper (✓) under a threat it was selected for and
    significantly dearer nowhere; *priced* when it is confirmed cheaper there but dearer somewhere; *keep the
    baseline* when it is not confirmed cheaper where it was selected (flagged when the baseline itself is not cheaper
    than allowing every transaction there); *unconfirmed* on in-sample data. Dearer is judged under every threat
    model (the white-box bound aside) and every shift, whether a column shows it or not."""
    s3 = rec["stage3"]
    found: dict = {}
    for name, cell in s3["targets"].items():
        for prefix, kind in (("best screened run (", "selected"), ("minimal combination (", "minimal"),
                             ("best single (", "best single"), ("cross-dataset minimal (", "cross-dataset"),
                             ("full stack", "full stack")):
            if name.startswith(prefix):
                th = name[len(prefix):-1] if prefix.endswith("(") else None
                r = found.setdefault(cell, {"cell": cell, "roles": [], "selected_under": [], "name": name})
                r["roles"].append((kind, th))
                if kind == "selected":
                    r["selected_under"].append(th)
    for th in stats.SELECTION_THREATS:  # screening selected the baseline itself: nothing to confirm
        if (sel.get(th) or {}).get("best_run") == "-":
            r = found.setdefault("-", {"cell": "-", "roles": [], "selected_under": [], "name": None})
            r["roles"].append(("selected", th))
            r["selected_under"].append(th)

    def cell_of(block, name):
        x = (block.get("rows") or {}).get(name) if name else None
        return {"diff": x["diff"]["cost"], "verdict": x["verdict"]["cost"], "rel": x["cost_rel"]["point"],
                "vs_allow": (x.get("vs_allow") or {}).get("verdict")} if x else None

    out = []
    order = {"selected": 0, "minimal": 1, "best single": 2, "cross-dataset": 3, "full stack": 4}
    role = {"selected": "selected under {}", "minimal": "minimal combination under {}",
            "best single": "best single under {}", "cross-dataset": "cross-dataset choice under {}",
            "full stack": "full stack"}
    for r in sorted(found.values(), key=lambda r: min(order[k] for k, _ in r["roles"])):
        r["kinds"] = [role[k].format(SHORT[th]) if th else role[k] for k, th in r["roles"]]
        r["threats"] = {th: cell_of(s3["threats"][th], r["name"]) for th in PRICE_THREATS}
        r["shifts"] = {sc: cell_of(s3.get("scenarios", {}).get(sc, {}), r["name"]) for sc in SCENARIOS}
        x0 = (s3["threats"]["none"]["rows"] or {}).get(r["name"]) if r["name"] else None
        r["legit_blocked"] = ({"diff": x0["diff"]["legit_blocked"], "verdict": x0["verdict"]["legit_blocked"]}
                              if x0 else None)
        r["in_sample"], r["inert"] = bool(s3.get("in_sample")), bool(rec["attack_inert"])
        measured = {th: cell_of(s3["threats"].get(th) or {}, r["name"]) for th in MAIN}  # shown as a column or not
        harms = [SHORT[th] for th, x in measured.items() if x and x["verdict"] == "hurts"]
        harms += [SCENARIO_TITLE[sc].lower() for sc, x in r["shifts"].items() if x and x["verdict"] == "hurts"]
        r["harms"] = harms
        r["gains"], r["lost"], r["not_allow"], r["baseline_not_allow"] = [], [], [], []
        if not r["selected_under"]:
            r["recommendation"] = None
        elif r["cell"] == "-":
            r["recommendation"] = "keep the baseline (screening selected it)"
        elif r["in_sample"]:
            r["recommendation"] = "unconfirmed (in-sample)"
        else:
            def verdict(th, r=r):
                x = s3["threats"][th]["rows"].get(r["name"]) if th in s3["threats"] else None
                return x["verdict"]["cost"] if x else None

            gains = [th for th in r["selected_under"] if verdict(th) == "helps"]
            lost = [th for th in r["selected_under"] if th not in gains]
            not_allow = [SHORT[th] for th in gains if (r["threats"].get(th) or {}).get("vs_allow") != "helps"]
            base_not_allow = [SHORT[th] for th in lost
                              if s3["threats"][th]["allow_minus_baseline"]["cost"]["ci95"][0] <= 0]
            r["gains"], r["lost"], r["not_allow"], r["baseline_not_allow"] = gains, lost, not_allow, base_not_allow
            tail = (f" (but not cheaper than allowing every transaction under {', '.join(not_allow)})"
                    if not_allow else "")
            keep = ("keep the baseline: not confirmed cheaper under " + ", ".join(
                SHORT[th] + (" (significant, but the confirmation seeds disagree)"
                             if verdict(th) == "inconsistent across seeds" else "") for th in lost)
                + (" (and the baseline itself is not cheaper than allowing every transaction under "
                   + ", ".join(base_not_allow) + ")" if base_not_allow else "")) if lost else ""
            if not gains:
                r["recommendation"] = keep
            elif harms:
                r["recommendation"] = (f"priced: cheaper under {', '.join(SHORT[th] for th in gains)}, dearer under "
                                       f"{', '.join(harms)}{tail}" + (f"; {keep}" if keep else ""))
            else:
                r["recommendation"] = (f"use it: cheaper under {', '.join(SHORT[th] for th in gains)} and "
                                       f"significantly dearer nowhere measured{tail}" + (f"; {keep}" if keep else ""))
        out.append(r)
    return out


def _process_threats(dsets: dict, findings: dict) -> dict:
    """Per process-layer defense: on which datasets its threat measurably occurred (so that 'no benefit' can be told
    from 'nothing to fix'), next to where its primary comparisons help or hurt, and where the threat could not be
    tested (fewer than three seeds, or no experiment). Poisoning: a poisoned model measurably worse than the clean
    refit (Holm). Selective labels: retraining on every true label significantly cheaper, or letting significantly
    less of the replayed campaign through, than retraining without audits (per cell, no multiplicity correction). A
    bad release: some challenger truly worse on test. Drift: injected by construction where the experiment ran."""
    out = {}
    for d in registry.PROCESS:
        pf = findings.get(d.key, {})
        shown, untested, detail = [], [], {}
        for ds, rec in dsets.items():
            p = rec.get("process") or {}
            if d.key == "data_cleaning":
                hit, testable = ds in pf.get("threat_shown_on", []), ds in pf.get("threat_decided_on", [])
            elif d.key == "targeted_audits":
                verdicts = [[_process_verdict((rr["comparisons"].get("oracle labels minus no audit") or {}).get(m),
                                              True) for m in ("cost_per_1000", "replay_success")]
                            for r_att in ((p.get("audits") or {}).get("attackers") or {}).values()
                            for rr in r_att["rates"].values()]
                detail[ds] = [sum("helps" in v for v in verdicts), len(verdicts)]
                hit = detail[ds][0] > 0
                testable = any(x != "inconclusive" for v in verdicts for x in v)
            elif d.key == "release_gates":
                g = p.get("gates") or {}
                ch = g.get("challengers") or {}
                names = g.get("common_challengers") or list(ch)
                detail[ds] = [sum((ch.get(x) or {}).get("truly_worse", 0) for x in names),
                              sum((ch.get(x) or {}).get("decisions", 0) for x in names)]
                hit, testable = detail[ds][0] > 0, detail[ds][1] > 0
            else:  # drift detection: the shifts and campaigns are injected wherever the experiment ran
                hit = testable = bool(p.get("drift"))
            if hit:
                shown.append(ds)
            elif not testable:
                untested.append(ds)
        out[d.key] = {"threat": d.threat, "shown_on": shown, "untested_on": untested, "detail": detail,
                      "helps_on": pf.get("helps_on", []), "hurts_on": pf.get("hurts_on", []),
                      "decided_on": pf.get("decided_on", [])}
        if d.key == "drift_detection":  # detecting a shift and detecting an attack campaign are separate results
            out[d.key]["split"] = _drift_split(dsets)
    return out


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


def _in_brief(a: dict) -> list[str]:
    """A plain-language summary computed from the rule outputs below it (nothing in it is written by hand)."""
    C, dsets = a["conclusions"], a["datasets"]
    out = []
    exp = []
    for ds, rec in dsets.items():
        t = rec["stage1"]["threats"]
        if rec["attack_inert"]:
            wb, cl = t["whitebox"]["baseline"]["loss"]["point"], t["none"]["baseline"]["loss"]["point"]
            exp.append(f"on {ds} no attack moves more than the {_pct(cl)} of value the clean frauds already move "
                       "(all seeds)" if wb <= cl + ZERO else
                       f"on {ds} no attack moves more than {_pct(wb)} of value (the clean frauds move {_pct(cl)}; "
                       "all seeds)")
            continue
        u = C["unresolved"].get(ds)
        bc = (C["best_combination"].get(ds) or {}).get("realistic") or {}
        what = ("the baseline, which screening selected" if u and u["cell"] == "-" else
                "the best confirmed combination" if bc.get("verdict") == "helps" else
                "the combination selected under the realistic attacker (not confirmed)")
        exp.append(f"on {ds} the realistic adaptive attacker moves {_pct(t['realistic']['baseline']['loss']['point'])} "
                   "of attacked fraud value against the baseline (all seeds)"
                   + (f"; on confirmation seeds the unconstrained one moves {_pct(u['baseline_adaptive_loss'])} "
                      f"against the baseline and {_pct(u['adaptive_loss'])} against {what}" if u else "")
                   + (f", compared with {_pct(u['baseline_clean_loss'])}"
                      + ("" if u["cell"] == "-" else f" and {_pct(u['clean_loss'])}") + " with no attack"
                      if u and u.get("clean_loss") is not None else ""))
    text = "; ".join(exp)
    out.append("**Exposure.** " + text[:1].upper() + text[1:] + ".")
    from fraud_detection.benchmark import registry as dreg

    nature = {ds: dreg.get(ds).nature for ds in dsets}
    att = [ds for ds, rec in dsets.items() if not rec["attack_inert"]]
    inert = [ds for ds, rec in dsets.items() if rec["attack_inert"]]
    out.append("**Data.** Every attack result comes from " + ", ".join(f"{ds} ({nature[ds]})" for ds in att)
               + (f"; {', '.join(f'{ds} ({nature[ds]})' for ds in inert)} is attack-inert" if inert else "")
               + (", so no attack result here is on real data" if att and not any(
                   nature[ds].startswith("real") for ds in att) else "") + ".")
    dearer = []
    for ds in att:
        t = dsets[ds]["stage1"]["threats"]["realistic"]
        b, al = t["baseline"]["cost"]["point"], t["allow_all"]["cost"]["point"]
        if b > al and t["allow_minus_baseline"]["cost"]["ci95"][1] < 0:
            dearer.append(f"{ds} ({_f(b, 2)} against {_f(al, 2)} per 1,000)")
    ac = C.get("allow_confirmed") or {}
    nothing_beats = [ds for ds, per in ac.items() if not (per.get("realistic") or {}).get("cheaper")]
    tail = (" On confirmation seeds no confirmed system is significantly cheaper than allowing everything on "
            + ", ".join(nothing_beats) + "." if nothing_beats else
            " On confirmation seeds every attacked dataset has a confirmed system significantly cheaper than "
            "allowing everything." if ac else "")
    out.append("**Doing nothing.** Under the realistic adaptive attacker, on all seeds, the baseline costs "
               "significantly more than allowing every transaction on " + ("; ".join(dearer) or "no dataset") + "."
               + tail)
    helps: dict = {}
    shifted: dict = {}
    for th, b in C["best_defense_per_threat"].items():
        if b["defense"] and th in SCENARIOS:
            shifted.setdefault(b["defense"], []).append(SCENARIO_TITLE[th].lower())
        elif b["defense"]:
            helps.setdefault(b["defense"], []).append(SHORT[th])
    combos = [f"{_cell_label(r['cell'])} on {ds} ({SHORT[th]})" for ds, per in C["best_combination"].items()
              for th, r in per.items() if r["verdict"] == "helps" and not r["in_sample"]]
    out.append("**What helps.** Best single defense on balance: " + ("; ".join(
        f"{TITLE[f]} (under {', '.join(ths)})" for f, ths in helps.items()) or "none, under any threat")
        + ". Under a distribution shift, on clean traffic: " + ("; ".join(
            f"{TITLE[f]} ({', '.join(ths)})" for f, ths in shifted.items()) or "none, under any shift")
        + ". Confirmed combinations that beat the baseline on seeds the selection never saw: "
        + ("; ".join(combos) or "none") + ".")
    gains = sorted((r["cost_rel"]["point"], f, ds) for f in system.FACTORS for ds in att
                   if (r := _rank_row(dsets[ds], "realistic", f)) and r["verdict"]["cost"] == "helps")
    dfr = ("B", "Q", "E", "O", "H")
    moves = sorted(((abs(r["cost_rel"]["point"]), f, ds) for f in dfr for ds in att
                    if (r := _rank_row(dsets[ds], "realistic", f))), reverse=True)
    vols = [r["abs"]["deferred"] for f in dfr for rec in dsets.values()
            if (r := _rank_row(rec, "none", f))]
    worst = max(((x["rel"], f, x) for f, xs in (C.get("shift_fragile") or {}).items() for x in xs),
                default=None, key=lambda t: t[0])
    cap = 1000 * float(_cfg(a)["budget"])
    out.append("**Effect sizes.** "
               + (f"The largest single-defense saving under the realistic adaptive attacker is "
                  f"{_lc(TITLE[gains[0][1]])} on {gains[0][2]} ({_f(gains[0][0], 0, True)}%). " if gains else
                  "No single defense saves significantly under the realistic adaptive attacker. ")
               + (f"The deferral defenses (abstention, conformal prediction, ensemble disagreement, OOD detection, "
                  f"human review) defer {_f(min(vols), 2)}–{_f(max(vols), 2)} per 1,000 on clean traffic against a "
                  f"capacity of {cap:.0f} per 1,000, and under the realistic attacker change cost by at most "
                  f"{_f(moves[0][0], 0)}% ({_lc(TITLE[moves[0][1]])} on {moves[0][2]}"
                  + (f"; the others at most {_f(nxt[0], 0)}%" if (nxt := next((m for m in moves if m[1] != moves[0][1]),
                                                                            None)) else "")
                  + "). " if vols and moves else "")
               + (f"The largest increase under a shift is {_lc(TITLE[worst[1]])} on {worst[2]['dataset']} "
                  f"({SCENARIO_TITLE[worst[2]['scenario']].lower()}: {_f(worst[0], 0, True)}%)." if worst else
                  "No single defense costs significantly more under any shift."))
    never = [_any_title(x["defense"]) for x in C["no_measurable_benefit"]]
    bad = [f"{_any_title(t['defense'])} ({', '.join(sorted(set(t.get('realistic_hurts_on', []) + t.get('clean_hurts_no_gain_on', []) + t.get('more_false_blocks_on', []) + [x['dataset'] for x in t.get('side_effects', [])])))})"  # noqa: E501
           for t in C["unacceptable_tradeoffs"]]
    out.append("**What fails.** No measurable benefit on its own, under any threat or shift on any dataset: "
               + (", ".join(never) or "none") + " (some of these sit inside combinations that help; the leave-one-out "
               "ablation shows whether they contribute there). Unacceptable trade-offs: " + (", ".join(bad) or "none")
               + ".")
    out[-1] += _recency_brief(C)
    kinds = {}
    for p in C.get("pairs", []):
        kinds.setdefault(p["kind"], set()).add(p["pair"])
    labelled = "; ".join(f"{len(v)} pairs labelled {k}" for k, v in sorted(kinds.items()))
    out.append(f"**Redundant and harmful.** {labelled} (each under some threat on some dataset; the pairs table lists "
               "where)." if kinds else "**Redundant and harmful.** No two-factor interaction is labelled.")
    out[-1] += _redundant_brief(C)
    out[-1] += _replication_brief(a)
    unreal = [f"{TITLE[f]} is untouched by the realistic attacker on {', '.join(d)} only because it drops what the "
              "attacker controls" for f, d in C.get("attack_blind", {}).items()]
    unreal += [f"{TITLE[t['defense']]} loses part or all of its benefit once the attacker knows the defenses ("
               + ", ".join(f"{x['kind']} on {x['dataset']}" for x in t["defeated_on"]) + ")"
               for t in C["defeated_by_knowledge"]]
    for t in C["priced_tradeoffs"]:  # it pays off only where it is also cheaper than allowing every transaction
        pay = [x["dataset"] for x in t["where"] if x["helps_under"]]
        moot = [x["dataset"] for x in t["where"] if not x["helps_under"]]
        if pay:
            unreal.append(f"{TITLE[t['defense']]} pays off only if attacks are expected ({', '.join(pay)})")
        if moot:
            unreal.append(f"{TITLE[t['defense']]} costs more on clean traffic and, under attack, beats the baseline "
                          f"but not allowing every transaction ({', '.join(moot)})")
    out.append("**Only under assumptions.** " + ("; ".join(unreal) or "nothing flagged") + ".")
    def where(match):
        return ", ".join(
            f"{ds} ({', '.join(SHORT[th] for th, v in per.items() if match(v['answer']))}"
            + ("; in-sample" if any(v["in_sample"] for v in per.values()) else "") + ")"
            for ds, per in C["simplest_is_best"].items() if any(match(v["answer"]) for v in per.values())) or "none"

    out.append("**Simplest model.** The best selected combination is no cheaper than the baseline even in its point "
               "estimate on " + where(lambda x: x == "yes") + "; a cheaper combination is not established on "
               + where(lambda x: x.startswith("not shown")) + ".")
    fs = {ds: v for ds, v in C.get("full_stack", {}).items() if not v["in_sample"]}
    cells = [(ds, th, x) for ds, v in fs.items() for th, x in v["threats"].items() if not (v["inert"] and th != "none")]
    if cells:
        def listed(rows):
            return ", ".join(f"{ds} ({SHORT[th]})" for ds, th, _ in rows) or "none"

        helps = [c for c in cells if c[2]["verdict"] == "helps"]
        hurts = [c for c in cells if c[2]["verdict"] == "hurts"]
        minimal_cheaper = [c for c in cells if c[2]["minimal_verdict"] == "helps"]
        full_cheaper = [c for c in cells if c[2]["minimal_verdict"] == "hurts"]
        harm = {ds: [_lc(TITLE[f]) + (" ‡" if f in v["idle"] else "")
                     for f in v["threats"]["realistic"]["raise_cost"]]
                for ds, v in fs.items() if not v["inert"] and v["threats"].get("realistic", {}).get("raise_cost")}
        drops = "; ".join(f"that dropping {_or(x)} from the full stack lowers cost on {ds}" for ds, x in harm.items())
        out.append(f"**Deploying everything.** On confirmation seeds (in-sample data left out), the full stack of "
                   f"the nine decision-time defenses beats the baseline in {len(helps)} of {len(cells)} dataset and "
                   f"selection-threat cells and raises cost in {listed(hurts)}. Against the minimal combination (the "
                   f"factors whose screening main effects lower cost), the full stack is significantly cheaper in "
                   f"{listed(full_cheaper)} and significantly more expensive in {listed(minimal_cheaper)}. Under "
                   "the realistic adaptive attacker, the leave-one-out rows find "
                   + (drops or "no defense whose removal from the full stack lowers cost")
                   + (" (‡: a deferral-only source that defers nothing there, so its row measures the re-tuning of "
                      "the others)" if "‡" in drops else "") + ".")
    groups: dict = {}
    for ds, rows in (C.get("price") or {}).items():
        for r in rows:
            if not r.get("recommendation"):
                continue
            key = r["recommendation"].split(":")[0].split(" (")[0]
            notes = [f"selected under {', '.join(SHORT[t] for t in r['selected_under'])}"]
            if key == "priced":
                notes.append(f"dearer under {', '.join(r['harms'])}")
            if r.get("not_allow"):
                notes.append(f"not cheaper than allowing every transaction under {', '.join(r['not_allow'])}")
            if key in ("use it", "priced") and r.get("lost"):
                notes.append(f"not confirmed cheaper under {', '.join(SHORT[t] for t in r['lost'])}")
            if r.get("baseline_not_allow"):
                notes.append("the baseline itself is not cheaper than allowing every transaction under "
                             + ", ".join(r["baseline_not_allow"]))
            notes += _idle_notes(r)
            groups.setdefault(key, []).append(f"{_cell_label(r['cell'])} on {ds} ({'; '.join(notes)})")
    if groups:
        out.append("**What to deploy** (computed from the price sheet of the confirmed systems). " + " ".join(
            f"*{k[:1].upper() + k[1:]}*: {'; '.join(groups[k])}." for k in
            ("use it", "priced", "keep the baseline", "unconfirmed") if k in groups))
        out[-1] += _idle_legend_brief(C)
    confirmed = {(ds, r["cell"]) for ds, per in C["best_combination"].items() for r in per.values()
                 if not r["in_sample"] and r["cell"] != "-"}
    refit = sum(1 for _, c in confirmed if "A" in c or "R" in c)
    ins = [ds for ds, per in C["best_combination"].items() if any(r["in_sample"] for r in per.values())]
    cc = _seed_counts(a, "confirm")
    n_c, _ = _count_text(cc)
    lead = (f"Confirmation uses {n_c} seeds per dataset, which agree in sign by chance {_pct(2 * 0.5 ** n_c)} of "
            "the time" if n_c > 1 else
            "Confirmation uses one seed per dataset, so no confirmed verdict is checked for agreement across seeds")
    miss = _missing_seeds(a)
    lead += "".join(f"; {ds} has {n}" + (f" ({_pct(2 * 0.5 ** n)})" if n > 1 else "")
                    + (f": {miss[ds]}" if ds in miss else "") for ds, n in cc.items() if n != n_c)
    out.append(f"**Caveats.** {lead}; {refit} of the {len(confirmed)} distinct selected combinations confirmed out of "
               "sample contain adversarial training or robust features, whose refit randomness their intervals leave "
               "out" + (f"; the confirmation on {', '.join(ins)} is in-sample" if ins else "")
               + ". Process-layer defenses are tested alone, with the baseline's decision rule.")
    return out


def _seed_counts(a: dict, phase: str) -> dict:
    """How many seeds of one phase each dataset actually has (a configured seed can be missing: a dataset cut into
    disjoint blocks has only as many seeds as blocks)."""
    cfg = _cfg(a)
    want = cfg["seeds"] if phase == "screen" else cfg["confirm_seeds"]
    if not a.get("datasets"):  # nothing per dataset: the configured count
        return {"all datasets": len(want)}
    return {ds: len((rec.get("seeds") or {}).get(phase, want)) for ds, rec in a["datasets"].items()}


def _count_text(counts: dict) -> tuple[int, str]:
    """The most common count and the exceptions, e.g. (5, '5 (2 on baf_base)')."""
    if not counts:
        return 0, "0"
    vals = list(counts.values())
    common = max(sorted(set(vals)), key=vals.count)
    odd = [f"{n} on {ds}" for ds, n in counts.items() if n != common]
    return common, f"{common}" + (f" ({', '.join(odd)})" if odd else "")


def _missing_seeds(a: dict) -> dict:
    """Per dataset, the configured seeds it has no result for and why, when the configuration says: e.g.
    {'baf_base': 'no seeds 8, 9, 10, since each seed is a disjoint block of 120,000 rows and the data holds no
    more'}."""
    cfg = _cfg(a)
    out = {}
    for ds, rec in a["datasets"].items():
        got = rec.get("seeds")
        if not got:
            continue
        miss = sorted(set(cfg["seeds"]) - set(got["screen"])) + sorted(set(cfg["confirm_seeds"]) - set(got["confirm"]))
        if miss:
            rows = (cfg.get("datasets", {}).get(ds) or {}).get("block_rows")
            out[ds] = (f"no seed{'s' if len(miss) > 1 else ''} {', '.join(map(str, miss))}"
                       + (f", since each seed is a disjoint block of {rows:,} rows and the data holds no more" if rows
                          else ": no saved result"))
    return out


def _shift_list(xs: list[dict]) -> str:
    """Shift harms grouped by dataset: 'd (later half: +6%, fraud rate ÷3: +9%); e (...)'. Whole percent, with up
    to three decimals where a harm would otherwise print as +0% (amounts +50%: +0.3%)."""
    by: dict = {}
    for x in xs:
        nd = next((n for n in range(3) if round(abs(x["rel"]), n)), 3)  # fewest decimals that do not round it to 0
        by.setdefault(x["dataset"], []).append(f"{SCENARIO_TITLE[x['scenario']].lower()}: {_f(x['rel'], nd, True)}%")
    return "; ".join(f"{ds} ({', '.join(v)})" for ds, v in by.items())


def _lc(title: str) -> str:
    """A title inside a sentence: lower-case first letter, acronyms kept (OOD detection)."""
    return title if title[:2].isupper() else title[:1].lower() + title[1:]


def _or(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


def _process_weaknesses(a: dict) -> list[str]:
    """Per dataset, the exposure each process defense leaves: poison value surviving the better cleaning, the drift
    monitor's blind share, what an audit-aware attacker keeps under targeted audits, and how often the gate-aware
    poison was promoted."""
    out = []
    for ds, rec in a["datasets"].items():
        p = rec.get("process") or {}
        bits = []
        kinds = (p.get("poisoning") or {}).get("kinds", {})
        for kind in ("unreported", "evasion"):
            v = (kinds.get(kind) or {}).get("variants", {})
            clean = _dig(p, ("poisoning", "clean", "clean", "scripted_success", "mean"))
            after = [(n, _dig(v, (n, "scripted_success", "mean"))) for n in
                     ("adaptive_poisoned+reference_cleaning", "adaptive_poisoned+cleaning")]
            after = [(n, x) for n, x in after if x is not None]
            if after and clean is not None:
                n, x = min(after, key=lambda t: t[1])
                bits.append(f"after the adaptive {kind} poison and the better cleaning ({VARIANT_TITLE.get(n, n)}), "
                            f"the scripted playbook moves {_pct(x)} of attacked value against {_pct(clean)} for the "
                            "clean refit")
        q = (p.get("questions") or {})
        if (q.get("drift_detection") or {}).get("adaptive_adversary"):
            bits.append("drift: " + q["drift_detection"]["adaptive_adversary"].rstrip("."))
        aa = _dig(p, ("audits", "attackers", "audit_aware", "rates"))
        if aa:
            vals = [(r.split("_", 1)[1], _dig(aa, (r, "policies", "targeted_audit", "replay_success", "mean")))
                    for r in aa]
            vals = [(r, x) for r, x in vals if x is not None]
            if vals:
                bits.append("under targeted audits the audit-aware attacker's campaign still moves "
                            + " and ".join(f"{_pct(x)} of value when victims report {r}" for r, x in vals))
        ga = _dig(p, ("gates", "gate_aware"))
        if ga and ga.get("decisions"):
            bits.append(f"the gate-aware poison was promoted by the strict gate {ga['strict']} of {ga['decisions']} "
                        f"times and by the lenient gate {ga['lenient']} times (truly worse {ga['truly_worse']})")
        if bits:
            out.append(f"{ds}: " + "; ".join(bits) + ".")
    return out


def _rules_hash() -> str:
    """Hash of the files that hold the report's rules and texts (they are not in the experiment's code hash)."""
    import hashlib

    h = hashlib.sha256()
    for name in ("report.py", "registry.py", "cli.py"):
        h.update((Path(__file__).parent / name).read_bytes())
    return h.hexdigest()[:16]


def _provenance(a: dict) -> str:
    st = a.get("stamp", {})
    line = (f"*Outcomes from code `{st.get('code_hash')}` and configuration `{st.get('config_hash')}`, re-costed by "
            f"code `{st.get('report_code_hash')}`; rules and texts from report code `{st.get('report_rules_hash')}` "
            "(`report.py`, `registry.py`, `cli.py`).*")
    if st.get("other_code"):
        line += " **The two codes differ: these reports re-cost outcomes with code that did not produce them.**"
    return line + "\n"


def _any_title(key: str) -> str:
    """A factor letter or a process defense's registry key, as its title."""
    return TITLE.get(key) or (registry.DEFENSES[key].title if key in registry.DEFENSES else key)


def _cell_label(c: str) -> str:
    """Readable name of a system: written out up to three defenses, factor letters beyond (legend in Setup)."""
    if c in ("-", None):
        return "baseline"
    if c == stats.ALLOW_ALL:
        return "allow everything"
    if c == "c":
        return "recency control"
    if c == "Bh":
        return "abstention resolved by analysts (the step-up band)"
    if c == "a":
        return "adversarial training (lever held out)"
    if c == FULL:
        return "full stack"
    if len(c) == len(system.FACTORS) - 1 and all(ch in system.FACTORS for ch in c):
        missing = next(f for f in system.FACTORS if f not in c)
        return f"full stack without {_lc(TITLE[missing])}"
    if len(c) <= 3:
        return " + ".join(_lc(TITLE[f]) for f in c)
    return "+".join(c)


LEGEND = ("Systems with more than three defenses are written as factor letters: " + ", ".join(
    f"{f} {_lc(TITLE[f])}" for f in system.FACTORS) + ".")


def _dataset_title(ds: str) -> str:
    from fraud_detection.benchmark import registry as dreg

    spec = dreg.get(ds)
    return f"{spec.title} ({spec.nature})"


def _cfg(a):
    return a.get("effective_config") or _merge(DEFAULTS, a.get("config", {}))


# ------------------------------------------------------------------------------------------------ comparison report
def write_comparison(a: dict, path: Path):
    L = []
    w = L.append
    C = a["conclusions"]
    n_ds = len(a["datasets"])
    w("# Defense comparison\n")
    w(_provenance(a))
    w("Generated by `fraud-defense report` from run `" + a["run"] + "`. Every number below is recomputed from the "
      "stored per-row outcomes; every verdict is a paired bootstrap interval, Holm-corrected within its family, and "
      "a verdict needs the same sign on every seed where the system changed anything. The goal was to find out which "
      "defenses work, which fail, which "
      "are redundant and which only work under unrealistic assumptions, not to show that defenses work.\n")
    run = a["run"]
    w(f"Machine-readable results: `defenses/results/{run}/analysis.json` holds every number and verdict printed here "
      f"(and in `docs/defense_ablation_report.md`); `selection.json` the systems screening selected; `manifest.json` "
      f"the configuration and code hashes; `<dataset>/seed<k>.json` and `.npz` the per-seed outcomes and per-row "
      f"arrays everything is recomputed from; `defenses/frozen/{run}/` the test-set hashes. "
      f"`fraud-defense show {run}` prints parts of the analysis and `fraud-defense compare {run}` any paired "
      "comparison of two systems.\n")
    w("## Conclusions\n")
    w("**In brief** (each sentence is computed from the rule outputs that follow):\n")
    for line in _in_brief(a):
        w(f"- {line}")
    w("")
    w("Rules are fixed in `report.conclusions` and stated with each item. Attack counts leave out datasets where no "
      "attack can move value (" + (", ".join(ds for ds, r in a["datasets"].items() if r["attack_inert"]) or "none")
      + ").\n")
    w("**Best single defense per threat and per shift** (ranked by datasets where it helps minus datasets where it "
      "hurts, then by datasets helped and mean relative change; helps and hurts are Holm-significant cost changes "
      "against the baseline that every seed where it changed anything agrees on; human review is ranked on abstention "
      "re-tuned for analysts against the baseline; a dataset where a defense decides exactly like the baseline on "
      "every seed (=) is no test of it and is left out of its counts and its mean). The shift rows apply the same "
      "rule to clean traffic under each distribution shift (the process layer's drift detection is not ranked: it "
      "raises alarms but changes no decision). *Beats the runner-up* is the head-to-head paired comparison of the "
      "two, per dataset (Holm across the pairs of singles; a pair that decides identically is no test and is left out "
      "of the family and of the count; – where none is left, and on the shift rows, which have no such family): "
      "winning the count is not the same as being better.\n")
    w("| Threat or shift | Best defense | Helps on | Active seeds where it helps | Hurts on | Raises cost under a "
      "shift on | Runner-up | Beats the runner-up on | Not cheaper than allowing everything on |\n"
      "|---|---|---|---|---|---|---|---|---|")
    for th in (*MAIN, *SCENARIOS):
        b = C["best_defense_per_threat"][th]
        name = TITLE[b["defense"]] if b["defense"] else "none helps on balance anywhere"
        h2h = b.get("beats_runner_up", {})
        beats = (f"{sum(v == 'helps' for v in h2h.values())} of {len(h2h)} (loses on "
                 f"{sum(v == 'hurts' for v in h2h.values())})") if b["defense"] and b.get("runner_up") and h2h else "–"
        runner = TITLE[b["runner_up"]] if b.get("runner_up") else "–"
        helped = f"{b['datasets_helped']} of {b['datasets_tested']}" if b["defense"] else "–"
        hurt = f"{b.get('datasets_hurt', 0)}" if b["defense"] else "–"
        na = ", ".join(b.get("not_cheaper_than_allowing_everything_on", [])) or ("none" if b["defense"] else "–")
        act = ", ".join(f"{ds} {k}/{n}" for ds, (k, n) in (b.get("active_seeds") or {}).items()) or "–"
        shift = (_shift_list(b.get("shift_hurts", [])) or "none") if b["defense"] else "–"
        label = SCENARIO_TITLE[th] if th in SCENARIOS else SHORT[th]
        w(f"| {label} | {name} | {helped} | {act} | {hurt} | {shift} | {runner} | {beats} | {na} |")
    w("")
    pt = C.get("process_threats") or {}
    if pt and any((r.get("process") or {}).get("seeds") for r in a["datasets"].values()):
        w("**Process-layer threats** (each has one defense here; *threat occurred* says where the threat measurably "
          "did damage in its experiment, so that no benefit can be told apart from nothing to fix: poisoning, a "
          "poisoned model measurably worse than the clean refit (Holm); selective labels, retraining on every true "
          "label significantly cheaper, or letting significantly less of the replayed campaign through, than "
          "retraining without audits (per cell, no multiplicity correction), in k of n attacker and reporting-rate "
          "cells; "
          "a bad release, challengers truly worse on test, of the decisions over the challengers every seed has; "
          "drift, injected by construction. *Helps on* and *hurts on* are the defense's primary comparisons, Holm "
          "across all of them; drift detection's *helps on* keeps detecting a shift apart from detecting an attack "
          "campaign: the datasets where some injected shift alarms measurably above the clean background (each "
          "shift with its own datasets), the datasets where some campaign share does (the smallest share of traffic "
          "from which every larger share tested alarms too, or else the shares that alarm), and the datasets where "
          "none of its comparisons could be decided):\n")
        w("| Threat | Defense | Threat occurred on | Helps on | Hurts on |\n|---|---|---|---|---|")
        for key, v in pt.items():
            det = v.get("detail") or {}
            occ = ", ".join(ds + (f" ({det[ds][0]} of {det[ds][1]})" if ds in det else "") for ds in v["shown_on"])
            if key == "drift_detection" and v["shown_on"]:
                occ = ("every dataset" if set(v["shown_on"]) == set(a["datasets"]) else occ) + " (injected)"
            untested = v.get("untested_on") or []
            if not occ:
                occ = "not testable" if set(untested) == set(a["datasets"]) else "none"
            if untested and occ != "not testable":
                occ += f"; not testable on {', '.join(untested)}"
            helps = _drift_helps(v) if v.get("split") else ", ".join(v["helps_on"]) or "none"
            w(f"| {v['threat']} | {_any_title(key)} | {occ} | {helps} | "
              f"{', '.join(v['hurts_on']) or 'none'} |")
        w("")
    w("**Best combination** (for each selection threat, the screened run that screening seeds selected, measured on "
      "confirmation seeds the selection never saw: against the baseline, with each confirmation seed's own estimate "
      "(† where the interval excludes one of them, so the verdict rests on the pooled data more than on agreement), "
      "against the selected best single, against allowing every transaction (unadjusted), and under the amount "
      "shift; the last column names any of its factors that is an unacceptable trade-off on that dataset):\n")
    w("| Dataset | Selected under | System | Cost per 1,000 | Baseline | Difference (95% CI) | Per seed | Verdict | "
      "Against the best single | Verdict | Against allowing everything | Amounts +50%: difference | Verdict | "
      "Contains an unacceptable trade-off |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ds, per in C["best_combination"].items():
        for th, r in per.items():
            tag = (" (in-sample)" if r["in_sample"] else "") + (" (attack inert)" if r.get("inert") else "")
            seeds = ", ".join(_f(x, 2, True) for x in (r.get("seed_diff") or [])) or "–"
            ci = r.get("vs_baseline") or {}
            if ci.get("ci95") and any(not ci["ci95"][0] <= x <= ci["ci95"][1] for x in (r.get("seed_diff") or [])):
                seeds += " †"
            va = r.get("vs_allow")
            allow = "–" if not va else f"{_ci(va, 2)} {MARK.get(va.get('verdict'), '')}".rstrip()
            bad = ", ".join(TITLE[f] for f in r.get("unacceptable_factors", [])) or "no"
            w(f"| {ds}{tag} | {SHORT[th]} | {_cell_label(r['cell'])}{_idle_cell(r)} | {_f(r['cost'], 2)} | "
              f"{_f(r['baseline_cost'], 2)} | {_ci(r['vs_baseline'], 2)} | {seeds} | {r['verdict']} | "
              f"{_cell_label(r['best_single'])}"
              f"{' (itself identical to the baseline)' if r.get('best_single_identical') else ''}: "
              f"{_ci(r['vs_best_single'], 2)} | {r['verdict_vs_single'] or '–'} | "
              f"{allow} | {_ci(r['shift_vs_baseline'], 2)} | {r['shift_verdict'] or '–'} | {bad} |")
    w("")
    _idle_legend(w, [r for per in C["best_combination"].values() for r in per.values()])
    if any(r["in_sample"] for per in C["best_combination"].values() for r in per.values()):
        w("*In-sample*: that dataset is one fixed file, so its confirmation seeds score the rows the selection was "
          "made on; its best combination is optimistic and is not a confirmed result.\n")
    w("**Is the simplest model better?** Per dataset and selection threat, on confirmation seeds: *yes* when the "
      "selected best combination is no cheaper than the baseline even in its point estimate (or screening selected "
      "the baseline); *not shown* when it is cheaper but not significantly (Holm across the selected systems), or "
      "significantly but with the confirmation seeds disagreeing (*seeds disagree*), so neither is established; *no* "
      "when it is significantly cheaper (Holm across the selected systems), every confirmation seed where it changed "
      "anything agreeing. Tagged *in-sample* where the dataset is one fixed file and *attack inert* where no attack "
      "moves value there.\n")
    w("| Dataset | " + " | ".join(SHORT[t] for t in stats.SELECTION_THREATS) + " |")
    w("|---|" + "---|" * len(stats.SELECTION_THREATS))
    for ds, rec in C["simplest_is_best"].items():
        cells = []
        for t in stats.SELECTION_THREATS:
            v = rec.get(t)
            cells.append("–" if v is None else v.get("answer", "yes" if v["simplest"] else "no")
                         + (f" ({_ci(v['diff'], 2)})" if v.get("diff") else "")
                         + (" (in-sample)" if v["in_sample"] else "") + (" (attack inert)" if v.get("inert") else ""))
        w(f"| {ds} | " + " | ".join(cells) + " |")
    w("")
    if C.get("price"):
        w("**Price of each confirmed system** (confirmation seeds; cost per 1,000 against the baseline, with the mark "
          "of its verdict, on clean traffic, under three attackers and under every shift, and legitimate transactions "
          "blocked per 1,000 on clean traffic. *Recommendation*, for a system screening selected: *use it* when it is "
          "confirmed cheaper (✓) under the threat it was selected for and significantly dearer under no threat model "
          "(the white-box bound aside) or shift, whether shown as a column or not; "
          "*priced* when it is confirmed cheaper there but dearer somewhere; *keep the baseline* when it is not "
          "confirmed cheaper where it was selected, flagged when the baseline itself is not cheaper than allowing "
          "every transaction there; *unconfirmed* on in-sample data. The minimal combinations, the best singles, the "
          "cross-dataset choices and the full stack are shown for comparison, so this table holds every confirmed "
          "system):\n")
        cols = [SHORT[t] for t in PRICE_THREATS] + [SCENARIO_TITLE[k] for k in SCENARIOS]
        w("| Dataset | System | Role | " + " | ".join(cols) + " | Legit blocked (clean) | Recommendation |")
        w("|---|---|---|" + "---|" * len(cols) + "---|---|")
        for ds, rows in C["price"].items():
            for r in rows:
                vals = [*(r["threats"][t] for t in PRICE_THREATS), *(r["shifts"][k] for k in SCENARIOS)]
                cells = ["–" if not x else f"{_f(x['diff']['point'], 2, True)} {MARK[x['verdict']]}" for x in vals]
                lb = r.get("legit_blocked")
                lbt = "–" if not lb else f"{_f(lb['diff']['point'], 2, True)} {MARK[lb['verdict']]}"
                tag = (" (in-sample)" if r["in_sample"] else "") + (" (attack inert)" if r["inert"] else "")
                w(f"| {ds}{tag} | {_cell_label(r['cell'])}{_idle_cell(r)} | {'; '.join(r['kinds'])} | "
                  + " | ".join(cells) + f" | {lbt} | {r['recommendation'] or '–'} |")
        w("")
        _idle_legend(w, [r for rows in C["price"].values() for r in rows])
    cr = {th: v for th, v in (C.get("cross_dataset") or {}).items()}
    if cr:
        w("**Across datasets** (the factors whose main effect lowers cost on at least three quarters of the datasets "
          "that vote, selected on screening seeds, confirmed on each dataset's confirmation seeds):\n")
        for th, v in cr.items():
            if v["cell"] == "-":
                w(f"- Under {SHORT[th]}: no factor qualifies, so the cross-dataset choice is the baseline.")
                continue
            per = "; ".join(f"{ds} {_ci(x['diff'], 2)} {MARK[x['verdict']]}"
                            + (" (in-sample)" if x["in_sample"] else "") + (" (attack inert)" if x["inert"] else "")
                            for ds, x in v["per_dataset"].items())
            w(f"- Under {SHORT[th]}: {_cell_label(v['cell'])}; against the baseline: {per or 'not confirmed'}.")
        w("")
    nn = {ds: v for ds, v in C["no_better_than_nothing"].items() if v}
    if nn:
        w("**No better than doing nothing:** where the baseline's cost is not significantly below allowing every "
          "transaction (attacks that move nearly all fraud value make every system's cost approach, and often "
          "exceed, that of blocking nothing, so 'helps' there can mean 'blocks less'):\n")
        for ds, ths in nn.items():
            w(f"- {ds}: " + ", ".join(SHORT[t] for t in ths) + ".")
        w("")
    ac = C.get("allow_confirmed") or {}
    if ac:
        w("On confirmation seeds, the confirmed systems (every system in the price sheet: the selected systems, the "
          "minimal combinations, the best singles, the cross-dataset choices and the full stack) "
          "that are significantly cheaper than allowing every transaction (unadjusted, every active seed agreeing), "
          "and how many are significantly more expensive than it:\n")
        for ds, per in ac.items():
            w(f"- {ds}: " + "; ".join(
                f"{SHORT[th]}: {len(v['cheaper'])} of {v['systems']} cheaper"
                + (f" ({', '.join(_cell_label(c) for c in v['cheaper'])})" if v["cheaper"] else "")
                + f", {len(v['dearer'])} more expensive" for th, v in per.items()) + ".")
        w("")
    never = ", ".join(
        f"{_any_title(x['defense'])} ({x['comparisons']} comparisons"
        + (f"; {x['column_level_reductions']} of them significant within their own column, as marked in the tables, "
           "but none across all of them" if x.get("column_level_reductions") else "") + ")"
        for x in C["no_measurable_benefit"]) or "none"
    w("**No measurable benefit** (no comparison with its reference, under any threat or shift on any dataset, "
      "survives Holm across that defense's own comparisons with every seed where it changed anything agreeing; for "
      "the process-layer defenses, no primary comparison helps): " + never + ".\n")
    if C.get("inconclusive"):
        w("**Inconclusive** (too few seeds for an interval across seeds, so neither benefit nor its absence is "
          "shown): " + ", ".join(_any_title(x["defense"]) for x in C["inconclusive"]) + ".\n")
    if C["unacceptable_tradeoffs"]:
        w("**Unacceptable trade-offs** (on a dataset: raises cost under the realistic attacker, whatever it does "
          "elsewhere; or raises cost on clean traffic with no reduction under any attack; "
          "or blocks over 25% more legitimate transactions with no cost reduction in exchange; for a process-layer "
          "defense, a primary comparison that hurts or a significant cost on clean, unpoisoned data):\n")
        def sized(t, key, ds, unit):
            e = (t.get("effects") or {}).get(key, {}).get(ds)
            if not e:
                return ds
            rel = f", {_f(100 * e['relative'], 1)}%" if e.get("relative") is not None else ""
            k, n = e.get("active") or (None, None)
            act = f", {k} of {n} seeds active" if k is not None and k < n else ""
            act += _recency_note(t, key, ds)
            return f"{ds} ({_ci(e, 2)}{unit}{rel}{act})"

        for t in C["unacceptable_tradeoffs"]:
            parts = []
            if t.get("realistic_hurts_on"):
                parts.append("raises cost under the realistic adaptive attacker on " + ", ".join(
                    sized(t, "realistic", ds, " per 1,000") for ds in t["realistic_hurts_on"]))
            if t.get("clean_hurts_no_gain_on"):
                parts.append(("makes its own experiment's outcome worse on " if t.get("process") else
                              "raises cost on clean traffic with no reduction under any attack on ")
                             + ", ".join(sized(t, "clean", ds, " per 1,000") for ds in t["clean_hurts_no_gain_on"]))
            if t.get("more_false_blocks_on"):
                parts.append("blocks over 25% more legitimate transactions with no cost reduction on " + ", ".join(
                    sized(t, "false_blocks", ds, " per 1,000") for ds in t["more_false_blocks_on"]))
            if t.get("side_effects"):
                parts.append("on clean, unpoisoned data it hurts: " + "; ".join(
                    f"{x['dataset']} {x['comparison'].split(': ', 1)[-1]}" for x in t["side_effects"]))
            w(f"- {_any_title(t['defense'])}: " + "; ".join(parts) + ".")
        w("")
    if C["priced_tradeoffs"]:
        w("**Priced trade-offs** (more expensive on clean traffic, cheaper under some attack; worth it only if that "
          "attack is expected, and only where it is also cheaper than allowing every transaction):\n")
        for t in C["priced_tradeoffs"]:
            where = []
            for x in t["where"]:
                parts = []
                if x["helps_under"]:
                    parts.append("pays off under " + ", ".join(SHORT[h] for h in x["helps_under"]))
                if x.get("beats_baseline_not_allowing_everything_under"):
                    parts.append("beats the baseline but not allowing everything under " + ", ".join(
                        SHORT[h] for h in x["beats_baseline_not_allowing_everything_under"]))
                where.append(f"{x['dataset']} (" + "; ".join(parts) + ")")
            w(f"- {TITLE[t['defense']]}: " + "; ".join(where) + ".")
        w("")
    if C.get("shift_fragile") or C.get("shift_fragile_systems"):
        w("**Fragile under distribution shift** (cost significantly higher than the baseline's under a shift, no "
          "attack: each defense alone on all seeds, and the other confirmed systems on confirmation seeds. A single "
          "defense's shift harm enters none of the trade-off lists above, which look at clean traffic and the attacks; "
          "a confirmed system's shift harm is one of the ✗ marks that make the price sheet call it *priced* rather "
          "than *use it*):\n")
        for f, xs in (C.get("shift_fragile") or {}).items():
            w(f"- {TITLE[f]}: {_shift_list(xs)}.")
        sysx: dict = {}
        for x in C.get("shift_fragile_systems") or []:
            sysx.setdefault((x["dataset"], x["cell"], "; ".join(x["kinds"])), []).append(
                f"{SCENARIO_TITLE[x['scenario']].lower()}: {_f(x['diff']['point'], 2, True)} per 1,000")
        for (ds, cell, kinds), xs in sysx.items():
            w(f"- {_cell_label(cell)} on {ds}" + (f", {kinds}" if kinds != "full stack" else "") + ": "
              + "; ".join(xs) + ".")
        w("")
    if C.get("inside_combinations"):
        w("**Raises cost inside combinations** (the factor's screening main effect, averaged over the 128 screened "
          "runs, or its leave-one-out row in the full stack on confirmation seeds, is a significant increase on clean "
          "traffic or under the realistic adaptive attacker; ‡: a deferral-only source that defers nothing in the "
          "full stack, so its row measures the re-tuning of the others" + _inside_note(a) + "):\n")
        for f, xs in C["inside_combinations"].items():
            w(f"- {TITLE[f]}: " + "; ".join(
                f"{x['dataset']}, {SHORT[x['threat']]}, {x['where']}{' ‡' if x.get('idle') else ''} "
                f"{_ci(x['effect'], 2)}{_inside_confirm(a, f, x)}" for x in xs) + ".")
        w("")
    if C["defeated_by_knowledge"]:
        w("**Defeated or weakened by knowledge** (helps against the adaptive attacker that does not know the "
          "defenses, and the same attacker knowing them makes it significantly more expensive: its cost under the "
          "realistic attacker minus under the unaware one, paired, Holm across the defenses; the two search and probe "
          "identically, so only knowledge differs. *Defeated*: it no longer helps against the attacker who knows; "
          "*weakened*: it still helps, less):\n")
        for t in C["defeated_by_knowledge"]:
            w(f"- {TITLE[t['defense']]}: " + "; ".join(
                f"{x['kind']} on {x['dataset']} (knowing the defenses raises its cost by {_ci(x['effect'], 2)} per "
                "1,000)" for x in t["defeated_on"]) + ".")
        w("")
    if C.get("attack_blind"):
        w("**Untouched by the realistic attacker** (the defense alone has identical outcomes under the realistic "
          "attack and on clean traffic on every seed: no realistic plan of the grid moves it at all, on a dataset "
          "where attacks do move value against the baseline; for robust features this is by construction, since it "
          "drops the "
          "fields the attacker controls, and its price is its clean-traffic cost in the effectiveness tables):\n")
        for f, dss in C["attack_blind"].items():
            w(f"- {TITLE[f]}: " + ", ".join(dss) + ".")
        w("")
    grouped: dict = {}
    for p in C.get("pairs", []):
        kind = p["kind"] + (f" ({p['detail']})" if p.get("detail") else "")
        grouped.setdefault((kind, p["pair"]), {}).setdefault(p["dataset"], []).append(p["threat"])
    if grouped:
        w("**Redundant, harmful and synergistic pairs** (stage-2 interactions that survive Holm across the 36 pairs "
          "with every screening seed where the interaction is not zero agreeing; under which threats, per dataset; "
          "details in `docs/defense_ablation_report.md`):\n")
        rep = C.get("replication") or {}
        w("| Kind | Pair | Where |" + (" Confirmation seeds |" if rep else "") + "\n|---|---|---|" + "---|" * bool(rep))
        order = {"harmful combination": 0, "redundant": 1, "synergistic": 2}
        for (kind, pair), where in sorted(grouped.items(), key=lambda kv: (order[kv[0][0].split(" (")[0]], -sum(
                len(v) for v in kv[1].values()), kv[0][1])):
            w(f"| {kind} | {TITLE[pair[0]]} × {TITLE[pair[1]]} | " + "; ".join(
                f"{ds}: {', '.join(SHORT[t] for t in ths)}" for ds, ths in where.items()) + " |"
              + _pair_replicated(rep, pair, where))
        w("")
    else:
        w("**Redundant, harmful and synergistic pairs:** no two-factor interaction survives Holm across the 36 pairs "
          "with every screening seed agreeing, on any dataset or threat.\n")
    _replication_md(a, w)
    _redundancy_md(a, w)
    pw = _process_weaknesses(a)
    if pw:
        w("**Process-layer weaknesses** (what each process defense leaves open, from its own experiment; means over "
          "seeds):\n")
        for line in pw:
            w(f"- {line}")
        w("")
    w("**Unresolved vulnerabilities** (confirmation seeds: value moved against the combination selected under the "
      "realistic attacker, or the baseline where screening selected it, with no attack, by the realistic attacker it "
      "was chosen "
      "against, by the unconstrained attacker with bank-side levers, and by the white-box bound, which is the best "
      "plan of the grid against the true system, so the true exposure can only be larger; value moved is the "
      "average share of each attacked fraud's value that gets through, so what an attack adds is its value moved "
      "minus the no-attack one):\n")
    w("| Dataset | Best combination | No attack: value moved | Realistic adaptive: value moved | "
      "Realistic adaptive: frauds stopped | "
      "Unconstrained adaptive: value moved | Unconstrained adaptive: frauds stopped | White-box: value moved | "
      "Baseline: no attack / realistic / unconstrained / white-box |")
    w("|---|---|---|---|---|---|---|---|---|")
    for ds, v in C["unresolved"].items():
        tag = (" (attack inert)" if v["inert"] else "") + (" (in-sample)" if v.get("in_sample") else "")
        w(f"| {ds}{tag} | {_cell_label(v['cell'])} | {_pct(v.get('clean_loss'))} | {_pct(v.get('realistic_loss'))} | "
          f"{_pct(v.get('realistic_catch'))} | {_pct(v['adaptive_loss'])} | {_pct(v['adaptive_catch'])} | "
          f"{_pct(v['whitebox_loss'])} | {_pct(v.get('baseline_clean_loss'))} / "
          f"{_pct(v.get('baseline_realistic_loss'))} / "
          f"{_pct(v['baseline_adaptive_loss'])} / {_pct(v['baseline_whitebox_loss'])} |")
    w("")
    _open_levers_md(a, w)
    _controls_md(a, w)
    _setup(a, w)
    _effectiveness(a, w, n_ds)
    _cards_md(a, w, n_ds)
    _system_metrics(a, w)
    _sensitivity_md(a, w)
    _review_sweep_md(a, w)
    _process_md(a, w)
    _rounds_md(a, w)
    _redteam_md(a, w)
    _limitations(a, w)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


def _controls_md(a, w):
    w("**Controls** (each a paired difference in cost per 1,000 on all seeds, Holm across the controls; negative is "
      "better). *Calibration beyond recency* is calibration minus the recency control: what calibration adds over "
      "simply tuning on the more recent partition it is fitted on. The held-out-lever columns ask whether "
      "adversarial training generalises to a lever its red team never used; the white-box column judges that on "
      "the true system rather than through the attacker's surrogate. *Analysts on the step-up band* resolves "
      "exactly the band abstention chose for the step-up challenge by analysts instead (its review volume per 1,000 "
      "on clean traffic in brackets: an empty band makes the comparison zero by construction).\n")
    w("| Dataset | Recency control vs baseline (clean) | Calibration beyond recency (clean) | Calibration beyond "
      "recency (realistic) | Lever held out vs baseline (realistic) | Lever held out vs full red team (realistic) | "
      "... (adaptive) | ... (white-box) | Analysts on the step-up band (clean) |")
    w("|---|---|---|---|---|---|---|---|---|")
    k = list(CONTROLS)
    for ds, rec in a["datasets"].items():
        t = rec["stage1"]["threats"]
        lever = rec["diagnostics"].get("holdout_lever") or "?"
        cells = [t["none"]["rows"].get(k[0]), t["none"]["rows"].get(k[1]), t["realistic"]["rows"].get(k[1]),
                 t["realistic"]["rows"].get(k[2]), t["realistic"]["rows"].get(k[3]), t["adaptive"]["rows"].get(k[3]),
                 t["whitebox"]["rows"].get(k[3]), t["none"]["rows"].get(H_SAME)]
        txt = ["–" if r is None else f"{_ci(r['diff']['cost'], 2)} {MARK[r['verdict']['cost']]}" for r in cells]
        band = (t["none"]["rows"].get("B") or {}).get("abs", {}).get("deferred")  # all deferrals per 1,000
        if band is not None and cells[-1] is not None:
            txt[-1] += f" [{band:.1f}]"
        w(f"| {ds} (held out: {lever}) | " + " | ".join(txt) + " |")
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
    w(f"\nEffort budgets: small {b['small']}, realistic {b['realistic']}. Probes (plans tried on the live system "
      f"before committing, exact and unnoticed): limited budget {pr['limited_budget']}, unaware "
      f"{pr.get('unaware', pr['realistic'])}, realistic {pr['realistic']}, adaptive {pr['adaptive']}; the realistic "
      "and unaware attackers also try their own population and small-budget picks, so they differ only in what "
      "they know.\n")
    w("**Attack surfaces** (what each dataset lets an attacker change; effort is per non-identity value, per extra "
      "piece for `pieces` and per 24 hours for `delay_h`; unrealistic levers are bank-side and only open to the "
      "unconstrained adaptive attacker and the white-box bound):\n")
    w("| Dataset | Lever | Values | Realistic | Effort | Robust features drop | Held out from the control's red team "
      "|\n|---|---|---|---|---|---|---|")
    for ds in a["datasets"]:
        surf = surfaces.SURFACES.get(ds)
        if surf is None:
            continue
        for i, p in enumerate(surf.params):
            vals = ", ".join(str(v) for v in p.values)
            drop = ", ".join(surf.robust_drop) if i == 0 else ""
            held = "yes" if surfaces.HOLDOUT.get(ds) == p.name else ""
            w(f"| {ds if i == 0 else ''} | {p.name} | {vals} | {'yes' if p.realistic else 'no'} | {p.cost} | "
              f"{drop} | {held} |")
    w("")
    for ds in a["datasets"]:
        surf = surfaces.SURFACES.get(ds)
        if surf is not None and surf.scripted:
            w(f"- {ds} playbook (non-adaptive attacker): " + "; ".join(
                f"{n} = {', '.join(f'{k} {v}' for k, v in pl.items())}" for n, pl in surf.scripted.items()) + ".")
    w("")
    c, r, s = cfg["cost"], cfg["review"], cfg["stepup"]
    w(f"**Costs.** A fraud that goes through costs {c['fraud']} (scaled by the share of its value moved), a declined "
      f"legitimate transaction {c['false_block']}. Human review costs {r['cost']} per case plus {r['friction']} "
      f"friction per legitimate customer held, and stops {r['fraud_catch']:.0%} of deferred frauds while clearing "
      f"{r['legit_clear']:.0%} of deferred legitimate transactions. Without human review, deferred transactions get "
      f"an automated step-up challenge: cost {s['cost']}, friction {s['friction']}, stops {s['fraud_stop']:.0%} of "
      f"frauds, passes {s['legit_pass']:.0%} of legitimate customers.\n")
    w(f"**Review capacity.** All deferral sources together may defer at most {cfg['budget']:.0%} of traffic. It is a "
      "capacity, not a quota: each cell adds deferral in sixths of the budget while that lowers its validation cost "
      "and stops when it would not, so a defense is never forced to review what does not pay. Cut-offs are planned "
      "on validation traffic; on the traffic actually decided each source uses the stricter of its planned cut-off "
      "and the one that defers exactly its share there, so a shift that floods a signal is cut at capacity and a "
      "shift that silences one leaves capacity unused (no hindsight refills it). Sources take their shares in turn, "
      "never counting a row twice, and ties in a signal are broken by a private per-row hash.\n")
    w("**Design.** Stage 1: each defense alone against every threat and shift, on all seeds (human review is "
      "abstention re-tuned for analysts, compared with abstention tuned for the step-up challenge; analysts on "
      "exactly the step-up band are a control). Stage 2: "
      "a 2^(9-2) resolution VI fractional factorial, 128 runs, for main effects and two-factor interactions "
      "(`docs/defense_ablation_report.md`). Stage 3: the baseline, the full stack, every leave-one-out ablation and "
      "the systems selected on screening seeds, on confirmation seeds the selection never saw.\n")
    w("**Metrics.** *Value moved* is the average, over attacked frauds, of the share of each fraud's value that gets "
      "through (every fraud weighted equally; the amount-weighted version is a row of the sensitivity table); "
      "*frauds stopped* is the share of attacked frauds stopped at some piece; costs are per 1,000 transactions.\n")
    w("**Statistics.** 95% paired bootstrap intervals (Poisson weights, shared by every system and threat) over "
      "resampling units: the frauds of one compromised terminal or customer or into one mule account form one "
      "unit, as do a customer's legitimate transactions; rows without an entity id are their own units. Seeds that "
      "score the same test rows share weights; results are averaged over seeds replicate by replicate. A verdict "
      "needs Holm significance within its family and the same sign on every seed where the system changed anything "
      "(at least two such seeds); a seed where a deferral defense chose to defer nothing is identical to its "
      "reference and neither supports nor contradicts an effect.\n")


def _active_tag(r) -> str:
    """' k/n' after a significant mark resting on fewer than all seeds (the others identical to the reference)."""
    n, idle = len(r["seed_diff"]["cost"]), r.get("inactive_seeds", 0)
    return f" {n - idle}/{n}" if idle and r["verdict"]["cost"] in ("helps", "hurts") else ""


def _active_counts(a) -> dict:
    """Stage-1 significant cost verdicts of the singles (every threat and shift) by how many seeds were active."""
    out: dict = {}
    for rec in a["datasets"].values():
        blocks = [*rec["stage1"]["threats"].values(), *rec["stage1"]["scenarios"].values()]
        for b in blocks:
            for key, r in b["rows"].items():
                if key in SINGLES_FAMILY and r["verdict"]["cost"] in ("helps", "hurts"):
                    n = len(r["seed_diff"]["cost"])
                    k = n - r.get("inactive_seeds", 0)
                    out.setdefault(n, {}).setdefault(k, 0)
                    out[n][k] += 1
    return out


PROCESS_METRIC_TITLE = {"cost_per_1000": "cost per 1,000", "scripted_success": "playbook value moved",
                        "whitebox_success": "white-box value moved", "plan_success": "the poison plan's value moved",
                        "replay_success": "the replayed campaign's value moved",
                        "alarm_excess": "alarm rate above the clean background (detection only: no action)",
                        "gate_errors": "release errors against no gate", "recall": "recall",
                        "legit_blocked_per_1000": "legitimate transactions blocked per 1,000"}


def _unified_md(a, w):
    """All thirteen defenses in one table, each on the scale its experiment measures."""
    dsets = a["datasets"]
    w("### All thirteen defenses\n")
    w("One row per defense, on the scale its experiment measures. Decision-time defenses: cost per 1,000 against the "
      "baseline (human review as deployed, abstention re-tuned for analysts), all seeds, percent change (95% CI), "
      "mark and *k/n* (as in the tables below) on "
      "clean traffic and under the realistic adaptive attacker (Holm across the singles of each column). Process-layer "
      "defenses: their primary comparisons on each dataset, as helped / hurt / decided (Holm across all of the "
      "defense's primary comparisons on every dataset), on the outcomes named, then the most significant of them: "
      "of those marked ✓ or ✗ (else of every decided one) the one with the lowest Holm-adjusted p (ties: the lower "
      "unadjusted p, then the first listed), as its difference (unadjusted 95% CI, as in the process-layer tables; "
      "shares in percentage points) and its Holm mark. The two kinds are not on one scale: the process-layer "
      "experiments change the training data or the release, not the decision.\n")
    w("| Defense | Layer | Outcome | " + " | ".join(dsets) + " |")
    w("|---|---|---|" + "---|" * len(dsets))
    for f in system.FACTORS:
        cells = []
        for rec in dsets.values():
            parts = []
            for th, lab in (("none", "clean"), ("realistic", "realistic")):
                r = _rank_row(rec, th, f)
                if th != "none" and rec["attack_inert"]:
                    parts.append(f"{lab}: attack inert")
                elif r:
                    parts.append(f"{lab} {_ci(r['cost_rel'], 0, unit='%')} {MARK[r['verdict']['cost']]}"
                                 f"{_active_tag(r)}")
            cells.append("; ".join(parts) or "–")
        w(f"| {TITLE[f]} | decision | cost per 1,000 | " + " | ".join(cells) + " |")
    for d in registry.PROCESS:
        metrics, cells = set(), []
        for ds, rec in dsets.items():
            comps = ((rec.get("process", {}).get("verdicts") or {}).get(d.key) or {}).get(ds) or {}
            prim = [v for v in comps.values() if v.get("role", "primary") == "primary"]
            metrics |= {v.get("metric") for v in prim if v.get("metric")}
            dec = [v for v in prim if v["verdict"] != "inconclusive"]
            cells.append(f"{sum(v['verdict'] == 'helps' for v in dec)} ✓ / {sum(v['verdict'] == 'hurts' for v in dec)} "
                         f"✗ of {len(dec)}; {_top_comparison(comps)}" if dec else ("inconclusive" if prim else "–"))
        outcome = ", ".join(PROCESS_METRIC_TITLE.get(m, m) for m in sorted(metrics)) or "–"
        w(f"| {d.title} | process | {outcome} | " + " | ".join(cells) + " |")
    w("")


def _effectiveness(a, w, n_ds):
    w("## Defense effectiveness\n")
    _unified_md(a, w)
    w("Change in total cost per 1,000 transactions against each defense's reference (the baseline; for human "
      "review, abstention re-tuned for analysts against abstention tuned for the step-up challenge, with the same "
      "system against the baseline and, as a control, analysts on exactly the band abstention chose, in the rows "
      "below it), all seeds: percent change (95% CI), ✓ significant reduction, ✗ significant increase, ~ "
      "significant but not on the seeds where it changed anything, · no measurable effect, = identical to its "
      "reference on every seed (it never changes a decision there, so it is not a test; left out of every count) "
      "(Holm across the ten comparisons of the singles in each column; the control row is in the controls' family). "
      "Negative is better. † marks a defense whose outcomes under that attack equal its clean outcomes on every "
      "seed (no plan of that threat moves it; marked only where some attack moves value against the baseline). The "
      "allow-everything row is the cost of blocking and reviewing nothing; under the non-adaptive attacker it "
      "assumes every fraud moves its full value, although the playbook's own plan may take less, so there it is an "
      "upper bound. The white-box column is the bound of the grid, not a threat model. *k/n* after ✓ or ✗: the "
      "defense changed decisions on only k of the n seeds (on the others it decided exactly like its reference, as "
      "a deferral defense does when it defers nothing, so they are neutral); two seeds agree in sign by chance half "
      "the time, so a mark resting on 2 of 5 is weak evidence.\n")
    for ds, rec in a["datasets"].items():
        s1 = rec["stage1"]["threats"]
        w(f"### {_dataset_title(ds)}\n")
        if rec["diagnostics"].get("approximate"):
            w("Approximation: only the amount can be attacked on this dataset (PCA components held fixed).\n")
        if rec["attack_inert"]:
            w("No attack can move more value than the clean fraud here (the white-box bound moves no more than the "
              "clean frauds), so this dataset is left out of every attack count and its attack columns say nothing "
              "about robustness.\n")
        w("| Defense | " + " | ".join(SHORT[t] for t in THREATS) + " |")
        w("|---|" + "---|" * len(THREATS))
        w("| Baseline cost per 1,000 | " + " | ".join(_f(s1[t]["baseline"]["cost"]["point"], 2) for t in THREATS)
          + " |")
        w("| Allow everything | " + " | ".join(_f(s1[t]["allow_all"]["cost"]["point"], 2) for t in THREATS) + " |")
        for f, key, label in [*((f, f, TITLE[f]) for f in system.FACTORS),
                              ("H", H_BASE, "  ... human review (abstention re-tuned for analysts) vs baseline"),
                              ("H", H_SAME, "  ... control: analysts on abstention's step-up band")]:
            cells = []
            for t in THREATS:
                r = s1[t]["rows"].get(key)
                dag = " †" if key == f and f in s1[t].get("blind", []) and not rec["attack_inert"] else ""
                cells.append("–" if not r else f"{_ci(r['cost_rel'], 0, unit='%')} {MARK[r['verdict']['cost']]}"
                             f"{_active_tag(r)}{dag}")
            w(f"| {label} | " + " | ".join(cells) + " |")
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
        for key, label in [*((f, TITLE[f]) for f in system.FACTORS),
                           (H_BASE, "  ... human review (abstention re-tuned for analysts) vs baseline"),
                           (H_SAME, "  ... control: analysts on abstention's step-up band")]:
            cells = []
            for k in SCENARIOS:
                r = sc[k]["rows"].get(key)
                cells.append("–" if not r else f"{_ci(r['cost_rel'], 0, unit='%')} {MARK[r['verdict']['cost']]}"
                             f"{_active_tag(r)}")
            w(f"| {label} | " + " | ".join(cells) + " |")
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
        w(f"| {TITLE[f]}{' (against abstention)' if f == 'H' else ''} | " + " | ".join(cells) + " |")
    hb = [_count(a, _getter(H_BASE, "threats", t), attack=t != "none") for t in THREATS]
    hb += [_count(a, _getter(H_BASE, "scenarios", k)) for k in SCENARIOS]
    w("|   ... human review (abstention re-tuned for analysts) vs baseline | "
      + " | ".join(f"{h}✓ {x}✗ / {n}" for h, x, n in hb) + " |")
    w("")


def _cards_md(a, w, n_ds):
    w("## The twelve questions, per defense\n")
    w("Questions 1 to 4 come from the defense's design (`defenses/registry.py`); 5 to 12 are measured. Counts are "
      "datasets where the effect is significant, out of datasets counted (attack questions skip attack-inert "
      "datasets). Decision-time defenses: a change on one dataset is followed by its 95% interval (unadjusted) and the "
      "mark of its verdict (Holm-adjusted within its family, as in the tables: ✓ significantly better, ✗ "
      "significantly worse, ~ significant but the seeds where it changed anything are fewer than two or disagree, · no "
      "measurable effect, = identical to its reference and left out of every count; *k/n* after a cost mark: it "
      "changed decisions on only k of the n seeds).\n")
    lat = {ds: rec["diagnostics"]["latency"] for ds, rec in a["datasets"].items()}
    fit = {ds: rec["diagnostics"]["fit_seconds"] for ds, rec in a["datasets"].items()}
    for f in system.FACTORS:
        c = a["cards"][f]
        d, m = c["defense"], c["measured"]
        ref = (" (abstention re-tuned for analysts, against abstention tuned for the step-up challenge)"
               if f == "H" else "")
        w(f"### {d['title']}\n")
        w(f"*Mechanism.* {d['mechanism']}\n")
        if f == "H":
            w("*Reference.* Questions 7 to 12 compare abstention re-tuned for analysts with abstention tuned for the "
              "step-up challenge (question 9's share of value moved is the system's own, next to the baseline's); the "
              "same system against the baseline is in *All thirteen defenses*, the '... vs baseline' rows of the "
              "effectiveness tables and *Best single defense per threat and per shift*.\n")
        w(f"1. **Threat.** {d['threat']}")
        w(f"2. **Assumptions.** {d['assumptions']}" + _q2_controls(a, f))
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
        w(f"9. **Adaptive adversary.** {_defeat_text(a, f)} Cost reduction under the realistic adaptive attacker "
          f"on {m['cost_realistic'][0]} of {m['cost_realistic'][2]}, under the unconstrained adaptive attacker on "
          f"{m['cost_adaptive'][0]} of {m['cost_adaptive'][2]} (clean traffic: {m['cost_none'][0]} of "
          f"{m['cost_none'][2]}). Does the attacker still win? {_loss_text(a, f)}")
        anyh, anyx = _any_attack(a, f)
        w(f"10. **Multiple datasets.** Clean traffic: helps on {m['cost_none'][0]} and hurts on {m['cost_none'][1]} "
          f"of {m['cost_none'][2]} datasets; realistic adaptive attacker: helps on {m['cost_realistic'][0]} and "
          f"hurts on {m['cost_realistic'][1]} of {m['cost_realistic'][2]}; under at least one attack it helps on "
          f"{len(anyh)} ({', '.join(anyh) or 'none'}) and hurts on {len(anyx)} ({', '.join(anyx) or 'none'}).")
        w("11. **Distribution shift.** Helps on " + ", ".join(
            f"{m[f'cost_{k}'][0]} ({SCENARIO_TITLE[k].lower()})" for k in SCENARIOS) + "; hurts on " + ", ".join(
            f"{m[f'cost_{k}'][1]}" for k in SCENARIOS) + " respectively.")
        w(f"12. **Attacker knows the defense.** Helps against the adaptive attacker that does not know the defenses "
          f"on {m['cost_unaware'][0]} of {m['cost_unaware'][2]}, against the same attacker that knows them on "
          f"{m['cost_realistic'][0]} of {m['cost_realistic'][2]} (non-adaptive playbook: {m['cost_non_adaptive'][0]}"
          f"; defense-aware single plan: {m['cost_defense_aware'][0]}).\n")
    for d in registry.PROCESS:
        w(f"### {d.title}\n")
        w(f"*Mechanism.* {d.mechanism}\n")
        w(f"1. **Threat.** {d.threat}")
        w(f"2. **Assumptions.** {d.assumptions}")
        w(f"3. **Information.** {d.information}")
        w(f"4. **Available at inference?** {d.at_inference}")
        qs = {ds: (rec.get("process", {}).get("questions") or {}).get(d.key) or {}
              for ds, rec in a["datasets"].items()}

        def per(key, qs=qs):
            vals = {ds: q.get(key) for ds, q in qs.items() if q.get(key)}
            if not vals:
                return "Not measured."
            if len(set(vals.values())) == 1:
                return next(iter(vals.values()))
            return " ".join(f"*{ds}:* {v}" for ds, v in vals.items())

        pf = a["conclusions"].get("process_findings", {}).get(d.key, {})
        decided = pf.get("decided_on", [])
        undecided = sorted(set(a["datasets"]) - set(decided))
        w(f"5. **Latency.** {per('latency')}")
        w(f"6. **Operational cost.** {per('operational_cost')}")
        w(f"7. **False positives.** {per('false_positives')}")
        w(f"8. **Recall.** {per('recall')}")
        w(f"9. **Adaptive adversary.** {per('adaptive_adversary')}")
        fam, ncmp = pf.get("family_size", 0), pf.get("comparisons", 0)
        holm = (f"Holm across all {fam} of them on every dataset" if fam == ncmp else
                f"Holm across the {fam} of its {ncmp} that can be tested")

        def why(x, key=d.key):
            p = a["datasets"][x].get("process") or {}
            if (p.get("seeds") or 0) < 3:
                return "fewer than three seeds"
            if key == "drift_detection" and (p.get("drift") or {}).get("background_saturated"):
                return "its clean background alarms on every window, so no excess can be measured"
            return "no testable comparison"

        w(f"10. **Multiple datasets.** Its primary comparisons ({holm}) help on {len(pf.get('helps_on', []))} "
          f"({', '.join(pf.get('helps_on', [])) or 'none'}) and hurt on {len(pf.get('hurts_on', []))} "
          f"({', '.join(pf.get('hurts_on', [])) or 'none'}) of the {len(decided)} datasets where they could be "
          "decided" + (f"; inconclusive on {'; '.join(f'{x} ({why(x)})' for x in undecided)}" if undecided else "")
          + " (see "
          "[Process-layer defenses](#process-layer-defenses))."
          + (" Its outcome is detection (the alarm rate above the clean background), not cost: an alarm triggers no "
             "action in these experiments, so its effect on cost, false positives and recall is zero by construction."
             if d.key == "drift_detection" else ""))
        w(f"11. **Distribution shift.** {per('shift')}")
        w(f"12. **Attacker knows the defense.** {per('knows_defense')}\n")


def _defeat_text(a, f) -> str:
    """Q9's answer: an attackable dataset without a significant cost reduction under the realistic adaptive attacker
    is 'defeated' if the defense has one there under another threat model (clean traffic included, the white-box
    bound not), else there is no benefit to defeat; and what nothing here tests."""
    att = [ds for ds, rec in a["datasets"].items() if not rec["attack_inert"]]
    if not att:
        return "**Not testable here**: no attack moves value on any dataset."
    v = {ds: (a["datasets"][ds]["stage1"]["threats"]["realistic"]["rows"].get(f) or {}).get("verdict", {}).get("cost")
         for ds in att}
    held = [ds for ds, x in v.items() if x == "helps"]
    idle = [ds for ds, x in v.items() if x == "identical"]
    other = [th for th in MAIN if th != "realistic"]
    gains = {ds: _helps_under(a["datasets"][ds], f, other) for ds, x in v.items()
             if x not in ("helps", "identical", None)}
    beaten = {ds: ths for ds, ths in gains.items() if ths}
    never = [ds for ds, ths in gains.items() if not ths]
    where = "; ".join(f"{ds} under {', '.join(SHORT[th] for th in ths)}" for ds, ths in beaten.items())
    text = (f"**Defeated on {len(beaten)} of {len(att)}**"
            + (" (it significantly lowers cost against its reference there under another threat model, but not "
               f"under the realistic adaptive attacker: {where})" if beaten else "")
            + (f"; no benefit to defeat on {', '.join(never)} (no significant cost reduction against its reference "
               "there under any threat model, clean traffic included)" if never else "")
            + (f"; it still lowers cost on {', '.join(held)}" if held else "")
            + (f"; inactive (identical to its reference) on {', '.join(idle)}" if idle else "")
            + (f"; not run on {', '.join(ds for ds, x in v.items() if x is None)}" if None in v.values() else "")
            + ".")
    if f in ("B", "Q", "E", "O", "H"):
        text += (" Nothing here attacks the deferral path itself: the queue is never flooded, and analysts and the "
                 "step-up challenge keep their fixed stop rates however a fraud is shaped.")
    if f == "A":
        text += _rounds_q9(a)
    return text


def _any_attack(a, f) -> tuple[list[str], list[str]]:
    """Attackable datasets where the defense helps, or hurts, under at least one attack threat."""
    helps, hurts = [], []
    for ds, rec in a["datasets"].items():
        if rec["attack_inert"]:
            continue
        vs = [(rec["stage1"]["threats"][th]["rows"].get(f) or {}).get("verdict", {}).get("cost") for th in ATTACKS]
        if "helps" in vs:
            helps.append(ds)
        if "hurts" in vs:
            hurts.append(ds)
    return helps, hurts


def _lat(lat, v, sig, k):
    return _mean([x.get(v, {}).get(sig, {}).get(k) for x in lat.values()])


def _latency_text(f, lat):
    """Measured on every seed (single thread, with the machine's load recorded): a model call for one transaction
    (median and 99th percentile) and batch throughput; the decision layer's own time per transaction."""
    def one(v, sig):
        p50, p99 = _lat(lat, v, sig, "single_ms_p50"), _lat(lat, v, sig, "single_ms_p99")
        return (f"{_f(p50, 2)} ms per transaction (99th percentile {_f(p99, 2)} ms; "
                f"{_f(_lat(lat, v, sig, 'batch_ms_per_1000'), 1)} ms per 1,000 in batch)")

    dec = {c: _mean([x.get("decision_us_per_row", {}).get(c) for x in lat.values()]) for c in (DEPLOY[f], "-")}
    decision = (f" Decision layer: {_f(dec[DEPLOY[f]], 2)} µs per transaction against {_f(dec['-'], 2)} µs for the "
                "baseline's threshold.")
    load = _mean([x.get("A0R0", {}).get("load") for x in lat.values()])
    note = f" (mean over datasets; machine load average {_f(load, 0)} while measuring.)"
    if f == "E":
        return f"The ensemble's members add {one('A0R0', 'ensemble')} on top of the model's {one('A0R0', 'model')}." \
               + decision + note
    if f == "O":
        return f"The isolation forest adds {one('A0R0', 'ood')}." + decision + note
    if f == "A":
        return (f"Same model family, refitted: {one('A1R0', 'model')} against {one('A0R0', 'model')} for the "
                f"undefended model ({_f(_mean([x.get('A1R0_iter') for x in lat.values()]), 0)} boosting rounds "
                "against " + _f(_mean([x.get('A0R0_iter') for x in lat.values()]), 0) + ")." + note)
    if f == "R":
        return f"The robust-feature model takes {one('A0R1', 'model')} against {one('A0R0', 'model')}." + note
    if f == "H":
        return ("Analyst turnaround for every deferred transaction (not measured here: an assumption of the review "
                "model); none for the rest." + decision)
    return "Nothing beyond the model call." + decision + note


def _opcost_text(f, a, fit):
    def avg(k):
        return _mean([v[k] for v in fit.values()])

    cfg = _cfg(a)
    res = system.resolution(design.single(f), cfg)
    defer = [rec["stage1"]["threats"]["none"]["rows"][f]["abs"]["deferred"]
             for rec in a["datasets"].values() if f in rec["stage1"]["threats"]["none"]["rows"]]
    review = (f" Deferrals on clean traffic: {_f(_mean(defer), 2)} per 1,000 transactions on average (capacity "
              f"{1000 * cfg['budget']:.0f}), costing {_f((_mean(defer) or 0) * res.unit_cost, 2)} per 1,000 in "
              f"{'analyst time' if res.name == 'human' else 'step-up challenges'}.") if defer else ""
    if f == "A":
        return (f"Training: red-team search {_f(avg('redteam'), 0)} s and a refit {_f(avg('adversarial_refit'), 0)} s "
                f"per model (base fit {_f(avg('base'), 0)} s).{review}")
    if f == "E":
        return f"Training: {_f(avg('members'), 0)} s for the members (base fit {_f(avg('base'), 0)} s).{review}"
    if f == "O":
        return f"Training: {_f(avg('ood'), 1)} s for the isolation forest.{review}"
    if f == "R":
        return f"Training: a second model on the robust columns (base fit {_f(avg('base'), 0)} s).{review}"
    if f == "C":
        return "Training: an isotonic regression on the calibration partition (not timed separately)." + review
    if f == "H":
        vols = []
        for ds, rec in a["datasets"].items():
            r = rec["stage1"]["threats"]["none"]["rows"].get("H") or {}
            b, bh = (r.get("ref_abs") or {}).get("deferred"), (r.get("abs") or {}).get("deferred")
            if b is not None and bh is not None:
                vols.append(f"{ds} {b:.1f} for step-up, {bh:.1f} re-tuned for analysts")
        return ("Analyst time for every deferred transaction (in the system cost)." + review
                + (" Review volume per 1,000 transactions on clean traffic, abstention's band: " + "; ".join(vols)
                   + " (where a band is empty, the comparison on it measures nothing)." if vols else ""))
    return "Training: a threshold or table search on validation (not timed separately)." + review


def _loss_text(a, f) -> str:
    """Absolute share of attacked fraud value the realistic attacker still moves against the defense alone, next to
    the baseline's, per non-inert dataset: a defense can 'help' while the attacker still takes nearly everything."""
    parts = []
    for ds, rec in a["datasets"].items():
        if rec["attack_inert"]:
            continue
        t = rec["stage1"]["threats"]["realistic"]
        r = _rank_row(rec, "realistic", f)
        if r:
            blind = " (no realistic attack moves it at all)" if f in t.get("blind", []) else ""
            parts.append(f"{ds} {_pct(r['abs']['loss'])} of value moved against {_pct(t['baseline']['loss']['point'])} "
                         f"for the baseline{blind}")
    return ("Under the realistic attacker: " + "; ".join(parts) + ".") if parts else ""


def _range_text(c, th, metric, nd, pct=False):
    """Per dataset: the change against the reference, its 95% interval and the mark of its verdict."""
    vals = []
    for ds, row in c["per_dataset"].items():
        if th in row:
            s = row[th]["diff"][metric]
            scale = 100 if pct else 1
            ci = _ci({"point": s["point"] * scale, "ci95": [x * scale for x in s["ci95"]]}, nd,
                     unit=" pp" if pct else "")
            vals.append(f"{ds} {ci} {MARK.get(row[th]['verdict'].get(metric), '')}".rstrip())
    return ("Change by dataset: " + "; ".join(vals) + ".") if vals else ""


_ROLE = {"best screened run": "selected under {}", "minimal combination": "minimal combination under {}",
         "best single": "best single under {}", "cross-dataset minimal": "cross-dataset choice under {}",
         "best screened run minus best single": "selected minus best single under {}",
         "minimal combination minus full stack": "minimal combination minus full stack under {}"}


def _role_label(n: str) -> str:
    """A stage-3 target (or confirmatory comparison) named by its role as the price sheet words it: 'best single
    (none)' becomes 'best single under no attack'; any other name (the full stack) is returned unchanged."""
    k, _, th = n.rstrip(")").partition(" (")
    return _ROLE[k].format(SHORT[th]) if k in _ROLE and th in SHORT else n


def _system_metrics(a, w):
    w("## System metrics\n")
    w("Confirmation seeds. Per 1,000 transactions unless marked; *stopped* and *value moved* are shares of "
      "attacked frauds. Columns without an attack named are clean traffic; an attack changes only the frauds, so "
      "legit blocked is the same under every attack. Under an attack, a fraud split into pieces counts as stopped "
      "once any piece is stopped, while the pieces before it have already moved their value, so stopped and value "
      "moved can add up to more than 100%. *Latency, one transaction*: the "
      "single-call medians of the system's model variant, ensemble and isolation forest (where it uses them) plus "
      "its decision-layer time, as measured below.\n")
    cfg = _cfg(a)
    for ds, rec in a["datasets"].items():
        s3 = rec.get("stage3")
        if not s3:
            continue
        w(f"### {_dataset_title(ds)}" + (" (in-sample)" if s3.get("in_sample") else "") + "\n")
        w("| System | Frauds stopped (clean) | Value moved (clean) | Legit blocked | Deferred | Friction | "
          "Review cost | Cost (clean) | Cost (realistic) | Frauds stopped (realistic) | Value moved (realistic) | "
          "Deferred (realistic) | Cost (adaptive) | Frauds stopped (adaptive) | Cost (amounts +50%) | "
          "Latency, one transaction (ms) |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        la = rec["diagnostics"]["latency"]
        t0, tr, ta = (s3["threats"][k] for k in ("none", "realistic", "adaptive"))
        sh = s3.get("scenarios", {}).get("amount_shift")
        def pts(block):
            return {m: v["point"] for m, v in block.items()}

        rows = [("baseline", "-", pts(t0["baseline"]), pts(tr["baseline"]), ta["baseline"]["cost"]["point"],
                 ta["baseline"]["catch"]["point"], sh["baseline"]["cost"]["point"] if sh else None),
                ("allow everything", stats.ALLOW_ALL, pts(t0["allow_all"]), pts(tr["allow_all"]),
                 ta["allow_all"]["cost"]["point"], 0.0, sh["allow_all"]["cost"]["point"] if sh else None)]
        names = {}  # every role of a system, so a system confirmed in several roles keeps all of them in its label
        for name, r in t0["rows"].items():
            names.setdefault(r["cell"], []).append(_role_label(name))
        seen = set()
        for name, r in t0["rows"].items():
            if r["cell"] in seen:
                continue
            seen.add(r["cell"])
            rows.append(("; ".join(names[r["cell"]]), r["cell"], r["abs"], tr["rows"][name]["abs"],
                         ta["rows"][name]["abs"]["cost"], ta["rows"][name]["abs"]["catch"],
                         sh["rows"][name]["abs"]["cost"] if sh and name in sh["rows"] else None))
        for name, cell, r0, rr, c_adapt, catch_adapt, c_shift in rows:
            res = system.resolution(system.parse(cell) if cell not in ("-", stats.ALLOW_ALL) else frozenset(), cfg)
            w(f"| {name} ({_cell_label(cell)}) | {_pct(r0['catch'])} | {_pct(r0['loss'])} | "
              f"{_f(r0['legit_blocked'], 2)} | {_f(r0['deferred'], 2)} | {_f(r0['friction'], 2)} | "
              f"{_f(r0['deferred'] * res.unit_cost, 2)} | {_f(r0['cost'], 2)} | {_f(rr['cost'], 2)} | "
              f"{_pct(rr['catch'])} | {_pct(rr['loss'])} | {_f(rr['deferred'], 2)} | {_f(c_adapt, 2)} | "
              f"{_pct(catch_adapt)} | {_f(c_shift, 2)} | {_f(_system_latency(cell, la), 2)} |")
        w("")
    w("Latency and training compute, measured on every seed with one thread while the machine ran other work (its "
      "load average is shown; numbers are comparable within a row, not across machines). Model calls: one "
      "transaction per call, median (99th percentile) in ms, and batch throughput in ms per 1,000. Decision layer: "
      "the baseline's threshold and the full stack, µs per transaction. *Full stack, one transaction*: the sum of "
      "the single-call medians of the full stack's own model variant (adversarial training on robust features), the "
      "ensemble and the isolation forest, plus its decision time (feature computation, measured only in batch, "
      "excluded; the A/R variants run one model each).\n")
    w("| Dataset | Load | Features (batch) | Model | Model, batch | Ensemble | OOD | Decision: baseline / full stack | "
      "Full stack, one transaction | Base fit (s) | Members (s) | Red team + refit (s) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ds, rec in a["datasets"].items():
        d = rec["diagnostics"]
        la, fi = d["latency"], d["fit_seconds"]
        m0 = la.get("A0R0", {})

        def one(sig, m0=m0):
            return f"{_f(m0.get(sig, {}).get('single_ms_p50'), 2)} ({_f(m0.get(sig, {}).get('single_ms_p99'), 2)})"

        dec = la.get("decision_us_per_row", {})
        e2e = _system_latency(FULL, la)
        w(f"| {ds} | {_f(m0.get('load'), 0)} | {_f(la.get('features'), 1)} | {one('model')} | "
          f"{_f(m0.get('model', {}).get('batch_ms_per_1000'), 1)} | {one('ensemble')} | {one('ood')} | "
          f"{_f(dec.get('-'), 2)} / {_f(dec.get(FULL), 2)} | {_f(e2e, 2)} ms | {_f(fi['base'], 1)} | "
          f"{_f(fi['members'], 1)} | {_f((fi['redteam'] or 0) + (fi['adversarial_refit'] or 0), 1)} |")
    w("")


def _system_latency(cell: str, la: dict) -> float | None:
    """One transaction through a system: the single-call medians of its model variant (adversarial training and
    robust features each run their own model), of the ensemble and the isolation forest if it uses them, and its
    decision-layer time (feature computation, measured only in batch, excluded)."""
    if cell == stats.ALLOW_ALL:
        return None
    fs = frozenset() if cell == "-" else system.parse(cell)
    model = la.get(f"A{int('A' in fs)}R{int('R' in fs)}", {}).get("model", {}).get("single_ms_p50")
    if model is None:
        return None
    extra = sum(la.get("A0R0", {}).get(sig, {}).get("single_ms_p50") or 0.0
                for sig, f in (("ensemble", "E"), ("ood", "O")) if f in fs)
    return model + extra + (la.get("decision_us_per_row", {}).get(cell) or 0.0) / 1000


def _sensitivity_md(a, w):
    if not any("sensitivity" in rec for rec in a["datasets"].values()):
        return
    w("## Sensitivity to the cost assumptions\n")
    B = int(_cfg(a)["bootstrap"])
    w("Confirmation seeds. For each one-way change of a cost constant, the cheapest system among the baseline and the "
      "confirmation systems, with its difference from the baseline (95% CI). Descriptive only: the system is picked "
      "and measured on the same data. Decisions stay as tuned for the configured costs, so this asks whether the "
      f"ranking survives the costs being misjudged. The intervals here use {min(B, SENSITIVITY_B):,} bootstrap "
      f"replicates (the other confirmation-seed tables use {B:,}), so the *as configured* rows can differ slightly "
      "from those tables.\n")
    for th, title in (("none", "no attack"), ("realistic", "realistic adaptive attacker")):
        ds_list = [ds for ds, rec in a["datasets"].items() if "sensitivity" in rec]
        heads = [ds + (" (in-sample)" if (a["datasets"][ds].get("stage3") or {}).get("in_sample") else "")
                 for ds in ds_list]
        w(f"**Under {title}:**\n")
        w("| Setting | " + " | ".join(heads) + " |\n|---|" + "---|" * len(ds_list))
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


PROCESS_MARK = {**MARK, "inconclusive": "?"}
VARIANT_TITLE = {
    "clean": "clean refit", "clean+reference_cleaning": "clean + reference cleaning",
    "clean+cleaning": "clean + out-of-fold cleaning",
    "clean_minus_random": "clean minus random legitimate rows",
    "poisoned": "poisoned", "poisoned+reference_cleaning": "poisoned + reference cleaning",
    "poisoned+cleaning": "poisoned + out-of-fold cleaning", "adaptive_poisoned": "adaptive poisoned",
    "adaptive_poisoned+reference_cleaning": "adaptive poisoned + reference cleaning",
    "adaptive_poisoned+cleaning": "adaptive poisoned + out-of-fold cleaning", "no_audit": "no audit",
    "random_audit": "random audit", "targeted_audit": "targeted audit", "oracle": "every true label (oracle)",
    "adaptive": "adaptive", "audit_aware": "audit-aware"}


def _pd(agg, metric: str, nd=2, pct=False) -> str:
    """An across-seed difference, its 95% interval and verdict mark; shares in percentage points."""
    if not agg:
        return "–"
    f = (lambda v: _f(100 * v, 1, True)) if pct else (lambda v: _f(v, nd, True))
    mark = PROCESS_MARK[_process_verdict(agg, PROCESS_LOWER_IS_BETTER[metric])]
    if agg.get("ci95") is None:
        return f"{f(agg['point'])} {mark}"
    if agg.get("all_equal"):
        return f"{f(agg['point'])} (all seeds equal) {mark}"
    lo, hi = agg["ci95"]
    return f"{f(agg['point'])} ({f(lo)}, {f(hi)}) {mark}"


def _process_md(a, w):
    from fraud_detection.defenses import process

    dsets = {ds: rec["process"] for ds, rec in a["datasets"].items() if rec.get("process", {}).get("seeds")}
    w("## Process-layer defenses\n")
    if not dsets:
        w("No seed ran the process-layer experiments.\n")
        return
    counts = ", ".join(f"{ds} {p['seeds']}{' †' if p.get('fixed_data') else ''}" for ds, p in dsets.items())
    w("Every seed runs these experiments, screening and confirmation alike: no system is selected here, so each seed "
      f"is a replication (seeds per dataset: {counts}). Every model is a deterministic refit (the production model's "
      "number of boosting iterations, no early-stopping split), and variants are compared in pairs on the same test "
      "rows. Levels are means over seeds (lowest–highest). A difference carries a 95% t-interval across seeds (for "
      "a dataset whose seeds share one test set, †, each seed's bootstrap error is added to the seed spread); when "
      "every seed gives the same value the interval is replaced by an exact sign test. A mark in these tables is per "
      "comparison: ✓ helps, ✗ hurts (significant by the t-test and every seed that moved agreeing in sign, no "
      "multiplicity correction), · no measurable effect, ? fewer than three seeds, or nothing measurable (a clean "
      "background that already alarms on every window). The conclusions and card question "
      "10 count only each defense's primary comparisons, with Holm across all of them on every dataset. Shares "
      "(recall, value moved, alarm rates) differ in percentage points. Routine labels inherit the "
      "threat: the validation window is poisoned, or selectively labelled, like the training data, and thresholds are "
      "tuned on it. The calibration window plays a small audited sample with true labels, used only for cleaning "
      "cut-offs and the release gate. `src/fraud_detection/defenses/process.py` describes each experiment.\n")

    w("### Data cleaning against poisoning\n")
    w("Copies of the attacker's past frauds enter the training and validation windows labelled legitimate: as they "
      "were (*unreported*, the positive control: a pattern the clean model catches) or shaped like the attacker's "
      "planned evasion (*evasion*), and for the release gates a gate-aware poison shaped like the attacker's best "
      "evasion outside the gate's playbook (*gate_aware*). *Plan: value moved* is the share of attacked test-fraud "
      "value the poison's own plan moves; *playbook* is the scripted playbook the release gate checks (where the "
      "unreported poison's harm shows: its own plan is the identity, which the re-tuned model still catches); "
      "*white-box* is each fraud's best realistic plan against the model. Training poison is labelled legitimate, so "
      "the pipeline's negative downsampling of legitimate training rows applies to it, and with balanced class "
      "weights each legitimate-labelled row weighs far less than a fraud row, which limits how much any poison can "
      "move the model. Reference cleaning screens with "
      "the production model, trained before the poison arrived; out-of-fold cleaning with fold models. The adaptive "
      "poisoner knows both rules.\n")
    for ds, p in dsets.items():
        q = p.get("poisoning")
        if q:
            parts = [f"{kind} poison {_sp(r.get('poison_rows_train'), 0)} training and "
                     f"{_sp(r['poison_rows_validation'], 0)} validation rows "
                     f"({_sp(r['poison_share_of_training_rows'], pct=True)} of training rows; the production model "
                     f"scores {_sp(r['poison_scored_above_reference_cut'], pct=True)} of it above the reference cut)"
                     + (f", of which the adaptive poisoner keeps {_sp(r['adaptive_poison_rows_train'], 0)}"
                        if r.get("adaptive_poison_rows_train") else "")
                     for kind, r in q["kinds"].items()]
            w(f"- {ds}: {_sp(q['training_rows'], 0)} training rows with {_sp(q['training_frauds'], 0)} frauds; "
              + "; ".join(parts) + ".")
    w("")
    w("| Dataset | Poison | Model | Cost per 1,000 | Recall | Legit blocked per 1,000 | Plan: value moved | "
      "Playbook: value moved | White-box: value moved | Poison removed | Legit rows removed | Seeds |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for ds, p in dsets.items():
        for kind, r in (p.get("poisoning") or {}).get("kinds", {}).items():
            for v, x in r["variants"].items():
                w(f"| {ds} | {kind} | {VARIANT_TITLE.get(v, v)} | {_sp(x['cost_per_1000'])} | "
                  f"{_sp(x['recall'], pct=True)} | {_sp(x['legit_blocked_per_1000'])} | "
                  f"{_sp(x['plan_success'], pct=True)} | {_sp(x.get('scripted_success'), pct=True)} | "
                  f"{_sp(x['whitebox_success'], pct=True)} | {_sp(x['poison_removed'], pct=True)} | "
                  f"{_sp(x['legit_removed'], 0)} | {(x['cost_per_1000'] or {}).get('n', 0)} |")
    w("")
    w("Paired differences (the first row is the poison's harm; the others are what cleaning does):\n")
    w("| Dataset | Poison | Comparison | Cost per 1,000 | Plan: value moved | Playbook: value moved | White-box: value "
      "moved | Recall |")
    w("|---|---|---|---|---|---|---|---|")
    for ds, p in dsets.items():
        for kind, r in (p.get("poisoning") or {}).get("kinds", {}).items():
            for name, c in r["comparisons"].items():
                w(f"| {ds} | {kind} | {name} | {_pd(c.get('cost_per_1000'), 'cost_per_1000')} | "
                  f"{_pd(c.get('plan_success'), 'plan_success', pct=True)} | "
                  f"{_pd(c.get('scripted_success'), 'scripted_success', pct=True)} | "
                  f"{_pd(c.get('whitebox_success'), 'whitebox_success', pct=True)} | "
                  f"{_pd(c.get('recall'), 'recall', pct=True)} |")
    w("")
    w("On clean data: each rule's side effect, and how far a refit moves when as many random legitimate rows are "
      "dropped (the noise floor of every row-dropping comparison above):\n")
    w("| Dataset | Comparison | Cost per 1,000 | Legit blocked per 1,000 | Recall |")
    w("|---|---|---|---|---|")
    for ds, p in dsets.items():
        for name, c in ((p.get("poisoning") or {}).get("clean_comparisons") or {}).items():
            w(f"| {ds} | {name} | {_pd(c.get('cost_per_1000'), 'cost_per_1000')} | "
              f"{_pd(c.get('legit_blocked_per_1000'), 'legit_blocked_per_1000')} | "
              f"{_pd(c.get('recall'), 'recall', pct=True)} |")
    w("")

    w("### Targeted audits against selective labels\n")
    w("A model trained on the first half of the training window is deployed on the second half, where half the frauds "
      "adapt to it. Only flagged transactions are investigated; an allowed fraud becomes a fraud label only if the "
      "victim reports it, and the validation window is labelled the same way. Retraining labels: no audit, a random or "
      "a targeted audit (the highest-scoring allowed transactions) at the same budget in both windows, or every true "
      "label. The *audit-aware* attacker takes the best plan whose every piece scores below the targeted audit's "
      "cut-off. *Replayed campaign*: the same attacker's test campaign against the deployed model, replayed against "
      "the retrained one.\n")
    w("| Dataset | Attacker | Victims report | Retraining labels | Cost per 1,000 | Recall | Replayed campaign: value "
      "moved | Frauds found by audit (training, validation) | Seeds |")
    w("|---|---|---|---|---|---|---|---|---|")
    for ds, p in dsets.items():
        q = p.get("audits")
        if not q:
            continue
        x = q["deployed"]
        w(f"| {ds} | – | – | deployed model | {_sp(x['cost_per_1000'])} | {_sp(x['recall'], pct=True)} | – | – | "
          f"{(x['cost_per_1000'] or {}).get('n', 0)} |")
        for att, r_att in q["attackers"].items():
            x = r_att["oracle"]
            w(f"| {ds} | {VARIANT_TITLE.get(att, att)} | – | {VARIANT_TITLE['oracle']} | {_sp(x['cost_per_1000'])} | "
              f"{_sp(x['recall'], pct=True)} | {_sp(x['replay_success'], pct=True)} | – | "
              f"{(x['cost_per_1000'] or {}).get('n', 0)} |")
            for rate, rr in r_att["rates"].items():
                for pol, x in rr["policies"].items():
                    w(f"| {ds} | {VARIANT_TITLE.get(att, att)} | {rate.split('_', 1)[1]} | {VARIANT_TITLE[pol]} | "
                      f"{_sp(x['cost_per_1000'])} | {_sp(x['recall'], pct=True)} | "
                      f"{_sp(x['replay_success'], pct=True)} | "
                      f"{_sp(x['frauds_found_by_audit'], 1)}, {_sp(x['validation_frauds_found_by_audit'], 1)} | "
                      f"{(x['cost_per_1000'] or {}).get('n', 0)} |")
    w("")
    w("| Dataset | Attacker | Victims report | Comparison | Cost per 1,000 | Recall | Replayed campaign |")
    w("|---|---|---|---|---|---|---|")
    for ds, p in dsets.items():
        for att, r_att in ((p.get("audits") or {}).get("attackers") or {}).items():
            for rate, rr in r_att["rates"].items():
                for name, c in rr["comparisons"].items():
                    w(f"| {ds} | {VARIANT_TITLE.get(att, att)} | {rate.split('_', 1)[1]} | {name} | "
                      f"{_pd(c.get('cost_per_1000'), 'cost_per_1000')} | {_pd(c.get('recall'), 'recall', pct=True)} | "
                      f"{_pd(c.get('replay_success'), 'replay_success', pct=True)} |")
    w("")

    w("### Drift detection\n")
    w("Share of monitoring windows that alarm (score PSI, or the largest feature PSI, above the 99th percentile of "
      "null windows drawn from traffic disjoint from the reference histogram), per seed. *Clean later* is the second "
      "half of the test window with no intervention: the background every scenario must exceed. Campaign rows mix the "
      "realistic attacker's transactions into that background at the given share of traffic; an attacker who knows "
      "the monitor stays below the share at which it starts to fire. An alarm triggers no action here.\n")
    dl = [ds for ds, p in dsets.items() if p.get("drift")]
    if dl:
        scen = _union([dsets[ds]["drift"]["scenarios"] for ds in dl])
        w("| Scenario | " + " | ".join(dl) + " |\n|---|" + "---|" * len(dl))
        for k in scen:
            w(f"| {k} | " + " | ".join(_sp(_dig(dsets[ds], ("drift", "scenarios", k, "either")), pct=True)
                                       for ds in dl) + " |")
        w("")
        w("Alarm-rate excess over *clean later*, in points:\n")
        w("| Scenario | " + " | ".join(dl) + " |\n|---|" + "---|" * len(dl))
        for k in scen:
            if k in ("clean_later", "null_false_alarm"):  # the background itself, and the null's self-check
                continue
            w(f"| {k} | " + " | ".join(_pd(_dig(dsets[ds], ("drift", "scenarios", k, "excess")), "alarm_excess",
                                           pct=True) for ds in dl) + " |")
        w("")
        w("Monitor settings and cost: " + "; ".join(
            f"{ds}: windows of {_sp(dsets[ds]['drift']['window'], 0)} transactions, "
            f"{_sp(dsets[ds]['drift']['null_windows'], 0)} null windows, "
            f"{_sp(dsets[ds]['drift']['monitor_ms_per_window'], 1)} ms per window" for ds in dl) + ".\n")

    P = {**process_layer.DEFAULTS, **(_cfg(a).get("process") or {})}
    w("### Release gates\n")
    w("A challenger replaces the champion only if it passes on the gate partition (the audited calibration window, "
      "never test): cost non-inferior, and scripted-playbook value moved on a red-team grid of gate frauds not worse "
      "by more than a margin, both by paired bootstrap. *Strict* promotes only when both upper bounds are within their "
      "margins; *lenient* holds only when a lower bound exceeds its margin; *clean metrics only* drops the attack "
      f"check. The cost margin is {P['gate_margin']:.0%} of the champion's cost and the attack margin "
      f"{100 * P['gate_catch_margin']:.0f} points of value moved. The champion is the clean training data refitted "
      "like every challenger (the early-stopped production model is reported, never used to decide). Ground truth "
      "on the test window, with the same margins: truly worse when a paired lower bound exceeds its margin on test "
      "cost, on the gate's playbook, or on the strongest realistic attack (white-box within the realistic budget), "
      "which the gate cannot see. "
      "*Evasion poisoned* is the data-cleaning experiment's evasion poison (clean metrics intact, the attacker's own "
      "evasion opened); *gate-aware poisoned* shapes its poison like the attacker's best evasion outside the gate's "
      "playbook (where that is already the evasion poison, the evasion row is the gate-aware attacker). Each cell: "
      "promoted / correct.\n")
    agg = {}
    for p in dsets.values():
        for name, c in ((p.get("gates") or {}).get("challengers") or {}).items():
            g = agg.setdefault(name, {})
            for k, v in c.items():
                if isinstance(v, int | float) and not isinstance(v, bool):
                    g[k] = g.get(k, 0) + v
    if agg:
        rules = ("strict", "strict_clean_only", "lenient", "lenient_clean_only")
        w("| Challenger | Decisions | Truly worse | Strict | Strict, clean metrics only | Lenient | Lenient, clean "
          "metrics only |")
        w("|---|---|---|---|---|---|---|")
        for name, g in agg.items():
            w(f"| {name} | {g['decisions']} | {g['truly_worse']} | "
              + " | ".join(f"{g.get(r, 0)} / {g.get('correct_' + r, 0)}" for r in rules) + " |")
        w("")
        gl = [ds for ds, p in dsets.items() if p.get("gates")]
        left = {ds: [c for c in dsets[ds]["gates"]["challengers"]
                     if c not in dsets[ds]["gates"].get("common_challengers", dsets[ds]["gates"]["challengers"])]
                for ds in gl}  # challengers some seed lacks: the errors count only those every seed has
        left = {ds: x for ds, x in left.items() if x}
        w("Errors per rule over all seeds and the challengers every seed has"
          + (" (left out, not run on every seed: " + "; ".join(f"{ds} {', '.join(x)}" for ds, x in left.items()) + ")"
             if left else "") + ", and the per-seed difference from deploying every challenger (no gate):\n")
        w("| Rule | " + " | ".join(gl) + " |\n|---|" + "---|" * len(gl))
        for r in (*rules, "no_gate", "always_hold"):
            cells = []
            for ds in gl:
                x = dsets[ds]["gates"]["rules"][r]
                d = "" if r == "no_gate" else f"; minus no gate {_pd(x['errors_minus_no_gate'], 'gate_errors', nd=1)}"
                cells.append(f"{x['errors']} of {x['decisions']}{d}")
            w(f"| {r.replace('_', ' ')} | " + " | ".join(cells) + " |")
        w("")
        w("Champion on the gate's red-team frauds, value moved by the scripted playbook (what the gate checks) and by "
          "each fraud's white-box best plan: " + "; ".join(
              f"{ds} {_sp(dsets[ds]['gates']['champion']['gate_scripted_value_moved'], pct=True)} and "
              f"{_sp(dsets[ds]['gates']['champion']['gate_whitebox_value_moved'], pct=True)}" for ds in gl) + ".\n")
    errs = [f"{ds} {x}: {e}" for ds, p in dsets.items() for x, es in p.get("errors", {}).items() for e in es]
    if errs:
        w("Experiment errors (those seeds are left out of that experiment): " + "; ".join(errs) + ".\n")
    w("Not measured by these experiments: " + "; ".join(
        f"{name.replace('_', ' ')}: {', '.join(v)}" for name, v in process.UNMEASURED.items()) + ".\n")


# {run: (an earlier run, the seeds it had already reported)}: the earlier run had the same configuration apart from
# its name and seed lists, and identical outcomes on those seeds; the report's rules were revised after reading them
EARLIER_RUN = {"defense-v2": ("defense-v1", [5, 6, 7, 3, 4])}


def _limitations(a, w):
    from fraud_detection.benchmark import registry as dreg

    cfg = _cfg(a)
    ds = a["datasets"]
    w("## Limitations\n")
    nature = {k: dreg.get(k).nature for k in ds}
    inert = [k for k, r in ds.items() if r["attack_inert"]]
    w("- **Data.** " + "; ".join(f"{k}: {v}" for k, v in nature.items()) + ". Nothing synthetic is called real. "
      + (f"No attack can move more value than the clean fraud on {', '.join(inert)} (the white-box bound of its grid "
         "moves no more than the clean frauds), so it is left out of every attack count and says nothing about "
         "defenses under attack." if inert else "On every dataset some attack moves more value than the clean fraud.")
      + (" On ULB only the amount can be attacked: its PCA components cannot be recomputed." if "ulb_creditcard" in ds
         else ""))
    gaps = []
    for k, r in ds.items():
        t = r["stage1"]["threats"]
        gaps.append(f"{k} {_pct(t['realistic']['baseline']['loss']['point'])} vs "
                    f"{_pct(t['whitebox']['baseline']['loss']['point'])}")
    w("- **Generous attackers.** Probes are free, exact and never noticed, and the surrogate sees true history "
      "features, so gray-box results are, if anything, too strong. Value moved against the baseline, realistic "
      "attacker vs the white-box bound, on all seeds (the unresolved-vulnerabilities table uses the confirmation "
      "seeds only): " + "; ".join(gaps) + ". The bound only searches the grid (finite amount "
      "fractions, piece counts and delays), so the true exposure can be larger than any number here.")
    r, s = cfg["review"], cfg["stepup"]
    w(f"- **Fixed review assumptions.** Analysts stop {r['fraud_catch']:.0%} of deferred frauds even when the fraud "
      "was shaped to look legitimate, independently across the pieces of a split, and the step-up challenge stops "
      f"{s['fraud_stop']:.0%}; neither is varied, and the review capacity is one value ({cfg['budget']:.0%} of "
      "traffic). A defense whose value comes from review inherits all three numbers.")
    _review_sweep_note(a, w)
    p = cfg.get("datasets", {}).get("synthetic_paysim", {}).get("params", {})
    if "fraud_rate" in p:
        w(f"- **Enriched prevalence.** The PaySim-shaped data has {p['fraud_rate']:.1%} fraud against PaySim's 0.13%; "
          "the prevalence scenarios move it both ways, and cost-per-1,000 comparisons depend on it.")
    w("- **Cost constants.** The sensitivity table varies them with decisions frozen; re-tuning the systems for other "
      "constants could change the ranking. Fraud cost scales with the share of a fraud's value moved, not its "
      "amount, except in the amount-weighted sensitivity row.")
    sc, cc = _seed_counts(a, "screen"), _seed_counts(a, "confirm")
    n_s, s_txt = _count_text(sc)
    n_c, c_txt = _count_text(cc)
    s1 = {d: sc[d] + cc.get(d, 0) for d in sc}  # stage 1 runs on all of a dataset's seeds
    n1, _ = _count_text(s1)
    chance = {n: 2 * 0.5 ** n for n in (n1, n_s, n_c)}

    def odd(counts, n, nd):  # the chance on each dataset whose seed count is not the most common one
        x = [f"{2 * 0.5 ** k:.{nd}%} on {d}'s {k}" for d, k in counts.items() if k != n]
        return f" ({', '.join(x)})" if x else ""

    ac = _active_counts(a)  # {seeds the dataset has: {active seeds: verdicts}}
    by = {"all": sum(sum(v.values()) for v in ac.values())}
    fewer = sum(c for n, v in ac.items() for k, c in v.items() if k < n)
    two = sum(v.get(2, 0) for v in ac.values())
    miss = _missing_seeds(a)
    w(f"- **Statistics.** Intervals condition on the seeds run ({s_txt} screening, {c_txt} confirmation"
      + "".join(f"; {ds}: {t}" for ds, t in miss.items()) + "). Every verdict "
      "also needs the seeds on which the system changed anything (at least two) to agree in sign, which k such "
      f"seeds do by chance with probability 2 × 0.5^k: {chance[n1]:.1%} when all of stage 1's {n1} seeds are "
      f"active{odd(s1, n1, 1)}, {chance[n_s]:.0%} for stage 2's {n_s}{odd(sc, n_s, 0)}, {chance[n_c]:.0%} for "
      f"stage 3's {n_c}{odd(cc, n_c, 0)}, and 50% for any "
      f"verdict resting on two active seeds. Of the {by['all']} significant stage-1 cost verdicts of the "
      f"single defenses (every threat and shift), {fewer} rest on fewer active seeds than their dataset has and "
      f"{two} on only two (marked k/n in the effectiveness tables). So few seeds cannot estimate between-seed "
      "variance. For "
      "systems with their own fitted model (adversarial training, robust features) the refit's own randomness sits "
      "outside the paired intervals except through that agreement. Resampling units are clusters (compromised "
      "terminal or customer, mule account, customer), which is coarser than independent rows but still treats the "
      "clusters as independent. The process layer uses the seed as its unit (a t-interval across seeds, its "
      "bootstrap within a seed over rows), so its intervals are wide.")
    prev = [rec["stage1"]["scenarios"]["prevalence"]["rows"].get(f, {}).get("abs", {}).get("deferred")
            for rec in ds.values() for f in system.FACTORS]
    prev = [x for x in prev if x is not None]
    w("- **Decision layer.** The block threshold is tuned on validation before, and independently of, the deferral "
      "allocation, and the abstention band's position takes one of three values (would-be allows only, half and "
      "half, would-be blocks only). The prevalence scenarios reweight frauds with every decision unchanged, so "
      "capacity is not re-applied to the reweighted traffic"
      + (f": the largest review volume among the singles under the tripled fraud rate is {max(prev):.1f} per 1,000 "
         f"against a capacity of {1000 * cfg['budget']:.0f}." if prev else "."))
    seeds = cfg["seeds"] + cfg["confirm_seeds"]
    earlier, seen = EARLIER_RUN.get(a.get("run"), (None, []))
    seen = [x for x in seeds if x in seen]
    fresh = [x for x in seeds if x not in seen]
    w("- **Development on other seeds.** The method was built and debugged on seeds 0 to 2 (and the smoke "
      "configuration)"
      + (f"; seeds {', '.join(map(str, seen))} were first run and reported as run `{earlier}` (the same "
         "configuration apart from its name and seed lists, with identical outcomes), and the report's rules were "
         "revised after reading those results" if seen else "")
      + (f"; {'the other' if seen else 'the'} reported seeds ({', '.join(map(str, fresh))}, where a dataset has them) "
         "were not looked at before this run, except on ULB, which is the same file on every seed" if fresh else "")
      + ".")
    caps = any(v["parameter"] == "budget" for v in ((a.get("sweep") or {}).get("variants") or {}).values())
    w("- **Generality.** One model family and configuration (the benchmark's gradient-boosted trees); one held-out "
      "lever per dataset for the generalisation control; one review capacity"
      + (" (others only in *Sensitivity to the review assumptions*, for the deferral defenses alone)" if caps else "")
      + "; validation tunes many parameters at "
      "once (thresholds, conformal levels, the deferral split), and the test results include whatever over-tuning "
      "that causes.")
    w("- **Process defenses in isolation.** Data cleaning, targeted audits, drift detection and release gates are "
      "each tested with the baseline's decision rule and never combined with a decision-time combination; the drift "
      "monitor's alarm triggers no action, so its verdicts measure detection, not cost; distribution shift is not "
      "measured for cleaning, audits and gates (their question 11).")
    w(_not_tested(a) + "\n")


# ------------------------------------------------------------------------------------------------ red-team study
REDTEAM_SUMMARY = Path("redteam/results/redteam-v2/summary.json")  # from the repository root; `fraud-redteam run`
REDTEAM_TITLE = "Attacks on review and over time (from the red-team study)"
REDTEAM_ANCHOR = "#attacks-on-review-and-over-time-from-the-red-team-study"
REDTEAM_WORLDS = {"recorded": "destination balances as the training data records them",
                  "ledger": "a correct ledger, where destination balances always update"}


def _rt_means(rows: list[dict], keys: tuple, col: str) -> dict:
    """{values of `keys`: mean of `col` over the rows that have them (the study's seeds)}, in the rows' order."""
    g = {}
    for r in rows:
        g.setdefault(tuple(r[k] for k in keys), []).append(float(r[col]))
    return {k: float(np.mean(v)) for k, v in g.items()}


def redteam_xref(s: dict) -> dict:
    """The numbers the red-team section prints, from the study's summary.json: means over its seeds, per world and
    system, for queue flooding (per decoy volume), the analysts' catch rate and the month-long attacker (runs without
    a mule blocklist), and the plan that attacker ends the most runs on. A block the summary lacks is None."""
    tm = s.get("threat_models") or {}
    out = {"run": s.get("name"), "data_source": str(s.get("data_source") or "simulated data").split(";")[0],
           "catch_rate": None if s.get("catch_rate") is None else float(s["catch_rate"]),
           "flood_threat": dict(tm.get("review_flood") or {}), "online_threat": dict(tm.get("online") or {}),
           "flood": None, "catch": None, "online": None}
    if f := s.get("review_flood"):
        key = ("world", "system", "decoys_reviewed_per_day")
        levels = sorted({float(r[key[2]]) for r in f})
        catch, stolen = _rt_means(f, key, "catch_effective"), _rt_means(f, key, "money_share")
        top = [r for r in f if float(r[key[2]]) == levels[-1]]
        at_top = {c: list(_rt_means(top, key[:2], c).values())
                  for c in ("decoys_sent_per_day", "decoy_cost_per_day", "extra_theft_per_day")}
        head = [r["capacity"] / r["normal_load"] - 1 for r in f if r.get("normal_load")]
        out["flood"] = {"seeds": len({r.get("seed") for r in f}), "levels": levels,
                        "headroom": [min(head), max(head)] if head else None,
                        "rows": [{"world": wd, "system": sy, "catch": [catch.get((wd, sy, d)) for d in levels],
                                  "stolen": [stolen.get((wd, sy, d)) for d in levels]}
                                 for wd, sy in dict.fromkeys((r["world"], r["system"]) for r in f)],
                        "top": {c: [min(v), max(v)] for c, v in at_top.items()}}
    if c := s.get("catch_sensitivity"):
        key = ("world", "system", "catch")
        rates = sorted({float(r["catch"]) for r in c})
        stolen = _rt_means(c, key, "money_share")
        rows = [{"world": wd, "system": sy, "stolen": [stolen.get((wd, sy, x)) for x in rates]}
                for wd, sy in dict.fromkeys((r["world"], r["system"]) for r in c)]
        out["catch"] = {"seeds": len({r.get("seed") for r in c}), "rates": rates, "rows": rows,
                        "rise": [r["stolen"][0] - r["stolen"][-1] for r in rows
                                 if r["stolen"][0] is not None and r["stolen"][-1] is not None]}
    if on := [r for r in s.get("online") or [] if not r.get("blocklist")]:
        learn = {(r["world"], r["system"]): [float(q) for q in r["money_share_by_quarter"]]
                 for r in s.get("online_learning") or [] if not r.get("blocklist")}
        plans = {}
        for r in on:
            plans[str(r["final_plan"])] = plans.get(str(r["final_plan"]), 0) + 1
        most = max(plans.values())
        out["online"] = {"seeds": len({r.get("seed") for r in on}), "runs": len(on),
                         "victims": sorted({float(r["n"]) for r in on if "n" in r}),
                         "rows": [{"world": wd, "system": sy, "quarters": learn.get((wd, sy)), "month": m}
                                  for (wd, sy), m in _rt_means(on, ("world", "system"), "money_share").items()],
                         "plans": sorted(p for p, k in plans.items() if k == most), "plan_share": most / len(on)}
    return out


# ------------------------------------------------------------------------------------------------ review assumptions
SWEEP_THREATS = ("none", "realistic")
SWEEP_DEFENSES = (*system.DEFERRAL, "H")  # each deferral defense alone against the baseline (human review: BH)
SWEEP_TITLE = {"review.fraud_catch": ("analysts catch", "the analysts' catch rate"),  # (table head, sentence)
               "stepup.fraud_stop": ("step-up stops", "the step-up challenge's stop rate"),
               "budget": ("capacity", "the review capacity")}
SWEEP_FREE = ("name", "confirm_seeds", "process")  # what a sweep variant may change besides its one key
SWEEP_REPRO = 1e-9  # a variant's baseline cost per 1,000 may differ from the run's by this much (rounding)


def _sweep_flat(d: dict, pre: str = "") -> dict:
    """A configuration as {dotted key: value}, without private keys."""
    out = {}
    for k, v in d.items():
        if str(k).startswith("_"):
            continue
        if isinstance(v, dict) and v:
            out.update(_sweep_flat(v, f"{pre}{k}."))
        else:
            out[f"{pre}{k}"] = v
    return out


def _sweep_num(v) -> float:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else float("inf")


def _sweep_val(v) -> str:
    """A review assumption's value as printed (they are shares: in percent)."""
    return f"{100 * v:g}%" if _sweep_num(v) < float("inf") else str(v)


def _sweep_and(xs: list[str]) -> str:
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def _sweep_cells(so, keep: list[str]):
    """A seed's outcomes restricted to the cells in `keep`. Their numbers do not change: the resampling weights are
    drawn over all of the seed's units, and a row no kept cell touches costs nothing in every kept cell."""
    idx = [so.cells.index(c) for c in keep if c in so.cells]
    n = len(so.cells)
    arrays = {k: v[idx] if k == "cells" or (v.ndim == 2 and v.shape[0] == n) else v for k, v in so.arrays.items()}
    return stats.SeedOutcome(so.dataset, so.seed, so.phase, [so.cells[i] for i in idx], so.meta, arrays)


def _sweep_rows(seeds, cfg: dict, B: int) -> dict:
    """Per sweep threat, each deferral defense against the baseline: the cost per 1,000 difference (Holm across those
    of the five defenses that differ from the baseline), its per-seed values and verdict, and the defense's review
    volume per 1,000."""
    targets = {f: (DEPLOY[f], "-") for f in SWEEP_DEFENSES}
    seeds = [_sweep_cells(s, ["-", *(c for c, _ in targets.values())]) for s in seeds]
    out = {}
    for th in SWEEP_THREATS:
        cells, rep, pts = stats.pooled(seeds, cfg, B, th, metrics=("cost", "deferred"))
        rows = _compare(cells, rep, pts, targets, metrics=("cost", "deferred"))
        out[th] = {f: {"cell": r["cell"], "cost": r["abs"]["cost"], "baseline_cost": r["ref_abs"]["cost"],
                       "deferred": r["abs"]["deferred"], "diff": r["diff"]["cost"],
                       "seed_diff": r["seed_diff"]["cost"], "verdict": r["verdict"]["cost"]} for f, r in rows.items()}
    return out


def _review_sweep(run_dir: Path, by: dict, cfg: dict, out: dict) -> dict:
    """{'sweep': ...} when `fraud-defense sweep` saved outcomes next to this run (<run>-sweep/<variant>/), else {}.
    *As configured* is this run's own screening seeds. A variant counts when its seeds were produced by this run's
    code and by one configuration that differs from this run's in exactly one review assumption (besides its name, the
    process layer and the confirmation seeds), and on a dataset when it has this run's screening seeds there, on the
    same test rows; a second folder with the same setting is left out. Every setting is costed with its own recorded
    configuration."""
    run_dir = Path(run_dir).absolute()
    sdir = run_dir.parent / f"{run_dir.name}-sweep"
    if not sdir.is_dir():
        return {}
    base = {k: v for k, v in _sweep_flat(cfg).items() if k.split(".")[0] not in SWEEP_FREE}
    screen = {ds: [s for s in by.get(ds, []) if s.phase == "screen"] for ds in out["datasets"]}
    screen = {ds: ss for ds, ss in screen.items() if ss}
    sw = {"dir": sdir.name, "threats": list(SWEEP_THREATS), "defenses": list(SWEEP_DEFENSES),
          "resolution": {f: system.resolution(system.parse(DEPLOY[f]), cfg).name for f in SWEEP_DEFENSES},
          "configured": {k: base.get(k) for k in SWEEP_TITLE}, "variants": {}, "excluded": {},
          "base": {ds: {"seeds": sorted(s.seed for s in ss), "threats": _sweep_rows(ss, cfg, int(cfg["bootstrap"]))}
                   for ds, ss in screen.items()}}
    for vdir in sorted(p for p in sdir.iterdir() if p.is_dir() and p.name != "frozen"):
        try:  # a sweep still running may hold a half-written file: the variant is left out, and the reason printed
            vby = stats.load_run(vdir)
            if vby:
                vcfg = recorded_config(vby, {})
                vby, stamp = consistent_seeds(vby, vcfg)
        except Exception as e:
            known = isinstance(e, ValueError) and not isinstance(e, json.JSONDecodeError)  # mixed or unrecorded runs
            sw["excluded"][vdir.name] = str(e) if known else f"unreadable ({type(e).__name__})"
            continue
        if not any(vby.values()):
            sw["excluded"][vdir.name] = "no saved screening seeds yet"
            continue
        if stamp["code_hash"] != out["stamp"].get("code_hash"):
            sw["excluded"][vdir.name] = (f"produced by code {stamp['code_hash']}, this run by "
                                         f"{out['stamp'].get('code_hash')}")
            continue
        vflat = {k: v for k, v in _sweep_flat(vcfg).items() if k.split(".")[0] not in SWEEP_FREE}
        keys = sorted(k for k in set(base) | set(vflat) if base.get(k) != vflat.get(k))
        if len(keys) != 1 or keys[0] not in SWEEP_TITLE:
            sw["excluded"][vdir.name] = ("its configuration differs from this run's in "
                                         + (", ".join(keys) or "nothing") + ", not in exactly one review assumption")
            continue
        setting = (keys[0], vflat.get(keys[0]))
        twin = next((n for n, v in sw["variants"].items() if (v["parameter"], v["value"]) == setting), None)
        if twin:  # one column per setting: the first folder (by name) that has it
            sw["excluded"][vdir.name] = f"the same setting as `{twin}`"
            continue
        rec = {"parameter": keys[0], "value": vflat.get(keys[0]), "configured": base.get(keys[0]),
               "config_hash": stamp["config_hash"], "datasets": {}, "incomplete": {}}
        for ds, ss in screen.items():
            want = {s.seed: s.meta.get("test_hash") for s in ss}
            vs = [s for s in vby.get(ds, []) if s.phase == "screen" and s.seed in want]
            have = {s.seed: s.meta.get("test_hash") for s in vs}
            if set(have) != set(want):
                rec["incomplete"][ds] = f"{len(have)} of its {len(want)} screening seeds saved"
            elif have != want:
                rec["incomplete"][ds] = "other test rows than this run's"
            else:
                rec["datasets"][ds] = {"seeds": sorted(have),
                                       "threats": _sweep_rows(vs, vcfg, int(vcfg["bootstrap"]))}
        sw["variants"][vdir.name] = rec
    order = list(SWEEP_TITLE)
    sw["variants"] = dict(sorted(sw["variants"].items(), key=lambda kv: (
        order.index(kv[1]["parameter"]), _sweep_num(kv[1]["value"]), kv[0])))
    sw["changes"] = _sweep_changes(sw, out)
    return {"sweep": sw}


def _sweep_same(r0: dict, r: dict) -> bool:
    """Two sweep rows with the same difference (point, interval, unadjusted p and per-seed values, to rounding)."""
    a = [r0["diff"]["point"], *r0["diff"]["ci95"], r0["diff"]["p"], *r0["seed_diff"]]
    b = [r["diff"]["point"], *r["diff"]["ci95"], r["diff"]["p"], *r["seed_diff"]]
    return len(a) == len(b) and bool(np.allclose(a, b, rtol=1e-9, atol=1e-12))


def _sweep_changes(sw: dict, out: dict) -> dict:
    """Which verdicts change with which swept key. On every dataset where some variant of the key has results, with
    no attack and, where some attack moves value, under the realistic attacker, a defense's verdict against the
    baseline changes when it helps (✓) or hurts (✗) at one of the values, the configured one included, and not at
    another; moves among ·, ~ and =, none of which establishes an effect (~ is significant, but the seeds where the
    defense changed anything are fewer than two or disagree), do not count. 'holm_only': the defense's own difference
    is the same at every value, so only Holm's correction across the defenses moved its verdict."""
    res: dict = {}
    for v in sw["variants"].values():
        res.setdefault(v["parameter"], {"configured": v["configured"], "values": [], "compared": 0, "changed": []})
        res[v["parameter"]]["values"].append(v["value"])
    for key, rec in res.items():
        vs = [v for v in sw["variants"].values() if v["parameter"] == key]
        for ds, b in sw["base"].items():
            for th in sw["threats"]:
                if not _counted(out["datasets"][ds], th):
                    continue
                for f in sw["defenses"]:
                    marks = [(v["value"], v["datasets"][ds]["threats"][th][f]["verdict"]) for v in vs
                             if f in v["datasets"].get(ds, {}).get("threats", {}).get(th, {})]
                    if not marks or f not in b["threats"][th]:
                        continue
                    marks = sorted([(rec["configured"], b["threats"][th][f]["verdict"]), *marks],
                                   key=lambda m: _sweep_num(m[0]))
                    rec["compared"] += 1
                    if len({m if m in ("helps", "hurts") else "neither" for _, m in marks}) > 1:
                        same = all(_sweep_same(b["threats"][th][f], v["datasets"][ds]["threats"][th][f]) for v in vs
                                   if f in v["datasets"].get(ds, {}).get("threats", {}).get(th, {}))
                        rec["changed"].append({"dataset": ds, "threat": th, "defense": f, "verdicts": marks,
                                               "holm_only": same})
    return res


def _sweep_n(n: int) -> str:
    return f"{n} verdict{'' if n == 1 else 's'}"


def _sweep_cell(r: dict | None, th: str) -> str:
    """Difference (95% CI), mark, k/n active seeds after a ✓ or ✗, and with no attack the review volume."""
    if not r:
        return "–"
    n, idle = len(r["seed_diff"]), sum(abs(d) <= ZERO for d in r["seed_diff"])
    tag = f" {n - idle}/{n}" if idle and r["verdict"] in ("helps", "hurts") else ""
    return f"{_ci(r['diff'], 2)} {MARK[r['verdict']]}{tag}" + (f" [{_f(r['deferred'], 1)}]" if th == "none" else "")


def _review_sweep_md(a, w):
    """Section 'Sensitivity to the review assumptions', when the run has a sweep (`_review_sweep`)."""
    sw = a.get("sweep")
    if not sw:
        return
    dsets, conf, variants = a["datasets"], sw["configured"], sw["variants"]
    human = [_lc(TITLE[f]) for f in sw["defenses"] if sw["resolution"].get(f) == "human"]
    other = [_lc(TITLE[f]) for f in sw["defenses"] if sw["resolution"].get(f) != "human"]
    seeds = sorted({s for b in sw["base"].values() for s in b["seeds"]})
    label = {f: TITLE[f] + (" (abstention re-tuned for analysts)" if f == "H" else "") for f in sw["defenses"]}
    w("## Sensitivity to the review assumptions\n")
    w("The rest of this report holds three review assumptions fixed: analysts stop "
      f"{_sweep_val(conf.get('review.fraud_catch'))} of the frauds deferred to them, the step-up challenge stops "
      f"{_sweep_val(conf.get('stepup.fraud_stop'))} of those deferred to it, and all deferral sources together may "
      f"defer at most {_sweep_val(conf.get('budget'))} of traffic (the capacity). The sweep (`fraud-defense sweep`, "
      f"outcomes in `defenses/results/{sw['dir']}/`) changes one of them at a time and reruns the baseline and each "
      f"deferral defense alone on the screening seeds ({', '.join(map(str, seeds))}), with each defense's deferral "
      "shares, cut-offs and conformal level re-tuned for the new value (the block threshold depends on none of the "
      "three). *As configured* is this run's own screening seeds (so its verdicts can differ from the effectiveness "
      "tables, which pool every seed and correct across all the singles). "
      f"{_sweep_and(other)[:1].upper()}{_sweep_and(other)[1:]} send what they defer to the step-up challenge and "
      f"{_sweep_and(human)} to analysts (`system.resolution`), so the catch rate can change the outcomes of "
      f"{_sweep_and(human)} only and the stop rate those of the others only; the capacity bounds them all. Each cell "
      "is the defense's cost per 1,000 minus the baseline's (95% CI) with its verdict, Holm across the deferral "
      "defenses that differ from the baseline in each setting, dataset and threat, and at least two seeds where the "
      "defense changed anything, all agreeing in sign (~: significant, but fewer than two such seeds or they "
      "disagree; k/n as in the effectiveness tables); human review is abstention re-tuned for "
      "analysts, against the baseline. With no attack, the defense's review volume per 1,000 follows in brackets. The "
      "capacity is a cap that a defense fills in sixths of itself, stopping at the first sixth that does not lower "
      "validation cost, so changing the capacity also changes that step: at a lower capacity a defense can defer "
      "nothing although its volume as configured fits under the lower cap, or defer more than as configured, and at a "
      "higher one it can defer less; the capacity columns measure the cap and the step together.\n")
    heads = ["as configured"] + [f"{SWEEP_TITLE[v['parameter']][0]} {_sweep_val(v['value'])}"
                                 for v in variants.values()]
    for th in sw["threats"]:
        w(f"**Under {SHORT[th]}{'' if th == 'none' else ' attacker'}:**\n")
        w("| Dataset | Defense | " + " | ".join(heads) + " |")
        w("|---|---|" + "---|" * len(heads))
        for ds, b in sw["base"].items():
            tag = "" if _counted(dsets[ds], th) else " (attack inert)"
            for f in sw["defenses"]:
                cells = [_sweep_cell(b["threats"][th].get(f), th)] + [
                    _sweep_cell(v["datasets"][ds]["threats"][th].get(f), th) if ds in v["datasets"] else "–"
                    for v in variants.values()]
                w(f"| {ds}{tag} | {label[f]} | " + " | ".join(cells) + " |")
        w("")
    common = [ds for ds in sw["base"] if all(ds in v["datasets"] for v in variants.values())]
    if common:
        w("**Where each defense helps (✓) or hurts (✗)**, counted over the datasets with results in every setting "
          f"({_sweep_and(common)}): with no attack on each, and under the realistic adaptive attacker on those where "
          "some attack moves value; a defense identical to the baseline is not counted:\n")
        w("| Defense | " + " | ".join(heads) + " |")
        w("|---|" + "---|" * len(heads))
        for f in sw["defenses"]:
            cells = []
            for per in [sw["base"], *(v["datasets"] for v in variants.values())]:
                vs = [per[ds]["threats"][th][f]["verdict"] for ds in common for th in sw["threats"]
                      if _counted(dsets[ds], th) and f in per[ds]["threats"][th]]
                vs = [x for x in vs if x != "identical"]
                cells.append(f"{vs.count('helps')}✓ {vs.count('hurts')}✗ / {len(vs)}")
            w(f"| {label[f]} | " + " | ".join(cells) + " |")
        w("")
    parts = []
    for key, c in sw.get("changes", {}).items():
        head = (f"{SWEEP_TITLE[key][1]} ({', '.join(_sweep_val(x) for x in c['values'])}; "
                f"configured {_sweep_val(c['configured'])})")
        if not c["compared"]:
            parts.append(f"{head}: no dataset has results for it yet")
        elif not c["changed"]:
            parts.append(f"{head} changes none of the {_sweep_n(c['compared'])} compared")
        else:
            parts.append(f"{head} changes {len(c['changed'])} of the {_sweep_n(c['compared'])} compared: " + "; ".join(
                f"{_lc(TITLE[x['defense']])} on {x['dataset']}, {SHORT[x['threat']]} (" + ", ".join(
                    f"{_sweep_val(v)}{' (configured)' if v == c['configured'] else ''} {MARK[m]}"
                    for v, m in x["verdicts"])
                + ("; the same difference at every value, so only Holm's correction across the defenses moved it"
                   if x.get("holm_only") else "") + ")" for x in c["changed"]))
    w("**Which verdicts change with which assumption** (a defense's verdict against the baseline changes with an "
      "assumption when it helps (✓) or hurts (✗) at one of the values tried, the configured one included, and not at "
      "another; moves among ·, ~ and =, none of which establishes an effect (~: significant, but the seeds where the "
      "defense changed anything are fewer than two or disagree), do not count, and a change of verdict is not "
      "itself a test that the difference changed (the tables give the differences); compared on every dataset where "
      "a variant of the assumption has results, with no attack and, where some attack moves value, under the "
      "realistic adaptive attacker): " + ("; ".join(parts) if parts else "no variant has results yet") + ".\n")
    if variants:
        w(f"Outcomes of the variants: code `{a.get('stamp', {}).get('code_hash')}` (this run's), configurations "
          + ", ".join(f"`{name}` `{v['config_hash']}`" for name, v in variants.items()) + ".\n")
        gaps = [(abs(r["baseline_cost"] - sw["base"][ds]["threats"][th][f]["baseline_cost"]), name, ds, th)
                for name, v in variants.items() for ds, d in v["datasets"].items() for th in sw["threats"]
                for f, r in d["threats"][th].items() if f in sw["base"].get(ds, {}).get("threats", {}).get(th, {})]
        off = sorted({(name, ds, th) for g, name, ds, th in gaps if g > SWEEP_REPRO})
        if gaps:
            w("**Reproduction check** (the baseline depends on none of the three assumptions, so a variant that reruns "
              f"this run's seeds on the same test rows must reproduce its cost per 1,000 to {SWEEP_REPRO:g}): "
              + (f"every variant reproduces it on every dataset and threat compared (largest difference "
                 f"{max(g for g, *_ in gaps):.1g})." if not off else "not reproduced by " + "; ".join(
                     f"`{name}` on {ds}, {SHORT[th]}" for name, ds, th in off)
                 + ", so those columns mix rerun differences into the effect of the assumption.") + "\n")
    notes = [f"`{name}` ({why})" for name, why in sw.get("excluded", {}).items()]
    notes += [f"`{name}` on {ds} ({why})" for name, v in variants.items() for ds, why in v["incomplete"].items()]
    if notes:
        w("Not compared: " + "; ".join(notes) + ". A variant counts when its outcomes come from this run's code and "
          "from one configuration that differs from this run's in exactly one review assumption (besides its name, the "
          "process layer and the confirmation seeds), and on a dataset when it has every screening seed of this run "
          "there, on the same test rows; of two folders with the same setting, the first by name.\n")


def _review_sweep_note(a, w):
    """Under the fixed-review-assumptions limitation: where the sweep varies them."""
    k = len((a.get("sweep") or {}).get("variants") or {})
    if k:
        who = "one variant changes" if k == 1 else f"{k} variants each change"
        w(f"  - Except in *Sensitivity to the review assumptions*, where {who} one of them, for the deferral defenses "
          "alone on the screening seeds.")


def _redteam_xref() -> dict | None:
    """redteam_xref of the red-team study's summary, with the file it was read from; None when the file is absent, is
    not such a summary, or holds none of the three blocks."""
    from fraud_detection import config

    try:
        x = redteam_xref(json.loads((config.ROOT / REDTEAM_SUMMARY).read_text()))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return {**x, "source": REDTEAM_SUMMARY.as_posix()} if x["flood"] or x["catch"] or x["online"] else None


def _redteam(a: dict) -> tuple[dict | None, bool]:
    """(the red-team numbers, whether the analysis holds them): as analyse() stored them (None: no summary then), or,
    for an analysis written before analyse() stored them, read from the summary now."""
    return (a["redteam_study"], True) if "redteam_study" in a else (_redteam_xref(), False)


def _rt_range(xs: list[float], fmt) -> str:
    lo, hi = fmt(min(xs)), fmt(max(xs))
    return lo if lo == hi else f"{lo} to {hi}"


def _rt_words():
    """(system label, plan in words) as docs/red_team_report.md writes them; plain fallbacks without that module."""
    try:
        from fraud_detection.redteam.report import SYS_LABEL as labels
        from fraud_detection.redteam.report import describe_plan as describe
    except ImportError:
        labels, describe = {}, None

    def label(s) -> str:
        return labels.get(s, str(s).replace("_", " "))

    def plan(key: str) -> str:
        try:
            return f"`{key}` ({describe(key)})" if describe else f"`{key}`"
        except (ValueError, KeyError, IndexError):  # a key that does not parse is printed as it is
            return f"`{key}`"

    return label, plan


def _redteam_md(a, w):
    """The red-team study's results on attacks this run does not make: flooding the review queue, the analysts' catch
    rate, and an attacker who adapts over a month. From its summary.json (`_redteam`); nothing is written without it."""
    x, stored = _redteam(a)
    if not x:
        return
    name, plan = _rt_words()

    def seeds(k: int) -> str:
        return f"{k} seed{'' if k == 1 else 's'}"

    def who(t: dict, keys: tuple) -> str:
        parts = ([f"{t['tier']} tier"] if t.get("tier") else []) + [f"{k}: {t[k]}" for k in keys if t.get(k)]
        return "The attacker" + (f" ({'; '.join(parts)})" if parts else "")

    n = len(system.FACTORS)
    n_txt = "one two three four five six seven eight nine ten eleven twelve".split()[n - 1] if 0 < n <= 12 else str(n)
    worlds = [wd for wd in dict.fromkeys(r["world"] for b in ("flood", "catch", "online") for r in (x[b] or {})
                                         .get("rows", [])) if wd in REDTEAM_WORLDS]
    src = f"`{x.get('source') or REDTEAM_SUMMARY.as_posix()}`" + (f" (red-team run `{x['run']}`)" if x["run"] else "")
    how = (f"come from {src}, copied into this run's analysis.json (under `redteam_study`) when the run was analysed"
           if stored else f"are read from {src} when this report is written and are not in this run's analysis.json")
    fw = {r["world"] for r in (x["flood"] or {}).get("rows", [])}
    only = (" (its flooding table covers the recorded world only; the other rows here are computed from the same "
            "summary)" if fw - {"recorded"} else "")
    w(f"## {REDTEAM_TITLE}\n")
    w(f"The red-team numbers in this section {how}; they are not outcomes of this run, and "
      f"[docs/red_team_report.md](red_team_report.md) has the detail under the same headings{only}. These are the "
      f"red-team study's own decision systems (named as in that report) on its simulated data ({x['data_source']}), "
      f"not the {n_txt} decision-time defenses compared here, so they say nothing directly about how any defense "
      "above would fare against these attacks."
      + (" Worlds: " + "; ".join(f"*{wd}*, {REDTEAM_WORLDS[wd]}" for wd in worlds) + "." if worlds else "") + "\n")
    if f := x["flood"]:
        t = x["flood_threat"]
        w(f"**Flooding the review queue** (means over {seeds(f['seeds'])}). " + who(t, ("knowledge",))
          + " sends decoy transactions that land in review" + (f": {t['realism']}" if t.get("realism") else "") + ". "
          + (f"Review capacity is each system's normal review load plus {_rt_range(f['headroom'], '{:.0%}'.format)}; "
             "past" if f["headroom"] else "Past") + " capacity, analysts check a random share of the queue and release "
          "the rest, and the attacker's white-box plans re-optimise against the lower catch rate. Each cell: effective "
          "catch rate / share of the victims' money stolen, by decoys reviewed a day:\n")
        w("| World | System | " + " | ".join(f"{d:g} a day" for d in f["levels"]) + " |")
        w("|---|---|" + "---|" * len(f["levels"]))
        for r in f["rows"]:
            w(f"| {r['world']} | {name(r['system'])} | "
              + " | ".join(f"{_f(c, 2)} / {_pct(m)}" for c, m in zip(r["catch"], r["stolen"], strict=True)) + " |")
        w("")
        if len(f["levels"]) > 1:
            t, money = f["top"], "{:,.0f}".format
            w(f"At {f['levels'][-1]:g} decoys reviewed a day the attacker sends "
              f"{_rt_range(t['decoys_sent_per_day'], money)} decoys a day, at a cost of "
              f"{_rt_range(t['decoy_cost_per_day'], money)} a day, and steals "
              f"{_rt_range(t['extra_theft_per_day'], money)} a day more than with "
              f"{'none' if f['levels'][0] == 0 else format(f['levels'][0], 'g')} (range over the rows above).\n")
    if c := x["catch"]:
        own = (_cfg(a).get("review") or {}).get("fraud_catch")
        notes = ([f"the red-team study assumes {x['catch_rate']:.2f} everywhere else"] if x["catch_rate"] is not None
                 else []) + ([f"analysts in this run stop {own:.0%} of deferred frauds"] if own is not None else [])
        w(f"**How much depends on the analyst** (means over {seeds(c['seeds'])}). Share of the victims' money the "
          "white-box attacker steals when analysts catch a reviewed fraud with the probability in each column"
          + (f" ({'; '.join(notes)})" if notes else "") + ":\n")
        w("| World | System | " + " | ".join(f"{r:.2f}" for r in c["rates"]) + " |")
        w("|---|---|" + "---|" * len(c["rates"]))
        for r in c["rows"]:
            w(f"| {r['world']} | {name(r['system'])} | " + " | ".join(_pct(v) for v in r["stolen"]) + " |")
        w("")
        if len(c["rates"]) > 1 and c["rise"]:
            w(f"From a catch rate of {c['rates'][-1]:.2f} to {c['rates'][0]:.2f} the share stolen changes by "
              f"{_rt_range([100 * d for d in c['rise']], lambda v: _f(v, 1, signed=True))} points (range over the rows "
              "above).\n")
    if o := x["online"]:
        t = x["online_threat"]
        vic = f"runs of {_rt_range(o['victims'], '{:g}'.format)} victims across a month, " if o["victims"] else ""
        w(f"**An attacker who adapts over time** ({vic}{seeds(o['seeds'])}). " + who(t, ("knowledge", "access"))
          + f" adapts {t.get('adaptivity') or 'over time'}. The systems are not retrained during the month, and in "
          "these runs the defender keeps no mule blocklist. Share of the victims' money stolen:\n")
        w("| World | System | By quarter of the month, first to last (pooled over seeds) | Whole month (mean over "
          "seeds) |")
        w("|---|---|---|---|")
        for r in o["rows"]:
            q = " → ".join(_pct(v) for v in r["quarters"]) if r["quarters"] else "–"
            w(f"| {r['world']} | {name(r['system'])} | {q} | {_pct(r['month'])} |")
        w("")
        qs = [r["quarters"] for r in o["rows"] if r["quarters"] and len(r["quarters"]) > 1]
        one = len(o["plans"]) == 1
        w((f"The last quarter takes a larger share than the first for {sum(q[-1] > q[0] for q in qs)} of the "
           f"{len(qs)} system and world pairs. " if qs else "")
          + f"The plan{'' if one else 's'} the attacker ends the most runs on (each run's most used plan in the second "
          f"half of the month; {o['runs']} runs) {'is' if one else 'are'} "
          + " and ".join(plan(p) for p in o["plans"]) + f", in {_pct(o['plan_share'])} of them"
          + ("" if one else " each") + ".\n")


def _not_tested(a: dict) -> str:
    """The Limitations bullet on what is not tested. Flooding the review queue and an attacker who adapts over time
    leave the list when the red-team section shows them; retraining in several rounds points to the multi-round
    section when the analysis has a `rounds` block with results (one whose `datasets` is empty has none). With
    neither, the bullet is the one written before both existed."""
    x = _redteam(a)[0] or {}
    flood, over_time = bool(x.get("flood")), bool(x.get("online"))
    r = a.get("rounds")
    rounds = bool(r.get("datasets")) if isinstance(r, dict) and "datasets" in r else bool(r)
    if not (flood or over_time or rounds):
        return ("- **Not tested.** Attacks on the review process itself (flooding the queue), collusion across "
                "accounts, attacks that adapt over time to retraining (only the audits experiment has a second "
                "period), and defenses not listed (rules, graph features, velocity limits).")
    items = ([] if flood else ["attacks on the review process itself (flooding the queue)"]) + [
        "collusion across accounts"] + (
        [] if over_time else ["attackers who learn from their own outcomes over time"]) + (
        [] if rounds else ["retraining in several rounds with an attacker who adapts to each retrained model (only the "
                           "audits experiment has a second period)"]) + [
        "defenses not listed (rules, graph features, velocity limits)"]
    text = ", ".join(items[:-1]) + ("," if len(items) > 2 else "") + " and " + items[-1]
    text = "- **Not tested.** " + text[0].upper() + text[1:]
    if rounds:
        text += "; retraining in several rounds: see the multi-round section"
    covered = [t for t, on in (("flooding the review queue", flood), (
        "an attacker who learns from its own outcomes during a month (the systems not retrained)", over_time)) if on]
    if covered:
        both = " and ".join(covered)
        text += (f". {both[0].upper() + both[1:]} {'are' if len(covered) > 1 else 'is'} tested only by the red-team "
                 f"study, on its own systems (see [{REDTEAM_TITLE.split(' (')[0]}]({REDTEAM_ANCHOR}))")
    return text + "."


# ------------------------------------------------------------------------------------------------ ablation report
def write_ablation(a: dict, path: Path):
    L = []
    w = L.append
    w("# Defense ablation report\n")
    w(_provenance(a))
    w("Generated by `fraud-defense report` from run `" + a["run"] + "`. Companion to `docs/defense_comparison.md`.\n")
    w("## Design\n")
    runs, _ = design.factorial()
    w(f"Screening used a 2^(9-2) fraction: {len(runs)} runs of the nine decision-time factors, resolution "
      f"{design.resolution()}. Generators: " + ", ".join(
          f"{f} = {'−' if s < 0 else ''}{''.join(word)}" for f, (s, word) in design.GENERATORS.items())
      + ". Main effects are clear of every interaction up to four factors, and every two-factor interaction is clear "
      "of every other two- and three-factor interaction. Factors: "
      + ", ".join(f"{f} {_lc(TITLE[f])}" for f in system.FACTORS) + ".\n")
    w("An effect is the mean cost per 1,000 transactions with the factor on minus with it off, averaged over the "
      "other factors (negative is better); a mark needs Holm significance within its group (9 main effects, 36 "
      "pairs) and the same sign on every screening seed where it is not zero (~ marks a significant effect the seeds "
      "disagree on). For a pair, *alone* is one factor on with the other off, *both* both on, each against both off. "
      "A label needs a significant interaction that every seed where it is not zero agrees on: *harmful* when both "
      "together cost significantly more than one alone although neither hurts alone (checked first); *redundant* "
      "when each factor helps alone, adding at least one of them to the other gains nothing significant (named: 'X "
      "adds nothing to Y'; the other addition may still gain), and neither addition loses anything significant; "
      "*synergistic* when both together beat each alone.\n")
    _confirm_design_md(a, w)
    for ds, rec in a["datasets"].items():
        s2 = rec["stage2"]
        w(f"## {_dataset_title(ds)}\n")
        if rec["attack_inert"]:
            w("No attack moves more value than the clean fraud on this dataset (the white-box bound of its grid moves "
              "no more than the clean frauds), so its attack columns say nothing about robustness.\n")
        w("### Main effects\n")
        cc = _confirm_head(rec)  # the confirmation-seeds column ('' when they have no stage 2)
        w("| Factor | " + " | ".join(SHORT[t] for t in THREATS) + " |" + cc)
        w("|---|" + "---|" * (len(THREATS) + bool(cc)))
        for f in system.FACTORS:
            cells = [f"{_ci(s2[t]['effects'][f], 2)} {MARK[s2[t]['effects'][f]['verdict']]}" for t in THREATS]
            w(f"| {TITLE[f]} | " + " | ".join(cells) + " |" + _main_confirm(rec, f))
        w("")
        w("### Interactions that matter\n")
        w("| Threat | Pair | Kind | First alone | Second alone | Both | Both minus first | Both minus second | "
          "Interaction |" + cc)
        w("|---|---|---|---|---|---|---|---|---|" + "---|" * bool(cc))
        found = False
        for t in THREATS:
            for k, pr in s2[t]["pairs"].items():
                if not pr["kind"]:
                    continue
                found = True
                w(f"| {SHORT[t]} | {TITLE[k[0]]} × {TITLE[k[1]]} | {pr['kind']}"
                  + (f" ({pr['redundant_detail']})" if pr.get("redundant_detail") else "") + " | "
                  f"{_ci(pr['f_alone'], 2)} | {_ci(pr['g_alone'], 2)} | {_ci(pr['both'], 2)} | "
                  f"{_ci(pr['both_minus_f'], 2)} | {_ci(pr['both_minus_g'], 2)} | {_ci(pr['interaction'], 2)} |"
                  + _pair_confirm(rec, t, k))
        if not found:
            w("| – | none | | | | | | | |" + " |" * bool(cc))
        w("")
        _confirm_only_md(rec, w)
        s3 = rec.get("stage3")
        if s3:
            if s3.get("in_sample"):
                w("Stage 3 on this dataset is in-sample: the confirmation seeds reuse the test rows the selection was "
                  "made on (the dataset is one fixed file), so selected systems are scored optimistically.\n")
            w("### Leave-one-out ablation of the full stack (confirmation seeds)\n")
            w("Full stack minus the stack without the factor: the factor's contribution when everything else is on "
              "(negative: the factor lowers cost; Holm across the rows that change anything: a row marked = is "
              "identical to the full stack and is not a test). ‡ marks a deferral-only source (abstention, ensemble "
              "disagreement, OOD detection) the full stack gives no review share on every confirmation seed: it "
              "defers nothing there, so its row measures how the other sources are re-tuned without it, not the "
              "source itself.\n")
            fs = rec["diagnostics"].get("full_stack_shares") or []
            idle = {f for f in DEFER_ONLY if fs and all((x or {}).get(f, 0.0) <= ZERO for x in fs)}
            w("| Factor | " + " | ".join(SHORT[t] for t in THREATS) + " |")
            w("|---|" + "---|" * len(THREATS))
            for f in system.FACTORS:
                cells = []
                for t in THREATS:
                    ab = s3["threats"][t]["ablation"].get(f)
                    cells.append("–" if not ab else f"{_ci(ab['diff']['cost'], 2)} {MARK[ab['verdict']['cost']]}")
                w(f"| {TITLE[f]}{' ‡' if f in idle else ''} | " + " | ".join(cells) + " |")
            w("")
            _no_examples_note(rec, w)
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
                w(f"| {_role_label(n)} | {s3['targets'][n]} | " + " | ".join(cells) + " |")
            for n in s3["threats"]["none"]["confirmatory"]:
                cells = []
                for t in THREATS:
                    r = s3["threats"][t]["confirmatory"].get(n)
                    cells.append("–" if not r else f"{_ci(r['diff']['cost'], 2)} {MARK[r['verdict']['cost']]}")
                w(f"| {_role_label(n)} | | " + " | ".join(cells) + " |")
            w("")
        u = rec.get("usage", {})
        if u:
            w("### What the attackers did against the baseline\n")
            w("Share of attacked frauds whose chosen plan used each action.\n")
            w("| Threat | Actions |\n|---|---|")
            for t, acts in u.items():
                w(f"| {SHORT[t]} | {_usage_text(acts)} |")
            w("")
        _usage_full_md(rec, w)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n")


# ------------------------------------------------------------------------------------------------ out-of-sample checks
OPPOSITE = {"helps": "hurts", "hurts": "helps"}


def _ran_factorial(seeds) -> bool:
    """Every seed ran every screened run (confirmation seeds run the whole pre-specified design)."""
    runs, _ = design.factorial()
    return bool(seeds) and all(system.code(r) in s.cells for s in seeds for r in runs)


def _usage_selected(confirm, sel: dict, ds: str) -> dict:
    """What the attackers did on confirmation seeds against the combination selected under the realistic attacker:
    the system the unresolved-vulnerabilities table scores (the baseline where screening selected it)."""
    cell = (((sel.get("per_dataset") or {}).get(ds) or {}).get("realistic") or {}).get("best_run")
    if cell is None or not all(cell in s.cells for s in confirm):
        return {}
    return {"cell": cell, "threats": {th: threat_usage(confirm, th, cell) for th in ("realistic", "adaptive")}}


def _in_sample(rec: dict) -> bool:
    """The dataset's confirmation seeds score the rows its screening seeds scored (one fixed file)."""
    return bool((rec.get("stage3") or {}).get("in_sample"))


def _same_label(pr: dict, pc: dict | None) -> bool:
    """A screening label replicates when the confirmation seeds give the pair the same kind and interaction sign."""
    return bool(pr["kind"] and pc and pc["kind"] == pr["kind"]
                and np.sign(pc["interaction"]["point"]) == np.sign(pr["interaction"]["point"]))


def _reversed_label(pr: dict, pc: dict | None) -> bool:
    """The confirmation seeds give the pair a label (so a significant interaction) of the opposite sign."""
    if not (pr["kind"] and pc and pc["kind"]):
        return False
    sp, sc = np.sign(pr["interaction"]["point"]), np.sign(pc["interaction"]["point"])
    return bool(sp != 0 and sc == -sp)


def _replication(dsets: dict) -> dict:
    """Stage 2 on the confirmation seeds against stage 2 on the screening seeds, over what the pairs list counts
    (main threats; attack threats skip attack-inert datasets): every screening label and whether it replicates, the
    labels found on the confirmation seeds only, every significant screening main effect and whether its verdict
    replicates, and the main effects significant on the confirmation seeds only. A label reverses when the
    confirmation seeds label the pair with the opposite interaction sign, a verdict when they give the opposite one.
    Entries of in-sample datasets are kept, tagged, and left out of the counts."""
    if not any(rec.get("stage2_confirm") for rec in dsets.values()):
        return {}
    labels, only, mains, mains_only = [], [], [], []
    for ds, rec in dsets.items():
        s2, s2c, ins = rec.get("stage2") or {}, rec.get("stage2_confirm") or {}, _in_sample(rec)
        for th in MAIN:
            if th not in s2 or th not in s2c or not _counted(rec, th):
                continue
            for k, pr in s2[th]["pairs"].items():
                pc = s2c[th]["pairs"].get(k)
                if pr["kind"]:
                    sign = bool(pc) and bool(np.sign(pc["interaction"]["point"]) == np.sign(pr["interaction"]["point"]))
                    labels.append({"dataset": ds, "threat": th, "pair": k, "kind": pr["kind"],
                                   "confirm_kind": (pc or {}).get("kind", ""), "replicated": _same_label(pr, pc),
                                   "reversed": _reversed_label(pr, pc), "same_sign": sign, "in_sample": ins,
                                   "confirm_interaction": {x: pc["interaction"][x] for x in ("point", "ci95")}
                                   if pc else None})
                elif pc and pc["kind"]:
                    only.append({"dataset": ds, "threat": th, "pair": k, "kind": pc["kind"], "in_sample": ins})
            for f, e in s2[th]["effects"].items():
                v = (s2c[th]["effects"].get(f) or {}).get("verdict")
                if len(f) == 1 and e["verdict"] in OPPOSITE:
                    mains.append({"dataset": ds, "threat": th, "factor": f, "verdict": e["verdict"],
                                  "confirm_verdict": v, "replicated": v == e["verdict"],
                                  "reversed": v == OPPOSITE[e["verdict"]], "in_sample": ins})
                elif len(f) == 1 and v in OPPOSITE:
                    mains_only.append({"dataset": ds, "threat": th, "factor": f, "verdict": v, "in_sample": ins})

    def count(xs, key="replicated"):
        xs = [x for x in xs if not x["in_sample"]]
        return [sum(bool(x[key]) for x in xs), len(xs)]

    return {"labels": labels, "confirm_only": only, "main_effects": mains, "main_confirm_only": mains_only,
            "in_sample": sorted(ds for ds, rec in dsets.items() if rec.get("stage2_confirm") and _in_sample(rec)),
            "counts": {"labels": count(labels), "same_sign": count(labels, "same_sign"),
                       "reversed": count(labels, "reversed"), "main_reversed": count(mains, "reversed"),
                       "confirm_only": sum(not x["in_sample"] for x in only), "main_effects": count(mains),
                       "main_confirm_only": sum(not x["in_sample"] for x in mains_only),
                       "by_kind": {kd: count([x for x in labels if x["kind"] == kd])
                                   for kd in sorted({x["kind"] for x in labels})}}}


def _replication_brief(a: dict) -> str:
    """The In-brief sentence on replication ('' without stage 2 on the confirmation seeds)."""
    r = a["conclusions"].get("replication") or {}
    if not r:
        return ""
    c = r["counts"]
    (k, n), (km, nm), m = c["labels"], c["main_effects"], c["confirm_only"]
    rv, rm, mo = c["reversed"][0], c["main_reversed"][0], c.get("main_confirm_only", 0)
    parts = ([f"{k} of the {n} labels behind these (one per pair, dataset and threat) replicate and {rv} reverse, "
              f"and {m} labels appear there that screening did not find"] if n else
             [f"{m} labels appear that screening did not find"] if m else [])
    parts += ([f"{km} of the {nm} significant screening main effects replicate and {rm} reverse, and {mo} are "
               "significant there only"] if nm else [f"{mo} main effects are significant there only"] if mo else [])
    if not parts:
        return ""
    return (f" On the confirmation seeds, which ran the same {len(design.factorial()[0])} runs on new data, "
            + "; ".join(parts) + (f" (in-sample, not counted: {', '.join(r['in_sample'])})" if r["in_sample"] else "")
            + ".")


def _replication_md(a: dict, w) -> None:
    """Under the pairs table: how many stage-2 findings the confirmation seeds replicate, by the rule stated."""
    r = a["conclusions"].get("replication") or {}
    if not r:
        return
    c = r["counts"]
    (k, n), (s, _), (km, nm) = c["labels"], c["same_sign"], c["main_effects"]
    kinds = "; ".join(f"{kd} {x[0]} of {x[1]}" for kd, x in c["by_kind"].items() if x[1])
    labels = (f"{k} of {n} labels replicate" + (f" ({kinds})" if kinds else "") + f" and {c['reversed'][0]} reverse "
              f"(a label of the opposite interaction sign there); {s} of {n} keep the sign of their interaction there, "
              "significant or not (noise alone would keep it half the time)" if n else
              "no screening label to replicate")
    mains = (f"{km} of {nm} significant main effects replicate and {c['main_reversed'][0]} reverse (the opposite "
             "mark)" if nm else "no significant main effect to replicate") + (
        f"; {c.get('main_confirm_only', 0)} main effects are significant on the confirmation seeds only")
    w(f"**Replication on the confirmation seeds** (seeds: {_count_text(_seed_counts(a, 'confirm'))[1]} "
      f"confirmation, {_count_text(_seed_counts(a, 'screen'))[1]} screening; they ran the same "
      f"{len(design.factorial()[0])} runs, so stage 2 is "
      "estimated again there by the same rules: a label replicates when the same pair under the same threat gets the "
      "same kind, and so the same interaction sign; a significant main effect when its verdict is the same; counted "
      "like the pairs table" + (f", leaving out the in-sample {', '.join(r['in_sample'])} (confirmation seeds that "
                                "reuse the screening rows)" if r["in_sample"] else "")
      + f"): {labels}; {c['confirm_only']} labels appear on the confirmation seeds only; {mains}. A finding that "
      "neither replicates nor reverses is unconfirmed, not refuted; a reversal is a change between sets of seeds that "
      "the intervals, which condition on the seeds run, do not cover."
      + (" In the table, *Confirmation seeds* counts the cells of *Where* whose label replicates (naming them when "
         "only some do) and those that reverse" + (", in-sample cells apart" if any(x["in_sample"] for x in r["labels"])
                                                    else "") + "." if a["conclusions"].get("pairs") else "") + "\n")


def _pair_replicated(rep: dict, pair: str, where: dict) -> str:
    """The pairs table's confirmation cell: of the dataset and threat cells where the pair has this label, how many
    the confirmation seeds replicate (and which, when only some do) and how many they reverse; in-sample apart."""
    if not rep:
        return ""
    idx = {(x["dataset"], x["threat"], x["pair"]): x for x in rep["labels"]}
    n, r, hits, ins = 0, 0, {}, []
    for ds, ths in where.items():
        xs = [idx[(ds, t, pair)] for t in ths if (ds, t, pair) in idx]
        if xs and xs[0]["in_sample"]:
            ins.append(f"{ds} {sum(x['replicated'] for x in xs)} of {len(xs)}")
            continue
        n += len(xs)
        r += sum(x["reversed"] for x in xs)
        if any(x["replicated"] for x in xs):
            hits[ds] = [SHORT[x["threat"]] for x in xs if x["replicated"]]
    k = sum(len(v) for v in hits.values())
    text = "–" if not n else (f"{k} of {n}" + (": " + "; ".join(f"{ds}: {', '.join(v)}" for ds, v in hits.items())
                                                if 0 < k < n else "") + (f" ({r} reversed)" if r else ""))
    return f" {text}" + (f" (in-sample: {'; '.join(ins)})" if ins else "") + " |"


def _inside_note(a: dict) -> str:
    """Intro clause for the confirmation estimates in the raises-cost-inside-combinations list."""
    if not any(rec.get("stage2_confirm") for rec in a["datasets"].values()):
        return ""
    return ("; a main effect is followed by its estimate and mark on the confirmation seeds, which ran the same runs "
            "(in-sample where they reuse the screening rows)")


def _inside_confirm(a: dict, f: str, x: dict) -> str:
    """A screening main effect's estimate on the confirmation seeds, for the raises-cost-inside-combinations list."""
    rec = a["datasets"].get(x["dataset"]) or {}
    e = (((rec.get("stage2_confirm") or {}).get(x["threat"]) or {}).get("effects") or {}).get(f)
    if x["where"] != "main effect" or not e:
        return ""
    return f", on the confirmation seeds {_ci(e, 2)} {MARK[e['verdict']]}" + (" (in-sample)" if _in_sample(rec) else "")


def _confirm_design_md(a: dict, w) -> None:
    """How the stage-2 tables' confirmation column is read (nothing without stage 2 on the confirmation seeds)."""
    if not any(rec.get("stage2_confirm") for rec in a["datasets"].values()):
        return
    w(f"*Confirmation seeds* (last column of the main-effect and interaction tables): the confirmation seeds "
      f"({_count_text(_seed_counts(a, 'confirm'))[1]}, against {_count_text(_seed_counts(a, 'screen'))[1]} for "
      "screening) ran the same runs, so every effect "
      "is estimated again there by the same rules (Holm within each group, every confirmation seed where it is not "
      "zero agreeing). For a factor: its marks there, in the order of the threat columns, and how many of its "
      "screening ✓ and ✗ marks replicate (the same mark) or reverse (the opposite mark). For a labelled pair: its "
      "kind and interaction there, *replicated* when the kind, and so the sign of the interaction, is the same, "
      "*reversed* when it is labelled there with the opposite interaction sign. A mark or label that neither "
      "replicates nor reverses is unconfirmed, not refuted. Where the confirmation seeds reuse the screening rows (one "
      "fixed file) the column is tagged *in-sample*: it re-scores the same rows, so agreement there is no independent "
      "check.\n")


def _confirm_head(rec: dict) -> str:
    """Header cell of the stage-2 tables' confirmation column ('' without stage 2 on the confirmation seeds)."""
    if not rec.get("stage2_confirm"):
        return ""
    return " Confirmation seeds" + (" (in-sample)" if _in_sample(rec) else "") + " |"


def _main_confirm(rec: dict, f: str) -> str:
    """A factor's marks on the confirmation seeds in threat-column order, and how many screening ✓/✗ replicate (and
    how many reverse to the opposite mark)."""
    s2c = rec.get("stage2_confirm")
    if not s2c:
        return ""
    v = [(rec["stage2"][t]["effects"][f]["verdict"], s2c[t]["effects"][f]["verdict"]) for t in THREATS]
    n = sum(s in OPPOSITE for s, _ in v)
    k = sum(s in OPPOSITE and s == c for s, c in v)
    r = sum(s in OPPOSITE and OPPOSITE[s] == c for s, c in v)
    count = f" ({k} of {n} replicated" + (f", {r} reversed" if r else "") + ")" if n else ""
    return " " + " ".join(MARK[c] for _, c in v) + count + " |"


def _pair_confirm(rec: dict, t: str, k: str) -> str:
    """A labelled pair's kind and interaction on the confirmation seeds, and whether the label replicates, reverses
    or neither."""
    s2c = rec.get("stage2_confirm")
    if not s2c:
        return ""
    pc = ((s2c.get(t) or {}).get("pairs") or {}).get(k)
    if not pc:
        return " – |"
    pr = rec["stage2"][t]["pairs"][k]
    rep = "replicated" if _same_label(pr, pc) else "reversed" if _reversed_label(pr, pc) else "not replicated"
    return f" {rep}: {pc['kind'] or 'no label'}, interaction {_ci(pc['interaction'], 2)} |"


def _confirm_only_md(rec: dict, w) -> None:
    """Pairs labelled on the confirmation seeds but not, under the same threat, on the screening seeds."""
    s2c = rec.get("stage2_confirm")
    if not s2c:
        return
    by: dict = {}
    for t in THREATS:
        for k, pc in ((s2c.get(t) or {}).get("pairs") or {}).items():
            if pc["kind"] and not rec["stage2"][t]["pairs"][k]["kind"]:
                by.setdefault((k, pc["kind"]), []).append(SHORT[t])
    w("Labelled on the confirmation seeds only" + (" (in-sample)" if _in_sample(rec) else "") + ": " + ("; ".join(
        f"{TITLE[k[0]]} × {TITLE[k[1]]}, {kind} ({', '.join(ts)})" for (k, kind), ts in by.items()) or "none") + ".\n")


def _no_examples_note(rec: dict, w) -> None:
    """Why adversarial training's leave-one-out row can equal the full stack: with robust features on, the red team
    finds no evasion on any seed, so adversarial training adds no examples and refits the same model."""
    n = (((rec.get("diagnostics") or {}).get("models") or {}).get("A1R1") or {}).get("n_adversarial")
    rows = {t: (((rec.get("stage3") or {}).get("threats") or {}).get(t, {}).get("ablation") or {}).get("A")
            for t in THREATS}
    same = [t for t, r in rows.items() if r and r.get("identical")]
    if n is None or n > 0 or "none" not in same:
        return
    every = len(same) == len(THREATS)
    w(f"{TITLE['A']}'s row is identical to the full stack (=) under "
      + ("every threat" if every else ", ".join(SHORT[t] for t in same))
      + ": with robust features on, the red team finds no evasion on any seed (no realistic plan within its budget "
      "beats the unmodified fraud against the model), so adversarial training adds no examples (0 on every seed), "
      "refits the same model on the same rows, and the full stack decides exactly as the stack without it"
      + ("" if every else "; under the other threats only the attacker's choices differ") + ".\n")


def _usage_text(acts: dict) -> str:
    """A threat_usage record as table text: the eight most used actions, or the clean fraud when none is used."""
    return (", ".join(f"{k} {v:.0%}" for k, v in list(acts.items())[:8])
            or "no lever: every chosen plan is the clean fraud")


def _usage_full_md(rec: dict, w) -> None:
    """What the attackers did on confirmation seeds against the full stack, and against the combination selected
    under the realistic attacker: the levers that stay open."""
    u, s = rec.get("usage_full") or {}, rec.get("usage_selected") or {}
    if not u:
        return
    sel = s.get("threats", {}) if s.get("cell") != FULL else {}  # the selected system's rows, unless it is the stack
    note = " (the combination selected under the realistic attacker is the full stack itself)" if s else ""
    if sel:
        what = ("the baseline (screening selected it under the realistic attacker)" if s["cell"] == "-" else
                f"{_cell_label(s['cell'])}, the combination selected under the realistic attacker")
        note = (f" and, in the rows marked *against*, against {what}, which the unresolved-vulnerabilities table of "
                "`docs/defense_comparison.md` scores")
    w("### What the attackers did against the full stack (confirmation seeds)\n")
    w("Share of attacked frauds whose chosen plan used each action against the full stack (every decision-time "
      f"defense on){note}: the levers that stay open.\n")
    w("| Threat | Actions |\n|---|---|")
    for t in [t for t in THREATS if t in u]:
        w(f"| {SHORT[t]} | {_usage_text(u[t])} |")
    for t in [t for t in THREATS if t in sel]:
        w(f"| {SHORT[t]}, against {_cell_label(s['cell'])} | {_usage_text(sel[t])} |")
    w("")


def _open_levers_md(a: dict, w) -> None:
    """Under the unresolved-vulnerabilities table: the actions the realistic attacker still uses against the system
    in it, and where the full tables are."""
    if not any(rec.get("usage_full") for rec in a["datasets"].values()):
        return
    parts = []
    for ds, rec in a["datasets"].items():
        acts = ((rec.get("usage_selected") or {}).get("threats") or {}).get("realistic")
        if not rec["attack_inert"] and acts is not None:
            parts.append(f"{ds}{' (in-sample)' if _in_sample(rec) else ''} "
                         + (", ".join(f"{k} {v:.0%}" for k, v in list(acts.items())[:3])
                            or "none (every chosen plan is the clean fraud, so the value moved is what the unmodified "
                               "frauds move)"))
    ref = "`docs/defense_ablation_report.md`, *What the attackers did against the full stack*"
    if parts:
        w("*Levers that stay open* (confirmation seeds: the actions in the realistic adaptive attacker's chosen plans "
          "against the system in this table, as shares of attacked frauds, the three most used): " + "; ".join(parts)
          + f". Every action of both adaptive attackers, against this system and against the full stack: {ref}.\n")
    else:
        w(f"The actions of both adaptive attackers' chosen plans against the full stack, per dataset: {ref}.\n")


# ------------------------------------------------------------------------------------------------ redundancy
# the model a deferral-only source runs: its latency key, its name in a sentence, plural (abstention runs none)
IDLE_MODEL = {"E": ("ensemble", "the ensemble members", True), "O": ("ood", "the isolation forest", False)}


def _target_shares(confirm, targets: dict) -> dict:
    """Each stage-3 target's deferral split (share of traffic per deferral source, as fitted) on every confirmation
    seed; None for a seed that did not record the system."""
    return {n: [(((s.meta.get("policies") or {}).get(c) or {}).get("def") or {}).get("shares") for s in confirm]
            for n, c in targets.items()}


def _target_idle(rec: dict, name: str | None) -> list[str]:
    """The deferral-only sources of a stage-3 target that get no review share on any confirmation seed, so defer
    nothing there (conformal prediction is never one: its sets override the block rule even with no share)."""
    s3 = rec.get("stage3") or {}
    cell, shares = (s3.get("targets") or {}).get(name), (s3.get("shares") or {}).get(name)
    if not cell or not shares or any(sh is None for sh in shares):
        return []
    return [f for f in DEFER_ONLY if f in system.parse(cell) and all(sh.get(f, 0.0) <= ZERO for sh in shares)]


def _mark_idle(dsets: dict, combos: dict, price: dict) -> None:
    """On each confirmed system (best combinations, price sheet): its deferral-only sources that defer nothing, the
    median time each one's model adds to one transaction, and the system's own time (as in the system metrics)."""
    for ds, rec in dsets.items():
        la = (rec.get("diagnostics") or {}).get("latency") or {}
        rows = [(r, f"best screened run ({th})") for th, r in (combos.get(ds) or {}).items()]
        for r, name in rows + [(r, r.get("name")) for r in price.get(ds) or []]:
            r["idle"] = _target_idle(rec, name)
            r["idle_ms"] = {f: (la.get("A0R0") or {}).get(IDLE_MODEL[f][0], {}).get("single_ms_p50")
                            for f in r["idle"] if f in IDLE_MODEL}
            r["system_ms"] = _system_latency(r["cell"], la) if r["idle_ms"] else None


def _recency_redundancy(dsets: dict, tradeoff: list) -> dict:
    """Calibration against the recency control (the baseline's threshold tuned on the calibration partition, with no
    calibration map): redundant with it when calibration minus the recency control is ✓ or ✗ on cost in no cell of
    any dataset, threat or shift (attack threats skip attack-inert datasets; the white-box bound is not counted).
    Stored with it: the largest difference, the widest interval bound (per 1,000, and relative to the recency control's
    cost), the cells where the seeds disagree, and the cells where calibration and the recency control, each against
    the baseline, get different verdicts. Also puts the recency control's own result, on the same comparison against
    the baseline, next to each of calibration's unacceptable trade-offs."""
    recency = next((k for k, v in CONTROLS.items() if v == ("c", "-")), None)
    beyond = next((k for k, v in CONTROLS.items() if v == ("C", "c")), None)
    cells = []
    for ds, rec in dsets.items():
        s1 = rec["stage1"]
        blocks = [(th, s1["threats"].get(th)) for th in MAIN if _counted(rec, th)]
        for where, blk in blocks + [(sc, (s1.get("scenarios") or {}).get(sc)) for sc in SCENARIOS]:
            rows = (blk or {}).get("rows") or {}
            b, cal, rc = rows.get(beyond), rows.get("C"), rows.get(recency)
            if b:
                cells.append({"dataset": ds, "where": where, "diff": b["diff"]["cost"], "verdict": b["verdict"]["cost"],
                              "rel_ci": (b.get("cost_rel") or {}).get("ci95"),
                              "vs_base": [cal["verdict"]["cost"], rc["verdict"]["cost"]] if cal and rc else None})
    counts = {v: sum(x["verdict"] == v for x in cells) for v in MARK}
    top = max(cells, key=lambda x: abs(x["diff"]["point"]), default=None)
    rel = [abs(e) for x in cells for e in x["rel_ci"] or []]
    both = [x for x in cells if x["vs_base"]]
    for t in tradeoff:
        if t["defense"] != "C" or t.get("process") or recency is None:
            continue
        for key, th, metric, dss in (("realistic", "realistic", "cost", t.get("realistic_hurts_on") or []),
                                     ("clean", "none", "cost", t.get("clean_hurts_no_gain_on") or []),
                                     ("false_blocks", "none", "legit_blocked", t.get("more_false_blocks_on") or [])):
            for ds in dss:
                r = dsets[ds]["stage1"]["threats"][th]["rows"].get(recency)
                if r:
                    d, ref, sd = r["diff"][metric], r["ref_abs"][metric], (r.get("seed_diff") or {}).get(metric) or []
                    t.setdefault("recency_control", {}).setdefault(key, {})[ds] = {
                        **d, "relative": d["point"] / ref if ref else None, "verdict": r["verdict"][metric],
                        "active": [len(_active(sd)), len(sd)]}
    models = {ds: ((rec.get("diagnostics") or {}).get("models") or {}).get("A0R0") or {} for ds, rec in dsets.items()}
    return {"defense": "C", "control": "c", "cells": len(cells), "verdicts": counts,
            "redundant": bool(cells) and counts["helps"] == 0 and counts["hurts"] == 0,
            "largest": {k: top[k] for k in ("dataset", "where", "diff", "verdict")} if top else None,
            "bound": max((abs(e) for x in cells for e in x["diff"]["ci95"]), default=None),
            "bound_rel": max(rel) if rel and len(rel) == 2 * len(cells) else None,
            "seeds_disagree": [[x["dataset"], x["where"]] for x in cells
                               if x["verdict"] == "inconsistent across seeds"],
            "same_verdict_against_baseline": [sum(x["vs_base"][0] == x["vs_base"][1] for x in both), len(both)],
            "different_against_baseline": [[x["dataset"], x["where"], *x["vs_base"]] for x in both
                                           if x["vs_base"][0] != x["vs_base"][1]],
            "brier": {ds: [m.get("brier_raw"), m.get("brier_cal")] for ds, m in models.items()
                      if m.get("brier_raw") is not None and m.get("brier_cal") is not None}}


def _and_join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _threat_or_shift(key: str) -> str:
    """A threat or shift key as a name inside a sentence."""
    return SHORT.get(key) or SCENARIO_TITLE.get(key, key).lower()


def _idle_cell(r: dict) -> str:
    """After a confirmed system's name in a table: its deferral-only sources that defer nothing, with the time each
    one's model adds to one transaction (' (‡ OOD detection: 8.14 ms)')."""
    ms = r.get("idle_ms") or {}
    parts = [_lc(TITLE[f]) + (f": {_f(ms[f], 2)} ms" if ms.get(f) is not None else "") for f in r.get("idle") or []]
    return f" (‡ {', '.join(parts)})" if parts else ""


def _idle_legend(w, rows: list[dict]) -> None:
    """The ‡ legend under a table of confirmed systems, when a row is marked."""
    if any(r.get("idle") for r in rows):
        w("‡ A deferral-only source (abstention, ensemble disagreement, OOD detection) that gets no review share in "
          "that system on any confirmation seed, so it defers nothing there; after the colon, the median time its own "
          "model adds to one transaction (abstention runs none). Without conformal prediction in the system, dropping "
          "it changes no decision (the deferral split never gave it a share and nothing else uses it); with conformal "
          "prediction it still enters the first choice of the conformal levels, made with the budget split evenly "
          "over the sources, so dropping it can change the decisions. Conformal prediction is never marked: its sets "
          "override the block rule even with no review share.\n")


def _idle_notes(r: dict) -> list[str]:
    """What to deploy: the system's deferral-only sources that defer nothing, and the time their models take."""
    idle = r.get("idle") or []
    if not idle:
        return []
    timed = [f for f in idle if (r.get("idle_ms") or {}).get(f) is not None]
    names = _and_join([f"{_lc(TITLE[f])} ‡" for f in idle])
    if not timed:
        return [names]
    of = f" of the system's {_f(r['system_ms'], 2)}" if r.get("system_ms") else ""
    plural = len(timed) > 1 or IDLE_MODEL[timed[0]][2]
    return [f"{names}: {_and_join([IDLE_MODEL[f][1] for f in timed])} take{'' if plural else 's'} "
            f"{_and_join([_f(r['idle_ms'][f], 2) for f in timed])}{of} ms per transaction"]


def _idle_legend_brief(C: dict) -> str:
    """The ‡ legend at the end of the in-brief 'What to deploy' bullet, when a recommended system is marked."""
    if not any(r.get("idle") and r.get("recommendation") for rows in (C.get("price") or {}).values() for r in rows):
        return ""
    return (" ‡: a deferral-only source that gets no review share in that system on any confirmation seed, so it "
            "defers nothing there (without conformal prediction in the system, dropping it changes no decision); the "
            "time given is what its own model still takes.")


def _redundant_brief(C: dict) -> str:
    """Sentences for the in-brief 'Redundant and harmful' bullet: the deferral-only sources the full stack gives no
    review share, the selected systems that hold one, and calibration against the recency control."""
    out = ""
    fs = C.get("full_stack") or {}
    groups: dict = {}
    for f in DEFER_ONLY:
        dss = tuple(ds for ds, v in fs.items() if f in (v.get("idle") or []))
        if dss:
            groups.setdefault(dss, []).append(_lc(TITLE[f]))
    sel = {(ds, r["cell"]): bool(r.get("idle")) for ds, rows in (C.get("price") or {}).items() for r in rows
           if r.get("selected_under") and r["cell"] != "-"}
    n = sum(sel.values())
    held = f"{n} of the {len(sel)} systems screening selected" if len(sel) > 1 else "the one system screening selected"
    hold = "holds" if n == 1 else "hold"
    if groups:
        one = sum(len(names) for names in groups.values()) == 1
        out += (" The full stack defers nothing " + ", and nothing ".join(
            f"through {_and_join(names)} on {'any dataset' if len(dss) == len(fs) else _and_join(list(dss))}"
            for dss, names in groups.items()) + f": no confirmation seed gives {'it' if one else 'them'} a review share"
                + (f"; {held} {hold} such a source too (‡ under What to deploy)." if any(sel.values()) else "."))
    elif any(sel.values()):
        out += (f" {held[:1].upper() + held[1:]} {hold} a deferral-only source that no confirmation seed gives a "
                "review share (‡ under What to deploy).")
    rr = C.get("redundant_with_control") or {}
    if rr.get("cells"):
        v, top = rr["verdicts"], rr["largest"]
        out += (" Calibration is " + ("" if rr["redundant"] else "not ") + "redundant with the recency control: "
                "calibration minus re-tuning the threshold on its calibration partition is "
                + (f"✓ or ✗ in none of the {rr['cells']}" if rr["redundant"] else
                   f"✓ in {v['helps']} and ✗ in {v['hurts']} of the {rr['cells']}")
                + f" dataset and threat-or-shift cells (largest difference {_f(top['diff']['point'], 2, True)} per "
                f"1,000, {top['dataset']}, {_threat_or_shift(top['where'])}; every 95% interval within "
                f"±{_f(rr['bound'], 2)} per 1,000).")
    return out


def _recency_brief(C: dict) -> str:
    """Sentence for the in-brief 'What fails' bullet: per dataset, on how many of the comparisons behind
    calibration's unacceptable trade-offs the recency control against the baseline is ✗ as well."""
    t = next((t for t in C.get("unacceptable_tradeoffs") or [] if t["defense"] == "C" and t.get("recency_control")),
             None)
    if not t:
        return ""
    per: dict = {}
    for byds in t["recency_control"].values():
        for ds, e in byds.items():
            per.setdefault(ds, []).append(e["verdict"] == "hurts")
    every = [ds for ds, v in per.items() if all(v)]
    parts = ([f"every one on {_and_join(every)}"] if every else []) + [
        f"{sum(v)} of {len(v)} on {ds}" for ds, v in per.items() if not all(v)]
    return (" Against the baseline, the recency control (the threshold re-tuned on the calibration partition, without "
            "calibrating) is ✗ as well on the comparisons that make calibration an unacceptable trade-off: "
            + "; ".join(parts) + ".")


def _recency_note(t: dict, key: str, ds: str) -> str:
    """Next to one of calibration's unacceptable trade-offs: the recency control against the baseline on the same
    comparison (same threat and metric), with its verdict mark."""
    e = ((t.get("recency_control") or {}).get(key) or {}).get(ds)
    if not e:
        return ""
    rel = f", {_f(100 * e['relative'], 1)}%" if e.get("relative") is not None else ""
    k, n = e.get("active") or (None, None)
    act = f", {k} of {n} seeds active" if k is not None and k < n else ""
    return (f"; the recency control against the baseline: {_ci(e, 2)} per 1,000{rel}{act} "
            f"{MARK.get(e['verdict'], '')}").rstrip()


def _redundancy_md(a: dict, w) -> None:
    """Conclusions: calibration against the recency control, with the rule."""
    rr = a["conclusions"].get("redundant_with_control") or {}
    if not rr.get("cells"):
        return
    v, top = rr["verdicts"], rr["largest"]
    same, both = rr["same_verdict_against_baseline"]
    brier = "; ".join(f"{ds} {x:#.2g} → {y:#.2g}" for ds, (x, y) in rr["brier"].items())
    by: dict = {}
    for ds, where in rr.get("seeds_disagree") or []:
        by.setdefault(ds, []).append(_threat_or_shift(where))
    mixed = f" ({'; '.join(f'{ds}: {_and_join(x)}' for ds, x in by.items())})" if by else ""
    rel = (f" and within ±{_f(rr['bound_rel'], 1)}% of the recency control's own cost in its cell"
           if rr.get("bound_rel") is not None else "")
    differ = "; ".join(f"{ds}, {_threat_or_shift(where)}: calibration {MARK[c]}, the recency control {MARK[r]}"
                       for ds, where, c, r in rr.get("different_against_baseline") or [])
    w("**Redundant with a simpler control** (calibration against the recency control, the baseline with its threshold "
      "tuned on the calibration partition and no calibration map: calibration is redundant with it when calibration "
      "minus the recency control, the controls' *calibration beyond recency* row (all seeds, Holm across the controls "
      "within each dataset and threat or shift, as in the Controls table), is ✓ or ✗ on cost in no dataset and "
      "threat-or-shift cell; attack threats skip attack-inert datasets and the white-box bound is not counted): "
      f"calibration is {'' if rr['redundant'] else 'not '}redundant with the recency control. Of the {rr['cells']} "
      f"cells, calibration minus the recency control is ✓ in {v['helps']}, ✗ in {v['hurts']}, ~ in "
      f"{v['inconsistent across seeds']}{mixed}, · in {v['no measurable effect']} and = in {v['identical']}; the "
      f"largest difference is {_ci(top['diff'], 2)} per 1,000 ({top['dataset']}, {_threat_or_shift(top['where'])}, "
      f"{MARK[top['verdict']]}); every interval lies within ±{_f(rr['bound'], 2)} per 1,000{rel}."
      + (f" Against the baseline, the two get the same cost verdict in {same} of {both} cells"
         + (f" (not in {differ})" if differ else "") + "." if both else "")
      + (f" Brier score of the model's probabilities on clean test traffic (mean over seeds), raw → calibrated: "
         f"{brier}." if brier else "") + "\n")


def _helps_under(rec: dict, f: str, threats) -> list[str]:
    """The threats under which the defense's stage-1 row significantly lowers cost against its reference."""
    t = rec["stage1"]["threats"]
    return [th for th in threats
            if (((t.get(th) or {}).get("rows") or {}).get(f) or {}).get("verdict", {}).get("cost") == "helps"]


def _q2_columns(rec: dict) -> list[tuple[str, dict]]:
    """A dataset's stage-1 columns that the card rules count: every threat model (attacks only where one moves value;
    the white-box bound is not a threat model) and every shift."""
    s1 = rec["stage1"]
    return ([(th, s1["threats"].get(th) or {}) for th in MAIN if _counted(rec, th)]
            + [(sc, (s1.get("scenarios") or {}).get(sc) or {}) for sc in SCENARIOS])


def _q2_title(col: str) -> str:
    return SHORT.get(col) or SCENARIO_TITLE[col].lower()


def _q2_by_dataset(items: list[tuple[str, str]]) -> str:
    """'d1 x, y; d2 z' from (dataset, text) pairs, in order."""
    by: dict = {}
    for ds, x in items:
        by.setdefault(ds, []).append(x)
    return "; ".join(f"{ds} {', '.join(xs)}" for ds, xs in by.items())


def _q2_sig(x, n: int = 2) -> str:
    """x to n significant figures without an exponent (Brier scores span orders of magnitude)."""
    if not x or not np.isfinite(x):
        return _f(x, n)
    return _f(x, max(0, n - 1 - int(np.floor(np.log10(abs(x))))))


def _q2_controls(a, f) -> str:
    """What the controls measure about a defense's assumptions, appended to question 2 of its card."""
    fn = {"A": _q2_lever, "C": _q2_recency, "H": _q2_band}.get(f)
    text = fn(a) if fn else ""
    if f == "A" and (a.get("rounds") or {}).get("datasets"):
        text += (" Whether one round of augmentation is enough is tested in [Adversarial training in several "
                 "rounds](#adversarial-training-in-several-rounds) (summarised in question 9).")
    return text


def _q2_lever(a) -> str:
    """Adversarial training's coverage assumption: the red team lacking one lever, against the baseline (still
    cheaper?) and against the full red team (dearer?), under the realistic, unconstrained and white-box columns,
    counted per column over the datasets where an attack moves value and the row differs from its reference."""
    cols = ("realistic", "adaptive", "whitebox")
    text, named = "", set()
    for pair, want, what in ((("a", "-"), "helps", "Against the baseline the control significantly lowers cost"),
                             (("a", "A"), "hurts", "Against adversarial training with the full red team the control "
                                                   "is significantly dearer")):
        key = next((k for k, v in CONTROLS.items() if v == pair), None)
        vals, k, n = [], [0] * len(cols), [0] * len(cols)
        for ds, rec in a["datasets"].items():
            t = rec["stage1"]["threats"]
            rs = [((t.get(th) or {}).get("rows") or {}).get(key) for th in cols]
            if rec["attack_inert"] or not any(rs):
                continue
            for i, r in enumerate(rs):
                if r is not None and r["verdict"]["cost"] != "identical":
                    n[i] += 1
                    k[i] += r["verdict"]["cost"] == want
            lever = rec["diagnostics"].get("holdout_lever")
            name = ds + (f" ({lever} held out)" if lever and ds not in named else "")
            named.add(ds)
            vals.append(name + " " + ", ".join(
                "–" if r is None else f"{_ci(r['diff']['cost'], 2)} {MARK[r['verdict']['cost']]}{_active_tag(r)}"
                for r in rs))
        if vals:
            each = [f"{x} of {y}" for x, y in zip(k, n, strict=True)]
            counts = (f"{each[0]} under each" if len(set(each)) == 1 else
                      ", ".join(each[:-1]) + f" and {each[-1]} respectively")
            text += f" {what} on {counts}: {'; '.join(vals)}."
    if not text:
        return ""
    return (" Coverage is tested by a control whose red team lacks one lever the attacker keeps (cost per 1,000 under "
            "the realistic adaptive attacker, the unconstrained adaptive attacker and the white-box bound, in that "
            "order, on the datasets where an attack moves value)." + text)


def _q2_recency(a) -> str:
    """Calibration minus the recency control in every counted column of every dataset: its ✓/✗ (or none), ~ and
    largest absolute difference, then the undefended model's Brier score raw and calibrated. No ✓ or ✗: calibrating
    adds nothing measurable to cost beyond re-tuning the threshold, and where the Brier score improves on every
    dataset the reason is given (a monotone map only moves the raw-score cut-off)."""
    key = next((k for k, v in CONTROLS.items() if v == ("C", "c")), None)
    run = [(ds, col, r) for ds, rec in a["datasets"].items() for col, b in _q2_columns(rec)
           if (r := (b.get("rows") or {}).get(key)) is not None]
    cells = [(ds, col, r) for ds, col, r in run if r["verdict"]["cost"] != "identical"]
    if not cells:
        return (" Calibration decides exactly like the recency control (the baseline's threshold tuned on the same "
                "calibration partition) in every comparison counted." if run else "")
    sig = [(ds, f"{_q2_title(col)} {_ci(r['diff']['cost'], 2)} {MARK[r['verdict']['cost']]}{_active_tag(r)}")
           for ds, col, r in cells if r["verdict"]["cost"] in ("helps", "hurts")]
    mixed = [(ds, _q2_title(col)) for ds, col, r in cells if r["verdict"]["cost"] == "inconsistent across seeds"]
    top = max(cells, key=lambda x: abs(x[2]["diff"]["cost"]["point"]))
    text = (" Calibration minus the recency control (the baseline's threshold tuned on the same calibration partition; "
            "cost per 1,000 on every dataset under every threat model and shift, attacks skipping attack-inert "
            "datasets) has a verdict (✓ or ✗) in "
            + (f"{len(sig)} of its {len(cells)} comparisons ({_q2_by_dataset(sig)})" if sig else
               f"none of its {len(cells)} comparisons")
            + ("; it is significant but the seeds where it changed anything are fewer than two or disagree (~) in "
               f"{len(mixed)} ({_q2_by_dataset(mixed)})" if mixed else "")
            + f"; the largest absolute difference is {_f(abs(top[2]['diff']['cost']['point']), 2)} ({top[0]}, "
            f"{_q2_title(top[1])}).")
    brier = [(ds, m) for ds, rec in a["datasets"].items()
             if (m := ((rec.get("diagnostics") or {}).get("models") or {}).get("A0R0") or {})
             and m.get("brier_raw") is not None and m.get("brier_cal") is not None]
    better = bool(brier) and all(m["brier_cal"] < m["brier_raw"] for _, m in brier)
    if brier:
        text += (" Brier score of the undefended model on clean test traffic (mean over seeds), raw → calibrated: "
                 + "; ".join(f"{ds} {_q2_sig(m['brier_raw'])} → {_q2_sig(m['brier_cal'])}" for ds, m in brier) + ".")
    if not sig:
        where = "every dataset" if len(brier) == len(a["datasets"]) else "every dataset where it was measured"
        text += (" So calibrating " + (f"improves the Brier score on {where} but " if better else "")
                 + "adds nothing measurable to cost beyond re-tuning the threshold on the calibration partition"
                 + (": the isotonic map is monotone, so on its own calibration only moves the cut-off on the raw "
                    "score, as re-tuning the threshold does" if better else "") + ".")
    return text


def _q2_band(a) -> str:
    """Analysts on abstention's own step-up band (the control) in every counted column: where they lower cost and how
    often they raise it. Where human review lowers cost against abstention and the control does not, the benefit
    shows only with the re-tuned band: both bands' clean-traffic review volumes ('wider' if larger on every one)."""
    seen, n, n_hc, higher, lower, shared, gains = False, 0, 0, 0, [], [], {}
    for ds, rec in a["datasets"].items():
        for col, b in _q2_columns(rec):
            rows = b.get("rows") or {}
            r, h = rows.get(H_SAME), rows.get("H")
            if r is None:
                continue
            seen, v = True, r["verdict"]["cost"]
            if v != "identical":
                n += 1
                higher += v == "hurts"
                if v == "helps":
                    lower.append((ds, f"{_q2_title(col)} {_ci(r['diff']['cost'], 2)} {MARK[v]}{_active_tag(r)}"))
            n_hc += h is not None and h["verdict"]["cost"] != "identical"
            if h is not None and h["verdict"]["cost"] == "helps":
                if v == "helps":
                    shared.append((ds, _q2_title(col)))
                else:
                    gains[ds] = gains.get(ds, 0) + 1
    if not seen:
        return ""
    if not n:
        text = (" Analysts on exactly the band abstention chose for the step-up challenge (the control) decide exactly "
                "like abstention in every comparison counted (the band is empty), so the control tests nothing here.")
    else:
        text = (" Analysts on exactly the band abstention chose for the step-up challenge (the control: cost per 1,000 "
                "against abstention on every dataset under every threat model and shift, attacks skipping "
                "attack-inert datasets, an empty band not counted) significantly lower cost in "
                + (f"{len(lower)} of {n} comparisons ({_q2_by_dataset(lower)})" if lower else
                   f"none of {n} comparisons") + f" and significantly raise it in {higher}.")
    per = {ds: gains.get(ds, 0) + sum(x == ds for x, _ in shared) for ds in a["datasets"]}
    n_h = sum(per.values())
    if not n_h:
        return text + (f" Human review itself significantly lowers cost against abstention in none of its {n_hc} "
                       "comparisons." if n_hc else "")
    text += (f" Human review significantly lowers cost against abstention in {n_h} of its {n_hc} comparisons ("
             + ", ".join(f"{ds} {k}" for ds, k in per.items() if k) + "); the control "
             + (f"also significantly lowers it in {len(shared)} of them ({_q2_by_dataset(shared)})" if shared else
                "significantly lowers it in none of them"))
    if gains:
        vols, wider = [], []
        for ds in gains:
            r = a["datasets"][ds]["stage1"]["threats"]["none"]["rows"].get("H") or {}
            b, bh = (r.get("ref_abs") or {}).get("deferred"), (r.get("abs") or {}).get("deferred")
            if b is not None and bh is not None:
                vols.append(f"{ds} {_f(b, 1)} → {_f(bh, 1)}")
                wider.append(bh > b)
        text += ((f", and in the other {n_h - len(shared)}" if shared else ", so there") + " the benefit shows only "
                 "with " + ("the wider" if wider and all(wider) else "the") + " band re-tuned for analysts, not with "
                 "analysts on the step-up band"
                 + (" (review volume per 1,000 on clean traffic, abstention's band for the step-up challenge → "
                    f"re-tuned for analysts: {'; '.join(vols)})" if vols else ""))
    return text + "."


DRIFT_PRE = "alarm-rate excess over clean later: "  # drift detection's comparison names: this, then the scenario
DRIFT_SHIFT_TITLE = {"amount_shift": SCENARIO_TITLE["amount_shift"].lower(),
                     "prevalence_x3": SCENARIO_TITLE["prevalence"].lower()}
PROCESS_SHARES = ("recall", "plan_success", "whitebox_success", "scripted_success", "replay_success", "alarm_excess")


def _traffic_share(s: float) -> str:
    """A share of traffic in percent: '0.5%', '2%'."""
    return f"{100 * s:g}%"


def _drift_title(sc: str) -> str:
    """A drift scenario as text: an injected shift by its title, an attack campaign by its share of traffic."""
    if sc.startswith("campaign_"):
        return f"campaign at {_traffic_share(float(sc.split('_', 1)[1]))} of traffic"
    return DRIFT_SHIFT_TITLE.get(sc, sc.replace("_", " "))


def _drift_split(dsets: dict) -> dict:
    """Drift detection's primary comparisons (their Holm verdicts), injected shifts and attack campaigns apart: per
    shift decided on some dataset, the datasets where it alarms measurably above the clean background; per dataset
    where some campaign share does, the shares that do and the smallest share from which every larger share tested
    does too (None if there is no such share; an undecided larger share counts as not alarming)."""
    shifts, campaigns = {}, {}
    for ds, rec in dsets.items():
        comps = (((rec.get("process") or {}).get("verdicts") or {}).get("drift_detection") or {}).get(ds) or {}
        shares = []
        for k, v in comps.items():
            if v.get("role", "primary") != "primary" or not k.startswith(DRIFT_PRE):
                continue
            sc = k[len(DRIFT_PRE):]
            if sc.startswith("campaign_"):
                shares.append((float(sc.split("_", 1)[1]), v["verdict"]))
            elif v["verdict"] != "inconclusive":
                shifts.setdefault(sc, []).extend([ds] if v["verdict"] == "helps" else [])
        shares.sort()
        if hits := [s for s, x in shares if x == "helps"]:
            campaigns[ds] = {"alarm_at": hits, "from": next(
                (s for i, (s, _) in enumerate(shares) if all(x == "helps" for _, x in shares[i:])), None)}
    return {"shift": shifts, "campaign": campaigns}


def _drift_helps(v: dict) -> str:
    """The drift row's *helps on* from `_drift_split`: the datasets where some injected shift alarms (with each
    shift's own datasets), the datasets where some campaign does (from which share of traffic), and the datasets where
    the experiment ran but none of its primary comparisons could be decided."""
    if not v["shown_on"]:  # the experiment ran nowhere
        return "none"
    shifts, camps = v["split"]["shift"], v["split"]["campaign"]
    on = [ds for ds in v["shown_on"] if any(ds in dss for dss in shifts.values())]

    def note(k, dss):
        if set(dss) == set(on):
            return _drift_title(k) + (" on each" if len(on) > 1 else "")
        return _drift_title(k) + (f" on {', '.join(dss)}" if dss else " nowhere")

    text = f"shift: {', '.join(on)} ({'; '.join(note(k, dss) for k, dss in shifts.items())})" if on else "shift: none"
    where = {ds: f"from {_traffic_share(c['from'])}" if c["from"] is not None else
             "at " + ", ".join(map(_traffic_share, c["alarm_at"])) for ds, c in camps.items()}
    if len(set(where.values())) == 1:
        text += f"; campaign: {', '.join(where)} ({next(iter(where.values()))} of traffic)"
    else:
        text += "; campaign: " + (", ".join(f"{ds} ({x} of traffic)" for ds, x in where.items()) or "none")
    undecided = [ds for ds in v["shown_on"] if ds not in v.get("decided_on", [])]
    return text + (f"; inconclusive on {', '.join(undecided)}" if undecided else "")


def _top_comparison(comps: dict) -> str:
    """A process defense's most significant primary comparison on one dataset: of those marked ✓ or ✗ (else of every
    decided one) the one with the lowest Holm-adjusted p (ties, to 12 significant digits: the lower unadjusted p, then
    the first listed), as 'name: difference (95% CI) mark'; the interval unadjusted, the mark the Holm verdict that
    the counts use, shares in percentage points."""
    dec = [(k, v) for k, v in comps.items() if v.get("role", "primary") == "primary" and v["verdict"] != "inconclusive"]
    if not dec:
        return "–"

    def rank(kv):  # rounded, so that floating-point noise in equal p values cannot decide the order
        v = kv[1]
        return (v["verdict"] not in ("helps", "hurts"),
                *(float(f"{1.0 if x is None else x:.12g}") for x in (v.get("p_holm"), v.get("p"))))

    k, v = min(dec, key=rank)
    m = v["metric"]
    head, sep, rest = k.partition(" ")  # a leading attacker key ('audit_aware') reads as in the audits tables
    name = (_drift_title(k[len(DRIFT_PRE):]) if k.startswith(DRIFT_PRE) else
            (VARIANT_TITLE.get(head, head) + sep + rest).replace(f" [{m}]", f" [{PROCESS_METRIC_TITLE.get(m, m)}]")
            .replace("_", " "))
    # _pd marks by the p it is given: the Holm-adjusted one here, so its mark is the stored (Holm) verdict
    agg = {**v, "p": v.get("p_holm", v.get("p"))}
    return f"{name}: {_pd(agg, m, 1 if m == 'gate_errors' else 2, m in PROCESS_SHARES)}"


# ------------------------------------------------------------------------------------------------ several rounds
ROUND_CHANGES = {"cost_per_1000": True, "value_moved": True}  # changes against round 1: metric -> lower is better


def _round_value(r: dict, metric: str):
    return r["redteam"]["evasions"] if metric == "evasions" else r[metric]


def _rounds_match(ms: list[dict], seeds: list, cfg: dict) -> dict:
    """Of the rounds seeds the main study also ran on the same test rows, how many have round 0's and round 1's clean
    cost per 1,000 equal to the main study's baseline's and adversarial training's (stored outcomes, no attack)."""
    main = {s.seed: s for s in seeds}
    n = base = adv = 0
    for m in ms:
        so = main.get(m["seed"])
        if (so is None or not m.get("test_hash") or so.meta.get("test_hash") != m["test_hash"]
                or not {"-", "A"} <= set(so.cells)):
            continue
        cost = stats.replicates(so, cfg, 0, "none", metrics=("cost",))["cost"][0]
        n += 1
        base += bool(np.isclose(m["per_round"][0]["cost_per_1000"], cost[so.cells.index("-")], rtol=1e-5))
        adv += bool(len(m["per_round"]) > 1 and np.isclose(m["per_round"][1]["cost_per_1000"],
                                                            cost[so.cells.index("A")], rtol=1e-5))
    return {"seeds": n, "baseline": base, "adversarial": adv}


def rounds_summary(run_dir: Path, out: dict, by: dict, cfg: dict) -> dict | None:
    """Adversarial training in several rounds (`rounds.py`), when its folder `<run>-rounds` sits next to the run: per
    dataset, the rounds every seed has, each with means over seeds and its paired change against round 1 (the main
    study's adversarial training) with a t-interval across seeds (`_across_seeds`); verdicts (`_process_verdict`) use
    Holm across the dataset's comparisons with round 1 of one metric, as stage 1 uses Holm per dataset and metric; an
    attack-inert dataset gets none. Seeds saved under another configuration or experiment code than the run's, or by
    another `rounds.py` than the one on disk (which `fraud-defense rounds` would recompute), are left out and listed."""
    d = Path(run_dir).parent / f"{Path(run_dir).name}-rounds"
    if not d.is_dir():
        return None
    from fraud_detection.defenses import rounds as _rounds

    st = out.get("stamp", {})
    res, per = {"dir": d.name, "rounds_hash": _rounds.ROUNDS_HASH, "datasets": {}, "excluded": []}, {}
    for p in sorted(d.glob("*/seed*.json")):
        m = json.loads(p.read_text())
        if m.get("skipped") or not m.get("per_round"):
            continue
        if (m.get("config_hash"), m.get("code_hash"), m.get("rounds_hash")) != (
                st.get("config_hash"), st.get("code_hash"), _rounds.ROUNDS_HASH):
            res["excluded"].append(f"{m.get('dataset')} seed {m.get('seed')}")
            continue
        per.setdefault(m["dataset"], []).append(m)
    order = list(out["datasets"])  # the run's dataset order, then any other
    for ds, ms in sorted(per.items(), key=lambda kv: (order.index(kv[0]) if kv[0] in order else len(order), kv[0])):
        ms.sort(key=lambda m: m["seed"])
        K = min(len(m["per_round"]) for m in ms) - 1
        info = out["datasets"].get(ds, {})
        rows = []
        for k in range(K + 1):
            pr = [m["per_round"][k] for m in ms]
            row = {"round": k, "mean": {x: _mean([_round_value(r, x) for r in pr])
                                        for x in ("cost_per_1000", "recall", "value_moved", "examples", "evasions")},
                   "vs_round1": {}}
            if k != 1 and K >= 1:
                for x in ROUND_CHANGES:
                    d1 = [r[x] - m["per_round"][1][x] for r, m in zip(pr, ms, strict=True)]
                    row["vs_round1"][x] = _across_seeds(d1, [None] * len(d1), bool(info.get("fixed_data")))
            rows.append(row)
        for x, lower in ROUND_CHANGES.items():
            aggs = [r["vs_round1"][x] for r in rows if r["vs_round1"].get(x) and not info.get("attack_inert")]
            idx = [i for i, g in enumerate(aggs) if g.get("p") is not None]
            for i, ph in zip(idx, stats.holm([aggs[i]["p"] for i in idx]) if idx else [], strict=True):
                aggs[i]["p_holm"] = ph
            for g in aggs:
                g["family_size"] = len(idx)
                g["verdict"] = _round_verdict(g, lower) if g.get("p_holm") is not None else "inconclusive"
        res["datasets"][ds] = {"seeds": [m["seed"] for m in ms], "rounds": K, "per_round": rows,
                               "fixed_data": bool(info.get("fixed_data")),
                               "attack_inert": bool(info.get("attack_inert")),
                               "redteam_frauds": _mean([m.get("redteam_frauds") for m in ms]),
                               "seconds": _mean([m.get("seconds") for m in ms]),
                               "main_study": _rounds_match(ms, by.get(ds, []), cfg)}
    return res


def _round_verdict(g: dict, lower: bool) -> str:
    """`_process_verdict` on the Holm-adjusted p, except that a significant change the seeds disagree on in sign is
    marked as such (~), as in the decision-layer tables, instead of as no measurable effect."""
    v = _process_verdict(g, lower, "p_holm")
    lo, hi = g.get("ci95") or (0.0, 0.0)
    return "inconsistent across seeds" if v == "no measurable effect" and g["p_holm"] < 0.05 and (
        hi < 0 or lo > 0) else v


ROUND_TRENDS = {  # what the take does after round 1: (the section's sentence, question 9's short form)
    "inert": ("says nothing about robustness: no attack moves value on this dataset", "nothing to move (attack inert)"),
    "single": ("is not measured after round 1: only one round was run", "not measured (one round)"),
    "inconclusive": ("is inconclusive: fewer than three seeds", "inconclusive (fewer than three seeds)"),
    "unsettled": ("is unsettled: its change by the last round is significant, but the seeds disagree in sign",
                  "unsettled (the seeds disagree)"),
    "falls": ("keeps falling after round 1", "keeps falling"),
    "back": ("comes back: it is higher after the last round than after one", "comes back"),
    "flat": ("shows no measurable change by the last round: its change against round 1 is not significant after "
             "Holm", "no measurable change"),
}
UPDOWN = {"helps": ("lower", "falls"), "hurts": ("higher", "rises")}  # a round's mark against round 1, in words


def _rounds_kind(rec: dict) -> tuple[str, int | None, str | None]:
    """What the white-box realistic attacker's take does after round 1, by the rule stated in `_rounds_md`: a key of
    ROUND_TRENDS from the last round's mark against round 1, and the first round between them whose ✓ or ✗ the last
    round does not share, with that mark (else None, None)."""
    K = rec["rounds"]
    if rec["attack_inert"]:
        return "inert", None, None
    if K < 2:
        return "single", None, None
    v = {x["round"]: (x["vs_round1"].get("value_moved") or {}).get("verdict", "inconclusive")
         for x in rec["per_round"] if x["round"] >= 2}
    kind = {"inconclusive": "inconclusive", "inconsistent across seeds": "unsettled", "helps": "falls",
            "hurts": "back"}.get(v[K], "flat")
    early = [k for k in range(2, K) if v[k] in UPDOWN and v[k] != v[K]]
    return (kind, early[0], v[early[0]]) if early and kind in ("falls", "back", "flat") else (kind, None, None)


def _rounds_trend(rec: dict, short: bool = False) -> str:
    """The section's sentence about the take after round 1 (`short`: question 9's form)."""
    kind, k, mark = _rounds_kind(rec)
    if k is None:
        return ROUND_TRENDS[kind][1 if short else 0]
    if short:
        return f"{UPDOWN[mark][1]}, then " + {"falls": "falls below its round-1 level",
                                               "back": "rises above its round-1 level"}.get(
            kind, "is not measurably different from round 1 by the last round")
    return (f"is measurably {UPDOWN[mark][0]} than after round 1 by round {k}, "
            + {"falls": "then lower", "back": "then higher"}.get(kind, "but not measurably different") + " after the "
            "last round")


def _rounds_q9(a: dict) -> str:
    """Question 9's last sentence for adversarial training: that no attacker here adapts over time to the retrained
    model, unless the several-rounds experiment has results; then what its re-adapting attacker's take does after the
    last round, per dataset, by the section's rule."""
    dsets = (a.get("rounds") or {}).get("datasets") or {}
    if not dsets:
        return " No attacker here adapts over time to the retrained model."
    kinds: dict = {}
    for ds, rec in dsets.items():
        kinds.setdefault(_rounds_trend(rec, short=True), []).append(ds)
    return (" Against an attacker who re-adapts to the model after every round of retraining (white-box within the "
            "realistic budget; see [Adversarial training in several rounds](#adversarial-training-in-several-rounds)),"
            " the value it moves after the last round, against after the first: "
            + "; ".join(f"{k} on {', '.join(v)}" for k, v in kinds.items()) + ".")


def _round_change(agg, nd=2, scale=1.0) -> str:
    """A change against round 1 with its 95% t-interval across seeds and its mark."""
    if not agg:
        return "–"
    mark = PROCESS_MARK.get(agg.get("verdict"), "")
    pt = _f(scale * agg["point"], nd, True)
    if agg.get("ci95") is None:
        return f"{pt} {mark}".rstrip()
    if agg.get("all_equal"):
        return f"{pt} (all seeds equal) {mark}".rstrip()
    lo, hi = (_f(scale * v, nd, True) for v in agg["ci95"])
    return f"{pt} ({lo}, {hi}) {mark}".rstrip()


def _rounds_md(a, w):
    r = a.get("rounds")
    if not r:
        return
    w("## Adversarial training in several rounds\n")
    w("Adversarial training in the tables above is one round: the defender's red team attacks the plain model, the "
      "model is refitted once with the evasions it found and its threshold re-tuned. This experiment "
      f"(`fraud-defense rounds`, results in `defenses/results/{r['dir']}/`"
      + (f" from `rounds.py` `{r['rounds_hash']}`" if r.get("rounds_hash") else "") + ") keeps going while the "
      "attacker re-adapts: in each round the red team (the same white-box search within the realistic budget, on the "
      "same sampled training frauds) attacks the previous round's model, and the model is refitted with every evasion "
      "found so far and its threshold re-tuned on validation. Round 0 is the plain model (the baseline), round 1 the "
      "adversarial training of the tables above. Every round is decided like the baseline (block at the threshold, "
      "nothing deferred) on the test window: *clean cost per 1,000* as the effectiveness tables cost systems; "
      "*recall*, the share of test frauds blocked; *value moved*, the average share of each attacked test fraud's "
      "value that gets through when the attacker takes, per fraud, the best realistic plan within the realistic effort "
      "budget against that round's model (white-box within the realistic budget, on the attacker's own grid); "
      "*red-team evasions*, the training frauds the red team still turns into evasions against that round's model. "
      "Levels are means over seeds. A change is against round 1: the mean over seeds with a 95% t-interval across "
      "seeds (†: the seeds share one test set, so it reflects refit and attacker randomness only). Its mark needs the "
      "change to survive Holm across the dataset's comparisons with round 1 of that metric (every other round), with "
      "every seed that moved (at least two) agreeing in sign: ✓ better for the defender than round 1 (cheaper, or "
      "less value moved), ✗ worse, ~ significant but the seeds disagree, · no measurable change, ? fewer than three "
      "seeds; an attack-inert dataset gets no marks.\n")
    dsets = r["datasets"]
    if not dsets:
        w("No saved seed of this experiment matches the run's configuration and experiment code and the `rounds.py` "
          "on disk.\n")
    else:
        n, b, ad = (sum(rec["main_study"][k] for rec in dsets.values()) for k in ("seeds", "baseline", "adversarial"))
        if n:
            w(f"Check: of the {n} dataset seeds this experiment shares with the main study (same seed, same test "
              f"rows), round 0's clean cost per 1,000 equals the main study's baseline's on {b} and round 1's equals "
              f"its adversarial training's on {ad}.\n")
        else:
            w("No seed of this experiment shares its test rows with the main study, so rounds 0 and 1 are not checked "
              "against its baseline and adversarial training.\n")
        w("**Does the white-box realistic attacker's take keep falling after round 1?** Per dataset, from the value "
          "moved after the last round against round 1: it *keeps falling* when that change is ✓, *comes back* when it "
          "is ✗ and *shows no measurable change* when it is · (not significant after Holm, which does not mean it has "
          "levelled off); it is "
          "*unsettled* when it is ~ and *inconclusive* when it is ?. When a round between them has a ✓ or ✗ that the "
          "last round does not share, the sentence names that round and both directions instead (a · after an earlier "
          "✓ may be a fall that reversed or one that only grew noisier: these tests cannot tell them apart). The "
          "clean-traffic price is the last round's clean cost per 1,000 against round 1's.\n")
    for ds, rec in dsets.items():
        K, by_k = rec["rounds"], {x["round"]: x for x in rec["per_round"]}
        tag = (" †" if rec["fixed_data"] else "") + (" (attack inert)" if rec["attack_inert"] else "")
        n_s = len(rec["seeds"])
        line = (f"- {ds}{tag} ({n_s} seed{'s' * (n_s != 1)}, {K} round{'s' * (K != 1)}): the take "
                f"{_rounds_trend(rec)}.")
        if K >= 2 and not rec["attack_inert"]:
            take = {k: f"{100 * by_k[k]['mean']['value_moved']:.1f}%" for k in (0, 1, K)}
            vt, vc = (by_k[K]["vs_round1"][x] for x in ("value_moved", "cost_per_1000"))
            holm = (f"; p {vt['p']:.3f} before Holm, {vt['p_holm']:.3f} after it across the {vt['family_size']} "
                    "comparisons with round 1" if vt.get("verdict") == "no measurable effect"
                    and vt.get("p") is not None and vt["p"] < 0.05 else "")
            word = {"helps": "cheaper", "hurts": "dearer", "no measurable effect": "no measurable change",
                    "inconsistent across seeds": "significant, but the seeds disagree"}.get(
                vc.get("verdict"), "fewer than three seeds")
            line += (f" The attacker moves {take[K]} of attacked value after {K} rounds, {take[1]} after one and "
                     f"{take[0]} against the plain model (round {K} against round 1, in points: "
                     f"{_round_change(vt, 1, 100)}{holm}). Clean cost per 1,000 after {K} rounds is "
                     f"{_f(by_k[K]['mean']['cost_per_1000'], 2)} against {_f(by_k[1]['mean']['cost_per_1000'], 2)} "
                     f"after one (a change of {_round_change(vc)}, {word}). The red team still turns "
                     f"{_f(by_k[K]['mean']['evasions'], 0)} of {_f(rec['redteam_frauds'], 0)} training frauds into "
                     "evasions against the last model.")
        w(line)
    if dsets:
        w("")
        w("| Dataset | Round | Adversarial examples | Clean cost per 1,000 | Against round 1 | Recall | Value moved | "
          "Against round 1 (points) | Red-team evasions |\n|---|---|---|---|---|---|---|---|---|")
        names = {0: "0 (plain model)", 1: "1 (main study)"}
        for ds, rec in dsets.items():
            tag = (" †" if rec["fixed_data"] else "") + (" (attack inert)" if rec["attack_inert"] else "")
            for x in rec["per_round"]:
                k, mu, vs = x["round"], x["mean"], x["vs_round1"]
                w(f"| {ds + tag if k == 0 else ''} | {names.get(k, k)} | {_f(mu['examples'], 0)} | "
                  f"{_f(mu['cost_per_1000'], 2)} | {_round_change(vs.get('cost_per_1000'))} | "
                  f"{100 * mu['recall']:.1f}% | {100 * mu['value_moved']:.1f}% | "
                  f"{_round_change(vs.get('value_moved'), 1, 100)} | {_f(mu['evasions'], 0)} of "
                  f"{_f(rec['redteam_frauds'], 0)} |")
        w("")
    if r["excluded"]:
        w(f"Left out (saved under another configuration or experiment code than this run's, or by another "
          f"`rounds.py`): {', '.join(r['excluded'])}.\n")


def write_all(run_dir: Path, docs_dir: Path, config_path: Path | None = None, allow_other_code: bool = False) -> dict:
    a = analyse(run_dir, config_path, allow_other_code)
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
