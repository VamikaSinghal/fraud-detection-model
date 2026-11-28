"""Unified report generator: docs/defense_comparison.md, docs/defense_ablation_report.md and analysis.json.

Every number comes from the per-row outcomes the runner stored; every verdict from a paired bootstrap interval
(`stats`), Holm-corrected within its family and, where several seeds were run, required to have the same sign on
every seed. Conclusions are computed by fixed rules stated next to them, never written by hand, so rerunning the
experiment rewrites them.
"""

import json
from pathlib import Path

import numpy as np

from fraud_detection.defenses import attacks, design, registry, stats, surfaces, system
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
    pairs = list(dict.fromkeys((r["cell"], r["ref"]) for r in rows.values()))
    for m in metrics:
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
    for th in THREATS:
        cells, rep, pts = stats.pooled(seeds, cfg, B, th)
        blk = _block(cells, rep, pts, SINGLES_FAMILY)
        blk["rows"].update(_compare(cells, rep, pts, CONTROLS))
        blk["pairwise"] = _pairwise(cells, rep, pts)
        blk["blind"] = _attack_blind(seeds, th)
        out["threats"][th] = blk
    for sc in SCENARIOS:
        cells, rep, pts = stats.pooled(seeds, cfg, B, "none", scenario=sc)
        blk = _block(cells, rep, pts, SINGLES_FAMILY)
        blk["rows"].update(_compare(cells, rep, pts, CONTROLS))
        out["scenarios"][sc] = blk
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
    """Labels need a Holm-significant interaction that every seed agrees on, and comparisons with both singles
    (lower cost is better); harm is checked first, so a pair is never called redundant when adding one factor to the
    other significantly raises cost:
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
    if not agg or agg["n_seeds"] < 3 or agg.get("ci95") is None:
        return "inconclusive"
    lo, hi = agg["ci95"]
    p = agg.get(p_key, agg.get("p"))
    sign = np.sign(agg["point"])
    agree = all(np.sign(x) == sign for x in agg.get("seeds", [agg["point"]]))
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
    from fraud_detection.defenses import process

    runs = [(s, s.meta["process"]) for s in seeds if s.meta.get("process")]
    ds = seeds[0].dataset if seeds else None
    hashes = {s.meta.get("test_hash") for s, _ in runs}
    fixed = len(runs) > 1 and len(hashes) == 1 and None not in hashes
    out = {"seeds": len(runs), "seed_list": [int(s.seed) for s, _ in runs], "fixed_data": fixed,
           "errors": {x: [f"seed {s.seed}: {p[x]['error']}" for s, p in runs if "error" in (p.get(x) or {})]
                      for x in PROCESS_EXPERIMENTS},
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
            rec["scenarios"][k] = {"either": _spread(D, ("drift", "scenarios", k, "either")),
                                   "score_psi": _spread(D, ("drift", "scenarios", k, "score_psi")),
                                   "feature_psi": _spread(D, ("drift", "scenarios", k, "feature_psi")),
                                   "excess": _across_seeds(pts, ses, fixed) if k != "clean_later" else None}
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
        poisoned = [(p, n) for p in G for n in p["gates"]["challengers"] if "poisoned" in n]
        rec["poisoned_calls"] = {r: {"promoted": sum(p["gates"]["challengers"][n]["decisions"][r] for p, n in poisoned),
                                     "decisions": len(poisoned),
                                     "truly_worse": sum(p["gates"]["challengers"][n]["truly_worse"]
                                                        for p, n in poisoned)} for r in rules}
        ga = [(p, p["gates"].get("gate_aware_challenger")) for p in G]
        ga = [p["gates"]["challengers"][n] for p, n in ga if n and n in p["gates"]["challengers"]]
        rec["gate_aware"] = {"decisions": len(ga), "truly_worse": sum(x["truly_worse"] for x in ga),
                             "missed_by_playbook": sum(x["truly_worse"] and not x.get("truly_worse_by", {})
                                                       .get("playbook", True) for x in ga),
                             **{r: sum(x["decisions"][r] for x in ga) for r in rules}}
        rec["promoted_effects"] = {}
        for r in ("strict", "lenient", "no_gate"):
            xs = [x["test_vs_champion"] for p in G for x in p["gates"]["challengers"].values() if x["decisions"][r]]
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
        if any(v == "inconclusive" for _, v in verdicts):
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
                out_.append(f"{r} –" if v is None else
                            f"{r} {_f(v * (100 if pct else 1), nd, True)}{' points' if pct else ''} over "
                            f"{e.get('n', 0)} promoted")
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
    out["realised_share"] = {}  # share of clean (and shifted) test traffic each single defers, against the budget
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
    _holm_process(out)
    for ds, rec in out["datasets"].items():  # measured answers, from the final (Holm-adjusted) verdicts
        if rec.get("process", {}).get("seeds"):
            rec["process"]["questions"] = _process_questions(rec["process"], ds)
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
        idx = [i for i, v in enumerate(rows) if v.get("p") is not None]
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
def _rank_row(rec: dict, th: str, f: str) -> dict | None:
    """A single's stage-1 row for ranking against the other defenses: human review against the baseline (its own
    row is against the abstention band without analysts, the other defenses' against the baseline)."""
    rows = rec["stage1"]["threats"][th]["rows"]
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
    - best defense for a threat: the single that helps (Holm-significant cost reduction against the baseline, same
      sign on every seed; human review ranked on its band against the baseline) on the most datasets, ties broken
      by the mean relative cost change; none if no single helps anywhere. Reported with whether it significantly
      beats the runner-up head to head, per dataset;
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
    - no better than doing nothing: the baseline's cost interval against allowing everything includes zero or is
      worse (under a saturating attack, blocking nothing costs about as much);
    - knowledge defeats it: helps against the unaware adaptive attacker but not against the same attacker that knows
      the defenses (the two probe the same number of plans, so only knowledge differs);
    - attack-blind: on a dataset, no realistic attack moves value against it at all (it ignores every field the
      attacker controls): its robustness is by construction and comes with its clean-traffic cost;
    - unresolved vulnerabilities: per dataset, the share of fraud value the unconstrained adaptive attacker and the
      white-box bound of the grid still move against the selected best combination (or the baseline).
    """
    dsets = out["datasets"]
    best = {}
    for th in MAIN:
        scores = []
        for f in system.FACTORS:
            helps, hurts, rels = 0, 0, []
            for rec in dsets.values():
                if not _counted(rec, th):
                    continue
                r = _rank_row(rec, th, f)
                if r:
                    helps += r["verdict"]["cost"] == "helps"
                    hurts += r["verdict"]["cost"] == "hurts"
                    rels.append(r["cost_rel"]["point"])
            scores.append((helps - hurts, helps, -(_mean(rels) or 0), hurts, f))
        scores.sort(reverse=True)
        top, runner = scores[0][4], scores[1][4]
        h2h = {ds: _beats(rec, th, top, runner) for ds, rec in dsets.items() if _counted(rec, th)}
        best[th] = {"defense": top if scores[0][1] > 0 and scores[0][0] > 0 else None,
                    "datasets_helped": scores[0][1], "datasets_hurt": scores[0][3],
                    "runner_up": runner if scores[1][1] > 0 and scores[1][0] > 0 else None, "beats_runner_up": h2h,
                    "ranking": [(f, h, x, -r) for _, h, r, x, f in scores]}
    never, tradeoff, priced, knowledge, blind = [], [], [], [], {}
    for f in system.FACTORS:
        tests = []  # every comparison of the defense against its own reference: one Holm family per defense
        for rec in dsets.values():
            for th in MAIN:
                if _counted(rec, th) and f in rec["stage1"]["threats"][th]["rows"]:
                    tests.append(rec["stage1"]["threats"][th]["rows"][f])
            for sc in SCENARIOS:
                if f in rec["stage1"]["scenarios"][sc]["rows"]:
                    tests.append(rec["stage1"]["scenarios"][sc]["rows"][f])
        adj = stats.holm([r["diff"]["cost"]["p"] for r in tests]) if tests else []
        survives = [r for r, p in zip(tests, adj, strict=True)
                    if p < 0.05 and r["diff"]["cost"]["ci95"][1] < 0 and all(d < 0 for d in r["seed_diff"]["cost"])]
        if tests and not survives:
            never.append({"defense": f, "comparisons": len(tests),
                          "column_level_reductions": sum(r["verdict"]["cost"] == "helps" for r in tests)})
        hurt_real, hurt_clean, paid, fp, defeated = [], [], [], [], []
        for ds, rec in dsets.items():
            st = rec["stage1"]["threats"]

            def vc(th, rec=rec, f=f):
                return rec["stage1"]["threats"][th]["rows"].get(f, {}).get("verdict", {}).get("cost")

            attacks_counted = ATTACKS if not rec["attack_inert"] else []
            helps_attack = [th for th in attacks_counted if vc(th) == "helps"]
            realistic_hurts = not rec["attack_inert"] and vc("realistic") == "hurts"
            if realistic_hurts:
                hurt_real.append(ds)
            elif vc("none") == "hurts" and not helps_attack:
                hurt_clean.append(ds)
            elif vc("none") == "hurts":
                paid.append({"dataset": ds, "helps_under": helps_attack})
            r = st["none"]["rows"].get(f)
            if r and r["verdict"]["legit_blocked"] == "hurts" and r["verdict"]["cost"] != "helps" and \
                    r["diff"]["legit_blocked"]["point"] > 0.25 * max(r["ref_abs"]["legit_blocked"], 1e-9):
                fp.append(ds)
            if not rec["attack_inert"] and vc("unaware") == "helps" and vc("realistic") != "helps":
                defeated.append(ds)
            if not rec["attack_inert"] and f in st["realistic"].get("blind", []):
                blind.setdefault(f, []).append(ds)
        if hurt_real or hurt_clean or fp:
            tradeoff.append({"defense": f, "realistic_hurts_on": hurt_real, "clean_hurts_no_gain_on": hurt_clean,
                             "more_false_blocks_on": fp})
        if paid:
            priced.append({"defense": f, "where": paid})
        if defeated:
            knowledge.append({"defense": f, "defeated_on": defeated})
    combos, simplest, vuln, doing_nothing, pairs = {}, {}, {}, {}, []
    sel = out.get("selection", {}).get("per_dataset", {})
    for ds, rec in dsets.items():
        ths = (ATTACKS if not rec["attack_inert"] else []) + ["none"]
        doing_nothing[ds] = [th for th in ths
                             if rec["stage1"]["threats"][th]["allow_minus_baseline"]["cost"]["ci95"][0] <= 0]
        for th in MAIN:
            if not _counted(rec, th):
                continue
            for k, pr in rec["stage2"][th]["pairs"].items():
                if pr["kind"]:
                    pairs.append({"dataset": ds, "threat": th, "pair": k, "kind": pr["kind"],
                                  "interaction": pr["interaction"]["point"]})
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
                          "yes" if d["point"] >= 0 else "not shown")  # not shown: cheaper, but not significantly
                simplest[ds][th] = {"answer": answer, "simplest": answer != "no", "in_sample": in_sample,
                                    "inert": inert, "diff": d, "p_holm": d.get("p_holm")}
            shift = next((r for r in s3.get("scenarios", {}).get("amount_shift", {}).get("rows", {}).values()
                          if r["cell"] == pick), None)
            combos[ds][th] = {"cell": pick, "best_single": single,
                              "cost": row["abs"]["cost"] if row else t["baseline"]["cost"]["point"],
                              "baseline_cost": t["baseline"]["cost"]["point"],
                              "vs_baseline": row["diff"]["cost"] if row else None,
                              "verdict": row["verdict"]["cost"] if row else "baseline selected",
                              "vs_best_single": conf["diff"]["cost"] if conf else None,
                              "verdict_vs_single": conf["verdict"]["cost"] if conf else None,
                              "shift_vs_baseline": shift["diff"]["cost"] if shift else None,
                              "shift_verdict": shift["verdict"]["cost"] if shift else None,
                              "in_sample": in_sample, "inert": inert}
            if th == "realistic":
                a, wb = s3["threats"]["adaptive"], s3["threats"]["whitebox"]
                ar = next((r for r in a["rows"].values() if r["cell"] == pick), None)
                wr = next((r for r in wb["rows"].values() if r["cell"] == pick), None)
                vuln[ds] = {"cell": pick,
                            "adaptive_loss": ar["abs"]["loss"] if ar else a["baseline"]["loss"]["point"],
                            "adaptive_catch": ar["abs"]["catch"] if ar else a["baseline"]["catch"]["point"],
                            "whitebox_loss": wr["abs"]["loss"] if wr else wb["baseline"]["loss"]["point"],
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
             "threat_shown_on": sorted({r["dataset"] for r in threat if r["verdict"] == "hurts"})}
        process_findings[defense] = f
        if f["helps_on"]:
            continue
        if not f["decided_on"]:  # too few seeds (or failed experiments) to say anything
            inconclusive.append({"defense": defense, "comparisons": len(primary)})
        else:
            never.append({"defense": defense, "comparisons": len(primary), "process": True})
        if f["side_effects_hurt"] or f["hurts_on"]:
            tradeoff.append({"defense": defense, "realistic_hurts_on": [], "clean_hurts_no_gain_on": f["hurts_on"],
                             "more_false_blocks_on": [], "side_effects": f["side_effects_hurt"], "process": True})
    return {"best_defense_per_threat": best, "no_measurable_benefit": never, "unacceptable_tradeoffs": tradeoff,
            "priced_tradeoffs": priced, "defeated_by_knowledge": knowledge, "attack_blind": blind,
            "best_combination": combos, "simplest_is_best": simplest, "pairs": pairs,
            "no_better_than_nothing": doing_nothing, "unresolved": vuln, "process": process,
            "process_findings": process_findings, "inconclusive": inconclusive, "cross_dataset": cross}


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
            r = next(iter(aa))
            x = _dig(aa, (r, "policies", "targeted_audit", "replay_success", "mean"))
            if x is not None:
                bits.append(f"under targeted audits the audit-aware attacker's campaign still moves {_pct(x)} of value "
                            f"(victims report {r.split('_', 1)[1]})")
        ga = _dig(p, ("gates", "gate_aware"))
        if ga and ga.get("decisions"):
            bits.append(f"the gate-aware poison was promoted by the strict gate {ga['strict']} of {ga['decisions']} "
                        f"times and by the lenient gate {ga['lenient']} times (truly worse {ga['truly_worse']})")
        if bits:
            out.append(f"{ds}: " + "; ".join(bits) + ".")
    return out


def _provenance(a: dict) -> str:
    st = a.get("stamp", {})
    line = (f"*Outcomes from code `{st.get('code_hash')}` and configuration `{st.get('config_hash')}`, re-costed by "
            f"code `{st.get('report_code_hash')}`.*")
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
      "a verdict needs the same sign on every seed. The goal was to find out which defenses work, which fail, which "
      "are redundant and which only work under unrealistic assumptions, not to show that defenses work.\n")
    w("## Conclusions\n")
    w("Rules are fixed in `report.conclusions` and stated with each item. Attack counts leave out datasets where no "
      "attack can move value (" + (", ".join(ds for ds, r in a["datasets"].items() if r["attack_inert"]) or "none")
      + ").\n")
    w("**Best single defense per threat** (ranked by datasets where it helps minus datasets where it hurts, then by "
      "datasets helped and mean relative change; helps and hurts are Holm-significant cost changes against "
      "the baseline that every seed agrees on; human review is ranked on abstention re-tuned for analysts against the "
      "baseline). *Beats the runner-up* is the head-to-head paired comparison of the two, per dataset (Holm across "
      "the 36 pairs of singles): winning the count is not the same as being better.\n")
    w("| Threat | Best defense | Helps on | Hurts on | Runner-up | Beats the runner-up on |\n|---|---|---|---|---|---|")
    for th in MAIN:
        b = C["best_defense_per_threat"][th]
        name = TITLE[b["defense"]] if b["defense"] else "none helps on balance anywhere"
        counted = sum(1 for r in a["datasets"].values() if _counted(r, th))
        h2h = b.get("beats_runner_up", {})
        beats = (f"{sum(v == 'helps' for v in h2h.values())} of {len(h2h)} (loses on "
                 f"{sum(v == 'hurts' for v in h2h.values())})") if b["defense"] and b.get("runner_up") else "–"
        runner = TITLE[b["runner_up"]] if b.get("runner_up") else "–"
        helped = f"{b['datasets_helped']} of {counted}" if b["defense"] else "–"
        hurt = f"{b.get('datasets_hurt', 0)}" if b["defense"] else "–"
        w(f"| {SHORT[th]} | {name} | {helped} | {hurt} | {runner} | {beats} |")
    w("")
    w("**Best combination** (for each selection threat, the screened run that screening seeds selected, measured on "
      "confirmation seeds the selection never saw, against the baseline, against the selected best single, and "
      "under the amount shift):\n")
    w("| Dataset | Selected under | System | Cost per 1,000 | Baseline | Difference (95% CI) | Verdict | Against the "
      "best single | Verdict | Amounts +50%: difference | Verdict |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for ds, per in C["best_combination"].items():
        for th, r in per.items():
            tag = (" (in-sample)" if r["in_sample"] else "") + (" (attack inert)" if r.get("inert") else "")
            w(f"| {ds}{tag} | {SHORT[th]} | {_cell_label(r['cell'])} | {_f(r['cost'], 2)} | "
              f"{_f(r['baseline_cost'], 2)} | {_ci(r['vs_baseline'], 2)} | {r['verdict']} | "
              f"{_cell_label(r['best_single'])}: {_ci(r['vs_best_single'], 2)} | {r['verdict_vs_single'] or '–'} | "
              f"{_ci(r['shift_vs_baseline'], 2)} | {r['shift_verdict'] or '–'} |")
    w("")
    if any(r["in_sample"] for per in C["best_combination"].values() for r in per.values()):
        w("*In-sample*: that dataset is one fixed file, so its confirmation seeds score the rows the selection was "
          "made on; its best combination is optimistic and is not a confirmed result.\n")
    w("**Is the simplest model better?** Per dataset and selection threat, on confirmation seeds: *yes* when the "
      "selected best combination is no cheaper than the baseline even in its point estimate (or screening selected "
      "the baseline); *not shown* when it is cheaper but not significantly (Holm across the selected systems), so "
      "neither is established; *no* when it is significantly cheaper. Tagged *in-sample* where the dataset is one "
      "fixed file and *attack inert* where no attack moves value there.\n")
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
          "transaction (attacks that move nearly all fraud value make every system's cost approach that of blocking "
          "nothing, so 'helps' there can mean 'blocks less'):\n")
        for ds, ths in nn.items():
            w(f"- {ds}: " + ", ".join(SHORT[t] for t in ths) + ".")
        w("")
    never = ", ".join(
        f"{_any_title(x['defense'])} ({x['comparisons']} comparisons"
        + (f"; {x['column_level_reductions']} of them significant within their own column, as marked in the tables, "
           "but none across all of them" if x.get("column_level_reductions") else "") + ")"
        for x in C["no_measurable_benefit"]) or "none"
    w("**No measurable benefit** (no comparison with its reference, under any threat or shift on any dataset, "
      "survives Holm across that defense's own comparisons with every seed agreeing; for the process-layer defenses, "
      "no primary comparison helps): " + never + ".\n")
    if C.get("inconclusive"):
        w("**Inconclusive** (too few seeds for an interval across seeds, so neither benefit nor its absence is "
          "shown): " + ", ".join(_any_title(x["defense"]) for x in C["inconclusive"]) + ".\n")
    if C["unacceptable_tradeoffs"]:
        w("**Unacceptable trade-offs** (on a dataset: raises cost under the realistic attacker, the threat it is "
          "meant for, whatever it does elsewhere; or raises cost on clean traffic with no reduction under any attack; "
          "or blocks over 25% more legitimate transactions with no cost reduction in exchange; for a process-layer "
          "defense, a primary comparison that hurts or a significant cost on clean, unpoisoned data):\n")
        for t in C["unacceptable_tradeoffs"]:
            parts = []
            if t.get("realistic_hurts_on"):
                parts.append("raises cost under the realistic adaptive attacker on "
                             + ", ".join(t["realistic_hurts_on"]))
            if t.get("clean_hurts_no_gain_on"):
                parts.append(("makes its own experiment's outcome worse on " if t.get("process") else
                              "raises cost on clean traffic with no reduction under any attack on ")
                             + ", ".join(t["clean_hurts_no_gain_on"]))
            if t.get("more_false_blocks_on"):
                parts.append("blocks over 25% more legitimate transactions with no cost reduction on "
                             + ", ".join(t["more_false_blocks_on"]))
            if t.get("side_effects"):
                parts.append("on clean, unpoisoned data it hurts: " + "; ".join(
                    f"{x['dataset']} {x['comparison'].split(': ', 1)[-1]}" for x in t["side_effects"]))
            w(f"- {_any_title(t['defense'])}: " + "; ".join(parts) + ".")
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
          "against the same attacker that does; the two search and probe identically, so only knowledge differs):\n")
        for t in C["defeated_by_knowledge"]:
            w(f"- {TITLE[t['defense']]}: " + ", ".join(t["defeated_on"]) + ".")
        w("")
    if C.get("attack_blind"):
        w("**Untouched by the realistic attacker** (the defense alone has identical outcomes under the realistic "
          "attack and on clean traffic on every seed: no plan of the grid moves it at all, on a dataset where attacks "
          "do move value against the baseline; for robust features this is by construction, since it drops the "
          "fields the attacker controls, and its price is its clean-traffic cost in the effectiveness tables):\n")
        for f, dss in C["attack_blind"].items():
            w(f"- {TITLE[f]}: " + ", ".join(dss) + ".")
        w("")
    grouped: dict = {}
    for p in C.get("pairs", []):
        grouped.setdefault((p["kind"], p["pair"]), {}).setdefault(p["dataset"], []).append(p["threat"])
    if grouped:
        w("**Redundant, harmful and synergistic pairs** (stage-2 interactions that survive Holm across the 36 pairs "
          "with every screening seed agreeing; under which threats, per dataset; details in "
          "`docs/defense_ablation_report.md`):\n")
        w("| Kind | Pair | Where |\n|---|---|---|")
        order = {"harmful combination": 0, "redundant": 1, "synergistic": 2}
        for (kind, pair), where in sorted(grouped.items(), key=lambda kv: (order[kv[0][0]], -sum(
                len(v) for v in kv[1].values()), kv[0][1])):
            w(f"| {kind} | {TITLE[pair[0]]} × {TITLE[pair[1]]} | " + "; ".join(
                f"{ds}: {', '.join(SHORT[t] for t in ths)}" for ds, ths in where.items()) + " |")
        w("")
    else:
        w("**Redundant, harmful and synergistic pairs:** no two-factor interaction survives Holm across the 36 pairs "
          "with every screening seed agreeing, on any dataset or threat.\n")
    pw = _process_weaknesses(a)
    if pw:
        w("**Process-layer weaknesses** (what each process defense leaves open, from its own experiment; means over "
          "seeds):\n")
        for line in pw:
            w(f"- {line}")
        w("")
    w("**Unresolved vulnerabilities** (share of attacked fraud value still moved against the combination selected "
      "under the realistic attacker, or the baseline where screening selected it; the white-box bound is the best "
      "plan of the grid against the true system, so the true exposure can only be larger):\n")
    w("| Dataset | Best combination | Adaptive: value moved | Adaptive: frauds stopped | White-box: value moved | "
      "Baseline, adaptive | Baseline, white-box |")
    w("|---|---|---|---|---|---|---|")
    for ds, v in C["unresolved"].items():
        tag = (" (attack inert)" if v["inert"] else "") + (" (in-sample)" if v.get("in_sample") else "")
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
        band = (rec["diagnostics"].get("realised_share", {}).get("B") or {}).get("clean")
        if band is not None and cells[-1] is not None:
            txt[-1] += f" [{1000 * band:.1f}]"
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
    w("**Design.** Stage 1: each defense alone against every threat and shift, on all seeds (human review is the "
      "abstention band resolved by analysts, compared with the same band resolved by the step-up challenge). Stage 2: "
      "a 2^(9-2) resolution VI fractional factorial, 128 runs, for main effects and two-factor interactions "
      "(`docs/defense_ablation_report.md`). Stage 3: the baseline, the full stack, every leave-one-out ablation and "
      "the systems selected on screening seeds, on confirmation seeds the selection never saw.\n")
    w("**Statistics.** 95% paired bootstrap intervals (Poisson weights, shared by every system and threat) over "
      "resampling units: the frauds of one compromised terminal or customer or into one mule account form one "
      "unit, as do a customer's legitimate transactions; rows without an entity id are their own units. Seeds that "
      "score the same test rows share weights; results are averaged over seeds replicate by replicate. A verdict "
      "needs Holm significance within its family and the same sign on every seed.\n")


def _effectiveness(a, w, n_ds):
    w("## Defense effectiveness\n")
    w("Change in total cost per 1,000 transactions against each defense's reference (the baseline; for human "
      "review, abstention re-tuned for analysts against abstention tuned for the step-up challenge, with the same "
      "system against the baseline and, as a control, analysts on exactly the band abstention chose, in the rows "
      "below it), all seeds: percent change (95% CI), ✓ significant reduction, ✗ significant increase, ~ "
      "significant but not on every seed, · no measurable effect (Holm across the ten comparisons of the singles in "
      "each column; the control row is in the controls' family). Negative is better. † marks a defense whose "
      "outcomes under that attack equal its clean outcomes on every seed (no plan moves it at all; marked only where "
      "some attack moves value against the baseline). The allow-everything row is the cost of blocking and "
      "reviewing nothing. The white-box column is the bound of the grid, not a threat model.\n")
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
                cells.append("–" if not r else f"{_ci(r['cost_rel'], 0, unit='%')} {MARK[r['verdict']['cost']]}{dag}")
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
        ref = (" (abstention re-tuned for analysts, against abstention tuned for the step-up challenge)"
               if f == "H" else "")
        w(f"### {d['title']}\n")
        w(f"*Mechanism.* {d['mechanism']}\n")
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
          f"{m['cost_none'][2]}). Does the attacker still win? {_loss_text(a, f)}")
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
        w(f"10. **Multiple datasets.** Its primary comparisons (Holm across all {pf.get('family_size', 0)} of them on "
          f"every dataset) help on {len(pf.get('helps_on', []))} ({', '.join(pf.get('helps_on', [])) or 'none'}) "
          f"and hurt on {len(pf.get('hurts_on', []))} ({', '.join(pf.get('hurts_on', [])) or 'none'}) of the "
          f"{len(decided)} datasets with at least three seeds"
          + (f"; inconclusive on {', '.join(undecided)}" if undecided else "") + " (see "
          "[Process-layer defenses](#process-layer-defenses)).")
        w(f"11. **Distribution shift.** {per('shift')}")
        w(f"12. **Attacker knows the defense.** {per('knows_defense')}\n")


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
            rs = rec["diagnostics"].get("realised_share", {})
            b, bh = (rs.get(c, {}).get("clean") for c in ("B", DEPLOY["H"]))
            if b is not None and bh is not None:
                vols.append(f"{ds} {1000 * b:.1f} for step-up, {1000 * bh:.1f} re-tuned for analysts")
        return ("Analyst time for every deferred transaction (in the system cost)." + review
                + (" Realised review volume per 1,000 on clean traffic, abstention's band: " + "; ".join(vols)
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
          "Review cost | Cost (clean) | Cost (realistic) | Cost (adaptive) | Frauds stopped (adaptive) | "
          "Cost (amounts +50%) |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|")
        t0, tr, ta = (s3["threats"][k] for k in ("none", "realistic", "adaptive"))
        sh = s3.get("scenarios", {}).get("amount_shift")
        rows = [("baseline", "-", {m: v["point"] for m, v in t0["baseline"].items()},
                 tr["baseline"]["cost"]["point"], ta["baseline"]["cost"]["point"], ta["baseline"]["catch"]["point"],
                 sh["baseline"]["cost"]["point"] if sh else None),
                ("allow everything", stats.ALLOW_ALL, {m: v["point"] for m, v in t0["allow_all"].items()},
                 tr["allow_all"]["cost"]["point"], ta["allow_all"]["cost"]["point"], 0.0,
                 sh["allow_all"]["cost"]["point"] if sh else None)]
        seen = set()
        for name, r in t0["rows"].items():
            if r["cell"] in seen:
                continue
            seen.add(r["cell"])
            rows.append((name, r["cell"], r["abs"], tr["rows"][name]["abs"]["cost"], ta["rows"][name]["abs"]["cost"],
                         ta["rows"][name]["abs"]["catch"],
                         sh["rows"][name]["abs"]["cost"] if sh and name in sh["rows"] else None))
        for name, cell, r0, c_real, c_adapt, catch_adapt, c_shift in rows:
            res = system.resolution(system.parse(cell) if cell not in ("-", stats.ALLOW_ALL) else frozenset(), cfg)
            w(f"| {name} ({_cell_label(cell)}) | {_pct(r0['catch'])} | {_pct(r0['loss'])} | "
              f"{_f(r0['legit_blocked'], 2)} | {_f(r0['deferred'], 2)} | {_f(r0['friction'], 2)} | "
              f"{_f(r0['deferred'] * res.unit_cost, 2)} | {_f(r0['cost'], 2)} | {_f(c_real, 2)} | {_f(c_adapt, 2)} | "
              f"{_pct(catch_adapt)} | {_f(c_shift, 2)} |")
        w("")
    w("Latency and training compute, measured on every seed with one thread while the machine ran other work (its "
      "load average is shown; numbers are comparable within a row, not across machines). Model calls: one "
      "transaction per call, median (99th percentile) in ms, and batch throughput in ms per 1,000. Decision layer: "
      "the baseline's threshold and the full stack, µs per transaction. *Full stack, one transaction*: the sum of "
      "the model's, the ensemble's and the isolation forest's single-call medians plus the full stack's decision "
      "time (feature computation, measured only in batch, excluded; the A/R variants run one model each).\n")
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
        parts = [m0.get(sig, {}).get("single_ms_p50") for sig in ("model", "ensemble", "ood")]
        e2e = (sum(parts) + (dec.get(FULL) or 0) / 1000) if all(x is not None for x in parts) else None
        w(f"| {ds} | {_f(m0.get('load'), 0)} | {_f(la.get('features'), 1)} | {one('model')} | "
          f"{_f(m0.get('model', {}).get('batch_ms_per_1000'), 1)} | {one('ensemble')} | {one('ood')} | "
          f"{_f(dec.get('-'), 2)} / {_f(dec.get(FULL), 2)} | {_f(e2e, 2)} ms | {_f(fi['base'], 1)} | "
          f"{_f(fi['members'], 1)} | {_f((fi['redteam'] or 0) + (fi['adversarial_refit'] or 0), 1)} |")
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
      "comparison: ✓ helps, ✗ hurts (significant by the t-test and every seed agreeing in sign, no multiplicity "
      "correction), · no measurable effect, ? fewer than three seeds. The conclusions and card question 10 count "
      "only each defense's primary comparisons, with Holm across all of them on every dataset. Shares (recall, value "
      "moved, alarm rates) differ in percentage points. Routine labels inherit the "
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

    w("### Release gates\n")
    w("A challenger replaces the champion only if it passes on the gate partition (the audited calibration window, "
      "never test): cost non-inferior, and scripted-playbook value moved on a red-team grid of gate frauds not worse "
      "by more than a margin, both by paired bootstrap. *Strict* promotes only when both upper bounds are within their "
      "margins; *lenient* holds only when a lower bound exceeds its margin; *clean metrics only* drops the attack "
      "check. The cost margin is the configured share of the champion's cost and the attack margin the configured "
      "points of value moved. The champion is the clean training data refitted like every challenger (the "
      "early-stopped production model is reported, never used to decide). Ground truth on the test window, with the "
      "same margins: truly worse when a paired lower bound exceeds its margin on test cost, on the gate's playbook, or "
      "on the strongest realistic attack (white-box within the realistic budget), which the gate cannot see. "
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
        w("Errors per rule over all seeds and challengers, and the per-seed difference from deploying every challenger "
          "(no gate):\n")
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
      "attacker vs the white-box bound: " + "; ".join(gaps) + ". The bound only searches the grid (finite amount "
      "fractions, piece counts and delays), so the true exposure can be larger than any number here.")
    r, s = cfg["review"], cfg["stepup"]
    w(f"- **Fixed review assumptions.** Analysts stop {r['fraud_catch']:.0%} of deferred frauds even when the fraud "
      "was shaped to look legitimate, independently across the pieces of a split, and the step-up challenge stops "
      f"{s['fraud_stop']:.0%}; neither is varied, and the review capacity is one value ({cfg['budget']:.0%} of "
      "traffic). A defense whose value comes from review inherits all three numbers.")
    p = cfg.get("datasets", {}).get("synthetic_paysim", {}).get("params", {})
    if "fraud_rate" in p:
        w(f"- **Enriched prevalence.** The PaySim-shaped data has {p['fraud_rate']:.1%} fraud against PaySim's 0.13%; "
          "the prevalence scenarios move it both ways, and cost-per-1,000 comparisons depend on it.")
    w("- **Cost constants.** The sensitivity table varies them with decisions frozen; re-tuning the systems for other "
      "constants could change the ranking. Fraud cost scales with the share of a fraud's value moved, not its "
      "amount, except in the amount-weighted sensitivity row.")
    n_s, n_c = len(cfg["seeds"]), len(cfg["confirm_seeds"])
    chance = {n: 2 * 0.5 ** n for n in (n_s + n_c, n_s, n_c)}
    w(f"- **Statistics.** Intervals condition on the seeds run ({n_s} screening, {n_c} confirmation). Every verdict "
      "also needs every seed to agree in sign, which seeds do by chance with probability 2 × 0.5^n: "
      f"{chance[n_s + n_c]:.0%} for stage 1's {n_s + n_c} seeds, {chance[n_s]:.0%} for stage 2's {n_s} and "
      f"{chance[n_c]:.0%} for stage 3's {n_c}; so few seeds cannot estimate between-seed variance. For systems with "
      "their own fitted model (adversarial training, robust features) the refit's own randomness sits outside the "
      "paired intervals except through that agreement. Resampling units are clusters (compromised terminal or "
      "customer, mule account, customer), which is coarser than independent rows but still treats the clusters as "
      "independent. The process layer uses the seed as its unit (a t-interval across seeds, its bootstrap within a "
      "seed over rows), so its intervals are wide.")
    prev = [rec["stage1"]["scenarios"]["prevalence"]["rows"].get(f, {}).get("abs", {}).get("deferred")
            for rec in ds.values() for f in system.FACTORS]
    prev = [x for x in prev if x is not None]
    w("- **Decision layer.** The block threshold is tuned on validation before, and independently of, the deferral "
      "allocation, and the abstention band's position takes one of three values (would-be allows only, half and "
      "half, would-be blocks only). The prevalence scenarios reweight frauds with every decision unchanged, so "
      "capacity is not re-applied to the reweighted traffic"
      + (f": the largest review volume among the singles under the tripled fraud rate is {max(prev):.1f} per 1,000 "
         f"against a capacity of {1000 * cfg['budget']:.0f}." if prev else "."))
    w(f"- **Development on other seeds.** The method was built and debugged on seeds 0 to 2 (and the smoke "
      f"configuration); the reported seeds ({', '.join(map(str, cfg['seeds'] + cfg['confirm_seeds']))}) were not "
      "looked at before this run, except on ULB, which is the same file on every seed.")
    w("- **Generality.** One model family and configuration (the benchmark's gradient-boosted trees); one held-out "
      "lever per dataset for the generalisation control; one review capacity; validation tunes many parameters at "
      "once (thresholds, conformal levels, the deferral split), and the test results include whatever over-tuning "
      "that causes.")
    w("- **Not tested.** Attacks on the review process itself (flooding the queue), collusion across accounts, "
      "attacks that adapt over time to retraining (only the audits experiment has a second period), and defenses not "
      "listed (rules, graph features, velocity limits).\n")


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
      + ", ".join(f"{f} {TITLE[f].lower()}" for f in system.FACTORS) + ".\n")
    w("An effect is the mean cost per 1,000 transactions with the factor on minus with it off, averaged over the "
      "other factors (negative is better); a mark needs Holm significance within its group (9 main effects, 36 "
      "pairs) and the same sign on every screening seed (~ marks a significant effect the seeds disagree on). For a "
      "pair, *alone* is one factor on with the other off, *both* both on, each against both off. A label needs a "
      "significant interaction every seed agrees on: *harmful* when both together cost significantly more than one "
      "alone although neither hurts alone (checked first); *redundant* when each factor helps alone and adding one to "
      "the other neither gains nor loses anything significant; *synergistic* when both together beat each alone.\n")
    for ds, rec in a["datasets"].items():
        s2 = rec["stage2"]
        w(f"## {_dataset_title(ds)}\n")
        if rec["attack_inert"]:
            w("No attack moves more value than the clean fraud on this dataset (the white-box bound of its grid moves "
              "no more than the clean frauds), so its attack columns say nothing about robustness.\n")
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
