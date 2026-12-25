"""Markdown tables for docs/baseline_comparison.md from experiments/results/a18-baselines/summary.json.

    $PY scripts/sprint/a18-baselines/tables.py      # writes experiments/results/a18-baselines/tables.md

SYNTHETIC PaySim-shaped data only (the shipped file and three fresh draws from the same generator).
"""

from __future__ import annotations

import json

from common import OUT

DESIGNS = ("random", "temporal", "grouped", "all")
MAIN = ("majority", "rule_drain", "rule_origin_error", "rule_dest_unchanged", "rule_e21", "heuristic_2rule",
        "heuristic_3rule", "cost_rule", "rule_scorecard", "logreg_project", "logreg_log", "tree_depth3_balanced",
        "tree_depth6_balanced", "tree_depth3_unweighted", "tree_depth6_unweighted", "random_forest", "extra_trees",
        "hgb_default", "hgb_tuned", "xgboost", "hgb_tuned_no_history", "hgb_tuned_no_balance_errors",
        "hgb_tuned_no_abs_time", "hgb_default_patience200", "hgb_tuned_patience200")


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


def f0(x):
    return "n/a" if x is None else f"{x:.0f}"


def mean_range(t, fmt=f3):
    if not t or t.get("n", 0) == 0:
        return "n/a"
    if t["n"] == 1:
        return fmt(t["mean"])
    return f"{fmt(t['mean'])} ({fmt(t['min'])}-{fmt(t['max'])})"


def ci(c, fmt=f3):
    return f"[{fmt(c[0])}, {fmt(c[1])}]" if c else "n/a"


def model_tables(s):
    lines = []
    for g in DESIGNS:
        tab = s["models"].get(g)
        if not tab:
            continue
        n = max(r["pr_auc"].get("n", 0) for r in tab.values())
        lines += [f"### Models, {g} design ({n} cell{'s' if n > 1 else ''}; mean (min-max) over cells)", "",
                  "| Model | Test PR-AUC | Cost @ val threshold | Recall @ cost | Precision @ cost | "
                  "Recall @ FPR 0.1% (test FPR) | Recall @ FPR 1% (test FPR) |", "|---|---|---|---|---|---|---|"]
        for m in MAIN:
            r = tab.get(m)
            if r is None:
                continue
            lines.append(
                f"| {m} | {mean_range(r['pr_auc'])} | {mean_range(r['cost_cost'], f0)} "
                f"| {f3(r['recall_cost']['mean'])} | {f3(r['precision_cost'].get('mean'))} "
                f"| {f3(r['recall_fpr0.001']['mean'])} ({r['fpr_fpr0.001']['mean'] * 100:.2f}%) "
                f"| {f3(r['recall_fpr0.01']['mean'])} ({r['fpr_fpr0.01']['mean'] * 100:.2f}%) |")
        lines.append("")
    return lines


def delta_tables(s):
    lines = []
    for g in DESIGNS:
        comps = s["comparisons"].get(g)
        if not comps:
            continue
        lines += [f"### Paired differences, {g} design (a - b; cost: positive = a costs more)", "",
                  "For one design the datasets are the cells, so the t-interval over cells is the dataset-level "
                  "interval (3 degrees of freedom); for `all` the last column averages a dataset's three designs "
                  "first. Sign = cells where a - b is positive / negative / zero.", "",
                  "| Family | a - b | Metric | Mean | Pooled 95% CI | Holm p (family) | t 95% CI over cells | Sign "
                  "+/-/0 | Cells with CI excluding 0 (a better / b better) | t 95% CI over datasets |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for fam, by_metric in comps.items():
            for metric in ("pr_auc", "cost_cost", "recall_fpr0.001", "recall_fpr0.01", "recall_cost"):
                for pair, r in by_metric.get(metric, {}).items():
                    p = r.get("pooled", {})
                    t = r.get("t", {})
                    ex = r.get("cells_ci_excludes_zero", {})
                    tb = r.get("t_by_dataset")
                    sg = r.get("sign", {})
                    fmt = f0 if metric.startswith("cost") else f3
                    exs = " / ".join(str(v) for v in ex.values()) if ex else "n/a"
                    sgs = f"{sg['positive']}/{sg['negative']}/{sg['zero']}" if sg else "n/a"
                    lines.append(
                        f"| {fam} | {pair} | {metric} | {fmt(p.get('mean', t.get('mean')))} | {ci(p.get('ci95'), fmt)} "
                        f"| {p.get('p_holm_in_family', float('nan')):.3g} | {ci(t.get('ci95'), fmt)} | {sgs} | {exs} | "
                        f"{ci(tb.get('ci95'), fmt) if tb else ''} |")
        lines.append("")
    return lines


def design_table(s):
    de = s.get("design_effects")
    if not de:
        return []
    lines = ["### Split design: temporal and grouped cells minus the random cell of the same dataset", "",
             "Mean over the four datasets [t 95% CI, 3 degrees of freedom]. The test sets differ between designs, so "
             "this is paired by dataset only. Cost is per test fraud (the test sets hold different numbers of frauds).",
             "", "| Model | Design | PR-AUC | Cost per test fraud | Recall @ cost | Recall @ FPR 1% |",
             "|---|---|---|---|---|---|"]
    keys = ("pr_auc", "cost_per_test_fraud", "recall_cost", "recall_fpr0.01")
    for m, by in de.items():
        for design, r in by.items():
            lines.append(f"| {m} | {design} | "
                         + " | ".join(f"{r[k]['mean']:+.3f} {ci(r[k].get('ci95'))}" for k in keys) + " |")
    return lines + [""]


def _picked(rows, key) -> str:
    counts = {}
    for r in rows:
        counts[r[key]] = counts.get(r[key], 0) + 1
    return ", ".join(f"{m} ({n})" for m, n in sorted(counts.items(), key=lambda kv: -kv[1]))


def selection_table(s):
    sel = s.get("selection", {}).get("all")
    if not sel:
        return []
    lines = ["### Which model would be selected on validation, and what it costs on test (12 cells)", "",
             "| Candidate set | Cells where validation PR-AUC and validation cost pick the same model | Mean test cost "
             "of the cost-picked minus the PR-AUC-picked model [t 95% CI over cells] | Picked by validation PR-AUC "
             "(count) | Picked by validation cost (count) |", "|---|---|---|---|---|"]
    for label, v in sel.items():
        if "cells" not in v:
            continue
        t = v["test_cost_difference_cost_minus_pr_auc_choice"]
        lines.append(f"| {label} | {v['same_choice']} of {len(v['cells'])} | {f0(t['mean'])} {ci(t.get('ci95'), f0)} "
                     f"| {_picked(v['cells'], 'by_val_pr_auc')} | {_picked(v['cells'], 'by_val_cost')} |")
    d = sel.get("test_pair_order_disagreement")
    if d:
        lines += ["", f"Over {d['pairs']} (cell, model pair) combinations of {len(d['models'])} models with both "
                  f"metrics different, the model with the higher test PR-AUC also has the higher test cost in "
                  f"{d['pr_auc_and_cost_disagree']} ({d['pr_auc_and_cost_disagree'] / max(d['pairs'], 1):.0%}).", ""]
    return lines


def scorecard_table():
    path = OUT / "scorecard_sensitivity.json"
    if not path.exists():
        return []
    sc = json.loads(path.read_text())
    lines = []
    for g, title in (("all", f"all {len(sc['cells_used'])} cells"), ("fresh_draws_only", "the fresh draws only")):
        pooled = sc["pooled_vs_hgb_tuned"].get(g)
        if not pooled:
            continue
        lines += [f"### Scorecard variants and post hoc rules against hgb_tuned, {title} (variant - hgb_tuned)", "",
                  "| Variant | PR-AUC diff [pooled 95% CI] | Cost diff [pooled 95% CI] | Cost diff t 95% CI over "
                  "datasets | Cost sign +/-/0 | Recall @ FPR 0.1% diff | Recall @ FPR 1% diff |",
                  "|---|---|---|---|---|---|---|"]
        for v, r in pooled.items():
            pa, co = r["pr_auc"]["pooled_bootstrap"], r["cost_cost"]["pooled_bootstrap"]
            sg = r["cost_cost"]["sign"]
            lines.append(
                f"| {v} | {pa['mean']:+.3f} {ci(pa['ci95'])} | {co['mean']:+.0f} {ci(co['ci95'], f0)} "
                f"| {ci(r['cost_cost']['t_over_datasets'].get('ci95'), f0)} "
                f"| {sg['positive']}/{sg['negative']}/{sg['zero']} "
                f"| {r['recall_fpr0.001']['pooled_bootstrap']['mean']:+.3f} "
                f"{ci(r['recall_fpr0.001']['pooled_bootstrap']['ci95'])} "
                f"| {r['recall_fpr0.01']['pooled_bootstrap']['mean']:+.3f} "
                f"{ci(r['recall_fpr0.01']['pooled_bootstrap']['ci95'])} |")
        lines.append("")
    return lines


def rules_addendum_tables():
    """Post hoc: the shipped model against the data-realism audit's identity rules (rules_addendum.py)."""
    path = OUT / "rules_addendum.json"
    if not path.exists():
        return []
    ra = json.loads(path.read_text())
    pooled = ra["pooled"]
    n_cells = len(ra["cells"])
    lines = [f"### POST HOC: identity rules against hgb_tuned ({n_cells} cells; rule - hgb_tuned)", "",
             "Rules: " + "; ".join(f"`{m}` = {d}" for m, d in ra["rules"].items()) + ".", "",
             "| Rule | Metric | Mean | Pooled 95% CI | Holm p (post hoc family) | t 95% CI over datasets "
             "| Sign +/- over cells |", "|---|---|---|---|---|---|---|"]
    for m, by_metric in pooled["comparisons"].items():
        for metric in ("pr_auc", "cost_cost", "recall_cost", "recall_fpr0.001", "recall_fpr0.01"):
            r = by_metric[metric]
            p, t, sg = r["pooled"], r["t_by_dataset"], r["sign"]
            fmt = f0 if metric.startswith("cost") else f3
            holm_p = p.get("p_holm_posthoc_family")
            lines.append(f"| {m} | {metric} | {fmt(p['mean'])} | {ci(p['ci95'], fmt)} "
                         f"| {'' if holm_p is None else f'{holm_p:.3g}'} | {ci(t.get('ci95'), fmt)} "
                         f"| {sg['model_minus_ref_positive']}/{sg['negative']} |")
    lines += ["", "### POST HOC: alert-matched comparison (hgb_tuned's threshold set on validation to raise as many "
              "validation alerts as the rule's top level)", "",
              "| Rule | Test frauds | Rule caught | hgb_tuned caught | Only rule | Only hgb_tuned | Exact McNemar p "
              "| Rule test alerts | hgb_tuned test alerts |", "|---|---|---|---|---|---|---|---|---|"]
    for m, r in pooled["alert_matched"].items():
        lines.append(f"| {m} | {r['frauds']} | {r['rule_caught']} | {r['reference_caught']} | {r['only_rule']} "
                     f"| {r['only_reference']} | {r['p_exact_mcnemar']:.2g} | {r['rule_test_alerts']} "
                     f"| {r['reference_test_alerts']} |")
    ev = pooled["evasion"]
    attacks = list(next(iter(ev.values())))
    lines += ["", "### POST HOC: recall under attack, identity rules against hgb_tuned (frauds pooled over cells; "
              "each at its own validation cost threshold)", "",
              "| Rule | " + " | ".join(attacks) + " |", "|---" * (len(attacks) + 1) + "|"]
    for m, r in ev.items():
        lines.append(f"| {m} | " + " | ".join(
            f"{r[a]['rule_recall']:.2f} vs {r[a]['reference_recall']:.2f} (p={r[a]['p_exact_mcnemar']:.2g})"
            for a in attacks) + " |")
    lines += ["", "Each entry: the rule's recall vs hgb_tuned's on the same attacked frauds, exact McNemar p.", ""]
    return lines


def evasion_tables(s):
    lines = []
    for g in DESIGNS:
        ev = s["evasion"].get(g)
        if not ev or not ev["recall"]:
            continue
        attacks = list(next(iter(ev["recall"].values())))
        lines += [f"### Recall under attack at each model's validation cost threshold, {g} design (frauds pooled)",
                  "", "| Model | " + " | ".join(attacks) + " |", "|---" * (len(attacks) + 1) + "|"]
        for m, r in ev["recall"].items():
            cells = []
            for a in attacks:
                t = ev["vs_reference"].get(f"{m}|{a}")
                mark = "" if t is None else (f" ({t['recall_diff']:+.2f}, p={t['p_exact']:.2g})")
                cells.append(f"{r[a]['recall']:.2f}{mark}")
            n = r[attacks[0]]["n"]
            lines.append(f"| {m} (n={n}) | " + " | ".join(cells) + " |")
        lines += ["", "In parentheses: recall difference from hgb_tuned on the same attacked frauds and the exact "
                  "McNemar p-value.", ""]
    return lines


def profile_tables(s):
    lines = []
    for g in DESIGNS:
        prof = s.get("ranking_profile", {}).get(g)
        if not prof:
            continue
        ks = [k.split("_")[-1] for k in next(iter(prof.values()))]
        lines += [f"### Expected precision of a k-alert review queue (test split, ties broken at random), {g} design",
                  "", "| Model | " + " | ".join(f"top {k}" for k in ks) + " |", "|---" * (len(ks) + 1) + "|"]
        for m, r in prof.items():
            lines.append(f"| {m} | " + " | ".join(mean_range(r[f'precision_at_{k}']) for k in ks) + " |")
        lines.append("")
    return lines


def ratio_table(s):
    sens = s.get("cost_ratio_sensitivity")
    if not sens:
        return []
    ratios = list(sens)
    models = list(next(iter(sens.values())))
    lines = ["### Cost difference from hgb_tuned at other false-negative : false-positive cost ratios (all 12 cells)",
             "", "Thresholds re-chosen on validation for each ratio. Mean difference per cell [pooled 95% CI]; "
             "in parentheses the mean difference relative to hgb_tuned's own cost.", "",
             "| Model | " + " | ".join(f"{r}:1" for r in ratios) + " |", "|---" * (len(ratios) + 1) + "|"]
    for m in models:
        row = []
        for r in ratios:
            v = sens[r].get(m)
            if v is None:
                row.append("n/a")
                continue
            p = v["pooled"]
            row.append(f"{p['mean']:+.0f} [{p['ci95'][0]:+.0f}, {p['ci95'][1]:+.0f}] "
                       f"({v['mean_relative_to_reference']:+.0%})")
        lines.append(f"| {m} | " + " | ".join(row) + " |")
    return lines + [""]


def main():
    s = json.loads((OUT / "summary.json").read_text())
    rep = s.get("reproduction", {})
    lines = ["# A18 baseline comparison: generated tables", "",
             f"_Data: {s['data']}. Generated by scripts/sprint/a18-baselines/tables.py from summary.json._", "",
             "## Reproduction of the shipped model", "", "```", json.dumps(rep, indent=1), "```", "",
             "## Cells", "", "| Cell | Rows (train/val/test) | Frauds (train/val/test) |", "|---|---|---|"]
    for n, c in s["cells"].items():
        r, f = c["rows"], c["frauds"]
        lines.append(f"| {n} | {r['train']:,} / {r['val']:,} / {r['test']:,} "
                     f"| {f['train']} / {f['val']} / {f['test']} |")
    lines.append("")
    lines += (model_tables(s) + design_table(s) + delta_tables(s) + ratio_table(s) + selection_table(s)
              + scorecard_table() + rules_addendum_tables()
              + evasion_tables(s) + profile_tables(s))
    path = OUT / "tables.md"
    path.write_text("\n".join(lines) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
