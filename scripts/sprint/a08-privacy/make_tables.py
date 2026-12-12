"""Turn the JSON results of the a08-privacy study into the markdown tables quoted in docs/privacy_deep_audit.md.

    $PY scripts/sprint/a08-privacy/make_tables.py     -> experiments/results/a08-privacy/tables.md

Reads only experiments/results/a08-privacy/*.json; trains and scores nothing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mi_lib as L  # noqa: E402

R = L.RESULTS


def load(name):
    path = R / name
    return json.loads(path.read_text()) if path.exists() else None


def pct(x, digits=1):
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def ci(entry, key, as_pct=False):
    p, c = entry["point"][key], entry.get("ci95", {}).get(key)
    f = (lambda v: pct(v)) if as_pct else (lambda v: f"{v:.3f}")
    return f(p) + (f" [{f(c[0])}, {f(c[1])}]" if c else "")


def attack_row(label, e):
    return (f"| {label} | {ci(e, 'auc')} | {ci(e, 'tpr@0.001', True)} | {ci(e, 'tpr@0.01', True)} | "
            f"{ci(e, 'tpr@0.05', True)} |")


HEAD = ["| Attack | AUC | TPR at 0.1% FPR | TPR at 1% FPR | TPR at 5% FPR |", "|---|---|---|---|---|"]
NAMES = {"lr": "logistic regression", "rf": "random forest", "hgb": "booster (served recipe)"}


def main_tables(out):
    d = load("worlds_main.json")
    if not d:
        return
    out += ["## Main suite: 40 attacker worlds, pooled", "",
            f"Worlds: {len(d['worlds']) - 1} fresh draws + the shipped world 42 (reported separately). "
            f"Bootstrap: {d['n_boot']} replicates over worlds, then rows.", ""]
    for cname in ("fraud", "legit"):
        for v, label in NAMES.items():
            b = d["variants"][v][cname]
            out += [f"### {label}, {cname} rows ({b['n_member']} member / {b['n_non']} non-member instances)", ""]
            out += HEAD + [attack_row(k, e) for k, e in b["attacks"].items()] + [""]
            pw = {k: e["per_world_auc"] for k, e in b["attacks"].items() if "per_world_auc" in e}
            out += ["Per-world AUC: " + "; ".join(
                f"{k} mean {p['mean']:.3f}, sd {p['sd']:.3f}, range {p['min']:.3f} to {p['max']:.3f}, "
                f"{pct(p['share_above_0.5'], 0)} of worlds above 0.5" for k, p in pw.items()), ""]
            cal = {k: e["calibrated_thresholds"] for k, e in b["attacks"].items() if "calibrated_thresholds" in e}
            if cal:
                out += ["Thresholds chosen on other worlds (5 folds), applied to held-out worlds:", "",
                        "| Attack | Target FPR | Realized FPR | TPR | False / true positives |",
                        "|---|---|---|---|---|"]
                for k, c in cal.items():
                    for t, r in c.items():
                        out.append(f"| {k} | {pct(float(t.split('_')[-1]))} | {pct(r['realized_fpr'], 2)} | "
                                   f"{pct(r['tpr'])} | {r['false_positives']} / {r['true_positives']} |")
                out.append("")
            if "placebo_validation_vs_test" in b:
                out += ["Placebo (validation rows as 'members' against test rows; both are non-members): "
                        + "; ".join(f"{k} AUC {ci(e, 'auc')}" for k, e in b["placebo_validation_vs_test"].items()), ""]
            if "early_stopping_holdout" in b:
                out += ["Early-stopping hold-out (in the training split, in no tree):", "",
                        "| Attack | Members | AUC | TPR at 1% FPR |", "|---|---|---|---|"]
                for k, e in b["early_stopping_holdout"].items():
                    for which, r in e.items():
                        out.append(f"| {k} | {which.replace('_', ' ')} ({r['point']['n_member']}) | {ci(r, 'auc')} | "
                                   f"{ci(r, 'tpr@0.01', True)} |")
                out.append("")
            if "by_difficulty" in b:
                bd = b["by_difficulty"]
                out += [f"By difficulty (hard = shadow models that never saw the row give it mean phi < 0, i.e. would "
                        f"miss it; {pct(bd['share_hard'])} of fraud instances; "
                        f"{pct(bd['share_hard_among_members_flagged_at_1pct_fpr'])} of the members LiRA flags at 1% "
                        "FPR are hard):", "", "| Group | Attack | n member / non | AUC | TPR at 1% FPR |",
                        "|---|---|---|---|---|"]
                for g in ("hard", "easy"):
                    for k, r in bd[g].items():
                        out.append(f"| {g} | {k} | {r['point']['n_member']} / {r['point']['n_non']} | {ci(r, 'auc')} | "
                                   f"{ci(r, 'tpr@0.01', True)} |")
                out.append("")
            if "shipped_world_42" in b:
                out += ["Shipped artifacts (world 42), attacked with the 40 fresh-draw shadow models "
                        "(row bootstrap, one model):", "",
                        "| Attack | vs validation+test: n, AUC, TPR at 5% FPR | vs test only: n, AUC |",
                        "|---|---|---|"]
                for k, e in b["shipped_world_42"].items():
                    a, t = e["train_vs_val_and_test"], e["train_vs_test_only"]
                    out.append(f"| {k} | {a['point']['n_member']} / {a['point']['n_non']}, {ci(a, 'auc')}, "
                               f"{ci(a, 'tpr@0.05', True)} | {t['point']['n_member']} / {t['point']['n_non']}, "
                               f"{ci(t, 'auc')} |")
                out.append("")
    out += ["## Overfitting (main suite, mean over 40 attacker worlds; sd in brackets)", "",
            "| Model | PR-AUC (non-members) | Loss member frauds | Loss non-member frauds | Loss member legit | "
            "Loss non-member legit | Loss all members | Loss all non-members | Trees |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in d["overfitting"]:
        def ms(k, r=r):
            return f"{r[k]['mean']:.4f} ({r[k]['sd']:.4f})" if k in r else "n/a"
        out.append(f"| {r['variant']} | {ms('pr_auc')} | {ms('loss_member_fraud')} | {ms('loss_non_fraud')} | "
                   f"{ms('loss_member_legit')} | {ms('loss_non_legit')} | {ms('loss_member_all')} | "
                   f"{ms('loss_non_all')} | {r['n_iter_mean']:.0f} ({r['n_iter_min']} to {r['n_iter_max']}) |")
    out.append("")
    co = d.get("coarsening")
    if co:
        out += ["## Output coarsening (main suite, fraud rows unless stated)", "",
                "| Model | Exposed output | Distinct values (fraud rows) | Loss threshold AUC | LiRA AUC | "
                "LiRA TPR at 1% FPR | LiRA AUC, legit rows |", "|---|---|---|---|---|---|---|"]
        for m in ("rf", "hgb"):
            for vname, e in co[m].items():
                f, g = e["fraud"], e["legit"]
                out.append(f"| {m} | {vname} | {f['distinct_values']} | {ci(f['loss_global'], 'auc')} | "
                           f"{ci(f['lira_offline'], 'auc')} | {ci(f['lira_offline'], 'tpr@0.01', True)} | "
                           f"{ci(g['lira_offline'], 'auc')} |")
        out.append("")
        u = co["utility_pr_auc_on_non_members"]
        out += ["PR-AUC change from coarsening (per world, coarse minus full precision): "
                + "; ".join(f"{m} {k}: mean {v['mean']:+.4f} (sd {v['sd']:.4f}, range {v['min']:+.4f} to "
                            f"{v['max']:+.4f})" for m in u for k, v in u[m].items() if isinstance(v, dict)), ""]


def suite_tables(out, suite, title):
    d = load(f"worlds_{suite}.json")
    if not d:
        return
    out += [f"## {title}", "", f"Worlds: {d['worlds']}.", "",
            "| Variant | Fit rows | Trees | PR-AUC | Loss member / non-member frauds | Loss threshold AUC (frauds) | "
            "LiRA AUC (frauds) | LiRA TPR at 1% FPR | LiRA TPR at 5% FPR | LiRA AUC (legit) |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    over = {r["variant"]: r for r in d["overfitting"] + d.get("overfitting_baseline_same_worlds", [])}

    def row(name, block, tag=""):
        o = over[name]
        f, g = block["fraud"]["attacks"], block["legit"]["attacks"]
        return (f"| {name}{tag} | {o['n_fit_mean']:.0f} | {o['n_iter_mean']:.0f} | {o['pr_auc']['mean']:.3f} "
                f"({o['pr_auc']['sd']:.3f}) | {o['loss_member_fraud']['mean']:.3f} / "
                f"{o['loss_non_fraud']['mean']:.3f} | "
                f"{ci(f['loss_global'], 'auc')} | {ci(f['lira_offline'], 'auc')} | "
                f"{ci(f['lira_offline'], 'tpr@0.01', True)} | {ci(f['lira_offline'], 'tpr@0.05', True)} | "
                f"{ci(g['lira_offline'], 'auc')} |")

    for name, block in d.get("baseline_same_worlds", {}).items():
        out.append(row(name, block, " (baseline, same worlds)"))
    for name, block in d["variants"].items():
        out.append(row(name, block))
    out += ["", "Paired difference to the baseline on the same worlds (variant minus baseline; bootstrap over worlds). "
            "The attack columns are differences of POOLED statistics (every world on one ROC), not means of per-world "
            "differences; the PR-AUC column is the mean per-world difference:",
            "", "| Variant | Baseline | Delta loss-threshold AUC | Delta LiRA AUC | Delta LiRA TPR at 5% FPR | "
            "Delta PR-AUC | Worlds with higher PR-AUC |", "|---|---|---|---|---|---|---|"]
    for name, p in d.get("paired_vs_baseline", {}).items():
        a = p["attack_delta_fraud"]

        def dl(e):
            return f"{e['point']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]"
        u = p["pr_auc_delta"]
        out.append(f"| {name} | {p['baseline']} | {dl(a['loss_global']['auc'])} | {dl(a['lira_offline']['auc'])} | "
                   f"{dl(a['lira_offline']['tpr@0.05'])} | {u['mean']:+.3f} [{u['ci95'][0]:+.3f}, "
                   f"{u['ci95'][1]:+.3f}] | {u['worlds_better']} / {u['n_worlds']} |")
    out.append("")


def mismatch_table(out):
    d = load("worlds_mitig.json")
    if not d or "shadow_mismatch" not in d:
        return
    out += ["## Does the attacker need the exact recipe? (offline LiRA, fraud rows, 10 worlds)", "",
            "| Target | Shadow models | AUC | TPR at 1% FPR | TPR at 5% FPR |", "|---|---|---|---|---|"]
    for target, block in d["shadow_mismatch"].items():
        for label, e in block.items():
            out.append(f"| {target} | {label} | {ci(e, 'auc')} | {ci(e, 'tpr@0.01', True)} | "
                       f"{ci(e, 'tpr@0.05', True)} |")
    out.append("")


def lira_table(out):
    d = load("lira_online.json")
    if not d:
        return
    out += ["## Online LiRA (attacker holds the candidate pool)", "", f"Pools: {d['pools']}. {d['design']}.", ""]
    for kind, block in d["kinds"].items():
        for cname in ("fraud", "legit"):
            b = block[cname]
            out += [f"### {kind}, {cname} rows ({b['n_member']} member / {b['n_non']} non-member instances)", "",
                    "| Attack | AUC | interval (cluster = model) | interval (cluster = row) | TPR at 0.1% FPR | "
                    "TPR at 1% FPR | per-pool AUC |", "|---|---|---|---|---|---|---|"]
            for k, e in b["attacks"].items():
                cm, cr = e["ci95_cluster_model"], e["ci95_cluster_row"]
                out.append(
                    f"| {k} | {e['point']['auc']:.3f} | [{cm['auc'][0]:.3f}, {cm['auc'][1]:.3f}] | "
                    f"[{cr['auc'][0]:.3f}, {cr['auc'][1]:.3f}] | {pct(e['point']['tpr@0.001'])} "
                    f"[{pct(cr['tpr@0.001'][0])}, {pct(cr['tpr@0.001'][1])}] | {pct(e['point']['tpr@0.01'])} "
                    f"[{pct(cr['tpr@0.01'][0])}, {pct(cr['tpr@0.01'][1])}] | "
                    + ", ".join(f"{v:.3f}" for v in e["per_pool_auc"].values()) + " |")
            out.append("")
            if "early_stopping_holdout_lira_online_auc" in b:
                out += [f"Early-stopping hold-out, online LiRA AUC: {b['early_stopping_holdout_lira_online_auc']}", ""]


def post_verification_tables(out):
    d = load("post_verification.json")
    if not d:
        return
    out += ["## Checks added after independent verification (post_verification.py)", ""]
    h = d["hardening_pooled_vs_per_world"]
    pw, pool, dd = h["per_world_mean_auc"], h["pooled_auc"], h["per_world_difference_hardened_minus_served"]
    out += ["### Hardened booster against the served recipe, offline LiRA AUC on frauds, ten worlds", "",
            "| Statistic | Hardened | Served | Difference |", "|---|---|---|---|",
            f"| Pooled AUC (all worlds on one ROC) | {pool['hardened']:.3f} | {pool['served']:.3f} | "
            f"{pool['stored_paired_delta']:+.3f} [{pool['stored_ci95'][0]:+.3f}, {pool['stored_ci95'][1]:+.3f}] |",
            f"| Mean of per-world AUCs | {pw['hardened']:.3f} | {pw['served']:.3f} | {dd['mean']:+.3f} "
            f"[{dd['ci95_bootstrap_over_worlds'][0]:+.3f}, {dd['ci95_bootstrap_over_worlds'][1]:+.3f}], higher in "
            f"{dd['worlds_higher']} of {h['n_worlds']} worlds (range {dd['min']:+.3f} to {dd['max']:+.3f}) |", "",
            f"Served recipe run for 400 trees without early stopping: mean per-world AUC {pw['trees_400']:.3f}, "
            f"which is {pct(h['share_of_per_world_gap_reproduced_by_400_trees'], 0)} of the per-world gap between "
            "hardened and served.", ""]
    out += ["### Four shadow models against 39, like for like (fraud rows, 40 worlds)", "",
            "| Model | Shadows, standard deviation | AUC | TPR at 1% FPR |", "|---|---|---|---|"]
    for m, r in d["four_shadows_like_for_like"].items():
        for label, key in (("39, per example", "39_shadows_per_example_sd"), ("39, pooled", "39_shadows_pooled_sd"),
                           ("4, pooled", "4_shadows_pooled_sd")):
            e = r[key]
            out.append(f"| {NAMES[m]} | {label} | {e['auc']['point']:.3f} [{e['auc']['ci95'][0]:.3f}, "
                       f"{e['auc']['ci95'][1]:.3f}] | {pct(e['tpr@0.01']['point'])} [{pct(e['tpr@0.01']['ci95'][0])}, "
                       f"{pct(e['tpr@0.01']['ci95'][1])}] |")
    b = d["better_draws_leakier_booster"]
    out += ["", f"### Booster, Spearman correlations across {b['n_worlds']} worlds", "",
            "| Pair | Spearman | p |", "|---|---|---|"]
    out += [f"| {k.replace('~', ' and ')} | {v['spearman']:.2f} | "
            f"{'< 1e-6' if v['p'] < 1e-6 else format(v['p'], '.2g')} |" for k, v in b.items() if isinstance(v, dict)]
    out.append("")
    lg = d.get("legitimate_rows_by_difficulty_study_sample")
    if lg:
        out += ["### Legitimate rows by difficulty, on the study's own sample "
                f"({lg['sampled_legitimate_rows_per_world']} random legitimate rows per world, 40 worlds)", "",
                f"Definition: {lg['definition']}. Early-stopping hold-out rows excluded. Two-stage bootstrap.", "",
                "| Model | Group | Share of legitimate instances | Worlds with such rows | n member / non | "
                "Loss threshold AUC | Offline LiRA AUC |", "|---|---|---|---|---|---|---|"]
        for m, r in lg["models"].items():
            for g in ("hard", "easy"):
                e = r[g]
                share = r["share_hard"] if g == "hard" else 1 - r["share_hard"]
                out.append(f"| {NAMES[m]} | {g} | {pct(share, 2)} | {e['worlds_with_such_rows']} | "
                           f"{e['lira_offline']['point']['n_member']} / {e['lira_offline']['point']['n_non']} | "
                           f"{ci(e['loss_global'], 'auc')} | {ci(e['lira_offline'], 'auc')} |")
        out.append("")
    a = load("api_log_review.json")
    if a and "step_amount_uniqueness_by_ledger_size" in a:
        c = a["linkage_step_amount_by_class"]
        out += ["### Request log: what the linkage rate is a rate of", "",
                f"Ledger: {a['ledger']['rows']} rows over {a['ledger']['steps']} steps "
                f"({a['ledger']['rows_per_step_mean']} per step), amounts to {a['ledger']['amount_decimals_max']} "
                f"decimals. Rows scored: {a['sample_scored']['frauds']} frauds and "
                f"{a['sample_scored']['legitimate']} legitimate rows. Matching exactly one ledger row on (step, "
                f"amount): {pct(c['fraud_rows_matching_exactly_one_ledger_row'])} of the fraud rows, "
                f"{pct(c['legitimate_rows_matching_exactly_one_ledger_row'])} of the legitimate rows.", "",
                "| Ledger | Rows | Rows per step | Share of rows unique on (step, amount) |", "|---|---|---|---|"]
        out += [f"| {r['source']} | {r['rows']} | {r['rows_per_step']} | {pct(r['share_unique_on_step_amount'])} |"
                for r in a["step_amount_uniqueness_by_ledger_size"]]
        out.append("")


def main():
    out = ["# a08-privacy result tables", "",
           "Generated by scripts/sprint/a08-privacy/make_tables.py from the JSON files in this directory. Synthetic "
           "PaySim-shaped data. Intervals are 95%.", "",
           "Attack names: `loss_global` one threshold on the loss; `confidence_no_label` one threshold without the "
           "label; `lira_offline` offline LiRA with 39 shadow models and a per-example standard deviation; "
           "`lira_offline_gsd` the same with one pooled standard deviation (`difficulty_offset` ranks rows "
           "identically); `lira_offline_4sh` four shadow models AND a pooled standard deviation, so its like-for-like "
           "partner is `lira_offline_gsd`; `shadow_classifier` an attack model on (phi, features).", ""]
    main_tables(out)
    suite_tables(out, "size", "Training-set size (10% and 50% of the training split)")
    suite_tables(out, "mitig", "Regularisation and early stopping")
    mismatch_table(out)
    suite_tables(out, "weights", "Without class weights")
    suite_tables(out, "hard", "Adversarial training and bootstrap-ensemble members")
    suite_tables(out, "api", "Lone-transaction scoring (no account history, as /predict scores one row)")
    lira_table(out)
    post_verification_tables(out)
    (R / "tables.md").write_text("\n".join(out) + "\n")
    print("wrote", R / "tables.md", len(out), "lines")


if __name__ == "__main__":
    main()
