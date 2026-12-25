"""Pool the A18 cells: per model and split design, the mean of each metric over the four datasets and the paired
difference from any other model, with two intervals:

- pooled bootstrap: the mean over datasets of each dataset's paired row-bootstrap draws (covers test-row noise in
  every dataset; thresholds and training runs held at their realised values);
- t-interval over the datasets' observed differences (covers everything that varies between datasets: data, split,
  training run, validation threshold; four datasets per design, so it is wide). Pooled over all twelve cells, the
  three designs of one dataset share rows, so `t_by_dataset` first averages them: four independent replicates, and
  the all-cells pooled bootstrap (which treats cells as independent) is slightly too narrow.

Pre-specified comparisons (the mission's questions) get Holm-adjusted pooled-bootstrap p-values within their family.
Evasion: per model and attack, frauds caught pooled over the cells, with exact McNemar tests between model pairs on
the same attacked frauds.

SYNTHETIC PaySim-shaped data only. Needs the cell JSONs (experiments/results/a18-baselines/cells/) and, for the
pooled bootstrap and McNemar, the per-cell npz files in the scratch directory that run_cell.py writes.

    $PY scripts/sprint/a18-baselines/summarise.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from common import FRESH, OUT, SCRATCH, SHIPPED, SPLITS, cell_name, write_json

from fraud_detection import baselines
from fraud_detection.stats import holm, mcnemar_exact

DATASETS = (SHIPPED, *FRESH)
REF = baselines.REFERENCE
METRICS = ("pr_auc", "recall_cost", "cost_cost", "recall_fpr0.001", "recall_fpr0.01")

# The mission's questions, written down before the cells were pooled. Each tuple is (a, b): a - b.
FAMILIES = {
    "tuning": [("hgb_tuned", "hgb_default"), ("hgb_tuned_patience200", "hgb_default_patience200"),
               ("hgb_default_patience200", "hgb_default"), ("hgb_tuned_patience200", "hgb_tuned")],
    "features": [("hgb_tuned", "hgb_tuned_no_history"), ("hgb_tuned", "hgb_tuned_no_balance_errors"),
                 ("hgb_tuned", "hgb_tuned_no_abs_time")],
    "heuristics": [("hgb_tuned", "heuristic_2rule"), ("hgb_tuned", "heuristic_3rule"), ("hgb_tuned", "cost_rule"),
                   ("hgb_tuned", "rule_scorecard")],
    "families": [("hgb_tuned", "random_forest"), ("hgb_tuned", "xgboost"), ("hgb_tuned", "logreg_log"),
                 ("hgb_tuned", "extra_trees"), ("hgb_tuned", "tree_depth6_unweighted"),
                 ("hgb_tuned", "logreg_project")],
}
EVASION_MODELS = ("hgb_tuned", "hgb_default", "xgboost", "random_forest", "extra_trees", "logreg_log",
                  "logreg_project", "rule_scorecard", "tree_depth6_unweighted", "heuristic_3rule", "cost_rule",
                  "rule_dest_unchanged", "hgb_tuned_no_history")


def load_cells():
    cells = {}
    for d in DATASETS:
        for s in SPLITS:
            name = cell_name(d, s)
            path = OUT / "cells" / f"{name}.json"
            if not path.exists():
                continue
            cell = json.loads(path.read_text())
            npz = SCRATCH / f"{name}.npz"
            cell["_arrays"] = dict(np.load(npz)) if npz.exists() else None
            cells[name] = cell
    return cells


def _observed(cell, model, metric):
    m = cell["models"].get(model)
    if m is None:
        return None
    if metric == "pr_auc":
        return m["test_pr_auc"]
    q, point = metric.split("_", 1)
    return m[point][q]


def _draws(cell, a, b, metric):
    arr = cell["_arrays"]
    if arr is None or f"draw|{a}|{metric}" not in arr or f"draw|{b}|{metric}" not in arr:
        return None
    return arr[f"draw|{a}|{metric}"] - arr[f"draw|{b}|{metric}"]  # (a - ref) - (b - ref), same resampled rows


def compare(cells, names, a, b, metric):
    obs, draws, per = [], [], {}
    for n in names:
        c = cells[n]
        oa, ob = _observed(c, a, metric), _observed(c, b, metric)
        if oa is None or ob is None:
            continue
        obs.append(oa - ob)
        per[n] = oa - ob
        d = _draws(c, a, b, metric)
        if d is not None:
            draws.append(d)
    out = {"per_cell": per, "t": baselines.t_interval(obs),
           "sign": {"positive": int(sum(v > 0 for v in obs)), "negative": int(sum(v < 0 for v in obs)),
                    "zero": int(sum(v == 0 for v in obs))}}
    by_dataset = {}
    for n, v in per.items():  # the three designs of one dataset share rows: average them into one replicate
        by_dataset.setdefault(cells[n]["info"]["dataset"], []).append(v)
    if len(by_dataset) < len(per):
        out["t_by_dataset"] = baselines.t_interval([np.mean(v) for v in by_dataset.values()])
    if draws and len(draws) == len(obs):
        out["pooled"] = baselines.pooled_draws(draws)
        out["cells_ci_excludes_zero"] = {
            "a_better" if metric != "cost_cost" else "a_cheaper": int(sum(
                (np.percentile(d, 97.5) < 0) if metric == "cost_cost" else (np.percentile(d, 2.5) > 0)
                for d in draws)),
            "b_better" if metric != "cost_cost" else "b_cheaper": int(sum(
                (np.percentile(d, 2.5) > 0) if metric == "cost_cost" else (np.percentile(d, 97.5) < 0)
                for d in draws))}
    return out


def model_table(cells, names):
    models = sorted({m for n in names for m in cells[n]["models"]},
                    key=lambda m: list(baselines.REGISTRY).index(m) if m in baselines.REGISTRY else 999)
    rows = {}
    for m in models:
        r = {}
        for metric in ("pr_auc", "recall_cost", "precision_cost", "cost_cost", "recall_fpr0.001", "fpr_fpr0.001",
                       "recall_fpr0.01", "fpr_fpr0.01"):
            vals = []
            for n in names:
                cm = cells[n]["models"].get(m)
                if cm is None:
                    continue
                if metric == "pr_auc":
                    vals.append(cm["test_pr_auc"])
                else:
                    q, point = metric.split("_", 1)
                    v = cm[point][q]
                    vals.append(np.nan if v is None else v)
            r[metric] = baselines.t_interval(vals)
        r["n_iter"] = [cells[n]["models"][m].get("n_iter") for n in names if m in cells[n]["models"]]
        r["rule"] = [cells[n]["models"][m].get("rule") for n in names if m in cells[n]["models"]]
        r["fit_seconds"] = float(np.mean([cells[n]["models"][m]["fit_seconds"] for n in names
                                          if m in cells[n]["models"]]))
        rows[m] = r
    return rows


TOP_K = (10, 25, 50, 100, 200)
PROFILE_MODELS = ("hgb_tuned", "xgboost", "random_forest", "rule_scorecard", "heuristic_3rule", "cost_rule",
                  "logreg_log", "hgb_default")


def expected_precision_at_k(y, s, k: int) -> float:
    """Expected share of frauds among the k highest-scored rows when ties at the cut are broken at random (a review
    queue of k alerts). Coarse scores (rules, scorecards) have large tie blocks, so a plain sort would be arbitrary."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    k = min(k, len(s))
    kth = np.sort(s)[::-1][k - 1]
    above = s > kth
    tie = s == kth
    need = k - int(above.sum())
    tp = (y[above] == 1).sum() + need * (y[tie] == 1).mean()
    return float(tp / k)


def ranking_profile(cells, names):
    """Descriptive, test split only (no operating point is chosen from it): precision of a k-alert review queue."""
    out = {}
    for m in PROFILE_MODELS:
        vals = {k: [] for k in TOP_K}
        for n in names:
            arr = cells[n]["_arrays"]
            if arr is None or f"test|{m}" not in arr:
                continue
            for k in TOP_K:
                vals[k].append(expected_precision_at_k(arr["y_test"], arr[f"test|{m}"], k))
        if vals[TOP_K[0]]:
            out[m] = {f"precision_at_{k}": baselines.t_interval(v) for k, v in vals.items()}
    return out


RATIOS = (2.0, 5.0, 10.0, 25.0, 50.0, 100.0)
RATIO_MODELS = ("rule_scorecard", "xgboost", "random_forest", "hgb_default", "heuristic_3rule", "logreg_log")


def cost_ratio_sensitivity(cells, names, n_boot: int = 500):
    """The comparison at other false-negative : false-positive cost ratios. For each ratio every model's threshold is
    re-chosen on validation (stored scores); test cost difference from hgb_tuned, paired row bootstrap per cell,
    pooled over cells. The cost rule is left out: its rule was searched at 10:1."""
    out = {}
    for r in RATIOS:
        per_model = {m: {"obs": [], "draws": [], "rel": []} for m in RATIO_MODELS}
        for n in names:
            arr = cells[n]["_arrays"]
            if arr is None:
                continue
            y_va, y_te = arr["y_val"], arr["y_test"]
            models = [m for m in (REF, *RATIO_MODELS) if f"test|{m}" in arr]
            thr = {m: {"cost": baselines.cost_threshold(y_va, arr[f"val|{m}"], c_fn=r)[0]} for m in models}
            boot = baselines.paired_bootstrap(y_te, {m: arr[f"test|{m}"] for m in models}, thr, n_boot=n_boot,
                                              seed=int(r * 1000) + 7919 * names.index(n), c_fn=r)
            ref_cost = boot["observed"][REF]["cost_cost"]
            for m in models:
                if m == REF:
                    continue
                d = boot["delta"][m]["cost_cost"]
                per_model[m]["obs"].append(d["observed"])
                per_model[m]["draws"].append(d["draws"])
                per_model[m]["rel"].append(d["observed"] / ref_cost if ref_cost else np.nan)
        out[f"{r:g}"] = {m: {"t": baselines.t_interval(v["obs"]), "pooled": baselines.pooled_draws(v["draws"]),
                             "mean_relative_to_reference": float(np.nanmean(v["rel"]))}
                         for m, v in per_model.items() if v["draws"]}
    return out


CANDIDATE_SETS = {
    "project": ("logreg_project", "random_forest", "hgb_tuned"),  # what train.py trains here (xgboost cannot load)
    "project_with_xgboost": ("logreg_project", "random_forest", "hgb_tuned", "xgboost"),
    "every_baseline": None,
}


def selection_by_criterion(cells, names):
    """Which model would be chosen on VALIDATION by PR-AUC (train.py:157) and which by validation cost at the model's
    own validation threshold (the deployed objective), and what each choice costs on test. Also: how often the two
    metrics order a pair of models differently on test."""
    out = {}
    for label, cand in CANDIDATE_SETS.items():
        rows = []
        for n in names:
            ms = {m: v for m, v in cells[n]["models"].items() if cand is None or m in cand}
            by_pr = max(ms, key=lambda m: ms[m]["val_pr_auc"])
            by_cost = min(ms, key=lambda m: (ms[m]["val_cost"], -ms[m]["val_pr_auc"]))
            best_test = min(ms, key=lambda m: ms[m]["cost"]["cost"])
            rows.append({"cell": n, "by_val_pr_auc": by_pr, "by_val_cost": by_cost,
                         "test_cost_by_val_pr_auc": ms[by_pr]["cost"]["cost"],
                         "test_cost_by_val_cost": ms[by_cost]["cost"]["cost"],
                         "test_cost_oracle": ms[best_test]["cost"]["cost"], "oracle": best_test})
        diff = [r["test_cost_by_val_cost"] - r["test_cost_by_val_pr_auc"] for r in rows]
        out[label] = {"cells": rows, "test_cost_difference_cost_minus_pr_auc_choice": baselines.t_interval(diff),
                      "same_choice": int(sum(r["by_val_pr_auc"] == r["by_val_cost"] for r in rows))}
    pairs = disagree = 0
    main = [m for m in ("rule_scorecard", "random_forest", "xgboost", "hgb_default", "hgb_tuned", "logreg_log",
                        "heuristic_3rule", "tree_depth6_unweighted", "hgb_tuned_no_history")]
    for n in names:
        ms = cells[n]["models"]
        for i, a in enumerate(main):
            for b in main[i + 1:]:
                if a in ms and b in ms:
                    dpr = ms[a]["test_pr_auc"] - ms[b]["test_pr_auc"]
                    dc = ms[a]["cost"]["cost"] - ms[b]["cost"]["cost"]
                    if dpr != 0 and dc != 0:
                        pairs += 1
                        disagree += int((dpr > 0) == (dc > 0))  # higher PR-AUC but also higher cost
    out["test_pair_order_disagreement"] = {"pairs": pairs, "pr_auc_and_cost_disagree": disagree,
                                           "models": main}
    return out


DESIGN_MODELS = ("hgb_tuned", "hgb_default", "xgboost", "random_forest", "rule_scorecard", "hgb_tuned_no_history",
                 "heuristic_3rule")


def design_effects(cells):
    """Does the split design change the level of the metrics? Per model, the temporal and grouped cells minus the
    random cell of the same dataset (same rows overall, different test sets, so this is paired by dataset only), with
    a t-interval over the four datasets. An AUD-08-style inflation of the random split would show as negative
    PR-AUC differences."""
    out = {}
    for m in DESIGN_MODELS:
        out[m] = {}
        for design in ("temporal", "grouped"):
            out[m][f"{design}-random"] = {}
            for metric in ("pr_auc", "cost_cost", "recall_cost", "recall_fpr0.01"):
                diffs = []
                for d in DATASETS:
                    a, b = cells.get(cell_name(d, design)), cells.get(cell_name(d, "random"))
                    if a is None or b is None or m not in a["models"] or m not in b["models"]:
                        continue
                    va, vb = _observed(a, m, metric), _observed(b, m, metric)
                    if metric == "cost_cost":  # test sets differ in size and fraud count: cost per test fraud
                        va, vb = va / a["info"]["frauds"]["test"], vb / b["info"]["frauds"]["test"]
                    diffs.append(va - vb)
                out[m][f"{design}-random"]["cost_per_test_fraud" if metric == "cost_cost" else metric] = \
                    baselines.t_interval(diffs)
    return out


def evasion(cells, names):
    """Recall under each attack, frauds pooled over the cells (counts from the cell JSONs, so this part needs no
    score arrays), the per-cell recalls, and exact McNemar tests against the shipped configuration on the same
    attacked frauds (per-fraud outcomes from the score arrays; only when every cell has them)."""
    attacks = [a for a in cells[names[0]]["attacks"]]
    out, per_cell = {}, {}
    for m in EVASION_MODELS:
        if not all(m in cells[n]["attacks"][a] for n in names for a in attacks):
            continue
        out[m], per_cell[m] = {}, {}
        for att in attacks:
            caught = sum(cells[n]["attacks"][att][m]["caught"] for n in names)
            n_all = sum(cells[n]["attacks"][att]["n"] for n in names)
            out[m][att] = {"caught": int(caught), "n": int(n_all), "recall": caught / n_all}
            per_cell[m][att] = baselines.t_interval([cells[n]["attacks"][att][m]["recall"] for n in names])
    # how much recall each model LOSES under the attack, per cell (a model that catches little to begin with has
    # little to lose, so the loss is read next to the clean recall)
    drop = {}
    for m in out:
        drop[m] = {}
        for att in attacks:
            if att == "clean":
                continue
            d = [cells[n]["attacks"][att][m]["recall"] - cells[n]["attacks"]["clean"][m]["recall"] for n in names]
            dr = [x - (cells[n]["attacks"][att][REF]["recall"] - cells[n]["attacks"]["clean"][REF]["recall"])
                  for x, n in zip(d, names, strict=True)]
            drop[m][att] = {"change": baselines.t_interval(d), "change_minus_reference": baselines.t_interval(dr)}
    # paired McNemar between the shipped model and each other model on the same attacked frauds
    tests = {}
    have_arrays = all(cells[n]["_arrays"] is not None for n in names)
    for m in EVASION_MODELS:
        if m == REF or m not in out or not have_arrays:
            continue
        for att in attacks:
            a_all, b_all = [], []
            for n in names:
                arr = cells[n]["_arrays"]
                a_all.append(arr[f"caught|{REF}|{att}"]); b_all.append(arr[f"caught|{m}|{att}"])
            a, b = np.concatenate(a_all), np.concatenate(b_all)
            only_m, only_ref = int((b & ~a).sum()), int((a & ~b).sum())
            tests[f"{m}|{att}"] = {"only_model": only_m, "only_reference": only_ref,
                                   "recall_diff": float(b.mean() - a.mean()),
                                   "p_exact": mcnemar_exact(only_m, only_ref)}
    return {"recall": out, "recall_per_cell": per_cell, "recall_change_under_attack": drop, "vs_reference": tests,
            "paired_tests_available": have_arrays}


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true", help="skip the cost-ratio bootstrap (for checking the script)")
    p.add_argument("--out", default=str(OUT / "summary.json"))
    a = p.parse_args()
    cells = load_cells()
    if not cells:
        raise SystemExit("no cells; run run_all.sh first")
    groups = {s: [cell_name(d, s) for d in DATASETS if cell_name(d, s) in cells] for s in SPLITS}
    groups["all"] = [n for s in SPLITS for n in groups[s]]
    summary = {"data": "synthetic PaySim-shaped (fraud_detection.synth): shipped file (42) and fresh draws "
                       f"{list(FRESH)}", "cells": {n: {k: cells[n]["info"][k] for k in ("rows", "frauds")}
                                                     for n in groups["all"]},
               "reproduction": {}, "models": {}, "comparisons": {}, "evasion": {}}
    ship = cells.get(cell_name(SHIPPED, "random"))
    if ship:
        m = ship["models"][REF]
        summary["reproduction"] = {"cell": "d42_random", "test_pr_auc": m["test_pr_auc"],
                                   "threshold": m["thresholds"]["cost"], "recall": m["cost"]["recall"],
                                   "precision": m["cost"]["precision"], "n_iter": m.get("n_iter"),
                                   "small_amounts_recall": ship["attacks"]["small_amounts"][REF]["recall"],
                                   "expected": "models/test_metrics.json hist_gradient_boosting: PR-AUC 0.8887, "
                                               "threshold 0.6053, recall 0.9138; robustness.json small_amounts 0.2241"}
    for g, names in groups.items():
        if not names:
            continue
        summary["models"][g] = model_table(cells, names)
        comps = {}
        for fam, pairs in FAMILIES.items():
            for metric in METRICS:
                res = {f"{a}-{b}": compare(cells, names, a, b, metric) for a, b in pairs}
                ps = [r.get("pooled", {}).get("p_two_sided", np.nan) for r in res.values()]
                finite = [i for i, p in enumerate(ps) if np.isfinite(p)]
                if finite:
                    adj = holm([ps[i] for i in finite])
                    for i, pa in zip(finite, adj, strict=True):
                        list(res.values())[i]["pooled"]["p_holm_in_family"] = float(pa)
                comps.setdefault(fam, {})[metric] = res
        summary["comparisons"][g] = comps
        summary["evasion"][g] = evasion(cells, names)
        summary.setdefault("ranking_profile", {})[g] = ranking_profile(cells, names)
        summary.setdefault("selection", {})[g] = selection_by_criterion(cells, names)
        if g == "all" and not a.quick and all(cells[n]["_arrays"] is not None for n in names):
            summary["cost_ratio_sensitivity"] = cost_ratio_sensitivity(cells, names)
    summary["design_effects"] = design_effects(cells)
    summary["score_arrays"] = {n: cells[n]["_arrays"] is not None for n in groups["all"]}
    path = write_json(Path(a.out), summary)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
