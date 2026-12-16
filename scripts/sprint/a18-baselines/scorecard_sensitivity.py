"""How much does the red-flag scorecard owe to constants that match the generator, and does a rule the registry did
not contain do better?

Part 1 (constants). `half_or_more` (amount >= 0.5 * oldbalanceOrg) uses the lower end of the generator's
partial-drain range (`synth.py:152`: U(0.5, 0.95)), so a rule writer who had not read the generator might have picked
another fraction. The scorecard is refitted on every cell (SYNTHETIC data, same splits as run_cell.py) with that
predicate removed, with other cuts (0.25, 0.75, 0.9), without the round-number amount cuts, and without the
destination-ledger flags.

Part 2 (POST HOC, not part of the pre-specified registry). The data-realism audit (docs/data_realism_audit.md,
DR-01) found, by looking at the whole shipped file, that "the destination was funded and its balance did not move"
fires on 58% of its frauds and on no legitimate row. Three variants use it: the identity alone as a rule
(`posthoc_identity`), a two-rule ladder (`posthoc_ladder`: the identity scores 1, the registry's three-flag rule
scores 0.5) and the scorecard with the two extra flags (`posthoc_scorecard_plus_identity`). They are labelled post
hoc because the identity was discovered with the shipped file's test rows in view; on the fresh draws (2001-2003) it
is an out-of-sample rule.

Each variant is compared with the shipped configuration's stored scores (paired row bootstrap of the test split,
thresholds chosen on validation). Needs the per-cell npz files run_cell.py writes.

    $PY scripts/sprint/a18-baselines/scorecard_sensitivity.py
"""

from __future__ import annotations

import json
import time

import numpy as np
from common import FRESH, OUT, SCRATCH, SHIPPED, SPLITS, cell_name, load_cell, write_json
from sklearn.metrics import average_precision_score

from fraud_detection import baselines
from fraud_detection.features import engineer, to_matrix

BASE = tuple(baselines.PREDICATES)


def _share_at_least(c: float):
    def flag(X):
        old = baselines._col(X, "oldbalanceOrg")
        return (old > 0) & (baselines._col(X, "amount") >= c * old)
    return flag


def _dest_funded(X):
    return baselines._col(X, "oldbalanceDest") > baselines.CENT


def _funded_dest_unchanged(X):
    return _dest_funded(X) & baselines.PREDICATES["dest_unchanged"](X)


# extra predicates for this script only (registered after BASE was read, so the registry's scorecard is unchanged)
for cut in (0.25, 0.75, 0.9):
    baselines.PREDICATES[f"share_ge_{cut}"] = _share_at_least(cut)
baselines.PREDICATES["dest_funded"] = _dest_funded
baselines.PREDICATES["funded_dest_unchanged"] = _funded_dest_unchanged


class Ladder(baselines._Fixed):
    """Post hoc two-rule ladder: 1.0 when the destination was funded and did not move, 0.5 when the registry's
    three-flag rule fires in full (transfer or cash-out, at least half the balance, destination unchanged, origin's
    books balance), else 0. A threshold on the three levels is chosen on validation like any score."""

    def _score(self, X):
        p = baselines.PREDICATES
        h3 = p["out_type"](X) & p["half_or_more"](X) & p["dest_unchanged"](X) & p["origin_consistent"](X)
        return np.maximum(_funded_dest_unchanged(X).astype(float), 0.5 * h3)


SCORECARDS = {
    "rule_scorecard": BASE,
    "no_half_or_more": tuple(n for n in BASE if n != "half_or_more"),
    "share_0.25": tuple("share_ge_0.25" if n == "half_or_more" else n for n in BASE),
    "share_0.75": tuple("share_ge_0.75" if n == "half_or_more" else n for n in BASE),
    "share_0.9": tuple("share_ge_0.9" if n == "half_or_more" else n for n in BASE),
    "no_amount_cuts": tuple(n for n in BASE if not n.startswith("amount_ge_")),
    "no_dest_flags": tuple(n for n in BASE if n not in ("dest_unchanged", "dest_error")),
    "posthoc_scorecard_plus_identity": (*BASE, "dest_funded", "funded_dest_unchanged"),
}
FIXED = {
    "posthoc_identity": lambda: baselines.RuleCount(rules=("funded_dest_unchanged",)),
    "posthoc_ladder": Ladder,
}
VARIANTS = (*SCORECARDS, *FIXED)
KEYS = ("pr_auc", "cost_cost", "recall_cost", "recall_fpr0.001", "recall_fpr0.01")


def run_cell(dataset, split):
    name = cell_name(dataset, split)
    arr = np.load(SCRATCH / f"{name}.npz")
    thr_ref = {k: float(v) for k, v in json.loads((SCRATCH / f"{name}.thresholds.json").read_text())[
        baselines.REFERENCE].items()}
    train, val, test = load_cell(dataset, split)
    X_tr, y_tr = to_matrix(engineer(train))
    cols = list(X_tr.columns)
    X_va, y_va = to_matrix(engineer(val))
    X_te, y_te = to_matrix(engineer(test))
    X_tr = X_tr.astype(float)
    X_va, X_te = (X.reindex(columns=cols, fill_value=0).astype(float) for X in (X_va, X_te))
    y_tr, y_va, y_te = (y.to_numpy().astype(int) for y in (y_tr, y_va, y_te))
    assert np.array_equal(y_te, arr["y_test"]), "test rows differ from run_cell.py's"
    scores = {baselines.REFERENCE: arr[f"test|{baselines.REFERENCE}"]}
    thresholds = {baselines.REFERENCE: thr_ref}
    out = {}
    for v in VARIANTS:
        m = (baselines.PredicateScorecard(names=SCORECARDS[v]) if v in SCORECARDS else FIXED[v]()).fit(X_tr, y_tr)
        s_va, s_te = m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]
        ops = baselines.operating_points(y_va, s_va, y_te, s_te)
        scores[v], thresholds[v] = s_te, ops["thresholds"]
        out[v] = {"test_pr_auc": float(average_precision_score(y_te, s_te)), "cost": ops["cost"]["cost"],
                  "recall": ops["cost"]["recall"], "precision": ops["cost"]["precision"],
                  "flagged": ops["cost"]["flagged"], "fp": ops["cost"]["fp"],
                  "recall_fpr0.001": ops["fpr0.001"]["recall"], "recall_fpr0.01": ops["fpr0.01"]["recall"]}
        if v in SCORECARDS:
            out[v]["coefficients"] = dict(zip(SCORECARDS[v], m.model_.coef_[0].round(3).tolist(), strict=True))
    if "test|rule_scorecard" in arr:  # the refit must reproduce run_cell.py's scorecard exactly
        out["rule_scorecard"]["identical_to_run_cell"] = bool(np.allclose(scores["rule_scorecard"],
                                                                         arr["test|rule_scorecard"]))
    boot = baselines.paired_bootstrap(y_te, scores, thresholds, n_boot=1000,
                                      seed=1000 * dataset + SPLITS.index(split) + 7)
    for v in VARIANTS:
        out[v]["delta_vs_hgb_tuned"] = {k: {kk: vv for kk, vv in d.items() if kk != "draws"}
                                        for k, d in boot["delta"][v].items() if k in KEYS}
    draws = {v: {k: boot["delta"][v][k]["draws"] for k in KEYS} for v in VARIANTS}
    return out, draws


def main():
    t0 = time.time()
    cells, all_draws = {}, {}
    for d in (SHIPPED, *FRESH):
        for s in SPLITS:
            name = cell_name(d, s)
            if not (SCRATCH / f"{name}.npz").exists():
                continue
            cells[name], all_draws[name] = run_cell(d, s)
            print(name, {v: (round(r["test_pr_auc"], 3), r["cost"]) for v, r in cells[name].items()}, flush=True)
    if not cells:
        raise SystemExit(f"no score arrays in {SCRATCH}; run run_all.sh first")
    groups = {"all": list(cells), "fresh_draws_only": [n for n in cells if not n.startswith(f"d{SHIPPED}_")]}
    pooled = {}
    for g, names in groups.items():
        pooled[g] = {}
        for v in VARIANTS:
            pooled[g][v] = {}
            for k in KEYS:
                obs = [cells[n][v]["delta_vs_hgb_tuned"][k]["observed"] for n in names]
                by_dataset = {}
                for n, o in zip(names, obs, strict=True):
                    by_dataset.setdefault(n.split("_")[0], []).append(o)
                pooled[g][v][k] = {
                    "pooled_bootstrap": baselines.pooled_draws([all_draws[n][v][k] for n in names]),
                    "t_over_cells": baselines.t_interval(obs),
                    "t_over_datasets": baselines.t_interval([np.mean(x) for x in by_dataset.values()]),
                    "sign": {"positive": int(sum(o > 0 for o in obs)), "negative": int(sum(o < 0 for o in obs)),
                             "zero": int(sum(o == 0 for o in obs))}}
    path = write_json(OUT / "scorecard_sensitivity.json",
                      {"data": "synthetic PaySim-shaped; same 12 cells as run_cell.py",
                       "note": "delta = variant - hgb_tuned (cost: positive = the variant costs more); variants named "
                               "posthoc_* use an identity found by the data-realism audit on the whole shipped file",
                       "cells_used": list(cells), "variants": {**SCORECARDS, **{k: "fixed rule" for k in FIXED}},
                       "cells": cells, "pooled_vs_hgb_tuned": pooled, "runtime_s": round(time.time() - t0, 1)})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
