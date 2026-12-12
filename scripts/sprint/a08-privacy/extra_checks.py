"""Two like-for-like comparisons the main analysis does not print (docs/privacy_deep_audit.md, sections 8 and 9).

    $PY scripts/sprint/a08-privacy/extra_checks.py

Needs the score matrices of run_worlds.py under runs/a08-privacy/. Writes
experiments/results/a08-privacy/extra_checks.json. Fraud rows, attacker worlds only. Synthetic PaySim-shaped data.

1. Calibration as coarsening. The isotonic calibrator is fitted on a world's validation split, so the calibrated
   view can only be attacked with training rows against TEST rows. The main table compares it with the raw score
   attacked against validation + test rows; here both views use the same rows (train against test).
2. Is the hardened booster's extra leak just its extra trees? Per world: trees, loss on member frauds and offline
   LiRA AUC for the served recipe, the same recipe with 400 trees and no early stopping, and the hardened model.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mi_lib as L  # noqa: E402
from analyze_worlds import load_suite, own_and_out  # noqa: E402
from run_worlds import SUITE_SEEDS  # noqa: E402


def calibration_like_for_like(D: dict) -> dict:
    y, world = D["y"], D["world"]
    c = (y == 1) & (world != L.SHIPPED_SEED) & (D["split"] != 1)  # training and test rows only
    raw = D["S"]["hgb"].astype(float)
    P = L.prob_from_phi(raw, y[None, :].repeat(len(D["seeds"]), 0))
    views = {"raw_score_full_precision": raw, "raw_probability": P,
             "isotonic_calibrated": D["S"]["hgb_iso"].astype(float)}
    out = {}
    for name, V in views.items():
        own, shadows, own_row = own_and_out(V, D["seeds"], world)
        member = D["R"]["hgb"][own_row, np.arange(V.shape[1])][c] >= 1
        out[name] = {"loss_global": L.cluster_bootstrap(own[c], member, world[c], n_boot=400, seed=31),
                     "lira_offline": L.cluster_bootstrap(L.lira_offline(own[c], shadows[:, c]), member, world[c],
                                                         n_boot=400, seed=32),
                     "distinct_values": int(len(np.unique(own[c])))}
    return out


def per_world_auc(D: dict, name: str) -> dict:
    own, shadows, own_row = own_and_out(D["S"][name], D["seeds"], D["world"])
    member = D["R"][name][own_row, np.arange(len(own))] >= 1
    z = L.lira_offline(own, shadows)
    m = D["metrics"][D["metrics"].variant == name].set_index("world")
    out = {}
    for w in D["seeds"].tolist():
        if w == L.SHIPPED_SEED:
            continue
        c = (D["world"] == w) & (D["y"] == 1)
        out[w] = {"trees": int(m.loc[w, "n_iter"]), "loss_member_fraud": float(m.loc[w, "loss_member_fraud"]),
                  "pr_auc": float(m.loc[w, "pr_auc"]), "lira_auc": L.auc(z[c & member], z[c & ~member])}
    return out


def trees_or_copies() -> dict:
    seeds = list(SUITE_SEEDS["hard"])
    rows = {"hgb": per_world_auc(load_suite("main", seeds=seeds), "hgb"),
            "hgb_noES_iter400": per_world_auc(load_suite("mitig"), "hgb_noES_iter400"),
            "hgb_hardened": per_world_auc(load_suite("hard"), "hgb_hardened")}
    out = {"per_world": rows, "mean": {}}
    for name, r in rows.items():
        out["mean"][name] = {k: float(np.mean([x[k] for x in r.values()])) for k in next(iter(r.values()))}
    d = np.array([rows["hgb_hardened"][w]["lira_auc"] - rows["hgb_noES_iter400"][w]["lira_auc"] for w in seeds])
    boot = np.random.default_rng(33).choice(d, (4000, len(d))).mean(1)
    out["hardened_minus_400_trees_lira_auc"] = {"mean": float(d.mean()), "worlds_higher": int((d > 0).sum()),
                                                "n_worlds": int(len(d)),
                                                "ci95_bootstrap_over_worlds": [float(np.percentile(boot, 2.5)),
                                                                               float(np.percentile(boot, 97.5))]}
    return out


def main():
    res = {"data": "synthetic PaySim-shaped", "calibration_train_vs_test_only": calibration_like_for_like(
        load_suite("main")), "hardened_vs_400_trees": trees_or_copies()}
    path = L.write_json("extra_checks.json", res)
    for k, v in res["calibration_train_vs_test_only"].items():
        e = v["lira_offline"]
        print(k, "LiRA AUC", round(e["point"]["auc"], 3), [round(x, 3) for x in e["ci95"]["auc"]], "TPR@1%",
              round(e["point"]["tpr@0.01"], 3), [round(x, 3) for x in e["ci95"]["tpr@0.01"]],
              "loss AUC", round(v["loss_global"]["point"]["auc"], 3), "distinct", v["distinct_values"])
    print(json.dumps(res["hardened_vs_400_trees"]["mean"], indent=1))
    print(res["hardened_vs_400_trees"]["hardened_minus_400_trees_lira_auc"])
    print("wrote", path)


if __name__ == "__main__":
    main()
