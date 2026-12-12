"""Recompute the headline numbers of docs/privacy_deep_audit.md with code that shares nothing with mi_lib's metrics.

    $PY scripts/sprint/a08-privacy/verify_headlines.py

Reads the phi matrices (runs/a08-privacy/*.npz when present, written by run_worlds.py; the committed
experiments/results/a08-privacy/lira_online_<pool>.npz always) and recomputes, with scikit-learn's roc_auc_score and
roc_curve and its own few lines for the likelihood-ratio statistic:

  - pooled loss-threshold and offline-LiRA AUC and TPR at 1% FPR on fraud rows (main suite, 40 attacker worlds),
    against worlds_main.json;
  - the same after shuffling the membership bits inside every world (must give 0.5: guards against an artefact of
    pooling worlds on one ROC);
  - the hardened booster (hard suite), against worlds_hard.json;
  - online LiRA from the committed matrices, against lira_online.json.

Writes experiments/results/a08-privacy/verify_headlines.json (only when the multi-world matrices are present, so a
partial check never replaces the full one) and exits non-zero if any recomputed number is further than the tolerance
from the stored one. Synthetic PaySim-shaped data.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "experiments" / "results" / "a08-privacy"
CACHE = ROOT / "runs" / "a08-privacy"
SHIPPED = 42
TOL_AUC, TOL_TPR = 0.002, 0.01  # float32 matrices and a different tie convention for the TPR


def tpr_at(member: np.ndarray, score: np.ndarray, alpha: float) -> float:
    fpr, tpr, _ = roc_curve(member, score)
    return float(tpr[fpr <= alpha].max())


def z_out(S: np.ndarray, own_row: np.ndarray, usable: np.ndarray):
    """own = the target world's model on its own row; z = (own - mean) / sd over the other usable worlds' models."""
    cols = np.arange(S.shape[1])
    own = S[own_row, cols].astype(float)
    mask = np.ones(S.shape, bool)
    mask[own_row, cols] = False
    mask[~usable, :] = False
    n = mask.sum(0)
    mean = np.where(mask, S, 0.0).sum(0) / n
    var = (np.where(mask, (S - mean) ** 2, 0.0)).sum(0) / (n - 1)
    return own, (own - mean) / np.maximum(np.sqrt(var), 1e-3)


def load(suite: str):
    T = np.load(CACHE / "targets.npz")
    seeds, S, R = [], {}, {}
    for path in sorted(CACHE.glob(f"{suite}_*.npz")):
        z = np.load(path)
        seeds += z["seeds"].tolist()
        for k in z.files:
            if k[:3] in ("s__", "r__"):
                (S if k[0] == "s" else R).setdefault(k[3:], []).append(z[k])
    seeds = np.array(seeds)
    keep = np.isin(T["world"], seeds)
    return (seeds, T["y"][keep], T["world"][keep], {k: np.vstack(v).astype(float) for k, v in S.items()},
            {k: np.vstack(v) for k, v in R.items()})


def worlds_check(suite: str, variants: list[str], stored: dict, rng) -> dict:
    seeds, y, world, S, R = load(suite)
    pos = {s: i for i, s in enumerate(seeds.tolist())}
    own_row = np.array([pos[w] for w in world.tolist()])
    usable = seeds != SHIPPED
    c = (y == 1) & (world != SHIPPED)
    out = {}
    for v in variants:
        if v not in R:
            continue
        own, z = z_out(S[v], own_row, usable)
        member = (R[v][own_row, np.arange(len(own))] >= 1)[c]
        shuffled = member.copy()
        for w in np.unique(world[c]):
            i = np.flatnonzero(world[c] == w)
            shuffled[i] = rng.permutation(shuffled[i])
        mine = {"loss_global.auc": roc_auc_score(member, own[c]), "lira_offline.auc": roc_auc_score(member, z[c]),
                "loss_global.tpr@0.01": tpr_at(member, own[c], 0.01),
                "lira_offline.tpr@0.01": tpr_at(member, z[c], 0.01),
                "lira_offline.auc_membership_shuffled_within_world": roc_auc_score(shuffled, z[c]),
                "n_member": int(member.sum()), "n_non": int((~member).sum())}
        ref = stored["variants"][v]["fraud"]["attacks"]
        theirs = {f"{a}.{k}": ref[a]["point"][k] for a in ("loss_global", "lira_offline")
                  for k in ("auc", "tpr@0.01")}
        out[v] = {"recomputed": mine, "stored": theirs,
                  "max_abs_diff_auc": max(abs(mine[k] - theirs[k]) for k in theirs if k.endswith("auc")),
                  "max_abs_diff_tpr": max(abs(mine[k] - theirs[k]) for k in theirs if "tpr" in k)}
    return out


def online_check(stored: dict) -> dict:
    out = {}
    for kind in ("rf", "hgb"):
        scores, members = [], []
        for pool in stored["pools"]:
            z = np.load(RES / f"lira_online_{pool}.npz")
            phi, member = z[f"phi_{kind}"].astype(float)[:, z["y"] == 1], z["member"][:, z["y"] == 1]
            for t in range(phi.shape[0]):
                others = np.arange(phi.shape[0]) != t
                P, M = phi[others], member[others]
                stat = []
                for sel in (M, ~M):  # IN, then OUT: per-row Gaussian log-density of the target's phi
                    n = sel.sum(0)
                    mu = np.where(sel, P, 0.0).sum(0) / n
                    sd = np.maximum(np.sqrt(np.where(sel, (P - mu) ** 2, 0.0).sum(0) / (n - 1)), 1e-3)
                    stat.append(-0.5 * ((phi[t] - mu) / sd) ** 2 - np.log(sd))
                scores.append(stat[0] - stat[1])
                members.append(member[t])
        s, m = np.concatenate(scores), np.concatenate(members)
        mine = {"lira_online.auc": roc_auc_score(m, s), "lira_online.tpr@0.01": tpr_at(m, s, 0.01)}
        ref = stored["kinds"][kind]["fraud"]["attacks"]["lira_online"]["point"]
        out[kind] = {"recomputed": mine,
                     "stored": {"lira_online.auc": ref["auc"], "lira_online.tpr@0.01": ref["tpr@0.01"]},
                     "max_abs_diff_auc": abs(mine["lira_online.auc"] - ref["auc"]),
                     "max_abs_diff_tpr": abs(mine["lira_online.tpr@0.01"] - ref["tpr@0.01"])}
    return out


def main():
    rng = np.random.default_rng(0)
    res = {"data": "synthetic PaySim-shaped", "tolerance": {"auc": TOL_AUC, "tpr": TOL_TPR},
           "lira_online": online_check(json.loads((RES / "lira_online.json").read_text()))}
    if (CACHE / "targets.npz").exists():
        res["main"] = worlds_check("main", ["lr", "rf", "hgb"], json.loads((RES / "worlds_main.json").read_text()), rng)
        res["hard"] = worlds_check("hard", ["hgb_hardened", "hgb_bootstrap"],
                                   json.loads((RES / "worlds_hard.json").read_text()), rng)
    else:
        res["skipped"] = "runs/a08-privacy/ is not present: rerun run_worlds.py (commands in the document) to check " \
                         "the multi-world numbers"
    bad = [f"{suite}.{v}" for suite in ("main", "hard", "lira_online") for v, e in res.get(suite, {}).items()
           if e["max_abs_diff_auc"] > TOL_AUC or e["max_abs_diff_tpr"] > TOL_TPR]
    res["disagreements"] = bad
    if "skipped" in res:  # a partial check must not replace the stored full one
        print(res["skipped"])
    else:
        (RES / "verify_headlines.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for suite in ("main", "hard", "lira_online"):
        for v, e in res.get(suite, {}).items():
            print(suite, v, {k: round(float(x), 4) for k, x in e["recomputed"].items()},
                  "diff", round(e["max_abs_diff_auc"], 5), round(e["max_abs_diff_tpr"], 5))
    print("disagreements:", bad or "none")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
