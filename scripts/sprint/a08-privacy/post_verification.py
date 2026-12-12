"""Checks added after the independent verification of docs/privacy_deep_audit.md.

    $PY scripts/sprint/a08-privacy/post_verification.py                      # parts A-C: committed result files only
    $PY scripts/sprint/a08-privacy/post_verification.py --cache <dir>        # also part D, from the score matrices

Writes experiments/results/a08-privacy/post_verification.json. Nothing is trained. Synthetic PaySim-shaped data.

A  Hardening: the document's +0.180 is a difference of POOLED AUCs (all worlds on one ROC). The per-world values in
   extra_checks.json give the mean per-world difference, its bootstrap interval over the ten worlds, and how much of
   the per-world gap the 400-tree comparison reproduces.
B  Four shadow models against 39: `lira_offline_4sh` uses one pooled standard deviation, so its like-for-like
   partner is `lira_offline_gsd` (39 shadows, pooled sd), not `lira_offline` (39 shadows, per-example sd).
C  Are the better draws the leakier ones? Spearman correlations across the 40 worlds from worlds_main.json,
   recomputed from its per-world rows.
D  Legitimate rows by difficulty, on the study's OWN sample (2,000 random legitimate rows per world). A legitimate
   row is hard when shadow models that never saw it give it mean phi < 0, that is, would call it fraud at a 0.5
   cut-off (the definition section 5 uses for frauds). This part shows how few such rows the sample holds; the
   verifier's stratification used every legitimate row of six worlds. It needs the score matrices
   (runs/a08-privacy/, not committed); without --cache the block already stored in the output file is kept.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mi_lib as L  # noqa: E402

OUT = "post_verification.json"


def _load(name: str) -> dict:
    return json.loads((L.RESULTS / name).read_text())


def hardening(n_boot: int = 10000, seed: int = 0) -> dict:
    e = _load("extra_checks.json")["hardened_vs_400_trees"]["per_world"]
    worlds = sorted(e["hgb"])
    served = np.array([e["hgb"][w]["lira_auc"] for w in worlds])
    longer = np.array([e["hgb_noES_iter400"][w]["lira_auc"] for w in worlds])
    hard = np.array([e["hgb_hardened"][w]["lira_auc"] for w in worlds])
    d = hard - served
    rng = np.random.default_rng(seed)
    boot = [rng.choice(d, len(d)).mean() for _ in range(n_boot)]
    h = _load("worlds_hard.json")
    pooled_hard = h["variants"]["hgb_hardened"]["fraud"]["attacks"]["lira_offline"]["point"]["auc"]
    pooled_served = h["baseline_same_worlds"]["hgb"]["fraud"]["attacks"]["lira_offline"]["point"]["auc"]
    stored = h["paired_vs_baseline"]["hgb_hardened"]["attack_delta_fraud"]["lira_offline"]["auc"]
    return {"source": "extra_checks.json per_world (LiRA AUC per world); worlds_hard.json (pooled)",
            "n_worlds": len(worlds),
            "pooled_auc": {"hardened": pooled_hard, "served": pooled_served, "difference": pooled_hard - pooled_served,
                           "stored_paired_delta": stored["point"], "stored_ci95": stored["ci95"]},
            "per_world_mean_auc": {"hardened": float(hard.mean()), "served": float(served.mean()),
                                   "trees_400": float(longer.mean())},
            "per_world_difference_hardened_minus_served": {
                "mean": float(d.mean()), "ci95_bootstrap_over_worlds": [float(np.percentile(boot, 2.5)),
                                                                        float(np.percentile(boot, 97.5))],
                "worlds_higher": int((d > 0).sum()), "min": float(d.min()), "max": float(d.max())},
            "share_of_per_world_gap_reproduced_by_400_trees": float((longer.mean() - served.mean())
                                                                    / (hard.mean() - served.mean()))}


def shadows_like_for_like() -> dict:
    v = _load("worlds_main.json")["variants"]
    out = {}
    for model in ("rf", "hgb"):
        a = v[model]["fraud"]["attacks"]
        row = {}
        for label, key in (("39_shadows_per_example_sd", "lira_offline"), ("39_shadows_pooled_sd", "lira_offline_gsd"),
                           ("4_shadows_pooled_sd", "lira_offline_4sh")):
            row[label] = {s: {"point": a[key]["point"][s], "ci95": a[key]["ci95"][s]} for s in ("auc", "tpr@0.01")}
        row["4_minus_39_shadows_pooled_sd"] = {
            s: row["4_shadows_pooled_sd"][s]["point"] - row["39_shadows_pooled_sd"][s]["point"]
            for s in ("auc", "tpr@0.01")}
        out[model] = row
    return out


def better_draws_leakier() -> dict:
    rows = _load("worlds_main.json")["per_world"]["hgb"]["rows"]
    col = {k: np.array([r[k] for r in rows], float) for k in ("n_iter", "pr_auc", "auc_lira_offline")}
    out = {"n_worlds": len(rows)}
    for a, b in (("pr_auc", "auc_lira_offline"), ("n_iter", "pr_auc"), ("n_iter", "auc_lira_offline")):
        r = spearmanr(col[a], col[b])
        out[f"{a}~{b}"] = {"spearman": float(r.statistic), "p": float(r.pvalue)}
    return out


def legit_by_difficulty(cache: Path, n_boot: int = 400) -> dict:
    import analyze_worlds as A

    A.CACHE = cache
    D = A.load_suite("main")
    out = {"source": "score matrices of the main suite (not committed)", "definition":
           "hard = mean phi under shadow models that never saw the row < 0 (they would call it fraud at 0.5)",
           "sampled_legitimate_rows_per_world": int(((D["y"] == 0) & (D["world"] == L.ATTACKER_SEEDS[0])).sum()),
           "models": {}}
    for name in ("rf", "hgb"):
        own, shadow, own_row = A.own_and_out(D["S"][name], D["seeds"], D["world"])
        role = D["R"][name][own_row, np.arange(len(own))]
        c = (D["y"] == 0) & (D["world"] != L.SHIPPED_SEED)
        own, shadow, role, world = own[c], shadow[:, c], role[c], D["world"][c]
        lira = L.lira_offline(own, shadow)
        hard = np.nanmean(shadow, axis=0) < 0
        keep = role != 2  # the booster's early-stopping hold-out is in no tree
        member = role >= 1
        block = {"share_hard": float(hard.mean()), "n_instances": int(len(own))}
        for label, g in (("hard", hard & keep), ("easy", ~hard & keep)):
            block[label] = {"worlds_with_such_rows": int(len(np.unique(world[g]))),
                            "loss_global": L.cluster_bootstrap(own[g], member[g], world[g], n_boot=n_boot, seed=31),
                            "lira_offline": L.cluster_bootstrap(lira[g], member[g], world[g], n_boot=n_boot, seed=32)}
        out["models"][name] = block
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", default=None, help="directory holding the main-suite score matrices (runs/a08-privacy)")
    a = p.parse_args()
    path = L.RESULTS / OUT
    old = json.loads(path.read_text()) if path.exists() else {}
    out = {"data": "synthetic PaySim-shaped", "hardening_pooled_vs_per_world": hardening(),
           "four_shadows_like_for_like": shadows_like_for_like(),
           "better_draws_leakier_booster": better_draws_leakier()}
    cache = Path(a.cache) if a.cache else L.ROOT / "runs" / "a08-privacy"
    if (cache / "targets.npz").exists():
        out["legitimate_rows_by_difficulty_study_sample"] = legit_by_difficulty(cache)
    elif "legitimate_rows_by_difficulty_study_sample" in old:
        out["legitimate_rows_by_difficulty_study_sample"] = old["legitimate_rows_by_difficulty_study_sample"]
    print(json.dumps(out, indent=1, default=float)[:6000])
    print("wrote", L.write_json(OUT, out))


if __name__ == "__main__":
    main()
