"""Membership-inference attacks on the score matrices written by run_worlds.py.

    $PY scripts/sprint/a08-privacy/analyze_worlds.py --suite main     -> worlds_main.json
    $PY scripts/sprint/a08-privacy/analyze_worlds.py --suite size     -> worlds_size.json
    $PY scripts/sprint/a08-privacy/analyze_worlds.py --suite mitig    -> worlds_mitig.json

Attacks (the attacker knows the transaction's features as the model sees them and, except where stated, its label)
  loss_global          Yeom et al.: one threshold on the loss for everybody (what privacy.py runs)
  confidence_no_label  one threshold on max(p, 1 - p); needs no label
  difficulty_offset    phi minus its mean over shadow models that never saw the row
  lira_offline         Carlini et al. offline likelihood ratio: (phi - mean_out) / sd_out per example
  lira_offline_gsd     the same with one pooled sd
  lira_offline_4sh     the same with only four shadow models (pooled sd)
  shadow_classifier    Shokri-style attack model on (phi, features), trained on other worlds, 5 folds by world
Shadow models are the other worlds' models: same recipe, disjoint synthetic draws, new seeds. World 42 (the shipped
data and models) is never used as a shadow.

Pooled numbers put every (world, row) instance of the 40 attacker worlds on one ROC. Intervals are a two-stage
bootstrap over worlds and then rows, so they include data-draw, split and training-seed variation. Thresholds for
"calibrated" rows are chosen on other worlds and applied to held-out worlds. Synthetic PaySim-shaped data.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mi_lib as L  # noqa: E402
from run_worlds import CACHE, SUITE_SEEDS  # noqa: E402

N_BOOT = 400
N_BOOT_LEGIT = 100  # five times as many legitimate instances; their intervals are narrow anyway


def nb(cname: str) -> int:
    return N_BOOT if cname == "fraud" else N_BOOT_LEGIT
CLASSES = {"fraud": 1, "legit": 0}


def load_suite(suite: str, seeds=None) -> dict:
    T = np.load(CACHE / "targets.npz")
    keep = np.isin(T["world"], SUITE_SEEDS[suite])
    out = {"X": T["X"][keep], "y": T["y"][keep], "world": T["world"][keep], "split": T["split"][keep]}
    S, R, order, metrics = {}, {}, [], []
    for path in sorted(CACHE.glob(f"{suite}_*.npz")):
        z = np.load(path)
        order += z["seeds"].tolist()
        for k in z.files:
            if k.startswith("s__"):
                S.setdefault(k[3:], []).append(z[k])
            elif k.startswith("r__"):
                R.setdefault(k[3:], []).append(z[k])
        metrics += json.loads(path.with_suffix(".json").read_text())["metrics"]
    assert len(order) == len(set(order)), "a world appears in two chunks"
    out |= {"seeds": np.array(order), "S": {k: np.vstack(v) for k, v in S.items()},
            "R": {k: np.vstack(v) for k, v in R.items()}, "metrics": pd.DataFrame(metrics)}
    if seeds is not None:  # restrict to some worlds (targets and shadow models)
        rows = np.isin(out["seeds"], seeds)
        cols = np.isin(out["world"], seeds)
        out["seeds"] = out["seeds"][rows]
        out["S"] = {k: v[rows][:, cols] for k, v in out["S"].items()}
        out["R"] = {k: v[rows][:, cols] for k, v in out["R"].items()}
        for k in ("X", "y", "world", "split"):
            out[k] = out[k][cols]
        out["metrics"] = out["metrics"][out["metrics"].world.isin(seeds)]
    return out


def own_and_out(S: np.ndarray, seeds: np.ndarray, world: np.ndarray):
    """own[t] = the target world's model on its own row; OUT[j, t] = other attacker worlds' models (NaN elsewhere)."""
    pos = {s: i for i, s in enumerate(seeds.tolist())}
    own_row = np.array([pos[w] for w in world.tolist()])
    cols = np.arange(S.shape[1])
    own = S[own_row, cols].astype(float)
    out = S.astype(float).copy()
    out[own_row, cols] = np.nan
    if L.SHIPPED_SEED in pos:
        out[pos[L.SHIPPED_SEED], :] = np.nan
    return own, out, own_row


def few_shadows(out: np.ndarray, own_row: np.ndarray, k: int = 4) -> np.ndarray:
    """Keep only k shadow models per target (the next k usable rows after its own, cyclically)."""
    n = out.shape[0]
    few = np.full_like(out, np.nan)
    cols = np.arange(out.shape[1])
    taken = np.zeros(out.shape[1], int)
    for step in range(1, n):
        r = (own_row + step) % n
        v = out[r, cols]
        ok = ~np.isnan(v) & (taken < k)
        few[r[ok], cols[ok]] = v[ok]
        taken += ok
    return few


def shadow_classifier(own, X, member, world, folds: int = 5, seed: int = 0, apply_to=None) -> np.ndarray:
    """Attack model on (phi, features): trained on worlds in other folds, scored on the held-out fold. Rows flagged
    in `apply_to` (the shipped world) are scored by a model trained on every other world."""
    feats = np.column_stack([own, X])
    score = np.full(len(own), np.nan)
    ids = np.unique(world[~apply_to] if apply_to is not None else world)
    fold_of = {w: i % folds for i, w in enumerate(np.random.default_rng(seed).permutation(ids))}
    fold = np.array([fold_of.get(w, -1) for w in world.tolist()])

    def fit(mask):
        return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=40,
                                              l2_regularization=1.0, early_stopping=False, random_state=seed
                                              ).fit(feats[mask], member[mask])

    for f in range(folds):
        te = fold == f
        score[te] = fit((fold >= 0) & ~te).decision_function(feats[te])
    if apply_to is not None and apply_to.any():
        score[apply_to] = fit(fold >= 0).decision_function(feats[apply_to])
    return score


def attack_scores(own, out, own_row, X, member, world, shipped) -> dict:
    sc = {"loss_global": own, "confidence_no_label": np.abs(own),
          "difficulty_offset": own - np.nanmean(out, axis=0),
          "lira_offline": L.lira_offline(own, out),
          "lira_offline_gsd": L.lira_offline(own, out, global_sd=True),
          "lira_offline_4sh": L.lira_offline(own, few_shadows(out, own_row, 4), global_sd=True)}
    sc["shadow_classifier"] = shadow_classifier(own, X, member, world, apply_to=shipped)
    return sc


def calibrated(score, member, world, folds: int = 5, seed: int = 0) -> dict:
    """Thresholds picked at a target FPR on non-members of other worlds, applied to held-out worlds."""
    ids = np.unique(world)
    fold_of = {w: i % folds for i, w in enumerate(np.random.default_rng(seed).permutation(ids))}
    fold = np.array([fold_of[w] for w in world.tolist()])
    out = {}
    for alpha in L.FPRS:
        tp = fp = 0
        for f in range(folds):
            t = L.threshold_at_fpr(score[(fold != f) & ~member], alpha)
            tp += int((score[(fold == f) & member] > t).sum())
            fp += int((score[(fold == f) & ~member] > t).sum())
        n_m, n_n = int(member.sum()), int((~member).sum())
        out[f"target_fpr_{alpha:g}"] = {"realized_fpr": fp / n_n, "tpr": tp / n_m, "false_positives": fp,
                                        "true_positives": tp}
    return out


def per_world(score, member, world) -> dict:
    a = np.array([L.auc(score[(world == w) & member], score[(world == w) & ~member]) for w in np.unique(world)])
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "min": float(a.min()), "max": float(a.max()),
            "share_above_0.5": float((a > 0.5).mean()), "n_worlds": int(len(a))}


def analyze_variant(D: dict, name: str, classes=CLASSES, detail: bool = True) -> dict:
    S, R, world, y = D["S"][name], D["R"][name], D["world"], D["y"]
    own, out, own_row = own_and_out(S, D["seeds"], world)
    role = R[own_row, np.arange(S.shape[1])]
    assert (role >= 0).all()
    shipped = world == L.SHIPPED_SEED
    res = {}
    for cname, cval in classes.items():
        c = y == cval
        member = role[c] >= 1
        sc = {"loss_global": own[c], "lira_offline": L.lira_offline(own[c], out[:, c])}
        if detail:
            sc = attack_scores(own[c], out[:, c], own_row[c], D["X"][c], member, world[c], shipped[c])
        att, ship = ~shipped[c], shipped[c]
        block = {"n_member": int(member[att].sum()), "n_non": int((~member[att]).sum()), "attacks": {}}
        for k, v in sc.items():
            entry = L.cluster_bootstrap(v[att], member[att], world[c][att], n_boot=nb(cname), seed=1)
            if detail and k in ("loss_global", "lira_offline", "lira_offline_gsd", "lira_offline_4sh"):
                entry["calibrated_thresholds"] = calibrated(v[att], member[att], world[c][att])
            if k in ("loss_global", "lira_offline"):
                entry["per_world_auc"] = per_world(v[att], member[att], world[c][att])
            block["attacks"][k] = entry
        if detail:
            # placebo: validation rows against test rows, both non-members of the base model, must give 0.5
            non = att & ~member & (D["split"][c] != 0)
            block["placebo_validation_vs_test"] = {
                k: L.cluster_bootstrap(sc[k][non], D["split"][c][non] == 1, world[c][non], n_boot=nb(cname), seed=9)
                for k in ("loss_global", "lira_offline")}
        if (role[c][att] == 2).any():  # the booster's early-stopping hold-out
            r = role[c][att]
            block["early_stopping_holdout"] = {
                k: {"fitted_vs_non": L.cluster_bootstrap(v[att][r != 2], member[att][r != 2], world[c][att][r != 2],
                                                         n_boot=nb(cname), seed=2),
                    "held_vs_non": L.cluster_bootstrap(v[att][r != 1], member[att][r != 1], world[c][att][r != 1],
                                                       n_boot=nb(cname), seed=3)}
                for k, v in sc.items() if k in ("loss_global", "lira_offline")}
        if detail and cname == "fraud":
            # who is exposed: frauds a model that never saw them tends to miss (mean OUT phi < 0) vs the rest
            mu = np.nanmean(out[:, c], axis=0)
            hard = mu < 0
            block["by_difficulty"] = {"share_hard": float(hard[att].mean())}
            for label, g in (("hard", hard), ("easy", ~hard)):
                gm = att & g
                block["by_difficulty"][label] = {
                    k: L.cluster_bootstrap(sc[k][gm], member[gm], world[c][gm], n_boot=nb(cname), seed=4)
                    for k in ("loss_global", "lira_offline")}
            t = L.threshold_at_fpr(sc["lira_offline"][att & ~member], 0.01)
            flagged = att & member & (sc["lira_offline"] > t)
            block["by_difficulty"]["share_hard_among_members_flagged_at_1pct_fpr"] = float(hard[flagged].mean())
        if ship.any():
            m = member[ship]
            test_only = (D["split"][c][ship] != 1)  # drop validation rows: the shipped run tuned and calibrated on them
            block["shipped_world_42"] = {
                k: {"train_vs_val_and_test": L.row_bootstrap(v[ship][m], v[ship][~m], seed=5),
                    "train_vs_test_only": L.row_bootstrap(v[ship][m & test_only], v[ship][~m & test_only], seed=6)}
                for k, v in sc.items()}
        res[cname] = block
    return res


def per_world_rows(D: dict, name: str) -> dict:
    """One row per attacker world for fraud rows: how long the model trained, how far it overfits its frauds, and
    how well the two attacks do on that world alone. Spearman correlations across worlds."""
    from scipy.stats import spearmanr

    own, out, own_row = own_and_out(D["S"][name], D["seeds"], D["world"])
    role = D["R"][name][own_row, np.arange(len(own))]
    lira = L.lira_offline(own, out)
    m = D["metrics"][D["metrics"].variant == name].set_index("world")
    rows = []
    for w in D["seeds"].tolist():
        if w == L.SHIPPED_SEED:
            continue
        c = (D["world"] == w) & (D["y"] == 1)
        mem = role[c] >= 1
        rows.append({"world": w, "n_iter": int(m.loc[w, "n_iter"]), "pr_auc": float(m.loc[w, "pr_auc"]),
                     "loss_member_fraud": float(m.loc[w, "loss_member_fraud"]),
                     "loss_non_fraud": float(m.loc[w, "loss_non_fraud"]),
                     "auc_loss_global": L.auc(own[c][mem], own[c][~mem]),
                     "auc_lira_offline": L.auc(lira[c][mem], lira[c][~mem])})
    df = pd.DataFrame(rows)
    corr = {}
    for a_, b_ in (("n_iter", "auc_lira_offline"), ("n_iter", "auc_loss_global"), ("n_iter", "pr_auc"),
                   ("loss_member_fraud", "auc_lira_offline"), ("pr_auc", "auc_lira_offline")):
        if df[a_].nunique() > 1:
            r = spearmanr(df[a_], df[b_])
            corr[f"{a_}~{b_}"] = {"spearman": float(r.statistic), "p": float(r.pvalue)}
    return {"rows": rows, "spearman": corr}


def shadow_mismatch(B: dict, D: dict) -> dict:
    """Does the attacker need the exact recipe? Offline LiRA against the served booster (and the forest) with
    shadow models of another recipe, on the same worlds and rows. Fraud rows."""
    assert np.array_equal(B["world"], D["world"]) and np.array_equal(B["seeds"], D["seeds"])
    c = (B["y"] == 1) & (B["world"] != L.SHIPPED_SEED)
    res = {}
    for target in ("hgb", "rf"):
        own, _, own_row = own_and_out(B["S"][target], B["seeds"], B["world"])
        member = B["R"][target][own_row, np.arange(len(own))] >= 1
        shadows = {"same recipe": B["S"][target], "other tree model": B["S"]["rf" if target == "hgb" else "hgb"],
                   "logistic regression": B["S"]["lr"]}
        if target == "hgb":
            shadows |= {"booster, untuned hyperparameters": D["S"]["hgb_untuned"],
                        "booster, 400 trees without early stopping": D["S"]["hgb_noES_iter400"]}
        res[target] = {"loss_global (no shadows)": L.cluster_bootstrap(own[c], member[c], B["world"][c],
                                                                       n_boot=N_BOOT, seed=21)}
        for label, S in shadows.items():
            _, out, _ = own_and_out(S, B["seeds"], B["world"])
            res[target][label] = L.cluster_bootstrap(L.lira_offline(own[c], out[:, c]), member[c], B["world"][c],
                                                     n_boot=N_BOOT, seed=22)
    return res


def coarsening(D: dict) -> dict:
    """Output coarsening on the baseline models: what the attacker (and every shadow model) exposes is the rounded
    probability, the calibrated probability, or only the decision."""
    res = {}
    y, world = D["y"], D["world"]
    att = world != L.SHIPPED_SEED

    def signed(p):  # probability of the true class
        return np.where(y[None, :] == 1, p, 1 - p)

    for name in ("rf", "hgb"):
        P = L.prob_from_phi(D["S"][name].astype(float), y[None, :].repeat(len(D["seeds"]), 0))
        views = {"full_precision": D["S"][name].astype(float), "round_3dp": signed(np.round(P, 3)),
                 "round_2dp": signed(np.round(P, 2)), "round_1dp": signed(np.round(P, 1)),
                 "decision_only_0.5": signed((P >= 0.5).astype(float))}
        if name == "hgb":
            cal = D["S"]["hgb_iso"].astype(float)
            views["isotonic_calibrated"] = signed(cal)
            views["calibrated_decision_only_1/11"] = signed((cal >= 1 / 11).astype(float))
        role_m = D["R"][name]
        for vname, V in views.items():
            own, out, own_row = own_and_out(V, D["seeds"], world)
            role = role_m[own_row, np.arange(V.shape[1])]
            for cname, cval in CLASSES.items():
                c = (y == cval) & att
                if "calibrated" in vname:
                    c &= D["split"] != 1  # the calibrator was fitted on validation rows
                member = role[c] >= 1
                res.setdefault(name, {}).setdefault(vname, {})[cname] = {
                    "loss_global": L.cluster_bootstrap(own[c], member, world[c], n_boot=nb(cname), seed=7),
                    "lira_offline": L.cluster_bootstrap(L.lira_offline(own[c], out[:, c]), member, world[c],
                                                        n_boot=nb(cname), seed=8),
                    "distinct_values": int(len(np.unique(own[c])))}
    m = D["metrics"]
    util = {}
    for name in ("rf", "hgb"):
        mm = m[(m.variant == name) & (m.world != L.SHIPPED_SEED)]
        util[name] = {"pr_auc_mean": float(mm.pr_auc.mean())}
        for d in (3, 2, 1):
            diff = mm[f"pr_auc_round{d}"] - mm.pr_auc
            util[name][f"round_{d}dp_minus_full"] = {"mean": float(diff.mean()), "sd": float(diff.std(ddof=1)),
                                                     "min": float(diff.min()), "max": float(diff.max())}
        if name == "hgb":
            diff = mm.pr_auc_test_iso - mm.pr_auc_test_raw
            util[name]["isotonic_minus_raw_test_only"] = {"mean": float(diff.mean()), "sd": float(diff.std(ddof=1)),
                                                          "min": float(diff.min()), "max": float(diff.max()),
                                                          "distinct_values_mean": float(mm.iso_distinct_values.mean())}
    res["utility_pr_auc_on_non_members"] = util
    return res


def overfit_table(metrics: pd.DataFrame) -> list[dict]:
    m = metrics[metrics.world != L.SHIPPED_SEED]
    rows = []
    for v, g in m.groupby("variant", sort=False):
        row = {"variant": v, "n_worlds": int(len(g)), "n_fit_mean": float(g.n_fit.mean()),
               "n_iter_mean": float(g.n_iter.mean()), "n_iter_min": int(g.n_iter.min()),
               "n_iter_max": int(g.n_iter.max())}
        for k in ("pr_auc", "recall@0.5", "fpr@0.5", "loss_member_fraud", "loss_non_fraud", "loss_member_legit",
                  "loss_non_legit", "loss_member_all", "loss_non_all", "loss_held_fraud", "loss_fitted_fraud"):
            if k in g and g[k].notna().any():
                row[k] = {"mean": float(g[k].mean()), "sd": float(g[k].std(ddof=1))}
        rows.append(row)
    return rows


def paired_delta(Dv: dict, name: str, Db: dict, base: str, n_boot: int = N_BOOT, seed: int = 11) -> dict:
    """Variant minus baseline on the same worlds: attack AUC / TPR on frauds and PR-AUC, bootstrap over worlds
    (and rows inside them)."""
    rng = np.random.default_rng(seed)

    def prep(D, n):
        own, out, own_row = own_and_out(D["S"][n], D["seeds"], D["world"])
        role = D["R"][n][own_row, np.arange(len(own))]
        c = (D["y"] == 1) & (D["world"] != L.SHIPPED_SEED)
        return {"loss_global": own[c], "lira_offline": L.lira_offline(own[c], out[:, c])}, role[c] >= 1, D["world"][c]

    (sv, mv, wv), (sb, mb, wb) = prep(Dv, name), prep(Db, base)
    ids = np.unique(wv)
    stats = ("auc", "tpr@0.01", "tpr@0.05")
    point = {a: {s: L.summarize(sv[a][mv], sv[a][~mv])[s] - L.summarize(sb[a][mb], sb[a][~mb])[s] for s in stats}
             for a in sv}
    draws = {a: {s: [] for s in stats} for a in sv}
    iv = {w: np.flatnonzero(wv == w) for w in ids}
    ib = {w: np.flatnonzero(wb == w) for w in ids}
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids))
        jv = np.concatenate([rng.choice(iv[w], len(iv[w])) for w in pick])
        jb = np.concatenate([rng.choice(ib[w], len(ib[w])) for w in pick])
        for a in sv:
            rv = L.summarize(sv[a][jv][mv[jv]], sv[a][jv][~mv[jv]])
            rb = L.summarize(sb[a][jb][mb[jb]], sb[a][jb][~mb[jb]])
            for s in stats:
                draws[a][s].append(rv[s] - rb[s])
    pv = Dv["metrics"][Dv["metrics"].variant == name].set_index("world").pr_auc
    pb = Db["metrics"][Db["metrics"].variant == base].set_index("world").pr_auc
    d = (pv - pb.reindex(pv.index)).drop(index=L.SHIPPED_SEED, errors="ignore").to_numpy()
    boot = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    return {"baseline": base,
            "attack_delta_fraud": {a: {s: {"point": point[a][s], "ci95": [float(np.percentile(draws[a][s], 2.5)),
                                                                          float(np.percentile(draws[a][s], 97.5))]}
                                       for s in stats} for a in sv},
            "pr_auc_delta": {"mean": float(d.mean()), "ci95": [float(np.percentile(boot, 2.5)),
                                                               float(np.percentile(boot, 97.5))],
                             "worlds_better": int((d > 0).sum()), "n_worlds": int(len(d))}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", required=True)
    a = p.parse_args()
    t0 = time.time()
    D = load_suite(a.suite)
    out = {"suite": a.suite, "data": "synthetic PaySim-shaped", "worlds": D["seeds"].tolist(),
           "n_boot": {"fraud": N_BOOT, "legit": N_BOOT_LEGIT},
           "n_targets": int(len(D["y"])), "overfitting": overfit_table(D["metrics"]), "variants": {}}
    for name in D["R"]:
        out["variants"][name] = analyze_variant(D, name)
        fr = out["variants"][name]["fraud"]["attacks"]
        print(name, {k: (round(v["point"]["auc"], 3), round(v["point"]["tpr@0.01"], 3)) for k, v in fr.items()},
              f"{time.time() - t0:.0f}s", flush=True)
    if a.suite == "main":
        out["per_world"] = {name: per_world_rows(D, name) for name in D["R"]}
        out["coarsening"] = coarsening(D)
    else:
        seeds = list(SUITE_SEEDS[a.suite])
        B = load_suite("main", seeds=seeds)
        out["baseline_same_worlds"] = {k: analyze_variant(B, k, detail=False) for k in ("lr", "rf", "hgb")}
        out["overfitting_baseline_same_worlds"] = overfit_table(B["metrics"])
        if a.suite == "mitig":
            out["shadow_mismatch"] = shadow_mismatch(B, D)
        out["paired_vs_baseline"] = {}
        for name in D["R"]:
            base = "hgb" if name.startswith("hgb") else name.split("_")[0].split("@")[0]
            out["paired_vs_baseline"][name] = paired_delta(D, name, B, base)
    out["runtime_s"] = round(time.time() - t0, 1)
    print("wrote", L.write_json(f"worlds_{a.suite}.json", out), out["runtime_s"], "s")


if __name__ == "__main__":
    main()
