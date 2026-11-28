"""E6. Which conclusions survive a generator without the fraud-only bookkeeping identities?

    $PY scripts/sprint/a02-data-realism/e6_sweep.py --variant harder --seed 43 --part core
    parts: core | pr | ablation | trust      variants: synth.PRESETS or a knob name (see KNOBS) for one-knob runs

Synthetic PaySim-shaped data. The pipeline is frozen: the shipped model class (HistGradientBoosting) with the tuned
hyperparameters in models/tuned_params.json, the cost threshold tuned on validation, 300,000 rows at 0.13% fraud,
the project's stratified random split. Only the generator changes. Variants of one seed share base rows, labels and
split membership, so per-seed differences between variants are paired.

core:     test PR-AUC (bootstrap CI), operating point, depth-1/2/3 trees, the 'simulator detector' (identity flags
          only), a decision-time model (no post-transaction balances) and a data-card model (no balance columns).
ablation: drop each feature group of ablation.GROUPS, retrain, val and test PR-AUC deltas.
trust:    recall under the five evasion attacks of adversarial.py; OOD detector of ood.py (test flag rate, fraud flag
          rate, currency_x100 and combined_attack, fraud lift among flagged rows); temporal split of drift.py against
          the random split, each with and without the account-history features.
Writes experiments/results/a02-data-realism/sweep/<variant>_<seed>_<part>.json.
"""

import argparse
import json
import time
from dataclasses import replace

import common as C
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier

from fraud_detection import adversarial, drift, ood, synth
from fraud_detection.ablation import GROUPS, group_columns

KNOBS = {  # one-knob variants on top of the default generator, for attributing a change to one mechanism
    "k_dest_credit": replace(synth.Realism(), fraud_dest_credit=True),
    "k_dest_noise": replace(synth.Realism(), fraud_dest_noise=True),
    "k_drains": replace(synth.Realism(), consistent_drains=True),
    "k_more_drains": replace(synth.Realism(), consistent_drains=True, legit_drain_rate=0.25),
    "k_fraud_balance": replace(synth.Realism(), fraud_balance="legit_like"),
    "k_fraud_amounts": replace(synth.Realism(), fraud_full_drain=0.4, fraud_partial_low=0.1),
    "k_zero_balance": replace(synth.Realism(), zero_balance_frauds=0.22),
    "k_balance_noise": replace(synth.Realism(), balance_noise=0.3),
    "k_mule_legit": replace(synth.Realism(), mule_legit_share=0.002),
    "harder_mule_legit": replace(synth.PRESETS["harder"], mule_legit_share=0.002),
}


def realism_of(name: str):
    return KNOBS.get(name, name)


SIZE = {}  # --rows / --fraud-rate overrides, for smoke tests only


def load(variant, seed):
    full, tr, va, te = C.splits(realism_of(variant), seed, **SIZE)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = C.matrices(tr, va, te)
    return full, tr, va, te, Xtr, ytr, Xva, yva, Xte, yte


def best_tree(d, Xtr, ytr, Xva, yva, Xte, yte):
    best = None
    for cw in (None, "balanced"):
        t = DecisionTreeClassifier(max_depth=d, class_weight=cw, min_samples_leaf=20, random_state=0).fit(Xtr, ytr)
        ap = average_precision_score(yva, t.predict_proba(Xva)[:, 1])
        if best is None or ap > best[0]:
            best = (ap, cw, t)
    return {"depth": d, "class_weight": best[1], "val_pr_auc": float(best[0]),
            "test_pr_auc": float(average_precision_score(yte, best[2].predict_proba(Xte)[:, 1]))}


def part_core(variant, seed):
    full, tr, va, te, Xtr, ytr, Xva, yva, Xte, yte = load(variant, seed)
    out = {}
    m, p_te, _, _ = C.fit_eval(C.hgb(seed), Xtr, ytr, Xva, yva, Xte, yte)
    out["hgb"] = {**m, "pr_auc_ci95": C.bootstrap_ap(yte, p_te, seed=seed)}
    out["trees"] = [best_tree(d, Xtr, ytr, Xva, yva, Xte, yte) for d in (1, 2, 3)]
    for t in out["trees"]:
        t["share_of_hgb"] = t["test_pr_auc"] / m["pr_auc"]
    # simulator detector: exact bookkeeping identities only (no amounts, no balances, no history, no time)
    F = [C.identity_flags(f.reset_index(drop=True)) for f in (tr, va, te)]
    T = [pd.get_dummies(f["type"].astype(str).reset_index(drop=True), prefix="type", dtype=float) for f in (tr, va, te)]
    T = [t.reindex(columns=T[0].columns, fill_value=0) for t in T]
    sims = {}
    for name, cols, with_type in (("S1 bookkeeping identities", C.S1, False), ("S1 + type", C.S1, True),
                                  ("S2 all identities + type", C.S2, True)):
        mats = [pd.concat([f[cols]] + ([t] if with_type else []), axis=1) for f, t in zip(F, T, strict=True)]
        sm, sp, _, _ = C.fit_eval(C.hgb(seed), mats[0], ytr, mats[1], yva, mats[2], yte)
        sims[name] = {**sm, "share_of_hgb": sm["pr_auc"] / m["pr_auc"],
                      "paired_delta_vs_hgb": C.paired_bootstrap_ap(yte, p_te, sp, n=300, seed=seed)}
    out["simulator_detector"] = sims
    rest = {}
    for name, drop in (("decision-time (no post-transaction balances)", C.POST_TRANSACTION),
                       ("data-card compliant (no balance columns)", C.ALL_BALANCE)):
        cols = [c for c in Xtr.columns if c not in drop]
        rm, rp, _, _ = C.fit_eval(C.hgb(seed), Xtr, ytr, Xva, yva, Xte, yte, cols=cols)
        rest[name] = {**rm, "dropped": [c for c in drop if c in Xtr.columns],
                      "share_of_hgb": rm["pr_auc"] / m["pr_auc"],
                      "paired_delta_vs_hgb": C.paired_bootstrap_ap(yte, p_te, rp, n=300, seed=seed)}
    out["restricted_models"] = rest
    save_scores(variant, seed, yte, p_te, te)
    return out


def save_scores(variant, seed, yte, p_te, te):
    """Per-row test scores: variants of one seed share their test rows, so summarize.py can bootstrap differences
    between variants on the same resampled rows."""
    if SIZE.get("rows", C.ROWS) == C.ROWS:
        scores = C.RESULTS / "scores" / f"{variant}_{seed}.npz"
        scores.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(scores, y=yte.astype(np.int8), hgb=p_te.astype(np.float32),
                            row_key=te["nameOrig"].astype(str).to_numpy())


def part_pr(variant, seed):
    """Only the frozen HGB: test PR-AUC, operating point and saved scores (for one-knob attribution runs)."""
    full, tr, va, te, Xtr, ytr, Xva, yva, Xte, yte = load(variant, seed)
    m, p_te, _, _ = C.fit_eval(C.hgb(seed), Xtr, ytr, Xva, yva, Xte, yte)
    save_scores(variant, seed, yte, p_te, te)
    return {"hgb": {**m, "pr_auc_ci95": C.bootstrap_ap(yte, p_te, seed=seed)}}


def part_ablation(variant, seed):
    full, tr, va, te, Xtr, ytr, Xva, yva, Xte, yte = load(variant, seed)
    all_cols = list(Xtr.columns)
    base, p_full, _, _ = C.fit_eval(C.hgb(seed), Xtr, ytr, Xva, yva, Xte, yte)
    rows = {"full": {"val_pr_auc": base["val_pr_auc"], "test_pr_auc": base["pr_auc"], "n_features": len(all_cols)}}
    for g, spec in GROUPS.items():
        cols = group_columns(all_cols, spec)
        keep = [c for c in all_cols if c not in cols]
        mm, pp, _, _ = C.fit_eval(C.hgb(seed), Xtr, ytr, Xva, yva, Xte, yte, cols=keep)
        rows[f"drop {g}"] = {"val_pr_auc": mm["val_pr_auc"], "test_pr_auc": mm["pr_auc"], "n_features": len(keep),
                             "delta_val": mm["val_pr_auc"] - base["val_pr_auc"],
                             "delta_test": mm["pr_auc"] - base["pr_auc"],
                             "paired_delta_test": C.paired_bootstrap_ap(yte, p_full, pp, n=300, seed=seed)}
    order = sorted((k for k in rows if k != "full"), key=lambda k: rows[k]["delta_test"])
    return {"ablation": rows, "ranking_by_test_delta": order,
            "ranking_by_val_delta": sorted((k for k in rows if k != "full"), key=lambda k: rows[k]["delta_val"])}


def part_trust(variant, seed):
    full, tr, va, te, Xtr, ytr, Xva, yva, Xte, yte = load(variant, seed)
    cols = list(Xtr.columns)
    model = C.hgb(seed)
    m, p_te, _, thr = C.fit_eval(model, Xtr, ytr, Xva, yva, Xte, yte)
    bundle = {"name": "hist_gradient_boosting", "model": model, "columns": cols, "threshold": thr}
    test = te.reset_index(drop=True)
    frauds = test[test["isFraud"] == 1].reset_index(drop=True)
    out = {"hgb": m}
    out["evasion"] = adversarial.recall_under_attack(bundle, frauds, thr, seed=seed)
    # OOD, as ood.main does it
    rng = np.random.default_rng(seed)
    ood.attach(bundle, Xtr, Xva, ood.FLAG_RATE, 200, seed=seed)
    _, is_ood = ood.flag(bundle, Xte)
    legit = test[test["isFraud"] == 0]
    legit_s = legit.sample(n=min(20_000, len(legit)), random_state=seed)
    groups = {"test legit": legit_s, "test fraud": frauds, **ood.shifts(legit_s, frauds, rng)}
    rates = ood.flag_rates(bundle, groups).set_index("group")
    y = yte
    out["ood"] = {"test_flag_rate": float(is_ood.mean()),
                  "fraud_rate_flagged": float(y[is_ood].mean()) if is_ood.any() else None,
                  "fraud_rate_unflagged": float(y[~is_ood].mean()),
                  "frauds_flagged": int((is_ood & (y == 1)).sum()),
                  "flag_rates": {g: float(rates.loc[g, "flag_rate"]) for g in rates.index}}
    base = max(out["ood"]["flag_rates"]["test legit"], 1e-4)
    out["ood"]["caught_5x"] = [g for g in rates.index if g not in ("test legit", "test fraud")
                               and out["ood"]["flag_rates"][g] >= 5 * base]
    # temporal split against random split, with and without history
    hist = group_columns(cols, GROUPS["history"])
    no_hist = [c for c in cols if c not in hist]
    ttr, tva, tte = drift.temporal_split(full)
    (Ttr, tytr), (Tva, tyva), (Tte, tyte) = C.matrices(ttr, tva, tte)
    Ttr, Tva, Tte = (x.reindex(columns=cols, fill_value=0) for x in (Ttr, Tva, Tte))
    tm, tp_, _, _ = C.fit_eval(C.hgb(seed), Ttr, tytr, Tva, tyva, Tte, tyte)
    tmh, _, _, _ = C.fit_eval(C.hgb(seed), Ttr, tytr, Tva, tyva, Tte, tyte, cols=no_hist)
    rmh, _, _, _ = C.fit_eval(C.hgb(seed), Xtr, ytr, Xva, yva, Xte, yte, cols=no_hist)
    out["temporal"] = {
        "random": {"pr_auc": m["pr_auc"], "pr_auc_ci95": C.bootstrap_ap(yte, p_te, seed=seed), "recall": m["recall"],
                   "n_frauds": m["n_frauds"]},
        "temporal": {"pr_auc": tm["pr_auc"], "pr_auc_ci95": C.bootstrap_ap(tyte, tp_, seed=seed),
                     "recall": tm["recall"], "n_frauds": tm["n_frauds"], "test_steps_from": int(tte.step.min())},
        "gap_temporal_minus_random": tm["pr_auc"] - m["pr_auc"],
        "random_no_history": rmh["pr_auc"], "temporal_no_history": tmh["pr_auc"],
        "gap_no_history": tmh["pr_auc"] - rmh["pr_auc"],
        "temporal_test_frauds_with_dest_history": float((tte.loc[tte.isFraud == 1, "dest_prior_txns"] > 0).mean()),
        "random_test_frauds_with_dest_history": float((te.loc[te.isFraud == 1, "dest_prior_txns"] > 0).mean())}
    return out


PARTS = {"core": part_core, "pr": part_pr, "ablation": part_ablation, "trust": part_trust}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="default")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--part", choices=list(PARTS), default="core")
    p.add_argument("--rows", type=int, default=C.ROWS)
    p.add_argument("--fraud-rate", type=float, default=C.FRAUD_RATE)
    p.add_argument("--tag", default="", help="suffix for the output file (smoke tests)")
    a = p.parse_args()
    SIZE.update(rows=a.rows, fraud_rate=a.fraud_rate)
    t0 = time.time()
    res = {"variant": a.variant, "seed": a.seed, "part": a.part, "data": "synthetic PaySim-shaped",
           "realism": str(synth.resolve(realism_of(a.variant))), **PARTS[a.part](a.variant, a.seed)}
    res["seconds"] = round(time.time() - t0, 1)
    res["rows"], res["fraud_rate"] = a.rows, a.fraud_rate
    path = C.save(f"sweep{a.tag}/{a.variant}_{a.seed}_{a.part}.json", res)
    print(json.dumps({k: v for k, v in res.items() if k in ("variant", "seed", "part", "seconds")}), "->", path)


if __name__ == "__main__":
    main()
