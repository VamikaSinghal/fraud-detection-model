"""E1. Deterministic signatures: single-feature rules, shallow trees and a minimal rule set against the HGB.

    $PY scripts/sprint/a02-data-realism/e1_signatures.py [--variant default] [--seed 42]

Synthetic PaySim-shaped data. Everything is fitted on train, every operating point is chosen on validation, and
test is only scored. Outputs experiments/results/a02-data-realism/e1_signatures_<variant>_<seed>.json.

- Single-feature rules (binary): precision, recall, alert rate and PR-AUC on test.
- Hand rules written from reading synth.py (not from data): how far the generator's own constants get.
- Depth-limited decision trees (depth 1-6; class weighting chosen on validation PR-AUC): test PR-AUC and its share
  of the HGB's; operating point at the HGB's validation alert rate (no more alerts than the HGB raises on
  validation, ties kept whole), test recall at that budget; leaf count of the flagged rule set.
"""

import argparse
import time

import common as C
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.tree import DecisionTreeClassifier, export_text


def dest_signature(t: pd.DataFrame) -> np.ndarray:
    """A funded destination whose balance does not move. Legit customer destinations are credited (or, for 25%,
    overwritten by an unrelated balance) and merchants start at zero, so in the default generator only frauds do
    this."""
    return ((t["oldbalanceDest"] > 0) & (t["newbalanceDest"] == t["oldbalanceDest"])).to_numpy()


def h1_rule(t: pd.DataFrame) -> np.ndarray:
    """Hand rule H1, from synth.py's constants (see hand_rules)."""
    tc = t["type"].astype(str).isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    old, amt = t["oldbalanceOrg"].to_numpy(), t["amount"].to_numpy()
    eo = (t["newbalanceOrig"] + t["amount"] - t["oldbalanceOrg"]).abs().to_numpy() < 0.005
    unchanged = (t["newbalanceDest"] == t["oldbalanceDest"]).to_numpy() & (amt > 0)
    return tc & (old > 0) & (amt >= 0.5 * old) & eo & unchanged


def rules_under_attack(bundle: dict, frauds: pd.DataFrame, thr: float, seed: int) -> dict:
    """Recall of the HGB and of the two identity rules on the test frauds after each evasion attack of adversarial.py
    (split attacks: a fraud counts as caught if any piece is flagged). The rules raise the same legit alerts as on
    clean traffic, since the attacks only touch frauds."""
    from fraud_detection import adversarial

    rng = np.random.default_rng(seed)
    out = {}
    for name, fn in [("clean", lambda d, r: d.copy())] + list(adversarial.ATTACKS.items()):
        att = fn(frauds, rng)
        flags = {"hgb": adversarial.score_rows(bundle, att) >= thr, "R_dest": dest_signature(att), "H1": h1_rule(att)}
        row = {}
        for k, f in flags.items():
            if "attack_group" in att:
                row[k] = float(pd.Series(f).groupby(att["attack_group"].to_numpy()).any().mean())
            else:
                row[k] = float(np.mean(f))
        out[name] = row
    return out


def rule_table(raw_te: pd.DataFrame, X_te: pd.DataFrame, y: np.ndarray) -> list[dict]:
    tc = raw_te["type"].astype(str).isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    f = C.identity_flags(raw_te).astype(bool)
    eo, ed = X_te["errorBalanceOrig"].to_numpy(), X_te["errorBalanceDest"].to_numpy()
    rules = {
        "type in {TRANSFER, CASH_OUT}": tc,
        "amount == oldbalanceOrg": f["amount_eq_balance"].to_numpy(),
        "amount == oldbalanceOrg and oldbalanceOrg > 0": (f["amount_eq_balance"] & ~f["orig_zero_before"]).to_numpy(),
        "newbalanceOrig == 0": f["orig_zero_after"].to_numpy(),
        "origEmptiedOut (newbalanceOrig == 0 < oldbalanceOrg)": X_te["origEmptiedOut"].to_numpy() > 0,
        "oldbalanceOrg > 0": ~f["orig_zero_before"].to_numpy(),
        "errorBalanceOrig != 0 (|e| >= 0.005)": np.abs(eo) >= 0.005,
        "errorBalanceOrig == 0 (|e| < 0.005)": np.abs(eo) < 0.005,
        "errorBalanceOrig == 0 exactly (float)": eo == 0,
        "errorBalanceDest != 0 (|e| >= 0.005)": np.abs(ed) >= 0.005,
        "destination balance unchanged (new == old)": f["dest_unchanged"].to_numpy(),
        "destination unchanged and type in {T, C}": f["dest_unchanged"].to_numpy() & tc,
        "R_dest: oldbalanceDest > 0 and newbalanceDest == oldbalanceDest": dest_signature(raw_te),
        "errorBalanceDest == amount and amount > 0": (np.abs(ed - raw_te["amount"].to_numpy()) < 0.005)
        & (raw_te["amount"].to_numpy() > 0),
        "amount >= 0.5 * oldbalanceOrg > 0": (raw_te["amount"].to_numpy() >= 0.5 * raw_te["oldbalanceOrg"].to_numpy())
        & ~f["orig_zero_before"].to_numpy(),
        "dest_prior_txns > 0": X_te["dest_prior_txns"].to_numpy() > 0,
        "amount == 0": f["amount_zero"].to_numpy(),
    }
    rows = []
    for name, r in rules.items():
        r = np.asarray(r, bool)
        tp = int((r & (y == 1)).sum())
        rows.append({"rule": name, "alerts": int(r.sum()), "alert_rate": float(r.mean()), "tp": tp,
                     "recall": tp / int(y.sum()), "precision": tp / max(int(r.sum()), 1),
                     "pr_auc": float(average_precision_score(y, r.astype(float)))})
    return rows


def hand_rules(raw_te: pd.DataFrame, y: np.ndarray) -> list[dict]:
    """Written from synth.py's constants after seeing class-level shares of these identities on the full file, with no
    threshold tuned on any split: frauds are TRANSFER/CASH_OUT from a funded
    account, take 50-100% of the balance, debit the origin exactly, and leave the destination unchanged (80%) or
    credit it exactly (20%)."""
    t = raw_te
    tc = t["type"].astype(str).isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    old, amt = t["oldbalanceOrg"].to_numpy(), t["amount"].to_numpy()
    eo = (t["newbalanceOrig"] + t["amount"] - t["oldbalanceOrg"]).abs().to_numpy() < 0.005
    ed = (t["oldbalanceDest"] + t["amount"] - t["newbalanceDest"]).abs().to_numpy() < 0.005
    unchanged = (t["newbalanceDest"] == t["oldbalanceDest"]).to_numpy() & (amt > 0)
    core = tc & (old > 0) & (amt >= 0.5 * old) & eo
    rules = {"H1: core and destination unchanged": core & unchanged,
             "H2: core and destination credited exactly": core & ed,
             "H1 or H2": core & (unchanged | ed)}
    rows = []
    for name, r in rules.items():
        tp = int((r & (y == 1)).sum())
        rows.append({"rule": name, "alerts": int(r.sum()), "alert_rate": float(r.mean()), "tp": tp,
                     "recall": tp / int(y.sum()), "precision": tp / max(int(r.sum()), 1)})
    return rows


def budget_point(p_val, p_te, y_te, budget: float) -> dict:
    """Largest score cutoff on validation whose alert rate does not exceed `budget` (ties kept whole)."""
    cands = np.unique(p_val)[::-1]
    thr = np.inf
    for c in cands:
        if (p_val >= c).mean() <= budget:
            thr = c
        else:
            break
    a = p_te >= thr
    return {"threshold": float(thr), "test_alert_rate": float(a.mean()),
            "test_recall": float(a[y_te == 1].mean()), "test_precision": float(y_te[a].mean()) if a.any() else 0.0}


def trees(Xtr, ytr, Xva, yva, Xte, yte, hgb_val_alert_rate, depths=(1, 2, 3, 4, 5, 6)):
    out = []
    for d in depths:
        best = None
        for cw in (None, "balanced"):
            t = DecisionTreeClassifier(max_depth=d, class_weight=cw, min_samples_leaf=20, random_state=0)
            t.fit(Xtr, ytr)
            ap_val = average_precision_score(yva, t.predict_proba(Xva)[:, 1])
            if best is None or ap_val > best[0]:
                best = (ap_val, cw, t)
        ap_val, cw, t = best
        p_va, p_te = t.predict_proba(Xva)[:, 1], t.predict_proba(Xte)[:, 1]
        bp = budget_point(p_va, p_te, yte, hgb_val_alert_rate)
        leaves_tr = t.apply(Xtr)
        flagged_leaves = sorted({int(x) for x in t.apply(Xte[p_te >= bp["threshold"]])}) if np.isfinite(
            bp["threshold"]) else []
        out.append({"depth": d, "class_weight": cw, "val_pr_auc": float(ap_val),
                    "test_pr_auc": float(average_precision_score(yte, p_te)), "n_leaves": int(t.get_n_leaves()),
                    "at_hgb_budget": bp, "rules_in_flagged_set": len(flagged_leaves),
                    "train_leaf_count": int(len(np.unique(leaves_tr))),
                    "text": export_text(t, feature_names=list(Xtr.columns), decimals=2) if d <= 3 else None})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", default="default")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    t0 = time.time()
    full, tr, va, te = C.splits(a.variant, a.seed)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = C.matrices(tr, va, te)
    model = C.hgb(a.seed)
    m, p_te, p_va, thr = C.fit_eval(model, Xtr, ytr, Xva, yva, Xte, yte)
    out = {"variant": a.variant, "seed": a.seed, "data": "synthetic PaySim-shaped", "n_test": int(len(yte)),
           "n_test_frauds": int(yte.sum()), "hgb": {**m, "pr_auc_ci95": C.bootstrap_ap(yte, p_te)}}
    raw_te = te.reset_index(drop=True)
    out["single_rules"] = rule_table(raw_te, Xte.reset_index(drop=True), yte)
    out["hand_rules"] = hand_rules(raw_te, yte)
    single = {}
    for c in Xte.columns:
        v = Xte[c].to_numpy()
        ap = max(average_precision_score(yte, v), average_precision_score(yte, -v))
        single[c] = float(ap)
    out["single_feature_pr_auc_best_direction"] = dict(sorted(single.items(), key=lambda kv: -kv[1]))
    out["trees"] = trees(Xtr, ytr, Xva, yva, Xte, yte, m["val_alert_rate"])
    # the same trees when the exact identity bits are offered as features: a depth-d tree is then a rule set over
    # bookkeeping identities, which is the honest measure of "how few rules reproduce the model"
    aug = [pd.concat([X.reset_index(drop=True), C.identity_flags(f.reset_index(drop=True)).add_prefix("id_")], axis=1)
           for X, f in ((Xtr, tr), (Xva, va), (Xte, te))]
    out["trees_with_identity_bits"] = trees(aug[0], ytr, aug[1], yva, aug[2], yte, m["val_alert_rate"])
    for t in out["trees"] + out["trees_with_identity_bits"]:
        t["share_of_hgb_pr_auc"] = t["test_pr_auc"] / m["pr_auc"]
        t["share_of_hgb_recall_at_budget"] = t["at_hgb_budget"]["test_recall"] / max(m["recall"], 1e-9)
    # paired: the hand rule H1 against the HGB at the same number of alerts, fraud by fraud
    h1 = h1_rule(raw_te)
    k = int(h1.sum())
    top_k = np.zeros(len(p_te), bool)
    top_k[np.argsort(-p_te, kind="stable")[:k]] = True
    hgb_thr = p_te >= thr
    fr = yte == 1
    out["hand_rule_vs_hgb"] = {
        "h1_alerts": k, "h1_tp": int((h1 & fr).sum()), "hgb_alerts_at_threshold": int(hgb_thr.sum()),
        "hgb_tp_at_threshold": int((hgb_thr & fr).sum()), "hgb_tp_at_h1_alert_count": int((top_k & fr).sum()),
        "frauds_both": int((h1 & hgb_thr & fr).sum()), "frauds_only_hgb": int((~h1 & hgb_thr & fr).sum()),
        "frauds_only_h1": int((h1 & ~hgb_thr & fr).sum()), "frauds_neither": int((~h1 & ~hgb_thr & fr).sum()),
        "legit_alerts_both": int((h1 & hgb_thr & ~fr).sum()),
        "h1_recall_share_of_hgb": float((h1 & fr).sum() / max((hgb_thr & fr).sum(), 1))}
    from scipy.stats import binomtest

    b, c = out["hand_rule_vs_hgb"]["frauds_only_hgb"], out["hand_rule_vs_hgb"]["frauds_only_h1"]
    out["hand_rule_vs_hgb"]["mcnemar_exact_p"] = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0
    bundle = {"name": "hist_gradient_boosting", "model": model, "columns": list(Xtr.columns)}
    frauds = raw_te[raw_te["isFraud"] == 1].reset_index(drop=True)
    out["recall_under_attack"] = rules_under_attack(bundle, frauds, thr, a.seed)
    out["seconds"] = round(time.time() - t0, 1)
    path = C.save(f"e1_signatures_{a.variant}_{a.seed}.json", out)
    print(f"HGB test PR-AUC {m['pr_auc']:.4f} recall {m['recall']:.3f} precision {m['precision']:.3f} "
          f"alerts {m['alerts']} (val alert rate {m['val_alert_rate']:.5f})")
    for r in out["single_rules"] + out["hand_rules"]:
        print(f"  {r['rule'][:55]:55s} alerts {r['alerts']:6d} P {r['precision']:.3f} R {r['recall']:.3f}"
              + (f" AP {r['pr_auc']:.3f}" if "pr_auc" in r else ""))
    for label in ("trees", "trees_with_identity_bits"):
        print(label)
        for t in out[label]:
            b = t["at_hgb_budget"]
            print(f"  depth {t['depth']} cw={t['class_weight']} test AP {t['test_pr_auc']:.4f} "
                  f"({t['share_of_hgb_pr_auc']:.0%} of HGB); at HGB budget: recall {b['test_recall']:.3f} "
                  f"alert rate {b['test_alert_rate']:.5f} rules {t['rules_in_flagged_set']}")
    print("hand rule vs HGB:", out["hand_rule_vs_hgb"])
    for k_, v_ in out["recall_under_attack"].items():
        print(f"  attack {k_:18s} " + "  ".join(f"{n} {r:.3f}" for n, r in v_.items()))
    print(f"wrote {path} in {out['seconds']}s")


if __name__ == "__main__":
    main()
