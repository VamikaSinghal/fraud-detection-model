"""E1-E2: do the published evasion results survive a realistic attacker?

E1. Each legacy attack on the 58 test frauds is checked with `adaptive_attack.check` (REALISTIC) and scored three
ways: as published (the attack code as of the audit commit, vendored below as PUBLISHED, rows exactly as it writes
them), as fixed in this branch (`adversarial.ATTACKS`), and realistic (the fixed output repaired: amounts, timing,
pieces and destination kept; the destination booked by the bank's rule; history recomputed exactly from the ledger,
counting the attacker's own earlier pieces). Seed 42 with one generator shared across attacks in ATTACKS order
reproduces `reports/robustness.md`; seeds 0-4 give each attack its own generator. Stacks: the champion model at its
tuned threshold (what the published recall measures), the deployed three-way decision, the hardened model at its
threshold, and the hardened model deployed with a calibrator and band refit on validation.

E2. Counterfactual search (`counterfactual.search`) on the detected test frauds, published actions vs
`realistic=True`, model alone and full stack; and for every published flip, whether the edited transaction could
exist (`check`), and which rule it breaks.

    PY=.../py; $PY scripts/sprint/a04-redteam/e1_realism.py

Writes experiments/results/a04-redteam/e1_realism.json and e2_counterfactual.json. Synthetic data only.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd

from fraud_detection import adaptive_attack as aa
from fraud_detection import config, counterfactual
from fraud_detection.adversarial import ATTACKS
from fraud_detection.features import proba

RESULTS = config.ROOT / "experiments" / "results" / "a04-redteam"


# ---- the three attacks this branch fixes, verbatim from the audit commit (8eb1d49), to reproduce published numbers
def _published_partial_drain(df, rng):
    out = df.copy()
    keep = rng.uniform(0.05, 0.40, len(out))
    out["amount"] = (out["oldbalanceOrg"] * (1 - keep)).round(2)
    out["newbalanceOrig"] = (out["oldbalanceOrg"] - out["amount"]).round(2)
    return out


def _published_small_amounts(df, rng):
    out = df.copy()
    cap = rng.uniform(1_000, 10_000, len(out))
    out["amount"] = np.minimum(out["amount"], cap).round(2)
    out["newbalanceOrig"] = (out["oldbalanceOrg"] - out["amount"]).clip(lower=0).round(2)
    return out


def _published_split_transaction(df, rng):
    pieces = []
    for gid, (_, row) in enumerate(df.iterrows()):
        k = int(rng.integers(2, 6))
        per = round(row["amount"] / k, 2)
        bal = row["oldbalanceOrg"]
        for i in range(k):
            r = row.copy()
            r["amount"] = per
            r["oldbalanceOrg"] = round(bal, 2)
            bal = max(bal - per, 0.0)
            r["newbalanceOrig"] = round(bal, 2)
            r["step"] = row["step"] + i
            r["attack_group"] = gid
            pieces.append(r)
    return pd.DataFrame(pieces).reset_index(drop=True)


PUBLISHED = {"partial_drain": _published_partial_drain, "consistent_dest": ATTACKS["consistent_dest"],
             "small_amounts": _published_small_amounts, "split_transaction": _published_split_transaction,
             "combined": lambda df, rng: ATTACKS["consistent_dest"](_published_partial_drain(df, rng), rng)}


def stacks(best, hard):
    return {"model": aa.stack_from_bundle(best, "model", deployed=False),
            "deployed": aa.stack_from_bundle(best, "deployed"),
            "hardened_model": aa.stack_from_bundle(hard, "hardened_model", deployed=False),
            "hardened_deployed": aa.stack_from_bundle(hard, "hardened_deployed")}


def outcomes(tab: pd.DataFrame, names, respect_validity: bool) -> dict:
    """Per stack: caught share (any piece not allowed: what 'recall under attack' measures for the model alone),
    the three-way split for deployed stacks, and the money moved by allowed plans."""
    out = {}
    valid = tab["valid"].to_numpy()
    for s in names:
        lvl = tab[f"{s}:level"].to_numpy()
        if respect_validity:
            lvl = np.where(valid, lvl, aa.BLOCK)
        allowed = lvl == aa.ALLOW
        out[s] = {"caught": float((~allowed).mean()), "blocked": float((lvl == aa.BLOCK).mean()),
                  "review": float((lvl == aa.REVIEW).mean()), "allowed": float(allowed.mean()),
                  "allowed_ci": aa.wilson(int(allowed.sum()), len(lvl)),
                  "loss_share": float(tab["money"].to_numpy()[allowed].sum() / tab["amount0"].sum()),
                  "money_share_per_success": float(tab["money_share"].to_numpy()[allowed].mean())
                  if allowed.any() else None}
    return out


def e1(best, hard, frauds, ledger):
    st = stacks(best, hard)
    runs = {}
    plans = [("published_seed42", None)] + [(f"seed{s}", s) for s in range(5)]
    for label, seed in plans:
        shared = np.random.default_rng(config.SEED) if seed is None else None
        shared_fixed = np.random.default_rng(config.SEED) if seed is None else None
        for name, fn in ATTACKS.items():
            rng = shared if shared is not None else np.random.default_rng(seed)
            rng_fixed = shared_fixed if shared_fixed is not None else np.random.default_rng(seed)
            attacked = PUBLISHED[name](frauds, rng)
            fixed = fn(frauds, rng_fixed)  # same random draws: the fixes consume the generator identically
            tab_pub = aa.plan_table(aa.legacy_txns(frauds, attacked), frauds, st, ledger)
            tab_fix = aa.plan_table(aa.legacy_txns(frauds, fixed), frauds, st, ledger)
            rep = aa.repair_legacy(frauds, fixed, ledger)
            tab_rep = aa.plan_table(rep, frauds, st, ledger)
            runs.setdefault(name, {})[label] = {
                "invalid_share": float((~tab_pub["valid"]).mean()),
                "invalid_reasons": tab_pub.loc[~tab_pub["valid"], "reason"].value_counts().to_dict(),
                "fixed_invalid_share": float((~tab_fix["valid"]).mean()),
                "fixed_invalid_reasons": tab_fix.loc[~tab_fix["valid"], "reason"].value_counts().to_dict(),
                "as_published": outcomes(tab_pub, st, respect_validity=False),
                "as_published_invalid_fail": outcomes(tab_pub, st, respect_validity=True),
                "fixed": outcomes(tab_fix, st, respect_validity=False),
                "repaired": outcomes(tab_rep, st, respect_validity=True),
                "repaired_invalid_share": float((~tab_rep["valid"]).mean()),
                "money_share_attempted": float(tab_rep["money_share"].mean()),
            }
    # clean (no attack), for reference
    clean = aa.legacy_txns(frauds, frauds.copy())
    runs["clean"] = {"published_seed42": {"invalid_share": 0.0,
                                          "as_published": outcomes(aa.plan_table(clean, frauds, st, ledger), st,
                                                                   respect_validity=True)}}
    # seed summary: mean and range over seeds 0-4
    summary = {}
    for name, by in runs.items():
        seeds = [v for k, v in by.items() if k.startswith("seed")]
        if not seeds:
            continue
        summary[name] = {}
        for version in ("as_published", "fixed", "repaired"):
            for s in st:
                vals = [r[version][s]["caught"] for r in seeds]
                loss = [r[version][s]["loss_share"] for r in seeds]
                summary[name][f"{version}/{s}"] = {"caught_mean": float(np.mean(vals)),
                                                   "caught_range": [float(min(vals)), float(max(vals))],
                                                   "loss_share_mean": float(np.mean(loss))}
        summary[name]["invalid_share_mean"] = float(np.mean([r["invalid_share"] for r in seeds]))
    return {"runs": runs, "seed_summary": summary}


def edited_row(row: pd.Series, edits: list[dict], realistic: bool) -> pd.DataFrame:
    c = row.to_frame().T.reset_index(drop=True)
    for col in ("amount", "newbalanceOrig", "newbalanceDest", "step", "oldbalanceOrg", "oldbalanceDest"):
        c[col] = c[col].astype(float)
    for e in edits:
        c = counterfactual.apply(c, e["field"], np.array([e["to"]]), realistic)
    return c


def e2(best, hard, test):
    thr = best["threshold"]
    p = proba(best, test)
    y = test[config.TARGET].to_numpy()
    rows = test[(p >= thr) & (y == 1)].reset_index(drop=True)
    out = {"n_detected": int(len(rows))}
    for label, kw in (("published", {}), ("realistic", {"realistic": True})):
        for target, fs in (("model", False), ("full_stack", True)):
            t0 = time.time()
            res = counterfactual.search(best, rows, thr, 3, 24, full_stack=fs, **kw)
            s = counterfactual.summarise(res)
            fragile = (res.distance <= counterfactual.FRAGILE).to_numpy(float)
            s["fragile_ci"] = aa.bootstrap_ci(fragile)
            s["flip_ci"] = aa.wilson(int(res.flipped.sum()), len(res))
            # money the attacker keeps moving: final amount / original amount, over flips
            keep = []
            for i in np.flatnonzero(res.flipped.to_numpy()):
                final = rows.at[i, "amount"]
                for e in res.at[i, "edits"]:
                    if e["field"] == "amount":
                        final = e["to"]
                keep.append(final / rows.at[i, "amount"])
            s["amount_kept_median"] = float(np.median(keep)) if keep else None
            s["amount_kept_mean"] = float(np.mean(keep)) if keep else None
            # could each flip's edited transaction exist? (destination books, overdraft, timing, origin books)
            flip_valid = np.zeros(len(res), bool)
            reasons = []
            for i in np.flatnonzero(res.flipped.to_numpy()):
                c = edited_row(rows.iloc[i], res.at[i, "edits"], realistic=bool(kw))
                c["fraud"], c["plan"], c["piece"] = 0, 0, 0
                why = aa.check(c, rows.iloc[[i]], None, aa.REALISTIC).iloc[0]
                reasons.append(why)
                flip_valid[i] = why == ""
            r = pd.Series(reasons, dtype=object)
            s["flips_invalid_share"] = float((r != "").mean()) if len(r) else None
            s["flips_invalid_reasons"] = r[r != ""].value_counts().to_dict()
            fv = flip_valid & (res.distance <= counterfactual.FRAGILE).to_numpy()
            s["fragile_and_valid_share"] = float(fv.mean())
            s["fragile_and_valid_ci"] = aa.bootstrap_ci(fv.astype(float))
            s["seconds"] = round(time.time() - t0, 1)
            out[f"{label}/{target}"] = s
            print(label, target, {k: s[k] for k in ("flip_rate", "fragile_share", "median_distance",
                                                    "flips_invalid_share", "amount_kept_median")}, flush=True)
    # the hardened model on the rows it also catches, realistic actions (model alone)
    hp = proba(hard, rows)
    hrows = rows[hp >= hard["threshold"]].reset_index(drop=True)
    for label, kw in (("published", {}), ("realistic", {"realistic": True})):
        res = counterfactual.search(hard, hrows, hard["threshold"], 3, 24, **kw)
        s = counterfactual.summarise(res)
        s["fragile_ci"] = aa.bootstrap_ci((res.distance <= counterfactual.FRAGILE).to_numpy(float))
        out[f"{label}/hardened_model"] = s
        print(label, "hardened", {k: s[k] for k in ("n", "flip_rate", "fragile_share", "median_distance")})
    return out


def main():
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    best = joblib.load(config.MODELS_DIR / "best.joblib")
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    hard = aa.refit_decision({**joblib.load(config.MODELS_DIR / "hardened.joblib"), "ood": best["ood"]}, val)
    ledger, _ = aa.ledger_from_splits()
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    res1 = e1(best, hard, frauds, ledger)
    res1["meta"] = {"n_frauds": int(len(frauds)), "hardened_band": hard["review_band"],
                    "deployed_band": best["review_band"], "seconds": round(time.time() - t0, 1)}
    (RESULTS / "e1_realism.json").write_text(json.dumps(res1, indent=2, default=float))
    for name, s in res1["seed_summary"].items():
        print(name, {k: (v["caught_mean"] if isinstance(v, dict) else v) for k, v in s.items()})
    res2 = e2(best, hard, test)
    res2["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "e2_counterfactual.json").write_text(json.dumps(res2, indent=2, default=float))
    print(f"wrote {RESULTS}/e1_realism.json, e2_counterfactual.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
