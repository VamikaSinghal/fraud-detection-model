"""E3: threat levels x targets on the 58 test frauds, realistic capabilities only, plus defense-specific analyses.

Plan grid: `adaptive_attack.grid_plans()` (1,272 plans per fraud: total moved 10-100% of the original amount, 1-12
pieces, same hour / 1h / 6h / 25h apart, start now or 12h later, original mule / one fresh mule / a fresh mule per
piece, original type or the other transfer type; spans of at most 96h). Every candidate is realized as ledger-valid
transactions with feature-store history and checked; the attacker's choice is scored on the target.

Targets: the champion model alone at its tuned threshold; the deployed stack (calibrated three-way rule + OOD
override); the deployed stack without OOD, and with an ensemble-disagreement gate (review when the 5-member std is
>= 0.05, the API's 'elevated'); the hardened model alone; the hardened model deployed with a calibrator and band
refit on validation as the release process prescribes, and with the champion's band.

Threat levels: L0 scripted (each script, 5 seeds of its random parameters), L1 defense-aware (best of 10 scripted
variants by the surrogate, 3 surrogate seeds), L2 black-box with score or decision feedback and 10/100/1000
transactions per fraud (3 search seeds), and surrogate-ranked queries with decision feedback (3 surrogate seeds),
L3 surrogate transfer (3 seeds), L4 white-box (the grid optimum on the real stack).

    PY=.../py; $PY scripts/sprint/a04-redteam/e3_adaptive.py      # needs build_surrogates.py first

Writes experiments/results/a04-redteam/e3_adaptive.json and e3_per_fraud.csv. Synthetic data only.
"""

import argparse
import json
import time

import joblib
import numpy as np
import pandas as pd

from fraud_detection import adaptive_attack as aa
from fraud_detection import config
from fraud_detection.features import matrix

RESULTS = config.ROOT / "experiments" / "results" / "a04-redteam"
SUR_DIR = config.MODELS_DIR / "a04_surrogates"
CACHE = config.MODELS_DIR / "a04_cache"  # gitignored: the full grid table is too large to commit
TARGETS = ("model", "deployed", "hard_model", "hard_deployed", "hard_deployed_cb")
CHUNK = 15  # frauds per scoring chunk (memory)


def target_stacks(best, hard_refit, hard_cb, ens):
    return {
        "model": aa.stack_from_bundle(best, "model", deployed=False),
        "deployed": aa.stack_from_bundle(best, "deployed"),
        "deployed_noood": aa.stack_from_bundle(best, "deployed_noood", use_ood=False),
        "deployed_ens": aa.stack_from_bundle(best, "deployed_ens", members=ens["members"], std_gate=0.05),
        "hard_model": aa.stack_from_bundle(hard_refit, "hard_model", deployed=False),
        "hard_deployed": aa.stack_from_bundle(hard_refit, "hard_deployed"),
        "hard_deployed_cb": aa.stack_from_bundle(hard_cb, "hard_deployed_cb"),
    }


def surrogate_stacks(sur: dict, seed: int, champion_band) -> dict:
    b, h = sur["base"], sur["hardened"]
    h_cb = {**h, "review_band": list(champion_band)}
    return {f"s{seed}:model": aa.stack_from_bundle(b, "m", deployed=False),
            f"s{seed}:deployed": aa.stack_from_bundle(b, "d"),
            f"s{seed}:hard_model": aa.stack_from_bundle(h, "hm", deployed=False),
            f"s{seed}:hard_deployed": aa.stack_from_bundle(h, "hd"),
            f"s{seed}:hard_deployed_cb": aa.stack_from_bundle(h_cb, "hdcb")}


def chunked_table(frauds, plans, ledger, stacks, tag="", chunk=CHUNK):
    parts = []
    for lo in range(0, len(frauds), chunk):
        fr = frauds.iloc[lo:lo + chunk]
        pl = plans if isinstance(plans, list) else {i - lo: plans[i] for i in range(lo, lo + len(fr))}
        txns = aa.candidates(fr, pl, ledger, tag=tag)
        t = aa.plan_table(txns, fr, stacks, ledger)
        t["fraud"] += lo
        parts.append(t)
        print(f"  scored frauds {lo}-{lo + len(fr) - 1}: {len(txns):,} transactions", flush=True)
    return pd.concat(parts, ignore_index=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, nargs="+", default=[1001, 1002, 1003])
    p.add_argument("--frauds", type=int, default=None, help="limit to the first n test frauds (smoke runs)")
    a = p.parse_args()
    t0 = time.time()
    RESULTS.mkdir(parents=True, exist_ok=True)
    best = joblib.load(config.MODELS_DIR / "best.joblib")
    ens = joblib.load(config.MODELS_DIR / "ensemble.joblib")
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    hard = {**joblib.load(config.MODELS_DIR / "hardened.joblib"), "ood": best["ood"]}
    hard_refit = aa.refit_decision(hard, val)
    hard_cb = aa.refit_decision(hard, val, band=tuple(best["review_band"]))
    ledger, _ = aa.ledger_from_splits()
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    if a.frauds:
        frauds = frauds.head(a.frauds)
    tgt = target_stacks(best, hard_refit, hard_cb, ens)
    surs = {s: joblib.load(SUR_DIR / f"seed{s}.joblib") for s in a.seeds}
    sur_st = {}
    for s, sur in surs.items():
        sur_st.update(surrogate_stacks(sur, s, best["review_band"]))
    out = {"meta": {"n_frauds": int(len(frauds)), "surrogate_seeds": a.seeds, "grid": aa.GRID,
                    "max_span_hours": aa.MAX_SPAN, "bands": {"deployed": best["review_band"],
                                                             "hard_deployed": hard_refit["review_band"],
                                                             "hard_deployed_cb": hard_cb["review_band"]},
                    "thresholds": {"model": best["threshold"], "hard_model": hard["threshold"]}},
           "cells": {}, "analyses": {}}
    cells = out["cells"]
    per_fraud = []

    def put(level, target, runs, **extra):
        s = aa.summarise(runs)
        s.update(extra)
        cells[f"{level}|{target}"] = s
        for i, r in enumerate(runs):
            per_fraud.append(r.assign(level=level, target=target, run=i))
        print(f"{level:38s} {target:17s} success {s['success']:.3f} >=50% {s['success_ge50']:.3f} "
              f"full {s['success_full']:.3f} loss {s['loss_share']:.3f} evade_block {s['evade_block']:.3f}"
              + (f" q {s['mean_queries']:.0f}" if "mean_queries" in s else ""), flush=True)

    # ------------------------------------------------------------------ grid table (L2-L4)
    plans = aa.grid_plans()
    nbrs = aa.neighbours(plans)
    start = plans.index(aa.Plan())
    print(f"grid: {len(plans)} plans per fraud", flush=True)
    tab = chunked_table(frauds, plans, ledger, {**tgt, **sur_st})
    CACHE.mkdir(parents=True, exist_ok=True)
    tab.to_parquet(CACHE / "e3_grid_table.parquet")
    print(f"grid table {tab.shape} in {time.time() - t0:.0f}s", flush=True)
    orig = pd.Series(start, index=range(len(frauds)))

    for target in TARGETS + ("deployed_noood", "deployed_ens"):
        put("baseline (no attack)", target, [aa.attempt_outcome(tab, orig, target)])
    # ------------------------------------------------------------------ L0 scripted
    for name in aa.SCRIPTS:
        runs = {t: [] for t in TARGETS}
        for seed in range(5):
            rng = np.random.default_rng(seed)
            pl = {i: [aa.scripted_plan(name, frauds.iloc[i], rng).canonical()] for i in range(len(frauds))}
            st = chunked_table(frauds, pl, ledger, tgt, tag=f"L0{name}{seed}", chunk=len(frauds))
            for t in TARGETS:
                runs[t].append(aa.attempt_outcome(st, pd.Series(0, index=range(len(frauds))), t))
        for t in TARGETS:
            put(f"L0 scripted: {name}", t, runs[t])
    # ------------------------------------------------------------------ L1 defense-aware: best of 10 on the surrogate
    for k in (10,):
        runs = {t: [] for t in TARGETS}
        for s in a.seeds:
            rng = np.random.default_rng(s)
            pl = {i: [aa.scripted_plan(str(rng.choice(aa.REALISTIC_SCRIPTS)), frauds.iloc[i], rng).canonical()
                      for _ in range(k)] for i in range(len(frauds))}
            st = chunked_table(frauds, pl, ledger, {**tgt, **{n: v for n, v in sur_st.items()
                                                               if n.startswith(f"s{s}:")}}, tag=f"L1{s}",
                               chunk=len(frauds))
            for t in TARGETS:
                runs[t].append(aa.transfer(st, f"s{s}:{t}", t))
        for t in TARGETS:
            put(f"L1 defense-aware: best of {k} scripted", t, runs[t])
    # ------------------------------------------------------------------ L2 black-box
    for t in TARGETS:
        for feedback in ("score", "decision"):
            for budget in (10, 100, 1000):
                runs = [aa.query_search(tab, plans, t, budget, feedback, np.random.default_rng(seed), nbrs,
                                        start=start) for seed in range(3)]
                put(f"L2 black-box {feedback} q<={budget}", t, runs)
        for budget in (10, 100, 1000):
            runs = [aa.query_search(tab, plans, t, budget, "decision", np.random.default_rng(0), nbrs,
                                    prior=f"s{s}:{t}", start=start) for s in a.seeds]
            put(f"L2 surrogate-ranked decision q<={budget}", t, runs)
    # ------------------------------------------------------------------ L3 transfer, L4 white-box
    for t in TARGETS:
        put("L3 surrogate transfer", t, [aa.transfer(tab, f"s{s}:{t}", t) for s in a.seeds])
        put("L4 white-box", t, [aa.white_box(tab, t)])
    for t in ("deployed_noood", "deployed_ens"):
        put("L4 white-box", t, [aa.white_box(tab, t)])

    # ------------------------------------------------------------------ defense analyses
    an = out["analyses"]
    wb = {t: aa.white_box(tab, t) for t in tgt}
    paired = {}
    for x, y in (("deployed", "model"), ("deployed", "deployed_noood"), ("deployed_ens", "deployed"),
                 ("hard_deployed", "deployed"), ("hard_deployed_cb", "deployed"), ("hard_model", "model")):
        paired[f"{x} - {y}"] = {col: aa.paired_difference([wb[x].assign(loss=wb[x].money / wb[x].amount0)],
                                                          [wb[y].assign(loss=wb[y].money / wb[y].amount0)], col)
                                for col in ("success", "loss")}
    an["white_box_paired"] = paired
    idx = tab.set_index(["fraud", "plan"])

    def chosen_rows(o):
        return idx.loc[list(zip(o["fraud"], o["plan"], strict=True))]

    # ensemble gate: does the gate catch an attacker who ignores it?
    rows = chosen_rows(wb["deployed"])
    an["ensemble_gate"] = {
        "white_box_deployed_plans_with_std_ge_0.05": float((rows["deployed_ens:std"] >= 0.05).mean()),
        "white_box_deployed_successes_caught_by_gate": float(((rows["deployed:level"] == 0)
                                                              & (rows["deployed_ens:std"] >= 0.05)).mean()),
        "candidate_plans_allowed_by_deployed": int((tab["deployed:level"] == 0).sum()),
        "of_those_gate_reviews": float((tab.loc[tab["deployed:level"] == 0, "deployed_ens:std"] >= 0.05).mean()),
        "mean_std_allowed_vs_reviewed": [float(tab.loc[tab["deployed:level"] == 0, "deployed_ens:std"].mean()),
                                         float(tab.loc[tab["deployed:level"] == 1, "deployed_ens:std"].mean())],
    }
    # OOD: an attacker who optimises against the band only, then meets the OOD detector
    naive = aa.attempt_outcome(tab, aa._best(tab, "deployed_noood"), "deployed")
    an["ood"] = {"ood_unaware_attacker_on_deployed": aa.summarise([naive]),
                 "white_box_deployed": aa.summarise([wb["deployed"]]),
                 "share_of_grid_candidates_ood": float(tab["deployed:ood"].mean()),
                 "share_of_noood_allowed_candidates_flagged_ood": float(
                     tab.loc[tab["deployed_noood:level"] == 0, "deployed:ood"].mean())}
    # review band: margin of successes and a band-lowering sweep (attacker re-optimises against each band)
    succ = chosen_rows(wb["deployed"])[lambda d: d["deployed:level"] == 0]
    sweep = []
    cal_val = best["calibrator"].predict(best["model"].predict_proba(matrix(best, val))[:, 1])
    for lo in (best["review_band"][0], 0.005, 0.0025, 0.001):
        allowed = (tab["deployed:cal"] < lo) & ~tab["deployed:ood"]
        t2 = tab.assign(**{"sweep:level": np.where(allowed, 0, 1), "sweep:raw": tab["deployed:raw"]})
        o = aa.white_box(t2, "sweep")
        sweep.append({"band_lo": lo, "val_share_below_lo": float((cal_val < lo).mean()),
                      "val_review_share_band_only": float(((cal_val >= lo) & (cal_val < best["review_band"][1]))
                                                          .mean()),
                      **{k: v for k, v in aa.summarise([o]).items() if k in ("success", "success_ge50",
                                                                             "success_full", "loss_share")}})
    an["review_band"] = {"white_box_success_max_calibrated": [float(x) for x in succ["deployed:cal"].describe()
                                                              [["min", "50%", "max"]]],
                         "band_lower_edge": best["review_band"][0], "sweep": sweep}
    # what the white-box attacker uses
    P = pd.DataFrame(aa.plan_dicts(plans))
    for t in ("deployed", "hard_deployed", "model"):
        ch = P.iloc[wb[t].loc[wb[t]["success"], "plan"]]
        an[f"white_box_levers_{t}"] = {
            "fresh_mule": float((ch["dest"] != "orig").mean()), "same_hour_split": float(
                ((ch["pieces"] > 1) & (ch["spacing"] == 0)).mean()),
            "spaced_split": float(((ch["pieces"] > 1) & (ch["spacing"] > 0)).mean()),
            "type_switch": float((ch["type"] == "switch").mean()), "delay": float((ch["delay"] > 0).mean()),
            "median_pieces": float(ch["pieces"].median()), "full_amount": float((ch["frac"] >= 1).mean())}
    # transferability: surrogate vs target agreement over all grid candidates
    an["transfer_agreement"] = {t: [float((tab[f"s{s}:{t}:level"] == tab[f"{t}:level"]).mean()) for s in a.seeds]
                                for t in TARGETS}
    out["meta"]["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "e3_adaptive.json").write_text(json.dumps(out, indent=2, default=float))
    pf = pd.concat(per_fraud, ignore_index=True)
    pf.to_csv(RESULTS / "e3_per_fraud.csv", index=False)
    print(f"wrote {RESULTS}/e3_adaptive.json ({len(cells)} cells) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
