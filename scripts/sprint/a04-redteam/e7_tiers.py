"""E7: what the unrealistic capabilities add for an adaptive attacker, and the hardened band's tie-break.

1. Capability tiers. On a reduced grid (1-5 pieces, same hour or an hour apart, no delay; original mule, one fresh
   mule or one per piece; either transfer type) the white-box attacker is run three times on the 58 test frauds:
   REALISTIC (the bank books the destination), UNRESTRICTED (the attacker books it consistently, the legacy
   `consistent_dest` capability, AUD-15) and EXTENDED (realistic plus payments to a colluding merchant, booked 0/0
   like every merchant). The UNRESTRICTED tier also bounds a world where a fresh mule is an ordinary account the bank
   books consistently.
2. The hardened stack's review band. Validation cannot tell the lower edges 0.0227-0.0909 apart and `choose_band`
   takes the most permissive; the white-box attacker is run against the least permissive tied edge as well, using the
   E3 grid table.
3. What each defended stack costs on ordinary traffic: the share of validation rows it sends to review or blocks
   (so that a stack that resists the attacker by reviewing more is not mistaken for a better model), the extra review
   an ensemble-disagreement gate would add, and whether a surrogate-transfer attacker who ignores the gate is caught.

    PY=.../py; $PY scripts/sprint/a04-redteam/e7_tiers.py      # after e3_adaptive.py

Writes experiments/results/a04-redteam/e7_tiers.json. Synthetic data only.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd

from fraud_detection import adaptive_attack as aa
from fraud_detection import config

RESULTS = config.ROOT / "experiments" / "results" / "a04-redteam"
CACHE = config.MODELS_DIR / "a04_cache"
LEVELS = {"pieces": (1, 2, 3, 5), "spacing": (0, 1), "delay": (0,)}


def main():
    t0 = time.time()
    best = joblib.load(config.MODELS_DIR / "best.joblib")
    val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    ledger, _ = aa.ledger_from_splits()
    hard = {**joblib.load(config.MODELS_DIR / "hardened.joblib"), "ood": best["ood"]}
    stacks = {"model": aa.stack_from_bundle(best, "model", deployed=False),
              "deployed": aa.stack_from_bundle(best, "deployed"),
              "hard_deployed_cb": aa.stack_from_bundle(aa.refit_decision(hard, val, band=tuple(best["review_band"])),
                                                       "hdcb")}
    tiers = {
        aa.REALISTIC: aa.grid_plans(LEVELS),
        aa.UNRESTRICTED: aa.grid_plans(LEVELS) + aa.grid_plans(LEVELS, booking="consistent"),
        aa.EXTENDED: aa.grid_plans(LEVELS) + aa.grid_plans({**LEVELS, "dest": ("merchant",), "type": ("PAYMENT",)}),
    }
    out = {"levels": LEVELS, "tiers": {}}
    per = {}
    for tier, plans in tiers.items():
        txns = aa.candidates(frauds, plans, ledger, tag=tier[:1])
        tab = aa.plan_table(txns, frauds, stacks, ledger, capability=tier)
        out["tiers"][tier] = {"plans_per_fraud": len(plans), "transactions": int(len(txns)),
                              "invalid_plans": float((~tab["valid"]).mean())}
        for name in stacks:
            o = aa.white_box(tab, name)
            per[(tier, name)] = o.assign(loss=o.money / o.amount0)
            s = aa.summarise([o])
            out["tiers"][tier][name] = {k: s[k] for k in ("success_ge50", "success_full", "success_full_ci",
                                                           "loss_share", "loss_share_ci")}
            print(f"{tier:13s} {name:17s} full {s['success_full']:.3f} loss {s['loss_share']:.3f}", flush=True)
    out["paired_vs_realistic"] = {
        f"{tier} - realistic | {name}": aa.paired_difference([per[(tier, name)]], [per[(aa.REALISTIC, name)]], "loss")
        for tier in (aa.UNRESTRICTED, aa.EXTENDED) for name in stacks}

    # 2: the hardened band's tie-break, on the E3 grid table
    tab = pd.read_parquet(CACHE / "e3_grid_table.parquet")
    band = {}
    for lo in (0.0909, 0.0682, 0.0455, 0.0227, 0.0091):
        allowed = (tab["hard_deployed:cal"] < lo) & ~tab["hard_deployed:ood"]
        t2 = tab.assign(**{"tie:level": np.where(allowed, aa.ALLOW, aa.REVIEW), "tie:raw": tab["hard_deployed:raw"]})
        base = aa.attempt_outcome(t2, pd.Series(aa.grid_plans().index(aa.Plan()), index=range(len(frauds))), "tie")
        s = aa.summarise([aa.white_box(t2, "tie")])
        band[str(lo)] = {"baseline_allowed": float(base["success"].mean()),
                         **{k: s[k] for k in ("success_ge50", "success_full", "loss_share", "loss_share_ci")}}
        print(f"hardened band lower edge {lo}: baseline allowed {band[str(lo)]['baseline_allowed']:.3f} "
              f"white-box full {s['success_full']:.3f} loss {s['loss_share']:.3f}", flush=True)
    out["hardened_band_lower_edge"] = band

    # 3: the cost of each operating point on ordinary (validation) traffic, and the gate against transfer
    from fraud_detection.features import matrix

    ens = joblib.load(config.MODELS_DIR / "ensemble.joblib")
    cost_stacks = {**stacks,
                   "hard_deployed": aa.stack_from_bundle(aa.refit_decision(hard, val), "hd"),
                   "deployed_ens": aa.stack_from_bundle(best, "de", members=ens["members"], std_gate=0.05)}
    Xv = matrix(best, val)
    yv = val[config.TARGET].to_numpy()
    cache: dict = {}
    cost = {}
    for name, st in cost_stacks.items():
        lv = st.score(Xv, cache)["level"]
        cost[name] = {"val_review_share": float((lv == aa.REVIEW).mean()), "val_block_share": float((lv == aa.BLOCK)
                                                                                                  .mean()),
                      "val_legit_review_share": float((lv[yv == 0] == aa.REVIEW).mean()),
                      "val_frauds_allowed": int(((lv == aa.ALLOW) & (yv == 1)).sum())}
    out["validation_cost"] = cost
    gate = {}
    for s_ in (1001, 1002, 1003):
        if f"s{s_}:deployed:level" in tab:
            o_d = aa.transfer(tab, f"s{s_}:deployed", "deployed")
            o_g = aa.transfer(tab, f"s{s_}:deployed", "deployed_ens")
            gate[s_] = {"transfer_on_deployed_success": float(o_d["success"].mean()),
                        "same_plans_on_gated_stack_success": float(o_g["success"].mean()),
                        "loss_share_deployed": float(o_d["money"].sum() / o_d["amount0"].sum()),
                        "loss_share_gated": float(o_g["money"].sum() / o_g["amount0"].sum())}
    out["ensemble_gate_vs_transfer"] = gate
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "e7_tiers.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"wrote e7_tiers.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
