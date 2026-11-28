"""E6: which levers the adaptive attacker needs, and what the OOD detector actually catches (post-hoc, light).

1. Capability ablations on the E3 grid table: the white-box optimum when the attacker is denied one lever (fresh
   mules, same-hour splitting, splitting at all, the type switch, delay), with paired bootstrap intervals against
   the full lever set, for the model alone, the deployed stack and the hardened stacks.
2. Feature ablation of a single transfer: the original fraud with the destination history zeroed, with the
   destination's booked balance set to that of a new account, and both (a fresh mule), on the deployed stack.
3. The OOD-unaware attacker (best plan against the deployed rule without the OOD override): for the plans the OOD
   detector stops, which component fires (isolation forest or envelope) and which features leave the envelope.

    PY=.../py; $PY scripts/sprint/a04-redteam/e6_mechanisms.py      # after e3_adaptive.py

Writes experiments/results/a04-redteam/e6_mechanisms.json. Synthetic data only.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd

from fraud_detection import adaptive_attack as aa
from fraud_detection import config
from fraud_detection.features import matrix
from fraud_detection.ood import flag_components, ood_score, range_violations

RESULTS = config.ROOT / "experiments" / "results" / "a04-redteam"
CACHE = config.MODELS_DIR / "a04_cache"


def main():
    t0 = time.time()
    best = joblib.load(config.MODELS_DIR / "best.joblib")
    test = pd.read_parquet(config.PROCESSED_DIR / "test.parquet").reset_index(drop=True)
    frauds = test[test[config.TARGET] == 1].reset_index(drop=True)
    ledger, _ = aa.ledger_from_splits()
    plans = aa.grid_plans()
    P = pd.DataFrame(aa.plan_dicts(plans)).add_prefix("p_")
    P["plan"] = np.arange(len(plans))
    tab = pd.read_parquet(CACHE / "e3_grid_table.parquet").merge(P, on="plan")
    out = {}

    # 1 ------------------------------------------------------------ capability ablations
    subsets = {
        "all realistic levers": np.ones(len(tab), bool),
        "no fresh mule": (tab.p_dest == "orig").to_numpy(),
        "no same-hour split": ((tab.p_spacing > 0) | (tab.p_pieces == 1)).to_numpy(),
        "no split (one transaction)": (tab.p_pieces == 1).to_numpy(),
        "no type switch": (tab.p_type == "orig").to_numpy(),
        "no delay": (tab.p_delay == 0).to_numpy(),
        "one transaction, original mule (amount + timing + type only)": ((tab.p_pieces == 1)
                                                                       & (tab.p_dest == "orig")).to_numpy(),
    }
    abl = {}
    for target in ("model", "deployed", "hard_deployed", "hard_deployed_cb"):
        full = aa.white_box(tab, target).assign(loss=lambda d: d.money / d.amount0)
        full["full_amount"] = full["success"] & (full["money_share"] >= 0.999)
        abl[target] = {}
        for name, m in subsets.items():
            o = aa.white_box(tab[m], target).assign(loss=lambda d: d.money / d.amount0)
            o["full_amount"] = o["success"] & (o["money_share"] >= 0.999)
            s = aa.summarise([o])
            abl[target][name] = {k: s[k] for k in ("success_ge50", "success_full", "success_full_ci", "loss_share",
                                                   "loss_share_ci")}
            if name != "all realistic levers":
                abl[target][name]["paired_full_amount_vs_all"] = aa.paired_difference(
                    [o.assign(full_amount=o.full_amount.astype(float))],
                    [full.assign(full_amount=full.full_amount.astype(float))], "full_amount")
                abl[target][name]["paired_loss_vs_all"] = aa.paired_difference([o], [full], "loss")
            print(f"{target:17s} {name:62s} full {s['success_full']:.3f} loss {s['loss_share']:.3f}", flush=True)
    out["capability_ablation"] = abl

    # 2 ------------------------------------------------------------ feature ablation of one transfer
    st = aa.stack_from_bundle(best, "deployed")
    mode = aa.booking_mode(frauds)
    dest_hist = [c for c in aa.HISTORY if c.startswith("dest")]
    variants = {"original": frauds.copy()}
    v = frauds.copy(); v[dest_hist] = 0; variants["destination history zeroed"] = v
    v = frauds.copy(); v["oldbalanceDest"] = 0.0
    v["newbalanceDest"] = np.where(mode == "consistent", v["amount"], 0.0); variants["new-account balance"] = v
    v = variants["new-account balance"].copy(); v[dest_hist] = 0; variants["both (fresh mule)"] = v
    v = frauds.copy(); v["type"] = np.where(frauds["type"] == "TRANSFER", "CASH_OUT", "TRANSFER")
    variants["type switched"] = v
    fa = {}
    for name, df in variants.items():
        s = st.score(matrix(best, df[aa.RAW + aa.HISTORY]))
        fa[name] = {"raw_below_threshold": float((s["raw"] < best["threshold"]).mean()),
                    "allowed": float((s["level"] == aa.ALLOW).mean()),
                    "review": float((s["level"] == aa.REVIEW).mean()),
                    "blocked": float((s["level"] == aa.BLOCK).mean()), "ood": float(s["ood"].mean()),
                    "median_raw": float(np.median(s["raw"]))}
    out["single_transfer_feature_ablation"] = fa
    out["frauds_with_destination_history"] = float((frauds["dest_prior_txns"] > 0).mean())
    out["booking_modes"] = pd.Series(mode).value_counts().to_dict()

    # 3 ------------------------------------------------------------ what OOD catches
    naive = aa.attempt_outcome(tab, aa._best(tab, "deployed_noood"), "deployed")
    noood = aa.attempt_outcome(tab, aa._best(tab, "deployed_noood"), "deployed_noood")
    mask = noood["success"].to_numpy() & ~naive["success"].to_numpy()
    stopped = naive[mask]
    comp = {"ood_unaware_successes_without_ood": int(noood["success"].sum()),
            "of_which_stopped_by_ood": int(len(stopped))}
    if len(stopped):
        pl = {j: [plans[int(p)]] for j, p in enumerate(stopped["plan"])}
        fr = frauds.iloc[stopped["fraud"].to_numpy()].reset_index(drop=True)
        txns = aa.candidates(fr, pl, ledger, tag="E6")
        X = matrix(best, txns[aa.RAW + aa.HISTORY])
        comp["component_rates_over_pieces"] = flag_components(best, X)
        viol = range_violations(best["ood"]["bounds"], X)
        comp["features_out_of_envelope_share"] = {c: float(viol[c].mean()) for c in viol.columns if viol[c].any()}
        iso = ood_score(best["ood"]["detector"], X) >= best["ood"]["cutoff"]
        comp["isolation_forest_pieces_amount_median"] = float(txns.loc[iso, "amount"].median()) if iso.any() else None
        comp["stopped_plan_money_share_median"] = float(noood.loc[mask, "money_share"].median())
        comp["stopped_plans_amount0_median"] = float(stopped["amount0"].median())
        comp["all_frauds_amount0_median"] = float(frauds["amount"].median())
    out["ood_catches"] = comp
    out["seconds"] = round(time.time() - t0, 1)
    (RESULTS / "e6_mechanisms.json").write_text(json.dumps(out, indent=2, default=float))
    print(json.dumps({k: out[k] for k in ("single_transfer_feature_ablation", "ood_catches")}, indent=1,
                     default=float))
    print(f"wrote e6_mechanisms.json in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
