"""Failure analysis: for each successful attack, what changed, why it got through, and what would have stopped it.

For an example campaign (an attack's choice for one victim that evades a system), this module records:
- the original transaction, which is the victim's naive theft, and the modified transactions, with every gate's
  value on each piece;
- the plan dimensions the attacker changed, and which of them is decisive. Each changed dimension is reverted to
  the naive value on its own, and its effect on evasion is measured;
- the features that moved the model's score, from SHAP on the first piece, attack against naive;
- the weakest component, meaning the gate closest to firing and what decided the outcome;
- whether it was preventable:
  - by the model's own score at an acceptable review cost, judged by how much legitimate traffic scores at least
    as high;
  - by the proposed real-time rules (S5);
  - only by controls outside the model.
"""

import numpy as np
import pandas as pd

from fraud_detection.explain import attributions
from fraud_detection.features import matrix
from fraud_detection.redteam import harness as H
from fraud_detection.redteam import simulator as sim
from fraud_detection.redteam import systems as S

REVIEW_COST_OK = 0.005  # a legitimate review share the business already accepts (calibration.py's budget)
PIECE_COLS = ["piece", "step", "type", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest",
              "newbalanceDest", "dest_prior_txns", "dest_prior_txns_24h", "orig_prior_txns", "rt_orig_txns_24h"]
GATE_COLS = ["p_best", "cal_best", "p_hard", "cal_hard", "ood_score", "is_ood", "ens_std", "rule_transfer",
             "rule_drain", "rule_velocity", "rt_velocity", "rt_drain"]
RECOMMEND = {
    "threshold": "review on the model's raw score at this level (the calibrated score is a step function that "
                 "ties it with most legitimate traffic): legitimate traffic above it is within the review budget",
    "realtime_rule": "count the origin's outgoing transactions in real time (the same hour included) and review "
                     "the third within 24 hours or a 24-hour outflow over 80% of the balance (S5)",
    "outside_model": "no score threshold separates it from legitimate traffic at an acceptable cost; it needs a "
                     "control outside the model: a hold or out-of-band confirmation for transfers to a payee the "
                     "victim has never paid, or limits on new-mule onboarding",
    "blocklist": "remember mule accounts reported by victims; the attack depends on reusing a known mule",
}


def _cal_col(system: str) -> str:
    return "cal_hard" if system in S.HARDENED else (
        "cal_api" if system == "S2a_as_served" else "cal_best")


def _raw_col(system: str) -> str:
    """The uncalibrated model score a system thresholds through its calibrator. Preventability is judged on it:
    the isotonic calibrators are step functions whose flat steps tie most legitimate traffic with the attack."""
    return "p_hard" if system in S.HARDENED else ("p_api" if system == "S2a_as_served" else "p_best")


def _bundle(stack: S.Stack, system: str) -> dict:
    return stack.hardened if system in S.HARDENED else stack.best


def naive_plan(victim: pd.Series) -> sim.Plan:
    return sim.Plan(victim["naive_type"], float(victim["naive_take"]), sim.NO_CAP, 0, victim["naive_mule"], False)


def changed_dims(plan: sim.Plan, naive: sim.Plan) -> dict:
    out = {}
    for f in ("type", "take", "cap", "gap", "mule", "rotate"):
        a, b = getattr(plan, f), getattr(naive, f)
        if (abs(a - b) > 1e-9) if isinstance(a, float) else a != b:
            out[f] = {"naive": None if b == sim.NO_CAP else b, "attack": None if a == sim.NO_CAP else a}
    return out


def plan_from_row(c: pd.Series) -> sim.Plan:
    return sim.Plan(c["type"], float(c["take"]), float(c["cap"]), int(c["gap"]), c["mule"], bool(c["rotate"]))


def _pieces(arena: H.Arena, cid: int, system: str, stack: S.Stack) -> list[dict]:
    rows = arena.rows[arena.rows["campaign"] == cid]
    comp = arena.comp.loc[rows.index]
    d, reason = S.decisions(stack, comp, system)
    tab = rows[[c for c in PIECE_COLS if c in rows]].copy()
    for c in GATE_COLS + ["cal_api"]:
        tab[c] = comp[c].to_numpy()
    tab["variant"], tab["weight"] = rows["variant"].to_numpy(), rows["weight"].to_numpy()
    tab["decision"], tab["reason"] = d, reason
    return tab.to_dict("records")


def explain(stack: S.Stack, arena: H.Arena, out: pd.DataFrame, cid: int, system: str, legit_cal: dict) -> dict:
    camp = arena.camps.loc[cid]
    v = int(camp["victim"])
    victim = arena.victims.iloc[v]
    naive_ids = np.flatnonzero((arena.camps["victim"].to_numpy() == v) & (arena.camps["plan"].to_numpy() == "naive"))
    plan, naive = plan_from_row(camp), naive_plan(victim)
    dims = changed_dims(plan, naive)
    res = out.loc[cid]

    # decisive dimension: revert one changed dimension at a time
    reverts = {}
    if dims:
        alt = []
        for f in dims:
            kw = plan.as_dict()
            kw["cap"] = plan.cap
            kw[f] = getattr(naive, f)
            alt.append((f, sim.Plan(**kw)))
        one = arena.victims.iloc[[v]].reset_index(drop=True)
        mules = {k: m[v:v + 1] for k, m in arena.mules.items()}
        a1 = H.make_arena(stack, one, mules, [p for _, p in alt], arena.world, include_naive=False, systems=[system])
        o1 = a1.outcome(system)
        for (f, _p), (_, r) in zip(alt, o1.iterrows(), strict=True):
            reverts[f] = {"evade": float(r["evade"]), "money_share": float(r["money_share"])}
    decisive = min(reverts, key=lambda f: reverts[f]["evade"]) if reverts else None

    # SHAP on the first piece (the unchanged-recording variant where there are two)
    bundle = _bundle(stack, system)
    first = arena.rows[(arena.rows["campaign"] == cid) & (arena.rows["piece"] == 0)].iloc[[0]]
    base = arena.rows[arena.rows["campaign"].isin(naive_ids) & (arena.rows["piece"] == 0)].iloc[[0]]
    X = matrix(bundle, pd.concat([first, base])[[c for c in S.RAW if c in first]])
    contrib, method = attributions(bundle, X)
    delta = contrib[0] - contrib[1]
    order = np.argsort(delta)[:5]
    shap_moves = [{"feature": X.columns[j], "naive_value": float(X.iloc[1, j]), "attack_value": float(X.iloc[0, j]),
                   "contribution_change": float(delta[j])} for j in order]

    # gates: the piece with the highest score, and how far each gate was from firing on it
    rows = arena.rows[arena.rows["campaign"] == cid]
    comp = arena.comp.loc[rows.index]
    cal_col = _cal_col(system)
    top = comp[cal_col].idxmax()
    band = stack.hard_band if cal_col == "cal_hard" else stack.best["review_band"]
    margins = {
        "score_vs_review_edge": float(np.log(max(comp.loc[top, cal_col], 1e-9) / band[0])),
        "ood_score_minus_cutoff": float(comp.loc[top, "ood_score"] - stack.best["ood"]["cutoff"]),
        "ensemble_std_minus_review": float(comp.loc[top, "ens_std"] - S.STD_REVIEW),
        "largest_amount_vs_200k_rule": float(rows["amount"].max() - 200_000),
    }
    p = arena.probs[system][arena.pieces["campaign"].to_numpy() == cid]
    if (p[:, 0] > 0.99).all():
        weakest = f"every gate: no piece was blocked or reviewed (score {margins['score_vs_review_edge']:+.2f} " \
                  "log-units from the review edge)"
    elif p[:, 2].max() < 1e-9:
        weakest = "the analyst: pieces were reviewed but a reviewed fraud is missed with probability " \
                  f"{1 - H.CATCH_RATE:.2f}, and the campaign made several chances"
    else:
        weakest = "partly stopped: some recording variants were blocked"

    # preventability
    raw_col = _raw_col(system)
    attack_max = float(comp[raw_col].max())
    exceed = float((legit_cal[raw_col] >= attack_max).mean())
    # a real-time rule the system does not already have would fire on some piece
    rt = any(bool(comp[g].any()) for g in ("rt_velocity", "rt_drain") if g not in S.RT_GATES.get(system, ()))
    if exceed <= REVIEW_COST_OK:
        cls = "threshold"
    elif rt:
        cls = "realtime_rule"
    else:
        cls = "outside_model"
    return {
        "world": arena.world, "system": system, "campaign": int(cid), "victim": v,
        "victim_balance": float(victim["balance"]), "takeover_step": int(victim["step"]),
        "plan": plan.key, "naive_plan": naive.key, "changed": dims, "decisive_change": decisive,
        "revert_one_change": reverts,
        "outcome": {k: float(res[k]) for k in ("evade", "flagged", "money_share", "net", "n_pieces")},
        "naive_outcome": {k: float(out.loc[naive_ids[0], k]) for k in ("evade", "flagged", "money_share")},
        "modified": _pieces(arena, cid, system, stack), "original": _pieces(arena, int(naive_ids[0]), system, stack),
        "explanation_method": method, "score_moves": shap_moves, "gate_margins": margins, "weakest": weakest,
        "legit_share_scoring_higher": exceed, "preventable": cls, "recommendation": RECOMMEND[cls],
    }


def analyse(stack: S.Stack, keep: dict, cfg: dict, clean: pd.DataFrame, legit_X: pd.DataFrame) -> list[dict]:
    acfg = cfg.get("analysis", {})
    attacks = acfg.get("attacks", ["whitebox", "blackbox_q1000", "surrogate", "informed"])
    systems = acfg.get("systems", ["S2_deployed", "S3_full_hardened", "S5_proposed"])
    k = acfg.get("examples_per_pair", 3)
    lc = S.components_from_matrix(stack, legit_X)
    legit_cal = {c: lc[c].to_numpy() for c in ("cal_best", "cal_hard", "cal_api", "p_best", "p_hard", "p_api")}
    examples = []
    for _world, kept in keep.items():
        arena, chosen = kept["arena"], kept.get("chosen", {})
        outs = {s: arena.outcome(s) for s in systems if s in arena.probs}
        for attack in attacks:
            for system in systems:
                ch = chosen.get((attack, system))
                if ch is None or system not in outs:
                    continue
                win = ch[(ch["evade"] >= 0.5) & (ch["plan"] != "naive")].sort_values("money", ascending=False)
                for cid in win.index[:k]:
                    ex = explain(stack, arena, outs[system], int(cid), system, legit_cal)
                    ex["attack"] = attack
                    examples.append(ex)
    return examples


def weakest_components(camp: pd.DataFrame) -> list[dict]:
    """Across every deployed campaign: of the expected successful thefts, the share that no gate ever flagged
    (the model and every rule were blind) versus the share that was flagged and passed review."""
    out = []
    sv = camp[camp["population"] == "synthetic_victims"]
    for (world, attack, system), g in sv.groupby(["world", "attack", "system"]):
        ev = g["evade"].sum()
        blind = (1 - g["flagged"]).clip(lower=0).sum()
        out.append({"world": world, "attack": attack, "system": system,
                    "blind_share": float(min(blind / ev, 1.0)) if ev > 0 else None,
                    "passed_review_share": float(max(1 - blind / ev, 0.0)) if ev > 0 else None})
    return out
