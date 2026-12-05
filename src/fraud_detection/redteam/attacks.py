"""The attack library: each attack's threat model, and how it chooses a campaign for each victim.

Every constraint-aware attack picks, for each victim, one plan from the same space (`simulator.plan_grid`, plus the
victim's own naive theft). So the attacks differ only in what the attacker knows and how it searches, never in what
it is allowed to do. That is what makes their numbers comparable. Each attack is scored against each system
separately, and an adaptive attacker re-optimises against the system it faces.

`legacy.*` are the five attacks in `adversarial.py`, applied to the test-set frauds exactly as that module applies
them, and checked with the validator. `feature_space` edits the model's input directly. Both are measured and
reported, but they are not constraint-aware, and an invalid result never counts as a successful attack.
"""

import math
import time

import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.redteam import harness as H
from fraud_detection.redteam import simulator as sim

# ---------------------------------------------------------------------------------------------- threat models
# knowledge: what the attacker knows about the system; access: how it learns about the system's decisions;
# adaptivity: static (one plan for all), per-victim (a plan per victim), over-time (learns from outcomes as it goes).
# tier: how plausible the attacker is:
# - realistic: an ordinary gang;
# - organised: needs months of probing or a look-alike dataset;
# - insider: needs the code and models;
# - impossible: its transactions cannot exist.
# The report's "most dangerous realistic attack" is chosen among the realistic and organised tiers only.
THREAT_MODELS = {
    "legacy.partial_drain": dict(
        tier="realistic",
        family="legacy", knowledge="none", access="none", adaptivity="static",
        capabilities="amount (leaves 5-40% behind)",
        realism="realistic action; invalid where the destination was recorded as updated (its record is left stale)",
        constraint_aware=False),
    "legacy.consistent_dest": dict(
        tier="impossible",
        family="legacy", knowledge="none", access="none", adaptivity="static",
        capabilities="sets the destination's recorded new balance", constraint_aware=False,
        realism="not an attacker action: the ledger records destination balances"),
    "legacy.small_amounts": dict(
        tier="realistic",
        family="legacy", knowledge="none", access="none", adaptivity="static",
        capabilities="amount (caps at 1k-10k)",
        realism="realistic action; invalid where the destination was recorded as updated (its record is left stale)",
        constraint_aware=False),
    "legacy.split_transaction": dict(
        tier="impossible",
        family="legacy", knowledge="none", access="none", adaptivity="static",
        capabilities="splits into 2-5 hourly pieces", constraint_aware=False,
        realism="realistic action, but pieces copy the parent's history and destination balances"),
    "legacy.combined": dict(
        tier="impossible",
        family="legacy", knowledge="none", access="none", adaptivity="static",
        capabilities="partial_drain + consistent_dest", constraint_aware=False,
        realism="inherits consistent_dest's impossible edit"),
    "naive": dict(
        tier="realistic",
        family="baseline", knowledge="none", access="none", adaptivity="none",
        capabilities="none: the theft as the world generates it", realism="the test set's frauds",
        constraint_aware=True),
    "folk": dict(
        tier="realistic",
        family="heuristic", knowledge="general fraud folklore", access="none", adaptivity="static",
        capabilities=f"fixed plan {sim.FOLK.key}", realism="cheap, common advice", constraint_aware=True),
    "structuring": dict(
        tier="realistic",
        family="heuristic", knowledge="none: the recipe the online attacker learns from its own outcomes",
        access="none", adaptivity="static (learned or passed on)",
        capabilities=f"fixed plan {sim.STRUCTURING.key}",
        realism="what a gang ends up doing after a month of trial and error, without any model knowledge",
        constraint_aware=True),
    "informed": dict(
        tier="organised",
        family="heuristic", knowledge="architecture, features, thresholds exist, the 200k rule", access="none",
        adaptivity="static", capabilities=f"fixed plan {sim.INFORMED.key}",
        realism="a careful insider without a test harness", constraint_aware=True),
    "blackbox_q50": dict(
        tier="realistic",
        family="black-box", knowledge="plan space only", access="50 campaign attempts, decisions observed",
        adaptivity="static (learned policy)", capabilities="full plan space", constraint_aware=True,
        realism="probing on real victims: every probe is a real theft attempt"),
    "blackbox_q200": dict(
        tier="realistic",
        family="black-box", knowledge="plan space only", access="200 campaign attempts, decisions observed",
        adaptivity="static (learned policy)", capabilities="full plan space", constraint_aware=True,
        realism="a gang operating for weeks"),
    "blackbox_q1000": dict(
        tier="organised",
        family="black-box", knowledge="plan space only", access="1000 campaign attempts, decisions observed",
        adaptivity="static (learned policy)", capabilities="full plan space", constraint_aware=True,
        realism="an organised operation over months"),
    "surrogate": dict(
        tier="organised",
        family="transfer", knowledge="features and model family; own data from the same world",
        access="none (no queries)", adaptivity="per-victim", capabilities="full plan space",
        constraint_aware=True, realism="a leaked or public look-alike dataset"),
    "whitebox": dict(
        tier="insider",
        family="white-box", knowledge="everything: models, calibrators, bands, OOD, ensemble, rules, catch rate",
        access="exact offline evaluation", adaptivity="per-victim", capabilities="full plan space",
        constraint_aware=True, realism="upper bound for a realistic attacker (an insider with the code)"),
    "whitebox_budget": dict(
        tier="insider",
        family="white-box", knowledge="everything", access="exact offline evaluation", adaptivity="per-victim",
        capabilities="no new mule accounts, at most 2 transactions", constraint_aware=True,
        realism="an insider without money or mule network"),
    "online": dict(
        tier="realistic",
        family="adaptive", knowledge="plan space only", access="its own past outcomes",
        adaptivity="over time (bandit over 24 plans, mule pool with state)", capabilities="24 plans",
        constraint_aware=True, realism="a gang that learns month by month; victims report thefts"),
    "review_flood": dict(
        tier="insider",
        family="system-level", knowledge="everything", access="exact offline evaluation",
        adaptivity="per-victim", capabilities="white-box plans plus decoy transactions that land in review",
        constraint_aware=True, realism="decoys are the attacker's own money moving between its own accounts"),
    "feature_space": dict(
        tier="impossible",
        family="upper bound", knowledge="model", access="exact", adaptivity="per-victim",
        capabilities="any 3 engineered features set to typical legitimate values", constraint_aware=False,
        realism="impossible: edits features the ledger computes"),
}
ATTACKS = tuple(THREAT_MODELS)


# ---------------------------------------------------------------------------------------------- selection
def by_plan(out: pd.DataFrame, key: str) -> pd.DataFrame:
    """The campaign each victim gets under a fixed plan."""
    return out[out["plan"] == key].drop_duplicates("victim").sort_values("victim")


def best_per_victim(out: pd.DataFrame, mask: np.ndarray | None = None, score: str = "net") -> pd.DataFrame:
    """For each victim, the candidate campaign with the highest expected `score` (the white-box choice).
    Ties go to fewer transactions, then to the earlier plan in the grid."""
    o = out if mask is None else out[mask]
    o = o.assign(_neg_pieces=-o["n_pieces"])
    o = o.sort_values([score, "_neg_pieces"], ascending=[False, False], kind="stable")
    return o.drop_duplicates("victim").drop(columns="_neg_pieces").sort_values("victim")


def budget_mask(out: pd.DataFrame) -> np.ndarray:
    return ((out["mule"] == "reused") & ~out["rotate"].astype(bool) & (out["n_pieces"] <= 2)
            & (out["plan"] != "naive")).to_numpy()


def grid_mask(out: pd.DataFrame) -> np.ndarray:
    return (out["plan"] != "naive").to_numpy()


def whitebox_mask(out: pd.DataFrame) -> np.ndarray:
    """The white-box attacker may also keep the victim's own theft when no plan in the grid beats it."""
    return np.ones(len(out), dtype=bool)


# ---------------------------------------------------------------------------------------------- black box
def sample_campaign(arena: H.Arena, system: str, campaign: int, rng: np.random.Generator,
                    catch: float = H.CATCH_RATE) -> float:
    """One realised attempt: what the attacker actually observes and earns. Returns net / balance."""
    p = arena.pieces
    lo, hi = np.searchsorted(p["campaign"].to_numpy(), [campaign, campaign + 1])
    probs = arena.probs[system][lo:hi]
    amt, step = p["amount"].to_numpy()[lo:hi], p["step"].to_numpy()[lo:hi]
    camp = arena.camps.iloc[campaign]
    bal = float(arena.victims["balance"].iloc[int(camp["victim"])])
    notice_at = step[0] + rng.exponential(1 / sim.NOTICE_HAZARD)
    money = 0.0
    for i in range(hi - lo):
        if step[i] >= notice_at:
            break
        u = rng.random()
        if u < probs[i, 2]:
            break  # blocked
        if u < probs[i, 2] + probs[i, 1] and rng.random() < catch:
            break  # reviewed and caught
        money += amt[i]
    n_mules = (hi - lo) if bool(camp["rotate"]) else 1
    return (money - n_mules * sim.MULE_COST[camp["mule"]]) / bal


def blackbox(probe: H.Arena, system: str, plans: list[str], queries: int, rng: np.random.Generator) -> dict:
    """Successive halving over plans, each pull a real attempt on a random probe victim.

    Starts from a random subset of plans (as many as a quarter of the budget allows, at least 4) and halves the
    field each round, keeping the plans with the best mean observed return (net of mule costs, as a share of the
    victim's balance: the attacker's own objective). Whatever budget the schedule leaves is spent on the surviving
    plans, and the choice is the best survivor, never a plan the search already dropped."""
    t = time.time()
    camps = probe.camps
    n_v = len(probe.victims)
    index = {(int(v), k): i for i, (v, k) in enumerate(zip(camps["victim"], camps["plan"], strict=True))}
    arms = list(rng.choice(plans, size=min(len(plans), max(4, queries // 4)), replace=False))
    rounds = max(1, math.ceil(math.log2(len(arms))))
    total, n = {a: 0.0 for a in arms}, {a: 0 for a in arms}
    used = 0

    def pull(a):
        nonlocal used
        v = int(rng.integers(0, n_v))
        total[a] += sample_campaign(probe, system, index[(v, a)], rng)
        n[a] += 1
        used += 1

    def mean(a):
        return total[a] / n[a] if n[a] else -np.inf

    for r in range(rounds):
        per_arm = max(1, (queries - used) // max(1, len(arms) * (rounds - r)))
        for a in arms:
            for _ in range(per_arm):
                if used >= queries:
                    break
                pull(a)
        if len(arms) > 1:
            arms = sorted(arms, key=lambda a: -mean(a))[: max(1, len(arms) // 2)]
        if used >= queries or len(arms) == 1:
            break
    k = 0
    while used < queries:  # the rest of the budget refines the survivors' estimates
        pull(arms[k % len(arms)])
        k += 1
    best = max(arms, key=lambda a: (mean(a), n[a]))
    tried = [a for a in total if n[a]]
    return {"plan": best, "queries": used, "observed_return": mean(best), "seconds": time.time() - t,
            "plans_tried": len(tried)}


# ---------------------------------------------------------------------------------------------- surrogate
def train_surrogate(seed: int, rows: int = 300_000):
    """The attacker's own model: same features, its own data from the same world (a new generator seed), a model of
    the same family with default settings, and a cost threshold tuned on its own holdout. It knows nothing about the
    defender's calibrator, review band, OOD detector, ensemble or rules."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    from fraud_detection.evaluate import tune_threshold
    from fraud_detection.features import engineer, to_matrix
    from fraud_detection.sequence import add_account_history
    from fraud_detection.synth import generate

    df = add_account_history(generate(rows, 0.0013, seed=10_000 + seed).sort_values("step", kind="stable"))
    X, y = to_matrix(engineer(df.drop(columns=["isFlaggedFraud"])))
    X = X.astype(float)
    rng = np.random.default_rng(seed)
    hold = rng.random(len(X)) < 0.2
    m = HistGradientBoostingClassifier(random_state=seed).fit(X[~hold], y[~hold])
    thr, _ = tune_threshold(y[hold].to_numpy(), m.predict_proba(X[hold])[:, 1])
    return {"model": m, "columns": list(X.columns), "threshold": thr}


def surrogate_choice(arena: H.Arena, surrogate: dict) -> pd.DataFrame:
    """Each victim's plan chosen against the surrogate (block if its score >= its threshold, otherwise allow)."""
    from fraud_detection.features import matrix
    from fraud_detection.redteam.systems import RAW

    X = matrix(surrogate, arena.rows[[c for c in RAW if c in arena.rows]])
    blocked = surrogate["model"].predict_proba(X)[:, 1] >= surrogate["threshold"]
    d = np.where(blocked, "block", "allow")
    probs = H.piece_probs(arena.rows, arena.pieces, d)
    out = H.outcomes(arena.pieces, probs, arena.camps, arena.victims["balance"].to_numpy(float))
    chosen = best_per_victim(out, whitebox_mask(out))
    return chosen[["victim", "plan"]]


# ---------------------------------------------------------------------------------------------- feature space
def feature_space(stack, arena: H.Arena, legit_X: pd.DataFrame, edits: int = 3) -> tuple[pd.DataFrame, list]:
    """Greedy edit of up to `edits` engineered features of each victim's naive transaction, each set to the
    25th, 50th or 75th percentile of legitimate traffic, choosing at each step the edit that most lowers the
    baseline model's score. Returns the edited components and the edits made. Invalid by construction (V12)."""
    from fraud_detection.features import matrix
    from fraud_detection.redteam.systems import RAW, add_realtime, components_from_matrix

    naive_ids = np.flatnonzero(arena.camps["plan"].to_numpy() == "naive")
    sel = arena.rows["campaign"].isin(naive_ids).to_numpy()
    rows = arena.rows[sel]
    X = matrix(stack.best, rows[[c for c in RAW if c in rows]]).reset_index(drop=True)
    cands = [c for c in X.columns if not c.startswith("type_")]
    q = legit_X[cands].quantile([0.25, 0.5, 0.75])
    model = stack.best["model"]
    done = [[] for _ in range(len(X))]
    for _ in range(edits):
        base = model.predict_proba(X)[:, 1]
        best_p, best_edit = base.copy(), [None] * len(X)
        for c in cands:
            for qq in q.index:
                Xt = X.copy()
                Xt[c] = q.loc[qq, c]
                p = model.predict_proba(Xt)[:, 1]
                better = p < best_p - 1e-9
                best_p = np.where(better, p, best_p)
                for i in np.flatnonzero(better):
                    best_edit[i] = (c, float(q.loc[qq, c]))
        for i, e in enumerate(best_edit):
            if e is not None:
                X.loc[i, e[0]] = e[1]
                done[i].append(e[0])
    comp = add_realtime(components_from_matrix(stack, X), rows.reset_index(drop=True))
    return comp, done


ONLINE_ARMS = [sim.Plan(t, 0.9, cap, gap, mule, False) for t in sim.TYPES for cap in (sim.NO_CAP, 50_000.0)
               for gap in (0, 25) for mule in sim.MULE_KINDS]


def _config_seed(seed: int, salt: int) -> np.random.Generator:
    return np.random.default_rng([config.SEED, seed, salt])
