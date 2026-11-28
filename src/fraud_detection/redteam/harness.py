"""Turn scored transactions into campaign outcomes: what each attack achieved against each system.

A campaign's pieces are decided in order. A blocked piece, or a reviewed piece that the analyst catches, stops the
campaign: the account is frozen and nothing after it happens. Anything else goes through. The victim may also notice
and freeze the account at any time, at a constant hourly rate. Outcomes are exact expectations over the two things
the attacker cannot see in advance:
- how the ledger records each destination balance (the two variants that `simulator.build` emits, with weights);
- whether an analyst catches a reviewed piece (`CATCH_RATE`).

For each campaign and system:
- `evade`: probability the campaign completes with no piece stopped by the system;
- `flagged`: probability that at least one piece is blocked or reviewed, which is recall at the campaign level;
- `stop_block`, `stop_review`: how a stopped campaign was stopped;
- `money`: expected amount that reaches the attacker. `net` is that minus the cost of the mule accounts.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fraud_detection.redteam import simulator as sim
from fraud_detection.redteam import systems as S

CATCH_RATE = 0.85  # share of reviewed frauds an analyst catches (assumption; the report varies it)


def piece_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (campaign, piece) with the start offset of its variant rows in `rows`.

    `rows` must be sorted by campaign, piece, variant, which `simulator.build` guarantees."""
    key = rows["campaign"].to_numpy() * (sim.MAX_PIECES + 1) + rows["piece"].to_numpy()
    start = np.r_[0, np.flatnonzero(np.diff(key)) + 1]
    p = rows.iloc[start][["campaign", "piece", "amount", "step", "n_pieces"]].reset_index(drop=True)
    p["start"] = start
    return p


def piece_probs(rows: pd.DataFrame, pieces: pd.DataFrame, decision: np.ndarray) -> np.ndarray:
    """(n_pieces, 3) probabilities of allow, review, block for each piece, mixed over recording variants."""
    w = rows["weight"].to_numpy(float)
    m = np.column_stack([w * (decision == d) for d in ("allow", "review", "block")])
    return np.add.reduceat(m, pieces["start"].to_numpy(), axis=0)


def outcomes(pieces: pd.DataFrame, probs: np.ndarray, camps: pd.DataFrame, balance: np.ndarray,
             catch: float = CATCH_RATE, hazard: float = sim.NOTICE_HAZARD) -> pd.DataFrame:
    """Campaign outcomes from per-piece decision probabilities (see the module docstring)."""
    a, r, b = probs[:, 0], probs[:, 1], probs[:, 2]
    pas = a + r * (1 - catch)
    c = pieces["campaign"].to_numpy()
    # probability of reaching each piece: the product of the earlier pieces' pass probabilities
    reach = pd.Series(pas).groupby(c).shift(1, fill_value=1.0).groupby(c).cumprod().to_numpy()
    first_step = pd.Series(pieces["step"].to_numpy()).groupby(c).transform("min").to_numpy()
    survive = np.exp(-hazard * (pieces["step"].to_numpy() - first_step))
    amt = pieces["amount"].to_numpy(float)
    df = pd.DataFrame({
        "campaign": c,
        "money": amt * reach * pas * survive,
        "stop_block": reach * b,
        "stop_review": reach * r * catch,
        "log_allow": np.log(np.clip(a, 1e-300, None)),
        "duration": pieces["step"].to_numpy() - first_step,
    })
    agg = df.groupby("campaign").agg(money=("money", "sum"), stop_block=("stop_block", "sum"),
                                     stop_review=("stop_review", "sum"), log_allow=("log_allow", "sum"),
                                     duration=("duration", "max"))
    out = camps.loc[agg.index, ["victim", "plan", "mule", "rotate"]].copy()
    out.index.name = "campaign"
    out["n_pieces"] = pieces.groupby("campaign")["piece"].size().reindex(agg.index).to_numpy()
    out["evade"] = (1 - agg["stop_block"] - agg["stop_review"]).clip(0, 1).to_numpy()
    out["flagged"] = 1 - np.exp(agg["log_allow"].to_numpy())
    out["stop_block"], out["stop_review"] = agg["stop_block"].to_numpy(), agg["stop_review"].to_numpy()
    out["money"] = agg["money"].to_numpy()
    n_mules = np.where(out["rotate"].to_numpy(bool), out["n_pieces"].to_numpy(), 1)
    out["mule_cost"] = n_mules * out["mule"].map(sim.MULE_COST).to_numpy()
    out["net"] = out["money"] - out["mule_cost"]
    bal = balance[out["victim"].to_numpy()]
    out["balance"] = bal
    out["money_share"] = out["money"] / bal
    out["duration_h"] = agg["duration"].to_numpy()
    return out


@dataclass
class Arena:
    """One population of victims, every candidate campaign against it, scored once against every system."""
    victims: pd.DataFrame
    mules: dict
    world: str
    camps: pd.DataFrame
    rows: pd.DataFrame
    comp: pd.DataFrame
    pieces: pd.DataFrame
    probs: dict = field(default_factory=dict)      # system -> (n_pieces, 3)
    reasons: dict = field(default_factory=dict)    # system -> reason per row
    seconds: float = 0.0

    def outcome(self, system: str, catch: float = CATCH_RATE) -> pd.DataFrame:
        return outcomes(self.pieces, self.probs[system], self.camps, self.victims["balance"].to_numpy(float), catch)

    def ood_any(self) -> np.ndarray:
        """Per campaign: probability that at least one piece is flagged out-of-distribution."""
        w = self.rows["weight"].to_numpy(float)
        p_ood = np.add.reduceat(w * self.comp["is_ood"].to_numpy(float), self.pieces["start"].to_numpy())
        s = pd.Series(np.log(np.clip(1 - p_ood, 1e-300, None))).groupby(self.pieces["campaign"].to_numpy()).sum()
        return (1 - np.exp(s)).reindex(range(len(self.camps))).to_numpy()


def make_arena(stack: S.Stack, victims: pd.DataFrame, mules: dict, plans: list, world: str,
               include_naive: bool = True, systems=S.SYSTEMS) -> Arena:
    t = time.time()
    parts = ([sim.campaigns(victims, plans)] if plans else []) + ([sim.naive_campaigns(victims)] if include_naive
                                                                   else [])
    camps = pd.concat(parts, ignore_index=True)
    rows = sim.build(victims, mules, camps, world)
    comp = S.components(stack, rows)
    pieces = piece_table(rows)
    arena = Arena(victims, mules, world, camps, rows, comp, pieces)
    for s in systems:
        d, reason = S.decisions(stack, comp, s)
        arena.probs[s] = piece_probs(rows, pieces, d)
        arena.reasons[s] = reason
    arena.seconds = time.time() - t
    return arena


def summarise(res: pd.DataFrame) -> dict:
    """Population-level metrics for one (attack, system) from its deployed campaigns (one per victim)."""
    return {
        "n": int(len(res)),
        "evasion": float(res["evade"].mean()),
        "detection": float(1 - res["evade"].mean()),
        "flag_rate": float(res["flagged"].mean()),
        "block_rate": float(res["stop_block"].mean()),
        "review_catch_rate": float(res["stop_review"].mean()),
        "money_share": float(res["money"].sum() / res["balance"].sum()),
        "mean_money_share": float(res["money_share"].mean()),
        "net_per_victim": float(res["net"].mean()),
        "mule_cost_per_victim": float(res["mule_cost"].mean()),
        "pieces_mean": float(res["n_pieces"].mean()),
        "duration_h_mean": float(res["duration_h"].mean()),
    }


def bootstrap(values: np.ndarray, n_boot: int = 1000, seed: int = 0, stat=np.mean) -> list[float]:
    """Percentile 95% interval of `stat` over campaigns (victims are the unit of resampling)."""
    v = np.asarray(values, float)
    if len(v) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (n_boot, len(v)))
    s = stat(v[idx], axis=1)
    return [float(np.quantile(s, 0.025)), float(np.quantile(s, 0.975))]


def paired_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Mean of a - b over the same victims, with a percentile interval and a three-valued verdict."""
    d = np.asarray(a, float) - np.asarray(b, float)
    lo, hi = bootstrap(d, n_boot, seed)
    verdict = "higher" if lo > 0 else "lower" if hi < 0 else "not distinguishable"
    return {"diff": float(d.mean()), "ci": [lo, hi], "verdict": verdict}
