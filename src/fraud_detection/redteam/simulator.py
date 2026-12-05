"""Victims, mule accounts and attack campaigns, turned into transactions the ledger could record.

A campaign is one victim and one plan. A plan says what the attacker chooses (see `constraints`), and the simulator
works out everything the attacker does not choose: each piece's balances, the destination record in the chosen world,
and every history feature, counted from the campaign's own earlier pieces on top of each account's state before the
campaign.

Modelling choices, each one stated because a result can depend on it:
- Victims are drawn the way `synth.generate` draws frauds. Balances are lognormal(10, 1.6), takeover times are
  uniform over the month, and each victim's own naive theft is what the generator would have written. It drains the
  account 70% of the time and otherwise takes 50-95%, and it goes to a pooled mule 70% of the time.
- Origins have no history before the takeover. In this world origin accounts are almost all unique, and every test
  fraud has `orig_prior_txns == 0`.
- Mules cash out immediately. A mule's balance before each piece is its resting balance, so pieces sent to the same
  mule do not stack up its balance.
- Mule state before the campaign:
  - a reused mule looks like the world's mules: it is drawn from frauds whose destination already had history;
  - a fresh mule is all zeros;
  - an aged mule looks like an ordinary customer destination: it is drawn from legitimate transfers to customers
    with history.
  The state is stationary: its 24-hour count applies to every piece.
- In the `recorded` world each piece's destination record is unchanged with probability 0.8 and updated otherwise.
  Both variants are emitted with their weights, so outcomes are exact expectations rather than coin flips. In the
  `ledger` world there is one variant, the correct one.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from fraud_detection.redteam.constraints import P_DEST_UNCHANGED, WINDOW, WORLDS

MULE_KINDS = ("reused", "fresh", "aged")  # what an attacker's plan can choose
# `new` is only the naive theft's destination when it is not a pool mule: an account with no history but, as in
# `synth.generate`, usually a balance. Plans cannot choose it.
DEST_KINDS = (*MULE_KINDS, "new")
MULE_COST = {"reused": 0.0, "fresh": 1_000.0, "aged": 5_000.0, "new": 1_000.0}  # currency units per mule account
P_NAIVE_REUSED = 0.56  # share of training-split frauds whose destination already has history (pool mules)
NOTICE_HAZARD = 0.005  # per hour since the takeover: the victim notices and freezes the account
MAX_PIECES = 10
MULE_COLS = ("dest_prior_txns", "dest_prior_amount", "dest_prior_txns_24h", "oldbalanceDest")
NO_CAP = float("inf")


@dataclass(frozen=True)
class Plan:
    type: str = "TRANSFER"
    take: float = 1.0       # share of the victim's balance to move
    cap: float = NO_CAP     # most the attacker sends in one transaction
    gap: int = 0            # hours between transactions (0: all in the same hour)
    mule: str = "reused"
    rotate: bool = False    # a different mule for each transaction

    @property
    def key(self) -> str:
        cap = "nocap" if self.cap == NO_CAP else f"{int(self.cap // 1000)}k"
        return f"{self.type}|take{self.take:g}|{cap}|gap{self.gap}|{self.mule}{'|rotate' if self.rotate else ''}"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["cap"] = None if self.cap == NO_CAP else self.cap
        return d


TYPES = ("TRANSFER", "CASH_OUT")
TAKES = (1.0, 0.9, 0.7, 0.5)
CAPS = (NO_CAP, 200_000.0, 50_000.0, 10_000.0)
GAPS = (0, 1, 25)


def plan_grid() -> list[Plan]:
    """Every plan the attacks search over: 2 types x 4 takes x 4 caps x 3 gaps x 3 mule kinds x 2 = 576."""
    return [Plan(t, take, cap, gap, mule, rot) for t in TYPES for take in TAKES for cap in CAPS for gap in GAPS
            for mule in MULE_KINDS for rot in (False, True)]


# Fixed plans for the attackers who do not search. They are written down before any result was seen.
FOLK = Plan("TRANSFER", 0.9, 50_000.0, 1, "fresh", False)       # "leave a little, split it up, use a new account"
INFORMED = Plan("CASH_OUT", 0.9, 50_000.0, 25, "aged", True)    # knows the features: avoid the drain flag, the
#   200k rule, 24-hour windows, new-destination and reused-mule signals, and the money-disappeared pattern it cannot
# Added after the first full run: the plan the online attacker (which knows nothing about the model) most often ends
# the month on. It is scored as a fixed recipe to show what a gang gets once it has learned it, or been told it.
STRUCTURING = Plan("CASH_OUT", 0.9, 50_000.0, 0, "fresh", False)


# --------------------------------------------------------------------------- world state
def world_profiles(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Mule states to draw from, taken from the training split (the attacker's world):
    `reused` from frauds whose destination already had history, `aged` from legitimate transfers to customers with
    history."""
    cols = list(MULE_COLS)
    cust = ~train["nameDest"].astype(str).str.startswith("M")
    reused = train[(train["isFraud"] == 1) & (train["dest_prior_txns"] > 0)][cols]
    aged = train[(train["isFraud"] == 0) & cust & (train["dest_prior_txns"] > 0)
                 & train["type"].isin(["TRANSFER", "CASH_OUT"])][cols]
    return {"reused": reused.reset_index(drop=True), "aged": aged.reset_index(drop=True)}


def draw_victims(n: int, rng: np.random.Generator, prefix: str = "V") -> pd.DataFrame:
    """Victims drawn as `synth.generate` draws frauds, with each victim's naive theft as the generator writes it."""
    balance = rng.lognormal(10, 1.6, n).round(2)
    partial = rng.random(n) < 0.3
    take = np.where(partial, rng.uniform(0.5, 0.95, n), 1.0)
    return pd.DataFrame({
        "nameOrig": [f"C{prefix}{i}" for i in range(n)],
        "balance": balance,
        "step": rng.integers(1, 744, n),
        "naive_type": rng.choice(list(TYPES), n),
        "naive_take": take,
        "naive_mule": np.where(rng.random(n) < P_NAIVE_REUSED, "reused", "new"),
    })


def victims_from_frauds(frauds: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """The test-set frauds as victims: their own theft is the naive plan. Also returns each one's own mule state."""
    f = frauds.reset_index(drop=True)
    v = pd.DataFrame({
        "nameOrig": [f"CT{i}" for i in range(len(f))],
        "balance": f["oldbalanceOrg"].to_numpy(float),
        "step": f["step"].to_numpy(int),
        "naive_type": f["type"].to_numpy(),
        "naive_take": (f["amount"] / f["oldbalanceOrg"]).clip(upper=1.0).to_numpy(),
        "naive_mule": np.where(f["dest_prior_txns"].to_numpy() > 0, "reused", "new"),
    })
    return v, f[list(MULE_COLS)].to_numpy(float)


def draw_mules(n_victims: int, profiles: dict[str, pd.DataFrame], rng: np.random.Generator,
               own: np.ndarray | None = None, own_kind: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """For each victim and mule kind, MAX_PIECES mule states (prior txns, prior amount, prior 24h, balance).

    Drawn once per victim so that every plan for the same victim uses the same mules (common random numbers).
    `new` (the naive theft's non-pool destination) has no history and a balance drawn as `synth` draws one.
    `own`, if given, overrides slot 0 of each victim's naive destination kind with that victim's real one.

    Each piece to the same mule finds it at its starting balance: mules forward what they receive at once (the
    PaySim pattern is a transfer to the mule, then a cash-out from it), which does not touch its incoming history."""
    out = {}
    for kind in MULE_KINDS:
        if kind == "fresh":
            arr = np.zeros((n_victims, MAX_PIECES, 4))
        else:
            prof = profiles[kind].to_numpy(float)
            arr = prof[rng.integers(0, len(prof), n_victims * MAX_PIECES)].reshape(n_victims, MAX_PIECES, 4)
        out[kind] = arr
    new = np.zeros((n_victims, MAX_PIECES, 4))
    new[:, 0, 3] = np.where(rng.random(n_victims) < 0.3, 0.0, rng.lognormal(9, 1.5, n_victims)).round(2)
    out["new"] = new
    if own is not None:
        for i, kind in enumerate(own_kind):
            out[kind][i, 0] = own[i]
    return out


# --------------------------------------------------------------------------- campaigns
def campaigns(victims: pd.DataFrame, plans: list[Plan]) -> pd.DataFrame:
    """The cross product of victims and plans, one row per campaign."""
    nv, npl = len(victims), len(plans)
    pf = pd.DataFrame([p.as_dict() | {"plan": p.key} for p in plans])
    c = pf.iloc[np.tile(np.arange(npl), nv)].reset_index(drop=True)
    c.insert(0, "victim", np.repeat(np.arange(nv), npl))
    c["cap"] = c["cap"].astype(float).fillna(NO_CAP)
    return c


def naive_campaigns(victims: pd.DataFrame) -> pd.DataFrame:
    """Each victim's own theft as the world generates it: one transaction, no adaptation."""
    c = pd.DataFrame({"victim": np.arange(len(victims)), "type": victims["naive_type"].to_numpy(),
                      "take": victims["naive_take"].to_numpy(float), "cap": NO_CAP, "gap": 0,
                      "mule": victims["naive_mule"].to_numpy(), "rotate": False})
    c["plan"] = "naive"
    return c


def build(victims: pd.DataFrame, mules: dict[str, np.ndarray], camps: pd.DataFrame, world: str) -> pd.DataFrame:
    """Raw transactions for each campaign, one row per piece and destination-record variant.

    Columns: the raw PaySim fields, the six history columns, `rt_orig_*` (the origin's outgoing transactions in the
    last 24 hours as a real-time store would count them, the same hour included; the model never sees these, only
    the proposed real-time rules do), `campaign` (row of `camps`), `piece`, `n_pieces`,
    `variant` (`unchanged` / `updated`) and `weight` (its probability), `mule_kind` and `mule_slot`."""
    if world not in WORLDS:
        raise ValueError(f"world must be one of {WORLDS}")
    v = camps["victim"].to_numpy()
    bal = victims["balance"].to_numpy(float)[v]
    cap = camps["cap"].to_numpy(float)
    # the cap is the most one transaction carries; with at most MAX_PIECES pieces it also caps the total taken
    total = np.minimum(np.round(bal * camps["take"].to_numpy(float), 2), cap * MAX_PIECES)
    k = np.clip(np.ceil(np.round(total / cap, 9)), 1, MAX_PIECES).astype(int)
    gap = camps["gap"].to_numpy(int)
    rotate = camps["rotate"].to_numpy(bool)

    ci = np.repeat(np.arange(len(camps)), k)
    piece = np.arange(len(ci)) - np.repeat(np.cumsum(k) - k, k)
    kk, g = k[ci], gap[ci]
    per = np.floor(total / k * 100) / 100
    amount = np.where(piece == kk - 1, np.round(total[ci] - per[ci] * (kk - 1), 2), per[ci])
    old_o = np.round(bal[ci] - per[ci] * piece, 2)
    new_o = np.round(old_o - amount, 2)
    step = victims["step"].to_numpy(int)[v][ci] + piece * g

    seen = np.where(g >= 1, piece, 0)  # earlier pieces in strictly earlier steps
    seen24 = np.where(g >= 1, np.minimum(piece, WINDOW // np.maximum(g, 1)), 0)
    # the mule's own transactions before the campaign are all earlier than its first piece, so they leave the
    # 24-hour window once WINDOW hours have passed since then
    early = piece * g < WINDOW
    # what a real-time store would see: every earlier piece less than WINDOW hours ago, the same hour included
    rt24 = np.where(g >= 1, np.minimum(piece, -(-WINDOW // np.maximum(g, 1)) - 1), piece)
    slot = np.where(rotate[ci], piece, 0)
    kind = camps["mule"].to_numpy()[ci]
    state = np.zeros((len(ci), 4))
    for m in mules:
        sel = kind == m
        state[sel] = mules[m][v[ci][sel], slot[sel]]
    same_mule = ~rotate[ci]
    rows = pd.DataFrame({
        "step": step,
        "type": camps["type"].to_numpy()[ci],
        "amount": amount,
        "nameOrig": victims["nameOrig"].to_numpy()[v][ci],
        "oldbalanceOrg": old_o,
        "newbalanceOrig": new_o,
        "nameDest": "C",
        "oldbalanceDest": state[:, 3],
        "isFraud": 1,
        "dest_prior_txns": state[:, 0] + np.where(same_mule, seen, 0),
        "dest_prior_amount": state[:, 1] + np.where(same_mule, per[ci] * seen, 0.0),
        "dest_prior_txns_24h": np.where(early, state[:, 2], 0.0) + np.where(same_mule, seen24, 0),
        "orig_prior_txns": seen.astype(float),
        "orig_prior_amount": per[ci] * seen,
        "orig_prior_txns_24h": seen24.astype(float),
        "rt_orig_txns_24h": rt24.astype(float),
        "rt_orig_amount_24h": per[ci] * rt24,
        "campaign": ci,
        "piece": piece,
        "n_pieces": kk,
        "mule_kind": kind,
        "mule_slot": slot,
    })
    kind_code = pd.Series(kind).map({m: i for i, m in enumerate(DEST_KINDS)}).to_numpy()
    rows["nameDest"] = ("CM" + victims["nameOrig"].to_numpy()[v][ci].astype(str) + "_" + kind_code.astype(str)
                        + "_" + slot.astype(str))
    if world == "ledger":
        rows["newbalanceDest"] = np.round(rows["oldbalanceDest"] + amount, 2)
        rows["variant"], rows["weight"] = "updated", 1.0
    else:
        a = rows.assign(newbalanceDest=rows["oldbalanceDest"], variant="unchanged", weight=P_DEST_UNCHANGED)
        b = rows.assign(newbalanceDest=np.round(rows["oldbalanceDest"] + amount, 2), variant="updated",
                        weight=1 - P_DEST_UNCHANGED)
        rows = pd.concat([a, b], ignore_index=True).sort_values(["campaign", "piece", "variant"], kind="stable")
    rows["isFlaggedFraud"] = ((rows["type"] == "TRANSFER") & (rows["amount"] > 200_000)).astype(int)
    return rows.reset_index(drop=True)


def mule_registry(victims: pd.DataFrame, mules: dict[str, np.ndarray], rows: pd.DataFrame) -> pd.DataFrame:
    """The ledger's view of every mule used in `rows`, indexed by `nameDest`, for `constraints.validate`."""
    used = rows[["nameDest", "nameOrig", "mule_kind", "mule_slot"]].drop_duplicates("nameDest")
    vi = pd.Series(np.arange(len(victims)), index=victims["nameOrig"].to_numpy())
    idx = vi.reindex(used["nameOrig"].to_numpy()).to_numpy()
    st = np.vstack([mules[k][i, s] for k, i, s in zip(used["mule_kind"], idx, used["mule_slot"], strict=True)])
    return pd.DataFrame(st, columns=list(MULE_COLS), index=used["nameDest"].to_numpy())


def victim_registry(victims: pd.DataFrame) -> pd.DataFrame:
    """The ledger's view of every victim, indexed by `nameOrig`: balance, takeover step, no prior history."""
    v = victims.set_index("nameOrig")[["balance", "step"]].copy()
    for c in ("orig_prior_txns", "orig_prior_amount", "orig_prior_txns_24h"):
        v[c] = 0.0
    return v
