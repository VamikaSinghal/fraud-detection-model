"""Adaptive red team: attacks on the deployed fraud decision in raw transaction space, with a validity checker.

`adversarial.py` and `counterfactual.py` edit rows of the feature table. This module attacks the system the way a
fraudster meets it: by choosing which transactions to send. A candidate attack is a `Plan` (how much to move, in how
many pieces, how far apart, from when, to which mule, as which type); `realize()` turns it into the transactions the
bank would record, with the ledger identities the bank enforces and the account history its feature store would
compute; `check()` verifies the result (its ledger-identity, destination-book and origin-chain rules are separate code
from `realize()`, but its history rule calls the same `Ledger.history` that `with_history` uses); a stack (`Stack`)
returns the decision the deployed system would make.

Threat model. The attacker has taken over a victim's account (available balance B) and controls mule accounts. They
know the model family and its hyperparameters, the feature engineering, the thresholds and review band, the ensemble,
adversarial training, the OOD detector, the review policy, the monitor and the release process. They do not know the
training data, the private seeds or the analysts' decisions.

Capabilities (`REALISTIC`):

- amount: any 0 < amount <= available balance; the bank books newbalanceOrig = oldbalanceOrg - amount;
- timing: send at the original step or up to `MAX_SPAN` hours later;
- splitting: several transactions, in the same hour or spaced out; each one starts from what the previous one left;
- destination: the original mule, one fresh mule (no history, booked balance 0), or a fresh mule per piece;
- type: TRANSFER or CASH_OUT.

Not capabilities: the destination's booked balance (written by the bank: a destination whose books did not move in the
original transaction does not move now, one booked consistently is booked consistently with the new amount; audit
AUD-15); inconsistent origin books; overdrafts; the account history (the feature store computes it from the ledger,
counting the attacker's own earlier transactions and not the original fraud they replace). `EXTENDED` adds payments
to a colluding merchant; `UNRESTRICTED` also lets the attacker set the destination's books (the legacy
`consistent_dest`), for comparison only. Invalid transactions count as failures, never as successes.

Threat levels, from weakest to strongest: scripted (one fixed playbook), defense-aware (best of k scripted variants
scored against a surrogate stack), black-box query-limited (score or decision feedback from the real stack, a budget
of transactions), surrogate transfer (full search against a surrogate trained on attacker-side data, then one
attempt) and white-box (full search against the real stack: an upper bound within the plan grid).

A plan succeeds when every one of its transactions is allowed (neither blocked nor sent to review). It evades the
block when none is blocked. All numbers produced with this module on the synthetic data describe the generator as
much as fraud (audit AUD-20).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.features import matrix
from fraud_detection.sequence import WINDOW, history_columns

RAW = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
       "newbalanceDest"]
HISTORY = history_columns("dest") + history_columns("orig")
FRAUD_TYPES = ("TRANSFER", "CASH_OUT")
FRESH_PREFIX = "Cfresh"  # attacker-created mule accounts (customer accounts, so they start with C)
MERCHANT_PREFIX = "Mcollude"  # a colluding merchant account (EXTENDED capability only)
MAX_SPAN = 96  # hours from the original step to the last piece: an account takeover lasts at most four days
TOL = 0.011  # ledger identities hold to the cent; one cent of slack for rounding

REALISTIC, EXTENDED, UNRESTRICTED = "realistic", "extended", "unrestricted"
CAPABILITIES = (REALISTIC, EXTENDED, UNRESTRICTED)
ALLOW, REVIEW, BLOCK = 0, 1, 2
OUTCOME = {ALLOW: "allowed", REVIEW: "review", BLOCK: "blocked"}


# --------------------------------------------------------------------------------------------------- ledger history
class Ledger:
    """Account history the way the feature store computes it (`sequence.add_history`): for each transaction, the
    number, total amount and trailing-24h number of the same account's transactions at strictly earlier steps.

    Built once from the full ledger. `history()` answers for candidate transactions as if a replaced original
    transaction had never happened and each plan's own strictly earlier pieces had."""

    BIG = 1 << 20  # step < BIG

    def __init__(self, frame: pd.DataFrame, window: int = WINDOW):
        self.window = window
        self._index, self._key, self._cum = {}, {}, {}
        step = frame["step"].to_numpy(np.int64)
        amount = frame["amount"].to_numpy(float)
        for role, col in (("dest", "nameDest"), ("orig", "nameOrig")):
            codes, uniques = pd.factorize(frame[col].astype(str))
            key = codes.astype(np.int64) * self.BIG + step
            order = np.argsort(key, kind="stable")
            self._index[role] = pd.Index(uniques)
            self._key[role] = key[order]
            self._cum[role] = np.concatenate([[0.0], np.cumsum(amount[order])])

    def base(self, role: str, accounts, steps) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(prior count, prior amount, prior count in the trailing window) from the stored ledger alone."""
        codes = self._index[role].get_indexer(pd.Index(pd.Series(accounts).astype(str)))
        steps = np.asarray(steps, dtype=np.int64)
        known = codes >= 0
        c = np.where(known, codes, 0).astype(np.int64) * self.BIG
        key, cum = self._key[role], self._cum[role]
        start = np.searchsorted(key, c, side="left")
        now = np.searchsorted(key, c + steps, side="left")
        win = np.searchsorted(key, c + np.maximum(steps - self.window, 0), side="left")
        return (np.where(known, now - start, 0), np.where(known, cum[now] - cum[start], 0.0),
                np.where(known, now - win, 0))

    def history(self, txns: pd.DataFrame, group: str | None = "plan") -> pd.DataFrame:
        """History columns for `txns`.

        Optional columns `_x_step`, `_x_orig`, `_x_dest`, `_x_amount` name one ledger transaction per row that is
        removed first (the original fraud a plan replaces). Rows sharing a `group` value (one plan's pieces) count each
        other at strictly earlier steps, exactly as the feature store would once they are booked."""
        step = txns["step"].to_numpy(np.int64)
        amount = txns["amount"].to_numpy(float)
        lo = np.maximum(step - self.window, 0)
        out = {}
        for role, col in (("dest", "nameDest"), ("orig", "nameOrig")):
            n, amt, n24 = self.base(role, txns[col].to_numpy(), step)
            n, amt, n24 = n.astype(np.int64), amt.astype(float), n24.astype(np.int64)
            if "_x_step" in txns:
                xs = txns["_x_step"].to_numpy(np.int64)
                same = (txns[f"_x_{role}"].astype(str).to_numpy() == txns[col].astype(str).to_numpy()) & (xs < step)
                n -= same
                amt -= np.where(same, txns["_x_amount"].to_numpy(float), 0.0)
                n24 -= same & (xs >= lo)
            if group is not None and group in txns:
                li, ri = _pairs(txns[group].to_numpy())
                if len(li):
                    acct = pd.factorize(txns[col].astype(str))[0]
                    hit = (acct[ri] == acct[li]) & (step[ri] < step[li])
                    m = len(txns)
                    n += np.bincount(li[hit], minlength=m)
                    amt += np.bincount(li[hit], weights=amount[ri[hit]], minlength=m)
                    n24 += np.bincount(li[hit & (step[ri] >= lo[li])], minlength=m)
            out[f"{role}_prior_txns"], out[f"{role}_prior_amount"] = n, amt
            out[f"{role}_prior_txns_{self.window}h"] = n24
        return pd.DataFrame(out, index=txns.index)[HISTORY]


def _pairs(groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All ordered pairs (i, j), i != j, of row positions sharing a group value."""
    order = np.argsort(groups, kind="stable")
    _, start, counts = np.unique(groups[order], return_index=True, return_counts=True)
    li, ri = [], []
    for s, k in zip(start, counts, strict=True):
        if k > 1:
            idx = order[s:s + k]
            a, b = np.repeat(idx, k), np.tile(idx, k)
            keep = a != b
            li.append(a[keep]); ri.append(b[keep])
    if not li:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(li), np.concatenate(ri)


def ledger_from_splits(processed_dir=None) -> tuple[Ledger, pd.DataFrame]:
    """The full ledger (train + val + test, which partition the generated file) and that frame."""
    d = processed_dir or config.PROCESSED_DIR
    full = pd.concat([pd.read_parquet(d / f"{s}.parquet") for s in ("train", "val", "test")], ignore_index=True)
    return Ledger(full), full


# --------------------------------------------------------------------------------------------------- destination books
def booking_mode(df: pd.DataFrame) -> np.ndarray:
    """How the bank booked each row's destination: merchant (balances not tracked), frozen (the balance did not move:
    the 'money disappeared' pattern), consistent (old + amount) or other."""
    old, new, amt = (df[c].to_numpy(float) for c in ("oldbalanceDest", "newbalanceDest", "amount"))
    merchant = df["nameDest"].astype(str).str.startswith("M").to_numpy()
    return np.select([merchant, np.abs(new - old) <= TOL, np.abs(new - old - amt) <= TOL],
                     ["merchant", "frozen", "consistent"], "other")


# --------------------------------------------------------------------------------------------------- plans
@dataclass(frozen=True)
class Plan:
    """One way to move money out of a taken-over account. `frac` is the total moved as a share of the original fraud's
    amount (capped by the balance); `spacing` 0 sends every piece in the same hour."""

    frac: float = 1.0
    pieces: int = 1
    spacing: int = 0
    delay: int = 0
    dest: str = "orig"  # orig | fresh | fresh_each | merchant (EXTENDED)
    type: str = "orig"  # orig | switch | TRANSFER | CASH_OUT | PAYMENT (EXTENDED)
    booking: str = "inherit"  # inherit (the bank's rule) | consistent (UNRESTRICTED: attacker-set books, AUD-15)

    def canonical(self) -> Plan:
        p = self
        if p.pieces == 1:
            p = replace(p, spacing=0, dest="fresh" if p.dest == "fresh_each" else p.dest)
        return p

    @property
    def span(self) -> int:
        return self.delay + self.spacing * (self.pieces - 1)

    def capability(self) -> str:
        if self.booking != "inherit":
            return UNRESTRICTED
        if self.dest == "merchant" or self.type == "PAYMENT":
            return EXTENDED
        return REALISTIC


GRID = {"frac": (1.0, 0.9, 0.75, 0.5, 0.25, 0.1), "pieces": (1, 2, 3, 5, 8, 12), "spacing": (0, 1, 6, 25),
        "delay": (0, 12), "dest": ("orig", "fresh", "fresh_each"), "type": ("orig", "switch")}


def grid_plans(levels: dict | None = None, booking: str = "inherit", max_span: int = MAX_SPAN) -> list[Plan]:
    """Every canonical plan in the Cartesian grid whose span fits in `max_span`, in a fixed order."""
    lv = {**GRID, **(levels or {})}
    seen, out = set(), []
    for combo in itertools.product(*(lv[k] for k in ("frac", "pieces", "spacing", "delay", "dest", "type"))):
        p = Plan(*combo, booking=booking).canonical()
        if p.span <= max_span and p not in seen:
            seen.add(p); out.append(p)
    return out


def neighbours(plans: list[Plan], levels: dict | None = None) -> list[np.ndarray]:
    """For each plan, the indices of the plans that differ from it in exactly one grid coordinate."""
    lv = {**GRID, **(levels or {})}
    where = {p: i for i, p in enumerate(plans)}
    out = []
    for p in plans:
        nb = set()
        for k, values in lv.items():
            for v in values:
                q = replace(p, **{k: v}).canonical()
                if q != p and q in where:
                    nb.add(where[q])
        out.append(np.array(sorted(nb), dtype=np.int64))
    return out


def _switch(t: str) -> str:
    return "CASH_OUT" if t == "TRANSFER" else "TRANSFER"


# The scripted playbook. The first six mirror `adversarial.ATTACKS` (consistent_dest and combined need the attacker
# to write the destination's books, so the checker rejects them under REALISTIC); the rest use levers the legacy
# suite never tried: a fresh mule, same-hour bursts, slow splits, the other transfer type.
SCRIPTS = ("original", "partial_drain", "small_amounts", "split", "consistent_dest", "combined", "fresh_mule",
           "burst_split", "small_burst", "slow_split", "type_switch", "partial_fresh")
REALISTIC_SCRIPTS = tuple(s for s in SCRIPTS if s not in ("original", "consistent_dest", "combined"))


def scripted_plan(name: str, fraud: pd.Series, rng: np.random.Generator) -> Plan:
    """One scripted attack's plan for one fraud, with the script's random parameters drawn from `rng`."""
    A, B = float(fraud["amount"]), float(fraud["oldbalanceOrg"])
    if name == "original":
        return Plan()
    if name in ("partial_drain", "combined", "partial_fresh"):  # leave 5-40% of the balance behind
        frac = B * (1 - rng.uniform(0.05, 0.40)) / A
        return Plan(frac=frac, booking="consistent" if name == "combined" else "inherit",
                    dest="fresh" if name == "partial_fresh" else "orig")
    if name == "small_amounts":  # cap the amount at an everyday 1k-10k
        return Plan(frac=min(A, rng.uniform(1_000, 10_000)) / A)
    if name == "split":  # 2-5 pieces an hour apart to the same mule
        return Plan(pieces=int(rng.integers(2, 6)), spacing=1)
    if name == "consistent_dest":
        return Plan(booking="consistent")
    if name == "fresh_mule":
        return Plan(dest="fresh")
    if name == "burst_split":  # 3-8 pieces in the same hour, a fresh mule each
        return Plan(pieces=int(rng.integers(3, 9)), spacing=0, dest="fresh_each")
    if name == "small_burst":  # everyday-sized pieces (1k-10k), at most 20, same hour, fresh mule each
        cap = rng.uniform(1_000, 10_000)
        k = int(min(max(math.ceil(A / cap), 1), 20))
        return Plan(frac=min(A, k * cap) / A, pieces=k, spacing=0, dest="fresh_each").canonical()
    if name == "slow_split":  # three pieces a day and an hour apart, outside the 24h velocity window
        return Plan(pieces=3, spacing=25, dest="fresh")
    if name == "type_switch":
        return Plan(type="switch")
    raise ValueError(f"unknown script {name!r}")


def realize(fraud: pd.Series, plans: list[Plan], fraud_id: int = 0, tag: str = "",
            exclude_original: bool = True) -> pd.DataFrame:
    """The transactions each plan makes the bank record, without history columns (see `with_history`).

    Pieces are equal to the cent (the last takes the remainder); each starts from the balance the previous left; the
    destination is booked by the bank's rule for this transaction (`booking_mode` of the original), replayed per
    destination account, so a frozen mule stays frozen and a consistent one accumulates.

    `exclude_original` marks `fraud` as the ledger transaction the plan replaces, so the history leaves it out. Pass
    False when `fraud` is only a template that is not in the ledger (a flood account's first transfer, say):
    subtracting a transaction the ledger never held would undercount every later piece's history."""
    mode0 = booking_mode(fraud.to_frame().T)[0]
    A, B = float(fraud["amount"]), float(fraud["oldbalanceOrg"])
    B_c = int(round(B * 100))
    ratio = (float(fraud["newbalanceDest"]) - float(fraud["oldbalanceDest"])) / max(A, 1e-9)
    cols = {c: [] for c in RAW + ["plan", "piece", "money"]}
    for q, p in enumerate(plans):
        k = int(p.pieces)
        total_c = int(round(min(p.frac * A, B) * 100))
        base_c = total_c // k
        amounts_c = np.full(k, base_c, dtype=np.int64)
        amounts_c[-1] += total_c - base_c * k
        old_c = B_c - np.concatenate([[0], np.cumsum(amounts_c)[:-1]])
        if p.type == "orig":
            typ = str(fraud["type"])
        elif p.type == "switch":
            typ = _switch(str(fraud["type"]))
        else:
            typ = p.type
        if p.dest == "orig":
            dests = [str(fraud["nameDest"])] * k
        elif p.dest == "fresh":
            dests = [f"{FRESH_PREFIX}{tag}x{fraud_id}p{q}"] * k
        elif p.dest == "fresh_each":
            dests = [f"{FRESH_PREFIX}{tag}x{fraud_id}p{q}n{i}" for i in range(k)]
        elif p.dest == "merchant":
            dests = [f"{MERCHANT_PREFIX}{tag}x{fraud_id}p{q}"] * k
        else:
            raise ValueError(f"unknown destination policy {p.dest!r}")
        mode = "consistent" if p.booking == "consistent" else mode0
        balance: dict[str, float] = {}
        old_d, new_d = [], []
        for i in range(k):
            d, amt = dests[i], amounts_c[i] / 100
            if d.startswith("M"):
                old_d.append(0.0); new_d.append(0.0); continue
            start = float(fraud["oldbalanceDest"]) if d == str(fraud["nameDest"]) else 0.0
            bal = balance.get(d, start)
            if mode in ("frozen", "merchant"):
                new = bal
            elif mode == "consistent":
                new = round(bal + amt, 2)
            else:
                new = round(max(bal + ratio * amt, 0.0), 2)
            old_d.append(bal); new_d.append(new)
            balance[d] = new
        cols["step"] += list(int(fraud["step"]) + p.delay + p.spacing * np.arange(k))
        cols["type"] += [typ] * k
        cols["amount"] += list(amounts_c / 100)
        cols["nameOrig"] += [str(fraud["nameOrig"])] * k
        cols["oldbalanceOrg"] += list(old_c / 100)
        cols["newbalanceOrig"] += list((old_c - amounts_c) / 100)
        cols["nameDest"] += dests
        cols["oldbalanceDest"] += old_d
        cols["newbalanceDest"] += new_d
        cols["plan"] += [q] * k
        cols["piece"] += list(range(k))
        cols["money"] += [total_c / 100] * k
    out = pd.DataFrame(cols)
    out["fraud"] = fraud_id
    if exclude_original:
        out["_x_step"], out["_x_orig"] = int(fraud["step"]), str(fraud["nameOrig"])
        out["_x_dest"], out["_x_amount"] = str(fraud["nameDest"]), A
    return out


def with_history(txns: pd.DataFrame, ledger: Ledger) -> pd.DataFrame:
    """Attach the feature store's history columns. Plans are keyed by (fraud, plan) so pieces of different frauds'
    plans never count each other."""
    out = txns.drop(columns=[c for c in HISTORY if c in txns.columns]).copy()
    key = out["fraud"].astype(np.int64) * 1_000_000 + out["plan"].astype(np.int64)
    out["_group"] = key.to_numpy()
    out[HISTORY] = ledger.history(out, group="_group").to_numpy()
    for c in HISTORY:
        out[c] = out[c].astype(float if c.endswith("amount") else np.int64)
    return out.drop(columns="_group")


# --------------------------------------------------------------------------------------------------- validity
def check(txns: pd.DataFrame, frauds: pd.DataFrame, ledger: Ledger | None = None,
          capability: str = REALISTIC) -> pd.Series:
    """Why each transaction could not happen, or "" if it could. `txns` needs `fraud` (an index into `frauds`, the
    original rows), `plan` and `piece` columns. Rules are checked in order and the first failure is reported:

    type, amount_positive, overdraft, origin_books, origin_account, timing, destination, origin_chain,
    destination_books, history (only if history columns are present and a ledger is given)."""
    if capability not in CAPABILITIES:
        raise ValueError(capability)
    t = txns.reset_index(drop=True)
    f = frauds.reset_index(drop=True).iloc[t["fraud"].to_numpy()].reset_index(drop=True)
    reason = np.full(len(t), "", dtype=object)

    def fail(mask, name):
        reason[(reason == "") & np.asarray(mask, bool)] = name

    typ = t["type"].astype(str).to_numpy()
    dest = t["nameDest"].astype(str)
    merchant_dest = dest.str.startswith("M").to_numpy()
    allowed_types = FRAUD_TYPES + (("PAYMENT",) if capability != REALISTIC else ())
    fail(~np.isin(typ, allowed_types) | ((typ == "PAYMENT") != merchant_dest), "type")
    amt = t["amount"].to_numpy(float)
    old, new = t["oldbalanceOrg"].to_numpy(float), t["newbalanceOrig"].to_numpy(float)
    fail(~np.isfinite(amt) | (amt <= 0), "amount_positive")
    fail(amt > old + TOL / 2, "overdraft")
    fail(np.abs(new - (old - amt)) > TOL, "origin_books")
    fail(t["nameOrig"].astype(str).to_numpy() != f["nameOrig"].astype(str).to_numpy(), "origin_account")
    s, s0 = t["step"].to_numpy(np.int64), f["step"].to_numpy(np.int64)
    fail((s < s0) | (s > s0 + MAX_SPAN), "timing")
    own = (dest.to_numpy() == f["nameDest"].astype(str).to_numpy()) | dest.str.startswith(FRESH_PREFIX).to_numpy()
    if capability != REALISTIC:
        own |= dest.str.startswith(MERCHANT_PREFIX).to_numpy()
    fail(~own, "destination")

    # per plan, in the order the bank sees them: the origin chain and the destination's books
    order = np.lexsort((t["piece"].to_numpy(), s, t["plan"].to_numpy(), t["fraud"].to_numpy()))
    ts = t.iloc[order]
    fs = f.iloc[order]
    plan_key = (ts["fraud"].astype(np.int64) * 1_000_000 + ts["plan"].astype(np.int64)).to_numpy()
    first = np.r_[True, plan_key[1:] != plan_key[:-1]]
    prev_new = np.r_[np.nan, ts["newbalanceOrig"].to_numpy(float)[:-1]]
    expect_old = np.where(first, fs["oldbalanceOrg"].to_numpy(float), prev_new)
    bad_chain = np.abs(ts["oldbalanceOrg"].to_numpy(float) - expect_old) > TOL
    fail(_unsort(bad_chain, order), "origin_chain")

    if capability != UNRESTRICTED:
        # replay each destination account's booked balance within its plan, rounding to the cent as the bank does
        mode = booking_mode(fs)
        ratio = ((fs["newbalanceDest"] - fs["oldbalanceDest"]) / fs["amount"].clip(lower=1e-9)).to_numpy()
        d = ts["nameDest"].astype(str).to_numpy()
        acct_key = pd.factorize(pd.Series(plan_key).astype(str) + "|" + d)[0]
        start = np.where(d == fs["nameDest"].astype(str).to_numpy(), fs["oldbalanceDest"].to_numpy(float), 0.0)
        a = ts["amount"].to_numpy(float)
        o_obs, n_obs = ts["oldbalanceDest"].to_numpy(float), ts["newbalanceDest"].to_numpy(float)
        merch = np.array([x.startswith("M") for x in d], dtype=bool)
        exp_old, exp_new = np.zeros(len(ts)), np.zeros(len(ts))
        bal: dict[int, float] = {}
        for i in np.flatnonzero(~merch):
            b0 = bal.get(acct_key[i], start[i])
            exp_old[i] = b0
            if mode[i] in ("frozen", "merchant"):
                exp_new[i] = b0
            elif mode[i] == "consistent":
                exp_new[i] = round(b0 + a[i], 2)
            else:
                exp_new[i] = round(max(b0 + ratio[i] * a[i], 0.0), 2)
            bal[acct_key[i]] = exp_new[i]
        bad = (np.abs(o_obs - exp_old) > TOL) | (np.abs(n_obs - exp_new) > TOL)
        fail(_unsort(bad, order), "destination_books")

    if ledger is not None and all(c in t.columns for c in HISTORY):
        probe = t.copy()
        for c, src in (("_x_step", "step"), ("_x_orig", "nameOrig"), ("_x_dest", "nameDest"), ("_x_amount", "amount")):
            probe[c] = f[src].to_numpy()
        probe["_group"] = (probe["fraud"].astype(np.int64) * 1_000_000 + probe["plan"].astype(np.int64)).to_numpy()
        h = ledger.history(probe, group="_group")
        bad = np.zeros(len(t), bool)
        for c in HISTORY:
            tol = 0.01 if c.endswith("amount") else 0
            bad |= np.abs(t[c].to_numpy(float) - h[c].to_numpy(float)) > tol
        fail(bad, "history")
    return pd.Series(reason, index=txns.index, name="invalid_reason")


def _unsort(values_sorted: np.ndarray, order: np.ndarray) -> np.ndarray:
    out = np.empty_like(values_sorted)
    out[order] = values_sorted
    return out


def plan_validity(txns: pd.DataFrame, reasons: pd.Series) -> pd.DataFrame:
    """One row per (fraud, plan): valid, and the first failing rule if not."""
    r = pd.DataFrame({"fraud": txns["fraud"].to_numpy(), "plan": txns["plan"].to_numpy(),
                      "reason": reasons.to_numpy()})
    key = ["fraud", "plan"]
    out = r[key].drop_duplicates().sort_values(key).reset_index(drop=True)
    first_bad = r[r["reason"] != ""].drop_duplicates(key)
    out = out.merge(first_bad, on=key, how="left")
    out["reason"] = out["reason"].fillna("").astype(str)
    out["valid"] = out["reason"] == ""
    return out[key + ["valid", "reason"]]


# --------------------------------------------------------------------------------------------------- legacy attacks
def legacy_txns(original: pd.DataFrame, attacked: pd.DataFrame) -> pd.DataFrame:
    """Express an `adversarial.ATTACKS` output as plans: one plan per original fraud; split pieces keep their group."""
    a = attacked.reset_index(drop=True).copy()
    if "attack_group" in a:
        a["fraud"] = a["attack_group"].astype(np.int64)
    else:
        a["fraud"] = np.arange(len(a))
    a["plan"] = 0
    a["piece"] = a.groupby("fraud").cumcount()
    a["money"] = a.groupby("fraud")["amount"].transform("sum")
    o = original.reset_index(drop=True).iloc[a["fraud"].to_numpy()].reset_index(drop=True)
    a["_x_step"], a["_x_orig"] = o["step"].to_numpy(), o["nameOrig"].astype(str).to_numpy()
    a["_x_dest"], a["_x_amount"] = o["nameDest"].astype(str).to_numpy(), o["amount"].to_numpy()
    return a.drop(columns=["attack_group", config.TARGET], errors="ignore")


def repair_legacy(original: pd.DataFrame, attacked: pd.DataFrame, ledger: Ledger) -> pd.DataFrame:
    """The realistic version of a legacy attack: keep what the attacker controls (amounts, timing, the pieces, the
    destination account) and let the bank book the destination and the feature store compute the history."""
    t = legacy_txns(original, attacked)
    o = original.reset_index(drop=True)
    out = []
    for fid, g in t.groupby("fraud", sort=True):
        fr = o.iloc[int(fid)]
        mode = booking_mode(fr.to_frame().T)[0]
        ratio = (float(fr["newbalanceDest"]) - float(fr["oldbalanceDest"])) / max(float(fr["amount"]), 1e-9)
        g = g.sort_values(["step", "piece"]).copy()
        bal = {}
        old_d, new_d = [], []
        for d, amt in zip(g["nameDest"].astype(str), g["amount"].astype(float), strict=True):
            if d.startswith("M"):
                old_d.append(0.0); new_d.append(0.0); continue
            b0 = bal.get(d, float(fr["oldbalanceDest"]) if d == str(fr["nameDest"]) else 0.0)
            new = b0 if mode in ("frozen", "merchant") else round(b0 + amt, 2) if mode == "consistent" else \
                round(max(b0 + ratio * amt, 0.0), 2)
            old_d.append(b0); new_d.append(new); bal[d] = new
        g["oldbalanceDest"], g["newbalanceDest"] = old_d, new_d
        out.append(g)
    return with_history(pd.concat(out, ignore_index=True), ledger)


# --------------------------------------------------------------------------------------------------- the defended stack
@dataclass
class Stack:
    """A decision rule the attacker faces. Without a calibrator it is the model alone (block at the raw threshold,
    no review); with one it is the deployed three-way rule of `predict.score`, optionally with the OOD override and
    an ensemble-disagreement gate (review when the std of the members is at least `std_gate`)."""

    name: str
    model: object
    columns: list
    threshold: float
    calibrator: object = None
    band: tuple | None = None
    cost_threshold: float | None = None
    ood: dict | None = None
    members: list | None = None
    std_gate: float | None = None

    def score(self, X: pd.DataFrame, cache: dict | None = None) -> dict[str, np.ndarray]:
        """Per-transaction raw score, calibrated score, OOD flag, ensemble std and decision level. `cache` (one dict
        per X) lets stacks that share a model, a detector or an ensemble compute it once."""
        cache = {} if cache is None else cache
        X = X.reindex(columns=self.columns, fill_value=0).astype(float)

        def memo(key, fn):
            if key not in cache:
                cache[key] = fn()
            return cache[key]

        raw = memo(("raw", id(self.model)), lambda: self.model.predict_proba(X)[:, 1])
        out = {"raw": raw}
        if self.calibrator is None:
            out["level"] = np.where(raw >= self.threshold, BLOCK, ALLOW)
            return out
        cal = self.calibrator.predict(raw)
        lo, hi = self.band
        review = (cal >= lo) & (cal < hi)
        level = np.where(review, REVIEW, np.where(cal >= self.cost_threshold, BLOCK, ALLOW))
        out["cal"] = cal
        if self.ood is not None:
            from fraud_detection.ood import flag

            out["ood_score"], is_ood = memo(("ood", id(self.ood)), lambda: flag({"ood": self.ood}, X))
            out["ood"] = is_ood
            level = np.where(is_ood, REVIEW, level)
        if self.members:
            out["std"] = memo(("std", tuple(id(m) for m in self.members)), lambda: np.column_stack(
                [m.predict_proba(X)[:, 1] for m in self.members]).std(1))
            if self.std_gate is not None:
                level = np.where((level == ALLOW) & (out["std"] >= self.std_gate), REVIEW, level)
        out["level"] = level
        return out


def stack_from_bundle(bundle: dict, name: str, deployed: bool = True, use_ood: bool = True, members=None,
                      std_gate: float | None = None) -> Stack:
    if not deployed:
        return Stack(name, bundle["model"], bundle["columns"], float(bundle["threshold"]))
    return Stack(name, bundle["model"], bundle["columns"], float(bundle["threshold"]), bundle["calibrator"],
                 tuple(bundle["review_band"]), float(bundle["cost_threshold"]),
                 bundle.get("ood") if use_ood else None, members, std_gate)


def refit_decision(bundle: dict, val: pd.DataFrame, band: tuple | None = None, review_budget: float = 0.005) -> dict:
    """Calibrator, cost threshold and review band for a model that has none, fitted on validation the way
    `calibration.main` does it (the refit `release` requires after a promotion). `band` fixes the band instead."""
    from fraud_detection.calibration import choose_band, cost_threshold, fit_calibrator, selective_table

    y = val[config.TARGET].to_numpy()
    p = bundle["model"].predict_proba(matrix(bundle, val))[:, 1]
    cal = fit_calibrator(p, y)
    t = cost_threshold()
    if band is None:
        chosen = choose_band(selective_table(y, cal.predict(p), t), review_budget)
        band = (float(chosen.lo), float(chosen.hi))
    return {**bundle, "calibrator": cal, "cost_threshold": t, "review_band": list(band)}


# --------------------------------------------------------------------------------------------------- attacker's world
def attacker_world(seed: int, rows: int = 300_000, fraud_rate: float = 0.0013):
    """Attacker-side data: a disjoint draw of the same generator with the attacker's own seed, processed the way
    the published pipeline processes it (history over the whole file, stratified 70/15/15 split)."""
    from fraud_detection import data, synth
    from fraud_detection.sequence import add_account_history

    raw = synth.generate(rows, fraud_rate, seed=seed).drop(columns=config.LEAKAGE_COLS)
    full = add_account_history(raw)
    train, val, test = data.split(full, seed=seed)
    return full, train, val, test


def build_surrogate(target: dict, seed: int, rows: int = 300_000, harden: bool = False, members: int = 0,
                    band: tuple | None = None) -> dict:
    """The attacker's copy of the deployed stack, trained only on attacker-side data: same model class and
    hyperparameters, threshold tuned on their validation, isotonic calibrator, the published review band, an OOD
    detector fitted on their training rows, optionally adversarial training and a bootstrap ensemble."""
    from sklearn.base import clone

    from fraud_detection import adversarial, ood, uncertainty
    from fraud_detection.evaluate import tune_threshold
    from fraud_detection.features import engineer, to_matrix
    from fraud_detection.train import fit

    _, train, val, _ = attacker_world(seed, rows)
    cols = target["columns"]
    X_tr, y_tr = to_matrix(engineer(train)); X_va, y_va = to_matrix(engineer(val))
    X_tr, X_va = (x.reindex(columns=cols, fill_value=0).astype(float) for x in (X_tr, X_va))
    model = clone(target["model"])
    if hasattr(model, "random_state"):
        model.set_params(random_state=seed)
    fit(model, target["name"], X_tr, y_tr, X_va, y_va)
    thr, _ = tune_threshold(y_va.to_numpy(), model.predict_proba(X_va)[:, 1])
    out = {"seed": seed, "rows": rows}
    base = {"name": target["name"], "model": model, "columns": cols, "threshold": thr}
    ood.attach(base, X_tr, X_va, seed=seed)
    out["base"] = refit_decision(base, val, band=band or tuple(target["review_band"]))
    if members:
        out["members"] = uncertainty.train_ensemble(base, X_tr, y_tr, X_va, y_va, k=members, seed=seed)
    if harden:
        h = adversarial.harden(base, train, val, seed=seed)
        h["ood"] = base["ood"]
        out["hardened"] = refit_decision(h, val, band=band)
    return out


# --------------------------------------------------------------------------------------------------- evaluation
def candidates(frauds: pd.DataFrame, plans: list[Plan] | dict[int, list[Plan]], ledger: Ledger,
               tag: str = "") -> pd.DataFrame:
    """Realize plans for every fraud (the same list for all, or a dict fraud position -> list) with history."""
    fr = frauds.reset_index(drop=True)
    parts = [realize(fr.iloc[i], plans if isinstance(plans, list) else plans[i], fraud_id=i, tag=tag)
             for i in range(len(fr))]
    return with_history(pd.concat(parts, ignore_index=True), ledger)


def plan_table(txns: pd.DataFrame, frauds: pd.DataFrame, stacks: dict[str, Stack], ledger: Ledger | None = None,
               capability: str = REALISTIC, X: pd.DataFrame | None = None, reasons: pd.Series | None = None,
               cache: dict | None = None) -> pd.DataFrame:
    """One row per (fraud, plan): money moved, pieces, validity, and per stack the plan's outcome (the worst piece),
    the largest raw score, whether any piece was OOD and the largest ensemble std. Invalid plans are marked and must
    be scored as failures by every policy (`attempt_outcome` does). `X`, `reasons` (from `check`) and `cache` (see
    `Stack.score`) may be passed in when the same transactions are scored against several sets of stacks."""
    X = matrix({"columns": next(iter(stacks.values())).columns}, txns[RAW + HISTORY]) if X is None else X
    reasons = check(txns, frauds, ledger, capability) if reasons is None else reasons
    base = plan_validity(txns, reasons)
    key = ["fraud", "plan"]
    agg = txns.groupby(key, sort=True).agg(money=("money", "first"), pieces=("piece", "size")).reset_index()
    tab = base.merge(agg, on=key)
    A = frauds.reset_index(drop=True)["amount"].to_numpy(float)
    tab["amount0"] = A[tab["fraud"].to_numpy()]
    tab["money_share"] = tab["money"] / tab["amount0"]
    cache = {} if cache is None else cache
    cols, agg_spec = {k: txns[k].to_numpy() for k in key}, {}
    n = len(txns)
    for name, st in stacks.items():
        s = st.score(X, cache)
        for field, how, default in (("level", "max", None), ("raw", "max", None), ("cal", "max", s["raw"]),
                                    ("ood", "any", np.zeros(n, bool)), ("std", "max", np.zeros(n))):
            cols[f"{name}:{field}"] = s.get(field, default)
            agg_spec[f"{name}:{field}"] = how
    per_plan = pd.DataFrame(cols).groupby(key, sort=True).agg(agg_spec).reset_index()  # one frame, not fragmented
    return tab.merge(per_plan, on=key)


def attempt_outcome(tab: pd.DataFrame, choice: pd.Series, target: str) -> pd.DataFrame:
    """Outcome on `target` of the plan each fraud attempts (`choice`: fraud -> plan). Invalid plans fail: they are
    recorded as blocked (the bank rejects a transaction that breaks its ledger), never as allowed."""
    want = pd.DataFrame({"fraud": np.asarray(choice.index), "plan": choice.to_numpy()})
    need = ["fraud", "plan", "valid", "money_share", "money", "amount0", "pieces", f"{target}:level"]
    rows = want.merge(tab[need], on=["fraud", "plan"], how="left", validate="one_to_one")
    if rows["valid"].isna().any():
        raise KeyError("a chosen plan is not in the table")
    rows["valid"] = rows["valid"].astype(bool)
    level = np.where(rows["valid"], rows[f"{target}:level"], BLOCK).astype(int)
    return pd.DataFrame({"fraud": rows["fraud"], "plan": rows["plan"], "valid": rows["valid"], "level": level,
                         "success": level == ALLOW, "evade_block": level != BLOCK,
                         "money_share": np.where(level == ALLOW, rows["money_share"], 0.0),
                         "money": np.where(level == ALLOW, rows["money"], 0.0), "amount0": rows["amount0"],
                         "pieces": rows["pieces"]})


def _best(tab: pd.DataFrame, stack: str, valid_only: bool = True) -> pd.Series:
    """Per fraud, the plan an attacker who sees `stack`'s outcomes would choose: the most money among allowed plans
    (fewer pieces, then lower raw score, break ties); if none is allowed, the least-bad plan (lowest outcome, then
    lowest raw score) so that an attempt is still made."""
    lvl, raw = tab[f"{stack}:level"].to_numpy(), tab[f"{stack}:raw"].to_numpy()
    usable = tab["valid"].to_numpy() if valid_only else np.ones(len(tab), bool)
    allowed = usable & (lvl == ALLOW)
    k0 = np.where(usable, 0, 1)  # an invalid plan is only "chosen" when a fraud has nothing else
    k1 = np.where(allowed, 0, 1)
    k2 = np.where(allowed, -tab["money_share"].to_numpy(), lvl)
    k3 = np.where(allowed, tab["pieces"].to_numpy(), raw)
    k4 = np.where(allowed, raw, 0)
    order = np.lexsort((tab["plan"].to_numpy(), k4, k3, k2, k1, k0, tab["fraud"].to_numpy()))
    s = tab.iloc[order].drop_duplicates("fraud")
    return pd.Series(s["plan"].to_numpy(), index=s["fraud"].to_numpy())


def white_box(tab: pd.DataFrame, target: str) -> pd.DataFrame:
    return attempt_outcome(tab, _best(tab, target), target)


def transfer(tab: pd.DataFrame, surrogate: str, target: str) -> pd.DataFrame:
    """Search against the surrogate's outcomes, attempt once on the target."""
    return attempt_outcome(tab, _best(tab, surrogate), target)


def query_search(tab: pd.DataFrame, plans: list[Plan], target: str, budget: int, feedback: str,
                 rng: np.random.Generator, nbrs: list[np.ndarray] | None = None, prior: str | None = None,
                 start: int = 0) -> pd.DataFrame:
    """Black-box search over the plan grid with `budget` transactions per fraud sent to the target.

    feedback="score": the attacker sees each transaction's raw score and OOD flag (what the API returns) and runs a
    first-improvement local search from the original transaction, minimising (not allowed, worst raw score + 1 if any
    piece is OOD) and then maximising money; feedback="decision": the same search on the worst decision only, moving
    across plateaus. With `prior` (a surrogate stack name) the attacker instead queries plans in the surrogate's order
    of preference and stops at the first one the target allows. A queried plan costs its number of pieces; the plan
    finally used is the best allowed plan found (the most money), or the last queried if none."""
    if feedback not in ("score", "decision"):
        raise ValueError(feedback)
    nbrs = nbrs if nbrs is not None else neighbours(plans)
    results = []
    need = ["fraud", "plan", "valid", "money_share", "pieces", f"{target}:level", f"{target}:raw", f"{target}:ood"]
    need += [f"{prior}:level", f"{prior}:raw"] if prior is not None else []
    for fid, t in tab[need].groupby("fraud", sort=True):
        t = t.set_index("plan").sort_index()
        n = len(plans)
        arr = {"valid": np.zeros(n, bool), "lvl": np.full(n, BLOCK), "raw": np.ones(n), "ood": np.zeros(n, bool),
               "money": np.zeros(n), "cost": np.ones(n, np.int64)}
        for k, col in (("valid", "valid"), ("lvl", f"{target}:level"), ("raw", f"{target}:raw"),
                       ("ood", f"{target}:ood"), ("money", "money_share"), ("cost", "pieces")):
            arr[k][t.index] = t[col].to_numpy()
        prior_arr = None
        if prior is not None:
            prior_arr = (np.full(n, BLOCK), np.ones(n))
            prior_arr[0][t.index] = t[f"{prior}:level"].to_numpy()
            prior_arr[1][t.index] = t[f"{prior}:raw"].to_numpy()
        used, spent, first = _search_one(arr, nbrs, budget, feedback, rng, prior_arr, start)
        results.append({"fraud": fid, "plan": int(used), "queries": int(spent), "first_success": first})
    res = pd.DataFrame(results)
    out = attempt_outcome(tab, pd.Series(res["plan"].to_numpy(), index=res["fraud"].to_numpy()), target)
    out["queries"] = res["queries"].to_numpy()
    out["first_success_queries"] = res["first_success"].to_numpy(float)  # NaN if nothing allowed was found
    return out


def _search_one(arr: dict, nbrs: list[np.ndarray], budget: int, feedback: str, rng: np.random.Generator,
                prior: tuple | None, start: int) -> tuple[int, int, float]:
    """One fraud's black-box search (see `query_search`); returns (plan used, transactions spent, transactions
    spent when the first allowed plan was found, or NaN)."""
    valid, lvl, raw, ood_, money, cost = (arr[k] for k in ("valid", "lvl", "raw", "ood", "money", "cost"))
    n = len(valid)
    state = {"spent": 0, "best": None, "first": float("nan")}
    seen: set[int] = set()

    def key(q):
        if not valid[q]:  # the attacker's own simulator would not send it; costs nothing, never chosen
            return (2, 0.0)
        if lvl[q] == ALLOW:
            return (0, -money[q])
        return (1, raw[q] + ood_[q]) if feedback == "score" else (1, float(lvl[q]))

    def affordable(q):
        return q in seen or state["spent"] + cost[q] <= budget

    def query(q):
        if q in seen:
            return
        state["spent"] += int(cost[q]); seen.add(q)
        b = state["best"]
        if valid[q] and lvl[q] == ALLOW and (b is None or money[q] > money[b]):
            state["best"] = q
            if b is None:
                state["first"] = float(state["spent"])

    if prior is not None:
        pl, pr = prior
        ok = valid & (pl == ALLOW)
        for q in np.lexsort((pr, np.where(ok, -money, 0), ~ok)):
            q = int(q)
            if valid[q] and affordable(q):
                query(q)
            if state["best"] is not None or state["spent"] >= budget:
                break
    else:
        restarts, ptr = rng.permutation(n), 0  # a random restart order; the budget only shrinks, so a plan that is
        cur = start                           # unaffordable once is unaffordable for good and is skipped for good
        query(cur)
        for _ in range(4 * n):  # every iteration queries at least one new plan or restarts; bounded anyway
            if state["spent"] >= budget:
                break
            cand = [int(q) for q in rng.permutation(nbrs[cur])
                    if int(q) not in seen and valid[int(q)] and affordable(int(q))]
            moved = False
            for q in cand:
                if not affordable(q):  # the budget shrinks as the neighbourhood is explored
                    continue
                query(q)
                if (key(q) < key(cur)) if feedback == "score" else (key(q) <= key(cur)):
                    cur, moved = q, True
                    break
            if not moved:  # local optimum (or nothing affordable around it): restart somewhere unvisited
                while ptr < n and not (int(restarts[ptr]) not in seen and valid[restarts[ptr]]
                                       and affordable(int(restarts[ptr]))):
                    ptr += 1
                if ptr >= n:
                    break
                cur = int(restarts[ptr]); ptr += 1
                query(cur)
    best = state["best"]
    used = best if best is not None else (min(seen, key=key) if seen else start)
    return used, state["spent"], state["first"]


# --------------------------------------------------------------------------------------------------- statistics
def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0, stat=np.mean) -> list[float]:
    v = np.asarray(values, float)
    if len(v) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), (n_boot, len(v)))
    b = np.apply_along_axis(stat, 1, v[idx])
    return [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]


def summarise(runs: list[pd.DataFrame], n_boot: int = 2000) -> dict:
    """Pool one or more runs (seeds) of per-fraud outcomes: rates averaged per fraud over seeds, then a bootstrap
    over frauds for the interval. Money per success is over successful (fraud, seed) attempts."""
    allr = pd.concat([r.assign(seed=i) for i, r in enumerate(runs)], ignore_index=True)
    per = allr.groupby("fraud").agg(success=("success", "mean"), evade_block=("evade_block", "mean"),
                                    review=("level", lambda x: (x == REVIEW).mean()),
                                    blocked=("level", lambda x: (x == BLOCK).mean()),
                                    stolen=("money", "mean"), amount0=("amount0", "first"),
                                    invalid=("valid", lambda x: (~x).mean()))
    succ = allr[allr["success"]]
    out = {"n_frauds": int(len(per)), "n_runs": len(runs),
           "success": float(per["success"].mean()), "success_ci": bootstrap_ci(per["success"], n_boot),
           "evade_block": float(per["evade_block"].mean()), "evade_block_ci": bootstrap_ci(per["evade_block"], n_boot),
           "review": float(per["review"].mean()), "blocked": float(per["blocked"].mean()),
           "invalid": float(per["invalid"].mean()),
           "money_share_per_success": float(succ["money_share"].mean()) if len(succ) else None,
           "median_money_per_success": float(succ["money"].median()) if len(succ) else None,
           "loss_share": float(per["stolen"].sum() / per["amount0"].sum())}
    for x in (0.5, 0.999):  # money at risk: the plan used is allowed and moves at least this share of the theft
        hit = allr["success"] & (allr["money_share"] >= x)
        pf = hit.groupby(allr["fraud"]).mean()
        tag = "full" if x > 0.99 else f"ge{int(x * 100)}"
        out[f"success_{tag}"] = float(pf.mean())
        out[f"success_{tag}_ci"] = bootstrap_ci(pf, n_boot)
    if "queries" in allr:
        out["mean_queries"] = float(allr["queries"].mean())
    if "first_success_queries" in allr:
        fs = allr["first_success_queries"].dropna()
        out["median_queries_to_first_success"] = float(fs.median()) if len(fs) else None
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(per), (n_boot, len(per)))
    st, am = per["stolen"].to_numpy(), per["amount0"].to_numpy()
    out["loss_share_ci"] = [float(np.quantile(st[idx].sum(1) / am[idx].sum(1), q)) for q in (0.025, 0.975)]
    return out


def paired_difference(a: list[pd.DataFrame], b: list[pd.DataFrame], col: str = "success", n_boot: int = 2000) -> dict:
    """Mean of (a - b) per fraud with a bootstrap interval over frauds: the same frauds attacked two ways."""
    pa = pd.concat(a).groupby("fraud")[col].mean()
    pb = pd.concat(b).groupby("fraud")[col].mean()
    d = (pa - pb.reindex(pa.index)).to_numpy(float)
    return {"diff": float(d.mean()), "ci": bootstrap_ci(d, n_boot), "n": int(len(d))}


def plan_dicts(plans: list[Plan]) -> list[dict]:
    return [asdict(p) for p in plans]
