"""Legitimate traffic, customers, legitimate-behaviour drift, and the model's view of a transaction.

Assumptions, each chosen so that the simulated inputs sit on the distribution the saved models were trained on:

- Legitimate transactions come from the legitimate half of `synth.generate`, with the same random draws in the same
  order (`legit_month` with the synth pool sizes reproduces `synth.generate(n, 0.0, seed)` exactly; tested). At a
  traffic `scale` below 1 the merchant and customer destination pools shrink by the same factor, so each account
  receives the same number of transactions a month and the account-history features keep their distribution.
- Time is hourly. The training data is one 31-day month (steps 1..743) whose history features count from the start
  of that month, so the simulator presents each simulated month the same way: `step` is the hour of the month and
  history restarts on the first of the month. This is an artefact of the one-month training data, kept on purpose:
  letting history accumulate for months would move the cumulative features off the training range for every
  transaction, and the simulation would then measure that artefact instead of the policies.
- PaySim origin accounts almost never repeat (orig_prior_txns is 0 for 99.98% of training rows), so the model sees a
  fresh origin id on every transaction. Customers exist for operations only: a separate `customer` id, persistent
  across months and drawn with heavy-tailed activity, carries friction (declines, holds) and churn.
- Legitimate drift is exogenous and policy-independent: `wallet_drain` (more TRANSFER/CASH_OUT that empty the
  account, the pattern the model associates with fraud), `amount_scale` (all money columns grow, a population
  shift), `transfer_mix` (some payments become transfers to customer accounts whose balance does not move, a new
  product the model has never seen).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fraud_detection import synth
from fraud_detection.features import matrix
from fraud_detection.ood import MONEY
from fraud_detection.opsim.config import (
    LEGIT_PER_MONTH,
    MONTH_DAYS,
    MONTH_HOURS,
    SYNTH_CUSTOMER_POOL,
    SYNTH_MERCHANT_POOL,
    LegitShift,
    SimConfig,
)
from fraud_detection.sequence import WINDOW, add_account_history, add_history

RAW_COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest",
               "oldbalanceDest", "newbalanceDest"]
BASE_WALLET_DRAIN = 0.08  # synth.generate empties the account on 8% of legit TRANSFER/CASH_OUT


def legit_month(rng: np.random.Generator, n: int, merchant_pool: int = SYNTH_MERCHANT_POOL,
                customer_pool: int = SYNTH_CUSTOMER_POOL) -> pd.DataFrame:
    """The legitimate rows of `synth.generate`, draw for draw, with configurable destination pool sizes."""
    b = synth._balances
    typ = rng.choice(synth.TYPES, size=n, p=synth.TYPE_P)
    amount = rng.lognormal(6.5, 1.6, n).round(2)
    old_org = b(rng, n)
    new_org = np.where(typ == "CASH_IN", old_org + amount, np.clip(old_org - amount, 0, None)).round(2)
    merchant = np.isin(typ, ["PAYMENT", "DEBIT"])
    old_dest = np.where(merchant, 0.0, b(rng, n))
    new_dest = np.where(merchant, 0.0, old_dest + amount).round(2)
    noisy = rng.random(n) < 0.25
    new_dest = np.where(noisy, b(rng, n), new_dest)
    drained = (rng.random(n) < BASE_WALLET_DRAIN) & np.isin(typ, ["TRANSFER", "CASH_OUT"])
    new_org = np.where(drained, 0.0, new_org)
    amount = np.where(drained, old_org, amount)
    dest_ids = np.where(merchant, np.array(synth._pooled_ids(rng, n, "M", merchant_pool, 0.9)),
                        np.array(synth._pooled_ids(rng, n, "C", customer_pool, 0.3)))
    return pd.DataFrame({
        "step": rng.integers(1, MONTH_HOURS, n), "type": typ, "amount": amount, "nameOrig": synth._ids(rng, n, "C"),
        "oldbalanceOrg": old_org, "newbalanceOrig": new_org, "nameDest": dest_ids, "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
    })


def ramp(day: np.ndarray | int, start: int, ramp_days: int) -> np.ndarray:
    """0 before `start`, rising linearly to 1 over `ramp_days` days (1 = a sudden switch on `start`)."""
    d = np.asarray(day, dtype=float)
    return np.clip((d - start + 1) / max(ramp_days, 1), 0.0, 1.0) * (d >= start)


def apply_legit_shift(df: pd.DataFrame, day: np.ndarray, shift: LegitShift, rng: np.random.Generator) -> pd.DataFrame:
    """Apply one exogenous legitimate-behaviour shift to raw rows whose absolute day is `day`."""
    level = ramp(day, shift.start_day, shift.ramp_days)
    if not level.any():
        return df
    out = df.copy()
    if shift.kind == "amount_scale":
        f = 1.0 + (shift.magnitude - 1.0) * level
        out[MONEY] = (out[MONEY].to_numpy() * f[:, None]).round(2)
    elif shift.kind == "wallet_drain":
        target = BASE_WALLET_DRAIN + (shift.magnitude - BASE_WALLET_DRAIN) * level
        q = np.clip((target - BASE_WALLET_DRAIN) / (1 - BASE_WALLET_DRAIN), 0, 1)
        eligible = (out["type"].isin(["TRANSFER", "CASH_OUT"]) & (out["oldbalanceOrg"] > 0)
                    & (out["newbalanceOrig"] > 0)).to_numpy()
        hit = eligible & (rng.random(len(out)) < q)
        out.loc[hit, "amount"] = out.loc[hit, "oldbalanceOrg"]
        out.loc[hit, "newbalanceOrig"] = 0.0
    elif shift.kind == "transfer_mix":
        hit = (out["type"] == "PAYMENT").to_numpy() & (rng.random(len(out)) < shift.magnitude * level)
        out.loc[hit, "type"] = "TRANSFER"
        out.loc[hit, "nameDest"] = [f"C{i}" for i in rng.integers(4_000_000_000, 4_900_000_000, int(hit.sum()))]
    else:
        raise ValueError(f"unknown legit shift {shift.kind!r}")
    return out


class AccountIndex:
    """One month's legitimate rows grouped by account: sorted steps and amounts per account."""

    def __init__(self, frame: pd.DataFrame, col: str):
        codes, uniques = pd.factorize(frame[col].astype(object))
        step = frame["step"].to_numpy(dtype=np.int64)
        order = np.lexsort((step, codes))
        self.step = step[order]
        self.amount = frame["amount"].to_numpy(dtype=np.float64)[order]
        self.start = np.searchsorted(codes[order], np.arange(len(uniques) + 1), side="left")
        self.group = {k: i for i, k in enumerate(uniques)}

    def prior(self, key, step: int, window: int = WINDOW) -> tuple[int, float, int]:
        """(rows with step < `step`, their amount, rows with step - window <= s < step) for one account."""
        g = self.group.get(key)
        if g is None:
            return 0, 0.0, 0
        a, b = self.start[g], self.start[g + 1]
        st = self.step[a:b]
        n = int(np.searchsorted(st, step, side="left"))
        w = int(np.searchsorted(st, max(step - window, 0), side="left"))
        return n, float(self.amount[a: a + n].sum()), n - w


@dataclass
class LegitStream:
    """Every legitimate transaction of the horizon, sorted by time, with the model's feature matrix."""

    X: np.ndarray  # (n, n_features), aligned to the bundle columns
    columns: list[str]
    t: np.ndarray  # absolute hour
    day: np.ndarray  # absolute day
    hour: np.ndarray  # hour of day
    amount: np.ndarray
    customer: np.ndarray
    is_transfer: np.ndarray  # TRANSFER or CASH_OUT (the only types fraud uses in the training data)
    day_start: np.ndarray  # index of each day's first row; day d is rows [day_start[d], day_start[d + 1])
    n_customers: int
    month_frames: list[pd.DataFrame]  # raw rows per month (step, accounts, amount): the reference for history
    month_index: list[dict[str, AccountIndex]]  # the same rows indexed by account, for fast fraud-row history

    def day_slice(self, d: int) -> slice:
        return slice(int(self.day_start[d]), int(self.day_start[d + 1]))

    def __len__(self) -> int:
        return len(self.t)


def scaled_pool(base: int, scale: float) -> int:
    return max(1, int(round(base * scale)))


def build_legit(cfg: SimConfig, bundle: dict, seed: int) -> LegitStream:
    """Generate, drift, and featurise the legitimate stream for one (scenario, seed). Policy-independent."""
    scale = cfg.traffic.scale
    n_month = int(round(LEGIT_PER_MONTH * scale))
    crng = np.random.default_rng([seed, 11])
    n_customers = max(10, int(round(n_month / cfg.traffic.txns_per_customer)))
    activity = crng.gamma(cfg.traffic.customer_activity_shape, 1.0, n_customers)
    activity /= activity.sum()

    frames, mats = [], []
    for m in range(cfg.traffic.months):
        rng = np.random.default_rng([seed, 1, m])
        pool_scale = scale if cfg.traffic.scale_pools else 1.0
        df = legit_month(rng, n_month, scaled_pool(SYNTH_MERCHANT_POOL, pool_scale),
                         scaled_pool(SYNTH_CUSTOMER_POOL, pool_scale))
        df = df.sort_values("step", kind="stable").reset_index(drop=True)
        day = m * MONTH_DAYS + df["step"].to_numpy() // 24
        drng = np.random.default_rng([seed, 2, m])
        for shift in cfg.drift.legit_shifts():
            df = apply_legit_shift(df, day, shift, drng)
        df = add_account_history(df)  # within the month, strictly earlier steps only
        df["t"] = m * MONTH_HOURS + df["step"].to_numpy()
        df["customer"] = crng.choice(n_customers, size=len(df), p=activity)
        frames.append(df)
        mats.append(matrix(bundle, df[RAW_COLUMNS + history_cols()]).to_numpy())
    full = pd.concat(frames, ignore_index=True)
    t = full["t"].to_numpy()
    day = t // 24
    n_days = cfg.days
    day_start = np.searchsorted(day, np.arange(n_days + 1), side="left")
    return LegitStream(
        X=np.vstack(mats), columns=list(bundle["columns"]), t=t, day=day, hour=t % 24,
        amount=full["amount"].to_numpy(), customer=full["customer"].to_numpy(),
        is_transfer=full["type"].isin(["TRANSFER", "CASH_OUT"]).to_numpy(), day_start=day_start,
        n_customers=n_customers, month_frames=[f[["step", "nameDest", "nameOrig", "amount"]] for f in frames],
        month_index=[{col: AccountIndex(f, col) for col in ("nameDest", "nameOrig")} for f in frames],
    )


def history_cols() -> list[str]:
    from fraud_detection.sequence import history_columns

    return history_columns("dest") + history_columns("orig")


def fraud_history(today: pd.DataFrame, month_legit: pd.DataFrame, month_fraud: pd.DataFrame) -> pd.DataFrame:
    """History features for today's fraud rows, against everything earlier in the same month.

    Only earlier rows that share a destination or origin with today's rows can contribute, so the lookup is
    restricted to those before the vectorised count. Result equals `add_account_history` on the whole month."""
    out = today.copy()
    for col, prefix in (("nameDest", "dest"), ("nameOrig", "orig")):
        keys = set(today[col])
        parts = [p[p[col].isin(keys)][["step", col, "amount"]] for p in (month_legit, month_fraud) if len(p)]
        prior = pd.concat(parts, ignore_index=True) if parts else today.iloc[:0][["step", col, "amount"]]
        both = pd.concat([prior.assign(_today=False), today[["step", col, "amount"]].assign(_today=True)],
                         ignore_index=True)
        h = add_history(both, col, prefix)
        mine = h[h["_today"].to_numpy()]
        for c in (f"{prefix}_prior_txns", f"{prefix}_prior_amount", f"{prefix}_prior_txns_24h"):
            out[c] = mine[c].to_numpy()
    return out


def fraud_history_fast(rows: dict[str, np.ndarray], index: dict[str, AccountIndex], book: dict) -> dict:
    """`fraud_history` for a dict of fraud rows, against the month's indexed legitimate rows and `book`, this run's
    earlier fraud rows of the month (account -> list of (step, amount); today's rows are added to it).

    Same counts as `fraud_history` (tested); the amount sums can differ in the last bits of a float."""
    out = dict(rows)
    step = rows["step"].astype(np.int64)
    n = len(step)
    for col, prefix in (("nameDest", "dest"), ("nameOrig", "orig")):
        keys = rows[col]
        b = book.setdefault(col, {})
        txns, amt, win = np.zeros(n, np.int64), np.zeros(n), np.zeros(n, np.int64)
        for i in range(n):
            k, s = keys[i], int(step[i])
            c, a, w = index[col].prior(k, s)
            for s2, a2 in b.get(k, ()):
                if s2 < s:
                    c += 1
                    a += a2
                    w += s2 >= s - WINDOW
            for j in range(n):
                if keys[j] == k and step[j] < s:
                    c += 1
                    a += float(rows["amount"][j])
                    w += step[j] >= s - WINDOW
            txns[i], amt[i], win[i] = c, a, w
        for i in range(n):
            b.setdefault(keys[i], []).append((int(step[i]), float(rows["amount"][i])))
        out[f"{prefix}_prior_txns"], out[f"{prefix}_prior_amount"] = txns, amt
        out[f"{prefix}_prior_txns_{WINDOW}h"] = win
    return out


TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")


def fast_matrix(columns: list[str], rows: dict[str, np.ndarray]) -> np.ndarray:
    """`features.matrix` for a dict of raw rows with history columns, without pandas (the day loop scores a few
    fraud rows at a time, where pandas overhead dominates). Raises KeyError on a column it does not know; equality
    with `features.matrix` is tested."""
    r = {k: (np.asarray(v, dtype=np.float64) if k not in ("type", "nameDest", "nameOrig") else v)
         for k, v in rows.items() if k in RAW_COLUMNS or k.startswith(("dest_prior", "orig_prior"))}
    step = np.asarray(rows["step"], dtype=np.int64)
    amount, old_o, new_o = r["amount"], r["oldbalanceOrg"], r["newbalanceOrig"]
    old_d, new_d = r["oldbalanceDest"], r["newbalanceDest"]
    derived = {
        "errorBalanceOrig": lambda: new_o + amount - old_o,
        "errorBalanceDest": lambda: old_d + amount - new_d,
        "deltaOrig": lambda: old_o - new_o,
        "deltaDest": lambda: new_d - old_d,
        "amountToOrigBalance": lambda: amount / (old_o + 1.0),
        "logAmount": lambda: np.log1p(amount),
        "hourOfDay": lambda: step % 24,
        "dayOfMonth": lambda: step // 24,
        "origEmptiedOut": lambda: (new_o == 0) & (old_o > 0),
        "destIsMerchant": lambda: np.char.startswith(np.asarray(rows["nameDest"], dtype=str), "M"),
        "destIsNew": lambda: r["dest_prior_txns"] == 0,
        **{f"type_{t}": (lambda t=t: np.asarray(rows["type"]) == t) for t in TYPES},
    }
    out = np.empty((len(step), len(columns)))
    for j, c in enumerate(columns):
        out[:, j] = r[c] if c in r else derived[c]()
    return out
