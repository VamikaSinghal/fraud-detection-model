"""A re-implementation of the transaction simulator documented in the Fraud Detection Handbook.

Source: Le Borgne, Siblini, Lebichot and Bontempi, "Reproducible Machine Learning for Credit Card Fraud Detection -
Practical Handbook", Universite Libre de Bruxelles, chapter 3, "Simulated dataset"
(https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html).
The handbook's own code is GPL-3.0 and its prose CC BY-SA 4.0; this module is written from the documented process, not
copied from that code, and is not byte-identical to the handbook's published files (its random streams differ).

The process, with the handbook's default parameters:
- customers: location ~ U(0,100)^2, mean amount ~ U(5,100), std = mean / 2, mean transactions per day ~ U(0,4);
- terminals: location ~ U(0,100)^2; a customer uses the terminals within radius 5 of their location;
- each day each customer makes Poisson(mean per day) transactions at times ~ N(43200 s, 20000 s), discarding draws
  outside the day; amounts ~ N(mean, std), a negative draw replaced by U(0, 2 * mean); terminal uniform among the
  customer's available terminals;
- fraud scenario 1: any amount above 220 is fraud;
- scenario 2: each day, 2 terminals are compromised and every transaction on them in the next 28 days is fraud;
- scenario 3: each day, 3 customers are compromised and a third of their transactions in the next 14 days have
  their amount multiplied by 5 and are fraud.
Later scenarios overwrite earlier ones, as in the handbook. Fraud is independent of time of day by construction.
"""

import numpy as np
import pandas as pd

DEFAULTS = {"n_customers": 5000, "n_terminals": 10000, "n_days": 183, "radius": 5.0, "seed": 0}
DAY = 86400


def generate(n_customers: int = 5000, n_terminals: int = 10000, n_days: int = 183, radius: float = 5.0,
             seed: int = 0, compromise_scale: float = 1.0) -> pd.DataFrame:
    """`compromise_scale` scales the daily number of compromised terminals (2) and customers (3), which the
    handbook fixes for its default population; a smaller population with scale = population ratio keeps the fraud
    rate near the original. At 1.0 the output is identical to the handbook's (same random stream)."""
    rng = np.random.default_rng(seed)
    cx, cy = rng.uniform(0, 100, n_customers), rng.uniform(0, 100, n_customers)
    mean_amt = rng.uniform(5, 100, n_customers)
    std_amt = mean_amt / 2
    per_day = rng.uniform(0, 4, n_customers)
    tx_, ty_ = rng.uniform(0, 100, n_terminals), rng.uniform(0, 100, n_terminals)

    # available terminals per customer as a CSR structure (chunked to bound memory)
    avail, offsets = [], [0]
    for start in range(0, n_customers, 500):
        d2 = ((cx[start:start + 500, None] - tx_[None, :]) ** 2 + (cy[start:start + 500, None] - ty_[None, :]) ** 2)
        for row in d2 < radius ** 2:
            idx = np.flatnonzero(row)
            avail.append(idx); offsets.append(offsets[-1] + len(idx))
    flat = np.concatenate(avail) if avail else np.array([], dtype=int)
    offsets = np.asarray(offsets)
    n_avail = np.diff(offsets)

    counts = rng.poisson(per_day[None, :], size=(n_days, n_customers))
    day_idx, cust_idx = np.nonzero(counts)
    reps = counts[day_idx, cust_idx]
    day = np.repeat(day_idx, reps); cust = np.repeat(cust_idx, reps)
    secs = np.round(rng.normal(DAY / 2, 20000, len(day)))
    keep = (secs > 0) & (secs < DAY) & (n_avail[cust] > 0)
    day, cust, secs = day[keep], cust[keep], secs[keep]
    amount = rng.normal(mean_amt[cust], std_amt[cust])
    neg = amount < 0
    amount[neg] = rng.uniform(0, 2 * mean_amt[cust[neg]])
    amount = np.round(amount, 2)
    pick = offsets[cust] + np.floor(rng.random(len(cust)) * n_avail[cust]).astype(int)
    terminal = flat[pick]

    df = pd.DataFrame({"customer": cust, "terminal": terminal, "day": day, "seconds": secs.astype(int),
                       "amount": amount})
    df["time"] = df["day"] * DAY + df["seconds"]
    df = df.sort_values("time", kind="stable").reset_index(drop=True)
    df["fraud"] = 0
    df["scenario"] = 0

    # scenario 1: large amounts
    m = df["amount"] > 220
    df.loc[m, ["fraud", "scenario"]] = [1, 1]
    # scenario 2: compromised terminals for 28 days
    term_day = df["terminal"].to_numpy(); dday = df["day"].to_numpy()
    for d in range(n_days):
        k = 2 if compromise_scale == 1.0 else min(n_terminals, rng.poisson(2 * compromise_scale))
        comp = rng.choice(n_terminals, size=k, replace=False)
        m = np.isin(term_day, comp) & (dday >= d) & (dday < d + 28)
        df.loc[m, ["fraud", "scenario"]] = [1, 2]
    # scenario 3: compromised customers, a third of their next 14 days' transactions, amount x5
    cust_day = df["customer"].to_numpy()
    for d in range(n_days):
        k = 3 if compromise_scale == 1.0 else min(n_customers, rng.poisson(3 * compromise_scale))
        comp = rng.choice(n_customers, size=k, replace=False)
        idx = np.flatnonzero(np.isin(cust_day, comp) & (dday >= d) & (dday < d + 14))
        if len(idx):
            hit = rng.choice(idx, size=len(idx) // 3, replace=False)
            df.loc[hit, "amount"] = (df.loc[hit, "amount"] * 5).round(2)
            df.loc[hit, ["fraud", "scenario"]] = [1, 3]
    return df
