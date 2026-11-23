"""Generate a PaySim-shaped synthetic CSV so the pipeline can run without Kaggle credentials.

Fraud rows mimic the real pattern: TRANSFER or CASH_OUT that empties the origin account while the
destination balance does not move. Legit rows keep balances consistent.
"""

import argparse

import numpy as np
import pandas as pd

from fraud_detection import config

TYPES = ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]
TYPE_P = [0.35, 0.34, 0.22, 0.08, 0.01]


def _balances(rng, n):
    return np.where(rng.random(n) < 0.3, 0.0, rng.lognormal(9, 1.5, n)).round(2)


def _ids(rng, n, prefix):
    return [f"{prefix}{i}" for i in rng.integers(1_000_000_000, 2_000_000_000, n)]


def _pooled_ids(rng, n, prefix, pool_size, share):
    """Mix of fresh ids and ids drawn from a small reusable pool (mule accounts, popular merchants)."""
    pool = rng.integers(1_000_000_000, 2_000_000_000, pool_size)
    fresh = rng.integers(1_000_000_000, 2_000_000_000, n)
    use_pool = rng.random(n) < share
    return [f"{prefix}{i}" for i in np.where(use_pool, rng.choice(pool, n), fresh)]


def generate(rows: int, fraud_rate: float, seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = int(rows * fraud_rate)
    n_legit = rows - n_fraud

    typ = rng.choice(TYPES, size=n_legit, p=TYPE_P)
    amount = rng.lognormal(6.5, 1.6, n_legit).round(2)
    old_org = _balances(rng, n_legit)
    new_org = np.where(typ == "CASH_IN", old_org + amount, np.clip(old_org - amount, 0, None)).round(2)
    merchant = np.isin(typ, ["PAYMENT", "DEBIT"])
    old_dest = np.where(merchant, 0.0, _balances(rng, n_legit))
    new_dest = np.where(merchant, 0.0, old_dest + amount).round(2)
    # real PaySim has many inconsistent balances on legit rows; mimic that noise
    noisy = rng.random(n_legit) < 0.25
    new_dest = np.where(noisy, _balances(rng, n_legit), new_dest)
    drained = (rng.random(n_legit) < 0.08) & np.isin(typ, ["TRANSFER", "CASH_OUT"])
    new_org = np.where(drained, 0.0, new_org)
    amount = np.where(drained, old_org, amount)
    dest_ids = np.where(merchant, np.array(_pooled_ids(rng, n_legit, "M", 500, 0.9)),
                        np.array(_pooled_ids(rng, n_legit, "C", 20_000, 0.3)))
    legit = pd.DataFrame(
        {
            "step": rng.integers(1, 744, n_legit),
            "type": typ,
            "amount": amount,
            "nameOrig": _ids(rng, n_legit, "C"),
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "nameDest": dest_ids,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "isFraud": 0,
        }
    )

    old_org_f = rng.lognormal(10, 1.6, n_fraud).round(2)
    partial = rng.random(n_fraud) < 0.3
    amount_f = np.where(partial, old_org_f * rng.uniform(0.5, 0.95, n_fraud), old_org_f).round(2)
    new_org_f = np.clip(old_org_f - amount_f, 0, None).round(2)
    old_dest_f = _balances(rng, n_fraud)
    consistent = rng.random(n_fraud) < 0.2
    new_dest_f = np.where(consistent, old_dest_f + amount_f, old_dest_f).round(2)
    fraud = pd.DataFrame(
        {
            "step": rng.integers(1, 744, n_fraud),
            "type": rng.choice(["TRANSFER", "CASH_OUT"], size=n_fraud),
            "amount": amount_f,
            "nameOrig": _ids(rng, n_fraud, "C"),
            "oldbalanceOrg": old_org_f,
            "newbalanceOrig": new_org_f,
            "nameDest": _pooled_ids(rng, n_fraud, "C", 60, 0.7),  # mule accounts collect from many victims
            "oldbalanceDest": old_dest_f,
            "newbalanceDest": new_dest_f,
            "isFraud": 1,
        }
    )

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=seed)
    df["isFlaggedFraud"] = ((df["type"] == "TRANSFER") & (df["amount"] > 200_000)).astype(int)
    return df.reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=300_000)
    p.add_argument("--fraud-rate", type=float, default=0.0013)
    p.add_argument("--out", default=str(config.RAW_DIR / "synthetic.csv"))
    a = p.parse_args()
    df = generate(a.rows, a.fraud_rate)
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} rows ({df['isFraud'].mean():.4%} fraud) to {a.out}")


if __name__ == "__main__":
    main()
