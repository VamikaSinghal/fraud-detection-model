"""Generate a PaySim-shaped synthetic CSV so the pipeline can run without Kaggle credentials.

Fraud rows mimic the real pattern: TRANSFER or CASH_OUT that empties the origin account while the
destination balance does not move. Legit rows keep balances consistent.

`generate(..., realism=...)` offers non-default variants for stress-testing conclusions against the generator's own
artifacts (audit AUD-20). The default output is unchanged byte for byte: every variant first makes exactly the
default draws, then edits the rows with a separate random stream, so all variants of one seed share their base
rows, labels and split membership and can be compared pairwise.
"""

import argparse
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from fraud_detection import config

TYPES = ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"]
TYPE_P = [0.35, 0.34, 0.22, 0.08, 0.01]


@dataclass(frozen=True)
class Realism:
    """Generator options. The field defaults reproduce the original generator exactly.

    Bookkeeping (how balances are recorded) versus behaviour (what fraudsters do):
    - fraud_dest_credit: frauds credit the destination like legit rows, removing the 'money vanished' identity that
      80% of default frauds carry and almost no legit transfer does.
    - fraud_dest_noise: the destination-recording noise legit rows get (25% of new destination balances replaced by
      an unrelated balance) applies to frauds too.
    - consistent_drains: legit full drains come from funded accounts (no zero-amount transfers) and credit the
      destination with the drained amount (the default credits it with the pre-drain amount).
    - legit_drain_rate: share of legit TRANSFER/CASH_OUT rows that empty the origin (default 8%; extra drains are
      consistent).
    - fraud_balance: 'default' draws fraud origin balances from lognormal(10, 1.6); 'legit_like' maps them onto the
      legit funded-balance distribution lognormal(9, 1.5), keeping their rank.
    - fraud_full_drain, fraud_partial_low: share of frauds that take the whole balance, and the lower end of the
      fraction U(low, 0.95) the others take (defaults 0.7 and 0.5).
    - zero_balance_frauds: share of frauds whose origin balance is recorded as zero before and after (a stale ledger,
      as 30% of legit origins are recorded).
    - balance_noise: class-independent share of rows whose recorded new balances also absorb one concurrent movement
      (origin and destination independently; merchants keep their empty balances).
    - mule_legit_share: share of legit customer-destination rows re-routed to the fraud mule accounts, so mules
      also receive legitimate money.
    """

    fraud_dest_credit: bool = False
    fraud_dest_noise: bool = False
    consistent_drains: bool = False
    legit_drain_rate: float = 0.08
    fraud_balance: str = "default"
    fraud_full_drain: float = 0.7
    fraud_partial_low: float = 0.5
    zero_balance_frauds: float = 0.0
    balance_noise: float = 0.0
    mule_legit_share: float = 0.0

    def is_default(self) -> bool:
        return self == Realism()


_CONSISTENT = Realism(fraud_dest_credit=True, fraud_dest_noise=True, consistent_drains=True)
PRESETS = {
    "default": Realism(),
    # the ledger records both classes the same way; fraud behaviour (full drains, rich victims, mules) unchanged
    "consistent": _CONSISTENT,
    # also: legit drains common, fraud amounts and balances closer to legit, zero recorded balances (22%, the legit
    # TRANSFER/CASH_OUT share under these options) and concurrent movements in both classes. Signal left: type,
    # amount relative to balance, amount size, mule reuse.
    "harder": replace(_CONSISTENT, legit_drain_rate=0.25, fraud_balance="legit_like", fraud_full_drain=0.4,
                      fraud_partial_low=0.1, zero_balance_frauds=0.22, balance_noise=0.3),
}


def resolve(realism) -> Realism:
    if isinstance(realism, Realism):
        cfg = realism
    elif realism in PRESETS:
        cfg = PRESETS[realism]
    else:
        raise ValueError(f"unknown realism {realism!r}; choose one of {sorted(PRESETS)} or pass a Realism")
    if cfg.fraud_balance not in ("default", "legit_like"):
        raise ValueError(f"fraud_balance must be 'default' or 'legit_like', got {cfg.fraud_balance!r}")
    if not 0.08 <= cfg.legit_drain_rate <= 1:
        raise ValueError("legit_drain_rate must be in [0.08, 1]: the default 8% of drains are always drawn")
    for name in ("fraud_full_drain", "zero_balance_frauds", "balance_noise", "mule_legit_share"):
        if not 0 <= getattr(cfg, name) <= 1:
            raise ValueError(f"{name} must be in [0, 1]")
    if not 0 <= cfg.fraud_partial_low < 0.95:
        raise ValueError("fraud_partial_low must be in [0, 0.95)")
    return cfg


def _balances(rng, n):
    return np.where(rng.random(n) < 0.3, 0.0, rng.lognormal(9, 1.5, n)).round(2)


def _ids(rng, n, prefix):
    return [f"{prefix}{i}" for i in rng.integers(1_000_000_000, 2_000_000_000, n)]


def _pooled_ids(rng, n, prefix, pool_size, share, keep=None):
    """Mix of fresh ids and ids drawn from a small reusable pool (mule accounts, popular merchants)."""
    pool = rng.integers(1_000_000_000, 2_000_000_000, pool_size)
    fresh = rng.integers(1_000_000_000, 2_000_000_000, n)
    use_pool = rng.random(n) < share
    if keep is not None:
        keep["pool"] = [f"{prefix}{i}" for i in pool]
    return [f"{prefix}{i}" for i in np.where(use_pool, rng.choice(pool, n), fresh)]


def generate(rows: int, fraud_rate: float, seed: int = config.SEED, *, realism="default") -> pd.DataFrame:
    cfg = resolve(realism)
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
    mules = {}
    fraud = pd.DataFrame(
        {
            "step": rng.integers(1, 744, n_fraud),
            "type": rng.choice(["TRANSFER", "CASH_OUT"], size=n_fraud),
            "amount": amount_f,
            "nameOrig": _ids(rng, n_fraud, "C"),
            "oldbalanceOrg": old_org_f,
            "newbalanceOrig": new_org_f,
            "nameDest": _pooled_ids(rng, n_fraud, "C", 60, 0.7, keep=mules),  # mule accounts collect from many victims
            "oldbalanceDest": old_dest_f,
            "newbalanceDest": new_dest_f,
            "isFraud": 1,
        }
    )
    if not cfg.is_default():
        stream = np.random.default_rng(np.random.SeedSequence([seed, 0xA02]))
        legit, fraud = _apply_realism(legit, fraud, cfg, stream, noisy=noisy, drained=drained, mule_pool=mules["pool"])

    df = pd.concat([legit, fraud], ignore_index=True).sample(frac=1, random_state=seed)
    df["isFlaggedFraud"] = ((df["type"] == "TRANSFER") & (df["amount"] > 200_000)).astype(int)
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- realism variants
def _draws(rng, n: int) -> dict:
    """All random numbers a variant may use, drawn in a fixed order whatever the options, so variants of one seed
    share them (paired comparisons)."""
    return {"fresh_balance": rng.lognormal(9, 1.5, n).round(2), "u_drain": rng.random(n),
            "u_partial": rng.random(n), "fraction": rng.random(n), "u_zero": rng.random(n),
            "u_dest_noise": rng.random(n), "dest_noise_balance": _balances(rng, n),
            "u_orig_move": rng.random(n), "orig_move": rng.choice([-1.0, 1.0], n) * rng.lognormal(6.5, 1.6, n),
            "u_dest_move": rng.random(n), "dest_move": rng.choice([-1.0, 1.0], n) * rng.lognormal(6.5, 1.6, n),
            "u_mule": rng.random(n), "mule_pick": rng.integers(0, 1 << 30, n)}


def _concurrent_movements(df: pd.DataFrame, share: float, d: dict) -> pd.DataFrame:
    """Recorded new balances also absorb one unrelated movement for `share` of rows (both classes alike)."""
    if share <= 0:
        return df
    hit_o = d["u_orig_move"] < share
    df["newbalanceOrig"] = np.where(hit_o, np.clip(df["newbalanceOrig"] + d["orig_move"], 0, None),
                                    df["newbalanceOrig"]).round(2)
    hit_d = (d["u_dest_move"] < share) & ~df["nameDest"].str.startswith("M").to_numpy()
    df["newbalanceDest"] = np.where(hit_d, np.clip(df["newbalanceDest"] + d["dest_move"], 0, None),
                                    df["newbalanceDest"]).round(2)
    return df


def _apply_realism(legit: pd.DataFrame, fraud: pd.DataFrame, cfg: Realism, rng, *, noisy, drained, mule_pool):
    legit, fraud = legit.copy(), fraud.copy()
    dl, df_ = _draws(rng, len(legit)), _draws(rng, len(fraud))

    # ---- legit rows
    out_types = legit["type"].isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    drain = drained.copy() if cfg.consistent_drains else np.zeros(len(legit), bool)
    extra = (cfg.legit_drain_rate - 0.08) / (1 - 0.08)
    drain |= out_types & ~drained & (dl["u_drain"] < extra)
    if drain.any():
        old = legit["oldbalanceOrg"].to_numpy()
        old = np.where(drain & (old == 0), dl["fresh_balance"], old)
        amount = np.where(drain, old, legit["amount"].to_numpy())
        legit["oldbalanceOrg"] = old
        legit["amount"] = amount
        legit["newbalanceOrig"] = np.where(drain, 0.0, legit["newbalanceOrig"])
        credited = (legit["oldbalanceDest"] + legit["amount"]).round(2)
        legit["newbalanceDest"] = np.where(drain & ~noisy, credited, legit["newbalanceDest"])
    if cfg.mule_legit_share > 0:
        to_mule = (~legit["nameDest"].str.startswith("M").to_numpy()) & (dl["u_mule"] < cfg.mule_legit_share)
        picks = np.asarray(mule_pool)[dl["mule_pick"] % len(mule_pool)]
        legit["nameDest"] = np.where(to_mule, picks, legit["nameDest"].to_numpy())
    legit = _concurrent_movements(legit, cfg.balance_noise, dl)

    # ---- fraud rows
    old, amount, new = (fraud[c].to_numpy() for c in ("oldbalanceOrg", "amount", "newbalanceOrig"))
    ratio = amount / old
    resized = False
    if cfg.fraud_balance == "legit_like":
        old = np.exp(9 + 1.5 * (np.log(old) - 10) / 1.6).round(2)
        resized = True
    if (cfg.fraud_full_drain, cfg.fraud_partial_low) != (0.7, 0.5):
        part = df_["u_partial"] < 1 - cfg.fraud_full_drain
        ratio = np.where(part, cfg.fraud_partial_low + (0.95 - cfg.fraud_partial_low) * df_["fraction"], 1.0)
        resized = True
    if resized:  # otherwise keep the default arrays exactly
        amount = np.where(ratio >= 1.0, old, (old * ratio).round(2))
        new = np.clip(old - amount, 0, None).round(2)
    zero = df_["u_zero"] < cfg.zero_balance_frauds
    fraud["amount"] = amount
    fraud["oldbalanceOrg"] = np.where(zero, 0.0, old)
    fraud["newbalanceOrig"] = np.where(zero, 0.0, new)
    if cfg.fraud_dest_credit:
        fraud["newbalanceDest"] = (fraud["oldbalanceDest"] + fraud["amount"]).round(2)
    else:  # keep the default destination behaviour for the new amounts: unchanged, or credited for 20%
        moved = fraud["newbalanceDest"].to_numpy() != fraud["oldbalanceDest"].to_numpy()
        fraud["newbalanceDest"] = np.where(moved, (fraud["oldbalanceDest"] + fraud["amount"]).round(2),
                                           fraud["oldbalanceDest"])
    if cfg.fraud_dest_noise:
        fraud["newbalanceDest"] = np.where(df_["u_dest_noise"] < 0.25, df_["dest_noise_balance"],
                                           fraud["newbalanceDest"])
    fraud = _concurrent_movements(fraud, cfg.balance_noise, df_)
    return legit, fraud


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=300_000)
    p.add_argument("--fraud-rate", type=float, default=0.0013)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--realism", default="default", choices=sorted(PRESETS),
                   help="generator variant; 'default' is the original generator, byte for byte")
    p.add_argument("--out", default=None,
                   help="output CSV (default data/raw/synthetic.csv; required for a non-default --realism, so a "
                        "variant never replaces the canonical dataset)")
    a = p.parse_args(argv)
    if a.out is None:
        if a.realism != "default":
            p.error(f"--realism {a.realism} needs --out: the default path holds the canonical dataset")
        a.out = str(config.RAW_DIR / "synthetic.csv")
    df = generate(a.rows, a.fraud_rate, a.seed, realism=a.realism)
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"wrote {len(df):,} rows ({df['isFraud'].mean():.4%} fraud) to {a.out}")


if __name__ == "__main__":
    main()
