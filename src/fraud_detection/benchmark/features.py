"""Native features per dataset, and the common schema used for cross-dataset experiments.

Native features use everything a dataset offers and are only comparable within that dataset. The common schema
(`COMMON_V1`) is deliberately small and scale-free, because amounts are in different currencies and entities mean
different things across datasets:

    amount_pct          percentile of the amount within the dataset's own training-window amounts (label-free)
    amount_rel_src      log(amount) - log(mean of the sender's amounts in the previous 7 days)
    hour_sin, hour_cos  time of day, only where the time origin makes it meaningful
    src_txns_24h/7d     the sender's transactions strictly before this one, in the last 24 hours / 7 days
    dst_txns_24h/7d     the same for the receiver

A column a dataset cannot provide is NaN, never imputed with a made-up value. `available_common` lists what a dataset
really has; cross-dataset experiments use only the columns available in both datasets, under a schema name that
lists them, so two models are comparable only if their schemas say so.
"""

import numpy as np
import pandas as pd

from fraud_detection.benchmark.registry import DatasetSpec
from fraud_detection.benchmark.schema import FeatureSchema

DAY, HOUR = 86400.0, 3600.0
COMMON_V1 = ("amount_pct", "amount_rel_src", "hour_sin", "hour_cos", "src_txns_24h", "src_txns_7d", "dst_txns_24h",
             "dst_txns_7d")


def entity_window(entity: pd.Series, t: np.ndarray, window: float, weights: np.ndarray | None = None,
                  delay: float = 0.0) -> np.ndarray:
    """For every row: sum of `weights` (count if None) over rows of the same entity with time in
    [t - delay - window, t - delay). Strictly earlier than t - delay, so nothing at or after the decision is used."""
    codes, _ = pd.factorize(entity.astype(str))
    ti = np.floor(np.asarray(t, dtype=float)).astype(np.int64)
    big = int(ti.max()) + int(window) + int(delay) + 2
    key = codes.astype(np.int64) * big + ti
    order = np.argsort(key, kind="stable")
    skey = key[order]
    w = np.ones(len(ti)) if weights is None else np.asarray(weights, dtype=float)
    cum = np.concatenate([[0.0], np.cumsum(w[order])])
    base = codes.astype(np.int64) * big
    hi = base + np.maximum(ti - int(delay), 0)
    lo = base + np.maximum(ti - int(delay) - int(window), 0)
    return cum[np.searchsorted(skey, hi, side="left")] - cum[np.searchsorted(skey, lo, side="left")]


# ------------------------------------------------------------------------------------------------ native
def _native_paysim(df: pd.DataFrame) -> pd.DataFrame:
    from fraud_detection.features import engineer, to_matrix

    raw = pd.DataFrame({"step": df["raw__step"].astype(int), "type": df["raw__type"], "amount": df["amount"],
                        "nameOrig": df["src_id"], "oldbalanceOrg": df["raw__oldbalanceOrg"],
                        "newbalanceOrig": df["raw__newbalanceOrig"], "nameDest": df["dst_id"],
                        "oldbalanceDest": df["raw__oldbalanceDest"], "newbalanceDest": df["raw__newbalanceDest"]})
    X, _ = to_matrix(engineer(raw))
    for t in ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"):  # fixed one-hot layout across samples
        X[f"type_{t}"] = X.get(f"type_{t}", 0)
    # the absolute time index is not a deployable feature (audit AUD-07)
    return X.drop(columns=["step", "dayOfMonth"], errors="ignore").astype(float)


def _native_handbook(df: pd.DataFrame, delay_days: int = 7) -> pd.DataFrame:
    t = df["event_time"].to_numpy()
    secs = t % DAY
    weekday = ((t // DAY) + 6) % 7  # day 0 is Sunday 2018-04-01
    X = pd.DataFrame({"amount": df["amount"], "is_weekend": (weekday >= 5).astype(float),
                      "is_night": (secs <= 6 * HOUR).astype(float)}, index=df.index)
    amt = df["amount"].to_numpy()
    for d in (1, 7, 30):
        n = entity_window(df["src_id"], t, d * DAY)
        s = entity_window(df["src_id"], t, d * DAY, amt)
        X[f"customer_txns_{d}d"] = n
        X[f"customer_mean_amount_{d}d"] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        # terminal risk uses labels, so only labels at least `delay_days` old (the handbook's feedback delay)
        nt = entity_window(df["dst_id"], t, d * DAY, delay=delay_days * DAY)
        nf = entity_window(df["dst_id"], t, d * DAY, df["label"].to_numpy(), delay=delay_days * DAY)
        X[f"terminal_txns_{d}d"] = nt
        X[f"terminal_risk_{d}d"] = np.where(nt > 0, nf / np.maximum(nt, 1), 0.0)
    return X


def _native_raw(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c.startswith("raw__")]
    num = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in cols if c not in num]
    X = df[num].astype(float).rename(columns=lambda c: c[5:])
    for c in cat:
        for v in sorted(df[c].dropna().unique()):
            X[f"{c[5:]}={v}"] = (df[c] == v).astype(float)
    if df["amount"].notna().any():
        X["amount"] = df["amount"]
        X["log_amount"] = np.log1p(df["amount"])
    return X


NATIVE = {"synthetic_paysim": _native_paysim, "paysim": _native_paysim, "paysim_mirror": _native_paysim,
          "handbook_sim": _native_handbook, "ulb_creditcard": _native_raw, "baf_base": _native_raw,
          "ieee_cis": _native_raw, "elliptic": _native_raw}


def native(df: pd.DataFrame, spec: DatasetSpec) -> tuple[pd.DataFrame, FeatureSchema]:
    X = NATIVE[spec.key](df)
    X = X.loc[:, sorted(X.columns)]
    return X, FeatureSchema(name=f"native:{spec.key}", columns=tuple(X.columns), family="native",
                            datasets=(spec.key,))


# ------------------------------------------------------------------------------------------------ common
def common(df: pd.DataFrame, spec: DatasetSpec, amount_reference: np.ndarray | None) -> pd.DataFrame:
    """All COMMON_V1 columns; unavailable ones are NaN. `amount_reference` must be label-free training amounts."""
    t = df["event_time"].to_numpy()
    X = pd.DataFrame(index=df.index, columns=list(COMMON_V1), dtype=float)
    amt = df["amount"].to_numpy(dtype=float)
    if np.isfinite(amt).any() and amount_reference is not None and len(amount_reference):
        ref = np.sort(np.asarray(amount_reference, dtype=float)[np.isfinite(amount_reference)])
        X["amount_pct"] = np.searchsorted(ref, amt, side="right") / len(ref)
    if spec.time_of_day in ("meaningful", "uninformative-by-construction"):
        ang = 2 * np.pi * (t % DAY) / DAY
        X["hour_sin"], X["hour_cos"] = np.sin(ang), np.cos(ang)
    for side, col in (("src", "src_id"), ("dst", "dst_id")):
        if (df[col] != "").any():
            X[f"{side}_txns_24h"] = entity_window(df[col], t, DAY)
            X[f"{side}_txns_7d"] = entity_window(df[col], t, 7 * DAY)
    if (df["src_id"] != "").any() and np.isfinite(amt).any():
        n = entity_window(df["src_id"], t, 7 * DAY)
        s = entity_window(df["src_id"], t, 7 * DAY, np.nan_to_num(amt))
        mean = np.where(n > 0, s / np.maximum(n, 1), np.nan)
        X["amount_rel_src"] = np.log1p(amt) - np.log1p(mean)
    return X


MIN_COVERAGE = 0.01  # a common feature counts as available only if at least 1% of rows have it


def available_common(X: pd.DataFrame, min_coverage: float = MIN_COVERAGE) -> tuple[str, ...]:
    """Columns the dataset genuinely provides. A column present on a handful of rows (for example the relative amount
    in a dataset whose senders almost never repeat) is treated as unavailable rather than as signal."""
    return tuple(c for c in COMMON_V1 if X[c].notna().mean() >= min_coverage)


def common_schema(columns, datasets) -> FeatureSchema:
    cols = tuple(c for c in COMMON_V1 if c in set(columns))
    return FeatureSchema(name=f"common:v1[{','.join(cols)}]", columns=cols, family="common",
                         datasets=tuple(sorted(datasets)),
                         notes="scale-free shared features; NaN where a dataset lacks the underlying field")
