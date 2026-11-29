"""A07 observability study: worlds, scenarios, scoring and window statistics.

All data here are SYNTHETIC PaySim-shaped transactions from `fraud_detection.synth`, drawn with seeds the shipped
pipeline never used. A "world" is one month of traffic produced exactly the way `fraud-data` produces its own file:
300,000 rows over steps 1..743 at 0.13% fraud, account history computed over the whole world (strictly earlier rows
of the same account). Scenarios change the raw transactions *before* history is computed, so every derived feature
(prior counts, prior amounts, 24-hour velocity, `destIsNew`) is recomputed exactly ("history-exact").

Rows are scored by the shipped artifacts (`models/best.joblib`, `models/ensemble.joblib`) through the deployed
decision path: raw score, isotonic calibrator, cost threshold and review band, OOD override. A window is a
contiguous block of rows in time order. Window statistics are compared with the shipped monitoring reference
(`monitor.build_reference` on the validation split), the way `fraud-monitor` and `/monitor` compare them.

Approximation (checked by `check_ensemble_shortcut`): ensemble disagreement is computed only for rows whose served
score is at least `ENS_MIN_P`; other rows are given a disagreement of 0. The ensemble's "elevated" level is 0.05.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from math import sqrt

import joblib
import numpy as np
import pandas as pd

from fraud_detection import config, monitor, sequence, synth
from fraud_detection.adversarial import ATTACKS
from fraud_detection.calibration import decide
from fraud_detection.features import matrix
from fraud_detection.ood import MONEY, flag

RESULTS = config.ROOT / "experiments" / "results" / "a07-observability"
WORLD_ROWS, FRAUD_RATE, STEPS_PER_MONTH = 300_000, 0.0013, 744
STD_ELEVATED = 0.05  # api.py STD_ELEVATED: evasion_risk "elevated"
ENS_MIN_P = 1e-3
WINDOWS = {1_000: 100, 10_000: 30, 45_000: 18}  # size -> evenly spaced windows per world (45k ones overlap)
TRAILING_SIZES = (10_000, 45_000)
HISTORY = sequence.history_columns("dest") + sequence.history_columns("orig")
BINARY = ["origEmptiedOut", "destIsMerchant", "destIsNew"]
TYPES = ["type_CASH_IN", "type_CASH_OUT", "type_DEBIT", "type_PAYMENT", "type_TRANSFER"]
COUNTS = ["alert", "review", "block", "ood", "disagree"]


# ----------------------------------------------------------------------------------------------- context
@dataclass
class Context:
    bundle: dict
    ens: dict
    ref: dict  # the shipped reference: monitor.build_reference(bundle, validation matrix)
    ref_rows: pd.DataFrame  # validation rows scored like a window (for KS, rates, categorical shares)
    ref_sorted: dict  # column -> sorted reference values
    ref_cdf: dict  # column -> right-continuous reference ECDF at its own sorted values
    ref_cat: dict  # categorical/binary column -> reference share
    ref_counts: dict  # count signal -> reference count (out of ref_rows)


def load_context(n_jobs: int = 2) -> Context:
    """The shipped artifacts: models/best.joblib, models/ensemble.joblib, and the validation split as reference."""
    bundle = joblib.load(config.MODELS_DIR / "best.joblib")
    ens = joblib.load(config.MODELS_DIR / "ensemble.joblib")
    bundle["ood"]["detector"].n_jobs = n_jobs  # be polite on the shared machine; scores do not depend on it
    return make_context(bundle, ens, pd.read_parquet(config.PROCESSED_DIR / "val.parquet"))


def has_deciles(values) -> bool:
    """True when a feature's decile edges do not collapse: the rule `monitor.build_reference` used to keep a feature
    when the worlds were scored."""
    return len(np.unique(np.quantile(np.asarray(values, dtype=float), np.linspace(0, 1, 11)))) >= 3


def make_context(bundle: dict, ens: dict, val: pd.DataFrame) -> Context:
    """Reference as `fraud-monitor --reference` built it when the worlds were scored, plus the per-row reference the
    study needs. The monitor's reference has since gained the binary and near-constant inputs it used to drop (the
    third monitor fix of this sprint); the study keeps the thirteen continuous features so that its window tables
    stay reproducible, covers the categorical inputs with its own chi-square signal, and measures the added inputs
    separately (coverage_check.py)."""
    Xv = matrix(bundle, val)
    ref = monitor.build_reference(bundle, Xv)
    ref["features"] = {c: r for c, r in ref["features"].items() if has_deciles(Xv[c])}
    ctx = Context(bundle, ens, ref, None, {}, {}, {}, {})
    rows = score_frame(ctx, val, Xv)
    ctx.ref_rows = rows
    for c in ["p", *ref["features"]]:
        s = np.sort(rows[c].to_numpy(dtype=float))
        ctx.ref_sorted[c] = s
        ctx.ref_cdf[c] = np.searchsorted(s, s, side="right") / len(s)
    for c in BINARY + TYPES:
        ctx.ref_cat[c] = float(rows[c].mean())
    for c in COUNTS:
        ctx.ref_counts[c] = int(rows[c].sum())
    return ctx


# ----------------------------------------------------------------------------------------------- worlds
def raw_world(seed: int, rows: int = WORLD_ROWS, fraud_rate: float = FRAUD_RATE) -> pd.DataFrame:
    """One month of raw traffic, generated exactly as `fraud-synth` does, minus the leakage column."""
    df = synth.generate(rows, fraud_rate, seed=seed).drop(columns=config.LEAKAGE_COLS)
    df["rid"] = np.arange(len(df), dtype=np.int64)
    return df


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute account history over the whole (possibly modified) world and order rows by time."""
    out = df.drop(columns=[c for c in HISTORY if c in df.columns])
    out = sequence.add_account_history(out)
    return out.sort_values("step", kind="stable").reset_index(drop=True)


def fraud_rows(rng: np.random.Generator, n: int, mule_pool: np.ndarray, pool_share: float = 0.7) -> pd.DataFrame:
    """New frauds drawn from synth.generate's fraud process (same formulas), sent to the world's mule pool."""
    old_org = rng.lognormal(10, 1.6, n).round(2)
    partial = rng.random(n) < 0.3
    amount = np.where(partial, old_org * rng.uniform(0.5, 0.95, n), old_org).round(2)
    new_org = np.clip(old_org - amount, 0, None).round(2)
    old_dest = synth._balances(rng, n)
    consistent = rng.random(n) < 0.2
    new_dest = np.where(consistent, old_dest + amount, old_dest).round(2)
    fresh = np.array([f"C{i}" for i in rng.integers(1_000_000_000, 2_000_000_000, n)])
    use_pool = rng.random(n) < pool_share
    dest = np.where(use_pool, rng.choice(mule_pool, n), fresh)
    return pd.DataFrame({"step": rng.integers(1, STEPS_PER_MONTH, n), "type": rng.choice(["TRANSFER", "CASH_OUT"], n),
                         "amount": amount, "nameOrig": synth._ids(rng, n, "C"), "oldbalanceOrg": old_org,
                         "newbalanceOrig": new_org, "nameDest": dest, "oldbalanceDest": old_dest,
                         "newbalanceDest": new_dest, "isFraud": 1})


def mule_pool(df: pd.DataFrame) -> np.ndarray:
    """Fraud destinations used more than once: the world's mule accounts (synth: 60 mules take 70% of frauds)."""
    counts = df.loc[df[config.TARGET] == 1, "nameDest"].value_counts()
    return counts.index[counts >= 2].to_numpy()


def _new_rids(df: pd.DataFrame, n: int, start_from: pd.DataFrame) -> np.ndarray:
    return int(start_from["rid"].max()) + 1 + np.arange(n, dtype=np.int64)


# ----------------------------------------------------------------------------------------------- scenarios
def sc_inflation(df, rng, factor=1.2):
    """Legitimate drift: every money field 20% larger (prices and balances up together; identities preserved)."""
    out = df.copy()
    out[MONEY] = (out[MONEY] * factor).round(2)
    return out


def sc_daytime(df, rng, share=0.7, start=8, end=20):
    """Legitimate drift: legit traffic moves to a daytime profile (70% between 08:00 and 20:00, 50% before)."""
    out = df.copy()
    legit = (out[config.TARGET] == 0).to_numpy()
    n = int(legit.sum())
    night = np.r_[np.arange(0, start), np.arange(end, 24)]
    hours = np.where(rng.random(n) < share, rng.integers(start, end, n), rng.choice(night, n))
    day = out.loc[legit, "step"].to_numpy() // 24
    out.loc[legit, "step"] = np.maximum(day * 24 + hours, 1)
    return out


def sc_new_merchants(df, rng, share=0.10, n_merchants=25, mu=8.0, sigma=1.0):
    """Legitimate drift: 10% of legit traffic moves to 25 new merchants (PAYMENT, baskets ~5x larger)."""
    out = df.copy()
    legit = np.flatnonzero((out[config.TARGET] == 0).to_numpy())
    pick = rng.choice(legit, int(share * len(legit)), replace=False)
    ids = np.array([f"M9{i:08d}" for i in rng.integers(0, 10**8, n_merchants)])  # 9 digits: cannot collide
    amount = rng.lognormal(mu, sigma, len(pick)).round(2)
    old = out["oldbalanceOrg"].to_numpy()[pick]
    noisy = rng.random(len(pick)) < 0.25  # synth's legit rows carry this destination-balance noise
    cols = out.columns
    out.iloc[pick, cols.get_loc("type")] = "PAYMENT"
    out.iloc[pick, cols.get_loc("amount")] = amount
    out.iloc[pick, cols.get_loc("newbalanceOrig")] = np.clip(old - amount, 0, None).round(2)
    out.iloc[pick, cols.get_loc("nameDest")] = rng.choice(ids, len(pick))
    out.iloc[pick, cols.get_loc("oldbalanceDest")] = 0.0
    out.iloc[pick, cols.get_loc("newbalanceDest")] = np.where(noisy, synth._balances(rng, len(pick)), 0.0)
    return out


def sc_next_month(df, rng):
    """Calendar only: the same traffic one month later (step + 744). Nothing about behaviour changes."""
    out = df.copy()
    out["step"] = out["step"] + STEPS_PER_MONTH
    return out


def sc_fraud_volume(df, rng, k=2):
    """Fraud shift: k times as many frauds of the same kind, into the same mule pool."""
    n_fraud = int((df[config.TARGET] == 1).sum())
    new = fraud_rows(rng, (k - 1) * n_fraud, mule_pool(df))
    new["rid"] = _new_rids(df, len(new), df)
    return pd.concat([df, new], ignore_index=True)


def sc_adapt(df, rng, attack="small_amounts", share=1.0):
    """Adversarial adaptation: frauds (each with probability `share`, scalar or per row) edited by `attack`."""
    is_f = (df[config.TARGET] == 1).to_numpy()
    p = np.broadcast_to(np.asarray(share, dtype=float), (len(df),))
    chosen = is_f & (rng.random(len(df)) < p)
    victims = df[chosen]
    attacked = ATTACKS[attack](victims, rng).drop(columns=["attack_group"], errors="ignore")
    if attack == "split_transaction":
        attacked["rid"] = _new_rids(df, len(attacked), df)
    attacked = attacked[df.columns].astype(df.dtypes.to_dict())  # iterrows in the split attack yields object columns
    return pd.concat([df[~chosen], attacked], ignore_index=True)


def sc_slow_drift(df, rng, attack="small_amounts", ramp_days=28):
    """Adversarial adaptation, slowly: the adapted share of frauds rises linearly from 0 on day 0 to 1 on day 28."""
    share = np.clip((df["step"].to_numpy() / 24.0) / ramp_days, 0.0, 1.0)
    return sc_adapt(df, rng, attack, share)


def sc_change_point(df, rng, attack="small_amounts", day=15):
    """Adversarial adaptation, suddenly: every fraud from day 15 on is adapted, none before."""
    return sc_adapt(df, rng, attack, (df["step"].to_numpy() >= 24 * day).astype(float))


def sc_adapt_with_decoys(df, rng, attack="small_amounts", decoy_share=0.75):
    """A monitor-aware adversary: every fraud adapted, plus sacrificial frauds of the old kind (0.75 per real fraud,
    the share of alerts small_amounts loses: recall about 0.95 -> 0.23) so that the alert and block counts a
    label-free monitor watches stay where they were. Decoys go to the same mule pool and are labelled fraud."""
    out = sc_adapt(df, rng, attack)
    n_fraud = int((df[config.TARGET] == 1).sum())
    decoys = fraud_rows(rng, int(round(decoy_share * n_fraud)), mule_pool(df))
    decoys["rid"] = _new_rids(out, len(decoys), out)
    return pd.concat([out, decoys], ignore_index=True)


# name -> (class, transform, how it is scored)
SCENARIOS = {
    "legit_scale_x2": ("legit", None, "world_x2"),
    "legit_inflation_20": ("legit", sc_inflation, "full"),
    "legit_daytime_profile": ("legit", sc_daytime, "full"),
    "legit_new_merchants": ("legit", sc_new_merchants, "full"),
    "calendar_next_month": ("calendar", sc_next_month, "full"),
    "fraud_volume_x2": ("fraud", lambda d, r: sc_fraud_volume(d, r, 2), "incremental"),
    "fraud_volume_x3": ("fraud", lambda d, r: sc_fraud_volume(d, r, 3), "incremental"),
    "fraud_volume_x5": ("fraud", lambda d, r: sc_fraud_volume(d, r, 5), "incremental"),
    "adv_small_amounts": ("adversarial", lambda d, r: sc_adapt(d, r, "small_amounts"), "incremental"),
    "adv_combined": ("adversarial", lambda d, r: sc_adapt(d, r, "combined"), "incremental"),
    "adv_split": ("adversarial", lambda d, r: sc_adapt(d, r, "split_transaction"), "incremental"),
    "adv_slow_drift": ("adversarial", sc_slow_drift, "incremental"),
    "adv_change_day15": ("adversarial", sc_change_point, "incremental"),
}
TRAILING_SCENARIOS = ("null", "adv_slow_drift", "adv_change_day15")
# added after the first scenario worlds had run: scored by `run_worlds.py --extra` into separate files
EXTRA_SCENARIOS = {
    "adv_small_amounts_decoys": ("adversarial", sc_adapt_with_decoys, "incremental"),
}


# ----------------------------------------------------------------------------------------------- scoring
def score_frame(ctx: Context, df: pd.DataFrame, X: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-row signals for raw rows that already carry history: the deployed decision path plus monitored inputs."""
    b = ctx.bundle
    X = matrix(b, df) if X is None else X
    p = b["model"].predict_proba(X)[:, 1]
    pc = b["calibrator"].predict(p)
    dec = decide(pc, b["cost_threshold"], b["review_band"])
    _, ood = flag(b, X)
    std = np.zeros(len(X))
    m = p >= ENS_MIN_P
    if m.any():
        Xe = X[m].reindex(columns=ctx.ens["columns"], fill_value=0)
        P = np.column_stack([mm.predict_proba(Xe)[:, 1] for mm in ctx.ens["members"]])
        std[m] = P.std(1)
    out = pd.DataFrame({
        "rid": df["rid"].to_numpy() if "rid" in df else np.arange(len(df)),
        "step": df["step"].to_numpy(), "y": df[config.TARGET].to_numpy() if config.TARGET in df else 0,
        "p": p, "pc": pc, "alert": p >= b["threshold"], "review": (dec == "review") | ood,
        "block": (dec == "fraud") & ~ood, "ood": ood, "std": std, "disagree": std >= STD_ELEVATED})
    for c in list(ctx.ref["features"]) + BINARY + TYPES:
        out[c] = X[c].to_numpy()
    return out


@dataclass
class Scored:
    S: pd.DataFrame  # per-row signals in time order
    X: np.ndarray  # model matrix, same order
    rid: np.ndarray


def score_world(ctx: Context, df: pd.DataFrame) -> Scored:
    X = matrix(ctx.bundle, df)
    return Scored(score_frame(ctx, df, X), X.to_numpy(), df["rid"].to_numpy())


def score_incremental(ctx: Context, df: pd.DataFrame, base: Scored) -> tuple[Scored, int]:
    """Score a modified world, re-scoring only rows that are new or whose model input changed."""
    X = matrix(ctx.bundle, df)
    A = X.to_numpy()
    rid = df["rid"].to_numpy()
    pos = pd.Index(base.rid).get_indexer(rid)
    reuse = pos >= 0
    reuse[reuse] = np.all(A[reuse] == base.X[pos[reuse]], axis=1)
    fresh = ~reuse
    S_new = score_frame(ctx, df[fresh], X[fresh]) if fresh.any() else None
    parts = [base.S.iloc[pos[reuse]].set_index(np.flatnonzero(reuse))]
    if S_new is not None:
        parts.append(S_new.set_index(np.flatnonzero(fresh)))
    S = pd.concat(parts).sort_index()
    S["step"] = df["step"].to_numpy()
    S["y"] = df[config.TARGET].to_numpy()
    S["rid"] = rid
    S = S.astype(base.S.dtypes.to_dict())
    return Scored(S.reset_index(drop=True), A, rid), int(fresh.sum())


# ----------------------------------------------------------------------------------------------- statistics
def ks_stat(w: np.ndarray, r_sorted: np.ndarray, r_cdf: np.ndarray) -> float:
    """Exact two-sample Kolmogorov-Smirnov statistic sup|F_w - F_r| (right-continuous ECDFs, ties handled)."""
    ws = np.sort(w)
    n, N = len(ws), len(r_sorted)
    d1 = np.abs(np.searchsorted(ws, ws, side="right") / n - np.searchsorted(r_sorted, ws, side="right") / N).max()
    d2 = np.abs(np.searchsorted(ws, r_sorted, side="right") / n - r_cdf).max()
    return float(max(d1, d2))


def psi_hist(ref_hist, values: np.ndarray, edges) -> float:
    hist = np.histogram(values, np.asarray(edges))[0] / max(len(values), 1)
    return monitor._psi_from_hist(ref_hist, hist)


def shipped_level(score_psi: float, alert_z: float, feat_psi: dict) -> int:
    """The verdict rule of monitor.check_features: 0 ok, 1 warn, 2 alert."""
    level = 0
    if score_psi > monitor.PSI_ALERT:
        level = 2
    elif score_psi > monitor.PSI_WARN:
        level = max(level, 1)
    if abs(alert_z) > monitor.Z_ALERT:
        level = 2
    for v in sorted(feat_psi.values(), reverse=True)[:5]:
        if v > monitor.PSI_ALERT:
            level = 2
        elif v > monitor.PSI_WARN:
            level = max(level, 1)
    return level


def window_stats(ctx: Context, W: pd.DataFrame) -> dict:
    ref, n = ctx.ref, len(W)
    p = W["p"].to_numpy()
    out = {"n": n, "frauds": int(W["y"].sum()), "caught": int((W["alert"] & (W["y"] == 1)).sum()),
           "mid_step": float(W["step"].median())}
    for c in COUNTS:
        out[f"k_{c}"] = int(W[c].sum())
    out["mean_score"] = float(p.mean())
    out["cal_mean"] = float(W["pc"].mean())
    out["std_mean"] = float(W["std"].mean())
    out["score_psi"] = monitor._psi_from_hist(ref["score_hist"], monitor.score_hist(p))
    p0 = ref["alert_rate"]
    se = sqrt(p0 * (1 - p0) / max(n, 1)) or 1e-9
    out["alert_z_shipped"] = (out["k_alert"] / n - p0) / se
    N, K = ref["n"], ctx.ref_counts["alert"]
    pool = (out["k_alert"] + K) / (n + N)
    se2 = sqrt(pool * (1 - pool) * (1 / n + 1 / N)) or 1e-9
    out["alert_z_two_sample"] = (out["k_alert"] / n - K / N) / se2
    out["score_ks"] = ks_stat(p, ctx.ref_sorted["p"], ctx.ref_cdf["p"])
    fpsi = {}
    for c, r in ref["features"].items():
        v = W[c].to_numpy(dtype=float)
        fpsi[c] = psi_hist(r["hist"], v, r["edges"])
        out[f"psi_{c}"] = fpsi[c]
        out[f"ks_{c}"] = ks_stat(v, ctx.ref_sorted[c], ctx.ref_cdf[c])
    out["feat_psi_max"] = max(fpsi.values())
    out["feat_ks_max"] = max(out[f"ks_{c}"] for c in ref["features"])
    obs = W[TYPES].to_numpy(dtype=float).sum(0)
    exp = np.array([ctx.ref_cat[c] for c in TYPES]) * n
    out["type_chi2"] = float(np.sum((obs - exp) ** 2 / np.maximum(exp, 1e-9)))
    b2 = 0.0
    for c in BINARY:
        q, k = ctx.ref_cat[c], float(W[c].sum())
        b2 += (k - n * q) ** 2 / max(n * q * (1 - q), 1e-9)
    out["binary_chi2"] = b2
    out["cat_chi2"] = out["type_chi2"] + b2
    out["shipped_level"] = shipped_level(out["score_psi"], out["alert_z_shipped"], fpsi)
    out["shipped_level_two_sample_z"] = shipped_level(out["score_psi"], out["alert_z_two_sample"], fpsi)
    return out


def window_starts(n_rows: int, size: int, count: int) -> np.ndarray:
    if n_rows < size:
        return np.array([], dtype=int)
    return np.unique(np.linspace(0, n_rows - size, count).round().astype(int))


def evenly_spaced(ctx: Context, S: pd.DataFrame, meta: dict) -> list[dict]:
    rows = []
    for size, count in WINDOWS.items():
        for i, a in enumerate(window_starts(len(S), size, count)):
            st = window_stats(ctx, S.iloc[a:a + size])
            rows.append({**meta, "kind": "even", "size": size, "widx": i, "start": int(a), **st})
    return rows


def trailing(ctx: Context, S: pd.DataFrame, meta: dict, first_day: int = 3) -> list[dict]:
    """Windows of the last `size` rows at the end of each day: what a daily monitoring job would check."""
    rows = []
    day_end = np.searchsorted(S["step"].to_numpy(), (np.arange(first_day, 32) + 1) * 24, side="left")
    for size in TRAILING_SIZES:
        for d, e in zip(range(first_day, 32), day_end, strict=True):
            if e < size:
                continue
            st = window_stats(ctx, S.iloc[e - size:e])
            rows.append({**meta, "kind": "trailing", "size": size, "widx": d, "start": int(e - size), **st})
    return rows


def daily(S: pd.DataFrame, meta: dict, step_offset: int = 0) -> pd.DataFrame:
    d = (S["step"].to_numpy() - step_offset) // 24
    g = S.assign(day=d, caught=S["alert"] & (S["y"] == 1)).groupby("day")
    out = g.agg(n=("y", "size"), frauds=("y", "sum"), caught=("caught", "sum"), alerts=("alert", "sum"),
                review=("review", "sum"), block=("block", "sum"), ood=("ood", "sum"),
                disagree=("disagree", "sum")).reset_index()
    for k, v in meta.items():
        out[k] = v
    return out


def check_ensemble_shortcut(ctx: Context, df: pd.DataFrame, X: pd.DataFrame) -> dict:
    """How many rows the ENS_MIN_P shortcut misclassifies as not 'elevated' (exact ensemble on every row)."""
    p = ctx.bundle["model"].predict_proba(X)[:, 1]
    Xe = X.reindex(columns=ctx.ens["columns"], fill_value=0)
    P = np.column_stack([m.predict_proba(Xe)[:, 1] for m in ctx.ens["members"]])
    exact = P.std(1) >= STD_ELEVATED
    shortcut = exact & (p >= ENS_MIN_P)
    return {"rows": len(p), "elevated_exact": int(exact.sum()), "elevated_shortcut": int(shortcut.sum()),
            "missed": int((exact & ~shortcut).sum()), "rows_scored_by_ensemble": int((p >= ENS_MIN_P).sum())}


class Clock:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self, msg: str):
        print(f"[{time.time() - self.t0:7.1f}s] {msg}", flush=True)
