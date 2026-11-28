"""Recompute native features for arbitrary, possibly edited, transactions.

The benchmark builds features for a whole frame at once. An attack edits single transactions (a different amount, a
later time, a fresh destination, a split into pieces), and their history features must then be recomputed against
the real timeline: everything that happened strictly before the edited transaction, excluding the transaction's own
original version. `HistoryIndex` answers those queries; each featurizer reproduces `benchmark.features.native`
exactly for unedited rows (tested), so the model sees the same representation in training and under attack.

Split attacks: every piece excludes the attack's original transaction from history, and each later piece sees the
earlier pieces of the same attack (they share sender and destination), so velocity features register the split.

`transform_full` adds the robust-feature extras (`extras`) next to the native columns: aggregates that make splitting
and fresh mule accounts visible. The robust-features defense uses them; the native model does not.
"""

import numpy as np
import pandas as pd

from fraud_detection.benchmark import features as bfeat
from fraud_detection.benchmark.registry import DatasetSpec

DAY = 86400


class HistoryIndex:
    """Sums of per-row weights over earlier rows of the same entity, queryable for new (entity, time) pairs."""

    def __init__(self, entity: pd.Series, t: np.ndarray, weights: dict[str, np.ndarray], horizon: int):
        self.codes_of = {v: i for i, v in enumerate(pd.unique(entity.astype(str)))}
        codes = entity.astype(str).map(self.codes_of).to_numpy().astype(np.int64)
        self.t = np.floor(np.asarray(t, float)).astype(np.int64)
        self.big = int(max(self.t.max(), 0)) + int(horizon) + 2
        key = codes * self.big + self.t
        order = np.argsort(key, kind="stable")
        self.skey = key[order]
        self.codes = codes
        self.w = {k: np.asarray(v, float) for k, v in weights.items()}
        self.cum = {k: np.concatenate([[0.0], np.cumsum(v[order])]) for k, v in self.w.items()}

    def query(self, entity, t, window: int | None, delay: int = 0, exclude: np.ndarray | None = None) -> dict:
        """For each query row: weight sums over base rows of the same entity with time in [t - delay - window,
        t - delay) (all earlier rows if window is None). `exclude` holds base positions (or -1) of rows that are
        the query's own original version and must not count."""
        ent = pd.Series(entity).astype(str).map(self.codes_of)
        known = ent.notna().to_numpy()
        code = ent.fillna(-1).to_numpy().astype(np.int64)
        tq = np.floor(np.asarray(t, float)).astype(np.int64)
        hi_t = np.maximum(tq - delay, 0)
        lo_t = np.zeros_like(hi_t) if window is None else np.maximum(tq - delay - window, 0)
        out = {k: np.zeros(len(tq)) for k in self.w}
        if known.any():
            base = code[known] * self.big
            hi = np.searchsorted(self.skey, base + hi_t[known], side="left")
            lo = np.searchsorted(self.skey, base + lo_t[known], side="left")
            for k, c in self.cum.items():
                out[k][known] = c[hi] - c[lo]
        if exclude is not None:
            ex = np.asarray(exclude)
            m = (ex >= 0) & known
            if m.any():
                pos = ex[m]
                inside = (self.codes[pos] == code[m]) & (self.t[pos] >= lo_t[m]) & (self.t[pos] < hi_t[m])
                for k in self.w:
                    vals = out[k][m]
                    vals[inside] -= self.w[k][pos[inside]]
                    out[k][m] = vals
        return out


class Featurizer:
    """Base class: `columns` (the native schema), `transform(rows)`, and the columns an OOD envelope must not bound."""

    time_like: tuple[str, ...] = ()

    def __init__(self, spec: DatasetSpec, base: pd.DataFrame):
        self.spec = spec
        self.base = base
        self.pos_of = pd.Series(np.arange(len(base)), index=base["row_id"].to_numpy())
        X, schema = bfeat.native(base, spec)
        self.columns = list(schema.columns)
        self.schema = schema
        self.base_X = X

    extras: tuple[str, ...] = ()

    def _positions(self, rows: pd.DataFrame) -> np.ndarray:
        """Base position of each row's original transaction (the attack's original for every piece), or -1."""
        key = rows["attack_id"] if "attack_id" in rows.columns else rows["row_id"]
        return self.pos_of.reindex(key.to_numpy()).fillna(-1).to_numpy().astype(np.int64)

    def transform(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Native columns only, exactly as `benchmark.features.native` builds them for unedited rows."""
        return self.transform_full(rows)[self.columns]

    def transform_full(self, rows: pd.DataFrame) -> pd.DataFrame:
        raise NotImplementedError


def earlier_pieces(rows: pd.DataFrame, t: np.ndarray, amount: np.ndarray, window: float | None,
                   delay: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Count and amount of earlier pieces of the same attack unit with time in [t - delay - window, t - delay).

    Rows without `unit`/`piece` columns (ordinary transactions) get zeros."""
    n = len(rows)
    cnt, tot = np.zeros(n), np.zeros(n)
    if n == 0 or "unit" not in rows.columns or int(rows["piece"].max()) == 0:
        return cnt, tot
    unit, piece = rows["unit"].to_numpy(), rows["piece"].to_numpy()
    order = np.lexsort((piece, unit))
    u, p, tt, aa = unit[order], piece[order], np.asarray(t, float)[order], np.asarray(amount, float)[order]
    hi = tt - delay
    lo = np.full(n, -np.inf) if window is None else hi - window
    c, s = np.zeros(n), np.zeros(n)
    for d in range(1, int(p.max()) + 1):
        ok = np.zeros(n, bool)
        ok[d:] = (u[d:] == u[:-d]) & (p[d:] >= d)
        prev_t = np.full(n, np.nan)
        prev_t[d:] = tt[:-d]
        prev_a = np.zeros(n)
        prev_a[d:] = aa[:-d]
        inside = ok & (prev_t >= lo) & (prev_t < hi)
        c += inside
        s += np.where(inside, prev_a, 0.0)
    cnt[order], tot[order] = c, s
    return cnt, tot


class RowwiseFeaturizer(Featurizer):
    """Datasets whose features depend only on the row itself (ULB, BAF)."""

    def transform_full(self, rows):
        return bfeat._native_raw(rows.reset_index(drop=True)).reindex(columns=self.columns, fill_value=0.0)


class PaySimFeaturizer(Featurizer):
    time_like = ("hourOfDay",)
    cumulative = ("dest_prior_txns", "dest_prior_amount", "orig_prior_txns", "orig_prior_amount")
    extras = ("orig_amount_24h", "dest_amount_24h", "amount_vs_dest_mean")

    def __init__(self, spec, base):
        super().__init__(spec, base)
        step = np.round(base["event_time"].to_numpy() / 3600).astype(np.int64)
        amt = base["amount"].to_numpy()
        self.idx = {side: HistoryIndex(base[col], step, {"n": np.ones(len(base)), "amount": amt}, horizon=24 * 40)
                    for side, col in (("dest", "dst_id"), ("orig", "src_id"))}

    def transform_full(self, rows):
        from fraud_detection.features import engineer, to_matrix

        rows = rows.reset_index(drop=True)
        step = np.round(rows["event_time"].to_numpy() / 3600).astype(np.int64)
        amount = rows["amount"].to_numpy(dtype=float)
        ex = self._positions(rows)
        raw = pd.DataFrame({"step": step, "type": rows["raw__type"], "amount": rows["amount"],
                            "nameOrig": rows["src_id"], "oldbalanceOrg": rows["raw__oldbalanceOrg"],
                            "newbalanceOrig": rows["raw__newbalanceOrig"], "nameDest": rows["dst_id"],
                            "oldbalanceDest": rows["raw__oldbalanceDest"],
                            "newbalanceDest": rows["raw__newbalanceDest"]})
        c_all, a_all = earlier_pieces(rows, step, amount, None)
        c_24, a_24 = earlier_pieces(rows, step, amount, 24)
        amount_24h = {}
        for side, col in (("dest", "dst_id"), ("orig", "src_id")):
            allp = self.idx[side].query(rows[col], step, None, exclude=ex)
            win = self.idx[side].query(rows[col], step, 24, exclude=ex)
            raw[f"{side}_prior_txns"] = (allp["n"] + c_all).astype(np.int64)
            raw[f"{side}_prior_amount"] = allp["amount"] + a_all
            raw[f"{side}_prior_txns_24h"] = (win["n"] + c_24).astype(np.int64)
            amount_24h[side] = win["amount"] + a_24
        X, _ = to_matrix(engineer(raw))  # engineer() keeps precomputed history columns
        for t in ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"):
            X[f"type_{t}"] = X.get(f"type_{t}", 0)
        X = X.reindex(columns=self.columns, fill_value=0).astype(float)
        X["orig_amount_24h"] = amount_24h["orig"]
        X["dest_amount_24h"] = amount_24h["dest"]
        n_dest = X["dest_prior_txns"].to_numpy()
        X["amount_vs_dest_mean"] = np.where(n_dest > 0, amount / np.maximum(X["dest_prior_amount"].to_numpy()
                                                                            / np.maximum(n_dest, 1), 1e-9), np.nan)
        return X


class HandbookFeaturizer(Featurizer):
    time_like = ("is_night", "is_weekend")
    cumulative = ()
    extras = ("customer_amount_1d", "customer_txns_1h", "amount_vs_customer_mean_30d")
    DELAY = 7 * DAY

    def __init__(self, spec, base):
        super().__init__(spec, base)
        t = base["event_time"].to_numpy()
        amt = base["amount"].to_numpy()
        self.cust = HistoryIndex(base["src_id"], t, {"n": np.ones(len(base)), "amount": amt}, horizon=40 * DAY)
        self.term = HistoryIndex(base["dst_id"], t, {"n": np.ones(len(base)),
                                                     "fraud": base["label"].to_numpy().astype(float)},
                                 horizon=40 * DAY)

    def transform_full(self, rows):
        rows = rows.reset_index(drop=True)
        t = rows["event_time"].to_numpy()
        amount = rows["amount"].to_numpy(dtype=float)
        ex = self._positions(rows)
        secs = t % DAY
        weekday = ((t // DAY) + 6) % 7
        X = pd.DataFrame({"amount": amount, "is_weekend": (weekday >= 5).astype(float),
                          "is_night": (secs <= 6 * 3600).astype(float)})
        sums = {}
        for d in (1, 7, 30):
            c = self.cust.query(rows["src_id"], t, d * DAY, exclude=ex)
            pc, pa = earlier_pieces(rows, t, amount, d * DAY)
            n, s = c["n"] + pc, c["amount"] + pa
            sums[d] = s
            X[f"customer_txns_{d}d"] = n
            X[f"customer_mean_amount_{d}d"] = np.where(n > 0, s / np.maximum(n, 1), np.nan)
            tm = self.term.query(rows["dst_id"], t, d * DAY, delay=self.DELAY, exclude=ex)
            # earlier pieces are frauds, but at most hours old: inside the 7-day label delay, so never counted
            X[f"terminal_txns_{d}d"] = tm["n"]
            X[f"terminal_risk_{d}d"] = np.where(tm["n"] > 0, tm["fraud"] / np.maximum(tm["n"], 1), 0.0)
        X = X.reindex(columns=self.columns).astype(float)
        hour = self.cust.query(rows["src_id"], t, 3600, exclude=ex)
        X["customer_amount_1d"] = sums[1]
        X["customer_txns_1h"] = hour["n"] + earlier_pieces(rows, t, amount, 3600)[0]
        m30 = X["customer_mean_amount_30d"].to_numpy()
        X["amount_vs_customer_mean_30d"] = np.where(np.isfinite(m30) & (m30 > 0), amount / np.where(m30 > 0, m30, 1),
                                                    np.nan)
        return X


FEATURIZERS = {"synthetic_paysim": PaySimFeaturizer, "paysim": PaySimFeaturizer, "handbook_sim": HandbookFeaturizer,
               "ulb_creditcard": RowwiseFeaturizer, "baf_base": RowwiseFeaturizer}


def make(spec: DatasetSpec, base: pd.DataFrame) -> Featurizer:
    f = FEATURIZERS[spec.key](spec, base)
    if not hasattr(f, "cumulative"):
        f.cumulative = ()
    return f
