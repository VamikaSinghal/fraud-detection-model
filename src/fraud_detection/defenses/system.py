"""Defended systems: models, per-row signals, the decision layer, and expected costs.

A system is a set of decision-time factors switched on (a *cell*):

    A adversarial training   R robust features      C calibration        S segment thresholds
    B abstention band        Q conformal sets       E ensemble disagreement   O OOD detection
    H human review

Every system turns a transaction into one of three actions: allow, defer, block.
- Block rule: with Q, conformal prediction sets (set {1} blocks, set {0} allows; ambiguous or empty sets defer, the
  most ambiguous first, up to Q's share of the budget, and beyond it the class with the larger p-value wins);
  otherwise a threshold on the score, the raw score tuned on validation for cost, or with C the isotonic-calibrated
  score at the Bayes threshold c_fp / (c_fn + c_fp). S replaces the single threshold by one per segment (tuned on
  validation where a segment has enough frauds) and makes Q's calibration per segment.
- Deferral sources: B (raw score just below the block rule), Q (ambiguous or empty sets), E (high disagreement among
  bootstrap members), O (isolation-forest score, with any feature outside its training range ranked first). All
  deferral sources together share one budget: each of k active sources gets budget / k of validation traffic.
- Resolution of deferred transactions: with H, human analysts (accurate, costly, slow); without H, an automated
  step-up challenge (cheap, weaker). Without any deferral source, H changes nothing.

The system is built the same way by the defender (on its training, validation and calibration data) and by the
attacker (on its own pool), which is what "the attacker knows the defense mechanisms" means here.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.isotonic import IsotonicRegression

from fraud_detection.evaluate import tune_threshold

FACTORS = ("A", "R", "C", "S", "B", "Q", "E", "O", "H")
DEFERRAL = ("B", "Q", "E", "O")
ALPHAS = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
MIN_SEGMENT_FRAUDS = 10  # validation frauds a segment needs for its own threshold
MIN_CONFORMAL = {1: 20, 0: 50}  # calibration rows per class a segment needs for its own conformal tables
NAN_FILL = -1.0  # isolation forests cannot take NaN; every NaN column here is non-negative when present
ALLOW, DEFER, BLOCK = 0, 1, 2


def code(cell) -> str:
    """'-' for the baseline, else the active factor letters in canonical order (for example 'BH')."""
    return "".join(f for f in FACTORS if f in cell) or "-"


def parse(c: str) -> frozenset:
    return frozenset() if c == "-" else frozenset(c)


# ------------------------------------------------------------------------------------------------ models
def hgb(model_cfg: dict, seed: int, max_iter: int | None = None) -> HistGradientBoostingClassifier:
    m = model_cfg
    return HistGradientBoostingClassifier(
        learning_rate=m.get("learning_rate", 0.1), max_leaf_nodes=m.get("max_leaf_nodes", 31),
        max_iter=max_iter or m.get("max_iter", 200), min_samples_leaf=m.get("min_samples_leaf", 20),
        l2_regularization=m.get("l2_regularization", 0.0), class_weight=m.get("class_weight", "balanced"),
        early_stopping=m.get("early_stopping", True) if max_iter is None else False, random_state=seed)


class OOD:
    """Isolation forest over the non-time, non-cumulative features, plus a training-range envelope."""

    def __init__(self, X: pd.DataFrame, cols: list[str], seed: int, n_estimators: int = 100):
        self.cols = list(cols)
        A = X[self.cols].to_numpy(float)
        with np.errstate(all="ignore"):
            self.lo, self.hi = np.nanmin(A, axis=0), np.nanmax(A, axis=0)
        self.forest = IsolationForest(n_estimators=n_estimators, max_samples=256, random_state=seed)
        self.forest.fit(np.nan_to_num(A, nan=NAN_FILL))

    def score(self, X: pd.DataFrame) -> np.ndarray:
        A = X[self.cols].to_numpy(float)
        with np.errstate(invalid="ignore"):
            outside = ((A < self.lo) | (A > self.hi)).any(axis=1)  # NaN compares False: never "outside"
        return -self.forest.score_samples(np.nan_to_num(A, nan=NAN_FILL)) + outside.astype(float)


@dataclass
class Models:
    cols: list[str]
    base: HistGradientBoostingClassifier
    members: list
    ood: OOD
    fit_seconds: dict = field(default_factory=dict)
    n_adversarial: int = 0


def fit_models(X_tr: pd.DataFrame, y_tr: np.ndarray, cols: list[str], cfg: dict, seed: int,
               ood: OOD, X_adv: pd.DataFrame | None = None) -> Models:
    """Base model and ensemble members on the (optionally adversarially augmented) training rows."""
    X, y = X_tr[cols], np.asarray(y_tr)
    if X_adv is not None and len(X_adv):
        X = pd.concat([X, X_adv[cols]], ignore_index=True)
        y = np.concatenate([y, np.ones(len(X_adv), dtype=y.dtype)])
    t = time.perf_counter()
    base = hgb(cfg["model"], seed).fit(X, y)
    secs = {"base": time.perf_counter() - t}
    rng = np.random.default_rng(seed + 17)
    members = []
    t = time.perf_counter()
    for m in range(cfg["ensemble"]["members"]):
        idx = rng.choice(len(X), size=int(len(X) * cfg["ensemble"]["subsample"]), replace=False)
        if y[idx].sum() < 2:
            continue
        members.append(hgb(cfg["model"], seed * 100 + m + 1, cfg["ensemble"]["max_iter"]).fit(X.iloc[idx], y[idx]))
    secs["members"] = time.perf_counter() - t
    return Models(cols=list(cols), base=base, members=members, ood=ood, fit_seconds=secs,
                  n_adversarial=0 if X_adv is None else len(X_adv))


def signals(models: Models, X: pd.DataFrame, seg: np.ndarray) -> dict:
    Xc = X[models.cols]
    p = models.base.predict_proba(Xc)[:, 1]
    std = (np.column_stack([m.predict_proba(Xc)[:, 1] for m in models.members]).std(axis=1)
           if len(models.members) > 1 else np.zeros(len(X)))
    return {"p": p, "std": std, "ood": models.ood.score(X), "seg": np.asarray(seg)}


def latency_ms_per_1000(models: Models, X: pd.DataFrame) -> dict:
    """Wall-clock milliseconds per 1,000 rows for each signal (single-threaded predict calls are not forced)."""
    Xc = X[models.cols]
    n = len(X)
    out = {}
    t = time.perf_counter()
    models.base.predict_proba(Xc)
    out["model"] = (time.perf_counter() - t) * 1000 * 1000 / n
    t = time.perf_counter()
    for m in models.members:
        m.predict_proba(Xc)
    out["ensemble"] = (time.perf_counter() - t) * 1000 * 1000 / n
    t = time.perf_counter()
    models.ood.score(X)
    out["ood"] = (time.perf_counter() - t) * 1000 * 1000 / n
    return out


# ------------------------------------------------------------------------------------------------ resolution, cost
@dataclass(frozen=True)
class Resolution:
    name: str
    stop: float  # probability a deferred fraud is stopped
    legit_pass: float  # probability a deferred legitimate transaction goes through
    unit_cost: float  # cost per deferred attempt (analyst time or challenge cost)
    friction: float  # cost per deferred legitimate transaction (customer inconvenience)


def resolution(cell, cfg: dict) -> Resolution:
    if "H" in cell:
        r = cfg["review"]
        return Resolution("human", r["fraud_catch"], r["legit_clear"], r["cost"], r["friction"])
    s = cfg["stepup"]
    return Resolution("stepup", s["fraud_stop"], s["legit_pass"], s["cost"], s["friction"])


def legit_cost(action: np.ndarray, res: Resolution, cfg: dict) -> np.ndarray:
    c_fp = cfg["cost"]["false_block"]
    deferred = res.unit_cost + res.friction + (1 - res.legit_pass) * c_fp
    return np.select([action == BLOCK, action == DEFER], [c_fp, deferred], 0.0)


def fraud_cost(stolen: np.ndarray, deferred: np.ndarray, res: Resolution, cfg: dict) -> np.ndarray:
    return cfg["cost"]["fraud"] * stolen + res.unit_cost * deferred


def clean_cost(y: np.ndarray, block: np.ndarray, defer: np.ndarray, res: Resolution, cfg: dict) -> float:
    """Expected cost of decisions on unattacked rows (validation): each fraud is one single-piece unit."""
    c_fn = cfg["cost"]["fraud"]
    action = np.where(block, BLOCK, np.where(defer, DEFER, ALLOW))
    fraud = np.asarray(y) == 1
    stolen = np.where(block, 0.0, np.where(defer, 1 - res.stop, 1.0))
    f = c_fn * stolen + res.unit_cost * defer
    return float(np.where(fraud, f, legit_cost(action, res, cfg)).sum())


# ------------------------------------------------------------------------------------------------ decision layer
def _cutoff(values: np.ndarray, share: float, n_total: int) -> float:
    """Smallest signal value that defers about share * n_total of the given (unblocked) rows."""
    k = int(np.floor(share * n_total))
    if k <= 0:
        return np.inf
    if k >= len(values):
        return -np.inf
    return float(np.partition(values, len(values) - k)[len(values) - k])


def _tables(p, y, mask) -> dict:
    return {1: np.sort(1.0 - p[mask & (y == 1)]), 0: np.sort(p[mask & (y == 0)])}


def _pvalues(tables: dict, sig: dict) -> dict:
    """Class-conditional (Mondrian) conformal p-values; per segment where that segment has its own tables."""
    p, seg = sig["p"], sig["seg"]
    out = {0: np.empty(len(p)), 1: np.empty(len(p))}
    own = np.isin(seg, [g for g in tables if g is not None])
    groups = [(None, ~own)] + [(g, seg == g) for g in tables if g is not None]
    for g, m in groups:
        if not m.any():
            continue
        for cls, a in ((1, 1.0 - p[m]), (0, p[m])):
            ref = tables[g][cls]
            ge = len(ref) - np.searchsorted(ref, a, side="left")
            out[cls][m] = (ge + 1.0) / (len(ref) + 1.0)
    return out


@dataclass
class Policy:
    cell: frozenset
    share: float
    t_global: float = np.nan
    t_seg: dict = field(default_factory=dict)
    iso: IsotonicRegression | None = None
    tables: dict | None = None
    alpha: float | None = None
    q_cut: float = np.inf  # ambiguity above which an ambiguous conformal set defers (capacity), else forced
    cut: dict = field(default_factory=dict)

    def summary(self) -> dict:
        return {"share": self.share, "t_global": None if np.isnan(self.t_global) else self.t_global,
                "t_seg": {str(k): v for k, v in self.t_seg.items()}, "alpha": self.alpha,
                "q_cut": None if not np.isfinite(self.q_cut) else self.q_cut,
                "cut": {k: (None if not np.isfinite(v) else v) for k, v in self.cut.items()}}

    def _threshold_block(self, sig: dict) -> np.ndarray:
        s = self.iso.predict(sig["p"]) if self.iso is not None else sig["p"]
        t = np.full(len(s), self.t_global)
        for g, tg in self.t_seg.items():
            t[sig["seg"] == g] = tg
        return s >= t

    def _conformal(self, sig: dict, alpha: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Block mask of singleton {1} sets, ambiguous-or-empty mask, ambiguity score, and the forced decision
        (fraud if its p-value is the larger) used for ambiguous sets beyond capacity."""
        pv = _pvalues(self.tables, sig)
        has1, has0 = pv[1] > alpha, pv[0] > alpha
        block = has1 & ~has0
        amb = ~(block | (has0 & ~has1))
        return block, amb, -np.abs(pv[1] - pv[0]), pv[1] > pv[0]

    def _conformal_decide(self, sig: dict, alpha: float, q_cut: float) -> tuple[np.ndarray, np.ndarray]:
        block, amb, score, forced = self._conformal(sig, alpha)
        defer = amb & (score >= q_cut)
        return block | (amb & ~defer & forced), defer

    def decide(self, sig: dict) -> tuple[np.ndarray, np.ndarray]:
        if self.tables is not None:
            block, defer = self._conformal_decide(sig, self.alpha, self.q_cut)
        else:
            block, defer = self._threshold_block(sig), np.zeros(len(sig["p"]), bool)
        for f, name in (("B", "p"), ("E", "std"), ("O", "ood")):
            if f in self.cut:
                defer |= sig[name] >= self.cut[f]
        return block, defer & ~block

    def actions(self, sig: dict) -> np.ndarray:
        block, defer = self.decide(sig)
        return np.where(block, BLOCK, np.where(defer, DEFER, ALLOW)).astype(np.int8)


def fit_policy(cell, val: dict, cal: dict, cfg: dict) -> Policy:
    """Fit every decision parameter of a cell on validation (thresholds, alpha, deferral cut-offs) and calibration
    (isotonic map, conformal tables) data of one system."""
    cell = frozenset(cell)
    sources = [f for f in DEFERRAL if f in cell]
    pol = Policy(cell=cell, share=cfg["budget"] / len(sources) if sources else 0.0)
    c_fn, c_fp = cfg["cost"]["fraud"], cfg["cost"]["false_block"]
    yv = np.asarray(val["y"])
    if "Q" in cell:
        yc = np.asarray(cal["y"])
        pol.tables = {None: _tables(cal["p"], yc, np.ones(len(yc), bool))}
        if "S" in cell:
            for g in np.unique(cal["seg"]):
                m = cal["seg"] == g
                if (yc[m] == 1).sum() >= MIN_CONFORMAL[1] and (yc[m] == 0).sum() >= MIN_CONFORMAL[0]:
                    pol.tables[g] = _tables(cal["p"], yc, m)
        res = resolution(cell, cfg)
        best = None
        for a in ALPHAS:
            _, amb, score, _ = pol._conformal(val, a)
            q_cut = _cutoff(score[amb], pol.share, len(yv))
            block, defer = pol._conformal_decide(val, a, q_cut)
            cost = clean_cost(yv, block, defer, res, cfg)
            if best is None or cost < best[0]:
                best = (cost, a, q_cut)
        pol.alpha, pol.q_cut = best[1], best[2]
    else:
        if "C" in cell:
            pol.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(cal["p"], cal["y"])
            pol.t_global = c_fp / (c_fn + c_fp)
        else:
            pol.t_global = tune_threshold(yv, val["p"], c_fn, c_fp)[0]
        if "S" in cell:
            score = pol.iso.predict(val["p"]) if pol.iso is not None else val["p"]
            for g in np.unique(val["seg"]):
                m = val["seg"] == g
                if (yv[m] == 1).sum() >= MIN_SEGMENT_FRAUDS and (yv[m] == 0).sum() > 0:
                    pol.t_seg[g] = tune_threshold(yv[m], score[m], c_fn, c_fp)[0]
    block = pol.decide(val)[0]  # no deferral cut-offs yet: the block rule alone
    for f, name in (("B", "p"), ("E", "std"), ("O", "ood")):
        if f in cell:
            pol.cut[f] = _cutoff(val[name][~block], pol.share, len(block))
    return pol


# ------------------------------------------------------------------------------------------------ segments
def segmenter(key: str, train_rows: pd.DataFrame):
    """Segment id per row: payment type (PaySim), payment type (BAF), amount quintile (card datasets)."""
    if key in ("synthetic_paysim", "paysim"):
        return lambda rows: rows["raw__type"].map({"TRANSFER": 0, "CASH_OUT": 1}).fillna(2).astype(int).to_numpy()
    if key == "baf_base":
        cats = {c: i for i, c in enumerate(sorted(train_rows["raw__payment_type"].dropna().unique()))}
        return lambda rows: rows["raw__payment_type"].map(cats).fillna(len(cats)).astype(int).to_numpy()
    edges = np.quantile(train_rows["amount"].to_numpy(float), [0.2, 0.4, 0.6, 0.8])
    return lambda rows: np.searchsorted(edges, rows["amount"].to_numpy(float), side="right")
