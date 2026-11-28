"""Defended systems: models, per-row signals, the decision layer, and expected costs.

A system is a set of decision-time factors switched on (a *cell*):

    A adversarial training   R robust features      C calibration        S segment thresholds
    B abstention band        Q conformal sets       E ensemble disagreement   O OOD detection
    H human review

plus two controls that are not defenses: `c` (the baseline with its threshold tuned on the calibration partition,
which separates calibration's effect from the calibration partition simply being more recent) and `a` (adversarial
training whose red team lacks one attack lever, to test whether it generalises beyond what it was trained on).

Every system turns a transaction into one of three actions: allow, defer, block.
- Block rule: per-segment thresholds on the raw score. Without C, tuned on validation for cost; with C, the raw score
  at which the isotonic-calibrated score reaches the Bayes threshold c_fp / (c_fn + c_fp). S gives each segment with
  enough validation frauds its own threshold. With Q, class-conditional conformal sets with one significance level
  per class (chosen together on validation for cost) override the rule: set {1} blocks, set {0} allows, and an
  ambiguous or empty set falls to the rule unless Q defers it. (One level for both classes cannot work under 1:100+
  imbalance: it excludes about that share of legitimate traffic from the "legitimate" set, so even 1% blocks thirty
  times more customers than a cost-tuned threshold; measured in development.)
- Deferral sources share one budget, filled completely whenever any source is on, split between the sources by a
  greedy allocation in sixths tuned on validation for cost: B, the band of raw scores around the block rule (the
  allocation also chooses how much of the band moves would-be blocks into review instead of would-be allows); Q, the
  most suspicious ambiguous conformal sets; E, the highest disagreement among bootstrap members; O, the most anomalous
  isolation-forest scores (any feature outside its training range ranks first). E and O only defer what the system
  would allow: they exist to catch what the model misses.
- Capacity is enforced on the traffic actually decided: each source defers its share of a reference traffic set (the
  clean test window for the defender, the attacker's own validation data for its surrogate), so a shift that floods
  a signal cannot push review past capacity.
- Resolution of deferred transactions: with H, human analysts (accurate, costly, slow); without H, an automated
  step-up challenge (cheap, weaker). Without any deferral source, H changes nothing.

The attacker's surrogate is the same system on the attacker's data, with the defender's operating points: the same
block rate per segment on its own validation scores, the same conformal levels, the same deferral shares. That is
what "the attacker knows the thresholds and the defense mechanisms" means here; the attacker does not re-tune
anything on its own (few) labelled frauds.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.isotonic import IsotonicRegression

from fraud_detection.evaluate import tune_threshold

FACTORS = ("A", "R", "C", "S", "B", "Q", "E", "O", "H")
CONTROLS = ("c", "a")  # recency control, and adversarial training with a lever withheld from its red team
DEFERRAL = ("B", "Q", "E", "O")
UNITS = 6  # the deferral budget is allocated in sixths
RHOS = (0.0, 0.5, 1.0)  # share of the abstention band taken from would-be blocks rather than would-be allows
ALPHAS0 = (0.0001, 0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02)  # legitimate: share left outside "legitimate"
ALPHAS1 = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)  # fraud class: share of frauds left outside the "fraud" set
MIN_SEGMENT_FRAUDS = 10  # validation frauds a segment needs for its own threshold
MIN_CONFORMAL = {1: 20, 0: 50}  # calibration rows per class a segment needs for its own conformal tables
NAN_FILL = -1.0  # isolation forests cannot take NaN; every NaN column here is non-negative when present
ALLOW, DEFER, BLOCK = 0, 1, 2


def code(cell) -> str:
    """'-' for the baseline, else the active letters in canonical order (for example 'BH')."""
    return "".join(f for f in FACTORS + CONTROLS if f in cell) or "-"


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
    """Smallest value among the share * n_total largest of `values` (defer values at or above it)."""
    k = int(np.floor(share * n_total))
    if k <= 0:
        return np.inf
    if k >= len(values):
        return -np.inf
    return float(np.partition(values, len(values) - k)[len(values) - k])


def _cutoff_low(values: np.ndarray, share: float, n_total: int) -> float:
    """Largest value among the share * n_total smallest of `values` (defer values at or below it)."""
    k = int(np.floor(share * n_total))
    if k <= 0:
        return -np.inf
    if k >= len(values):
        return np.inf
    return float(np.partition(values, k - 1)[k - 1])


def _tables(p, y, mask) -> dict:
    return {1: np.sort(1.0 - p[mask & (y == 1)]), 0: np.sort(p[mask & (y == 0)])}


def _conformal_tables(cal: dict, by_segment: bool) -> dict:
    yc = np.asarray(cal["y"])
    tables = {None: _tables(cal["p"], yc, np.ones(len(yc), bool))}
    if by_segment:
        for g in np.unique(cal["seg"]):
            m = cal["seg"] == g
            if (yc[m] == 1).sum() >= MIN_CONFORMAL[1] and (yc[m] == 0).sum() >= MIN_CONFORMAL[0]:
                tables[g] = _tables(cal["p"], yc, m)
    return tables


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
    thr: dict = field(default_factory=dict)  # segment (None: every segment without its own) -> raw-score threshold
    tables: dict | None = None
    alpha: tuple | None = None  # conformal levels (legitimate, fraud)
    shares: dict = field(default_factory=dict)  # deferral source -> share of reference traffic it defers
    rho: float = 0.0  # share of the abstention band taken from would-be blocks
    rates: dict = field(default_factory=dict)  # validation block rate of the threshold rule per threshold key

    def summary(self) -> dict:
        fin = lambda v: None if not np.isfinite(v) else float(v)  # noqa: E731
        return {"thr": {str(k): fin(v) for k, v in self.thr.items()},
                "alpha": None if self.alpha is None else list(self.alpha), "shares": dict(self.shares),
                "rho": self.rho, "rates": {str(k): float(v) for k, v in self.rates.items()}}

    def _rule(self, sig: dict) -> np.ndarray:
        t = np.full(len(sig["p"]), self.thr.get(None, np.inf))
        for g, tg in self.thr.items():
            if g is not None:
                t[sig["seg"] == g] = tg
        return sig["p"] >= t

    def _pre(self, sig: dict, pv: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """The decision before deferral (block mask) and the mask of ambiguous-or-empty conformal sets."""
        rule = self._rule(sig)
        if self.tables is None:
            return rule, np.zeros(len(rule), bool)
        pv = _pvalues(self.tables, sig) if pv is None else pv
        has0, has1 = pv[0] > self.alpha[0], pv[1] > self.alpha[1]
        single1, single0 = has1 & ~has0, has0 & ~has1
        amb = ~(single1 | single0)
        return single1 | (amb & rule), amb

    def cutoffs(self, ref: dict, pv: dict | None = None) -> dict:
        """Per-source deferral cut-offs so that each source defers its share of the reference traffic."""
        block, amb = self._pre(ref, pv)
        p, n, sh = ref["p"], len(ref["p"]), self.shares
        cut = {}
        if sh.get("Q", 0) > 0:
            cut["Q"] = _cutoff(p[amb], sh["Q"], n)
        if sh.get("B", 0) > 0:
            cut["B_lo"] = _cutoff(p[~block], (1 - self.rho) * sh["B"], n)
            cut["B_hi"] = _cutoff_low(p[block], self.rho * sh["B"], n)
        if sh.get("E", 0) > 0:
            cut["E"] = _cutoff(ref["std"][~block], sh["E"], n)
        if sh.get("O", 0) > 0:
            cut["O"] = _cutoff(ref["ood"][~block], sh["O"], n)
        return cut

    def decide(self, sig: dict, ref: dict | None = None, cut: dict | None = None,
               pv: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(block, defer) masks. Cut-offs come from `cut`, else from `ref` traffic, else from `sig` itself."""
        if cut is None:
            cut = self.cutoffs(sig, pv) if ref is None else self.cutoffs(ref)
        block, amb = self._pre(sig, pv)
        p = sig["p"]
        defer = np.zeros(len(p), bool)
        if "Q" in cut:
            defer |= amb & (p >= cut["Q"])
        if "B_lo" in cut:
            defer |= ~block & (p >= cut["B_lo"])
        if "B_hi" in cut:
            defer |= block & (p <= cut["B_hi"])
        if "E" in cut:
            defer |= ~block & (sig["std"] >= cut["E"])
        if "O" in cut:
            defer |= ~block & (sig["ood"] >= cut["O"])
        return block & ~defer, defer

    def actions(self, sig: dict, ref: dict | None = None, cut: dict | None = None) -> np.ndarray:
        block, defer = self.decide(sig, ref, cut)
        return np.where(block, BLOCK, np.where(defer, DEFER, ALLOW)).astype(np.int8)


def _raw_threshold(iso: IsotonicRegression, t_cal: float, p_ref: np.ndarray) -> float:
    """Smallest reference raw score whose calibrated value reaches t_cal (isotonic maps are monotone)."""
    xs = np.unique(p_ref)
    ok = np.flatnonzero(iso.predict(xs) >= t_cal)
    return float(xs[ok[0]]) if len(ok) else np.inf


def _rate_threshold(p: np.ndarray, rate: float) -> float:
    """Raw-score threshold that blocks `rate` of the given scores: the attacker matching an operating point."""
    if len(p) == 0 or rate <= 0:
        return np.inf
    if rate >= 1:
        return -np.inf
    return float(np.quantile(p, 1 - rate))


def _rates(pol: Policy, val: dict) -> dict:
    rule, seg = pol._rule(val), val["seg"]
    own = [g for g in pol.thr if g is not None]
    out = {None: float(rule[~np.isin(seg, own)].mean()) if (~np.isin(seg, own)).any() else 0.0}
    for g in own:
        out[g] = float(rule[seg == g].mean()) if (seg == g).any() else 0.0
    return out


def _allocate(pol: Policy, val: dict, yv, sources, res: Resolution, cfg: dict, pv) -> tuple[dict, float]:
    """Fill the deferral budget in sixths, each sixth to the source (and band position) that lowers validation cost
    most, or raises it least: the budget is used whenever a source is on, and the split is learned."""
    shares, rho = dict.fromkeys(sources, 0.0), 0.0
    if not sources:
        return shares, rho
    unit = cfg["budget"] / UNITS

    def cost(sh, r):
        pol.shares, pol.rho = sh, r
        b, d = pol.decide(val, pv=pv)
        return clean_cost(yv, b, d, res, cfg)

    for _ in range(UNITS):
        trials = [(cost({**shares, s: shares[s] + unit}, r), i, s, r)
                  for i, s in enumerate(sources) for r in (RHOS if s == "B" else (rho,))]
        _, _, s, r = min(trials)
        shares = {**shares, s: shares[s] + unit}
        rho = r if s == "B" else rho
    return shares, rho


def _choose_alpha(pol: Policy, val: dict, yv, res: Resolution, cfg: dict, pv) -> tuple:
    best = None
    for a in ((a0, a1) for a0 in ALPHAS0 for a1 in ALPHAS1):
        pol.alpha = a
        b, d = pol.decide(val, pv=pv)
        c = clean_cost(yv, b, d, res, cfg)
        if best is None or c < best[0]:
            best = (c, a)
    return best[1]


def fit_policy(cell, val: dict, cal: dict, cfg: dict, template: Policy | None = None) -> Policy:
    """The decision layer of a cell for one system. Without a template (the defender), every parameter is tuned on
    validation (thresholds, conformal levels, deferral split) or calibration data (isotonic map, conformal tables).
    With a template (the attacker emulating the defender), thresholds reproduce the template's block rate per
    segment on this system's validation scores, and levels, shares and band position are copied."""
    cell = frozenset(cell)
    pol = Policy(cell=cell)
    if template is not None:
        seg, p = val["seg"], val["p"]
        own = [g for g in template.thr if g is not None]
        for g in own:
            pol.thr[g] = _rate_threshold(p[seg == g], template.rates.get(g, 0.0))
        pol.thr[None] = _rate_threshold(p[~np.isin(seg, own)], template.rates.get(None, 0.0))
        if template.tables is not None:
            pol.tables, pol.alpha = _conformal_tables(cal, "S" in cell), template.alpha
        pol.shares, pol.rho, pol.rates = dict(template.shares), template.rho, dict(template.rates)
        return pol
    c_fn, c_fp = cfg["cost"]["fraud"], cfg["cost"]["false_block"]
    yv = np.asarray(val["y"])
    tune = cal if "c" in cell else val  # the recency control tunes its threshold on the more recent partition
    iso = None
    if "C" in cell:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(cal["p"], cal["y"])
        pol.thr[None] = _raw_threshold(iso, c_fp / (c_fn + c_fp), val["p"])
    else:
        pol.thr[None] = tune_threshold(np.asarray(tune["y"]), tune["p"], c_fn, c_fp)[0]
    if "S" in cell:
        for g in np.unique(val["seg"]):
            m = val["seg"] == g
            if (yv[m] == 1).sum() >= MIN_SEGMENT_FRAUDS and (yv[m] == 0).sum() > 0:
                if iso is not None:
                    pol.thr[g] = _raw_threshold(iso, tune_threshold(yv[m], iso.predict(val["p"][m]), c_fn, c_fp)[0],
                                                val["p"][m])
                else:
                    pol.thr[g] = tune_threshold(yv[m], val["p"][m], c_fn, c_fp)[0]
    pol.rates = _rates(pol, val)
    sources = [f for f in DEFERRAL if f in cell]
    res = resolution(cell, cfg)
    pv = None
    if "Q" in cell:
        pol.tables = _conformal_tables(cal, "S" in cell)
        pv = _pvalues(pol.tables, val)
        pol.shares = {s: cfg["budget"] / len(sources) for s in sources}  # provisional split for the level choice
        pol.alpha = _choose_alpha(pol, val, yv, res, cfg, pv)
    pol.shares, pol.rho = _allocate(pol, val, yv, sources, res, cfg, pv)
    if "Q" in cell:
        pol.alpha = _choose_alpha(pol, val, yv, res, cfg, pv)  # once more, for the final split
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
