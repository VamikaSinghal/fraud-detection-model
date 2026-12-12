"""Operational simulator: the decision rule as a system with a review queue, analysts and delayed, selective labels.

`policy.py` and `calibration.py` price a review as free, perfect and unlimited, and price every missed fraud at the
same 10 false alarms whatever its amount. This module asks what the deployed rule does when those assumptions are
replaced by an operation:

- A day is a batch. Each transaction is scored, and the policy allows it, blocks it or sends it to review.
- The review queue has a capacity of C cases a day. Cases are taken in the policy's priority order (arrival order
  for the deployed rule, which defines none). A case not reviewed within `max_wait` days is resolved by the overflow
  rule: release it, decline it, or fall back to the model's own decision (`fallback`).
- An analyst blocks a reviewed fraud with probability `tpr` and releases a reviewed legitimate case with
  probability `tnr` (the project's flat model), or errs less on cases the model is sure about (`difficulty`).
- Costs: an executed fraud loses its amount (optionally capped; `COUNT` instead charges a flat 10), a declined
  legitimate customer costs a fixed amount plus a share of the transaction, a review costs analyst time, and a
  reviewed legitimate customer suffers friction (plus a cost per day held).
- Labels arrive the way they do in a bank: an analyst's verdict on review day; a chargeback `delay` days after an
  executed fraud, for the `report_rate` share of victims who report; a complaint from some declined legitimate
  customers; "no news" turns into a legitimate label only after `maturity` days, and a decline nobody disputes is
  recorded as fraud. The regimes `flagged_only` and `implicit_negative` reproduce `feedback.py`'s assumptions
  (instant, perfect labels on flagged rows; nothing, or a zero, for the rest).
- In the dynamic mode (`run_dynamic`) the stream is a sequence of 31-day synthetic months from `synth.generate`
  with new seeds; the model is retrained every `retrain_every` days on the labels known that day, a new fraud
  archetype can appear mid-stream, the fraud rate can change, and fraudsters can shift towards the archetypes that
  got through.

Everything is computed per transaction, so each transaction ends in exactly one terminal state, the queue never
reviews more than its capacity on a day, and no label is visible before the day it arrives (tests in
`tests/test_sprint_ops.py`). Analyst errors are random; `expected_costs` replaces them with their expectation so that
policy comparisons carry no analyst sampling noise, and the queue itself does not depend on what analysts decide.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from fraud_detection import config

ALLOW, REVIEW, BLOCK = 0, 1, 2
STATES = ("auto_allow", "auto_block", "review_release", "review_block", "overflow_allow", "overflow_block")
AUTO_ALLOW, AUTO_BLOCK, REVIEW_RELEASE, REVIEW_BLOCK, OVERFLOW_ALLOW, OVERFLOW_BLOCK = range(len(STATES))
EXECUTED = (AUTO_ALLOW, REVIEW_RELEASE, OVERFLOW_ALLOW)
DECLINED = (AUTO_BLOCK, REVIEW_BLOCK, OVERFLOW_BLOCK)
OVERFLOW_RULES = ("allow", "block", "fallback")
LABEL_REGIMES = ("oracle", "oracle_delayed", "realistic", "flagged_only", "implicit_negative")
NO_DAY = np.iinfo(np.int64).max  # "this label never arrives"


# --------------------------------------------------------------------------- configuration
@dataclass(frozen=True)
class Queue:
    """Review operation. `capacity` is cases reviewed per day (None: unlimited)."""
    capacity: int | None = None
    tpr: float = 1.0  # P(analyst blocks | fraud)
    tnr: float = 1.0  # P(analyst releases | legitimate)
    overflow: str = "allow"  # what happens to a case nobody reviewed in time: allow | block | fallback
    max_wait: int = 0  # days a case may wait; 0 = it must be reviewed on its arrival day

    def __post_init__(self):
        if self.overflow not in OVERFLOW_RULES:
            raise ValueError(f"overflow must be one of {OVERFLOW_RULES}, got {self.overflow!r}")
        if self.capacity is not None and self.capacity < 0:
            raise ValueError("capacity must be >= 0 or None")
        if self.max_wait < 0:
            raise ValueError("max_wait must be >= 0")


@dataclass(frozen=True)
class Costs:
    """Cost of each outcome. Money units are those of `amount`. `COUNT` is the project's own model (10:1, review
    free); `MONEY` is a default operational model whose numbers are assumptions, varied in the sensitivity runs."""
    loss_fixed: float = 0.0  # per executed fraud
    loss_frac: float = 1.0  # times the (capped) amount of an executed fraud
    loss_cap: float = float("inf")
    decline_fixed: float = 20.0  # per declined legitimate transaction (service call, churn risk)
    decline_frac: float = 0.02  # times its amount (lost margin)
    review: float = 10.0  # analyst time per reviewed case
    friction: float = 5.0  # per reviewed legitimate customer
    wait: float = 0.0  # per legitimate customer per day held in the queue

    def fraud_loss(self, amount) -> np.ndarray:
        return self.loss_fixed + self.loss_frac * np.minimum(np.asarray(amount, dtype=float), self.loss_cap)

    def decline(self, amount) -> np.ndarray:
        return self.decline_fixed + self.decline_frac * np.asarray(amount, dtype=float)


COUNT = Costs(loss_fixed=config.COST_FALSE_NEGATIVE, loss_frac=0.0, decline_fixed=config.COST_FALSE_POSITIVE,
              decline_frac=0.0, review=0.0, friction=0.0)
MONEY = Costs()


@dataclass(frozen=True)
class PolicyParams:
    """Operating points of the deployed rule plus what the expected-loss policy assumes. Chosen on validation."""
    raw_threshold: float
    cost_threshold: float
    band: tuple[float, float]
    block_at: float | None = None  # top-k: auto-block at or above this calibrated score (default: band[1])
    audit_rate: float = 0.01  # random_audit: share of would-be-allowed rows sent to review
    audit_first: bool = False  # audits reviewed before risk cases (reserved capacity) instead of after
    assumed_tpr: float = 0.9  # expected_loss: what the policy believes about analysts
    assumed_tnr: float = 0.9
    el_costs: Costs = field(default_factory=Costs)  # expected_loss: the cost model it optimises

    @classmethod
    def from_bundle(cls, bundle: dict, **kw) -> PolicyParams:
        return cls(raw_threshold=float(bundle["threshold"]), cost_threshold=float(bundle["cost_threshold"]),
                   band=(float(bundle["review_band"][0]), float(bundle["review_band"][1])), **kw)


@dataclass(frozen=True)
class LabelProcess:
    """How and when the bank learns each transaction's label (see the module docstring)."""
    regime: str = "realistic"
    delay: int = 30  # days from an executed fraud to its report (chargeback)
    report_rate: float = 0.9  # share of executed frauds ever reported
    maturity: int = 60  # an executed transaction with no report by then is recorded as legitimate
    complaint_rate: float = 0.3  # share of declined legitimate customers who complain
    complaint_delay: int = 2
    confirm_window: int = 7  # a decline not disputed within this many days is recorded as fraud
    confirm_declines: bool = True  # False: an undisputed decline stays unlabelled instead of becoming "fraud"

    def __post_init__(self):
        if self.regime not in LABEL_REGIMES:
            raise ValueError(f"regime must be one of {LABEL_REGIMES}, got {self.regime!r}")
        if min(self.delay, self.maturity, self.complaint_delay, self.confirm_window) < 0:
            raise ValueError("delays must be >= 0")


# --------------------------------------------------------------------------- policies
POLICIES = ("allow_all", "threshold", "threshold_cal", "deployed_fifo", "deployed_risk", "deployed_value", "band_only",
            "escalate_risk", "topk", "expected_loss", "random_audit", "review_random")


def _band_decide(p_cal: np.ndarray, params: PolicyParams) -> np.ndarray:
    """`calibration.decide` as action codes: review inside the band, block above the cost threshold, else allow."""
    lo, hi = params.band
    out = np.where(p_cal >= params.cost_threshold, BLOCK, ALLOW)
    out[(p_cal >= lo) & (p_cal < hi)] = REVIEW
    return out


def expected_action_costs(p: np.ndarray, amount: np.ndarray, costs: Costs, tpr: float, tnr: float):
    """Expected cost of allowing, blocking and reviewing one transaction with fraud probability p."""
    loss, dec = costs.fraud_loss(amount), costs.decline(amount)
    c_allow = p * loss
    c_block = (1 - p) * dec
    c_review = costs.review + (1 - p) * costs.friction + p * (1 - tpr) * loss + (1 - p) * (1 - tnr) * dec
    return c_allow, c_block, c_review


@dataclass(frozen=True)
class Decision:
    """What a policy asks of the queue, per row. `fallback` is the model's own decision for a case nobody
    reviewed in time (used under the `fallback` overflow rule, and always where `always_fallback` is set: an
    unreviewed audit stays allowed, and a ranking policy's unreviewed rows get its automatic decision)."""
    action: np.ndarray
    priority: np.ndarray
    fallback: np.ndarray
    always_fallback: np.ndarray


def add_audit(dec: Decision, u: np.ndarray, rate: float, first: bool = False) -> Decision:
    """Send a random `rate` share of the rows the policy would allow to review, after every risk case (only spare
    capacity) or, with `first`, before them (reserved capacity). An audit nobody reviews leaves the row allowed."""
    audit = (dec.action == ALLOW) & (u < rate)
    lo, hi = float(np.min(dec.priority, initial=0.0)), float(np.max(dec.priority, initial=0.0))
    act = dec.action.copy(); act[audit] = REVIEW
    prio = np.where(audit, hi + 1.0 if first else lo - 1.0, dec.priority)
    fb = dec.fallback.copy(); fb[audit] = ALLOW
    return Decision(act, prio, fb, dec.always_fallback | audit)


def actions(policy: str, frame: pd.DataFrame, params: PolicyParams, capacity_share: float | None = None,
            u: np.ndarray | None = None) -> Decision:
    """The policy's decision for each row of a scored frame.

    `frame` needs p_raw, p_cal, ood, amount and arrival (a sortable arrival time). Higher priority is reviewed
    first. `u` is a per-row uniform for the random policies (common random numbers across policies)."""
    p_raw, p_cal = frame["p_raw"].to_numpy(float), frame["p_cal"].to_numpy(float)
    ood, amount = frame["ood"].to_numpy(bool), frame["amount"].to_numpy(float)
    arrival = frame["arrival"].to_numpy(float)
    n = len(frame)
    u = np.random.default_rng(0).random(n) if u is None else u
    model = np.where(p_cal >= params.cost_threshold, BLOCK, ALLOW)
    no, yes = np.zeros(n, dtype=bool), np.ones(n, dtype=bool)
    if policy == "allow_all":
        return Decision(np.full(n, ALLOW), np.zeros(n), np.full(n, ALLOW), no)
    if policy == "threshold":  # the headline rule: raw score against the tuned threshold, no review
        act = np.where(p_raw >= params.raw_threshold, BLOCK, ALLOW)
        return Decision(act, np.zeros(n), act.copy(), no)
    if policy == "threshold_cal":  # the model decides everything: calibrated p against the cost threshold
        return Decision(model.copy(), np.zeros(n), model.copy(), no)
    if policy in ("deployed_fifo", "deployed_risk", "deployed_value", "random_audit"):
        act = _band_decide(p_cal, params)
        act[ood] = REVIEW  # predict.score: novelty overrides either automatic decision
        prio = {"deployed_fifo": -arrival, "deployed_value": p_cal * amount + 1e-12 * p_raw}.get(policy, p_raw)
        dec = Decision(act, prio, model, no)
        return add_audit(dec, u, params.audit_rate, params.audit_first) if policy == "random_audit" else dec
    if policy == "band_only":
        return Decision(_band_decide(p_cal, params), p_raw, model, no)
    if policy == "escalate_risk":  # novelty may only raise an allow to a review, never turn a block into one
        act = _band_decide(p_cal, params)
        act[ood & (act == ALLOW)] = REVIEW
        return Decision(act, p_raw, model, no)
    if policy == "topk":  # block the near-certain, rank everything else; the queue reviews the day's top C
        block_at = params.band[1] if params.block_at is None else params.block_at
        act = np.where(p_cal >= block_at, BLOCK, REVIEW)
        return Decision(act, p_raw, model, yes)
    if policy == "expected_loss":
        c_allow, c_block, c_review = expected_action_costs(p_cal, amount, params.el_costs, params.assumed_tpr,
                                                           params.assumed_tnr)
        auto = np.where(c_block < c_allow, BLOCK, ALLOW)
        benefit = np.minimum(c_allow, c_block) - c_review
        act = np.where(benefit > 0, REVIEW, auto)
        return Decision(act, benefit, auto, yes)
    if policy == "review_random":
        share = 0.0 if capacity_share is None else capacity_share
        act = np.where(u < share, REVIEW, ALLOW)
        return Decision(act, u, np.full(n, ALLOW), yes)
    raise ValueError(f"unknown policy {policy!r}; choose from {POLICIES}")


# --------------------------------------------------------------------------- the queue
def difficulty(p_cal: np.ndarray, model: str = "flat") -> np.ndarray:
    """Per-case multiplier of the analyst error rate. "flat": every reviewed case is as hard as any other (the
    project's own assumption in `policy.analyst_sweep`). "clear_cases": sqrt(4p(1-p)), so analysts err most where
    the model is unsure (p near 0.5) and never on a case the model is certain about (p = 0 or 1)."""
    p = np.clip(np.asarray(p_cal, dtype=float), 0.0, 1.0)
    if model == "flat":
        return np.ones_like(p)
    if model == "clear_cases":
        return np.sqrt(4 * p * (1 - p))
    raise ValueError(f"unknown analyst difficulty model {model!r}")


def run_queue(day: np.ndarray, dec: Decision, y: np.ndarray, queue: Queue, u_analyst: np.ndarray,
              hardness: np.ndarray | None = None) -> dict:
    """Process the review queue day by day.

    Returns per-row arrays: `state` (index into STATES), `decided_day` (the day the transaction was finally allowed
    or declined), `reviewed` (an analyst looked at it), `review_day`, and `timed_out`: a case the policy held for
    review that nobody reviewed in time, resolved by the overflow rule. (A ranking policy's unselected rows and an
    unreviewed audit also end in an overflow state, decided by their fallback, but are not counted as timed out.)
    Analyst verdicts use `u_analyst`, one uniform per row: a reviewed fraud is blocked unless u falls in its error
    probability (1 - tpr) * hardness, a legitimate case released unless u falls in (1 - tnr) * hardness; `hardness`
    (see `difficulty`) defaults to 1 for every case."""
    day = np.asarray(day, dtype=np.int64)
    hardness = np.ones(len(day)) if hardness is None else np.asarray(hardness, dtype=float)
    action, priority = np.asarray(dec.action), np.asarray(dec.priority, dtype=float)
    fallback, always = np.asarray(dec.fallback), np.asarray(dec.always_fallback, dtype=bool)
    n = len(day)
    state = np.full(n, -1, dtype=np.int8)
    decided = day.copy()
    review_day = np.full(n, -1, dtype=np.int64)
    expired_any = np.zeros(n, dtype=bool)
    state[action == ALLOW] = AUTO_ALLOW
    state[action == BLOCK] = AUTO_BLOCK
    cand = np.flatnonzero(action == REVIEW)
    if len(cand):
        cand = cand[np.argsort(day[cand], kind="stable")]
        cdays = day[cand]
        bounds = np.searchsorted(cdays, np.unique(cdays))
        starts = dict(zip(np.unique(cdays).tolist(), bounds.tolist(), strict=True))
        ends = dict(zip(np.unique(cdays).tolist(), np.append(bounds[1:], len(cand)).tolist(), strict=True))
        carry = np.empty(0, dtype=np.int64)
        d = int(cdays[0])
        last = int(cdays[-1])
        fraud = np.asarray(y) == 1
        while d <= last or len(carry):
            new = cand[starts[d]:ends[d]] if d in starts else np.empty(0, dtype=np.int64)
            pool = np.concatenate([carry, new])
            if len(pool):
                order = pool[np.lexsort((pool, -priority[pool]))]  # highest priority first, ties by row order
                k = len(order) if queue.capacity is None else min(queue.capacity, len(order))
                take, rest = order[:k], order[k:]
                err = np.where(fraud[take], 1 - queue.tpr, 1 - queue.tnr) * hardness[take]
                correct = u_analyst[take] >= err
                blocked = np.where(fraud[take], correct, ~correct)
                state[take] = np.where(blocked, REVIEW_BLOCK, REVIEW_RELEASE)
                decided[take] = d
                review_day[take] = d
                expire = rest[d - day[rest] >= queue.max_wait]
                carry = rest[d - day[rest] < queue.max_wait]
                if len(expire):
                    by_rule = {"allow": np.full(len(expire), ALLOW), "block": np.full(len(expire), BLOCK),
                               "fallback": fallback[expire]}[queue.overflow]
                    final = np.where(always[expire], fallback[expire], by_rule)
                    state[expire] = np.where(final == BLOCK, OVERFLOW_BLOCK, OVERFLOW_ALLOW)
                    decided[expire] = d
                    expired_any[expire] = True
            d += 1
    if (state < 0).any():  # pragma: no cover - guarded by tests
        raise AssertionError("a transaction was left without a terminal state")
    return {"state": state, "decided_day": decided, "reviewed": review_day >= 0, "review_day": review_day,
            "timed_out": expired_any & ~always}


# --------------------------------------------------------------------------- outcomes
def _friction(fraud: np.ndarray, reviewed: np.ndarray, wait: np.ndarray, costs: Costs) -> np.ndarray:
    return np.where(~fraud & reviewed, costs.friction, 0.0) + np.where(~fraud, costs.wait * wait, 0.0)


def realised_costs(state: np.ndarray, y: np.ndarray, amount: np.ndarray, wait: np.ndarray, costs: Costs) -> dict:
    """Per-row cost components from sampled analyst verdicts."""
    fraud = np.asarray(y) == 1
    executed, declined = np.isin(state, EXECUTED), np.isin(state, DECLINED)
    reviewed = np.isin(state, (REVIEW_RELEASE, REVIEW_BLOCK))
    return {"fraud_loss": np.where(fraud & executed, costs.fraud_loss(amount), 0.0),
            "decline_cost": np.where(~fraud & declined, costs.decline(amount), 0.0),
            "review_cost": np.where(reviewed, costs.review, 0.0),
            "friction_cost": _friction(fraud, reviewed, wait, costs)}


def _error_rates(y: np.ndarray, tpr: float, tnr: float, hardness: np.ndarray | None) -> np.ndarray:
    """Per-row probability that an analyst gets the case wrong."""
    fraud = np.asarray(y) == 1
    h = np.ones(len(fraud)) if hardness is None else np.asarray(hardness, dtype=float)
    return np.where(fraud, 1 - tpr, 1 - tnr) * h


def expected_costs(state: np.ndarray, y: np.ndarray, amount: np.ndarray, wait: np.ndarray, costs: Costs,
                   tpr: float, tnr: float, hardness: np.ndarray | None = None) -> dict:
    """Per-row cost components with each reviewed case's analyst verdict replaced by its expectation. The queue does
    not depend on the verdicts, so this is exact in expectation and removes analyst sampling noise."""
    fraud = np.asarray(y) == 1
    reviewed = np.isin(state, (REVIEW_RELEASE, REVIEW_BLOCK))
    auto_exec = np.isin(state, (AUTO_ALLOW, OVERFLOW_ALLOW))
    auto_decl = np.isin(state, (AUTO_BLOCK, OVERFLOW_BLOCK))
    err = _error_rates(y, tpr, tnr, hardness)
    p_exec = np.where(reviewed, err, auto_exec.astype(float))
    p_decl = np.where(reviewed, err, auto_decl.astype(float))
    return {"fraud_loss": np.where(fraud, p_exec * costs.fraud_loss(amount), 0.0),
            "decline_cost": np.where(~fraud, p_decl * costs.decline(amount), 0.0),
            "review_cost": np.where(reviewed, costs.review, 0.0),
            "friction_cost": _friction(fraud, reviewed, wait, costs)}


COST_PARTS = ("fraud_loss", "decline_cost", "review_cost", "friction_cost")


def _counts(q: dict, y: np.ndarray, amount: np.ndarray, day: np.ndarray) -> dict:
    fraud = np.asarray(y) == 1
    state, reviewed, timed_out = q["state"], q["reviewed"], q["timed_out"]
    wait = q["decided_day"] - np.asarray(day)
    return {"n": int(len(fraud)), "frauds": int(fraud.sum()), "reviews": int(reviewed.sum()),
            "reviews_per_day": float(reviewed.sum() / max(len(np.unique(day)), 1)),
            "legit_reviews": int((~fraud & reviewed).sum()), "frauds_reviewed": int((fraud & reviewed).sum()),
            "overflow": int(timed_out.sum()), "frauds_overflowed": int((fraud & timed_out).sum()),
            "fraud_value_overflowed": float(np.asarray(amount, dtype=float)[fraud & timed_out].sum()),
            "mean_wait_legit": float(wait[~fraud].mean()) if (~fraud).any() else 0.0,
            "frauds_executed": int((fraud & np.isin(state, EXECUTED)).sum()),
            "frauds_declined": int((fraud & np.isin(state, DECLINED)).sum()),
            "false_declines": int((~fraud & np.isin(state, DECLINED)).sum()),
            **{s: int((state == i).sum()) for i, s in enumerate(STATES)}}


def summarize(q: dict, y: np.ndarray, amount: np.ndarray, day: np.ndarray, costs: Costs, queue: Queue,
              expected: bool = True, hardness: np.ndarray | None = None) -> dict:
    """Totals for one run. Counts are from the sampled states; costs, and the `*_expected` counts, replace analyst
    verdicts by their expectation (`expected=False`: costs from the sampled verdicts)."""
    y = np.asarray(y); fraud = y == 1
    amount = np.asarray(amount, dtype=float)
    state = q["state"]
    wait = q["decided_day"] - np.asarray(day)
    parts = (expected_costs(state, y, amount, wait, costs, queue.tpr, queue.tnr, hardness) if expected
             else realised_costs(state, y, amount, wait, costs))
    reviewed = q["reviewed"]
    err = _error_rates(y, queue.tpr, queue.tnr, hardness)
    auto_exec = np.isin(state, (AUTO_ALLOW, OVERFLOW_ALLOW))
    auto_decl = np.isin(state, (AUTO_BLOCK, OVERFLOW_BLOCK))
    exposure = costs.fraud_loss(amount[fraud]).sum()
    out = {**_counts(q, y, amount, day), "fraud_exposure": float(exposure),
           "frauds_executed_expected": float((fraud & auto_exec).sum() + err[fraud & reviewed].sum()),
           "false_declines_expected": float((~fraud & auto_decl).sum() + err[~fraud & reviewed].sum())}
    for k in COST_PARTS:
        out[k] = float(parts[k].sum())
    out["total_cost"] = float(sum(out[k] for k in COST_PARTS))
    out["loss_share"] = out["fraud_loss"] / exposure if exposure > 0 else float("nan")
    return out


def summary_grid(q: dict, y: np.ndarray, amount: np.ndarray, day: np.ndarray, costs: dict[str, Costs],
                 accuracies, hardness: np.ndarray | None = None) -> list[dict]:
    """`summarize` for many cost models and symmetric analyst accuracies at once, for one queue run: the queue
    does not depend on the analysts, so each (cost model, accuracy) is a few sums. Same numbers as `summarize`."""
    y = np.asarray(y); fraud = y == 1
    amount = np.asarray(amount, dtype=float)
    state, reviewed = q["state"], q["reviewed"]
    h = np.ones(len(y)) if hardness is None else np.asarray(hardness, dtype=float)
    wait = q["decided_day"] - np.asarray(day)
    auto_exec = np.isin(state, (AUTO_ALLOW, OVERFLOW_ALLOW))
    auto_decl = np.isin(state, (AUTO_BLOCK, OVERFLOW_BLOCK))
    fixed = _counts(q, y, amount, day)
    rf, rl = fraud & reviewed, ~fraud & reviewed
    fa, fr = (fraud & auto_exec).sum(), h[rf].sum()
    la, lr = (~fraud & auto_decl).sum(), h[rl].sum()
    out = []
    for name, c in costs.items():
        loss, dec = c.fraud_loss(amount), c.decline(amount)
        s_la, s_lr = loss[fraud & auto_exec].sum(), (loss * h)[rf].sum()
        s_da, s_dr = dec[~fraud & auto_decl].sum(), (dec * h)[rl].sum()
        exposure = loss[fraud].sum()
        review_cost = c.review * reviewed.sum()
        friction = c.friction * rl.sum() + c.wait * wait[~fraud].sum()
        for a in accuracies:
            fl, dc = s_la + (1 - a) * s_lr, s_da + (1 - a) * s_dr
            out.append({"cost_model": name, "accuracy": a, **fixed, "fraud_exposure": float(exposure),
                        "frauds_executed_expected": float(fa + (1 - a) * fr),
                        "false_declines_expected": float(la + (1 - a) * lr), "fraud_loss": float(fl),
                        "decline_cost": float(dc), "review_cost": float(review_cost), "friction_cost": float(friction),
                        "total_cost": float(fl + dc + review_cost + friction),
                        "loss_share": float(fl / exposure) if exposure > 0 else float("nan")})
    return out


def daily_cost(q: dict, y, amount, day, costs: Costs, queue: Queue, hardness: np.ndarray | None = None) -> pd.Series:
    """Expected total cost per arrival day (for paired day-block bootstraps)."""
    wait = q["decided_day"] - np.asarray(day)
    parts = expected_costs(q["state"], np.asarray(y), amount, wait, costs, queue.tpr, queue.tnr, hardness)
    total = sum(parts[k] for k in COST_PARTS)
    return pd.Series(total).groupby(np.asarray(day)).sum()


# --------------------------------------------------------------------------- labels
def label_events(state: np.ndarray, day: np.ndarray, decided_day: np.ndarray, y: np.ndarray, lp: LabelProcess,
                 u_report: np.ndarray, u_complaint: np.ndarray):
    """(v1, d1, v2, d2): a first label v1 known from day d1, and a correction v2 that replaces it from day d2.
    A missing event has value -1 and day NO_DAY. No event is ever dated before the transaction's decision, and a
    transaction not yet decided (state < 0) has none."""
    y = np.asarray(y).astype(np.int64); day = np.asarray(day, dtype=np.int64)
    decided_day = np.asarray(decided_day, dtype=np.int64)
    state = np.asarray(state)
    n = len(y)
    v1 = np.full(n, -1, dtype=np.int64); d1 = np.full(n, NO_DAY, dtype=np.int64)
    v2 = np.full(n, -1, dtype=np.int64); d2 = np.full(n, NO_DAY, dtype=np.int64)
    fraud = y == 1
    allowed = np.isin(state, (AUTO_ALLOW, OVERFLOW_ALLOW))
    flagged = np.isin(state, (*DECLINED, REVIEW_RELEASE))  # reviewed or declined: what `feedback.py` calls flagged
    done = state >= 0

    def put(mask, value, when, first=True):
        if first:
            v1[mask], d1[mask] = value, when[mask] if isinstance(when, np.ndarray) else when
        else:
            v2[mask], d2[mask] = value, when[mask] if isinstance(when, np.ndarray) else when

    if lp.regime in ("oracle", "oracle_delayed"):
        put(done, y[done], decided_day + (lp.delay if lp.regime == "oracle_delayed" else 0))
        return v1, d1, v2, d2
    if lp.regime in ("flagged_only", "implicit_negative"):
        put(flagged, y[flagged], decided_day)
        if lp.regime == "implicit_negative":
            put(allowed, 0, decided_day)
        return v1, d1, v2, d2
    reported = fraud & (u_report < lp.report_rate)
    complains = ~fraud & (u_complaint < lp.complaint_rate)
    # executed without review: "legitimate" once mature, unless a report arrives (before or after maturity)
    m = allowed & reported
    if lp.delay <= lp.maturity:
        put(m, 1, decided_day + lp.delay)
    else:
        put(m, 0, decided_day + lp.maturity); put(m, 1, decided_day + lp.delay, first=False)
    put(allowed & ~reported, 0, decided_day + lp.maturity)
    # declined without review: recorded as fraud once undisputed (unless `confirm_declines` is off), unless a
    # complaint arrives
    auto_decl = np.isin(state, (AUTO_BLOCK, OVERFLOW_BLOCK))
    m = auto_decl & complains
    if lp.complaint_delay <= lp.confirm_window or not lp.confirm_declines:
        put(m, 0, decided_day + lp.complaint_delay)
    else:
        put(m, 1, decided_day + lp.confirm_window); put(m, 0, decided_day + lp.complaint_delay, first=False)
    if lp.confirm_declines:
        put(auto_decl & ~complains, 1, decided_day + lp.confirm_window)
    # reviewed: the analyst's verdict on review day, corrected later by a report or a complaint
    rb, rr = state == REVIEW_BLOCK, state == REVIEW_RELEASE
    put(rb, 1, decided_day); put(rr, 0, decided_day)
    put(rb & complains, 0, decided_day + lp.complaint_delay, first=False)
    put(rr & reported, 1, decided_day + lp.delay, first=False)
    return v1, d1, v2, d2


def known_labels(events, as_of: int) -> np.ndarray:
    """The label each row has on day `as_of` (inclusive): the correction if it has arrived, else the first label
    if it has arrived, else -1 (unknown)."""
    v1, d1, v2, d2 = events
    out = np.where(d1 <= as_of, v1, -1)
    return np.where(d2 <= as_of, v2, out)


# --------------------------------------------------------------------------- scoring and streams
def scored_frame(bundle: dict, df: pd.DataFrame, rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Score raw rows (history columns already present) with a deployed bundle: raw and calibrated probability, the
    OOD flag, the day and a within-day arrival time."""
    from fraud_detection.features import matrix
    from fraud_detection.ood import flag

    rng = rng or np.random.default_rng(0)
    X = matrix(bundle, df)
    p_raw = bundle["model"].predict_proba(X)[:, 1]
    p_cal = bundle["calibrator"].predict(p_raw) if "calibrator" in bundle else p_raw
    ood = flag(bundle, X)[1] if "ood" in bundle else np.zeros(len(df), dtype=bool)
    step = df["step"].to_numpy()
    return pd.DataFrame({"day": step // 24, "arrival": step + rng.random(len(df)), "y": df[config.TARGET].to_numpy(),
                         "amount": df["amount"].to_numpy(float), "p_raw": p_raw, "p_cal": np.asarray(p_cal, float),
                         "ood": np.asarray(ood, bool)}, index=df.index)


def fresh_month(seed: int, rows: int = 300_000, fraud_rate: float = 0.0013) -> pd.DataFrame:
    """A new 31-day draw from the project's generator (a seed the model never saw), with account history."""
    from fraud_detection import synth
    from fraud_detection.sequence import add_account_history

    df = synth.generate(rows, fraud_rate, seed=seed).drop(columns=config.LEAKAGE_COLS)
    return add_account_history(df)


def simulate_policy(frame: pd.DataFrame, policy: str, params: PolicyParams, queue: Queue,
                    capacity_share: float | None = None, seed: int = 0, hardness: np.ndarray | None = None) -> dict:
    """Run one policy on a scored frame. Uniforms are drawn from `seed` per row, so two policies run with the same
    seed share their random numbers (paired comparisons)."""
    rng = np.random.default_rng(seed)
    u_policy, u_analyst = rng.random(len(frame)), rng.random(len(frame))
    dec = actions(policy, frame, params, capacity_share, u_policy)
    return run_queue(frame["day"].to_numpy(), dec, frame["y"].to_numpy(), queue, u_analyst, hardness)


# --------------------------------------------------------------------------- dynamic mode
ARCHETYPES = ("base", "partial_drain", "small_amounts", "merchant_collusion")
TIME_FEATURES = ("step", "dayOfMonth")  # absolute time (audit AUD-07): meaningless on a stream longer than a month
ADAPT_OBJECTIVES = ("success", "value")


MERCHANT_POOL = 5  # colluding merchant accounts shared by the new type's frauds (every result in 6.7-6.10 uses 5)


def merchant_collusion(df: pd.DataFrame, rng: np.random.Generator, n_merchants: int | None = MERCHANT_POOL
                       ) -> pd.DataFrame:
    """A colluding merchant: the victim's money leaves as a PAYMENT to one of a few merchant accounts. The generator
    never labels a PAYMENT as fraud, so a model trained on it has never seen one. Merchants carry no booked balance
    in PaySim, so the destination balances are zero, as for every PAYMENT.

    `n_merchants` is the size of the pool the frauds share; None gives every fraud its own merchant. The pool size
    matters: with five merchants each account collects dozens of large payments in a month, and that destination
    history is part of what the novelty detector sees. With unshared merchants fewer of these frauds are flagged
    (the independent verification of this audit measured it on one month; scripts/sprint/a06-operations/
    novel_pool.py measures it on the three novel months). The default draws exactly what the earlier five-merchant
    version drew."""
    out = df.copy()
    out["type"] = "PAYMENT"
    if n_merchants is None:
        out["nameDest"] = [f"M{i}" for i in (1_999_000_000 + np.arange(len(out)))]
    else:
        if n_merchants < 1:
            raise ValueError("n_merchants must be at least 1, or None for one merchant per fraud")
        pool = np.array([f"M{i}" for i in (1_999_000_000 + np.arange(n_merchants))])
        out["nameDest"] = rng.choice(pool, len(out))
    out["oldbalanceDest"] = 0.0
    out["newbalanceDest"] = 0.0
    return out


def transform(df: pd.DataFrame, archetype: str, rng: np.random.Generator) -> pd.DataFrame:
    if archetype == "base" or df.empty:
        return df
    if archetype == "merchant_collusion":
        return merchant_collusion(df, rng)
    from fraud_detection.adversarial import ATTACKS

    out = ATTACKS[archetype](df, rng)
    out.index = df.index
    return out


@dataclass(frozen=True)
class Scenario:
    """A long synthetic stream and what happens in it. Days are counted from 0; months are 31 days."""
    days: int = 240
    warmup: int = 60  # the first model is trained on these days with every label known
    rows_per_day: int = 3000
    fraud_rate: float = 0.0013
    seed: int = 0
    novel_start: int | None = 90  # first day of the new archetype (None: never)
    novel_share: float = 0.5  # share of frauds that use it from then on
    novel_kind: str = "merchant_collusion"
    prevalence_start: int | None = None  # first month (by day) whose fraud rate is multiplied by
    prevalence_factor: float = 1.0
    adaptive: bool = False  # fraudsters re-weight archetypes towards those that got through
    adapt_eta: float = 4.0  # log-weight gained per period per unit of success above the archetypes' mean
    adapt_explore: float = 0.05  # share of frauds spread uniformly over the archetypes
    adapt_init: float = -5.0  # starting log-weight of each non-base archetype (base: 0)
    adapt_objective: str = "success"  # what the fraudsters chase: "success" (share of attempts that went through)
    # or "value" (money taken per attempt, relative to the best archetype they tried that period)

    def __post_init__(self):
        if self.adapt_objective not in ADAPT_OBJECTIVES:
            raise ValueError(f"adapt_objective must be one of {ADAPT_OBJECTIVES}, got {self.adapt_objective!r}")


def base_stream(sc: Scenario) -> pd.DataFrame:
    """Raw rows for the whole stream: 31-day months from `synth.generate`, each with its own seed."""
    from fraud_detection import synth

    months = int(np.ceil(sc.days / 31))
    parts = []
    for m in range(months):
        rate = sc.fraud_rate
        if sc.prevalence_start is not None and 31 * m >= sc.prevalence_start:
            rate *= sc.prevalence_factor
        part = synth.generate(sc.rows_per_day * 31, rate, seed=10_000 * (sc.seed + 1) + m)
        part = part.drop(columns=config.LEAKAGE_COLS)
        part["step"] = part["step"] + 744 * m
        parts.append(part)
    raw = pd.concat(parts, ignore_index=True)
    raw = raw[raw["step"] // 24 < sc.days].sort_values("step", kind="stable").reset_index(drop=True)
    raw["archetype"] = "base"
    return raw


def fit_bundle(X: pd.DataFrame, y: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray, seed: int,
               neg_sample: float = 0.1, review_budget: float = 0.005, with_ood: bool = True) -> dict:
    """Retrain as the project's pipeline does, on whatever labels are available: the tuned HGB (all frauds, a
    `neg_sample` share of legitimate rows, class-balanced), isotonic calibration, the cost threshold, the review band
    within `review_budget` and the OOD detector, all chosen on the validation rows."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    from fraud_detection.calibration import choose_band, cost_threshold, fit_calibrator, selective_table
    from fraud_detection.evaluate import tune_threshold
    from fraud_detection.ood import attach

    rng = np.random.default_rng(seed)
    keep = (y == 1) | (rng.random(len(y)) < neg_sample)
    model = HistGradientBoostingClassifier(class_weight="balanced", early_stopping=True, l2_regularization=0.1,
                                           learning_rate=0.05, max_iter=1000, max_leaf_nodes=15, min_samples_leaf=10,
                                           n_iter_no_change=50, random_state=seed)
    model.fit(X[keep], y[keep])
    p_val = model.predict_proba(X_val)[:, 1]
    cal = fit_calibrator(p_val, y_val)
    t = cost_threshold()
    thr = tune_threshold(y_val, p_val)[0] if y_val.sum() else 0.5
    band = choose_band(selective_table(y_val, cal.predict(p_val), t), review_budget)
    bundle = {"name": "hist_gradient_boosting", "model": model, "columns": list(X.columns), "threshold": thr,
              "calibrator": cal, "cost_threshold": t, "review_band": [float(band.lo), float(band.hi)]}
    if with_ood:  # on a uniform sample of the training rows (the fraud-enriched sample would hide fraud-like rows)
        sample = rng.random(len(y)) < max(neg_sample, min(1.0, 20_000 / max(len(y), 1)))
        attach(bundle, X[sample], X_val, seed=seed, n_estimators=100)
    return bundle


def _features(raw: pd.DataFrame) -> pd.DataFrame:
    from fraud_detection.features import engineer, to_matrix

    X, _ = to_matrix(engineer(raw.drop(columns=["archetype"])))
    return X.drop(columns=[c for c in TIME_FEATURES if c in X.columns]).astype(float)


@dataclass(frozen=True)
class Operation:
    """How the dynamic run is operated: the policy, the queue, the analysts and the retraining schedule."""
    policy: str = "deployed_risk"
    capacity_share: float | None = 0.01  # reviews per day as a share of the daily volume (None: unlimited)
    tpr: float = 0.9
    tnr: float = 0.9
    overflow: str = "fallback"
    audit_rate: float = 0.0  # random audit of would-be-allowed rows (spare capacity only)
    retrain_every: int | None = 14  # days; None: never retrain
    train_on: str = "known"  # "known": every label delivered so far; "matured": only rows older than the maturity
    window: int | None = None  # train on the last `window` days only (None: everything since day 0)
    val_frac: float = 0.25  # the most recent share of the training rows chooses calibrator, thresholds and band
    neg_sample: float = 0.1  # share of legitimate training rows kept (all frauds are kept)


@dataclass
class DynamicResult:
    rows: pd.DataFrame  # one row per transaction from the warm-up on: day, y, archetype, amount, state, scores
    retrains: list  # one dict per (re)training
    mix: list  # the fraudsters' archetype mix per period (adaptive scenarios)


def training_rows(raw_day: np.ndarray, state: np.ndarray, events, as_of: int, labels: LabelProcess, train_on: str,
                  window: int | None, warmup: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows usable for training on day `as_of` and the labels known for them that day. Warm-up rows are the
    labelled history the first model was trained on (returned with label -1 here; the caller supplies their truth);
    a deployed row is usable only once the label process has delivered its label, and with `train_on="matured"`
    only when it is at least `labels.maturity` days old."""
    if train_on not in ("known", "matured"):
        raise ValueError("train_on must be 'known' or 'matured'")
    deployed = (raw_day >= warmup) & (raw_day < as_of) & (state >= 0)
    lab = known_labels(events, as_of)
    use = deployed & (lab >= 0)
    if train_on == "matured":
        use &= raw_day <= as_of - labels.maturity
    rows = np.flatnonzero((raw_day < warmup) | use)
    if window is not None:
        rows = rows[raw_day[rows] >= as_of - window]
    return rows, np.where(raw_day[rows] < warmup, -1, lab[rows])


def _fit_on(days: np.ndarray, labels: np.ndarray, X: pd.DataFrame, op: Operation, seed: int) -> dict:
    """Time-ordered split of the training rows (the latest `val_frac` choose the operating points), then fit."""
    cut = np.quantile(days, 1 - op.val_frac)
    tr, va = days < cut, days >= cut
    if labels[tr].sum() < 5 or labels[va].sum() < 2:  # too few frauds on one side: split at random instead
        va = np.random.default_rng(seed).random(len(days)) < op.val_frac
        tr = ~va
    return fit_bundle(X[tr], labels[tr], X[va], labels[va], seed=seed, neg_sample=op.neg_sample)


def _archetype_choice(sc: Scenario, days: np.ndarray, u: np.ndarray, scores: np.ndarray, adaptive_now: bool):
    if adaptive_now:
        w = np.exp(scores - scores.max())
        mix = (1 - sc.adapt_explore) * w / w.sum() + sc.adapt_explore / len(ARCHETYPES)
        return np.minimum(np.searchsorted(np.cumsum(mix), u, side="right"), len(ARCHETYPES) - 1), mix
    novel = np.zeros(len(days), dtype=bool) if sc.novel_start is None else days >= sc.novel_start
    return np.where(novel & (u < sc.novel_share), ARCHETYPES.index(sc.novel_kind), 0), None


def adapt_rewards(arch: np.ndarray, got: np.ndarray, amount: np.ndarray, objective: str = "success"):
    """What the fraudsters learned from one period: for each archetype, whether they tried it (`seen`) and how well
    it did, in [0, 1]. "success": the share of its attempts that went through. "value": the money taken per attempt
    (the amount if it went through, else 0) divided by that of the best archetype tried. Untried archetypes get 0."""
    if objective not in ADAPT_OBJECTIVES:
        raise ValueError(f"adapt_objective must be one of {ADAPT_OBJECTIVES}, got {objective!r}")
    arch, got = np.asarray(arch), np.asarray(got, dtype=bool)
    seen = np.array([(arch == a).any() for a in ARCHETYPES])
    gain = got.astype(float) if objective == "success" else np.asarray(amount, dtype=float) * got
    reward = np.array([gain[arch == a].mean() if s else 0.0 for a, s in zip(ARCHETYPES, seen, strict=True)])
    if objective == "value" and reward.max() > 0:
        reward = reward / reward.max()
    return seen, reward


def run_dynamic(sc: Scenario, op: Operation, labels: LabelProcess, period: int = 14) -> DynamicResult:
    """Simulate the scenario under one operation and label process.

    The stream (rows, archetype assignment, attack randomness) depends only on `sc`, so runs that differ only in
    `op` or `labels` see the same transactions; the operation's random numbers (analysts, audits, reports,
    complaints) depend only on `sc.seed`, so they are common across operations too. The first model is fitted at day
    `warmup` on every label of the warm-up days; from then on it is refitted every `op.retrain_every` days on the
    labels known that day. Account history is recomputed each `period` on the stream so far, so a transformed fraud
    enters the history of the accounts it touches. Adaptive fraudsters pick an archetype per fraud from a mix that
    moves, each period, towards the archetypes whose frauds got through: the log-weight of each archetype seen that
    period grows by `adapt_eta` times its success rate minus the mean success rate of the archetypes seen
    (exponential weights), and `adapt_explore` of the frauds are spread uniformly. The fraudsters observe only
    whether their own transactions went through, at once. With `adapt_objective="value"` the success rate is
    replaced by the money taken per attempt (the amount if it went through, else 0), divided by that of the best
    archetype tried in the period, so fraudsters chase money rather than approvals."""
    if op.policy not in POLICIES:
        raise ValueError(f"unknown policy {op.policy!r}")
    stream_rng, op_rng = np.random.default_rng([sc.seed, 1]), np.random.default_rng([sc.seed, 2])
    raw = base_stream(sc)
    y = raw[config.TARGET].to_numpy()
    raw_day = (raw["step"] // 24).to_numpy()
    n = len(raw)
    u_choice = stream_rng.random(n)
    u_policy, u_audit, u_analyst, u_report, u_complaint = (op_rng.random(n) for _ in range(5))
    fraud_rows = np.flatnonzero(y == 1)
    cap = None if op.capacity_share is None else int(round(op.capacity_share * sc.rows_per_day))
    queue = Queue(capacity=cap, tpr=op.tpr, tnr=op.tnr, overflow=op.overflow)
    state = np.full(n, -1, dtype=np.int8)
    decided = raw_day.copy()
    p_raw, p_cal, is_ood = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=bool)
    scores = np.r_[0.0, np.full(len(ARCHETYPES) - 1, sc.adapt_init)]  # log-weights of the fraudsters' mix
    mix_log, retrains = [], []
    bundle, next_retrain = None, None
    for p_start in range(0, sc.days, period):
        p_end = min(p_start + period, sc.days)
        rows = fraud_rows[(raw_day[fraud_rows] >= p_start) & (raw_day[fraud_rows] < p_end)]
        adaptive_now = sc.adaptive and p_start >= sc.warmup
        choice, mix = _archetype_choice(sc, raw_day[rows], u_choice[rows], scores, adaptive_now)
        if mix is not None:
            mix_log.append({"period_start": p_start, **dict(zip(ARCHETYPES, mix.round(4).tolist(), strict=True))})
        for k, name in enumerate(ARCHETYPES):
            sel = rows[choice == k]
            if k and len(sel):
                raw.loc[sel, raw.columns] = transform(raw.loc[sel], name, stream_rng)
                raw.loc[sel, "archetype"] = name
        upto = int(np.searchsorted(raw_day, p_end))  # rows are sorted by step, hence by day
        X_all = _features(raw.iloc[:upto])
        if bundle is None and p_end >= sc.warmup:
            w = np.flatnonzero(raw_day < sc.warmup)
            bundle = _fit_on(raw_day[w], y[w], X_all.iloc[w], op, seed=sc.seed)
            retrains.append({"day": sc.warmup, "rows": int(len(w)), "frauds": int(y[w].sum()),
                             "true_frauds": int(y[w].sum()), "wrong_labels": 0, "band": bundle["review_band"],
                             "threshold": bundle["threshold"]})
            next_retrain = sc.warmup + op.retrain_every if op.retrain_every else None
        if bundle is None:
            continue
        for d in range(max(p_start, sc.warmup), p_end):
            if next_retrain is not None and d >= next_retrain:
                events = label_events(state, raw_day, decided, y, labels, u_report, u_complaint)
                tr_rows, lab = training_rows(raw_day, state, events, d, labels, op.train_on, op.window, sc.warmup)
                lab = np.where(lab < 0, y[tr_rows], lab)
                bundle = _fit_on(raw_day[tr_rows], lab, X_all.iloc[tr_rows], op, seed=sc.seed + d)
                dep = raw_day[tr_rows] >= sc.warmup
                retrains.append({"day": d, "rows": int(len(tr_rows)), "frauds": int(lab.sum()),
                                 "true_frauds": int(y[tr_rows].sum()), "wrong_labels": int((lab != y[tr_rows]).sum()),
                                 "deployed_rows": int(dep.sum()), "deployed_frauds": int(lab[dep].sum()),
                                 "band": bundle["review_band"], "threshold": bundle["threshold"]})
                next_retrain = d + op.retrain_every
            lo, hi = np.searchsorted(raw_day, d), np.searchsorted(raw_day, d, side="right")
            idx = np.arange(lo, hi)
            Xd = X_all.iloc[idx].reindex(columns=bundle["columns"], fill_value=0)
            pr = bundle["model"].predict_proba(Xd)[:, 1]
            pc = np.asarray(bundle["calibrator"].predict(pr), dtype=float)
            od = _ood_flag(bundle, Xd)
            p_raw[idx], p_cal[idx], is_ood[idx] = pr, pc, od
            frame = pd.DataFrame({"p_raw": pr, "p_cal": pc, "ood": od, "amount": raw["amount"].to_numpy()[idx],
                                  "arrival": raw["step"].to_numpy()[idx] + 0.5 * u_policy[idx]})
            dec = actions(op.policy, frame, PolicyParams.from_bundle(bundle), op.capacity_share, u_policy[idx])
            if op.audit_rate > 0:
                dec = add_audit(dec, u_audit[idx], op.audit_rate)
            q = run_queue(np.full(len(idx), d), dec, y[idx], queue, u_analyst[idx])
            state[idx], decided[idx] = q["state"], q["decided_day"]
        if adaptive_now and len(rows):
            got = np.isin(state[rows], EXECUTED)
            arch = raw["archetype"].to_numpy()[rows]
            seen, succ = adapt_rewards(arch, got, raw["amount"].to_numpy(float)[rows], sc.adapt_objective)
            ref = succ[seen].mean() if seen.any() else 0.0
            scores = scores + sc.adapt_eta * np.where(seen, succ - ref, 0.0)
    after = raw_day >= sc.warmup
    out = pd.DataFrame({"day": raw_day[after], "y": y[after], "archetype": raw["archetype"].to_numpy()[after],
                        "amount": raw["amount"].to_numpy()[after], "state": state[after],
                        "decided_day": decided[after], "p_raw": p_raw[after], "p_cal": p_cal[after],
                        "ood": is_ood[after]})
    return DynamicResult(rows=out, retrains=retrains, mix=mix_log)


def _ood_flag(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    if "ood" not in bundle:
        return np.zeros(len(X), dtype=bool)
    from fraud_detection.ood import flag

    return np.asarray(flag(bundle, X)[1], dtype=bool)


# --------------------------------------------------------------------------- command line
def main():
    """A small static run on one fresh month: the deployed rule against the alternatives at one operating point."""
    import joblib

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=str(config.MODELS_DIR / "best.joblib"))
    p.add_argument("--seed", type=int, default=1001, help="generator seed of the fresh month (not 42)")
    p.add_argument("--capacity", type=float, default=0.01, help="reviews per day as a share of daily volume")
    p.add_argument("--accuracy", type=float, default=0.9)
    p.add_argument("--overflow", default="allow", choices=OVERFLOW_RULES)
    a = p.parse_args()
    bundle = joblib.load(a.model)
    df = fresh_month(a.seed)
    frame = scored_frame(bundle, df)
    per_day = len(frame) / frame["day"].nunique()
    queue = Queue(capacity=int(round(a.capacity * per_day)), tpr=a.accuracy, tnr=a.accuracy, overflow=a.overflow)
    params = PolicyParams.from_bundle(bundle)
    rows = []
    for pol in POLICIES:
        q = simulate_policy(frame, pol, params, queue, a.capacity, seed=a.seed)
        s = summarize(q, frame["y"].to_numpy(), frame["amount"].to_numpy(), frame["day"].to_numpy(), MONEY, queue)
        rows.append({"policy": pol, **{k: s[k] for k in ("frauds_executed", "loss_share", "false_declines", "reviews",
                                                          "overflow", "total_cost")}})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(json.dumps({"queue": asdict(queue), "costs": asdict(MONEY)}, default=str))


if __name__ == "__main__":
    main()
