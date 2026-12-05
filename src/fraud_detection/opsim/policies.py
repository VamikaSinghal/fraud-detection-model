"""The ten decision policies. Each turns one day's scores into approve / decline / review plus a review priority.

Every policy feeds the same review team, so all of them face the same capacity, queue and overflow rule; a policy
that asks for more reviews than the team can do gets the overflow rule's answer for the excess. Thresholds, bands
and quantiles come from the saved bundles (see `models.py`), refitted only when the model is retrained.

1. static_threshold: decline when the raw score >= the bundle's cost-tuned threshold; never refitted. No review.
2. cost_threshold: decline when the calibrated probability >= c_fp / (c_fn + c_fp) (`calibration.cost_threshold`),
   using the scenario's cost model and the current calibrator. No review.
3. review_band: `calibration.decide` with the bundle's band: calibrated p in [lo, hi) goes to review.
4. abstention: decision-theoretic deferral. A case goes to review when the expected cost of reviewing it (analyst
   time, reviewer errors at the configured accuracy, the hold, the churn a hold causes) is below the expected cost
   of the best automatic decision; priority is the expected saving.
5. conformal: `conformal.decide` with the bundle's Mondrian quantiles; an ambiguous (two-class or empty) set goes
   to review, a fraud-only set is declined.
6. ood_review: the static threshold, with every out-of-distribution transaction (`ood.flag`) sent to review whatever
   its score, as `predict.score` does; priority is the isolation-forest score.
7. ensemble_disagreement: decline on the ensemble mean at the ensemble's own tuned threshold; transactions whose
   member standard deviation is above the validation cutoff for the review budget go to review.
8. random_audit: the static threshold plus a random sample of would-be approvals sent to review, sized to fill the
   review capacity in expectation.
9. targeted_audit: the static threshold plus every would-be approval whose score is in [cutoff, threshold), the
   cutoff chosen on validation to fill the capacity (the model's near-misses).
10. hybrid: decision-theoretic automatic decisions (as in abstention, with churn in the false-decline cost) and a
    daily review budget of `hybrid_target_fill` x capacity. The budget goes first to cases whose review has a positive
    expected saving (by saving), then, if `hybrid_fill` says so, to out-of-distribution approvals (by OOD score)
    and/or the highest-scoring would-be approvals (near misses), and `hybrid_explore_share` of it to a random sample
    of approvals. The daily cutoff is set from the previous seven days' priorities, never from the day being
    decided; cases that overflow fall back to the model's own decision instead of the global overflow rule. The
    defaults were chosen on development seeds 1000-1001 (never used for the reported results); see
    `docs/operations_simulation.md`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from fraud_detection import conformal
from fraud_detection.calibration import decide as band_decide
from fraud_detection.opsim.config import SimConfig
from fraud_detection.opsim.models import ModelState, Scores

APPROVE, DECLINE, REVIEW = 0, 1, 2
POLICIES = ("static_threshold", "cost_threshold", "review_band", "abstention", "conformal", "ood_review",
            "ensemble_disagreement", "random_audit", "targeted_audit", "hybrid")
NEEDS_ENSEMBLE = {"ensemble_disagreement"}


@dataclass
class Decision:
    action: np.ndarray  # APPROVE | DECLINE | REVIEW
    priority: np.ndarray  # higher is reviewed first
    fallback: np.ndarray | None = None  # per-case action at overflow (-1 = the global rule)


@dataclass
class DayContext:
    day: int
    scores: Scores
    state: ModelState
    cfg: SimConfig
    capacity: int
    expected_volume: float
    u_audit: np.ndarray  # per-transaction uniform for random sampling (common random numbers)


def expected_hold_hours(cfg: SimConfig) -> float:
    return min(cfg.review.sla_hours, cfg.review.max_hold_hours) / 2


def decision_costs(p: np.ndarray, cfg: SimConfig, with_churn: bool = True):
    """Expected cost of declining, approving and reviewing each case given calibrated fraud probability p."""
    c = cfg.costs
    c_fp = c.c_fp + (c.churn_decline * c.c_churn if with_churn else 0.0)
    decline = (1 - p) * c_fp
    approve = p * c.c_fn
    r = cfg.review
    hold = c.c_hold_hour * expected_hold_hours(cfg) + c.churn_hold * c.c_churn
    review = c.c_review + p * (1 - r.tpr) * c.c_fn + (1 - p) * (r.fpr * c_fp + hold)
    return decline, approve, review


class Policy:
    name = "base"
    needs_ensemble = False
    needs_ood = False

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg

    def decide(self, ctx: DayContext) -> Decision:
        raise NotImplementedError

    @staticmethod
    def _threshold(p: np.ndarray, t: float) -> np.ndarray:
        return np.where(p >= t, DECLINE, APPROVE).astype(np.int8)


class StaticThreshold(Policy):
    name = "static_threshold"

    def decide(self, ctx):
        s = ctx.scores
        return Decision(self._threshold(s.p, ctx.state.threshold), s.p)


class CostThreshold(Policy):
    name = "cost_threshold"

    def decide(self, ctx):
        s = ctx.scores
        return Decision(self._threshold(s.p_cal, ctx.state.cost_threshold), s.p_cal)


class ReviewBand(Policy):
    name = "review_band"

    def decide(self, ctx):
        s = ctx.scores
        d = band_decide(s.p_cal, ctx.state.cost_threshold, ctx.state.band)
        action = np.select([d == "review", d == "fraud"], [REVIEW, DECLINE], APPROVE).astype(np.int8)
        return Decision(action, s.p_cal)


class Abstention(Policy):
    name = "abstention"

    def decide(self, ctx):
        p = ctx.scores.p_cal
        decline, approve, review = decision_costs(p, self.cfg)
        auto = np.minimum(decline, approve)
        action = np.where(review < auto, REVIEW, np.where(decline < approve, DECLINE, APPROVE)).astype(np.int8)
        return Decision(action, auto - review)


class Conformal(Policy):
    name = "conformal"

    def decide(self, ctx):
        s = ctx.scores
        d = conformal.decide(s.p, ctx.state.conformal)
        action = np.select([d == "review", d == "fraud"], [REVIEW, DECLINE], APPROVE).astype(np.int8)
        return Decision(action, s.p)


class OODReview(Policy):
    name = "ood_review"
    needs_ood = True

    def decide(self, ctx):
        s = ctx.scores
        action = np.where(s.is_ood, REVIEW, self._threshold(s.p, ctx.state.threshold)).astype(np.int8)
        return Decision(action, s.ood_score)


class EnsembleDisagreement(Policy):
    name = "ensemble_disagreement"
    needs_ensemble = True

    def decide(self, ctx):
        s, st = ctx.scores, ctx.state
        action = np.where(s.ens_std >= st.std_cutoff, REVIEW, self._threshold(s.ens_mean, st.ens_threshold))
        return Decision(action.astype(np.int8), s.ens_std)


class RandomAudit(Policy):
    name = "random_audit"

    def decide(self, ctx):
        s = ctx.scores
        base = self._threshold(s.p, ctx.state.threshold)
        rate = min(1.0, ctx.capacity * self.cfg.policy.audit_fill / max(ctx.expected_volume, 1.0))
        action = np.where((base == APPROVE) & (ctx.u_audit < rate), REVIEW, base).astype(np.int8)
        return Decision(action, -ctx.u_audit)


class TargetedAudit(Policy):
    name = "targeted_audit"

    def decide(self, ctx):
        s, st = ctx.scores, ctx.state
        base = self._threshold(s.p, st.threshold)
        action = np.where((base == APPROVE) & (s.p >= st.audit_cutoff), REVIEW, base).astype(np.int8)
        return Decision(action, s.p)


class Hybrid(Policy):
    """See the module docstring. Stateful: remembers the last seven days of priorities for its cutoff."""

    name = "hybrid"
    TIER = 1e6  # value tiers: saving-positive cases, then novelty, then the rest

    def __init__(self, cfg: SimConfig):
        super().__init__(cfg)
        self.needs_ensemble = cfg.policy.hybrid_use_ensemble
        self.needs_ood = cfg.policy.hybrid_fill in ("ood", "ood_near_miss")
        self._history: deque[np.ndarray] = deque(maxlen=7)

    def priority(self, ctx: DayContext) -> tuple[np.ndarray, np.ndarray]:
        s, st = ctx.scores, ctx.state
        fill = self.cfg.policy.hybrid_fill
        decline, approve, review = decision_costs(s.p_cal, self.cfg)
        auto = np.where(decline < approve, DECLINE, APPROVE).astype(np.int8)
        saving = np.minimum(decline, approve) - review
        pri = np.where(saving > 0, 2 * self.TIER + saving, -self.TIER)  # tier 1: review pays in expectation
        open_ = (pri < 0) & (auto == APPROVE)  # tier 2 candidates: approvals the model is not sure enough about
        if fill in ("near_miss", "ood_near_miss"):
            pri = np.where(open_, s.p_cal, pri)  # near misses, by calibrated probability (0..1)
        if fill in ("ood", "ood_near_miss"):
            pri = np.where(open_ & s.is_ood, self.TIER + s.ood_score, pri)  # novelty, above near misses
        if self.needs_ensemble and s.ens_std is not None:
            pri = np.where(open_ & (s.ens_std >= st.std_cutoff) & (pri < self.TIER), self.TIER / 2 + s.ens_std, pri)
        return pri, auto

    def decide(self, ctx):
        pri, auto = self.priority(ctx)
        pol = self.cfg.policy
        budget = pol.hybrid_target_fill * ctx.capacity
        explore = pol.hybrid_explore_share * budget
        main = budget - explore
        if self._history:
            past = np.concatenate(list(self._history))
            per_day = len(past) / len(self._history)
            k = int(round(main * len(past) / max(per_day, 1)))  # main reviews/day over the remembered days
            eligible = np.sort(past[past > -self.TIER])[::-1]
            cutoff = eligible[k - 1] if 0 < k <= len(eligible) else (eligible[-1] if len(eligible) else np.inf)
        else:  # day 0: no history yet; review only cases with a positive expected saving
            cutoff = self.TIER
        self._history.append(pri)
        review = (pri >= cutoff) & (pri > -self.TIER)
        rate = min(1.0, explore / max(ctx.expected_volume, 1.0))
        review |= (auto == APPROVE) & (ctx.u_audit < rate)
        action = np.where(review, REVIEW, auto).astype(np.int8)
        fallback = auto if pol.hybrid_overflow_auto else None
        priority = np.where(pri > -self.TIER, pri, -1.0 - ctx.u_audit)
        return Decision(action, priority, fallback)


REGISTRY = {c.name: c for c in (StaticThreshold, CostThreshold, ReviewBand, Abstention, Conformal, OODReview,
                                EnsembleDisagreement, RandomAudit, TargetedAudit, Hybrid)}


def make(name: str, cfg: SimConfig) -> Policy:
    if name not in REGISTRY:
        raise ValueError(f"unknown policy {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name](cfg)
