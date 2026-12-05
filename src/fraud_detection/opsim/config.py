"""Every parameter of the operations simulator, its default, and where the default comes from.

A scenario is a set of overrides on `SimConfig`. Overrides come from TOML tables whose layout mirrors the
dataclasses (`[review] capacity_share = 0.005`, or the dotted form `review.capacity_share = 0.005`). An unknown key
is an error, so a typo cannot silently fall back to a default.

Parameter sources fall into three groups, and `docs/operations_simulation.md` lists which is which:

- measured: read from the saved model bundles or the PaySim-shaped data (thresholds, review band, conformal
  quantiles, OOD cutoff, the 390-frauds-in-300k-rows prevalence, the 31-day month of history);
- repo convention: the 10:1 missed-fraud to false-alarm cost ratio (`config.COST_FALSE_NEGATIVE`) and the 0.5%
  review budget (`calibration.py --review-budget`);
- assumed: everything about people and time (reviewer accuracy and speed, label delays, churn), which no data in
  this repository measures. Assumed values get sensitivity sweeps; none of them is a finding.
"""

from __future__ import annotations

import copy
import tomllib
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

# --------------------------------------------------------------------------- measured constants
MONTH_DAYS = 31  # the PaySim-shaped data covers steps 1..743: one 31-day month of hourly steps
MONTH_HOURS = MONTH_DAYS * 24
LEGIT_PER_MONTH = 299_610  # synth.generate(300_000, 0.0013): 300,000 rows of which 390 fraud
FRAUD_PER_MONTH = 390
SYNTH_MERCHANT_POOL, SYNTH_CUSTOMER_POOL, SYNTH_MULE_POOL = 500, 20_000, 60  # pool sizes inside synth.generate


@dataclass
class TrafficConfig:
    scale: float = 0.5  # share of the PaySim-shaped bank simulated; pools scale with it so features do not shift
    months: int = 2  # horizon, in 31-day months (history features reset monthly, as in the training data)
    scale_pools: bool = True  # shrink destination and mule pools with scale (False: synth's fixed pool sizes)
    txns_per_customer: float = 8.0  # assumed: legit customers make ~8 transactions a month
    customer_activity_shape: float = 0.7  # assumed: gamma shape of per-customer activity (heavy-tailed)


@dataclass
class ArchetypeConfig:
    share: float = 0.2  # share of the base fraud volume
    strategies: dict[str, float] = field(default_factory=lambda: {"classic": 1.0})  # initial strategy mix
    eta: float = 0.0  # learning rate of the multiplicative-weights adaptation (0 = never adapts)
    epsilon: float = 0.05  # floor on every strategy's probability once the archetype adapts (exploration)
    balance_mu: float = 10.0  # victim balance ~ lognormal(mu, sigma); synth's fraud uses (10, 1.6)
    balance_sigma: float = 1.6
    mule_pool: int = 60  # the archetype's own pool of receiving accounts (synth: 60), scaled with traffic
    mule_reuse: float = 0.7  # share of transfers sent to that pool when a strategy uses mules (synth: 0.7)
    burst_shape: float = 0.0  # >0: daily volume is Poisson with a gamma(shape) multiplier (campaigns)
    probe_share: float = 0.0  # share of volume spent on small probes spread over all strategies


@dataclass
class NovelWave:
    """An exogenous new fraud pattern, injected at a known day (concept drift, not adaptation)."""

    strategy: str = "merchant_drain"
    start_day: int = 21
    ramp_days: int = 3
    share: float = 0.15  # added volume, as a share of the base fraud volume
    balance_mu: float = 10.0
    balance_sigma: float = 1.4


@dataclass
class LegitShift:
    """An exogenous change in legitimate behaviour."""

    kind: str = "wallet_drain"  # wallet_drain | amount_scale | transfer_mix
    start_day: int = 31
    ramp_days: int = 1  # drift speed: days from start to full magnitude
    magnitude: float = 0.25  # wallet_drain: share of TRANSFER/CASH_OUT emptying the account (synth: 0.08)
    #                          amount_scale: final multiplier on money; transfer_mix: share of PAYMENT re-typed


@dataclass
class FraudConfig:
    prevalence: float = 1.0  # multiplier on the measured fraud rate (390 per 299,610 legit)
    adaptation: float = 1.0  # multiplier on every archetype's eta
    archetypes: dict[str, ArchetypeConfig] = field(default_factory=dict)  # empty = fraudsters.DEFAULT_ARCHETYPES


@dataclass
class DriftConfig:
    novel: list[NovelWave] = field(default_factory=list)
    legit: list[LegitShift] = field(default_factory=list)
    novel_ramp_days: int | None = None  # drift speed: overrides every novel wave's ramp_days when set
    legit_ramp_days: int | None = None  # drift speed: overrides every legit shift's ramp_days when set

    def novel_waves(self) -> list[NovelWave]:
        return [replace(w, ramp_days=self.novel_ramp_days) if self.novel_ramp_days else w for w in self.novel]

    def legit_shifts(self) -> list[LegitShift]:
        return [replace(s, ramp_days=self.legit_ramp_days) if self.legit_ramp_days else s for s in self.legit]


@dataclass
class ReviewConfig:
    capacity_share: float = 0.005  # repo convention: calibration.py's default review budget (0.5% of traffic)
    shift_start: int = 8  # assumed: reviewers work 08:00-20:00
    shift_hours: int = 12
    headcount: int = 2  # assumed; capacity is spread evenly over the shift and across reviewers
    tpr: float = 0.90  # assumed: P(reviewer declines | fraud), fresh reviewer
    fpr: float = 0.03  # assumed: P(reviewer declines | legit), fresh reviewer
    fatigue_tpr: float = 0.10  # assumed: TPR lost by the last case of a reviewer's full daily load
    fatigue_fpr: float = 0.03  # assumed: FPR gained by the last case of a full daily load
    sla_hours: float = 24.0  # assumed: a held transaction must be resolved within a day
    overflow: str = "approve"  # what happens at SLA expiry: approve | decline | carry
    max_hold_hours: float = 120.0  # carry only: auto-approve after this long in the queue
    queue_order: str = "priority"  # priority (highest risk first) | fifo
    label_delay_hours: float = 24.0  # assumed: case closed and label recorded a day after the decision


@dataclass
class LabelConfig:
    regime: str = "production"  # a preset name from labels.REGIMES; the fields below override it
    review: bool | None = None  # reviewer decisions become labels
    audit: str | None = None  # none | random | targeted: post-hoc QA of auto-approved traffic
    audit_share: float | None = None  # share of auto-approved traffic audited per day
    audit_tpr: float | None = None
    audit_fpr: float | None = None
    audit_delay_hours: float | None = None
    chargebacks: bool | None = None  # victims of approved frauds report them
    report_prob: float | None = None
    chargeback_median_days: float | None = None
    chargeback_sigma: float | None = None
    friendly_fraud: float | None = None  # share of approved legit that is wrongly reported as fraud
    complaints: bool | None = None  # declined legit customers complain, which yields a legit label
    complaint_prob: float | None = None
    implicit_negatives: bool | None = None  # approved and unreported after maturity -> labelled legit
    maturity_days: float | None = None
    implicit_sample: float | None = None  # share of matured approvals kept as training negatives
    oracle: bool | None = None  # every transaction gets its true label
    oracle_delayed: bool | None = None  # oracle labels arrive on the chargeback/maturity schedule
    flip: float | None = None  # extra symmetric label noise on every label


@dataclass
class RetrainConfig:
    mode: str = "periodic"  # periodic | none | on_alarm
    every_days: int = 14
    first_day: int = 14
    cooldown_days: int = 7  # on_alarm: minimum days between retrains
    base_negatives: int = 20_000  # legit rows sampled from the original training split for each refit
    holdout_share: float = 0.25  # share of feedback labels kept out of training for recalibration
    max_iter: int = 200
    learning_rate: float = 0.1
    max_leaf_nodes: int = 31
    max_bins: int = 63  # 63 rather than 255: weighted binning dominates refit time (~1.9s vs ~5.5s per fit)
    ensemble_k: int = 5  # members refitted for the policies that use ensemble disagreement


@dataclass
class CostConfig:
    """Cost model, in units of one false decline. Defaults: repo convention for c_fn/c_fp, assumptions otherwise."""

    c_fn: float = 10.0  # missed fraud (config.COST_FALSE_NEGATIVE)
    c_fp: float = 1.0  # declined legitimate transaction (config.COST_FALSE_POSITIVE)
    c_review: float = 0.25  # assumed: analyst time per reviewed case
    c_hold_hour: float = 0.02  # assumed: per hour a legitimate payment is held (a 24h hold ~ half a decline)
    c_label: float = 0.25  # assumed: per post-hoc audit label
    c_churn: float = 20.0  # assumed: margin lost when a customer leaves
    churn_decline: float = 0.05  # assumed: P(customer leaves | their payment is declined)
    churn_hold: float = 0.005  # assumed: P(customer leaves | their payment is held for review)


@dataclass
class PolicyConfig:
    audit_fill: float = 1.0  # audit policies: expected share of review capacity their audit sample fills
    ensemble_budget: float | None = None  # ensemble policy review share; None = review.capacity_share
    hybrid_target_fill: float = 0.9  # hybrid: share of capacity its daily review cutoff aims at
    hybrid_explore_share: float = 0.0  # hybrid: share of capacity reserved for a random sample of approvals
    hybrid_fill: str = "none"  # hybrid: what fills the budget after positive-saving cases: none | ood | near_miss |
    #                            ood_near_miss. Defaults chosen on development seeds 1000-1001 (see the docs)
    hybrid_use_ensemble: bool = False
    hybrid_overflow_auto: bool = True  # hybrid decides overflow itself instead of queueing it


@dataclass
class MonitorConfig:
    psi_warn: float = 0.10  # monitor.PSI_WARN
    psi_alert: float = 0.25  # monitor.PSI_ALERT
    z_alert: float = 3.0  # monitor.Z_ALERT


@dataclass
class SimConfig:
    traffic: TrafficConfig = field(default_factory=TrafficConfig)
    fraud: FraudConfig = field(default_factory=FraudConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    review: ReviewConfig = field(default_factory=ReviewConfig)
    labels: LabelConfig = field(default_factory=LabelConfig)
    retrain: RetrainConfig = field(default_factory=RetrainConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    monitor: MonitorConfig = field(default_factory=MonitorConfig)

    @property
    def days(self) -> int:
        return self.traffic.months * MONTH_DAYS

    def legit_per_day(self) -> float:
        return LEGIT_PER_MONTH * self.traffic.scale / MONTH_DAYS

    def capacity_per_day(self) -> int:
        return max(1, int(round(self.review.capacity_share * self.legit_per_day())))


VALID = {
    ("review", "overflow"): {"approve", "decline", "carry"},
    ("review", "queue_order"): {"priority", "fifo"},
    ("retrain", "mode"): {"periodic", "none", "on_alarm"},
    ("labels", "audit"): {None, "none", "random", "targeted"},
    ("policy", "hybrid_fill"): {"none", "ood", "near_miss", "ood_near_miss"},
}


# --------------------------------------------------------------------------- overrides
def _build(cls, value: Any, path: str):
    """A flat dataclass (archetype, novel wave, legit shift) from a TOML table, rejecting unknown keys."""
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a table, got {type(value).__name__}")
    unknown = set(value) - {f.name for f in fields(cls)}
    if unknown:
        raise ValueError(f"{path}: unknown key(s) {sorted(unknown)}; known: {sorted(f.name for f in fields(cls))}")
    return cls(**copy.deepcopy(value))


_NESTED = {
    (FraudConfig, "archetypes"): ("dict", ArchetypeConfig),
    (DriftConfig, "novel"): ("list", NovelWave),
    (DriftConfig, "legit"): ("list", LegitShift),
}


def _apply(obj, overrides: dict, path: str):
    """Apply `overrides` (a nested dict) onto dataclass `obj` in place. Lists replace; archetypes merge by name."""
    known = {f.name for f in fields(obj)}
    for k, v in overrides.items():
        if k not in known:
            raise ValueError(f"{path}: unknown key {k!r}; known: {sorted(known)}")
        cur = getattr(obj, k)
        spec = _NESTED.get((type(obj), k))
        if spec is not None and spec[0] == "list":
            if not isinstance(v, list):
                raise ValueError(f"{path}.{k}: expected a list of tables")
            setattr(obj, k, [_build(spec[1], item, f"{path}.{k}[{i}]") for i, item in enumerate(v)])
        elif spec is not None:
            if not isinstance(v, dict):
                raise ValueError(f"{path}.{k}: expected a table of archetypes")
            new = dict(cur)
            for name, item in v.items():
                if not isinstance(item, dict):
                    raise ValueError(f"{path}.{k}.{name}: expected a table")
                new[name] = _apply(copy.deepcopy(new.get(name, ArchetypeConfig())), item, f"{path}.{k}.{name}")
            setattr(obj, k, new)
        elif is_dataclass(cur):
            if not isinstance(v, dict):
                raise ValueError(f"{path}.{k}: expected a table")
            _apply(cur, v, f"{path}.{k}")
        else:
            allowed = VALID.get((path.split(".")[-1], k))
            if allowed is not None and v not in allowed:
                raise ValueError(f"{path}.{k}: {v!r} not in {sorted(map(str, allowed))}")
            setattr(obj, k, copy.deepcopy(v))
    return obj


def set_dotted(d: dict, key: str, value: Any) -> dict:
    """Return a copy of nested dict `d` with `a.b.c` set to `value` (how sensitivity factors are named)."""
    out = copy.deepcopy(d)
    cur = out
    parts = key.split(".")
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = copy.deepcopy(value)
    return out


def get_dotted(d: Any, key: str) -> Any:
    cur = d
    for p in key.split("."):
        cur = cur[p] if isinstance(cur, dict) else getattr(cur, p)
    return cur


def deep_merge(a: dict, b: dict) -> dict:
    """Merge override layers; `strategies` maps and lists are replaced whole, other tables merge."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k != "strategies":
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def make_config(*override_layers: dict) -> SimConfig:
    cfg = SimConfig()
    for layer in override_layers:
        if layer:
            _apply(cfg, layer, "sim")
    validate(cfg)
    return cfg


def validate(cfg: SimConfig) -> None:
    r = cfg.review
    if not 0 < r.capacity_share < 1:
        raise ValueError("review.capacity_share must be in (0, 1)")
    if not (0 <= r.fpr < r.tpr <= 1):
        raise ValueError("review: need 0 <= fpr < tpr <= 1")
    if not 0 <= r.shift_start < 24 or not 1 <= r.shift_hours <= 24:
        raise ValueError("review: shift_start in [0, 24), shift_hours in [1, 24]")
    if r.headcount < 1:
        raise ValueError("review.headcount must be >= 1")
    if cfg.traffic.scale <= 0 or cfg.traffic.months < 1:
        raise ValueError("traffic: scale > 0 and months >= 1")
    if cfg.fraud.prevalence < 0 or cfg.fraud.adaptation < 0:
        raise ValueError("fraud: prevalence and adaptation must be >= 0")
    for k in ("c_fn", "c_fp", "c_review", "c_hold_hour", "c_label", "c_churn"):
        if getattr(cfg.costs, k) < 0:
            raise ValueError(f"costs.{k} must be >= 0")
    if cfg.retrain.mode not in VALID[("retrain", "mode")]:
        raise ValueError(f"retrain.mode {cfg.retrain.mode!r}")
    if cfg.review.overflow not in VALID[("review", "overflow")]:
        raise ValueError(f"review.overflow {cfg.review.overflow!r}")


def to_dict(cfg: SimConfig) -> dict:
    return asdict(cfg)


def load_toml(path: str | Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)
