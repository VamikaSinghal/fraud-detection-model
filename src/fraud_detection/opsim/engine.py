"""The day loop: one policy, one scenario, one seed.

`prepare` builds what every policy in a (scenario, seed) shares: the legitimate stream and its features, each
transaction's random "fate" draws (reviewer coin, chargeback report and delay, churn coin, sampling coins), the
deployment model state and the deployment scores of every legitimate transaction. `simulate` then runs one policy:

for each day d
  1. legitimate transactions of customers who have not churned; fraud attempts from every archetype and novel wave
     (their history features computed against everything earlier in the month)
  2. scores under the policy's current model; the policy decides approve / decline / review
  3. automatic decisions take effect at once; review cases join the queue in their arrival hour, and the team works
     the queue hour by hour (shift, capacity, fatigue, deadlines)
  4. every transaction resolved today updates the fraudsters (what got through), the customers (declines and holds
     can make them leave from tomorrow), and the label log (labels scheduled with their arrival times)
  5. post-hoc audits, label-free monitoring
  6. at the end of the day, retraining if scheduled, from the labels that have arrived by then
after the last day, the team keeps working (no new arrivals) until every held case is resolved, so every
transaction ends in exactly one outcome.

Simplifications: decisions are taken in a daily batch, so a customer who churns today still makes today's later
transactions; history features are computed as if churned customers' transactions still happened (their share of
any destination's history is tiny); fraud victims are not modelled as customers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fraud_detection.opsim import labels as lab
from fraud_detection.opsim import metrics
from fraud_detection.opsim import policies as pol
from fraud_detection.opsim.config import MONTH_DAYS, MONTH_HOURS, SimConfig
from fraud_detection.opsim.fraudsters import FraudPopulation, base_daily_frauds, n_rows
from fraud_detection.opsim.models import ModelState, Reference, Scores, initial_state, ood_flags, retrain, score
from fraud_detection.opsim.monitoring import Monitor
from fraud_detection.opsim.reviewers import (
    OVERFLOW_APPROVE,
    OVERFLOW_DECLINE,
    REVIEW_APPROVE,
    REVIEW_DECLINE,
    Resolution,
    ReviewTeam,
)
from fraud_detection.opsim.traffic import LegitStream, build_legit, fast_matrix, fraud_history_fast

# transaction outcomes
AUTO_APPROVE, AUTO_DECLINE, OUT_REVIEW_APPROVE, OUT_REVIEW_DECLINE, OUT_OVERFLOW_APPROVE, OUT_OVERFLOW_DECLINE, \
    SKIPPED = range(7)
OUTCOME_NAMES = ("auto_approve", "auto_decline", "review_approve", "review_decline", "overflow_approve",
                 "overflow_decline", "skipped")
APPROVED = (AUTO_APPROVE, OUT_REVIEW_APPROVE, OUT_OVERFLOW_APPROVE)
DECLINED = (AUTO_DECLINE, OUT_REVIEW_DECLINE, OUT_OVERFLOW_DECLINE)
HELD = (OUT_REVIEW_APPROVE, OUT_REVIEW_DECLINE, OUT_OVERFLOW_APPROVE, OUT_OVERFLOW_DECLINE)
_RES_TO_OUT = {REVIEW_APPROVE: OUT_REVIEW_APPROVE, REVIEW_DECLINE: OUT_REVIEW_DECLINE,
               OVERFLOW_APPROVE: OUT_OVERFLOW_APPROVE, OVERFLOW_DECLINE: OUT_OVERFLOW_DECLINE}
FATE = ("u_review", "u_report", "z_delay", "u_churn", "u_sample", "u_qa", "u_flip", "u_implicit", "u_auditor")
F = {k: i for i, k in enumerate(FATE)}


def fate_draws(rng: np.random.Generator, n: int) -> np.ndarray:
    out = rng.random((n, len(FATE)))
    out[:, F["z_delay"]] = rng.standard_normal(n)
    return out


@dataclass
class Shared:
    """Policy-independent inputs for one (scenario, seed)."""

    cfg: SimConfig
    seed: int
    legit: LegitStream
    fate: np.ndarray
    state0: ModelState
    base: Scores
    ood: tuple[np.ndarray, np.ndarray]
    prepare_seconds: float = 0.0


def prepare(cfg: SimConfig, ref: Reference, seed: int, policy_names) -> Shared:
    t0 = time.time()
    need_ens = any(pol.make(p, cfg).needs_ensemble for p in policy_names)
    legit = build_legit(cfg, ref.best, seed)
    fate = fate_draws(np.random.default_rng([seed, 6]), len(legit))
    state0 = initial_state(ref, cfg, need_ens)
    ood = ood_flags(state0, legit.X, ref.columns)
    base = score(state0, legit.X, ref.columns, need_ens, ood_cache=ood)
    return Shared(cfg, seed, legit, fate, state0, base, ood, time.time() - t0)


@dataclass
class RunResult:
    policy: str
    seed: int
    summary: dict
    daily: pd.DataFrame
    events: list[dict]
    tx: dict = field(default_factory=dict)  # per-transaction arrays (kept for tests and validation)


class _FraudLog:
    """Growable per-transaction arrays for the fraud rows of one run."""

    COLS = {"t": float, "day": np.int32, "amount": float, "strategy_idx": np.int16, "novel": bool, "probe": bool,
            "outcome": np.int8, "resolve_time": float, "wait": float, "p": np.float32, "action": np.int8}

    def __init__(self, n0: int = 1024):
        self.n = 0
        self.a = {k: np.zeros(n0, dtype=v) for k, v in self.COLS.items()}
        self.a["outcome"][:] = -1
        self.source: list[np.ndarray] = []
        self.strategy: list[np.ndarray] = []
        self.X: list[np.ndarray] = []
        self.fate: list[np.ndarray] = []

    def append(self, fr: dict, t: np.ndarray, day: int, X: np.ndarray, fate: np.ndarray) -> np.ndarray:
        k = n_rows(fr)
        while self.n + k > len(self.a["t"]):
            for key, arr in self.a.items():
                ext = np.zeros(len(arr), dtype=arr.dtype)
                if key == "outcome":
                    ext[:] = -1
                self.a[key] = np.concatenate([arr, ext])
        s = slice(self.n, self.n + k)
        self.a["t"][s], self.a["day"][s], self.a["amount"][s] = t, day, fr["amount"]
        self.a["strategy_idx"][s] = fr["strategy_idx"]
        self.a["novel"][s], self.a["probe"][s] = fr["novel"], fr["probe"]
        self.source.append(fr["source"]); self.strategy.append(fr["strategy"])
        self.X.append(X); self.fate.append(fate)
        idx = np.arange(self.n, self.n + k)
        self.n += k
        return idx

    def arrays(self) -> dict:
        out = {k: v[: self.n] for k, v in self.a.items()}
        out["source"] = np.concatenate(self.source) if self.source else np.zeros(0, object)
        out["strategy"] = np.concatenate(self.strategy) if self.strategy else np.zeros(0, object)
        return out

    def matrix(self) -> np.ndarray:
        return np.vstack(self.X) if self.X else np.zeros((0, 0))

    def fate_matrix(self) -> np.ndarray:
        return np.vstack(self.fate) if self.fate else np.zeros((0, len(FATE)))


def simulate(shared: Shared, ref: Reference, policy_name: str, keep_tx: bool = False) -> RunResult:
    t_start = time.time()
    cfg, seed, L = shared.cfg, shared.seed, shared.legit
    policy = pol.make(policy_name, cfg)
    need_ens, need_ood = policy.needs_ensemble, policy.needs_ood
    N = len(L)
    cols = ref.columns
    cap = cfg.capacity_per_day()
    reg = lab.resolve(cfg.labels)
    team = ReviewTeam(cfg.review, cap)
    store = lab.LabelStore()
    pop = FraudPopulation(cfg, seed)
    mon = Monitor(cfg.monitor, ref.feature_reference, cols)
    expected_volume = cfg.legit_per_day() + base_daily_frauds(cfg)
    state = shared.state0

    outL = np.full(N, -1, np.int8)
    waitL, resL = np.zeros(N), np.full(N, np.nan)
    pL, actL = np.full(N, np.nan, np.float32), np.full(N, -1, np.int8)
    FL = _FraudLog()
    churned = np.zeros(L.n_customers, bool)
    churn_day = np.full(L.n_customers, -1, np.int32)
    month_book: dict[int, dict] = {}  # this run's fraud rows by month and account, for history features
    day_log: list[dict] = []
    events: list[dict] = []
    audit_labels = np.zeros(cfg.days + 1, int)
    last_retrain = 0

    def fate_of(refs: np.ndarray, fraud_fate: np.ndarray) -> np.ndarray:
        out = np.empty((len(refs), len(FATE)))
        lm = refs < N
        out[lm] = shared.fate[refs[lm]]
        if (~lm).any():
            out[~lm] = fraud_fate[refs[~lm] - N]
        return out

    def finalize(refs, codes, times, waits, fraud_fate, observe: bool):
        """Record final outcomes; update fraudsters, churn and labels."""
        if len(refs) == 0:
            return
        lm = refs < N
        outL[refs[lm]], resL[refs[lm]], waitL[refs[lm]] = codes[lm], times[lm], waits[lm]
        fi = refs[~lm] - N
        FL.a["outcome"][fi], FL.a["resolve_time"][fi], FL.a["wait"][fi] = codes[~lm], times[~lm], waits[~lm]
        fraud = ~lm
        fate = fate_of(refs, fraud_fate)
        approved, declined, held = np.isin(codes, APPROVED), np.isin(codes, DECLINED), np.isin(codes, HELD)
        if observe and fraud.any():
            src = np.concatenate(FL.source)[fi]
            pop.observe(src, FL.a["strategy_idx"][fi], approved[fraud])
        # churn: one coin per legitimate transaction, effective from the next day
        if lm.any():
            c = cfg.costs
            p_churn = np.where(declined, c.churn_decline, np.where(held, c.churn_hold, 0.0))[lm]
            cust = L.customer[refs[lm]]
            hit = (fate[lm, F["u_churn"]] < p_churn) & ~churned[cust]
            churned[cust[hit]] = True
            churn_day[cust[hit]] = (times[lm][hit] // 24).astype(np.int32) + 1
        t_event = np.empty(len(refs))
        t_event[lm] = L.t[refs[lm]]
        t_event[~lm] = FL.a["t"][fi]
        _schedule_labels(store, reg, cfg, refs, codes, times, t_event, fraud, fate)

    for d in range(cfg.days):
        m = d // MONTH_DAYS
        sl = L.day_slice(d)
        idx = np.arange(sl.start, sl.stop)
        active = ~churned[L.customer[idx]]
        outL[idx[~active]] = SKIPPED
        idx = idx[active]

        fr = pop.generate(d)
        frng = np.random.default_rng([seed, 4, d])
        ffate_day = fate_draws(frng, n_rows(fr))
        if n_rows(fr):
            fr = fraud_history_fast(fr, L.month_index[m], month_book.setdefault(m, {}))
            Xf = fast_matrix(cols, fr)
        else:
            Xf = np.zeros((0, len(cols)))
        tf = m * MONTH_HOURS + fr["step"].astype(float)
        fidx = FL.append(fr, tf, d, Xf, ffate_day)
        frefs = N + fidx
        fraud_fate = FL.fate_matrix()

        if state.version == 0:
            sL = shared.base.take(idx)
        else:
            sL = score(state, L.X[idx], cols, need_ens, ood_cache=(shared.ood[0][idx], shared.ood[1][idx]))
        sF = score(state, Xf, cols, need_ens, need_ood=need_ood)
        S = Scores.concat([sL, sF])
        refs = np.concatenate([idx, frefs]).astype(np.int64)
        t = np.concatenate([L.t[idx].astype(float), tf])
        is_fraud = np.concatenate([np.zeros(len(idx), bool), np.ones(len(fidx), bool)])
        fate = np.vstack([shared.fate[idx], ffate_day])
        ctx = pol.DayContext(d, S, state, cfg, cap, expected_volume, fate[:, F["u_sample"]])
        dec = policy.decide(ctx)
        pL[idx], actL[idx] = S.p[: len(idx)], dec.action[: len(idx)]
        FL.a["p"][fidx], FL.a["action"][fidx] = S.p[len(idx):], dec.action[len(idx):]

        auto = dec.action != pol.REVIEW
        codes = np.where(dec.action == pol.DECLINE, AUTO_DECLINE, AUTO_APPROVE).astype(np.int8)
        finalize(refs[auto], codes[auto], t[auto], np.zeros(auto.sum()), fraud_fate, observe=True)

        rev = np.where(~auto)[0]
        hours = (t[rev] - 24 * d).astype(int)
        fb = None if dec.fallback is None else dec.fallback[rev]
        resolved = []
        for h in range(24):
            hm = hours == h
            if hm.any():
                team.submit(refs[rev[hm]], t[rev[hm]], dec.priority[rev[hm]], is_fraud[rev[hm]],
                            fate[rev[hm], F["u_review"]], None if fb is None else fb[hm])
            resolved.append(team.run_hour(24 * d + h))
        r = _cat(resolved)
        finalize(r.ref, np.array([_RES_TO_OUT[k] for k in r.kind], np.int8), r.time, r.wait, fraud_fate,
                 observe=True)

        n_audit = _post_hoc_audit(store, reg, refs, t, codes, auto, is_fraud, S.p, fate, d)
        audit_labels[d] = n_audit
        mrec = mon.check(np.vstack([L.X[idx], Xf]), S.p, state.score_reference)
        day_log.append({"day": d, "model_version": state.version, "queue_end": len(team), **mrec,
                        "fraud_attempts": len(fidx), "weights": pop.strategy_weights() if d % 7 == 6 else None})

        nxt = d + 1
        due = False
        if cfg.retrain.mode == "periodic":
            due = nxt >= cfg.retrain.first_day and (nxt - cfg.retrain.first_day) % cfg.retrain.every_days == 0
        elif cfg.retrain.mode == "on_alarm":
            due = mrec["verdict"] == "alert" and nxt - last_retrain >= cfg.retrain.cooldown_days
        if due and nxt < cfg.days:
            T = 24.0 * nxt
            avail = store.available(T)
            if len(avail) and (avail["event_time"] > T).any():
                raise AssertionError("retraining would see a label for a transaction from the future")
            r_refs = avail["ref"].to_numpy()
            y_fb = avail["label"].to_numpy().astype(int)
            X_fb = _rows(L.X, FL.matrix(), r_refs, N)
            state = retrain(ref, cfg, state, X_fb, y_fb, nxt, seed, need_ens)
            last_retrain = nxt
            events.append({"kind": "retrain", "day": nxt, "version": state.version, "labels": int(len(y_fb)),
                           "fraud_labels": int(y_fb.sum()), "max_label_arrival": float(avail["arrival"].max())
                           if len(avail) else None, "T": T,
                           "sources": avail["source"].value_counts().to_dict() if len(avail) else {}})

    # run-off: no new arrivals; the team works until every held case is resolved
    h = 24 * cfg.days
    fraud_fate = FL.fate_matrix()
    while len(team):
        r = team.run_hour(h)
        finalize(r.ref, np.array([_RES_TO_OUT[k] for k in r.kind], np.int8), r.time, r.wait, fraud_fate,
                 observe=False)
        h += 1

    fa = FL.arrays()
    tx = {"legit": {"outcome": outL, "wait": waitL, "resolve_time": resL, "p": pL, "action": actL, "t": L.t,
                    "day": L.day, "customer": L.customer, "amount": L.amount},
          "fraud": fa, "labels": store.frame(), "churn_day": churn_day, "audit_labels": audit_labels,
          "reviewed_by_day": team.reviewed_by_day, "capacity": cap, "max_queue": team.max_queue}
    daily = metrics.daily_table(cfg, tx, day_log)
    summary = metrics.summarize(cfg, tx, daily, events, pop)
    summary.update({"policy": policy_name, "seed": seed, "wall_seconds": time.time() - t_start})
    return RunResult(policy_name, seed, summary, daily, events, tx if keep_tx else {})


def _cat(parts: list[Resolution]) -> Resolution:
    parts = [p for p in parts if len(p.ref)]
    if not parts:
        return Resolution.empty()
    return Resolution(*(np.concatenate([getattr(p, k) for p in parts]) for k in ("ref", "kind", "time", "wait",
                                                                                   "fatigue")))


def _rows(XL: np.ndarray, XF: np.ndarray, refs: np.ndarray, N: int) -> np.ndarray:
    out = np.empty((len(refs), XL.shape[1]))
    lm = refs < N
    out[lm] = XL[refs[lm]]
    if (~lm).any():
        out[~lm] = XF[refs[~lm] - N]
    return out


def _schedule_labels(store: lab.LabelStore, reg: lab.Regime, cfg: SimConfig, refs, codes, times, t_event, fraud,
                     fate) -> None:
    """Every label the regime produces for transactions resolved now, each with its arrival time."""
    approved, declined = np.isin(codes, APPROVED), np.isin(codes, DECLINED)
    reviewed = np.isin(codes, (OUT_REVIEW_APPROVE, OUT_REVIEW_DECLINE))
    u = fate

    def add(mask, label, arrival, source):
        if mask.any():
            y = np.broadcast_to(np.asarray(label, np.int8), mask.shape)[mask]
            y = lab.flip_labels(y, u[mask, F["u_flip"]], reg.flip)
            store.add(refs[mask], y, np.asarray(arrival)[mask], t_event[mask], source)

    if reg.oracle:
        sample = fraud | (u[:, F["u_implicit"]] < reg.implicit_sample)
        if reg.oracle_delayed:
            arr = np.where(fraud, times + lab.chargeback_delay_hours(reg, u[:, F["z_delay"]]),
                           times + reg.maturity_days * 24)
        else:
            arr = times.copy()
        add(sample, fraud.astype(np.int8), arr, "oracle")
        return
    if reg.review:
        add(reviewed, (codes == OUT_REVIEW_DECLINE).astype(np.int8), times + cfg.review.label_delay_hours, "review")
    cb_arr = times + lab.chargeback_delay_hours(reg, u[:, F["z_delay"]])
    reported = np.zeros(len(refs), bool)
    if reg.chargebacks:
        cb = approved & fraud & (u[:, F["u_report"]] < reg.report_prob)
        ff = approved & ~fraud & (u[:, F["u_report"]] < reg.friendly_fraud)
        add(cb, 1, cb_arr, "chargeback")
        add(ff, 1, cb_arr, "friendly")
        reported = cb | ff
    if reg.complaints:
        add(declined & ~fraud & (u[:, F["u_report"]] < reg.complaint_prob), 0, times + lab.COMPLAINT_DELAY_HOURS,
            "complaint")
    if reg.implicit_negatives:
        maturity = times + reg.maturity_days * 24
        early = reported & (cb_arr <= maturity)
        add(approved & ~early & (u[:, F["u_implicit"]] < reg.implicit_sample), 0, maturity, "implicit")


def _post_hoc_audit(store, reg, refs, t, codes, auto, is_fraud, p, fate, d) -> int:
    """Post-hoc QA labels on a share of today's automatic approvals (random or highest-scoring)."""
    if reg.oracle or reg.audit == "none":
        return 0
    cand = np.where(auto & (codes == AUTO_APPROVE))[0]
    if not len(cand):
        return 0
    if reg.audit == "random":
        sel = cand[fate[cand, F["u_qa"]] < reg.audit_share]
    else:
        k = int(round(reg.audit_share * len(cand)))
        sel = cand[np.argsort(-p[cand], kind="stable")[:k]]
    if not len(sel):
        return 0
    u = fate[sel, F["u_auditor"]]
    y = np.where(is_fraud[sel], u < reg.audit_tpr, u < reg.audit_fpr).astype(np.int8)
    y = lab.flip_labels(y, fate[sel, F["u_flip"]], reg.flip)
    arrival = np.full(len(sel), 24.0 * (d + 1) + reg.audit_delay_hours)
    store.add(refs[sel], y, arrival, t[sel], "audit")
    return int(len(sel))
