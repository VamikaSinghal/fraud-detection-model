"""Pure functions for the defense ablation: compose a block / review / allow decision from scores, count outcomes,
cost them with imperfect analysts, and bootstrap paired differences over test rows.

Nothing here reads files or trains models, so every function can be tested on hand-made arrays
(tests/test_sprint_defenses.py).

Outcome accounting for one transaction with label y:

- blocked:  a fraud is prevented; a legitimate transaction is a false block (cost C_FP).
- allowed:  a fraud is missed (cost C_FN); a legitimate transaction costs nothing.
- reviewed: an analyst decides correctly with probability a. In expectation a reviewed fraud is prevented with
            probability a and missed with probability 1 - a; a reviewed legitimate transaction is falsely blocked with
            probability 1 - a. Every review also costs c_r, whatever its outcome.

So with counts B1, R1, A1 (frauds blocked / reviewed / allowed) and B0, R0 (legitimate blocked / reviewed):

    missed        = A1 + (1 - a) R1
    prevented     = B1 + a R1
    legit_blocked = B0 + (1 - a) R0
    cost          = C_FN missed + C_FP legit_blocked + c_r (R0 + R1)

Costs are expected values, so no Monte-Carlo noise is added for the analysts; the only randomness in an interval is
the resampling of test rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fraud_detection import calibration, config, conformal, thresholds
from fraud_detection.evaluate import tune_threshold

ALLOW, REVIEW, BLOCK = 0, 1, 2
C_FN, C_FP = config.COST_FALSE_NEGATIVE, config.COST_FALSE_POSITIVE
A_DEFAULT = 0.95
CR_DEFAULT = 0.25
BUDGET = 0.005  # review budget used by calibration.main and conformal.main
STD_HIGH = 0.10  # api.STD_HIGH: ensemble std at which the API reports evasion_risk "high"
COUNT_NAMES = ("B1", "R1", "A1", "B0", "R0")


# ------------------------------------------------------------------------------------------ decision rules
def two_way(p: np.ndarray, t: float) -> np.ndarray:
    return np.where(p >= t, BLOCK, ALLOW).astype(np.int8)


def three_way(p: np.ndarray, t: float, band) -> np.ndarray:
    """calibration.decide with integer codes: review inside [lo, hi), block at or above t elsewhere."""
    lo, hi = band
    review = (p >= lo) & (p < hi)
    return np.where(review, REVIEW, np.where(p >= t, BLOCK, ALLOW)).astype(np.int8)


def route(dec: np.ndarray, flag: np.ndarray, only_allowed: bool = False) -> np.ndarray:
    """Send flagged rows to review, overriding the automatic decision (predict.score does this for OOD rows).
    With `only_allowed`, only rows that would have been allowed are escalated; blocks stand."""
    out = dec.copy()
    m = flag & (dec == ALLOW) if only_allowed else flag
    out[m] = REVIEW
    return out


def cap(dec: np.ndarray, p_raw: np.ndarray, seg_thr: np.ndarray, demote_to: int) -> np.ndarray:
    """Segment-capped thresholds: a block below its segment's raised threshold is demoted (to allow in a two-way
    rule, to review when a review band exists: raising the block threshold widens the band)."""
    out = dec.copy()
    out[(dec == BLOCK) & (p_raw < seg_thr)] = demote_to
    return out


def conformal_ambiguous(p_raw: np.ndarray, q: dict) -> np.ndarray:
    """Conformal prediction set of size 0 or 2 (conformal.decide's 'review')."""
    in_legit, in_fraud = conformal.prediction_sets(p_raw, q)
    return in_legit == in_fraud


def near_threshold(p_val: np.ndarray, p_te: np.ndarray, t: float, n_review_val: int) -> np.ndarray:
    """Score-only placebo router: review the rows whose logit is closest to the threshold's logit, with the distance
    cutoff set on validation so that exactly `n_review_val` validation rows would be reviewed."""
    def d(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        tt = np.clip(t, 1e-12, 1 - 1e-12)
        return np.abs(np.log(p / (1 - p)) - np.log(tt / (1 - tt)))
    if n_review_val <= 0:
        return np.zeros(len(p_te), bool)
    cut = np.sort(d(p_val))[min(n_review_val, len(p_val)) - 1]
    return d(p_te) <= cut


# ------------------------------------------------------------------------------------------ operating points
@dataclass
class Ops:
    """Every operating point of one classifier, chosen on validation only."""
    t1: float  # cost-tuned raw threshold (D1)
    iso: object  # isotonic calibrator (D2)
    t2: float  # Bayes cost threshold on the calibrated probability (D2)
    band: tuple  # review band on the calibrated probability (D3)
    band_raw: tuple  # the same band procedure run on raw scores around t1 (D3 without D2)
    alpha: float  # conformal alpha chosen as conformal.main chooses it (D4)
    q: dict = field(repr=False, default_factory=dict)
    caps: dict = field(default_factory=dict)  # per-type capped-FPR thresholds (D9)


def choose_alpha(p_val: np.ndarray, y_val: np.ndarray, budget: float = BUDGET) -> float:
    """conformal.main's rule: lowest in-sample auto cost among alphas within the review budget on validation."""
    rows = [conformal.evaluate(p_val, y_val, conformal.fit_quantiles(p_val, y_val, a)) for a in conformal.ALPHAS]
    within = [r for r in rows if r["review_rate"] <= budget] or [min(rows, key=lambda r: r["review_rate"])]
    return min(within, key=lambda r: r["auto_cost"])["alpha"]


def band_on(y_val, s_val, t, budget):
    row = calibration.choose_band(calibration.selective_table(y_val, s_val, t), budget)
    return float(row.lo), float(row.hi)


def band_total_cost(y_val, s_val, t, a: float = A_DEFAULT, cr: float = CR_DEFAULT):
    """A proposal, not the deployed rule: the band from calibration.selective_table's own candidate grid that minimises
    the validation cost of the whole decision, review included (analyst accuracy a, review cost cr). The deployed
    choose_band minimises the cost of the automatic decisions only, treating review as free and perfect (AUD-36), so
    it widens the band until the budget binds. The no-band option (lo = hi = t) is in the grid."""
    tab = calibration.selective_table(y_val, s_val, t)
    n = len(y_val)
    R1 = tab.frauds_in_review
    R0 = tab.review_rate * n - R1
    cost = C_FN * (tab.auto_fn + (1 - a) * R1) + C_FP * (tab.auto_fp + (1 - a) * R0) + cr * (R0 + R1)
    row = tab.loc[cost.idxmin()]
    return float(row.lo), float(row.hi)


def fit_ops(p_val: np.ndarray, y_val: np.ndarray, val_df: pd.DataFrame | None, budget: float = BUDGET) -> Ops:
    t1 = tune_threshold(y_val, p_val)[0]
    iso = calibration.fit_calibrator(p_val, y_val)
    t2 = calibration.cost_threshold()
    pc = iso.predict(p_val)
    alpha = choose_alpha(p_val, y_val, budget)
    caps = {}
    if val_df is not None:
        caps = thresholds.policies(val_df, p_val, "type")["capped_fpr"]
    return Ops(t1=float(t1), iso=iso, t2=t2, band=band_on(y_val, pc, t2, budget),
               band_raw=band_on(y_val, p_val, t1, budget), alpha=alpha,
               q=conformal.fit_quantiles(p_val, y_val, alpha), caps=caps)


def seg_thresholds(caps: dict, types: np.ndarray, default: float) -> np.ndarray:
    """Per-row cap threshold; a type validation never saw gets `default` (the global threshold), not 1.0, which
    would make it impossible to flag (docs/fairness_deep_audit.md FAIR-02; no effect on the shipped split, where
    all five types are in validation)."""
    return np.array([caps.get(g, default) for g in types], dtype=float)


def compose(p_raw: np.ndarray, ops: Ops, *, threshold: str = "D2", band: bool = True, conformal_router: bool = False,
            ens_std: np.ndarray | None = None, ood_flag: np.ndarray | None = None, ood_only_allowed: bool = False,
            types: np.ndarray | None = None, std_high: float = STD_HIGH) -> np.ndarray:
    """One system = one classifier's score plus a chosen subset of decision-time defenses.

    threshold: "0.5" (no D1), "D1" (cost-tuned raw threshold) or "D2" (isotonic + Bayes threshold).
    band: D3, the review band, on whichever scale the threshold uses. Routers (D4 conformal, D5 ensemble std, D6 OOD)
    send their flagged rows to review. `types` switches on D9, segment-capped thresholds."""
    if threshold == "0.5":
        dec = two_way(p_raw, 0.5)
    elif threshold == "D1":
        dec = three_way(p_raw, ops.t1, ops.band_raw) if band else two_way(p_raw, ops.t1)
    elif threshold == "D2":
        pc = ops.iso.predict(p_raw)
        dec = three_way(pc, ops.t2, ops.band) if band else two_way(pc, ops.t2)
    else:
        raise ValueError(threshold)
    if conformal_router:
        dec = route(dec, conformal_ambiguous(p_raw, ops.q))
    if ens_std is not None:
        dec = route(dec, ens_std >= std_high)
    if ood_flag is not None:
        dec = route(dec, ood_flag, only_allowed=ood_only_allowed)
    if types is not None:
        has_band = band and threshold != "0.5"
        dec = cap(dec, p_raw, seg_thresholds(ops.caps, types, ops.t1), REVIEW if has_band else ALLOW)
    return dec


# ------------------------------------------------------------------------------------------ counting and costing
def indicators(dec: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(n, 5) 0/1 matrix: blocked/reviewed/allowed fraud, blocked/reviewed legit."""
    f, g = y == 1, y == 0
    return np.column_stack([f & (dec == BLOCK), f & (dec == REVIEW), f & (dec == ALLOW),
                            g & (dec == BLOCK), g & (dec == REVIEW)]).astype(np.float32)


def counts(dec: np.ndarray, y: np.ndarray) -> np.ndarray:
    return indicators(dec, y).sum(0)


def metrics(c: np.ndarray, a: float = A_DEFAULT, cr: float = CR_DEFAULT) -> dict[str, np.ndarray]:
    """Metrics from counts; `c` has the five counts on its last axis (any leading shape)."""
    B1, R1, A1, B0, R0 = (c[..., i] for i in range(5))
    missed = A1 + (1 - a) * R1
    legit_blocked = B0 + (1 - a) * R0
    n_fraud = B1 + R1 + A1
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"fraud_prevented": B1 + a * R1, "fraud_missed": missed, "legit_blocked": legit_blocked,
                "review_volume": R0 + R1, "frauds_blocked": B1, "frauds_reviewed": R1, "frauds_allowed": A1,
                "cost": C_FN * missed + C_FP * legit_blocked + cr * (R0 + R1),
                "cost_no_review_charge": C_FN * missed + C_FP * legit_blocked,
                "auto_block_recall": B1 / n_fraud, "prevented_share": (B1 + a * R1) / n_fraud}


def poisson_weights(n: int, n_boot: int, seed: int, chunk: int = 250):
    """Yield (chunk, n) float32 Poisson(1) weight blocks; the same seed gives the same weights for every system, which
    makes the comparison paired."""
    rng = np.random.default_rng(seed)
    done = 0
    while done < n_boot:
        k = min(chunk, n_boot - done)
        yield rng.poisson(1.0, size=(k, n)).astype(np.float32)
        done += k


def bootstrap_counts(decisions: dict[str, np.ndarray], y: np.ndarray, n_boot: int = 2000,
                     seed: int = 20261128) -> dict[str, np.ndarray]:
    """Paired Poisson bootstrap over test rows: (n_boot, 5) counts per system, all systems on the same weights."""
    inds = {k: indicators(d, y) for k, d in decisions.items()}
    active = np.zeros(len(y), bool)
    for m in inds.values():
        active |= m.any(1)
    sub = np.flatnonzero(active)
    out = {k: [] for k in decisions}
    for W in poisson_weights(len(y), n_boot, seed):
        Ws = W[:, sub]
        for k, m in inds.items():
            out[k].append(Ws @ m[sub])
    return {k: np.vstack(v) for k, v in out.items()}


def ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    lo, hi = np.nanpercentile(x, [50 * (1 - level), 50 * (1 + level)])
    return float(lo), float(hi)


def boot_p(delta: np.ndarray) -> float:
    """Two-sided bootstrap p-value for 'the paired difference is zero'. Identical systems give 1."""
    d = delta[~np.isnan(delta)]
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def break_even_review_cost(c_sys: np.ndarray, c_ref: np.ndarray, a: float = A_DEFAULT) -> np.ndarray:
    """Review cost c_r at which a system and its reference cost the same (cost is linear in c_r). Positive when the
    system saves money before review is charged and reviews more; NaN when review volumes are equal."""
    d0 = metrics(c_sys, a, 0.0)["cost"] - metrics(c_ref, a, 0.0)["cost"]
    dr = metrics(c_sys, a, 0.0)["review_volume"] - metrics(c_ref, a, 0.0)["review_volume"]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(dr != 0, -d0 / dr, np.nan)
