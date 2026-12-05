"""The decision systems under attack, each answering allow / review / block for a transaction, with the reason.

Every system is a function of a few components computed once per transaction, so an attack can be scored against all
of them at the cost of one feature pass:

| System | What decides |
|---|---|
| `S0_model` | the baseline model at its tuned threshold: block or allow (what the headline recall measures) |
| `S1_hardened` | the adversarially trained model at its own threshold: block or allow |
| `S2_deployed` | what `predict.score` does: calibrated probability, cost threshold and review band, OOD forces review |
| `S2a_as_served` | `S2_deployed` as the API computes it: one request at a time, so every history feature is zero |
| `S3_full_hardened` | everything we have: hardened model, its own calibrator and band (fitted on validation), OOD, |
| | ensemble disagreement >= 0.05 to review, and the 200,000 TRANSFER rule to review |
| `S4_rules` | no model: three rules fixed before any attack was run, each sending to review |
| `S5_proposed` | a defense designed after the first attacks were seen: S3 plus two rules on the origin's outgoing |
| | activity counted in real time (the same hour included): a 3rd TRANSFER/CASH_OUT within 24 hours, or 24-hour |
| | outflow of at least 80% of the starting balance (and at least 10,000), each to review |
| `S5v_velocity` | S5 with the velocity rule only (no 24-hour outflow rule), added after the first full run to |
| | separate the two rules: on clean traffic the outflow rule is what costs review capacity |

The rules in `S4_rules` are the standard ones a fraud team starts with:
- `rule_transfer`: a TRANSFER above 200,000, PaySim's own documented rule;
- `rule_drain`: a TRANSFER or CASH_OUT that moves at least 90% of the balance, if it is at least 10,000;
- `rule_velocity`: a TRANSFER or CASH_OUT to a customer account that received at least 3 transactions in the last 24
  hours. (The first draft forgot the customer condition and reviewed every busy merchant; that was a definition bug,
  fixed before any attack was run.)

S5 is the only system designed with knowledge of the attacks. It is scored against every attack, but only its
results against attackers who re-optimise against it (black-box, white-box, online) say anything about it. Its
false-positive cost cannot be measured on this data, because every origin account here makes exactly one
transaction.

Review is not a catch. A reviewed fraud is caught with the analyst catch rate (`harness.CATCH_RATE`), and a reviewed
fraud that is missed goes through.
"""

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from fraud_detection import config
from fraud_detection.calibration import choose_band, cost_threshold, decide, fit_calibrator, selective_table
from fraud_detection.features import matrix
from fraud_detection.ood import flag as ood_flag
from fraud_detection.redteam.constraints import HISTORY, TRANSFER_RULE_LIMIT

# S5v is appended rather than inserted so every other system keeps its index (it seeds random streams)
SYSTEMS = ("S0_model", "S1_hardened", "S2_deployed", "S2a_as_served", "S3_full_hardened", "S4_rules",
           "S5_proposed", "S5v_velocity")
HARDENED = ("S1_hardened", "S3_full_hardened", "S5_proposed", "S5v_velocity")  # systems scored by the hardened model
RT_GATES = {"S5v_velocity": ("rt_velocity",), "S5_proposed": ("rt_velocity", "rt_drain")}
STD_REVIEW = 0.05  # api.STD_ELEVATED
REVIEW_BUDGET = 0.005  # calibration.py default
RAW = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
       "newbalanceDest", *HISTORY]
REALTIME = ("rt_orig_txns_24h", "rt_orig_amount_24h")
DRAIN_SHARE, DRAIN_MIN, VELOCITY_24H = 0.9, 10_000.0, 3
RT_COUNT, RT_DRAIN_SHARE = 3, 0.8  # proposed real-time origin rules (S5)
RT_WINDOW_H = 24  # the window the real-time rules count over (the `rt_orig_*_24h` columns)


@dataclass
class Stack:
    best: dict
    hardened: dict
    ensemble: dict | None
    hard_calibrator: object
    hard_band: tuple[float, float]
    cost_t: float

    def describe(self) -> dict:
        return {"best_model": self.best["name"], "best_threshold": float(self.best["threshold"]),
                "review_band": [float(x) for x in self.best["review_band"]],
                "cost_threshold": float(self.cost_t), "ood_cutoff": float(self.best["ood"]["cutoff"]),
                "hardened_threshold": float(self.hardened["threshold"]),
                "hardened_review_band": [float(x) for x in self.hard_band],
                "ensemble_members": len(self.ensemble["members"]) if self.ensemble else 0,
                "ensemble_review_std": STD_REVIEW,
                "model_gate": {"S2_deployed": model_gate(self.best["calibrator"], self.cost_t,
                                                         self.best["review_band"]),
                               "S3_full_hardened": model_gate(self.hard_calibrator, self.cost_t, self.hard_band)}}


def model_gate(cal, t: float, band) -> dict:
    """Where a calibrated model gate lets a raw score through: the highest raw score it allows, and the widest range
    of allowed raw scores that the calibrator maps to one value (an isotonic calibrator is flat over long stretches,
    and every raw score in a flat stretch gets the same decision)."""
    g = np.linspace(0.0, 1.0, 200_001)
    c = np.asarray(cal.predict(g), float)
    allow = _three_way(c, t, band) == "allow"
    if not allow.any():
        return {"max_allowed_raw": None, "flat_from_raw": None, "flat_to_raw": None, "flat_value": None}
    ga, ca = g[allow], c[allow]
    vals, counts = np.unique(ca, return_counts=True)
    v = float(vals[counts.argmax()])
    same = ga[ca == v]
    return {"max_allowed_raw": float(ga.max()), "flat_from_raw": float(same.min()), "flat_to_raw": float(same.max()),
            "flat_value": v}


def load_stack(models_dir=None, val: pd.DataFrame | None = None) -> Stack:
    """Load the saved bundles and fit the hardened model's calibrator and review band on validation, the same way
    `calibration.py` does for the baseline (the hardened bundle has none of its own)."""
    models_dir = models_dir or config.MODELS_DIR
    best = joblib.load(models_dir / "best.joblib")
    hardened = joblib.load(models_dir / "hardened.joblib")
    ens_path = models_dir / "ensemble.joblib"
    ensemble = joblib.load(ens_path) if ens_path.exists() else None
    if val is None:
        val = pd.read_parquet(config.PROCESSED_DIR / "val.parquet")
    y_val = val[config.TARGET].to_numpy()
    p_val = hardened["model"].predict_proba(matrix(hardened, val))[:, 1]
    cal = fit_calibrator(p_val, y_val)
    t = best.get("cost_threshold", cost_threshold())
    band = choose_band(selective_table(y_val, cal.predict(p_val), t), REVIEW_BUDGET)
    return Stack(best, hardened, ensemble, cal, (float(band.lo), float(band.hi)), float(t))


def as_served(X: pd.DataFrame) -> pd.DataFrame:
    """What the API's feature pass produces for a lone request: no account history (audit AUD-25)."""
    Xa = X.copy()
    for c in HISTORY:
        if c in Xa:
            Xa[c] = 0.0
    if "destIsNew" in Xa:
        Xa["destIsNew"] = 1.0
    return Xa


def components_from_matrix(stack: Stack, X: pd.DataFrame) -> pd.DataFrame:
    """Every quantity any system decides on, for an engineered matrix aligned to the baseline's columns."""
    b, h = stack.best, stack.hardened
    c = pd.DataFrame(index=X.index)
    c["p_best"] = b["model"].predict_proba(X)[:, 1]
    c["cal_best"] = b["calibrator"].predict(c["p_best"].to_numpy())
    c["ood_score"], c["is_ood"] = ood_flag(b, X)
    Xh = X.reindex(columns=h["columns"], fill_value=0)
    c["p_hard"] = h["model"].predict_proba(Xh)[:, 1]
    c["cal_hard"] = stack.hard_calibrator.predict(c["p_hard"].to_numpy())
    if stack.ensemble is not None:
        Xe = X.reindex(columns=stack.ensemble["columns"], fill_value=0)
        P = np.column_stack([m.predict_proba(Xe)[:, 1] for m in stack.ensemble["members"]])
        c["ens_std"] = P.std(1)
    else:
        c["ens_std"] = 0.0
    Xa = as_served(X)
    c["p_api"] = b["model"].predict_proba(Xa)[:, 1]
    c["cal_api"] = b["calibrator"].predict(c["p_api"].to_numpy())
    _, c["is_ood_api"] = ood_flag(b, Xa)
    theft = (X.get("type_TRANSFER", 0) == 1) | (X.get("type_CASH_OUT", 0) == 1)
    c["rule_transfer"] = (X.get("type_TRANSFER", 0) == 1) & (X["amount"] > TRANSFER_RULE_LIMIT)
    c["rule_drain"] = theft & (X["amount"] >= DRAIN_SHARE * X["oldbalanceOrg"]) & (X["amount"] >= DRAIN_MIN)
    customer = X.get("destIsMerchant", 0) == 0
    c["rule_velocity"] = theft & customer & (X["dest_prior_txns_24h"] >= VELOCITY_24H)
    return c


def components(stack: Stack, rows: pd.DataFrame, batch: int = 400_000) -> pd.DataFrame:
    """Components for raw transactions, in batches to bound memory."""
    raw = rows[[c for c in RAW if c in rows.columns]]
    parts = []
    for i in range(0, len(raw), batch):
        part = raw.iloc[i:i + batch]
        c = components_from_matrix(stack, matrix(stack.best, part))
        c.index = part.index
        parts.append(c)
    comp = pd.concat(parts) if parts else pd.DataFrame()
    return add_realtime(comp, rows)


def add_realtime(comp: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """The proposed real-time origin rules (S5), from the `rt_orig_*` columns (zero when absent: in this dataset
    every origin is unique, so ordinary traffic has no earlier outgoing transactions to count)."""
    cnt = rows["rt_orig_txns_24h"].to_numpy(float) if "rt_orig_txns_24h" in rows else np.zeros(len(rows))
    amt_before = rows["rt_orig_amount_24h"].to_numpy(float) if "rt_orig_amount_24h" in rows else np.zeros(len(rows))
    theft = rows["type"].isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    amount = rows["amount"].to_numpy(float)
    start_balance = rows["oldbalanceOrg"].to_numpy(float) + amt_before
    comp["rt_velocity"] = theft & (cnt + 1 >= RT_COUNT)
    comp["rt_drain"] = theft & (amount + amt_before >= RT_DRAIN_SHARE * start_balance) & (amount + amt_before
                                                                                           >= DRAIN_MIN)
    return comp


def _three_way(cal, t, band) -> np.ndarray:
    d = decide(np.asarray(cal), t, band)
    return np.where(d == "fraud", "block", np.where(d == "review", "review", "allow")).astype(object)


def decisions(stack: Stack, comp: pd.DataFrame, system: str) -> tuple[np.ndarray, np.ndarray]:
    """(decision, reason) per row. Decisions are `allow`, `review`, `block`; the reason is the gate that set it."""
    n = len(comp)
    if system == "S0_model":
        blk = comp["p_best"].to_numpy() >= stack.best["threshold"]
        return np.where(blk, "block", "allow").astype(object), np.where(blk, "model", "pass").astype(object)
    if system == "S1_hardened":
        blk = comp["p_hard"].to_numpy() >= stack.hardened["threshold"]
        return np.where(blk, "block", "allow").astype(object), np.where(blk, "model", "pass").astype(object)
    if system in ("S2_deployed", "S2a_as_served"):
        cal, ood = (("cal_best", "is_ood") if system == "S2_deployed" else ("cal_api", "is_ood_api"))
        d = _three_way(comp[cal], stack.cost_t, stack.best["review_band"])
        reason = np.where(d == "allow", "pass", "model").astype(object)
        o = comp[ood].to_numpy(bool)
        d = np.where(o, "review", d).astype(object)  # novelty overrides either automatic decision (predict.score)
        reason = np.where(o, "ood", reason).astype(object)
        return d, reason
    if system == "S3_full_hardened":
        d = _three_way(comp["cal_hard"], stack.cost_t, stack.hard_band)
        reason = np.where(d == "allow", "pass", "model").astype(object)
        o = comp["is_ood"].to_numpy(bool)
        d = np.where(o, "review", d).astype(object)
        reason = np.where(o, "ood", reason).astype(object)
        for gate, mask in (("ensemble", comp["ens_std"].to_numpy() >= STD_REVIEW),
                           ("rule_transfer", comp["rule_transfer"].to_numpy(bool))):
            hit = mask & (d == "allow")
            d = np.where(hit, "review", d).astype(object)
            reason = np.where(hit, gate, reason).astype(object)
        return d, reason
    if system in RT_GATES:  # S3 plus rules on the origin's real-time outgoing activity
        d, reason = decisions(stack, comp, "S3_full_hardened")
        for gate in RT_GATES[system]:
            hit = comp[gate].to_numpy(bool) & (d == "allow")
            d = np.where(hit, "review", d).astype(object)
            reason = np.where(hit, gate, reason).astype(object)
        return d, reason
    if system == "S4_rules":
        d = np.full(n, "allow", dtype=object)
        reason = np.full(n, "pass", dtype=object)
        for gate in ("rule_transfer", "rule_drain", "rule_velocity"):
            hit = comp[gate].to_numpy(bool) & (d == "allow")
            d = np.where(hit, "review", d).astype(object)
            reason = np.where(hit, gate, reason).astype(object)
        return d, reason
    raise KeyError(system)


def all_decisions(stack: Stack, comp: pd.DataFrame, systems=SYSTEMS) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {s: decisions(stack, comp, s) for s in systems}


def clean_traffic(stack: Stack, test: pd.DataFrame, systems=SYSTEMS) -> pd.DataFrame:
    """What each system does to ordinary traffic: the false-positive side of every result."""
    comp = components(stack, test)
    y = test[config.TARGET].to_numpy()
    rows = []
    for s in systems:
        d, _ = decisions(stack, comp, s)
        legit, fraud = y == 0, y == 1
        rows.append({"system": s, "legit_block_rate": float((d[legit] == "block").mean()),
                     "legit_review_rate": float((d[legit] == "review").mean()),
                     "fraud_block_rate": float((d[fraud] == "block").mean()),
                     "fraud_review_rate": float((d[fraud] == "review").mean()),
                     "fraud_flag_rate": float((d[fraud] != "allow").mean()),
                     "n_legit": int(legit.sum()), "n_fraud": int(fraud.sum())})
    return pd.DataFrame(rows)
