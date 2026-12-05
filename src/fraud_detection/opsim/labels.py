"""Label regimes: which transactions get a label, which label, and when it arrives.

The retrainer sees exactly the labels a regime produces and only those that have arrived by the retraining time
(`LabelStore.available`). Label sources, each with its own delay:

- review: a reviewer's decision becomes the label (declined = fraud), `review.label_delay_hours` after the decision.
  Reviewer errors become label errors.
- audit: post-hoc quality checks on a share of each day's automatically approved transactions, picked at random or
  by highest score (targeted). Auditors have their own accuracy; each label costs `costs.c_label`. The money has
  already moved: an audit labels a fraud, it does not stop it.
- chargebacks: victims of approved frauds report them with probability `report_prob`, after a lognormal delay
  (median `chargeback_median_days`). A small share of approved legitimate payments is reported too (friendly fraud),
  which becomes a wrong fraud label.
- complaints: a declined legitimate customer complains with probability `complaint_prob` (two days later), which
  yields a legitimate label. Declined frauds never complain, so automatic declines of fraud are never confirmed.
- implicit negatives: an approved transaction with no chargeback by `maturity_days` is labelled legitimate, for a
  random `implicit_sample` share (the common shortcut; it mislabels unreported and late-reported frauds until the
  chargeback arrives, when the later label replaces the earlier one).
- oracle: the true label of every fraud and of an `implicit_sample` share of legitimate transactions (sampled only to
  keep refits fast), immediately or on the chargeback/maturity schedule (`oracle_delayed`).
- flip: symmetric noise on every label.

Named regimes (`REGIMES`) cover the cases the study compares: reviewed_only, random_audit, targeted_audit, production
(review + chargebacks + complaints + implicit negatives; the default), delayed (oracle on the chargeback schedule),
noisy (production with 5% flipped labels) and oracle.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
import pandas as pd

from fraud_detection.opsim.config import LabelConfig

_OFF = {"review": False, "audit": "none", "chargebacks": False, "complaints": False, "implicit_negatives": False,
        "oracle": False, "oracle_delayed": False, "flip": 0.0}
_DEFAULTS = {"audit_share": 0.005, "audit_tpr": 0.95, "audit_fpr": 0.01, "audit_delay_hours": 72.0,
             "report_prob": 0.8, "chargeback_median_days": 14.0, "chargeback_sigma": 0.6, "friendly_fraud": 0.0005,
             "complaint_prob": 0.3, "maturity_days": 30.0, "implicit_sample": 0.02}
REGIMES: dict[str, dict] = {
    "reviewed_only": {**_OFF, "review": True},
    "random_audit": {**_OFF, "review": True, "audit": "random"},
    "targeted_audit": {**_OFF, "review": True, "audit": "targeted"},
    "production": {**_OFF, "review": True, "chargebacks": True, "complaints": True, "implicit_negatives": True},
    "delayed": {**_OFF, "oracle": True, "oracle_delayed": True},
    "noisy": {**_OFF, "review": True, "chargebacks": True, "complaints": True, "implicit_negatives": True,
              "flip": 0.05},
    "oracle": {**_OFF, "oracle": True},
}
COMPLAINT_DELAY_HOURS = 48.0
SOURCES = ("review", "audit", "chargeback", "friendly", "complaint", "implicit", "oracle")


@dataclass
class Regime:
    review: bool
    audit: str
    audit_share: float
    audit_tpr: float
    audit_fpr: float
    audit_delay_hours: float
    chargebacks: bool
    report_prob: float
    chargeback_median_days: float
    chargeback_sigma: float
    friendly_fraud: float
    complaints: bool
    complaint_prob: float
    implicit_negatives: bool
    maturity_days: float
    implicit_sample: float
    oracle: bool
    oracle_delayed: bool
    flip: float
    name: str = ""


def resolve(cfg: LabelConfig) -> Regime:
    """The named preset with any explicitly set field of `cfg` on top."""
    if cfg.regime not in REGIMES:
        raise ValueError(f"unknown label regime {cfg.regime!r}; known: {sorted(REGIMES)}")
    values = {**_DEFAULTS, **REGIMES[cfg.regime]}
    for f in fields(cfg):
        if f.name != "regime" and getattr(cfg, f.name) is not None:
            values[f.name] = getattr(cfg, f.name)
    if values["audit"] not in ("none", "random", "targeted"):
        raise ValueError(f"labels.audit {values['audit']!r}")
    return Regime(**values, name=cfg.regime)


def chargeback_delay_hours(reg: Regime, z: np.ndarray) -> np.ndarray:
    return np.exp(np.log(reg.chargeback_median_days * 24.0) + reg.chargeback_sigma * z)


class LabelStore:
    """Append-only log of label events; `available(T)` is the latest label per transaction known at time T."""

    def __init__(self):
        self._parts: list[pd.DataFrame] = []

    def add(self, ref, label, arrival, event_time, source: str) -> None:
        ref = np.asarray(ref, np.int64)
        if len(ref) == 0:
            return
        arrival = np.asarray(arrival, float)
        event_time = np.broadcast_to(np.asarray(event_time, float), ref.shape)
        if (arrival < event_time - 1e-9).any():
            raise AssertionError("a label cannot arrive before the event it labels")
        self._parts.append(pd.DataFrame({"ref": ref, "label": np.asarray(label, np.int8), "arrival": arrival,
                                         "event_time": event_time, "source": source}))

    def frame(self) -> pd.DataFrame:
        if not self._parts:
            return pd.DataFrame({"ref": np.zeros(0, np.int64), "label": np.zeros(0, np.int8),
                                 "arrival": np.zeros(0), "event_time": np.zeros(0), "source": []})
        if len(self._parts) > 1:
            self._parts = [pd.concat(self._parts, ignore_index=True)]
        return self._parts[0]

    def available(self, T: float) -> pd.DataFrame:
        """One row per labelled transaction: the most recent label that had arrived by time T."""
        f = self.frame()
        f = f[f["arrival"] <= T]
        if f.empty:
            return f
        return f.sort_values(["arrival"], kind="stable").drop_duplicates("ref", keep="last")

    def counts(self) -> dict[str, int]:
        f = self.frame()
        return {s: int((f["source"] == s).sum()) for s in SOURCES}


def flip_labels(label: np.ndarray, u_flip: np.ndarray, rate: float) -> np.ndarray:
    return np.where(u_flip < rate, 1 - label, label).astype(np.int8)
