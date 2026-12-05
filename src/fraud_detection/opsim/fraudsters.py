"""Fraudsters: archetypes, strategies, adaptation (adversarial drift) and novel patterns (concept drift).

A strategy is a way of building a fraudulent PaySim row. `classic` is the fraud half of `synth.generate`, knob for
knob (30% partial drains, 20% consistent destination balances, 70% of transfers to a pool of mule accounts), so a
simulation that only uses `classic` sees the fraud the models were trained on. The other strategies turn single
knobs: always drain (`drain`), always leave money behind (`partial`), always balance the destination's books
(`consistent`), never reuse a destination (`fresh_dest`), move small slices (`low_and_slow`), or all evasive knobs
at once (`mimic`, the repository's `combined` attack with fresh destinations). `merchant_drain` is the novel pattern:
a PAYMENT that empties the account into a fraudulent merchant, a type on which the training data has no fraud.

Archetypes differ in volume share, victim balance (ticket size), mule pool, burstiness, initial strategy mix and
learning rate. Adaptation is multiplicative weights on observed success: each day an archetype sees which of its
transactions went through (approved) and which were stopped (declined, or declined after review), smooths the
counts (factor 0.8 a day), and moves log-weight toward strategies that beat its average success rate. It can only
choose among its own strategies; it never invents one. An archetype with eta = 0 keeps its initial mix forever.

Novel waves are separate from adaptation on purpose: a wave is extra volume using a new strategy, switched on at a
known day by the scenario, whatever the policies do. That is what makes time-to-detect-novel-fraud measurable.

Common random numbers: every random draw is keyed by (seed, source, day) and every row draws all its random
quantities whatever strategy it ends up using, so two policies facing the same fraudster see identical traffic
until their decisions make the fraudster's weights differ.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from fraud_detection.opsim.config import (
    FRAUD_PER_MONTH,
    MONTH_DAYS,
    ArchetypeConfig,
    NovelWave,
    SimConfig,
)
from fraud_detection.opsim.traffic import ramp, scaled_pool

# knobs: probability of a partial drain, of a consistent destination, of using the mule pool (None = archetype's
# mule_reuse), and the amount mode
STRATEGIES: dict[str, dict] = {
    "classic": {"partial": 0.3, "consistent": 0.2, "mule": None, "amount": "drain_or_partial"},
    "drain": {"partial": 0.0, "consistent": 0.0, "mule": None, "amount": "drain_or_partial"},
    "partial": {"partial": 1.0, "consistent": 0.0, "mule": None, "amount": "drain_or_partial"},
    "consistent": {"partial": 0.0, "consistent": 1.0, "mule": None, "amount": "drain_or_partial"},
    "fresh_dest": {"partial": 0.3, "consistent": 0.2, "mule": 0.0, "amount": "drain_or_partial"},
    "low_and_slow": {"partial": 0.0, "consistent": 0.5, "mule": None, "amount": "small"},
    "mimic": {"partial": 1.0, "consistent": 1.0, "mule": 0.0, "amount": "drain_or_partial"},
    "merchant_drain": {"partial": 0.0, "consistent": 0.0, "mule": 1.0, "amount": "merchant"},
}
NOVEL_STRATEGIES = {"merchant_drain"}
SMOOTHING = 0.8  # daily decay of an archetype's success counts

DEFAULT_ARCHETYPES: dict[str, ArchetypeConfig] = {
    "opportunist": ArchetypeConfig(share=0.30, strategies={"classic": 0.8, "drain": 0.2}, eta=0.05),
    "organised_ring": ArchetypeConfig(share=0.25, strategies={"classic": 0.5, "consistent": 0.2, "partial": 0.2,
                                                              "mimic": 0.1}, eta=0.5, mule_pool=20, mule_reuse=0.9,
                                      burst_shape=0.5),
    "account_takeover": ArchetypeConfig(share=0.20, strategies={"drain": 0.6, "partial": 0.3, "fresh_dest": 0.1},
                                        eta=0.2, balance_mu=11.0, balance_sigma=1.2),
    "mule_network": ArchetypeConfig(share=0.15, strategies={"classic": 0.5, "low_and_slow": 0.5}, eta=0.3,
                                    balance_mu=9.5, balance_sigma=1.2, mule_pool=40, mule_reuse=0.95),
    "adaptive_prober": ArchetypeConfig(share=0.10, strategies={s: 1.0 for s in STRATEGIES if s not in NOVEL_STRATEGIES},
                                       eta=2.0, epsilon=0.02, probe_share=0.3),
}

ROW_COLUMNS = ["step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig", "nameDest", "oldbalanceDest",
               "newbalanceDest"]
BOOK_COLUMNS = ["source", "strategy", "strategy_idx", "novel", "probe"]
_DTYPES = {"step": np.int64, "amount": float, "oldbalanceOrg": float, "newbalanceOrig": float, "oldbalanceDest": float,
           "newbalanceDest": float, "strategy_idx": np.int16, "novel": bool, "probe": bool}


def empty_rows() -> dict[str, np.ndarray]:
    return {c: np.zeros(0, dtype=_DTYPES.get(c, object)) for c in ROW_COLUMNS + BOOK_COLUMNS}


def n_rows(rows: dict[str, np.ndarray]) -> int:
    return len(rows["step"])


def frame(rows: dict[str, np.ndarray]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def base_daily_frauds(cfg: SimConfig) -> float:
    return FRAUD_PER_MONTH * cfg.traffic.scale / MONTH_DAYS * cfg.fraud.prevalence


def archetypes(cfg: SimConfig) -> dict[str, ArchetypeConfig]:
    return cfg.fraud.archetypes if cfg.fraud.archetypes else DEFAULT_ARCHETYPES


@dataclass
class Source:
    """One generator of fraud rows: an archetype or a novel wave."""

    name: str
    index: int
    share: float
    strategies: list[str]
    w0: np.ndarray  # initial mix
    eta: float
    epsilon: float
    balance_mu: float
    balance_sigma: float
    mule_ids: np.ndarray
    mule_reuse: float
    burst_shape: float
    probe_share: float
    novel: bool = False
    wave: NovelWave | None = None
    logw: np.ndarray = field(default=None)  # current log-weights
    succ: np.ndarray = field(default=None)
    tried: np.ndarray = field(default=None)

    def __post_init__(self):
        self.logw = np.log(self.w0)
        self.succ = np.zeros(len(self.strategies))
        self.tried = np.zeros(len(self.strategies))

    def probs(self) -> np.ndarray:
        if self.eta <= 0:
            return self.w0
        p = np.exp(self.logw - self.logw.max())
        p /= p.sum()
        k = len(p)
        return (1 - self.epsilon * k) * p + self.epsilon if self.epsilon * k < 1 else np.full(k, 1 / k)

    def observe(self, strategy_idx: np.ndarray, success: np.ndarray) -> None:
        """End-of-day update from the outcomes that resolved today."""
        self.succ *= SMOOTHING
        self.tried *= SMOOTHING
        np.add.at(self.succ, strategy_idx, success.astype(float))
        np.add.at(self.tried, strategy_idx, 1.0)
        if self.eta <= 0:
            return
        seen = self.tried > 0.5
        if seen.sum() < 2:
            return
        rate = (self.succ + 1) / (self.tried + 2)
        p = self.probs()
        mean = float((p[seen] * rate[seen]).sum() / p[seen].sum())
        self.logw[seen] += self.eta * (rate[seen] - mean)
        self.logw -= self.logw.max()


class FraudPopulation:
    """All fraud sources for one simulation run (one policy); state is the archetypes' weights."""

    def __init__(self, cfg: SimConfig, seed: int):
        self.cfg, self.seed = cfg, seed
        self.base = base_daily_frauds(cfg)
        self.sources: list[Source] = []
        scale = cfg.traffic.scale if cfg.traffic.scale_pools else 1.0
        for i, (name, a) in enumerate(archetypes(cfg).items()):
            names = list(a.strategies)
            unknown = set(names) - set(STRATEGIES)
            if unknown:
                raise ValueError(f"archetype {name}: unknown strategies {sorted(unknown)}")
            w0 = np.array([a.strategies[s] for s in names], dtype=float)
            if (w0 < 0).any() or w0.sum() <= 0:
                raise ValueError(f"archetype {name}: strategy weights must be >= 0 with a positive sum")
            pool = scaled_pool(a.mule_pool, scale)
            mules = np.array([f"C{2_000_000_000 + 1_000_000 * i + j}" for j in range(pool)])
            self.sources.append(Source(name, i, a.share, names, w0 / w0.sum(), a.eta * cfg.fraud.adaptation,
                                       a.epsilon, a.balance_mu, a.balance_sigma, mules, a.mule_reuse, a.burst_shape,
                                       a.probe_share))
        for j, wave in enumerate(cfg.drift.novel_waves()):
            if wave.strategy not in STRATEGIES:
                raise ValueError(f"novel wave: unknown strategy {wave.strategy!r}")
            idx = 100 + j
            pool = scaled_pool(20, scale)
            prefix = "M" if STRATEGIES[wave.strategy]["amount"] == "merchant" else "C"
            mules = np.array([f"{prefix}{2_500_000_000 + 1_000_000 * j + k}" for k in range(pool)])
            self.sources.append(Source(f"novel:{wave.strategy}", idx, wave.share, [wave.strategy], np.ones(1), 0.0, 0.0,
                                       wave.balance_mu, wave.balance_sigma, mules, 1.0, 0.0, 0.0, novel=True,
                                       wave=wave))
        self._orig_counter = 0

    def strategy_weights(self) -> dict[str, dict[str, float]]:
        return {s.name: dict(zip(s.strategies, s.probs().round(4).tolist(), strict=True))
                for s in self.sources if not s.novel}

    def generate(self, day: int) -> dict[str, np.ndarray]:
        """Fraud attempts for absolute day `day`: raw PaySim columns plus bookkeeping, as a dict of equal-length
        arrays (`n_rows`, `frame` turn it into a count or a DataFrame)."""
        parts = []
        for src in self.sources:
            rng = np.random.default_rng([self.seed, 3, src.index, day])
            lam = self.base * src.share
            if src.novel:
                lam *= float(ramp(day, src.wave.start_day, src.wave.ramp_days))
            mult = rng.gamma(src.burst_shape, 1 / src.burst_shape) if src.burst_shape > 0 else 1.0
            n = int(rng.poisson(lam * mult))
            u = rng.random(n)  # strategy choice
            probe = rng.random(n) < src.probe_share
            draws = _row_draws(rng, n)
            if n == 0:
                continue
            p = src.probs()
            p_probe = np.full(len(p), 1 / len(p))
            cum, cum_probe = np.cumsum(p), np.cumsum(p_probe)
            sidx = np.where(probe, np.searchsorted(cum_probe, u * cum_probe[-1], side="right"),
                            np.searchsorted(cum, u * cum[-1], side="right"))
            sidx = np.minimum(sidx, len(p) - 1)
            parts.append(self._rows(src, day, sidx, probe, draws))
        if not parts:
            return empty_rows()
        return {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}

    def _rows(self, src: Source, day: int, sidx: np.ndarray, probe: np.ndarray, d: dict) -> dict[str, np.ndarray]:
        n = len(sidx)
        names = np.array(src.strategies)[sidx]
        knobs = [STRATEGIES[s] for s in names]
        partial = d["u_partial"] < np.array([k["partial"] for k in knobs])
        consistent = d["u_consistent"] < np.array([k["consistent"] for k in knobs])
        mule_p = np.array([src.mule_reuse if k["mule"] is None else k["mule"] for k in knobs])
        use_mule = d["u_mule"] < mule_p
        mode = np.array([k["amount"] for k in knobs])
        old_org = np.exp(src.balance_mu + src.balance_sigma * d["z_balance"]).round(2)
        amount = np.where(partial, old_org * (0.5 + 0.45 * d["u_fraction"]), old_org)
        amount = np.where(mode == "small", old_org * (0.05 + 0.25 * d["u_fraction"]), amount)
        amount = np.where(probe, old_org * (0.02 + 0.08 * d["u_fraction"]), amount).round(2)
        new_org = np.clip(old_org - amount, 0, None).round(2)
        old_dest = np.where(d["u_zero_dest"] < 0.3, 0.0, np.exp(9 + 1.5 * d["z_dest"])).round(2)
        new_dest = np.where(consistent, old_dest + amount, old_dest).round(2)
        typ = np.where(d["u_type"] < 0.5, "TRANSFER", "CASH_OUT")
        merchant = mode == "merchant"
        typ = np.where(merchant, "PAYMENT", typ)
        old_dest = np.where(merchant, 0.0, old_dest)
        new_dest = np.where(merchant, 0.0, new_dest)
        fresh = np.array([f"C{3_000_000_000 + self._orig_counter + k}" for k in range(n)])  # never reused
        dest = np.where(use_mule, src.mule_ids[d["i_mule"] % len(src.mule_ids)], fresh)
        origs = np.array([f"C{5_000_000_000 + self._orig_counter + k}" for k in range(n)])
        self._orig_counter += n
        day_in_month = day % MONTH_DAYS
        step = np.maximum(1, 24 * day_in_month + d["i_hour"])
        return {
            "step": step.astype(np.int64), "type": typ.astype(object), "amount": amount,
            "nameOrig": origs.astype(object), "oldbalanceOrg": old_org, "newbalanceOrig": new_org,
            "nameDest": dest.astype(object),
            "oldbalanceDest": old_dest, "newbalanceDest": new_dest,
            "source": np.full(n, src.name, dtype=object), "strategy": names.astype(object),
            "strategy_idx": sidx.astype(np.int16), "novel": np.full(n, src.novel), "probe": probe,
        }

    def observe(self, source: np.ndarray, strategy_idx: np.ndarray, success: np.ndarray) -> None:
        for src in self.sources:
            m = source == src.name
            src.observe(strategy_idx[m].astype(int), success[m])


def _row_draws(rng: np.random.Generator, n: int) -> dict:
    """Every random quantity a fraud row can need, drawn for every row whatever its strategy."""
    return {"u_partial": rng.random(n), "u_consistent": rng.random(n), "u_mule": rng.random(n),
            "i_mule": rng.integers(0, 1 << 30, n), "z_balance": rng.standard_normal(n), "u_fraction": rng.random(n),
            "u_zero_dest": rng.random(n), "z_dest": rng.standard_normal(n), "u_type": rng.random(n),
            "i_hour": rng.integers(0, 24, n)}
