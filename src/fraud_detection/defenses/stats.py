"""Paired uncertainty for every comparison the reports make.

Unit of resampling: the test transaction (legitimate rows) and the attacked fraud (one unit per original fraud, with
all its pieces). Every test row has one Poisson(1) bootstrap weight per replicate, shared by every defended system and
every threat, so all comparisons are paired: a difference between two systems is computed replicate by replicate on
the same resampled rows. Weights are keyed by the test set's hash: seeds with different test data (fresh generator
draws, disjoint blocks) get independent weights, and seeds that reuse the same test rows (ULB) get the same weight for
the same row, so averaging over them does not pretend to more data than there is. Seed-level results are averaged
replicate by replicate, which gives intervals for the seed-averaged metric conditional on the seeds run (between-seed
spread is reported separately).

Rows that no system ever touches (allowed everywhere) cost nothing in every system and are dropped before resampling;
with Poisson weights that changes nothing. Fraud units are a random subsample of the test frauds (the grid is costly),
scaled back to the full fraud count so prevalence is right.

Two-sided p-values (normal approximation with the bootstrap standard error) feed Holm's step-down correction
within each family of comparisons; a verdict also needs the percentile interval to exclude zero.
"""

import json
import zlib
from dataclasses import dataclass, field
from math import erfc, sqrt
from pathlib import Path

import numpy as np

from fraud_detection.defenses import system

METRICS = ("cost", "catch", "loss", "legit_blocked", "deferred", "friction")
PER_1000 = {"cost", "legit_blocked", "deferred", "friction"}  # the others are shares of fraud units
LOWER_IS_BETTER = {"cost": True, "catch": False, "loss": True, "legit_blocked": True, "deferred": True,
                   "friction": True}
SCENARIOS = ("clean", "later_half", "prevalence", "prevalence_down", "amount_shift")
ALLOW_ALL = "ALLOW"  # virtual reference system: block nothing, review nothing (every fraud moves its full value)


@dataclass
class SeedOutcome:
    dataset: str
    seed: int
    phase: str
    cells: list[str]
    meta: dict
    arrays: dict = field(repr=False, default_factory=dict)

    @property
    def n_legit_total(self) -> int:
        return int(self.meta["n_legit"])

    @property
    def n_fraud_total(self) -> int:
        return int(self.meta["n_fraud_total"])


def load_run(run_dir: Path) -> dict[str, list[SeedOutcome]]:
    """{dataset: [SeedOutcome, ...]} for every seed file under the run directory."""
    out: dict[str, list[SeedOutcome]] = {}
    for meta_path in sorted(Path(run_dir).glob("*/seed*.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("skipped"):
            continue
        arrays = dict(np.load(meta_path.with_suffix(".npz"), allow_pickle=False))
        out.setdefault(meta["dataset"], []).append(
            SeedOutcome(meta["dataset"], meta["seed"], meta["phase"], list(arrays["cells"]), meta, arrays))
    return out


def _legit_metric(m: str, act: np.ndarray, res: list, cfg: dict) -> np.ndarray:
    c_fp = cfg["cost"]["false_block"]
    blk, dfr = (act == system.BLOCK), (act == system.DEFER)
    if m == "cost":
        per = np.array([r.unit_cost + r.friction + (1 - r.legit_pass) * c_fp for r in res])[:, None]
        return blk * c_fp + dfr * per
    if m == "legit_blocked":
        return blk + dfr * np.array([1 - r.legit_pass for r in res])[:, None]
    if m in ("deferred", "friction"):
        return dfr.astype(float)
    return np.zeros(act.shape)


def _fraud_metric(m: str, stolen, catch, deferred, res: list, cfg: dict) -> np.ndarray:
    if m == "cost":
        return cfg["cost"]["fraud"] * stolen + np.array([r.unit_cost for r in res])[:, None] * deferred
    if m == "deferred":
        return deferred
    if m == "catch":
        return catch
    if m == "loss":
        return stolen
    return np.zeros(stolen.shape)


_WEIGHTS: dict = {}


def _weights(key: tuple, n: int, n_boot: int) -> np.ndarray:
    """Poisson(1) weights (n_boot + 1, n) as uint8, row 0 all ones; identical for identical keys."""
    k = (key, n, n_boot)
    if k not in _WEIGHTS:
        if len(_WEIGHTS) > 16:
            _WEIGHTS.clear()
        rng = np.random.default_rng([zlib.crc32(repr(key).encode()), n, n_boot])
        W = np.empty((n_boot + 1, n), np.uint8)
        W[0] = 1
        for a in range(0, n, 4096):
            W[1:, a:a + 4096] = np.minimum(rng.poisson(1.0, (n_boot, min(4096, n - a))), 255)
        _WEIGHTS[k] = W
    return _WEIGHTS[k]


def weight_key(so: SeedOutcome, rng_seed: int) -> tuple:
    """Same test rows, same weights: keyed by the test hash when the run recorded it, else by the seed."""
    return (rng_seed, so.dataset, so.meta.get("test_hash") or f"seed{so.seed}")


def replicates(so: SeedOutcome, cfg: dict, n_boot: int, threat: str, scenario: str = "clean",
               rng_seed: int = 0, metrics=METRICS) -> dict[str, np.ndarray]:
    """{metric: array (n_boot + 1, n_cells + 1)}; row 0 is the point estimate (all weights 1) and the last column is
    the allow-all reference (no block, no review: each fraud moves its whole value; an attacker gains nothing by
    editing it)."""
    a = so.arrays
    shift = scenario == "amount_shift"
    action = a["shift.legit_action"] if shift else a["legit_action"]
    pre = "shift." if shift else f"{threat}."
    lm = np.ones(action.shape[1], bool)
    fm = np.ones(a[pre + "stolen"].shape[1], bool)
    fw = {"prevalence": float(cfg["shift"]["prevalence_factor"]),
          "prevalence_down": 1.0 / float(cfg["shift"]["prevalence_factor"])}.get(scenario, 1.0)
    if scenario == "later_half":
        cut = float(np.median(np.concatenate([a["legit_time"], a["fraud_time"]])))
        lm, fm = a["legit_time"] > cut, a["fraud_time"] > cut
    touched = (action != system.ALLOW).any(axis=0) & lm
    act = action[:, touched]
    stolen, catch, deferred = (a[pre + k][:, fm].astype(np.float64) for k in ("stolen", "catch", "deferred"))
    res = [system.resolution(system.parse(c), cfg) for c in so.cells]
    key = weight_key(so, rng_seed)
    n_f = stolen.shape[1]
    Wl = _weights(key + ("legit",), action.shape[1], n_boot)[:, touched].astype(np.float32)
    fidx = a["fraud_index"] if "fraud_index" in a else np.arange(a[pre + "stolen"].shape[1])
    n_all_f = max(int(so.n_fraud_total), int(fidx.max()) + 1 if len(fidx) else 0)
    Wf = _weights(key + ("fraud",), n_all_f, n_boot)[:, fidx[fm]].astype(np.float32)
    n_fraud_units = so.n_fraud_total * float(fm.mean()) if len(fm) else 0.0
    n_legit_rows = so.n_legit_total * float(lm.mean()) if len(lm) else 0.0
    scale = n_fraud_units / max(n_f, 1)
    N = n_legit_rows + fw * n_fraud_units
    out = {}
    wsum = Wf.sum(axis=1, keepdims=True)
    for m in metrics:
        Fsum = Wf @ _fraud_metric(m, stolen, catch, deferred, res, cfg).T.astype(np.float32)
        allow = {"cost": cfg["cost"]["fraud"] * wsum, "loss": wsum}.get(m, np.zeros_like(wsum))
        if m in PER_1000:
            Lsum = Wl @ _legit_metric(m, act, res, cfg).T.astype(np.float32)
            out[m] = np.hstack([(Lsum + fw * scale * Fsum) / N * 1000.0, fw * scale * allow / N * 1000.0])
        else:
            out[m] = np.hstack([Fsum, allow]) / np.maximum(wsum, 1e-9)
    return out


def pooled(seeds: list[SeedOutcome], cfg: dict, n_boot: int, threat: str, scenario: str = "clean",
           rng_seed: int = 0, metrics=METRICS) -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Seed-averaged replicates over the cells every seed has, plus per-seed point estimates (n_seeds, n_cells)."""
    common = [c for c in seeds[0].cells if all(c in s.cells for s in seeds)]
    per_seed = []
    for so in seeds:
        r = replicates(so, cfg, n_boot, threat, scenario, rng_seed, metrics)
        idx = [so.cells.index(c) for c in common] + [len(so.cells)]
        per_seed.append({m: v[:, idx] for m, v in r.items()})
    common = common + [ALLOW_ALL]
    mean = {m: np.mean([p[m] for p in per_seed], axis=0) for m in metrics}
    points = {m: np.array([p[m][0] for p in per_seed]) for m in metrics}
    return common, mean, points


def summarise(reps: np.ndarray) -> dict:
    """Point estimate, 95% percentile interval, bootstrap standard error and a two-sided p-value from the normal
    approximation (point / standard error). Counting replicates beyond zero instead would floor p at about
    2 / n_boot, which Holm across 45 effects could never get under 0.05."""
    point, boot = float(reps[0]), np.asarray(reps[1:], float)
    if len(boot) == 0:
        return {"point": point, "ci95": [point, point], "se": 0.0, "p": 1.0}
    lo, hi = np.percentile(boot, [2.5, 97.5])
    se = float(np.std(boot, ddof=1)) if len(boot) > 1 else 0.0
    if se <= 1e-15:
        p = 1.0 if abs(point) <= 1e-12 else 0.0
    else:
        p = float(erfc(abs(point) / se / sqrt(2)))
    return {"point": point, "ci95": [float(lo), float(hi)], "se": se, "p": p}


def holm(pvalues: list[float]) -> list[float]:
    m = len(pvalues)
    order = np.argsort(pvalues)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj.tolist()


def verdict(s: dict, lower_is_better: bool, alpha: float = 0.05) -> str:
    """'helps', 'hurts' or 'no measurable effect' for a difference (defense minus reference)."""
    lo, hi = s["ci95"]
    significant = s.get("p_holm", s["p"]) < alpha
    if significant and (hi < 0 if lower_is_better else lo > 0):
        return "helps"
    if significant and (lo > 0 if lower_is_better else hi < 0):
        return "hurts"
    return "no measurable effect"


def compare(reps: dict[str, np.ndarray], cells: list[str], a: str, b: str) -> dict:
    """a minus b for every metric."""
    ia, ib = cells.index(a), cells.index(b)
    return {m: summarise(reps[m][:, ia] - reps[m][:, ib]) for m in METRICS}


# ------------------------------------------------------------------------------------------------ stage-3 selection
SELECTION_THREATS = ("none", "non_adaptive", "realistic")  # clean, an attack that does not saturate, the main one


def fixed_data(seeds: list[SeedOutcome]) -> bool:
    """True when every seed scores the same test rows (one fixed file, like ULB)."""
    hashes = {s.meta.get("test_hash") for s in seeds}
    return len(seeds) > 1 and len(hashes) == 1 and None not in hashes


def main_effects(cells: list[str], cost: np.ndarray) -> dict[str, dict]:
    """Main effect of every factor on the replicate cost matrix, from the factorial runs."""
    from fraud_detection.defenses import design

    runs, X = design.factorial()
    idx = [cells.index(system.code(r)) for r in runs]
    return {f: summarise(cost[:, idx] @ design.contrast(X, frozenset({f}))) for f in system.FACTORS}


def select(by_dataset: dict[str, list[SeedOutcome]], cfg: dict, threats=SELECTION_THREATS) -> dict:
    """Systems to confirm, chosen from screening seeds only: per dataset and selection threat, the best single, the
    best screened run, and the minimal combination (factors whose main effect's interval lies below zero cost);
    across datasets, the factors beneficial on at least three quarters of them. A dataset that is one fixed file
    (its confirmation seeds would rescore the selection's rows) is selected for but does not vote."""
    from fraud_detection.defenses import design

    runs, _ = design.factorial()
    run_codes = [system.code(r) for r in runs]
    singles = [system.code(design.single(f)) for f in system.FACTORS]
    out = {"threats": list(threats), "per_dataset": {}}
    votes = {th: dict.fromkeys(system.FACTORS, 0) for th in threats}
    for ds, seeds in by_dataset.items():
        screen = [s for s in seeds if s.phase == "screen"]
        if not screen:
            continue
        rec = {}
        fixed = fixed_data(screen)
        for th in threats:
            cells, rep, _ = pooled(screen, cfg, cfg["bootstrap"], th, metrics=("cost",))
            point = rep["cost"][0]
            mains = main_effects(cells, rep["cost"])
            good = {f for f, e in mains.items() if e["ci95"][1] < 0}
            if not fixed:
                for f in good:
                    votes[th][f] += 1
            rec[th] = {"best_single": min(singles, key=lambda c: point[cells.index(c)]),
                       "best_run": min(run_codes, key=lambda c: point[cells.index(c)]),
                       "minimal": system.code(good), "main_effects": mains}
        out["per_dataset"][ds] = {**rec, "fixed_data": fixed}
    voters = sum(not r["fixed_data"] for r in out["per_dataset"].values())
    need = max(1, int(np.ceil(0.75 * voters)))
    out["global_minimal"] = {th: system.code({f for f, k in votes[th].items() if k >= need}) for th in threats}
    chosen = {out["global_minimal"][th] for th in threats}
    for rec in out["per_dataset"].values():
        for th in threats:
            chosen |= {rec[th]["best_single"], rec[th]["best_run"], rec[th]["minimal"]}
    out["cells"] = sorted(chosen)
    return out
