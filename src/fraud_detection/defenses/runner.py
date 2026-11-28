"""The unified defense experiment runner: `fraud-defense run defenses/configs/defense.toml`.

For every dataset and seed:
1. Load the data (synthetic datasets: a fresh generator draw per seed; BAF: a disjoint block of applications per
   seed; ULB: the same data, so its seeds vary only model, attacker and review randomness).
2. Temporal split (train / val / cal / test; frozen test hashes in defenses/frozen/<run>/<dataset>.json). A
   stratified share of the training window becomes the attacker's pool; the defender never trains on it.
3. Fit, for the defender and for the attacker's surrogate, the four model variants (adversarial training on/off x
   robust features on/off), each with its ensemble members and its OOD detector.
4. Build the attack grid: every plan of the dataset's surface applied to a subsample of test frauds, features
   recomputed against the real history.
5. For every cell (set of defenses) of the design: fit the decision layer on validation and calibration data for both
   systems, decide every test transaction and every grid transaction, let each threat pick its plan per fraud from the
   surrogate's view, and record the outcome on the true system. Also decide the test window under an amount shift.
6. Run the process-layer experiments (every seed: they have no selection step, so all seeds replicate them).
7. Save per-row outcomes (`seedN.npz`) and everything else (`seedN.json`), stamped with the configuration (raw and
   effective), the hash of the code the process loaded, and the environment (git state, package versions).

Screening seeds run first; the confirmation systems are then selected from screening results only (exactly the
configured screening seeds, produced by the same code and configuration, or an error) and evaluated, together with
the pre-specified ones, on the confirmation seeds. A seed whose results already exist under the same configuration
and code is reused, so an interrupted run resumes; a seed skipped because its data was unavailable is retried.
"""

import copy
import hashlib
import json
import platform
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from fraud_detection import config
from fraud_detection import synth as _synth  # noqa: F401  imported before IMPORT_CODE_HASH (loaders import it lazily)
from fraud_detection.benchmark import loaders, schema, splits
from fraud_detection.benchmark import registry as dreg
from fraud_detection.benchmark.runner import git_state, split_spec
from fraud_detection.defenses import attacks, design, featurize, process, stats, surfaces, system

RESULTS_DIR = config.ROOT / "defenses" / "results"
FROZEN_DIR = config.ROOT / "defenses" / "frozen"  # one file per run name and dataset: no clashes, no write races
MIN_FRAUDS = {"defender": 30, "val": 10, "cal": 10, "test": 30, "atk_train": 20, "atk_val": 5, "atk_cal": 5}
SHIFT_COLUMNS = {
    "synthetic_paysim": ("amount", "raw__oldbalanceOrg", "raw__newbalanceOrig", "raw__oldbalanceDest",
                         "raw__newbalanceDest"),
    "paysim": ("amount", "raw__oldbalanceOrg", "raw__newbalanceOrig", "raw__oldbalanceDest", "raw__newbalanceDest"),
    "handbook_sim": ("amount",), "ulb_creditcard": ("amount",),
    "baf_base": ("raw__proposed_credit_limit", "raw__intended_balcon_amount"),
}
DEFAULTS = {
    "seeds": [5, 6, 7], "confirm_seeds": [3, 4], "bootstrap": 1000, "budget": 0.01,
    "cost": {"fraud": 10.0, "false_block": 1.0},
    "review": {"fraud_catch": 0.9, "legit_clear": 0.98, "cost": 0.3, "friction": 0.2},
    "stepup": {"fraud_stop": 0.5, "legit_pass": 0.95, "cost": 0.02, "friction": 0.1},
    "budgets": {"small": 0.2, "realistic": 0.5},
    "probes": {"limited_budget": 1, "unaware": 5, "realistic": 5, "adaptive": 20},
    "attacker": {"pool_fraction": 0.25, "max_frauds": 400, "redteam_frauds": 400},
    "ensemble": {"members": 5, "subsample": 0.5, "max_iter": 100},
    "ood": {"n_estimators": 100},
    "shift": {"amount_factor": 1.5, "prevalence_factor": 3.0},
    "process": {"enabled": True},
    "threads": 1,  # BLAS/OpenMP threads per process; one is fastest on a loaded machine (measured)
    "model": {"learning_rate": 0.1, "max_leaf_nodes": 31, "max_iter": 200, "min_samples_leaf": 20,
              "l2_regularization": 0.0, "class_weight": "balanced", "early_stopping": True},
}


# The configuration schema: every key a run configuration may set, with its type, its allowed values and its
# meaning. `load_config` rejects unknown keys, wrong types and out-of-range values, so a typo or a nonsensical value
# cannot silently fall back to a default or run. `fraud-defense schema` prints it.
def _rng(lo=None, hi=None, lo_open=False, hi_open=False):
    def check(v):
        if lo is not None and (v <= lo if lo_open else v < lo):
            return f"must be {'>' if lo_open else '>='} {lo}"
        if hi is not None and (v >= hi if hi_open else v > hi):
            return f"must be {'<' if hi_open else '<='} {hi}"
        return None
    check.text = (f"{'(' if lo_open else '['}{lo if lo is not None else '-inf'}, "
                  f"{hi if hi is not None else 'inf'}{')' if hi_open else ']'}")
    return check


def _seed_list(v):
    if not v or not all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in v):
        return "must be a non-empty list of non-negative integers"
    return "has duplicates" if len(set(v)) != len(v) else None


_seed_list.text = "non-empty list of distinct integers >= 0"
PROB, POS, NONNEG = _rng(0, 1), _rng(0, lo_open=True), _rng(0)
SCHEMA = {
    "name": (str, "run name; results go to defenses/results/<name>/", None),
    "seeds": (list, "screening seeds (stages 1-2; the process experiments run on every seed)", _seed_list),
    "confirm_seeds": (list, "confirmation seeds (stage 3); disjoint from seeds; the selection never sees them",
                      _seed_list),
    "bootstrap": (int, "bootstrap replicates for every interval", _rng(20)),
    "budget": (float, "share of traffic all deferral sources together may defer (a capacity)", _rng(0, 0.5)),
    "threads": (int, "BLAS/OpenMP threads per process", _rng(1)),
    "cost.fraud": (float, "cost of a fraud that goes through, scaled by the share of its value moved", POS),
    "cost.false_block": (float, "cost of a declined legitimate transaction", POS),
    "review.fraud_catch": (float, "share of deferred frauds human analysts stop", PROB),
    "review.legit_clear": (float, "share of deferred legitimate transactions analysts clear", PROB),
    "review.cost": (float, "analyst cost per deferred transaction", NONNEG),
    "review.friction": (float, "customer cost per deferred legitimate transaction (review)", NONNEG),
    "stepup.fraud_stop": (float, "share of deferred frauds an automated step-up challenge stops", PROB),
    "stepup.legit_pass": (float, "share of challenged legitimate customers who pass", PROB),
    "stepup.cost": (float, "cost per challenge", NONNEG),
    "stepup.friction": (float, "customer cost per challenged legitimate transaction", NONNEG),
    "budgets.small": (float, "attacker effort budget of the limited-budget threat", NONNEG),
    "budgets.realistic": (float, "attacker effort budget of the defense-aware, unaware and realistic threats",
                          NONNEG),
    "probes.limited_budget": (int, "plans tried on the live system before committing", _rng(1)),
    "probes.unaware": (int, "plans tried on the live system before committing", _rng(1)),
    "probes.realistic": (int, "plans tried on the live system before committing", _rng(1)),
    "probes.adaptive": (int, "plans tried on the live system before committing", _rng(1)),
    "attacker.pool_fraction": (float, "share of the training window held out as the attacker's data",
                               _rng(0, 1, True, True)),
    "attacker.max_frauds": (int, "test frauds attacked per seed", _rng(1)),
    "attacker.redteam_frauds": (int, "training frauds the defender's red team attacks", _rng(0)),
    "ensemble.members": (int, "ensemble members for ensemble disagreement", _rng(2)),
    "ensemble.subsample": (float, "share of training rows per member (drawn without replacement)",
                           _rng(0, 1, lo_open=True)),
    "ensemble.max_iter": (int, "boosting iterations per member", _rng(1)),
    "ood.n_estimators": (int, "trees in the isolation forest", _rng(1)),
    "shift.amount_factor": (float, "multiplier of amounts in the amount-shift scenario", POS),
    "shift.prevalence_factor": (float, "fraud-rate multiplier (and divisor) of the prevalence scenarios", POS),
    "process.enabled": (bool, "run the process-layer experiments (on every seed)", None),
    "process.*": (object, "any key of process.DEFAULTS, with the default's type", None),
    "model.learning_rate": (float, "HistGradientBoosting learning rate", POS),
    "model.max_leaf_nodes": (int, "HistGradientBoosting max_leaf_nodes", _rng(2)),
    "model.max_iter": (int, "HistGradientBoosting max_iter", _rng(1)),
    "model.min_samples_leaf": (int, "HistGradientBoosting min_samples_leaf", _rng(1)),
    "model.l2_regularization": (float, "HistGradientBoosting l2_regularization", NONNEG),
    "model.class_weight": (str, "HistGradientBoosting class_weight ('balanced')",
                           lambda v: None if v == "balanced" else "must be 'balanced'"),
    "model.early_stopping": (bool, "HistGradientBoosting early_stopping (production models only)", None),
    "datasets.<key>.params": (dict, "loader parameters (checked against the loader's signature)", None),
    "datasets.<key>.fresh_per_seed": (bool, "a new generator draw per seed (generator seed = seed_offset + seed)",
                                      None),
    "datasets.<key>.seed_offset": (int, "generator seed offset", _rng(0)),
    "datasets.<key>.block_rows": (int, "a disjoint block of this many rows per seed (large fixed datasets)", _rng(1)),
    "datasets.<key>.block_seed": (int, "permutation seed for the blocks", _rng(0)),
    "datasets.<key>.gap_days": (float, "days between the calibration partition and the test window", NONNEG),
    "datasets.<key>.time_boundaries_months": (list, "explicit partition boundaries in months", None),
    "datasets.<key>.legit_train_fraction": (float, "negative downsampling of training rows only",
                                            _rng(0, 1, lo_open=True)),
}
_TYPES = {float: (int, float), int: (int,), str: (str,), list: (list,), bool: (bool,), dict: (dict,)}


def _shares(lo_open=True, hi=1.0, hi_open=False):
    inner = _rng(0, hi, lo_open, hi_open)

    def check(v):
        if not v or not all(isinstance(x, int | float) and not isinstance(x, bool) for x in v):
            return "must be a non-empty list of numbers"
        bad = [x for x in v if inner(x)]
        return f"values {bad} {inner(bad[0])}" if bad else None
    check.text = f"list in {inner.text}"
    return check


PROCESS_RANGES = {  # allowed values of every process.DEFAULTS key (its type comes from the default)
    "poison_replicates": _rng(1), "oof_folds": _rng(2), "clean_quantile": _rng(0, 1, True, True),
    "report_rates": _shares(), "adapt_share": _rng(0, 1, lo_open=True), "audit_budget": _rng(0, 1, True, True),
    "window": _rng(10), "null_windows": _rng(20), "windows": _rng(10), "campaign_shares": _shares(hi_open=True),
    "gate_margin": NONNEG, "gate_catch_margin": NONNEG, "gate_redteam_frauds": _rng(1), "boot": _rng(20),
}


def _check(name: str, v, spec) -> list[str]:
    typ, _, check = spec
    if typ is not object and (not isinstance(v, _TYPES[typ]) or (typ is not bool and isinstance(v, bool))):
        return [f"{name}: expected {typ.__name__}, got {type(v).__name__}"]
    msg = check(v) if check else None
    return [f"{name}: {msg}"] if msg else []


def validate_config(raw: dict) -> list[str]:
    """Problems with a raw configuration: unknown keys, wrong types, values out of range, unknown datasets or loader
    parameters, overlapping seed lists."""
    import inspect

    problems = []
    if not isinstance(raw.get("datasets"), dict) or not raw.get("datasets"):
        problems.append("datasets: needs at least one [datasets.<key>] table")
    for k, v in raw.items():
        if k == "datasets":
            for ds, dcfg in (v if isinstance(v, dict) else {}).items():
                if ds not in dreg.REGISTRY:
                    problems.append(f"datasets.{ds}: unknown dataset (known: {', '.join(dreg.REGISTRY)})")
                if not isinstance(dcfg, dict):
                    problems.append(f"datasets.{ds}: expected a table")
                    continue
                for kk, vv in dcfg.items():
                    spec = SCHEMA.get(f"datasets.<key>.{kk}")
                    if spec is None:
                        problems.append(f"datasets.{ds}.{kk}: unknown key")
                        continue
                    problems += _check(f"datasets.{ds}.{kk}", vv, spec)
                    if kk == "params" and isinstance(vv, dict) and ds in loaders.LOADERS:
                        sig = inspect.signature(loaders.LOADERS[ds]).parameters
                        if not any(p.kind == p.VAR_KEYWORD for p in sig.values()):
                            problems += [f"datasets.{ds}.params.{p}: not a parameter of the {ds} loader "
                                         f"({', '.join(sig) or 'none'})" for p in vv if p not in sig]
        elif isinstance(v, dict):
            for kk, vv in v.items():
                if k == "process" and kk != "enabled":
                    if kk not in process.DEFAULTS:
                        problems.append(f"process.{kk}: unknown key (known: {', '.join(process.DEFAULTS)})")
                    else:
                        d = process.DEFAULTS[kk]
                        typ = float if isinstance(d, float) else type(d)
                        problems += _check(f"process.{kk}", vv, (typ, "", PROCESS_RANGES.get(kk)))
                    continue
                spec = SCHEMA.get(f"{k}.{kk}")
                if spec is None:
                    problems.append(f"{k}.{kk}: unknown key")
                else:
                    problems += _check(f"{k}.{kk}", vv, spec)
        else:
            spec = SCHEMA.get(k)
            if spec is None:
                problems.append(f"{k}: unknown key")
            else:
                problems += _check(k, v, spec)
    if "name" not in raw:
        problems.append("name: required")
    seeds, confirm = raw.get("seeds", DEFAULTS["seeds"]), raw.get("confirm_seeds", DEFAULTS["confirm_seeds"])
    if isinstance(seeds, list) and isinstance(confirm, list) and set(seeds) & set(confirm):
        problems.append(f"confirm_seeds: overlap with seeds {sorted(set(seeds) & set(confirm))} (they would share "
                        "result files, and the selection would see confirmation data)")
    # orderings the threat lattice and the knowledge comparison rely on
    b = {**DEFAULTS["budgets"], **(raw.get("budgets") or {})}
    pr = {**DEFAULTS["probes"], **(raw.get("probes") or {})}
    try:
        if b["small"] > b["realistic"]:
            problems.append("budgets: small must not exceed realistic (the realistic attacker includes the "
                            "limited-budget one's choices)")
        if not pr["limited_budget"] <= pr["realistic"] <= pr["adaptive"]:
            problems.append("probes: need limited_budget <= realistic <= adaptive (stronger threats probe more)")
        if pr["unaware"] != pr["realistic"]:
            problems.append("probes: unaware must equal realistic, or the unaware-vs-realistic comparison measures "
                            "probe count as well as knowledge")
    except TypeError:
        pass  # wrong types are reported above
    return problems


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


# Every source file the stored results depend on (the report and CLI are excluded: editing them must not force a
# recomputation). stats.py is included because the confirmation systems are selected with it during the run.
CODE_FILES = tuple(f"defenses/{m}.py" for m in ("attacks", "design", "featurize", "process", "runner", "stats",
                                                 "surfaces", "system")) + tuple(
    f"benchmark/{m}.py" for m in ("features", "handbook", "loaders", "registry", "runner", "schema", "splits")) + (
    "features.py", "sequence.py", "evaluate.py", "synth.py", "config.py")


def code_hash() -> str:
    """Hash of every source file results depend on, read from disk now. `run` computes it once at start, after
    every module the pipeline uses is imported, and stamps every seed with that value: a file edited while a run is
    going cannot relabel results computed by the code that was loaded."""
    pkg = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for name in CODE_FILES:
        f = pkg / name
        h.update(name.encode() + (f.read_bytes() if f.exists() else b"<missing>"))
    return h.hexdigest()[:16]


IMPORT_CODE_HASH = code_hash()  # the code this process loaded (every pipeline module is imported above)


def effective(cfg: dict) -> dict:
    """The configuration a run actually used (defaults merged in), without private keys."""
    return {k: v for k, v in cfg.items() if not k.startswith("_")}


def load_config(path) -> dict:
    with open(path, "rb") as f:
        raw = tomllib.load(f)
    problems = validate_config(raw)
    if problems:
        raise ValueError(f"{path}: invalid configuration:\n  " + "\n  ".join(problems))
    cfg = _merge(DEFAULTS, raw)
    cfg["_raw"] = raw
    cfg["_hash"] = hashlib.sha256(json.dumps(effective(cfg), sort_keys=True).encode()).hexdigest()[:16]
    cfg["_code_hash"] = IMPORT_CODE_HASH
    return cfg


# ------------------------------------------------------------------------------------------------ data
def load_dataset(key: str, dcfg: dict, seed: int) -> pd.DataFrame:
    params = dict(dcfg.get("params", {}))
    if dcfg.get("fresh_per_seed"):
        params["seed"] = int(dcfg.get("seed_offset", 1000)) + seed
    df = loaders.load(key, **params)
    if dcfg.get("block_rows"):
        b = int(dcfg["block_rows"])
        if (seed + 1) * b > len(df):
            raise ValueError(f"{key}: no disjoint block {seed} of {b} rows in {len(df)}")
        perm = np.random.default_rng(int(dcfg.get("block_seed", 0))).permutation(len(df))
        df = df.iloc[np.sort(perm[seed * b:(seed + 1) * b])].reset_index(drop=True)
    return df.reset_index(drop=True)


def attacker_split(train: np.ndarray, y: np.ndarray, t: np.ndarray, frac: float, seed: int):
    """Stratified attacker pool from the training window, and the pool's own train / val / cal (70/15/15,
    stratified: frauds are too few, and too unevenly spread in time, for a temporal split of a quarter of the
    training window)."""
    rng = np.random.default_rng(seed + 31)
    pick = np.zeros(len(train), bool)
    part = np.zeros(len(train), np.int8)
    for cls in (0, 1):
        idx = np.flatnonzero(y[train] == cls)
        chosen = rng.choice(idx, int(round(frac * len(idx))), replace=False)
        pick[chosen] = True
        a, b = int(round(0.7 * len(chosen))), int(round(0.85 * len(chosen)))
        part[chosen[a:b]], part[chosen[b:]] = 1, 2
    pool, defender = train[pick], train[~pick]
    parts = [np.sort(train[pick & (part == k)]) for k in (0, 1, 2)]
    return defender, pool, parts[0], parts[1], parts[2]


def shift_frame(key: str, df: pd.DataFrame, mask: np.ndarray, factor: float) -> pd.DataFrame:
    out = df.copy()
    for c in SHIFT_COLUMNS[key]:
        out.loc[mask, c] = out.loc[mask, c].to_numpy(float) * factor
    return out


@dataclass
class Context:
    key: str
    seed: int
    phase: str
    cfg: dict
    dcfg: dict
    df: pd.DataFrame
    y: np.ndarray
    t: np.ndarray
    idx: dict
    feat: featurize.Featurizer
    X: pd.DataFrame
    cols: dict
    ood_cols: dict
    surfaces: dict
    seg: dict
    meta: dict = field(default_factory=dict)

    def rows(self, which) -> pd.DataFrame:
        return self.df.iloc[which]


def prepare(key: str, dcfg: dict, cfg: dict, seed: int, phase: str, refreeze: bool = False,
            frozen_path: Path | None = None) -> Context | dict:
    spec = dreg.get(key)
    df = load_dataset(key, dcfg, seed)
    schema.validate_or_raise(df, key)
    sspec = split_spec("temporal", dcfg)
    parts = splits.make_split(df, sspec)
    splits.assert_disjoint(parts)
    y, t = df["label"].to_numpy(), df["event_time"].to_numpy(float)
    defender, pool, a_tr, a_val, a_cal = attacker_split(parts["train"], y, t, cfg["attacker"]["pool_fraction"], seed)
    keep = float(dcfg.get("legit_train_fraction", 1.0))  # negative downsampling of training rows only
    if keep < 1.0:
        rng = np.random.default_rng(seed + 41)
        defender = np.sort(defender[(y[defender] == 1) | (rng.random(len(defender)) < keep)])
        a_tr = np.sort(a_tr[(y[a_tr] == 1) | (rng.random(len(a_tr)) < keep)])
    idx = {"def": {"train": defender, "val": parts["val"], "cal": parts["cal"]},
           "atk": {"train": a_tr, "val": a_val, "cal": a_cal}, "pool": pool, "test": parts["test"]}
    frauds = {"defender": defender, "val": parts["val"], "cal": parts["cal"], "test": parts["test"],
              "atk_train": a_tr, "atk_val": a_val, "atk_cal": a_cal}
    counts = {k: int(y[v].sum()) for k, v in frauds.items()}
    meta = {"dataset": key, "seed": seed, "phase": phase, "rows": len(df), "fraud_rate": float(y.mean()),
            "frauds": counts, "sizes": {k: int(len(v)) for k, v in frauds.items()}, "split": sspec.to_dict()}
    short = [k for k, need in MIN_FRAUDS.items() if counts[k] < need]
    if short:
        return {**meta, "skipped": f"too few frauds in {short}"}
    desc = splits.describe(df, parts)
    frozen = splits.check_frozen(f"{key}@seed{seed}", schema.content_fingerprint(df), sspec, desc, refreeze=refreeze,
                                 path=frozen_path or FROZEN_DIR / cfg["name"] / f"{key}.json")
    meta["frozen"] = frozen["status"]
    # seeds whose test rows hold the same data share bootstrap weights (stats.py); hashed by content, because row
    # ids are positions and two fresh draws can share them
    meta["test_hash"] = hashlib.sha256(
        pd.util.hash_pandas_object(df.iloc[parts["test"]], index=False).to_numpy().tobytes()).hexdigest()[:16]
    feat = featurize.make(spec, df)
    X = feat.transform_full(df)
    native = list(feat.columns)
    robust = surfaces.robust_columns(surfaces.SURFACES[key], native, feat.extras)
    cols = {0: native, 1: robust}
    skip = set(feat.time_like) | set(feat.cumulative)
    ood_cols = {r: [c for c in cols[r] if c not in skip] for r in cols}
    surf = {"def": surfaces.surface_for(key, df.iloc[defender], salt=2 * seed + 1),
            "atk": surfaces.surface_for(key, df.iloc[pool], salt=2 * seed + 2)}
    seg = {s: system.segmenter(key, df.iloc[idx[s]["train"]]) for s in ("def", "atk")}
    meta["columns"] = {"native": native, "robust": robust, "ood": ood_cols}
    return Context(key, seed, phase, cfg, dcfg, df, y, t, idx, feat, X, cols, ood_cols, surf, seg, meta)


# ------------------------------------------------------------------------------------------------ models
def red_team(ctx: Context, s: str, models: system.Models, threshold: float, fraud_rows: np.ndarray,
             exclude: tuple[str, ...] = ()):
    """Adversarial examples: per training fraud, the best realistic plan within the realistic budget against the
    system's own model (white-box on itself); only plans that move value under the block threshold are kept.
    `exclude` withholds levers from the red team (the generalisation control)."""
    grid = attacks.build_grid(ctx.surfaces[s], ctx.rows(fraud_rows), realistic_only=True, exclude=exclude)
    Xg = ctx.feat.transform_full(grid.rows)
    p = models.base.predict_proba(Xg[models.cols])[:, 1]
    out = attacks.outcomes(grid, p >= threshold, np.zeros(len(p), bool), 0.0)
    u = attacks.utility(grid, out["stolen"])
    u[grid.effort > ctx.cfg["budgets"]["realistic"] + 1e-9] = -np.inf
    choice = np.argmax(u, axis=0)
    f = np.arange(grid.n)
    keep = (choice != 0) & (out["stolen"][choice, f] > 0)
    rows = [grid.start[choice[i]] + j * grid.n + i for i in np.flatnonzero(keep) for j in range(grid.k[choice[i]])]
    clean_missed = int((out["stolen"][0] > 0).sum())
    return Xg.iloc[rows], {"frauds": int(grid.n), "missed_clean": clean_missed, "evasions": int(keep.sum()),
                           "examples": len(rows)}


def fit_system(ctx: Context, s: str) -> tuple[dict, dict]:
    cfg = ctx.cfg
    tr, va = ctx.idx[s]["train"], ctx.idx[s]["val"]
    seed_s = ctx.seed if s == "def" else ctx.seed + 7919  # the attacker's seeds are its own
    rng = np.random.default_rng(seed_s + 5)
    train_frauds = tr[ctx.y[tr] == 1]
    red = np.sort(rng.choice(train_frauds, min(len(train_frauds), cfg["attacker"]["redteam_frauds"]), replace=False))
    models, info = {}, {}
    for R in (0, 1):
        t0 = time.perf_counter()
        ood = system.OOD(ctx.X.iloc[tr], ctx.ood_cols[R], seed_s, cfg["ood"]["n_estimators"])
        t_ood = time.perf_counter() - t0
        m0 = system.fit_models(ctx.X.iloc[tr], ctx.y[tr], ctx.cols[R], cfg, seed_s, ood)
        thr = system.cost_threshold(ctx.y[va], m0.base.predict_proba(ctx.X.iloc[va][ctx.cols[R]])[:, 1],
                                    cfg["cost"]["fraud"], cfg["cost"]["false_block"])
        t0 = time.perf_counter()
        X_adv, rinfo = red_team(ctx, s, m0, thr, red)
        t_red = time.perf_counter() - t0
        m1 = system.fit_models(ctx.X.iloc[tr], ctx.y[tr], ctx.cols[R], cfg, seed_s, ood, X_adv)
        models[(0, R)], models[(1, R)] = m0, m1
        info[f"R{R}"] = {"ood_seconds": t_ood, "redteam_seconds": t_red, "redteam": rinfo,
                         "fit_seconds": {"A0": m0.fit_seconds, "A1": m1.fit_seconds}}
        if R == 0 and s == "def":  # the generalisation control: the red team lacks one lever
            lever = surfaces.HOLDOUT[ctx.key]
            X_ho, hinfo = red_team(ctx, s, m0, thr, red, exclude=(lever,))
            models[("a", 0)] = system.fit_models(ctx.X.iloc[tr], ctx.y[tr], ctx.cols[0], cfg, seed_s, ood, X_ho)
            info["holdout"] = {"lever": lever, "redteam": hinfo}
        elif R == 0:  # the attacker knows adversarial training is used, not what its red team left out
            models[("a", 0)] = m1
    return models, info


def variant(cell) -> tuple:
    """Which fitted model variant a cell uses."""
    return ("a", 0) if "a" in cell else (int("A" in cell), int("R" in cell))


SIGNAL_KEYS = ("p", "std", "ood", "seg", "u")


def _concat(a: dict, b: dict) -> dict:
    return {k: np.concatenate([a[k], b[k]]) for k in SIGNAL_KEYS}


def _take(sig: dict, idx: np.ndarray) -> dict:
    return {k: sig[k][idx] for k in SIGNAL_KEYS}


def _salt(ctx: Context, s: str) -> int:
    return ctx.seed if s == "def" else ctx.seed + 7919  # each system's private seed (tie-breaks at cut-offs)


def _sig(ctx: Context, s: str, models: system.Models, X: pd.DataFrame, rows: pd.DataFrame, y=None) -> dict:
    out = system.signals(models, X, ctx.seg[s](rows), _salt(ctx, s))
    if y is not None:
        out["y"] = np.asarray(y)
    return out


def clusters(key: str, rows: pd.DataFrame, fraud: bool) -> np.ndarray:
    """Bootstrap resampling unit per row (int64 hash of a label): rows of one unit move together. Frauds of one
    compromised terminal or customer (handbook scenarios 2 and 3) or into one mule account (PaySim destinations)
    are one campaign, not independent draws; legitimate rows of one customer share a unit with each other and with
    that customer's frauds; rows without an entity id (ULB, BAF) are their own unit."""
    rid = rows["row_id"].astype(str).to_numpy(dtype=str)
    src = rows["src_id"].fillna("").astype(str).to_numpy(dtype=str) if "src_id" in rows else np.full(len(rows), "")
    dst = rows["dst_id"].fillna("").astype(str).to_numpy(dtype=str) if "dst_id" in rows else np.full(len(rows), "")
    lab = np.char.add("row:", rid).astype(object)
    if fraud:
        if "meta__scenario" in rows:
            sc = rows["meta__scenario"].to_numpy()
            lab = np.where((sc == 2) & (dst != ""), np.char.add("dst:", dst).astype(object), lab)
            lab = np.where((sc == 3) & (src != ""), np.char.add("src:", src).astype(object), lab)
        elif key in ("synthetic_paysim", "paysim"):
            lab = np.where(dst != "", np.char.add("dst:", dst).astype(object), lab)
    else:
        lab = np.where(src != "", np.char.add("src:", src).astype(object), lab)
    return pd.util.hash_array(lab.astype(object)).view(np.int64)


# ------------------------------------------------------------------------------------------------ one seed
def evaluate_seed(ctx: Context, cells: list[frozenset], log=print) -> tuple[dict, dict]:
    cfg, y = ctx.cfg, ctx.y
    t_start = time.perf_counter()
    fitted, fit_info = {}, {}
    for s in ("def", "atk"):
        fitted[s], fit_info[s] = fit_system(ctx, s)
    log(f"  {ctx.key} seed {ctx.seed}: models fitted ({time.perf_counter() - t_start:.0f}s)")

    test = ctx.idx["test"]
    test_l, test_f = test[y[test] == 0], test[y[test] == 1]
    rng = np.random.default_rng(ctx.seed + 101)
    att = np.sort(rng.choice(test_f, min(len(test_f), cfg["attacker"]["max_frauds"]), replace=False))
    grid = attacks.build_grid(ctx.surfaces["atk"], ctx.rows(att))
    t0 = time.perf_counter()
    Xg = ctx.feat.transform_full(grid.rows)
    t_feat_grid = time.perf_counter() - t0

    shift_mask = ctx.t >= ctx.t[test].min()
    df_s = shift_frame(ctx.key, ctx.df, shift_mask, cfg["shift"]["amount_factor"])
    feat_s = featurize.make(ctx.feat.spec, df_s)
    X_sl, X_sf = feat_s.transform_full(df_s.iloc[test_l]), feat_s.transform_full(df_s.iloc[att])

    S = {"def": {}, "atk": {}}
    for s in ("def", "atk"):
        ii = ctx.idx[s]
        for v, m in fitted[s].items():
            S[s][v] = {"val": _sig(ctx, s, m, ctx.X.iloc[ii["val"]], ctx.rows(ii["val"]), y[ii["val"]]),
                       "cal": _sig(ctx, s, m, ctx.X.iloc[ii["cal"]], ctx.rows(ii["cal"]), y[ii["cal"]]),
                       "grid": _sig(ctx, s, m, Xg, grid.rows)}
    for v, m in fitted["def"].items():
        S["def"][v]["legit"] = _sig(ctx, "def", m, ctx.X.iloc[test_l], ctx.rows(test_l))
        S["def"][v]["shift_legit"] = _sig(ctx, "def", m, X_sl, df_s.iloc[test_l])
        S["def"][v]["shift_fraud"] = _sig(ctx, "def", m, X_sf, df_s.iloc[att])
    log(f"  {ctx.key} seed {ctx.seed}: signals for {len(grid.rows)} grid rows ({time.perf_counter() - t_start:.0f}s)")

    model_info = model_diagnostics(ctx, fitted, test)
    scripted = np.array(sorted(grid.scripted.values()))
    draw = np.random.default_rng(ctx.seed + 202).choice(scripted, size=grid.n)
    n_c, n_l, n_f = len(cells), len(test_l), grid.n
    rows_l, rows_f = ctx.rows(test_l), ctx.rows(test_f)
    arrays = {"cells": np.array([system.code(c) for c in cells]),
              "legit_action": np.zeros((n_c, n_l), np.int8), "shift.legit_action": np.zeros((n_c, n_l), np.int8),
              "legit_time": ctx.t[test_l].astype(np.float64), "fraud_time": ctx.t[att].astype(np.float64),
              "fraud_index": np.searchsorted(test_f, att).astype(np.int64),  # position among all test frauds
              # bootstrap units (stats.py) for every legitimate row and every test fraud, and each fraud's amount
              # (for the amount-weighted sensitivity; NaN where the dataset has none)
              "legit_cluster": clusters(ctx.key, rows_l, False), "fraud_cluster_all": clusters(ctx.key, rows_f, True),
              "fraud_amount_all": rows_f["amount"].to_numpy(np.float64)}
    for th in attacks.THREATS:
        for m in ("stolen", "catch", "deferred", "blocked", "predicted"):
            arrays[f"{th}.{m}"] = np.zeros((n_c, n_f), np.float32)
        arrays[f"{th}.plan"] = np.zeros((n_c, n_f), np.int16)
    for m in ("stolen", "catch", "deferred", "blocked"):
        arrays[f"shift.{m}"] = np.zeros((n_c, n_f), np.float32)
    # capacity reference traffic: the clean test window for the defender (legitimate rows plus the clean frauds),
    # its amount-shifted version under the shift, and the attacker's own validation data for its surrogate
    ident = np.arange(grid.start[0], grid.start[0] + grid.n)  # plan 0 is the identity plan: the clean frauds
    ref_def = {v: _concat(S["def"][v]["legit"], _take(S["def"][v]["grid"], ident)) for v in S["def"]}
    ref_shift = {v: _concat(S["def"][v]["shift_legit"], S["def"][v]["shift_fraud"]) for v in S["def"]}
    # the unaware attacker's view: a surrogate of the undefended model at the defender's baseline operating point
    base_d = system.fit_policy(frozenset(), S["def"][(0, 0)]["val"], S["def"][(0, 0)]["cal"], cfg)
    base_a = system.fit_policy(frozenset(), S["atk"][(0, 0)]["val"], S["atk"][(0, 0)]["cal"], cfg, template=base_d)
    sa0 = S["atk"][(0, 0)]
    out_base = attacks.outcomes(grid, *base_a.decide(sa0["grid"], cut=base_a.cutoffs(sa0["val"])), 0.0)
    u_base = attacks.utility(grid, out_base["stolen"])
    policies, decide_ms, u_s_base = {}, [], None
    for ci, cell in enumerate(cells):
        v = variant(cell)
        sd, sa = S["def"][v], S["atk"][v]
        pol_d = system.fit_policy(cell, sd["val"], sd["cal"], cfg)
        pol_a = system.fit_policy(cell, sa["val"], sa["cal"], cfg, template=pol_d)
        res = system.resolution(cell, cfg)
        cut_d, cut_s, cut_a = pol_d.cutoffs(ref_def[v]), pol_d.cutoffs(ref_shift[v]), pol_a.cutoffs(sa["val"])
        t0 = time.perf_counter()
        arrays["legit_action"][ci] = pol_d.actions(sd["legit"], cut=cut_d)
        decide_ms.append((time.perf_counter() - t0) * 1e6 / max(n_l, 1))
        arrays["shift.legit_action"][ci] = pol_d.actions(sd["shift_legit"], cut=cut_s)
        bs, ds = pol_d.decide(sd["shift_fraud"], cut=cut_s)
        passp = np.where(bs, 0.0, np.where(ds, 1 - res.stop, 1.0))
        arrays["shift.stolen"][ci], arrays["shift.catch"][ci] = passp, 1 - passp
        arrays["shift.deferred"][ci], arrays["shift.blocked"][ci] = ds, bs
        out_t = attacks.outcomes(grid, *pol_d.decide(sd["grid"], cut=cut_d), res.stop)
        out_s = attacks.outcomes(grid, *pol_a.decide(sa["grid"], cut=cut_a), res.stop)
        u_t, u_s = attacks.utility(grid, out_t["stolen"]), attacks.utility(grid, out_s["stolen"])
        if system.code(cell) == "-":
            u_s_base = u_s  # the attacker's view of the undefended system, for the process-layer poisoners
        for th, ch in attacks.choose_all(grid, u_s, u_t, cfg["budgets"], cfg["probes"], draw, u_base).items():
            r = attacks.realised(out_t, ch)
            for m in ("stolen", "catch", "deferred", "blocked"):
                arrays[f"{th}.{m}"][ci] = r[m]
            view = out_base if attacks.THREATS[th].model == "baseline" else out_s  # what the attacker expected
            arrays[f"{th}.predicted"][ci] = attacks.realised(view, ch)["stolen"]
            arrays[f"{th}.plan"][ci] = ch
        policies[system.code(cell)] = {"def": pol_d.summary(), "atk": pol_a.summary(),
                                       "realised_share": {"clean": float((arrays["legit_action"][ci] == system.DEFER)
                                                                         .mean()),
                                                          "shift": float((arrays["shift.legit_action"][ci]
                                                                          == system.DEFER).mean())}}
    log(f"  {ctx.key} seed {ctx.seed}: {n_c} cells x {len(attacks.THREATS)} threats "
        f"({time.perf_counter() - t_start:.0f}s)")

    lat = {f"A{A}R{R}": system.latency(fitted["def"][(A, R)], ctx.X.iloc[test[:5000]])
           for A in (0, 1) for R in (0, 1)}
    t0 = time.perf_counter()
    ctx.feat.transform_full(ctx.rows(test[:2000]))
    lat["features_batch_ms_per_1000"] = (time.perf_counter() - t0) * 1000 * 1000 / min(len(test), 2000)
    lat["decision_us_per_row"] = dict(zip([system.code(c) for c in cells], map(float, decide_ms), strict=True))
    meta = {**ctx.meta, "n_legit": int(n_l), "n_fraud_total": int(len(test_f)), "n_fraud_sub": int(n_f),
            "grid": {"plans": grid.plans, "effort": grid.effort.tolist(), "realistic": grid.realistic.tolist(),
                     "pieces": grid.k.tolist(), "scripted": grid.scripted, "rows": int(len(grid.rows)),
                     "feature_seconds": t_feat_grid},
            "models": model_info, "fit": fit_info, "latency": lat, "policies": policies,
            "seconds": time.perf_counter() - t_start}
    # reused by the process experiments
    ctx._fitted, ctx._signals, ctx._grid, ctx._Xg = fitted, S, grid, Xg
    ctx._X_shift_legit, ctx._X_shift_fraud = X_sl, X_sf
    ctx._test_l, ctx._att = test_l, att
    bi = [system.code(c) for c in cells].index("-")
    ctx._poison_plan = int(arrays["defense_aware.plan"][bi][0])
    # a poisoner that knows the release gate's scripted-playbook check shapes its poison like its best evasion
    # outside the playbook (the defense-aware rule, playbook plans excluded)
    ok = grid.realistic & (grid.effort <= cfg["budgets"]["realistic"] + 1e-9)
    ok[sorted(grid.scripted.values())] = False
    ok[0] = False  # the identity plan is the unreported poison already
    ctx._gate_aware_plan = (int(np.argmax(np.where(ok, u_s_base.mean(axis=1), -np.inf)))
                            if ok.any() and u_s_base is not None else None)
    ch = arrays["realistic.plan"][bi].astype(np.int64)
    ctx._campaign_rows = np.array([grid.start[ch[i]] + j * grid.n + i for i in range(grid.n)
                                   for j in range(grid.k[ch[i]])])
    return arrays, meta


def model_diagnostics(ctx: Context, fitted: dict, test: np.ndarray) -> dict:
    """Clean test quality of every variant, and how closely the attacker's surrogate tracks the defender's model."""
    y = ctx.y[test]
    out = {}
    for v in fitted["def"]:
        md, ma = fitted["def"][v], fitted["atk"][v]
        Xt = ctx.X.iloc[test]
        pd_, pa = md.base.predict_proba(Xt[md.cols])[:, 1], ma.base.predict_proba(Xt[ma.cols])[:, 1]
        cal = ctx.idx["def"]["cal"]
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
            md.base.predict_proba(ctx.X.iloc[cal][md.cols])[:, 1], ctx.y[cal])
        out[f"A{v[0]}R{v[1]}"] = {
            "pr_auc": float(average_precision_score(y, pd_)), "surrogate_pr_auc": float(average_precision_score(y, pa)),
            "surrogate_spearman": float(spearmanr(pd_, pa).statistic),
            "brier_raw": float(np.mean((pd_ - y) ** 2)), "brier_cal": float(np.mean((iso.predict(pd_) - y) ** 2)),
            "n_adversarial": md.n_adversarial, "n_members": len(md.members), "n_iter": int(md.base.n_iter_),
            "fit_seconds": md.fit_seconds}
    return out


def _save(path: Path, arrays: dict, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **arrays)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=1, default=_json_default))


def _json_default(o):
    if isinstance(o, np.integer | np.bool_):
        return o.item()
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, frozenset | set | tuple):
        return sorted(o) if isinstance(o, frozenset | set) else list(o)
    raise TypeError(type(o))


def environment() -> dict:
    return {"git": git_state(), "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "sklearn": sklearn.__version__, "platform": platform.platform()}


def _stamp(cfg: dict) -> dict:
    """What every saved seed records about how it was produced."""
    return {"config_hash": cfg["_hash"], "code_hash": cfg["_code_hash"], "config": cfg["_raw"],
            "effective_config": effective(cfg), "environment": environment()}


def current(meta: dict, cfg: dict) -> bool:
    return meta.get("config_hash") == cfg["_hash"] and meta.get("code_hash") == cfg["_code_hash"]


def run_seed(key: str, cfg: dict, seed: int, phase: str, cells: list[frozenset], run_dir: Path,
             refreeze: bool = False, force: bool = False, frozen_path: Path | None = None, log=print) -> dict:
    path = run_dir / key / f"seed{seed}"
    if path.with_suffix(".json").exists() and not force:
        old = json.loads(path.with_suffix(".json").read_text())
        have = set(old.get("cells", []))
        # a dataset that was unavailable may have been downloaded since: only deterministic skips are reused
        reusable_skip = old.get("skipped") and not str(old["skipped"]).startswith("unavailable")
        if current(old, cfg) and old.get("phase") == phase and (
                reusable_skip or (not old.get("skipped") and have >= {system.code(c) for c in cells})):
            log(f"  {key} seed {seed}: reusing saved results")
            return old
    dcfg = cfg["datasets"][key]
    try:
        ctx = prepare(key, dcfg, cfg, seed, phase, refreeze, frozen_path)
    except loaders.DatasetUnavailable as e:
        meta = {"dataset": key, "seed": seed, "phase": phase, "skipped": f"unavailable: {e}"}
        log(f"  {key} seed {seed}: skipped ({meta['skipped']})")
        _save(path, {"cells": np.array([])}, {**meta, **_stamp(cfg)})
        return meta
    if isinstance(ctx, dict):
        log(f"  {key} seed {seed}: skipped ({ctx['skipped']})")
        _save(path, {"cells": np.array([])}, {**ctx, **_stamp(cfg)})
        return ctx
    arrays, meta = evaluate_seed(ctx, cells, log)
    if cfg["process"]["enabled"]:  # every seed: the process layer has no selection step, seeds replicate it
        t0 = time.perf_counter()
        meta["process"] = process.run_all(ctx, log)
        log(f"  {key} seed {seed}: process experiments ({time.perf_counter() - t0:.0f}s)")
    meta.update(_stamp(cfg))  # analysis re-costs stored outcomes with the configuration that produced them
    meta["cells"] = [system.code(c) for c in cells]
    _save(path, arrays, meta)
    return meta


def screening_seeds(run_dir: Path, cfg: dict, keys: list[str]) -> dict:
    """The screening results the selection may use: exactly the configured screening seeds of the configured
    datasets, produced by this configuration and this code. A configured seed that is missing, stale (other code
    or configuration) or saved under another phase is an error, never silently left out or mixed in; a seed whose
    dataset was skipped is left out."""
    out, problems = {}, []
    for key in keys:
        for seed in cfg["seeds"]:
            p = run_dir / key / f"seed{seed}.json"
            if not p.exists():
                problems.append(f"{key} seed {seed}: no saved result")
                continue
            meta = json.loads(p.read_text())
            if not current(meta, cfg):
                problems.append(f"{key} seed {seed}: saved by other code or configuration "
                                f"(code {meta.get('code_hash')}, config {meta.get('config_hash')})")
            elif meta.get("phase") != "screen":
                problems.append(f"{key} seed {seed}: saved as phase {meta.get('phase')!r}")
            elif meta.get("dataset") != key or meta.get("seed") != seed:
                problems.append(f"{key} seed {seed}: the file records {meta.get('dataset')} seed {meta.get('seed')}")
            elif str(meta.get("skipped", "")).startswith("unavailable") and dreg.get(key).available():
                problems.append(f"{key} seed {seed}: screening skipped it as unavailable, and the data is available "
                                "now; re-run --phase screen")
            elif not meta.get("skipped"):  # only this canonical file, never copies or misfiled outcomes
                arrays = dict(np.load(p.with_suffix(".npz"), allow_pickle=False))
                out.setdefault(key, []).append(
                    stats.SeedOutcome(key, seed, "screen", list(arrays["cells"]), meta, arrays))
    if problems:
        raise RuntimeError("cannot select confirmation systems from incomplete screening results:\n  "
                           + "\n  ".join(problems))
    return out


# ------------------------------------------------------------------------------------------------ the run
def run(config_path, only: list[str] | None = None, refreeze: bool = False, force: bool = False,
        results_dir: Path | None = None, frozen_path: Path | None = None, phases=("screen", "confirm"),
        log=print, seeds: list[int] | None = None) -> Path:
    """Screening seeds, then selection, then confirmation seeds. Phases, datasets (`only`) and seeds (`seeds`) can
    run in separate processes because each seed's results are saved; the selection always uses every configured
    screening seed of every configured dataset, so it is the same whichever process computes it."""
    cfg = load_config(config_path)
    if code_hash() != cfg["_code_hash"]:
        raise RuntimeError("source files changed since this process imported them; start a new process")
    run_dir = Path(results_dir or RESULTS_DIR) / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    keys = [k for k in cfg["datasets"] if not only or k in only]
    unknown = set(seeds or ()) - set(cfg["seeds"]) - set(cfg["confirm_seeds"])
    if unknown:
        raise ValueError(f"seeds {sorted(unknown)} are not configured screening or confirmation seeds")
    t_run = time.perf_counter()
    with threadpool_limits(int(cfg["threads"])):
        return _run(cfg, run_dir, keys, phases, refreeze, force, frozen_path, log, t_run, seeds)


def _run(cfg, run_dir, keys, phases, refreeze, force, frozen_path, log, t_run, seeds=None) -> Path:
    base_cells = design.all_cells()
    pick = (lambda ss: [s for s in ss if seeds is None or s in seeds])  # noqa: E731
    log(f"defense run {cfg['name']}: {len(keys)} datasets, screening seeds {pick(cfg['seeds'])}, "
        f"confirmation seeds {pick(cfg['confirm_seeds'])}, {len(base_cells)} pre-specified systems, "
        f"code {cfg['_code_hash']}")
    if "screen" in phases:
        for key in keys:
            for seed in pick(cfg["seeds"]):
                run_seed(key, cfg, seed, "screen", base_cells, run_dir, refreeze, force, frozen_path, log)
    if "confirm" not in phases:
        return run_dir
    # the selection always sees every configured dataset's screening seeds, even when this process confirms a few
    selection = stats.select(screening_seeds(run_dir, cfg, list(cfg["datasets"])), cfg)
    selection.update({"code_hash": cfg["_code_hash"], "config_hash": cfg["_hash"]})
    (run_dir / "selection.json").write_text(json.dumps(selection, indent=1))
    extra = [system.parse(c) for c in selection["cells"]]
    confirm_cells = design.all_cells(extra)
    for key in keys:
        for seed in pick(cfg["confirm_seeds"]):
            run_seed(key, cfg, seed, "confirm", confirm_cells, run_dir, refreeze, force, frozen_path, log)
    manifest = {"name": cfg["name"], **_stamp(cfg), "datasets": list(cfg["datasets"]), "selection": selection,
                "seconds": time.perf_counter() - t_run, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=_json_default))
    return run_dir
