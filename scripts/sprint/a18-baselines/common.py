"""Shared helpers for the A18 baseline comparison (docs/baseline_comparison.md).

Everything runs on the project's SYNTHETIC PaySim-shaped data (`fraud_detection.synth`), never on real PaySim:
- dataset 42 is the shipped file, read from data/processed/*.parquet (its random split is the project's own split);
- datasets 2001-2003 are fresh draws from the same generator with new seeds (new accounts, a new mule pool),
  processed as `data.main` processes the shipped file (leakage column dropped, history on the whole time-ordered file).

Splits (train / validation / test):
- random:   the project's stratified 70/15/15 (`data.split`), seed 42 for the shipped file, the data seed otherwise;
- temporal: steps <= q70 / <= q85 / later, as `drift.temporal_split` (train early, test late);
- grouped:  every destination account in exactly one split (destinations drawn uniformly 70/15/15), as A01's
            `exp_splits.grouped_split`.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import config, data, synth
from fraud_detection.drift import temporal_split
from fraud_detection.sequence import add_account_history

STUDY = "a18-baselines"
OUT = config.ROOT / "experiments" / "results" / STUDY
# Per-cell score arrays (too large to commit). `runs/` is gitignored and, unlike a temporary directory, survives a
# reboot: the first run of this study kept them under /tmp and lost them to a machine restart.
SCRATCH = Path(os.environ.get("A18_SCRATCH", str(config.ROOT / "runs" / "a18-baselines-scratch")))
SHIPPED = 42
FRESH = (2001, 2002, 2003)
SPLITS = ("random", "temporal", "grouped")
SPLIT_NAMES = ("train", "val", "test")


def ensure_xgboost_loadable():
    """Re-exec this interpreter with scikit-learn's bundled libomp on the dyld fallback path when xgboost's native
    library cannot load (no libomp.dylib on this machine). Nothing is installed or changed: the variable lives in this
    process only. The sprint wrapper runs Python through /bin/bash and nice, which strip DYLD_* variables, so the
    variable has to be set here, by the (unprotected) venv interpreter itself."""
    if os.environ.get("A18_XGB_REEXEC") == "1" or os.environ.get("A18_NO_XGB") == "1":
        return
    try:
        import xgboost  # noqa: F401
        return
    except Exception:
        pass
    import sklearn

    dylibs = Path(sklearn.__file__).parent / ".dylibs"
    if not (dylibs / "libomp.dylib").exists():
        return
    env = dict(os.environ, A18_XGB_REEXEC="1", DYLD_FALLBACK_LIBRARY_PATH=str(dylibs))
    os.execve(sys.executable, [sys.executable, *sys.argv], env)


def tuned_params() -> dict:
    return json.loads((config.MODELS_DIR / "tuned_params.json").read_text())["hist_gradient_boosting"]


def fresh_draw(seed: int, rows: int = 300_000, fraud_rate: float = 0.0013) -> pd.DataFrame:
    df = synth.generate(rows, fraud_rate, seed=seed).drop(columns=config.LEAKAGE_COLS)
    df["type"] = df["type"].astype("category")
    return add_account_history(df)  # on the whole time-ordered file, before splitting, as data.main does


def shipped_parts() -> list[pd.DataFrame]:
    return [pd.read_parquet(config.PROCESSED_DIR / f"{n}.parquet").reset_index(drop=True) for n in SPLIT_NAMES]


def grouped_split(df: pd.DataFrame, seed: int):
    rng = np.random.default_rng(seed)
    dests = df.nameDest.astype(str).unique()
    u = pd.Series(rng.random(len(dests)), index=dests)
    r = df.nameDest.astype(str).map(u).to_numpy()
    return df[r < 0.70], df[(r >= 0.70) & (r < 0.85)], df[r >= 0.85]


def cell_seeds(dataset: int, split: str) -> dict:
    """Split and model seeds of one cell. The shipped file's random split is the project's (seed 42) and its model
    seed 42 reproduces models/best.joblib; its grouped split uses A01's seed 0."""
    if dataset == SHIPPED:
        return {"split_seed": {"random": 42, "temporal": None, "grouped": 0}[split], "model_seed": 42}
    return {"split_seed": None if split == "temporal" else dataset, "model_seed": dataset}


def load_cell(dataset: int, split: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    seeds = cell_seeds(dataset, split)
    if dataset == SHIPPED:
        parts = shipped_parts()
        if split == "random":
            return tuple(parts)
        df = pd.concat(parts, ignore_index=True)  # same order as A01's processed_full()
    else:
        df = fresh_draw(dataset)
    if split == "random":
        parts = data.split(df, seed=seeds["split_seed"])
    elif split == "temporal":
        parts = temporal_split(df)
    elif split == "grouped":
        parts = grouped_split(df, seeds["split_seed"])
    else:
        raise ValueError(split)
    return tuple(p.reset_index(drop=True) for p in parts)


def cell_name(dataset: int, split: str) -> str:
    return f"d{dataset}_{split}"


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, np.bool_ | bool):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating | float):
        v = float(x)
        return v if np.isfinite(v) else (None if np.isnan(v) else ("inf" if v > 0 else "-inf"))
    return x


def write_json(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(jsonable(payload), indent=1) + "\n")
    return path
