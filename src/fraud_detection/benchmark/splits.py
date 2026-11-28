"""Splits with separate train, validation, calibration and test partitions, and frozen test sets.

Methods:
- "temporal": partitions are consecutive time windows (train earliest, test latest). Boundaries are time values, so
  no timestamp is shared across partitions. An optional `gap` (seconds) drops the rows just before the test window, the
  way a label-feedback delay hides the most recent labels from whoever trains the model that will be deployed.
- "temporal_grouped": temporal windows, and entities (the `group` column: src_id or dst_id) are hashed into
  disjoint pools: train rows come from train-pool entities in the train window, validation and calibration rows from
  the held-out pool, test rows from the test pool in the test window. No test entity was seen in training, and time
  only moves forward. Rows outside their entity's assigned window are dropped, and the counts say how many.
- "random": stratified random partitions. Kept only as the comparison that shows how optimistic random evaluation is.

Freezing: every split records, per partition, the row count, fraud count, time range and a SHA-256 of its sorted
row ids. benchmarks/frozen_splits.json is committed; a later run whose test partition hashes differently fails
unless it is explicitly re-frozen.
"""

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from fraud_detection import config

FROZEN_PATH = config.ROOT / "benchmarks" / "frozen_splits.json"
PARTS = ("train", "val", "cal", "test")


class FrozenSplitMismatch(RuntimeError):
    """A test set differs from the frozen one."""


@dataclass(frozen=True)
class SplitSpec:
    name: str
    method: str
    fractions: tuple[float, float, float, float] = (0.6, 0.1, 0.1, 0.2)
    group: str = ""  # canonical column for temporal_grouped: "src_id" or "dst_id"
    group_fractions: tuple[float, float, float] = (0.6, 0.2, 0.2)  # train / val+cal / test entity pools
    gap: float = 0.0
    time_boundaries: tuple[float, ...] = ()  # explicit event_time boundaries (train|val|cal|test), overrides fractions
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _time_boundaries(t: np.ndarray, spec: SplitSpec) -> np.ndarray:
    if spec.time_boundaries:
        return np.asarray(spec.time_boundaries, dtype=float)
    q = np.cumsum(spec.fractions)[:-1]
    return np.quantile(t, q)


def _window(t: np.ndarray, b: np.ndarray, gap: float) -> np.ndarray:
    """Partition index 0..3 per row from boundaries; -1 for rows in the gap before the test window."""
    w = np.searchsorted(b, t, side="right")
    if gap > 0:
        w[(w < 3) & (t >= b[-1] - gap)] = -1
    return w


def _pool(groups: pd.Series, fractions, seed: int) -> np.ndarray:
    """Deterministic entity pool 0 (train), 1 (val+cal), 2 (test) from a salted hash of the id."""
    h = pd.util.hash_pandas_object(groups.astype(str) + f"#{seed}", index=False).to_numpy()
    u = (h % 10_000_000) / 10_000_000.0
    edges = np.cumsum(fractions)[:-1]
    return np.searchsorted(edges, u, side="right")


def make_split(df: pd.DataFrame, spec: SplitSpec) -> dict[str, np.ndarray]:
    """Row positions per partition."""
    t = df["event_time"].to_numpy(dtype=float)
    if spec.method == "random":
        rng = np.random.default_rng(spec.seed)
        y = df["label"].to_numpy()
        part = np.empty(len(df), dtype=int)
        for cls in (0, 1):
            idx = np.flatnonzero(y == cls)
            rng.shuffle(idx)
            cuts = (np.cumsum(spec.fractions)[:-1] * len(idx)).astype(int)
            for k, chunk in enumerate(np.split(idx, cuts)):
                part[chunk] = k
        return {p: np.flatnonzero(part == k) for k, p in enumerate(PARTS)}
    w = _window(t, _time_boundaries(t, spec), spec.gap)
    if spec.method == "temporal":
        return {p: np.flatnonzero(w == k) for k, p in enumerate(PARTS)}
    if spec.method == "temporal_grouped":
        if not spec.group or (df[spec.group] == "").all():
            raise ValueError(f"split {spec.name}: grouped split needs entity ids in {spec.group!r}")
        pool = _pool(df[spec.group], spec.group_fractions, spec.seed)
        want = {"train": (0, 0), "val": (1, 1), "cal": (2, 1), "test": (3, 2)}
        return {p: np.flatnonzero((w == wi) & (pool == pi)) for p, (wi, pi) in want.items()}
    raise ValueError(f"unknown split method {spec.method!r}")


def describe(df: pd.DataFrame, parts: dict[str, np.ndarray]) -> dict:
    out = {}
    for p, idx in parts.items():
        ids = np.sort(df["row_id"].to_numpy()[idx])
        t = df["event_time"].to_numpy()[idx]
        out[p] = {"rows": int(len(idx)), "frauds": int(df["label"].to_numpy()[idx].sum()),
                  "time_range": [float(t.min()), float(t.max())] if len(t) else None,
                  "row_hash": hashlib.sha256(ids.tobytes()).hexdigest()[:16]}
    out["dropped_rows"] = int(len(df) - sum(len(v) for v in parts.values()))
    return out


def check_frozen(dataset: str, data_fingerprint: str, spec: SplitSpec, desc: dict, refreeze: bool = False,
                 path=None) -> dict:
    """Compare a split's test partition with the frozen record; record it if new or if re-freezing."""
    path = path or FROZEN_PATH
    frozen = json.loads(path.read_text()) if path.exists() else {}
    key = f"{dataset}/{spec.name}"
    entry = {"data_fingerprint": data_fingerprint, "split": spec.to_dict(), "test": desc["test"],
             "partitions": {p: {k: desc[p][k] for k in ("rows", "frauds", "row_hash")} for p in PARTS}}
    if key in frozen and not refreeze:
        old = frozen[key]
        if old["test"]["row_hash"] != desc["test"]["row_hash"] or old["data_fingerprint"] != data_fingerprint:
            raise FrozenSplitMismatch(
                f"{key}: test set differs from the frozen one (data {old['data_fingerprint']} -> {data_fingerprint}, "
                f"test hash {old['test']['row_hash']} -> {desc['test']['row_hash']}); re-run with --refreeze only if "
                "the change is intended, and say why in the commit")
        return {"status": "matches frozen", **entry}
    frozen[key] = entry
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(frozen, indent=2, sort_keys=True) + "\n")
    return {"status": "frozen now", **entry}


def assert_disjoint(parts: dict[str, np.ndarray]):
    seen = set()
    for p, idx in parts.items():
        s = set(idx.tolist())
        if seen & s:
            raise AssertionError(f"partition {p} overlaps an earlier partition")
        seen |= s
