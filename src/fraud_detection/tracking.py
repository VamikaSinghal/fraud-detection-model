"""Experiment provenance: every result saved with where it came from, and never silently overwritten.

The question this answers: given a number in a report, which code, data, split, seeds and configuration produced
it, and how long did it take? `record()` writes one JSON file per experiment under `experiments/registry/<study>/`
and stamps it automatically with the git commit (and whether tracked code differed from it; the files the pipeline
itself rewrites are listed apart, see `git_state`), the time, the Python and library versions, and a fingerprint of
the data it was given. A record is never overwritten: the file name
includes a hash of its content, and an existing file raises `FileExistsError`.

What it does not do: it does not run experiments, choose seeds or judge results. It stores what it is told,
adds what it can measure, and lets you compare records (`fraud-registry list | show | compare | validate`).

    from fraud_detection import tracking
    with tracking.Timer() as t:
        metrics = run_my_experiment(seed=0)
    tracking.record("seed_stability", study="a03-statistics", dataset="synthetic_paysim",
                    data_paths=["data/processed/test.parquet"], split="random 70/15/15", seeds=[0, 1, 2],
                    config={"rows": 300_000}, model="hist_gradient_boosting", metrics=metrics,
                    ci={"pr_auc": [0.85, 0.92]}, runtime_s=t.seconds)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import config as cfg
from fraud_detection import runlog

REQUIRED = ("experiment_id", "study", "name", "timestamp", "git", "dataset", "metrics")
FIELDS = (
    "experiment_id", "study", "name", "timestamp", "git", "environment", "dataset", "dataset_fingerprint",
    "split", "seeds", "config", "model", "features", "attack", "defense", "metrics", "ci", "runtime_s",
    "artifacts", "notes",
)


def registry_dir() -> Path:
    """Bound at call time so tests that move `config.ROOT` write inside their workspace."""
    return Path(cfg.ROOT) / "experiments" / "registry"


def git_state(root: Path | None = None) -> dict:
    """The commit and branch; `dirty`, whether a tracked file other than the pipeline's own outputs differs from the
    commit; and `regenerated`, which of those outputs (the generated documents, `reports/*.md`, README.md's summary
    block) differ from it. A pipeline run rewrites them, so they do not make the tree dirty (A20-11;
    `runlog.tracked_changes`). Each value is None where git cannot tell, for instance outside a checkout."""
    root = Path(root or cfg.ROOT)

    def run(*args):
        try:
            out = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    changes = runlog.tracked_changes(root)
    return {
        "commit": run("rev-parse", "HEAD"),
        "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None if changes is None else bool(changes["code"]),
        "regenerated": None if changes is None else changes["regenerated"],
    }


def environment() -> dict:
    import sklearn

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }


def file_fingerprint(paths) -> str | None:
    """SHA-256 over each file's name, size and content (directories are walked in sorted order)."""
    files = []
    for p in paths or ():
        p = Path(p)
        if p.is_dir():
            files.extend(sorted(q for q in p.rglob("*") if q.is_file()))
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(f"cannot fingerprint missing path: {p}")
    if not files:
        return None
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode())
        h.update(str(f.stat().st_size).encode())
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def frame_fingerprint(df: pd.DataFrame) -> str:
    """Order- and content-sensitive hash of a DataFrame (values and index), independent of how it was stored."""
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()


def _jsonable(x):
    """Convert numpy / pandas values to plain JSON; NaN and inf become None so the file stays valid JSON."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple | set):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, pd.DataFrame):
        return [_jsonable(r) for r in x.to_dict(orient="records")]
    if isinstance(x, pd.Series):
        return _jsonable(x.to_dict())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating | float):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, Path):
        return str(x)
    return x


class Timer:
    """`with Timer() as t: ...` then `t.seconds`."""

    def __enter__(self):
        self._start = time.perf_counter()
        self.seconds = None
        return self

    def __exit__(self, *exc):
        self.seconds = round(time.perf_counter() - self._start, 3)
        return False


def record(name: str, *, study: str, dataset: str, metrics: dict, data_paths=(), dataset_fingerprint: str | None = None,
           split=None, seeds=(), config=None, model=None, features=None, attack=None, defense=None, ci=None,
           runtime_s: float | None = None, artifacts=(), notes: str = "", registry: Path | None = None) -> Path:
    """Write one experiment record and return its path. Refuses to overwrite an existing record."""
    if not isinstance(metrics, dict) or not metrics:
        raise ValueError("metrics must be a non-empty dict")
    for label, value in (("name", name), ("study", study)):
        if not value or any(c in value for c in "/\\ "):
            raise ValueError(f"{label} must be a non-empty slug without spaces or slashes, got {value!r}")
    fingerprint = dataset_fingerprint or file_fingerprint(data_paths)
    artifact_rows = []
    for a in artifacts or ():
        a = Path(a)
        artifact_rows.append({"path": str(a), "sha256": file_fingerprint([a]) if a.exists() else None})
    now = datetime.now(UTC)
    body = {
        "study": study,
        "name": name,
        "timestamp": now.isoformat(timespec="seconds"),
        "git": git_state(),
        "environment": environment(),
        "dataset": dataset,
        "dataset_fingerprint": fingerprint,
        "split": split,
        "seeds": list(seeds) if seeds is not None else [],
        "config": config or {},
        "model": model,
        "features": features,
        "attack": attack,
        "defense": defense,
        "metrics": metrics,
        "ci": ci or {},
        "runtime_s": runtime_s,
        "artifacts": artifact_rows,
        "notes": notes,
    }
    body = _jsonable(body)
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:10]
    experiment_id = f"{study}.{name}.{now.strftime('%Y%m%dT%H%M%S')}.{digest}"
    body = {"experiment_id": experiment_id, **body}
    out_dir = Path(registry or registry_dir()) / study
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{experiment_id}.json"
    with open(path, "x") as fh:  # "x": fail rather than overwrite
        json.dump(body, fh, indent=2, sort_keys=False)
        fh.write("\n")
    return path


def validate(rec: dict) -> list[str]:
    """Problems with a record; empty if it carries the provenance every result needs.

    Problems that start with "warning:" do not make the record invalid: a dirty working tree means the commit does
    not fully describe the code that ran, and a missing fingerprint means the data cannot be checked later.
    """
    problems = [f"missing {k}" for k in REQUIRED if rec.get(k) in (None, "", {}, [])]
    git = rec.get("git") or {}
    if not git.get("commit"):
        problems.append("no git commit")
    if git.get("dirty"):
        problems.append("warning: recorded from a dirty working tree")
    if not rec.get("dataset_fingerprint"):
        problems.append("warning: no dataset fingerprint")
    unknown = set(rec) - set(FIELDS)
    if unknown:
        problems.append(f"unknown fields {sorted(unknown)}")
    return problems


def load(study: str | None = None, registry: Path | None = None) -> list[dict]:
    root = Path(registry or registry_dir())
    if not root.exists():
        return []
    pattern = f"{study}/*.json" if study else "*/*.json"
    return [json.loads(p.read_text()) for p in sorted(root.glob(pattern))]


def table(records: list[dict]) -> pd.DataFrame:
    """One row per record: identity columns plus every scalar metric flattened as `metric.<name>`."""
    rows = []
    for r in records:
        row = {k: r.get(k) for k in ("experiment_id", "study", "name", "timestamp", "dataset", "model", "split")}
        commit = (r.get("git") or {}).get("commit")
        row["commit"] = commit[:8] if commit else None
        row["seeds"] = ",".join(map(str, r.get("seeds") or []))
        row["runtime_s"] = r.get("runtime_s")
        for k, v in (r.get("metrics") or {}).items():
            if isinstance(v, int | float | bool) or v is None:
                row[f"metric.{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def compare(records: list[dict], metric: str) -> pd.DataFrame:
    """Records side by side on one metric, with the interval if the record has one."""
    rows = []
    for r in records:
        if metric not in (r.get("metrics") or {}):
            continue
        ci = (r.get("ci") or {}).get(metric)
        rows.append({
            "experiment_id": r["experiment_id"], "name": r.get("name"), "model": r.get("model"),
            "defense": r.get("defense"), "attack": r.get("attack"), metric: r["metrics"][metric],
            "ci_low": ci[0] if isinstance(ci, list) and len(ci) == 2 else None,
            "ci_high": ci[1] if isinstance(ci, list) and len(ci) == 2 else None,
        })
    return pd.DataFrame(rows)


def main(argv=None):
    p = argparse.ArgumentParser(prog="fraud-registry", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list", help="every record, one line each")
    ls.add_argument("--study")
    show = sub.add_parser("show", help="one record in full")
    show.add_argument("experiment_id")
    cmp_ = sub.add_parser("compare", help="records side by side on one metric")
    cmp_.add_argument("metric")
    cmp_.add_argument("--study")
    val = sub.add_parser("validate", help="exit non-zero if any record lacks provenance")
    val.add_argument("--study")
    a = p.parse_args(argv)
    if a.cmd == "show":
        hits = [r for r in load() if r["experiment_id"] == a.experiment_id]
        if not hits:
            sys.exit(f"no record {a.experiment_id}")
        print(json.dumps(hits[0], indent=2))
        return
    records = load(getattr(a, "study", None))
    if a.cmd == "list":
        df = table(records)
        print(df.to_string(index=False) if len(df) else "no records")
    elif a.cmd == "compare":
        df = compare(records, a.metric)
        print(df.to_string(index=False) if len(df) else f"no record has metric {a.metric!r}")
    elif a.cmd == "validate":
        problems = {r["experiment_id"]: validate(r) for r in records}
        for k, v in problems.items():
            if v:
                print(f"{k}: {'; '.join(v)}")
        errors = [k for k, v in problems.items() if any(not m.startswith("warning:") for m in v)]
        print(f"{len(records) - len(errors)}/{len(records)} records have complete provenance")
        if errors:
            sys.exit(1)


if __name__ == "__main__":
    main()
