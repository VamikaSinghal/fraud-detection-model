"""Append-only experiment log. Every `fraud-train` run records what was trained, on what, and how it did.

Each entry is stamped with what a later reader needs to tell two runs apart (docs/reproducibility_audit.md): the
commit and whether the working tree had uncommitted changes, a hash of the processed split files, the tuned
parameters that were on disk when the entry was written, which is after training (`models/tuned_params.json` is not
in git and changes what `fraud-train` fits; `fraud-train --no-tuned` ignores the file, and that is in the entry's
`args`, not in this field), the model the run left in `models/best.joblib`, the library versions, and the thread
settings. Untracked files do not count as uncommitted changes.
"""

import argparse
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata

from fraud_detection import config

LIBRARIES = ("numpy", "pandas", "scikit-learn", "scipy", "xgboost", "joblib", "pyarrow")


def runs_path():
    return config.ROOT / "runs" / "runs.jsonl"


def _git(*args) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=config.ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def git_sha() -> str:
    return _git("rev-parse", "--short", "HEAD") or "unknown"


def git_dirty() -> bool | None:
    """True when tracked files differ from the commit `git_sha` names, so the commit alone does not describe the
    code that ran; None when this is not a git checkout."""
    status = _git("status", "--porcelain", "--untracked-files=no")
    return None if status is None else bool(status)


def environment() -> dict:
    versions = {}
    for name in LIBRARIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(), **versions,
            "cpu_count": os.cpu_count(), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED")}


def data_fingerprint() -> str | None:
    """Content hash of the processed splits (the value `fraud-lineage` reports), or None if any is missing."""
    from fraud_detection import lineage  # imported here: lineage is not needed to read or print the log

    return lineage.data_fingerprint()


def best_model() -> dict | None:
    """Content identifiers of `models/best.joblib` as it is on disk when the entry is written (`fraud-train` records
    after saving it), so a log line names the model it produced; None when there is no such file."""
    path = config.MODELS_DIR / "best.joblib"
    if not path.exists():
        return None
    import joblib

    from fraud_detection import lineage

    try:
        bundle = joblib.load(path)
        return {"name": bundle.get("name"), "estimator_fingerprint": lineage.estimator_fingerprint(bundle),
                "decision_fingerprint": lineage.decision_fingerprint(bundle)}
    except Exception as e:  # the log must not fail a training run because a model file cannot be read
        return {"unreadable": type(e).__name__}


def tuned_params() -> dict | None:
    """What `models/tuned_params.json` held when the run was recorded; None when there was no such file."""
    p = config.MODELS_DIR / "tuned_params.json"
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except (OSError, ValueError):
        return {"unreadable": True}


def record(**fields) -> dict:
    entry = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "git_sha": git_sha(),
             "git_dirty": git_dirty(), "data": config.data_source(), "data_fingerprint": data_fingerprint(),
             "tuned_params_on_disk": tuned_params(), "best_model": best_model(), "environment": environment(),
             **fields}
    runs_path().parent.mkdir(parents=True, exist_ok=True)
    with runs_path().open("a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def load() -> list[dict]:
    if not runs_path().exists():
        return []
    return [json.loads(line) for line in runs_path().read_text().splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-n", type=int, default=10)
    a = p.parse_args()
    runs = load()[-a.n:]
    if not runs:
        print("no runs yet")
        return
    print(f"{'time':20s} {'sha':9s} {'data':16s} {'tuned':5s} {'best':24s} {'val PR-AUC':>10s} {'features':>8s} "
          f"{'train rows':>10s}")
    for r in runs:
        best = r.get("best", r.get("kind", "?"))
        ap = r.get("models", {}).get(best, {}).get("val_pr_auc", float("nan"))
        sha = r["git_sha"] + ("*" if r.get("git_dirty") else "")
        tuned = "-" if "tuned_params_on_disk" not in r else "yes" if r["tuned_params_on_disk"] else "no"
        print(f"{r['time'][:19]:20s} {sha:9s} {(r.get('data_fingerprint') or '-'):16s} {tuned:5s} {best:24s} "
              f"{ap:10.4f} {r.get('n_features', 0):8d} {r.get('n_train', 0):10,d}")
    if any(r.get("git_dirty") for r in runs):
        print("* uncommitted changes to tracked files when the run was recorded")
    if any("tuned_params_on_disk" in r for r in runs):
        print("tuned: whether models/tuned_params.json was on disk when the entry was written; a run started with "
              "--no-tuned ignored it (see the entry's args)")


if __name__ == "__main__":
    main()
