"""Append-only experiment log. Every `fraud-train` run records what was trained, on what, and how it did.

Each entry is stamped with what a later reader needs to tell two runs apart (docs/reproducibility_audit.md): the
commit and whether the working tree had uncommitted changes, a hash of the processed split files, the tuned
parameters that were on disk when the entry was written, which is after training (`models/tuned_params.json` is not
in git and changes what `fraud-train` fits; `fraud-train --no-tuned` ignores the file, and that is in the entry's
`args`, not in this field), the model the run left in `models/best.joblib`, the library versions, and the thread
settings. Untracked files do not count as uncommitted changes, and neither do the tracked files the pipeline itself
rewrites (`is_regenerated`, and README.md's summary block): those that differ from the commit are listed in the
entry's `git_regenerated` instead (A20-11).
"""

import argparse
import json
import os
import platform
import subprocess
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from fraud_detection import config

LIBRARIES = ("numpy", "pandas", "scikit-learn", "scipy", "xgboost", "joblib", "pyarrow")
# Tracked files the pipeline itself rewrites: the generated documents, every module's report under reports/ and the
# summary block `fraud-report` writes into README.md (the rest of README.md is hand-written). The documented quick
# start changes them before `fraud-train` records its run (`make tune` rewrites reports/tuning.md, whose timings
# differ on every run), so a change confined to them does not mean the code that ran differs from the commit (A20-11).
GENERATED_DOCUMENTS = ("REPORT.md", "MODEL_CARD.md", "THREAT_MODEL.md", "DATASHEET.md")
README = "README.md"


def runs_path():
    return config.ROOT / "runs" / "runs.jsonl"


def _git(*args) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=config.ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None


def git_sha() -> str:
    return _git("rev-parse", "--short", "HEAD") or "unknown"


def _git_output(root, *args) -> str | None:
    """git's output exactly as printed, or None when git fails (for instance outside a checkout). `_git` strips its
    output, which would cut the leading space of a porcelain status line (an unstaged change) and shift its path."""
    try:
        out = subprocess.run(["git", *args], cwd=root or config.ROOT, capture_output=True, encoding="utf-8",
                             errors="surrogateescape", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout if out.returncode == 0 else None


def is_regenerated(path: str) -> bool:
    """Whether `path` (relative to the repository root) is one of the documents or reports the pipeline rewrites.
    README.md is not: only its summary block is generated, which `tracked_changes` checks separately."""
    folder, _, name = path.rpartition("/")
    return path in GENERATED_DOCUMENTS or (folder == "reports" and name.endswith(".md"))


def _without_summary(text: str) -> str | None:
    """README text without the block `fraud-report` rewrites (its start marker through the first end marker after
    it, the span report.py replaces), or None when the text has no such block."""
    from fraud_detection.report import MARKERS  # imported here: report imports lineage, which nothing else here needs

    start, end = MARKERS
    if start not in text:
        return None
    head, rest = text.split(start, 1)
    if end not in rest:
        return None
    return head + rest.split(end, 1)[1]


def _readme_differs_only_in_summary(root) -> bool:
    top = _git_output(root, "rev-parse", "--show-toplevel")
    committed = _git_output(root, "show", f"HEAD:{README}")
    if top is None or committed is None:
        return False
    try:
        current = (Path(top.strip()) / README).read_text(encoding="utf-8", errors="surrogateescape")
    except OSError:  # deleted: that is not the summary block being rewritten
        return False
    kept = _without_summary(current)
    return kept is not None and kept == _without_summary(committed)


def tracked_changes(root=None) -> dict | None:
    """Tracked files that differ from the commit, as {"code": [...], "regenerated": [...]} with paths relative to the
    repository root: `regenerated` holds the pipeline's own outputs (`is_regenerated`, and README.md when it differs
    only inside its summary block), `code` every other file. None when `root` (default `config.ROOT`) is not in a git
    checkout. Untracked files are not listed."""
    status = _git_output(root, "status", "--porcelain", "-z", "--untracked-files=no")
    if status is None:
        return None
    fields, paths, i = status.split("\0"), [], 0
    while i < len(fields):
        entry = fields[i]
        i += 1
        if len(entry) < 4:  # the empty field after the last NUL
            continue
        paths.append(entry[3:])  # "XY path": two status letters and a space
        if entry[0] in "RC" or entry[1] in "RC":  # a rename or copy: the next field is the path it came from
            if i < len(fields) and fields[i]:
                paths.append(fields[i])
            i += 1
    changes = {"code": [], "regenerated": []}
    for path in dict.fromkeys(paths):
        generated = is_regenerated(path) or (path == README and _readme_differs_only_in_summary(root))
        changes["regenerated" if generated else "code"].append(path)
    return changes


def _dirty(changes: dict | None) -> bool | None:
    return None if changes is None else bool(changes["code"])


def git_dirty() -> bool | None:
    """True when a tracked file other than the pipeline's own outputs differs from the commit `git_sha` names, so the
    commit alone does not describe the code that ran; None when this is not a git checkout (`tracked_changes`)."""
    return _dirty(tracked_changes())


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
    changes = tracked_changes()
    entry = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "git_sha": git_sha(),
             "git_dirty": _dirty(changes), "git_regenerated": None if changes is None else changes["regenerated"],
             "data": config.data_source(), "data_fingerprint": data_fingerprint(),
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
        print("* uncommitted changes to tracked files when the run was recorded (entries with a git_regenerated "
              "field do not count the files the pipeline itself rewrites; they list them there)")
    if any("tuned_params_on_disk" in r for r in runs):
        print("tuned: whether models/tuned_params.json was on disk when the entry was written; a run started with "
              "--no-tuned ignored it (see the entry's args)")


if __name__ == "__main__":
    main()
