"""Which files in the repository does a command create, modify or delete?

Hashes every file under the repository root (skipping .git and tool caches) before and after running a command and
prints the difference as JSON. Used to check whether the test suite writes into the real repository instead of its
temporary workspace (import-time path bindings, see docs/architecture_review.md).

Usage (from the repository root):
    PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
    $PY scripts/sprint/a11-architecture/write_audit.py --out experiments/results/a11-architecture/test_writes.json \
        -- $PY -m pytest -q -p no:cacheprovider
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", ".ruff_cache", ".hypothesis", ".venv", "node_modules"}


def snapshot(root: Path) -> dict[str, tuple[int, str]]:
    out = {}
    for p in root.rglob("*"):
        if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
            continue
        if p.is_file() and not p.is_symlink():
            h = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
            out[str(p.relative_to(root))] = (p.stat().st_mtime_ns, h)
    return out


def diff(before: dict, after: dict) -> dict:
    created = sorted(set(after) - set(before))
    deleted = sorted(set(before) - set(after))
    modified = sorted(k for k in set(before) & set(after) if before[k][1] != after[k][1])
    touched = sorted(k for k in set(before) & set(after) if before[k][1] == after[k][1] and before[k][0] != after[k][0])
    return {"created": created, "deleted": deleted, "modified": modified, "rewritten_identical": touched}


def tracked(root: Path) -> set[str]:
    res = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True)
    return set(res.stdout.split())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    before = snapshot(ROOT)
    t0 = time.time()
    res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    seconds = time.time() - t0
    after = snapshot(ROOT)
    d = diff(before, after)
    git_files = tracked(ROOT)
    report = {"command": cmd, "exit_code": res.returncode, "seconds": round(seconds, 1),
              "files_before": len(before), "tail": res.stdout.strip().splitlines()[-3:],
              **d, "tracked_changed": sorted(f for f in d["modified"] + d["deleted"] if f in git_files)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    sys.exit(0)


if __name__ == "__main__":
    main()
