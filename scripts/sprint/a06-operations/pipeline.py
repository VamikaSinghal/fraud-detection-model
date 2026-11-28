"""One-slot driver for a06-operations: lint, the full test suite, commit the code, run the experiments, summarise.

The sprint wrapper lets few Python processes run at once and the machine is shared, so the steps run as children of
one wrapper process (children inherit the slot). Nothing is committed unless ruff and the whole suite pass, and only
the listed code paths are committed; results are committed separately after they have been read.

Usage: $PY scripts/sprint/a06-operations/pipeline.py --message "..." [--skip-run] [--no-commit] [--skip static d1 ...]
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WRAPPER = "/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py"
RUFF = "/Users/vamikasinghal/new_project/.venv/bin/ruff"
CODE = ["src/fraud_detection/ops_sim.py", "tests/test_sprint_ops.py",
        "scripts/sprint/a06-operations/static_policies.py", "scripts/sprint/a06-operations/dynamic_labels.py",
        "scripts/sprint/a06-operations/run_all.py", "scripts/sprint/a06-operations/analyze.py",
        "scripts/sprint/a06-operations/pipeline.py"]


def sh(*cmd, check=True) -> int:
    print("$", " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    if check and rc != 0:
        print(f"step failed with exit code {rc}; stopping", flush=True)
        sys.exit(rc)
    return rc


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--message", default="")
    p.add_argument("--skip-run", action="store_true")
    p.add_argument("--no-commit", action="store_true")
    p.add_argument("--skip", nargs="*", default=[], help="passed to run_all.py --skip (smoke static d1 d2 d3)")
    a = p.parse_args()
    sh(RUFF, "check", "src", "tests", "scripts/sprint/a06-operations")
    sh(WRAPPER, "-m", "pytest", "-q", "-p", "no:cacheprovider")
    if not a.no_commit:
        paths = [c for c in CODE if (ROOT / c).exists()]
        sh("git", "add", "--", *paths)
        if subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode:
            sh("git", "-c", "user.name=Vamika Singhal", "-c", "user.email=vamikasinghal@gmail.com", "commit", "-m",
               a.message or "a06-operations: operational simulator and experiments")
    if not a.skip_run:
        sh(WRAPPER, "scripts/sprint/a06-operations/run_all.py", *(["--skip", *a.skip] if a.skip else []))
        sh(WRAPPER, "scripts/sprint/a06-operations/analyze.py")


if __name__ == "__main__":
    main()
