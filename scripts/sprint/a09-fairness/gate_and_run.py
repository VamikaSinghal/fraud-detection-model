"""Gate, commit, then run the experiments, all inside one sprint compute slot (sprint a09-fairness).

1. Old-code check: the regression tests in tests/test_sprint_fairness.py run against a temporary copy of the package
   whose fairness.py and thresholds.py are the pre-fix versions (`git show <base>:...`, base = 31ce390, the commit
   the branch started from). They must fail.
   This child is started with the venv's interpreter and an explicit PYTHONPATH (the wrapper would put the worktree's
   src first and shadow the copy); it runs inside this process's slot.
2. Full test suite and ruff on the fixed code. Both must pass.
3. Commit the code with explicit paths (only if 1-2 came out as required and no other tracked file changed).
4. run_all.py: models, scoring, analyses. With --experiments-first they run before the gate instead (the machine
   queues every wrapper call for a compute slot, so one call does both); the code is then committed only if the
   experiments finished, so the commit describes the code that produced the result files.

    $PY scripts/sprint/a09-fairness/gate_and_run.py --message "..." [--no-commit] [--skip-experiments]
        [--experiments-first]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402

ROOT = common.config.ROOT
WRAPPER = os.environ.get("SPRINT_PY", "/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py")
RUFF = "/Users/vamikasinghal/new_project/.venv/bin/ruff"
FIXED = ("src/fraud_detection/fairness.py", "src/fraud_detection/thresholds.py")
CODE_PATHS = [*FIXED, "tests/test_sprint_fairness.py", "scripts/sprint/a09-fairness", "docs/fairness_deep_audit.md",
              "experiments/results/a09-fairness", "experiments/registry/a09-fairness"]  # everything this task owns
LOG = common.RESULTS / "gate"
BASE = os.environ.get("A09_BASE", "31ce390")  # the commit this branch started from (before the fixes)


def run(cmd, log_name, env=None):
    t = time.time()
    p = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    LOG.mkdir(parents=True, exist_ok=True)
    (LOG / log_name).write_text(f"$ {' '.join(map(str, cmd))}\n# exit {p.returncode}, {time.time() - t:.0f}s\n"
                                + p.stdout[-20000:] + "\n--- stderr ---\n" + p.stderr[-5000:])
    tail = [ln for ln in p.stdout.strip().splitlines() if ln.strip()][-1:] or [""]
    print(f"[gate] {log_name}: exit {p.returncode}, {time.time() - t:.0f}s: {tail[0]}", flush=True)
    return p.returncode


def head_env() -> dict:
    """Environment whose `fraud_detection` is the pre-fix package: a copy of src with the two fixed files
    replaced by their versions at BASE (no other source file is changed on this branch)."""
    tmp = common.CACHE / "oldsrc"
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(ROOT / "src" / "fraud_detection", tmp / "fraud_detection",
                    ignore=shutil.ignore_patterns("__pycache__"))
    for f in FIXED:
        old = subprocess.run(["git", "show", f"{BASE}:{f}"], cwd=ROOT, capture_output=True, text=True, check=True)
        (tmp / "fraud_detection" / Path(f).name).write_text(old.stdout)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = str(tmp)
    return env


def old_code_check(env) -> int:
    return run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_sprint_fairness.py"],
               "old_code_tests.txt", env=env)


def failed_nodes(log_name) -> set[str]:
    text = (LOG / log_name).read_text()
    return {ln.split(" ", 1)[1].split(" - ")[0].strip() for ln in text.splitlines() if ln.startswith("FAILED ")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--message", required=True)
    ap.add_argument("--no-commit", action="store_true")
    ap.add_argument("--skip-experiments", action="store_true")
    ap.add_argument("--experiments-first", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.experiments_first:
        rc = subprocess.run([WRAPPER, str(HERE / "run_all.py")], cwd=ROOT).returncode
        print(f"[gate] experiments exit {rc}, {time.time() - t0:.0f}s", flush=True)
        a.skip_experiments = True
        a.no_commit = a.no_commit or rc != 0
    env = head_env()
    rc_old = old_code_check(env)
    rc_suite = run([WRAPPER, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf"], "full_suite.txt")
    failed = failed_nodes("full_suite.txt")
    pre_existing = set()
    if failed:  # do the same tests fail on the committed code? then they are not caused by this change
        run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rf", *sorted(failed)],
            "failures_on_head.txt", env=env)
        pre_existing = failed & failed_nodes("failures_on_head.txt")
    suite_ok = rc_suite == 0 or (failed and failed == pre_existing)
    rc_ruff = run([RUFF, "check", "src", "tests", "scripts/sprint/a09-fairness"], "ruff.txt")
    changed = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                             text=True).stdout.split("\n")
    unexpected = [ln for ln in changed if ln.strip() and not any(ln[3:].startswith(p) for p in CODE_PATHS)]
    ok = rc_old != 0 and suite_ok and rc_ruff == 0 and not unexpected
    print(f"[gate] old code fails: {rc_old != 0}; suite passes apart from failures that also fail before the fix: "
          f"{suite_ok} (failed {sorted(failed)}, of which pre-existing {sorted(pre_existing)}); ruff clean: "
          f"{rc_ruff == 0}; unexpected tracked changes: {unexpected}", flush=True)
    if not ok:
        sys.exit(1)
    if not a.no_commit:
        subprocess.run(["git", "add", "--", *[p for p in CODE_PATHS if (ROOT / p).exists()]], cwd=ROOT, check=True)
        c = subprocess.run(["git", "-c", "user.name=Vamika Singhal", "-c", "user.email=vamikasinghal@gmail.com",
                            "commit", "-q", "-m", a.message], cwd=ROOT, capture_output=True, text=True)
        head = subprocess.run(["git", "log", "--oneline", "-1"], cwd=ROOT, capture_output=True, text=True).stdout
        print(f"[gate] commit exit {c.returncode}: {head.strip()} {c.stderr.strip()}", flush=True)
        if c.returncode != 0:
            sys.exit(1)
    if a.skip_experiments:
        return
    rc = subprocess.run([WRAPPER, str(HERE / "run_all.py")], cwd=ROOT).returncode
    print(f"[gate] experiments exit {rc}, total {time.time() - t0:.0f}s", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
