"""Run a command while holding one sprint compute slot, so the steps it starts run one after another without
queueing for a slot each.

The sprint wrapper (`.claude/sprint/py`) lets a fixed number of sprint Python processes (four by default) run at
once and gives no second slot to a process started by one that already holds a slot (it sets SPRINT_SLOT_HELD=1 for
its children). Started
through the wrapper, this script holds one slot and runs its arguments as a child process, which inherits that
setting: a step list run this way is still one heavy process at a time, but it waits for a slot once instead of
once per step.

Usage (from the worktree root):
  $PY scripts/sprint/a20-portfolio/held.py bash scripts/sprint/a20-portfolio/run_all.sh BASE NAMES...
"""

import subprocess
import sys

if __name__ == "__main__":
    raise SystemExit(subprocess.call(sys.argv[1:]))
