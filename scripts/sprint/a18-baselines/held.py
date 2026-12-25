"""Run a command while holding ONE compute slot of the sprint Python wrapper.

The wrapper queues every Python process for one of four machine-wide slots; a script that starts several short
processes in a row would queue again before each. Started through the wrapper, this holds its slot and runs the given
command; wrapper calls inside it see SPRINT_SLOT_HELD and run at once. One slot, one process at a time.

    $PY scripts/sprint/a18-baselines/held.py bash scripts/sprint/a18-baselines/finish.sh
"""

import subprocess
import sys

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    sys.exit(subprocess.call(sys.argv[1:]))
