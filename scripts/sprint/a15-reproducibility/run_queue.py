"""Run several of this directory's scripts one after another inside ONE interpreter slot.

    $PY scripts/sprint/a15-reproducibility/run_queue.py QUEUE.json

The sprint's Python wrapper lets two processes run machine-wide and makes the others wait. A chain of separate
wrapper calls queues again before every step and can starve; this driver takes one slot and runs its steps as child
processes of the interpreter it was started with, strictly in sequence, continuing after a failure. QUEUE.json is a
list of argument lists: a script of this directory with its arguments, or `["-m", "module", ...]`, for example
`[["data_determinism.py"], ["ws.py", "--name", "check", "--plan", "reproduce", "--work", "/scratch"],
["-m", "pytest", "-q"]]`.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def main():
    queue = json.loads(Path(sys.argv[1]).read_text())
    for args in queue:
        t0 = time.time()
        command = [sys.executable, *args] if args[0] == "-m" else [sys.executable, str(HERE / args[0]), *args[1:]]
        rc = subprocess.run(command, cwd=REPO).returncode
        print(f"{time.strftime('%H:%M:%S')} queue: {' '.join(args)[:100]} rc={rc} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
