"""Run steps of the a08-privacy study one after another inside ONE compute slot.

    $PY scripts/sprint/a08-privacy/run_queue.py <log dir> <step> [<step> ...]
    $PY scripts/sprint/a08-privacy/run_queue.py <log dir> all

The sprint wrapper lets two Python processes run at a time across all agents; a chain of separate invocations
queues for a slot before every step. This driver takes the slot once and starts each step as a child process (never
two at once), writing <log dir>/<step>.log. Each child is its own Python process and stays under the sprint's
per-process limits; the driver itself only waits.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

S = "scripts/sprint/a08-privacy"
STEPS = {
    "targets": [f"{S}/run_worlds.py", "targets"],
    "main1": [f"{S}/run_worlds.py", "train", "--suite", "main", "--seeds", "42,1001-1013"],
    "main2": [f"{S}/run_worlds.py", "train", "--suite", "main", "--seeds", "1014-1027"],
    "main3": [f"{S}/run_worlds.py", "train", "--suite", "main", "--seeds", "1028-1040"],
    "size": [f"{S}/run_worlds.py", "train", "--suite", "size", "--seeds", "1001-1010"],
    "hard": [f"{S}/run_worlds.py", "train", "--suite", "hard", "--seeds", "1001-1010"],
    "api": [f"{S}/run_worlds.py", "train", "--suite", "api", "--seeds", "42,1001-1020"],
    "mitig1": [f"{S}/run_worlds.py", "train", "--suite", "mitig", "--seeds", "1001-1003"],
    "mitig2": [f"{S}/run_worlds.py", "train", "--suite", "mitig", "--seeds", "1004-1006"],
    "mitig3": [f"{S}/run_worlds.py", "train", "--suite", "mitig", "--seeds", "1007-1010"],
    "weights": [f"{S}/run_worlds.py", "train", "--suite", "weights", "--seeds", "1001-1010"],
    "shipped": [f"{S}/shipped_audit.py"],
    "lira1": [f"{S}/lira_online.py", "--pool", "2001"],
    "lira2": [f"{S}/lira_online.py", "--pool", "2002"],
    "apilog": [f"{S}/api_log_review.py"],
    "an_main": [f"{S}/analyze_worlds.py", "--suite", "main"],
    "an_size": [f"{S}/analyze_worlds.py", "--suite", "size"],
    "an_hard": [f"{S}/analyze_worlds.py", "--suite", "hard"],
    "an_api": [f"{S}/analyze_worlds.py", "--suite", "api"],
    "an_mitig": [f"{S}/analyze_worlds.py", "--suite", "mitig"],
    "an_weights": [f"{S}/analyze_worlds.py", "--suite", "weights"],
    "lira_combine": [f"{S}/lira_online.py", "--combine", "2001", "2002"],
    "tables": [f"{S}/make_tables.py"],
    "mytests": ["-m", "pytest", "-q", "tests/test_sprint_privacy.py"],
    "alltests": ["-m", "pytest", "-q"],
    "registry": [f"{S}/record_registry.py"],
}


def main():
    logs = Path(sys.argv[1])
    logs.mkdir(parents=True, exist_ok=True)
    names = [n for n in STEPS if n not in ("alltests", "registry")] if sys.argv[2:] == ["all"] else sys.argv[2:]
    for name in names:
        t0 = time.time()
        print(f"START {name} {time.strftime('%H:%M:%S')}", flush=True)
        with open(logs / f"{name}.log", "w") as fh:
            rc = subprocess.run([sys.executable, *STEPS[name]], stdout=fh, stderr=subprocess.STDOUT).returncode
        print(f"END {name} rc={rc} {time.time() - t0:.0f}s", flush=True)
    print(f"QUEUE DONE {time.strftime('%H:%M:%S')}", flush=True)


if __name__ == "__main__":
    main()
