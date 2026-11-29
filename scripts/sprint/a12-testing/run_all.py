"""Run the a12-testing steps that work in the worktree itself, in sequence inside one Python process tree (the sprint
wrapper limits concurrent processes machine-wide; children of this process share its slot).

    $PY scripts/sprint/a12-testing/run_all.py gate        # classification + the full suite in default order
    $PY scripts/sprint/a12-testing/run_all.py isolation   # every file alone, reversed, shuffled within files,
                                                          # shuffled all (seeds 1 and 2)
    $PY scripts/sprint/a12-testing/run_all.py extras      # threshold tuner on weak benchmark cells and on the
                                                          # baseline, label invariance, replay reference, pins

`gate` is what is run before committing the tests. The mutation runs change source files, so they are run in a
scratch copy of the worktree instead (see mutate.py).
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RES = REPO / "experiments" / "results" / "a12-testing"


def step(*args: str) -> int:
    print(">>", " ".join(args), flush=True)
    return subprocess.run([sys.executable, *args], cwd=REPO).returncode


def main():
    what = sys.argv[1:] or ["gate"]
    if "gate" in what:
        step(str(HERE / "classify.py"))
        step(str(HERE / "isolation.py"), "--out", str(RES / "isolation.json"), "--only", "reference")
    if "isolation" in what:
        step(str(HERE / "isolation.py"), "--out", str(RES / "isolation.json"), "--only", "per_file", "reversed",
             "within", "all", "--seeds", "1", "2")
    if "extras" in what:
        step(str(HERE / "threshold_on_weak_model.py"))  # reads ulb_creditcard (real data) if it is available
        step(str(HERE / "threshold_on_baseline.py"))    # needs the baseline's models/ and data/processed/
        step(str(HERE / "label_invariance.py"))
        step(str(HERE / "replay_reference.py"))
        step(str(HERE / "pin_stability.py"))


if __name__ == "__main__":
    main()
