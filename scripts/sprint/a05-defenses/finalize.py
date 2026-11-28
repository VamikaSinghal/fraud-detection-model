"""Write tables.md and record the headline experiments in one process (the shared machine allows few concurrent
Python processes, so the two reporting steps share one slot).

    $PY scripts/sprint/a05-defenses/finalize.py            # tables.md, then the registry records
    $PY scripts/sprint/a05-defenses/finalize.py --tables   # tables.md only
"""

import contextlib
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _mod(name):
    spec = importlib.util.spec_from_file_location(f"a05_{name}", HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules[f"a05_{name}"] = m
    spec.loader.exec_module(m)
    return m


def main():
    summarise = _mod("summarise")
    out = summarise.RES / "tables.md"
    tmp = out.with_suffix(".md.tmp")
    argv, sys.argv = sys.argv, [sys.argv[0]]
    with open(tmp, "w") as fh, contextlib.redirect_stdout(fh):
        summarise.main()
    tmp.replace(out)  # never leave a half-written tables.md behind
    print(f"wrote {out}")
    if "--tables" not in argv:
        _mod("record").main()


if __name__ == "__main__":
    main()
