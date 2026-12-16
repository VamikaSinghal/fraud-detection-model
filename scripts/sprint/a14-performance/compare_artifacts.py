"""Compare the JSON artifacts of two runs, leaf by leaf, ignoring wall-clock fields.

    $PY scripts/sprint/a14-performance/compare_artifacts.py <dir before> <dir after> [--out file.json]
                                                           [--only a.json ...]

A leaf differs when the two values are not equal (floats included: no tolerance). Keys that hold a duration
(`fit_seconds`, `runtime_s`, `seconds`, `elapsed`, `time`, `generated_at` ...) are skipped and counted.
"""

import argparse
import json
import re
from pathlib import Path

TIMING = re.compile(r"(second|elapsed|duration|runtime|(^|_)time($|_)|_at$|timestamp|(^|_)date($|_))", re.I)


def diff(a, b, path="", out=None, skipped=None):
    out = [] if out is None else out
    skipped = [] if skipped is None else skipped
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if TIMING.search(str(k)):
                skipped.append(f"{path}/{k}")
            elif k not in a or k not in b:
                out.append(f"{path}/{k}: only in {'after' if k not in a else 'before'}")
            else:
                diff(a[k], b[k], f"{path}/{k}", out, skipped)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            diff(x, y, f"{path}[{i}]", out, skipped)
    elif a != b and not (a != a and b != b):  # NaN equals NaN here
        out.append(f"{path}: {a!r} vs {b!r}")
    return out, skipped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before")
    p.add_argument("after")
    p.add_argument("--out", default=None)
    p.add_argument("--only", nargs="*", default=None)
    a = p.parse_args()
    before, after = Path(a.before), Path(a.after)
    res = {}
    for f in sorted(before.glob("*.json")):
        if a.only and f.name not in a.only:
            continue
        g = after / f.name
        if not g.exists():
            res[f.name] = {"equal": False, "differences": ["missing after"], "leaves_differing": 1}
            continue
        d, skipped = diff(json.loads(f.read_text()), json.loads(g.read_text()))
        res[f.name] = {"equal": not d, "leaves_differing": len(d), "differences": d[:12],
                       "timing_keys_skipped": len(skipped), "bytes_identical": f.read_bytes() == g.read_bytes()}
        print(f"{f.name}: {'equal' if not d else f'{len(d)} leaves differ'} "
              f"({len(skipped)} timing keys skipped, bytes identical: {res[f.name]['bytes_identical']})")
        for line in d[:6]:
            print("   ", line)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
