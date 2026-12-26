"""Order dependence, isolation, hermeticity and runtime of the test suite (sprint a12-testing).

Runs the suite several ways, each with a JUnit report, and compares every test's outcome with a reference run in the
default order:
  reference   the whole suite, default order (also: per-test durations, and a snapshot of the repository tree before
              and after, to see whether the suite writes into the repository)
  per_file    each test file on its own, in a fresh process
  reversed    every file, in reverse alphabetical order
  within_N    files and the tests inside each file shuffled with seed N (files kept together)
  all_N       every test shuffled with seed N (module fixtures rebuilt as needed)

    $PY scripts/sprint/a12-testing/isolation.py --out experiments/results/a12-testing/isolation.json [--only reference]
"""

import argparse
import json
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
from mutate import outcomes  # noqa: E402

SKIP_DIRS = {".git", "__pycache__", ".hypothesis", ".pytest_cache", ".ruff_cache"}
OWN = ("docs/test_suite_audit.md", "experiments/results/a12-testing", "experiments/registry/a12-testing",
       "scripts/sprint/a12-testing")


def tree() -> dict[str, tuple[int, int]]:
    snap = {}
    for root, dirs, files in os.walk(REPO):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for f in files:
            p = Path(root) / f
            rel = str(p.relative_to(REPO))
            if rel.startswith(OWN):
                continue
            st = p.stat()
            snap[rel] = (st.st_size, st.st_mtime_ns)
    return snap


def durations(xml: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    for tc in ET.parse(xml).iter("testcase"):
        key = f"{tc.get('classname', '')}::{tc.get('name', '')}"
        out[key] = out.get(key, 0.0) + float(tc.get("time", 0.0))
    return out


def run(name: str, args: list[str], xml_dir: Path, env_extra: dict | None = None, timeout: int = 3000) -> dict:
    xml = xml_dir / f"{name}.xml"
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", **(env_extra or {})}
    env["PYTHONPATH"] = f"{env.get('PYTHONPATH', '')}:{HERE}".strip(":")
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "shuffle_plugin",
           f"--junitxml={xml}", *args]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=timeout)
    return {"args": args, "env": env_extra or {}, "returncode": p.returncode, "seconds": round(time.time() - t0, 1),
            "summary": (p.stdout.strip().splitlines() or [""])[-1], "outcomes": outcomes(xml) if xml.exists() else {},
            "xml": str(xml)}


def compare(ref: dict[str, str], got: dict[str, str]) -> list[dict]:
    return [{"test": k, "reference": ref.get(k), "here": v} for k, v in sorted(got.items()) if ref.get(k) != v]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--only", nargs="*", default=None, help="reference per_file reversed within all")
    p.add_argument("--seeds", nargs="*", type=int, default=[1, 2])
    a = p.parse_args()
    out_path = Path(a.out)
    xml_dir = out_path.parent / (out_path.stem + "_xml")
    xml_dir.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_path.read_text()) if out_path.exists() else {"runs": {}}
    res["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                                   text=True).stdout.strip()
    want = set(a.only or ["reference", "per_file", "reversed", "within", "all"])
    files = sorted(str(f.relative_to(REPO)) for f in (REPO / "tests").glob("test_*.py"))

    def save():
        out_path.write_text(json.dumps(res, indent=1))

    if "reference" in want:
        before = tree()
        r = run("reference", [], xml_dir)
        after = tree()
        r["writes_into_repo"] = {"changed": sorted(k for k in after if k in before and after[k] != before[k]),
                                 "new": sorted(set(after) - set(before)), "deleted": sorted(set(before) - set(after))}
        r["durations"] = durations(Path(r["xml"]))
        res["runs"]["reference"] = r
        save()
        print("reference", r["summary"], r["seconds"], "s", flush=True)
    ref = res["runs"]["reference"]["outcomes"]
    plan = []
    if "per_file" in want:
        plan += [(f"file_{Path(f).stem}", [f], None) for f in files]
    if "reversed" in want:
        plan.append(("reversed", files[::-1], None))
    if "within" in want:
        plan += [(f"within_{s}", [], {"SHUFFLE_SEED": str(s), "SHUFFLE_MODE": "within",
                                      "SHUFFLE_ORDER_FILE": str(xml_dir / f"within_{s}.order")}) for s in a.seeds]
    if "all" in want:
        plan += [(f"all_{s}", [], {"SHUFFLE_SEED": str(s), "SHUFFLE_MODE": "all",
                                   "SHUFFLE_ORDER_FILE": str(xml_dir / f"all_{s}.order")}) for s in a.seeds]
    for name, args, env in plan:
        r = run(name, args, xml_dir, env)
        r["differences"] = compare(ref, r["outcomes"])
        r["missing"] = sorted(set(ref) - set(r["outcomes"])) if not name.startswith("file_") else []
        r["durations"] = durations(Path(r["xml"])) if Path(r["xml"]).exists() else {}
        res["runs"][name] = r
        save()
        print(name, r["summary"], r["seconds"], "s,", len(r["differences"]), "differences", flush=True)


if __name__ == "__main__":
    main()
