"""Regenerate the generated blocks of docs/test_suite_audit.md from the result files (sprint a12-testing).

The document's prose is written by hand; every table that restates a result file sits between a pair of markers,

    <!-- BEGIN:name -->
    ...
    <!-- END:name -->

and this script rewrites what is between them from experiments/results/a12-testing/, so the tables cannot drift from
the results. A block whose result file is missing is left as it is and reported.

    $PY scripts/sprint/a12-testing/build_doc.py            # rewrite the blocks in place
    $PY scripts/sprint/a12-testing/build_doc.py --check    # exit 1 if the document differs from the result files
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tables  # noqa: E402

DOC = HERE.parents[2] / "docs" / "test_suite_audit.md"
RES = tables.RES


def _load(name: str) -> dict | None:
    path = RES / name
    return json.loads(path.read_text()) if path.exists() else None


def random_table(rnd: dict) -> list[str]:
    out = ["| Mutant | Mechanical change (file:line) | Killed by existing tests | Killed by new tests |",
           "|---|---|---|---|"]
    for mid, m in rnd["mutants"].items():
        old = [t for t in m["killed_by"] if "test_sprint_testing" not in t]
        new = [t for t in m["killed_by"] if "test_sprint_testing" in t]
        loc = f"`{Path(m['file']).name}:{tables.line_of(m['file'], m['edits'][0][0])}`"
        note = " (inconclusive)" if m.get("inconclusive") else ""
        out.append(f"| {mid} | {m['what']} ({loc}){note} | {len(old)} | {len(new)} |")
    return out


def isolation_summary(iso: dict) -> list[str]:
    """One line for the per-file runs (27 rows of "none" say nothing) and one row for each other run."""
    runs = iso["runs"]
    files = {n: r for n, r in runs.items() if n.startswith("file_")}
    out = ["| Run | Result | Seconds | Tests whose outcome differs from the default-order run |", "|---|---|---|---|"]
    ref = runs["reference"]
    out.append(f"| reference (default order) | {ref['summary'].split(' in ')[0]} | {ref['seconds']} | - |")
    if files:
        diffs = [f"{tables.short(d['test'])}: {d['reference']} -> {d['here']}"
                 for r in files.values() for d in r["differences"]]
        n_tests = sum(len(r["outcomes"]) for r in files.values())
        out.append(f"| each of {len(files)} files alone, in a fresh process | {n_tests} tests run | "
                   f"{sum(r['seconds'] for r in files.values()):.0f} | {'; '.join(diffs) or 'none'} |")
    for name, r in runs.items():
        if name == "reference" or name.startswith("file_"):
            continue
        diffs = "; ".join(f"{tables.short(d['test'])}: {d['reference']} -> {d['here']}" for d in r["differences"])
        missing = f" ({len(r['missing'])} tests missing)" if r.get("missing") else ""
        out.append(f"| {name} | {r['summary'].split(' in ')[0]}{missing} | {r['seconds']} | {diffs or 'none'} |")
    return out


def blocks() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    before, after = _load("mutation_before.json"), _load("mutation_after.json")
    if before:
        out["MUT_SCORES"] = tables.scores(before, after)
        out["MUT_TABLE"] = tables.mutation_table(before, after)
    earlier = _load("mutation_before_969af5f.json")
    if before and earlier:
        out["THEN_NOW"] = tables.then_now(earlier, before)
    rnd = _load("mutation_random.json")
    if rnd:
        out["RANDOM_TABLE"] = random_table(rnd)
    if (RES / "test_classification.csv").exists():
        both = tables.classification_tables()
        cut = both.index("")
        out["CLASS_TABLE"], out["APPENDIX"] = both[:cut], both[cut + 1:]
    iso = _load("isolation.json")
    if iso:
        out["ISO_TABLE"] = isolation_summary(iso)
        out["RUNTIME"] = tables.runtime_table(iso)
    li = _load("label_invariance.json")
    if li:
        out["LABELS_TABLE"] = tables.label_invariance(li)
    return out


def main():
    text = DOC.read_text()
    new = text
    made = blocks()
    for name in re.findall(r"<!-- BEGIN:(\w+) -->", text):
        if name not in made:
            print(f"block {name}: no result file, left as it is")
            continue
        body = "\n".join(made[name])
        new, n = re.subn(rf"(<!-- BEGIN:{name} -->\n)(?:.*?\n)??(<!-- END:{name} -->)",
                         lambda m, b=body: m[1] + b + "\n" + m[2], new, flags=re.S)
        if n != 1:
            raise SystemExit(f"block {name}: expected one BEGIN/END pair, found {n}")
    if "--check" in sys.argv:
        raise SystemExit(0 if new == text else "docs/test_suite_audit.md differs from the result files")
    DOC.write_text(new)
    print(f"wrote {DOC} ({len(made)} blocks available)")


if __name__ == "__main__":
    main()
