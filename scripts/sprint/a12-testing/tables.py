"""Markdown tables for docs/test_suite_audit.md, generated from the result files so the document cannot drift from
them (sprint a12-testing).

    $PY scripts/sprint/a12-testing/tables.py > /tmp/tables.md
"""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path

RES = Path(__file__).resolve().parents[3] / "experiments" / "results" / "a12-testing"
CATS = ("code_path", "numerical", "scientific", "data", "statistical", "security", "integration")


def short(test: str) -> str:
    cls, name = test.split("::", 1)
    return f"{cls.split('.')[-1].replace('test_', '', 1)}::{name}"


def line_of(file: str, old: str) -> int:
    text = (RES.parents[2] / file).read_text()
    return text[: text.index(old)].count("\n") + 1 if old in text else 0


def mutation_table(before: dict, after: dict | None) -> list[str]:
    out = ["| Mutant | Bug (file:line) | Category | Existing suite: killed by | New tests: killed by |",
           "|---|---|---|---|---|"]
    for mid, m in sorted(before["mutants"].items()):
        loc = f"`{Path(m['file']).name}:{line_of(m['file'], m['edits'][0][0])}`"
        old = ", ".join(short(t) for t in m["killed_by"][:4]) + (f" (+{len(m['killed_by']) - 4})"
                                                                  if len(m["killed_by"]) > 4 else "")
        new = "-"
        if after and mid in after["mutants"]:
            k = after["mutants"][mid]["killed_by"]
            new = ", ".join(re.sub(r"^sprint_testing::", "", short(t)) for t in k[:3]) + (
                f" (+{len(k) - 3})" if len(k) > 3 else "") if k else "**survives**"
        out.append(f"| {mid} | {m['what']} ({loc}) | {m['category']} | {old or '**survives**'} | {new} |")
    return out


def classification_tables() -> list[str]:
    rows = list(csv.DictReader((RES / "test_classification.csv").open()))
    funcs = {(r["file"], r["function"]): r for r in rows}
    by_file: dict[str, Counter] = {}
    for (f, _), r in funcs.items():
        by_file.setdefault(f, Counter())[r["category"]] += 1
    out = ["| File | " + " | ".join(CATS) + " | tests (collected) |", "|---" * (len(CATS) + 2) + "|"]
    for f in sorted(by_file):
        n = sum(1 for r in rows if r["file"] == f)
        out.append(f"| {f} | " + " | ".join(str(by_file[f][c] or "") for c in CATS) + f" | {sum(by_file[f].values())}"
                   f" ({n}) |")
    tot = Counter(r["category"] for r in funcs.values())
    out.append("| **all** | " + " | ".join(f"**{tot[c]}**" for c in CATS) + f" | **{len(funcs)}** ({len(rows)}) |")
    full = ["| File | Test | Category | Also | Notes |", "|---|---|---|---|---|"]
    for (f, fn), r in sorted(funcs.items()):
        full.append(f"| {f.replace('test_', '', 1)} | `{fn}` | {r['category']} | {r['secondary']} | {r['notes']} |")
    return out + [""] + full


def isolation_table(iso: dict) -> list[str]:
    out = ["| Run | Result | Seconds | Tests whose outcome differs from the default-order run |", "|---|---|---|---|"]
    for name, r in iso["runs"].items():
        diffs = "; ".join(f"{short(d['test'])}: {d['reference']} -> {d['here']}" for d in r.get("differences", []))
        out.append(f"| {name} | {r['summary']} | {r['seconds']} | {diffs or 'none'} |")
    return out


def runtime_table(iso: dict, top: int = 15) -> list[str]:
    ref = iso["runs"]["reference"]
    dur = ref["durations"]
    total = sum(dur.values())
    ranked = sorted(dur.items(), key=lambda kv: -kv[1])
    top10 = sum(s for _, s in ranked[:10])
    out = [f"Total test time in the reference run: {total:.0f} s over {len(dur)} tests (wall {ref['seconds']} s); "
           f"the ten slowest take {top10:.0f} s ({top10 / total:.0%}).",
           "", "| File | Tests | Seconds | Share |", "|---|---|---|---|"]
    by_file: dict[str, list[float]] = {}
    for t, s in dur.items():
        by_file.setdefault(t.split("::")[0].split(".")[-1], []).append(s)
    for f, v in sorted(by_file.items(), key=lambda kv: -sum(kv[1])):
        out.append(f"| {f} | {len(v)} | {sum(v):.1f} | {sum(v) / total:.0%} |")
    out += ["", "| Test | Seconds | Share |", "|---|---|---|"]
    for t, s in ranked[:top]:
        out.append(f"| {short(t)} | {s:.1f} | {s / total:.1%} |")
    return out


def label_invariance(li: dict) -> list[str]:
    out = ["| Bundle | Components compared | Components that differ |", "|---|---|---|"]
    for name, comp in li["bundles"].items():
        diff = [k for k, v in comp.items() if v != "same"]
        out.append(f"| {name} | {', '.join(comp)} | {', '.join(diff) or 'none'} |")
    out += ["", "| JSON artifact | Leaves | Differ | Leaves that differ (list positions collapsed to *) |",
            "|---|---|---|---|"]
    for name, j in li["json"].items():
        out.append(f"| {name} | {j['leaves']} | {j['different']} | {', '.join(j['different_patterns']) or 'none'} |")
    return out


SPRINT_ADDED = ("test_sprint_", "test_tracking", "test_research_dashboard")  # files added after 4e2fb2f


def scores(before: dict, after: dict | None) -> list[str]:
    ids = sorted(m for m, v in before["mutants"].items() if not v.get("inconclusive"))
    k_all = [m for m in ids if before["mutants"][m]["killed_by"]]
    k_old = [m for m in ids if any(not t.split("::")[0].split(".")[-1].startswith(SPRINT_ADDED)
                                   for t in before["mutants"][m]["killed_by"])]
    k_new = [m for m in ids if after and m in after["mutants"] and after["mutants"][m]["killed_by"]]
    survivors = [m for m in ids if m not in k_all]
    union = sorted(set(k_all) | set(k_new))
    return [f"- mutants: {len(ids)}",
            f"- killed by the suite at the sprint head: {len(k_all)} ({', '.join(k_all)})",
            f"- killed by the pre-sprint test files alone: {len(k_old)} ({', '.join(k_old)})",
            f"- survivors of the existing suite: {len(survivors)} ({', '.join(survivors)})",
            f"- killed by the new test written for it: {len(k_new)} ({', '.join(k_new)}); of the survivors: "
            f"{len(set(k_new) & set(survivors))}",
            f"- killed by either: {len(union)}; survive everything: {sorted(set(ids) - set(union))}",
            f"- distinct existing tests that kill at least one mutant: "
            f"{len({t for m in ids for t in before['mutants'][m]['killed_by']})} of "
            f"{len(before['baseline']['outcomes'])}"]


def then_now(old: dict, new: dict) -> list[str]:
    """The same mutants at two commits: killed or survived at each, and how many tests failed."""
    def cell(m: dict | None) -> str:
        if m is None:
            return "not run"
        if m.get("inconclusive"):
            return "inconclusive"
        return f"killed ({len(m['killed_by'])})" if m["killed_by"] else "**survives**"

    out = [f"| Mutant | Bug | `{old['commit'][:7]}`: {len(old['tests'])} existing test files | "
           f"`{new['commit'][:7]}`: {len(new['tests'])} existing test files | Killers in files added in between |",
           "|---|---|---|---|---|"]
    old_files = {t.split("/")[-1].removesuffix(".py") for t in old["tests"]}
    for mid in sorted(set(old["mutants"]) | set(new["mutants"])):
        o, n = old["mutants"].get(mid), new["mutants"].get(mid)
        added = sorted({short(t) for t in (n or {}).get("killed_by", [])
                        if t.split("::")[0].split(".")[-1] not in old_files})
        shown = ", ".join(added[:2]) + (f" (+{len(added) - 2})" if len(added) > 2 else "")
        out.append(f"| {mid} | {(n or o)['what']} | {cell(o)} | {cell(n)} | {shown or '-'} |")
    return out


def main():
    before = json.loads((RES / "mutation_before.json").read_text())
    after = json.loads((RES / "mutation_after.json").read_text()) if (RES / "mutation_after.json").exists() else None
    print("\n".join(scores(before, after)), "\n")
    print("\n".join(mutation_table(before, after)), "\n")
    if (RES / "mutation_random.json").exists():
        rnd = json.loads((RES / "mutation_random.json").read_text())
        out = ["| Mutant | Mechanical change (file:line) | Killed by existing tests | Killed by new tests |",
               "|---|---|---|---|"]
        for mid, m in rnd["mutants"].items():
            old = [t for t in m["killed_by"] if "test_sprint_testing" not in t]
            new = [t for t in m["killed_by"] if "test_sprint_testing" in t]
            loc = f"`{Path(m['file']).name}:{line_of(m['file'], m['edits'][0][0])}`"
            out.append(f"| {mid} | {m['what']} ({loc}) | {len(old)} | {len(new)} |")
        print("\n".join(out), "\n")
    if (RES / "test_classification.csv").exists():
        print("\n".join(classification_tables()), "\n")
    if (RES / "isolation.json").exists():
        iso = json.loads((RES / "isolation.json").read_text())
        print("\n".join(isolation_table(iso)), "\n")
        print("\n".join(runtime_table(iso)), "\n")
    if (RES / "label_invariance.json").exists():
        print("\n".join(label_invariance(json.loads((RES / "label_invariance.json").read_text()))))


if __name__ == "__main__":
    main()
