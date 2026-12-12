"""Put the README's "What the current run shows" bullets from several runs side by side.

    $PY scripts/sprint/a15-reproducibility/readme_bullets.py committed literal tuned_first reproduce_xgb_present
        [--out experiments/results/a15-reproducibility/readme_bullets.json]

`committed` is README.md in this checkout; any other name is a run collected by ws.py under
experiments/results/a15-reproducibility/runs/. For every bullet label (Model, Confidence, ...) the script lists the
numbers each version prints, marks the labels on which the versions disagree in any number, and keeps the full text.
Numbers are compared as printed, so a rewording that keeps the numbers is not counted as a difference.
"""

import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RUNS = REPO / "experiments" / "results" / "a15-reproducibility" / "runs"
NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?x?(?![\w])")


def bullets(text: str) -> dict[str, str]:
    block = text.split("<!-- summary:start -->")[1].split("<!-- summary:end -->")[0]
    out = {}
    for line in block.splitlines():
        m = re.match(r"- \*\*([^*]+?)\.?\*\* (.*)", line)
        if m:
            out[m.group(1)] = m.group(2)
        elif line.startswith("- _Not run"):
            out["(not run)"] = line[2:]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("versions", nargs="+")
    p.add_argument("--out", default="experiments/results/a15-reproducibility/readme_bullets.json")
    a = p.parse_args()
    texts = {}
    for v in a.versions:
        path = REPO / "README.md" if v == "committed" else RUNS / v / "README.md"
        texts[v] = bullets(path.read_text())
    labels = []
    for b in texts.values():
        labels += [k for k in b if k not in labels]
    rows = []
    for label in labels:
        numbers = {v: NUMBER.findall(texts[v].get(label, "")) for v in a.versions}
        present = {v: label in texts[v] for v in a.versions}
        rows.append({"bullet": label, "present": present, "numbers": numbers,
                     "all_versions_print_the_same_numbers": len({json.dumps(n) for n in numbers.values()}) == 1,
                     "text": {v: texts[v].get(label) for v in a.versions}})
    base = a.versions[0]
    res = {"versions": a.versions, "bullets": rows,
           "bullets_with_different_numbers_vs_first": {
               v: [r["bullet"] for r in rows if r["numbers"][v] != r["numbers"][base]] for v in a.versions[1:]}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for r in rows:
        flag = " " if r["all_versions_print_the_same_numbers"] else "*"
        print(f"{flag} {r['bullet']}")
        for v in a.versions:
            print(f"      {v:24s} {' '.join(r['numbers'][v]) if r['present'][v] else '(absent)'}")
    print(json.dumps({k: (len(v), len(rows)) for k, v in res["bullets_with_different_numbers_vs_first"].items()}))


if __name__ == "__main__":
    main()
