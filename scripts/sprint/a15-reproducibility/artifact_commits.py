"""Which commit was checked out when each committed report was written?

    $PY scripts/sprint/a15-reproducibility/artifact_commits.py [--ref 4e2fb2f]
        [--out experiments/results/a15-reproducibility/artifact_commits.json]

No report records the commit that produced it. The committed `reports/lineage.md` does record when each artifact was
written, and git records when each commit was made, so the newest commit made before an artifact's timestamp is the
latest code it can have been produced from (uncommitted edits at the time are invisible to this reconstruction). The
script reads the lineage table at `--ref`, maps every row to that commit and counts how many distinct commits the
committed set of reports spans, and how many commits changed `src/` between the oldest and the newest of them.
Standard library and git only; nothing is executed from the repository.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True, text=True).stdout.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref", default="4e2fb2f", help="commit whose reports/lineage.md is read (the sprint's base)")
    p.add_argument("--out", default="experiments/results/a15-reproducibility/artifact_commits.json")
    a = p.parse_args()
    text = git("show", f"{a.ref}:reports/lineage.md")
    rows = []
    for line in text.splitlines():
        m = re.match(r"\| ([\w\- ()._]+?) \| (?:[\w.\-]+ \| [\w.\-]+ \| )?(\d{4}-\d\d-\d\dT[\d:+]+) \| (\w+) \|", line)
        if not m:
            continue
        name, written, status = m.groups()
        commit = git("log", "-1", f"--before={written}", "--format=%h %cI", a.ref)
        sha, when = commit.split() if commit else (None, None)
        rows.append({"artifact": name, "written": written, "status_in_committed_lineage": status,
                     "newest_commit_before": sha, "commit_time": when})
    model = re.search(r"fingerprint `(\w+)`, written ([\dT:+\-]+)", text)
    commits = sorted({r["newest_commit_before"] for r in rows if r["newest_commit_before"]})
    order = git("log", "--format=%h", "--reverse", a.ref).split()
    index = {c: i for i, c in enumerate(order)}
    known = [c for c in commits if c in index]
    oldest, newest = min(known, key=index.get), max(known, key=index.get)
    between = git("log", "--format=%h", f"{oldest}..{newest}", "--", "src").split()
    res = {"ref": a.ref, "model_fingerprint_committed": model.group(1) if model else None,
           "model_written": model.group(2) if model else None,
           "model_commit": git("log", "-1", f"--before={model.group(2)}", "--format=%h", a.ref) if model else None,
           "artifacts": rows, "distinct_commits": len(commits), "oldest_commit": oldest, "newest_commit": newest,
           "commits_between_oldest_and_newest": index[newest] - index[oldest],
           "commits_touching_src_between": len(between),
           "earliest_artifact": min(r["written"] for r in rows), "latest_artifact": max(r["written"] for r in rows)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    for r in rows:
        print(f"{r['artifact']:34s} {r['written']}  {r['newest_commit_before']}  {r['status_in_committed_lineage']}")
    print(json.dumps({k: v for k, v in res.items() if k != "artifacts"}, indent=1))


if __name__ == "__main__":
    main()
