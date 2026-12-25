#!/bin/bash
# The clean-checkout runs behind docs/project_positioning.md section 3, one after the other (one heavy process at a
# time on a shared machine):
#   ci            .github/workflows/ci.yml on a fresh copy (lint, tests, benchmark smoke, 60k-row smoke pipeline)
#   literal       the README quick start of commit 31ce390 in that README's order (300k rows)
#   literal_core  only its first four commands (synth, splits, train, evaluate): which model gets evaluated
#   tune_first    this branch's README quick start (the order that reproduces the published headline)
#   quickstart    docs/QUICKSTART.md
# Each run gets its own clean copy of COMMIT (default HEAD; set COMMIT=31ce390 to repeat the recorded runs) under
# BASE (default: a new folder in /tmp). Results (step tables and the files summarize.py reads) are copied to
# experiments/results/a20-portfolio/runs/<name>/.
# To wait for a compute slot once instead of once per step, start it through held.py:
#   $PY scripts/sprint/a20-portfolio/held.py bash scripts/sprint/a20-portfolio/run_all.sh BASE tune_first
# or keep one slot for a whole session with slot_worker.sh and hand it commands with submit.sh.
#
# Usage (from the root of this worktree): [COMMIT=sha] bash scripts/sprint/a20-portfolio/run_all.sh [BASE] [names...]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git rev-parse --show-toplevel)
BASE=${1:-$(mktemp -d)}
shift || true
NAMES=${*:-ci literal tune_first quickstart}
COMMIT=${COMMIT:-HEAD}
OUT=$REPO/experiments/results/a20-portfolio/runs
mkdir -p "$BASE" "$OUT"
for name in $NAMES; do
  case $name in
    ci) steps=$HERE/ci_replica.steps ;;
    literal) steps=$HERE/readme_literal.steps ;;
    literal_core) steps=$HERE/literal_core.steps ;;
    tune_first) steps=$HERE/tune_first.steps ;;
    quickstart) steps=$HERE/quickstart.steps ;;
    *) echo "unknown run $name" >&2; exit 2 ;;
  esac
  ws=$BASE/$name
  rm -rf "$ws" "$BASE/logs_$name"
  bash "$HERE/clean_copy.sh" "$ws" "$COMMIT"
  tsv=$BASE/$name.steps.tsv
  echo "== $name: $(date -u +%FT%TZ)"
  bash "$HERE/run_steps.sh" "$ws" "$steps" "$tsv" "$BASE/logs_$name"
  rm -rf "$OUT/$name"
  mkdir -p "$OUT/$name/logs"
  cp "$tsv" "$OUT/$name/steps.tsv"
  cp "$ws/.clean_copy_of" "$OUT/$name/commit.txt"
  for f in models/test_metrics.json models/metrics_val.json models/tuned_params.json models/lineage.json \
           serve_smoke.json demo_smoke.json README.md; do
    if [ -f "$ws/$f" ]; then cp "$ws/$f" "$OUT/$name/$(echo "$f" | tr / _)"; fi
  done
  for f in "$BASE/logs_$name"/*.out; do
    tail -40 "$f" > "$OUT/$name/logs/$(basename "$f")"
  done
  # /usr/bin/time's resource lines (indented number, two spaces, a word) are dropped; its "real/user/sys" line and
  # the wrapper's slot-wait messages are kept, because summarize.py reads them
  for f in "$BASE/logs_$name"/*.err; do
    grep -v -E '^ +[0-9]+  [a-z]' "$f" | tail -40 > "$OUT/$name/logs/$(basename "$f")"
  done
  echo "== $name done: $(date -u +%FT%TZ)"
done
echo "ALL DONE"
