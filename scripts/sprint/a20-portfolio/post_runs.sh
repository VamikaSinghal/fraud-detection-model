#!/bin/bash
# After run_all.sh: execute the five notebooks in the tune_first copy (notebook 02 rewrites that copy's
# data/processed/, so this must come last), then run `fraud-lineage --strict` there to see whether the documented
# staleness check notices. Results go to experiments/results/a20-portfolio/.
#
# Usage (from the root of this worktree): bash scripts/sprint/a20-portfolio/post_runs.sh BASE
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git rev-parse --show-toplevel)
BASE=${1:?usage: post_runs.sh BASE}
PY=${PY:-/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py}
RES=$REPO/experiments/results/a20-portfolio
ws=$BASE/tune_first
[ -d "$ws" ] || { echo "no workspace $ws" >&2; exit 2; }
cd "$ws" || exit 2
echo "== notebooks: $(date -u +%FT%TZ)"
"$PY" "$HERE/notebooks_smoke.py" --out notebooks_smoke.json > "$BASE/notebooks_smoke.log" 2>&1
echo "notebooks exit $?"
"$PY" -m fraud_detection.lineage --strict > "$BASE/lineage_after_notebooks.log" 2>&1
echo "lineage --strict after the notebooks: exit $?" | tee -a "$BASE/lineage_after_notebooks.log"
cp notebooks_smoke.json "$RES/notebooks_smoke.json"
cp "$BASE/lineage_after_notebooks.log" "$RES/lineage_after_notebooks.log"
grep -v -E '^\[sprint py\]' "$BASE/notebooks_smoke.log" | tail -60 > "$RES/notebooks_smoke.log"
echo "POST DONE"
