#!/bin/bash
# After `run_all.sh BASE tune_first`: the measurements docs/project_positioning.md cites, taken in the finished clean
# copy of the corrected quick start (so they describe the merged head's own artifacts, not a copied models/ folder):
#   facts.py               deployed decision on the test split, bookkeeping signature, project size at SIZE_AT
#   image_smoke.py         the API in the Docker image's file layout vs the repository's (A20-03)
#   notebook_split_skew.py what notebooks/02_features.ipynb's split files do to the scores (A20-02)
#   post_runs.sh           executes the five notebooks (last: notebook 02 rewrites data/processed) and lineage --strict
# Results go to experiments/results/a20-portfolio/ of this worktree. One process at a time.
#
# Usage (from the root of this worktree): [SIZE_AT=COMMIT] bash scripts/sprint/a20-portfolio/measure.sh BASE
# SIZE_AT defaults to 94907c2, the sprint head the committed facts.json counts (the run that wrote it passed
# SIZE_AT=worktree-sprint, which was 94907c2 then); pass SIZE_AT=worktree-sprint to count the sprint head of today.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git rev-parse --show-toplevel)
BASE=${1:?usage: measure.sh BASE}
SIZE_AT=${SIZE_AT:-94907c2}
PY=${PY:-/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py}
RES=$REPO/experiments/results/a20-portfolio
ws=$BASE/tune_first
[ -f "$ws/models/best.joblib" ] || { echo "no finished tune_first copy in $ws" >&2; exit 2; }
cd "$ws" || exit 2
echo "== facts: $(date -u +%FT%TZ)"
"$PY" "$HERE/facts.py" --size-at "$SIZE_AT" > "$BASE/facts.log" 2>&1; echo "facts exit $?"
echo "== image_smoke: $(date -u +%FT%TZ)"
"$PY" "$HERE/image_smoke.py" --out "$RES/image_smoke.json" > "$BASE/image_smoke.log" 2>&1; echo "image_smoke exit $?"
echo "== notebook_split_skew: $(date -u +%FT%TZ)"
"$PY" "$HERE/notebook_split_skew.py" --boot 1000 --retrain-seeds 0 1 2 --out "$RES/notebook_split_skew.json" \
  > "$BASE/notebook_split_skew.log" 2>&1; echo "notebook_split_skew exit $?"
cd "$REPO" || exit 2
bash "$HERE/post_runs.sh" "$BASE"
echo "MEASURE DONE: $(date -u +%FT%TZ)"
