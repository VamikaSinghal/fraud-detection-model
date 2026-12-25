#!/bin/bash
# Run every (dataset, split) cell of the A18 baseline comparison, one process at a time (SYNTHETIC data only).
# From the worktree root:  bash scripts/sprint/a18-baselines/run_all.sh [dataset ...]
# Then:                    $PY scripts/sprint/a18-baselines/summarise.py
# A cell whose score arrays already exist in the scratch directory is skipped (FORCE=1 reruns it), so an interrupted
# run can be resumed. Cells are deterministic: a rerun rewrites the same cells/<cell>.json (timings aside).
set -u
PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
SCRATCH=${A18_SCRATCH:-runs/a18-baselines-scratch}
DATASETS=${*:-42 2001 2002 2003}
for d in $DATASETS; do
  for s in random temporal grouped; do
    if [ -z "${FORCE:-}" ] && [ -f "$SCRATCH/d${d}_${s}.npz" ]; then
      echo "=== dataset $d split $s: score arrays present, skipped"
      continue
    fi
    echo "=== dataset $d split $s $(date +%H:%M:%S)"
    $PY scripts/sprint/a18-baselines/run_cell.py --dataset "$d" --split "$s" || exit 1
  done
done
echo "=== done $(date +%H:%M:%S)"
