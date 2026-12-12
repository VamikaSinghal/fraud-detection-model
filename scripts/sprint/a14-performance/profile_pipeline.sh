#!/bin/bash
# Profile the slowest pipeline steps one after another (one Python process at a time), then put the baseline model
# artifacts back so later serving benchmarks run against the same bundle the sprint baseline produced.
#   bash scripts/sprint/a14-performance/profile_pipeline.sh [step ...]
# Run from the worktree root. Tracked reports the steps rewrite are restored at the end.
set -u
PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
BASE=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/baseline
HERE=scripts/sprint/a14-performance
LOG=experiments/results/a14-performance/steps/profile_pipeline.log
mkdir -p experiments/results/a14-performance/steps
STEPS=("$@")
if [ ${#STEPS[@]} -eq 0 ]; then
  STEPS=(poison feedback tune ablation uncertainty confidence experiments adversarial privacy train drift)
fi
for step in "${STEPS[@]}"; do
  extra=""
  if [ "$step" = "adversarial" ]; then extra="--harden"; fi
  echo "=== $step $(date +%H:%M:%S) load $(sysctl -n vm.loadavg)" >> "$LOG"
  # shellcheck disable=SC2086
  "$PY" "$HERE/profile_step.py" "$step" $extra >> "$LOG" 2>&1
done
cp -cR "$BASE/models/." models/
git checkout -- reports README.md REPORT.md MODEL_CARD.md THREAT_MODEL.md DATASHEET.md 2>> "$LOG"
echo "=== done $(date +%H:%M:%S)" >> "$LOG"
