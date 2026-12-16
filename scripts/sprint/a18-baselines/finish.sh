#!/bin/bash
# Everything after the cells (SYNTHETIC data only): pool them, run the scorecard sensitivity and the post hoc rules
# addendum, write the tables.
# From the worktree root:  $PY scripts/sprint/a18-baselines/held.py bash scripts/sprint/a18-baselines/finish.sh
# (or without held.py; each step then queues for a compute slot on its own).
set -eu
PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
D=scripts/sprint/a18-baselines
echo "=== summarise $(date +%H:%M:%S)";              $PY $D/summarise.py
echo "=== scorecard sensitivity $(date +%H:%M:%S)";  $PY $D/scorecard_sensitivity.py
echo "=== rules addendum $(date +%H:%M:%S)";         $PY $D/rules_addendum.py
echo "=== tables $(date +%H:%M:%S)";                 $PY $D/tables.py
echo "=== finished $(date +%H:%M:%S)"
