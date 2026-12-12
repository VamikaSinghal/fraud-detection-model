#!/bin/bash
# Reproduce every A01 methodology-audit experiment, one process at a time (SYNTHETIC data only).
# Run from the worktree root. Results: experiments/results/a01-methodology/*.json; logs: $LOGDIR (default /tmp).
# Each step is independent; a failing step does not stop the others.
PY=${PY:-/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py}
LOGDIR=${LOGDIR:-/tmp}
D=scripts/sprint/a01-methodology
for step in "exp_history.py" "exp_decision_time.py" "exp_hardening_es.py" \
            "exp_splits.py --part overlap unpaired paired gradient" "exp_optimism.py" "exp_duplicates.py" \
            "exp_bootstrap.py"; do
  name=$(echo "$step" | cut -d' ' -f1 | sed 's/\.py//')
  echo "=== $step ($(date +%H:%M:%S))"
  /usr/bin/time -l $PY $D/$step > "$LOGDIR/a01_$name.log" 2>&1
  echo "exit $? ($(date +%H:%M:%S)); peak RSS: $(grep 'maximum resident' "$LOGDIR/a01_$name.log")"
done
