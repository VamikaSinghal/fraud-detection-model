#!/bin/bash
# Reproduce every a04-redteam result, one heavy process at a time, from the worktree root:
#   bash scripts/sprint/a04-redteam/run_all.sh [step ...]      # steps: surrogates e1 e3 e5 e6 e4 (default: all)
# e6 needs e3's cached grid table. Each step logs to experiments/results/a04-redteam/logs/<step>.log; the chain
# continues if one step fails.
# Needs the baseline artifacts (data/processed/*.parquet, models/best.joblib, hardened.joblib, ensemble.joblib).
PY=${PY:-/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py}
D=scripts/sprint/a04-redteam
LOG=experiments/results/a04-redteam/logs
mkdir -p "$LOG"
steps=("$@")
[ ${#steps[@]} -eq 0 ] && steps=(surrogates e1 e3 e5 e6 e4)
for s in "${steps[@]}"; do
  case $s in
    surrogates) cmd=("$PY" "$D/build_surrogates.py" --seeds 1001 1002 1003) ;;
    e1) cmd=("$PY" "$D/e1_realism.py") ;;
    e3) cmd=("$PY" "$D/e3_adaptive.py") ;;
    e4) cmd=(bash -c "for seed in 0 1 2; do $PY $D/e4_hardening.py --seed \$seed || exit 1; done") ;;
    e5) cmd=("$PY" "$D/e5_flood_monitor.py") ;;
    e6) cmd=("$PY" "$D/e6_mechanisms.py") ;;
    *) echo "unknown step $s"; continue ;;
  esac
  start=$(date +%s)
  "${cmd[@]}" > "$LOG/$s.log" 2>&1
  echo "$s exit $? after $(( $(date +%s) - start ))s" | tee -a "$LOG/status.txt"
done
