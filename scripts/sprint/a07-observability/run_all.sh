#!/bin/bash
# Every A07 world, in batches that each stay well under 10 minutes and 1.5 GB (one compute slot at a time).
# Existing per-world files are kept, so rerunning resumes. Run from the worktree root.
set -e
PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
R=scripts/sprint/a07-observability/run_worlds.py
$PY $R --role sameworld
$PY $R --role calib --seeds 5001 5002 5003 5004 5005 5006 5007 5008 5009 5010 5011 5012
$PY $R --role calib --seeds 5013 5014 5015 5016 5017 5018 5019 5020 5021 5022 5023 5024
$PY $R --role verify --seeds 7001 7002 7003 7004 7005 7006 7007 7008 7009 7010 7011 7012
for s in 6001 6002 6003 6004 6005 6006; do
  $PY $R --role scen --seeds $s
done
# the monitor-aware adversary (obs.EXTRA_SCENARIOS), added after the first pass; separate *_scenx_* files
$PY $R --role scen --extra --seeds 6001 6002 6003 6004 6005 6006
