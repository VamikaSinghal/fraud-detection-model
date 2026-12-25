#!/bin/bash
# Keep the compute slot of the process that started this (held.py) and run commands submitted as files, one at a
# time, so a sequence of short checks does not queue for a slot each time. Submit a command by writing it to
# QUEUE/next.cmd (submit.sh does this); its output goes to QUEUE/<n>.log and its exit code to QUEUE/<n>.exit. Stops on the command
# "exit", or after IDLE seconds without work (default 1800), which releases the slot.
#
# Usage: bash slot_worker.sh QUEUE [IDLE_SECONDS]
set -u
Q=${1:?usage: slot_worker.sh QUEUE [IDLE_SECONDS]}
IDLE=${2:-1800}
mkdir -p "$Q"
n=0
idle=0
echo "worker ready: $(date -u +%FT%TZ)"
while [ "$idle" -lt "$IDLE" ]; do
  if [ -f "$Q/next.cmd" ]; then
    mv "$Q/next.cmd" "$Q/running.cmd"
    cmd=$(cat "$Q/running.cmd")
    rm -f "$Q/running.cmd"
    [ "$cmd" = "exit" ] && break
    n=$((n + 1))
    printf '%s\n' "$cmd" > "$Q/$n.cmd"
    echo "job $n start: $(date -u +%FT%TZ)"
    bash -c "$cmd" > "$Q/$n.log" 2>&1
    echo $? > "$Q/$n.exit"
    echo "job $n exit $(cat "$Q/$n.exit"): $(date -u +%FT%TZ)"
    idle=0
  else
    sleep 2
    idle=$((idle + 2))
  fi
done
echo "worker stopped: $(date -u +%FT%TZ)"
