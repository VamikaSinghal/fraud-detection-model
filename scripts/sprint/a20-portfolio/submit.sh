#!/bin/bash
# Hand one command to slot_worker.sh. The worker takes one command at a time from QUEUE/next.cmd, so this waits
# until the previous one has been taken, then writes the new one atomically. The command runs with `bash -c` in the
# worker's directory (the worktree root) with $PY set to the sprint wrapper.
#
# Usage: bash submit.sh QUEUE 'command ...'
set -u
Q=${1:?usage: submit.sh QUEUE 'command ...'}
shift
mkdir -p "$Q"
while [ -f "$Q/next.cmd" ]; do sleep 1; done
printf 'export PY=%s; %s\n' "${PY:-/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py}" "$*" > "$Q/next.cmd.tmp"
mv "$Q/next.cmd.tmp" "$Q/next.cmd"
echo "queued: $*"
