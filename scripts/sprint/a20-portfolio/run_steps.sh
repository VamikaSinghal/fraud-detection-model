#!/bin/bash
# Run a list of documented commands in a workspace, one process at a time, and record for each the exit code, the
# wall-clock seconds and the peak resident memory (macOS `/usr/bin/time -l`). Every step runs even if an earlier one
# failed, so one broken command does not hide the state of the others; the summary says which failures cascade.
#
# Usage: bash run_steps.sh WORKSPACE STEPS_FILE OUT_TSV LOG_DIR
#   STEPS_FILE: one step per line, tab-separated: name, the command as the README/CI writes it, the command run
#   here. Lines starting with # are skipped. `$PY` (the sprint Python wrapper) and `$A20` (this script's folder)
#   are exported to every step.
set -u
WS=$1; STEPS=$2; OUT=$3; LOGS=$4
export PY=${PY:-/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py}
export A20
A20=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$LOGS"
printf "step\tdocumented\tcommand\texit\tseconds\tpeak_rss_bytes\n" > "$OUT"
while IFS=$'\t' read -r name documented cmd; do
  [ -z "${name:-}" ] && continue
  case "$name" in \#*) continue ;; esac
  start=$(date +%s)
  ( cd "$WS" && /usr/bin/time -l bash -c "$cmd" ) > "$LOGS/$name.out" 2> "$LOGS/$name.err" < /dev/null
  rc=$?
  end=$(date +%s)
  rss=$(grep "maximum resident set size" "$LOGS/$name.err" | tail -1 | awk '{print $1}')
  printf "%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "$documented" "$cmd" "$rc" "$((end - start))" "${rss:-}" >> "$OUT"
  echo "[$name] exit $rc in $((end - start))s"
done < "$STEPS"
echo "DONE"
