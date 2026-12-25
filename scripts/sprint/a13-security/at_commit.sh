#!/bin/bash
# Run one of this directory's scripts against the src/ of another commit (for "before the fix" measurements).
#   bash scripts/sprint/a13-security/at_commit.sh <commit> <script.py> [args...]
# From the worktree root. The commit's src/ is exported into a fresh temporary directory, data/ and models/ are
# symlinked from this worktree (so the same baseline data and model are used), and the script runs there through the
# sprint py wrapper, which puts that directory's src/ first on PYTHONPATH. Give --out paths as absolute paths: the
# working directory is the temporary one. The temporary directory is removed afterwards.
set -eu
COMMIT=${1:?usage: at_commit.sh <commit> <script.py> [args...]}
SCRIPT=${2:?usage: at_commit.sh <commit> <script.py> [args...]}
shift 2
ROOT=$(git rev-parse --show-toplevel)
PY=/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py
SCRIPT=$(cd "$(dirname "$SCRIPT")" && pwd)/$(basename "$SCRIPT")
DIR=$(mktemp -d "${TMPDIR:-/tmp}/a13-at-commit.XXXXXX")
trap 'rm -rf "$DIR"' EXIT
git -C "$ROOT" archive "$COMMIT" src | tar -x -C "$DIR"
ln -s "$ROOT/data" "$DIR/data"
ln -s "$ROOT/models" "$DIR/models"
echo "[at_commit] $COMMIT src in $DIR (not a git checkout, so the py wrapper uses its src/)" >&2
cd "$DIR"
"$PY" "$SCRIPT" "$@"
