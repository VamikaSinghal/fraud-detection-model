#!/bin/bash
# Make a clean copy of a commit of this repository, as a new user gets it from `git clone`: only tracked files, no
# data/, no models/, no reports/figures/, no runs/. The copy is its own throwaway git repository (one commit) so that
# `git rev-parse` works there, which the sprint Python wrapper uses to find the source tree and which the run log
# and lineage stamp on their records. Nothing is written to this repository.
#
# Usage (from the root of this worktree):
#   bash scripts/sprint/a20-portfolio/clean_copy.sh DEST [COMMIT]
set -eu
DEST=${1:?usage: clean_copy.sh DEST [COMMIT]}
COMMIT=${2:-HEAD}
SRC=$(git rev-parse --show-toplevel)
SHA=$(git -C "$SRC" rev-parse "$COMMIT")
if [ -e "$DEST" ]; then
  echo "refusing: $DEST exists" >&2
  exit 1
fi
mkdir -p "$DEST"
git -C "$SRC" archive "$SHA" | tar -x -C "$DEST"
git -C "$DEST" init -q
git -C "$DEST" add .
git -C "$DEST" -c user.name="clean-copy" -c user.email="clean-copy@localhost" commit -q -m "clean copy of $SHA"
echo "$SHA" > "$DEST/.clean_copy_of"
echo "clean copy of ${SHA:0:10} in $DEST ($(git -C "$DEST" ls-files | wc -l | tr -d ' ') tracked files)"
