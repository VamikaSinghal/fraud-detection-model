#!/bin/bash
# A20-01 recheck (correction pass): which of the three strict expected-failure tests that pinned the copied OOD
# "caught" rule failed at COMMIT (default 31ce390) as unexpected passes. Commit ea1d1f0, which removed the three
# markers, says all three did; the clean-copy CI replica recorded 2 failed. This runs just those three tests against
# the commit's own src/, tests/ and scripts/, extracted with `git archive` into a scratch folder outside any git
# repository, so the sprint wrapper puts that folder's src/ first on the path. Takes seconds.
#
# Usage (from the root of this worktree): bash scripts/sprint/a20-portfolio/recheck_a20_01.sh [SCRATCH] [COMMIT]
set -u
REPO=$(git rev-parse --show-toplevel)
SCRATCH=${1:-$(mktemp -d)}
COMMIT=${2:-31ce390}
PY=${PY:-/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py}
OUT=$SCRATCH/at_$COMMIT
rm -rf "$OUT" && mkdir -p "$OUT"
git -C "$REPO" archive "$COMMIT" src tests scripts pyproject.toml | tar -x -C "$OUT"
cd "$OUT" || exit 2
if git rev-parse --show-toplevel >/dev/null 2>&1; then
  echo "refusing: $OUT is inside a git repository, so the wrapper would not use its src/" >&2
  exit 2
fi
echo "commit $(git -C "$REPO" rev-parse --short=7 "$COMMIT"); tests/test_sprint_defenses.py, the three OOD-caught tests"
"$PY" -m pytest -q -p no:cacheprovider -rxX tests/test_sprint_defenses.py -k "does_not_say_ood_catches_combined_attack"
echo
echo "the sentence the threat-model test checks at this commit (its assertion then was: 'combined_attack' not in it):"
"$PY" - <<'EOF'
import importlib.util

spec = importlib.util.spec_from_file_location("defense_tests", "tests/test_sprint_defenses.py")
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)
from fraud_detection import threat_model

print(threat_model._novelty(tests._ood_json(tests._rates()), None)["measured"][0])
EOF
