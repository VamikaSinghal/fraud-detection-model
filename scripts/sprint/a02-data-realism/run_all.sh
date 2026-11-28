#!/bin/bash
# Every experiment behind docs/data_realism_audit.md, in the order it was run. One process at a time (the machine is
# shared); each step takes 2-10 minutes on a loaded 8-core machine. Results land in
# experiments/results/a02-data-realism/. Synthetic PaySim-shaped data unless a script says otherwise.
#   bash scripts/sprint/a02-data-realism/run_all.sh
set -eu
PY=${PY:-/Users/vamikasinghal/new_project/.claude/worktrees/sprint/.claude/sprint/py}
D=scripts/sprint/a02-data-realism
cd "$(git rev-parse --show-toplevel)"
sw() { $PY $D/e6_sweep.py --variant "$1" --seed "$2" --part "$3"; }

$PY $D/repro_check.py                                   # harness == shipped pipeline; default CSV byte-identical
$PY $D/e1_signatures.py --variant default --seed 42     # rules, shallow trees, hand rule vs HGB, rules under attack
for v in default consistent harder; do sw $v 42 core; done
for v in default consistent harder; do sw $v 42 trust; done
$PY $D/e2_adversarial_validation.py                     # synthetic random/temporal; ULB (real anonymized)
$PY $D/e4_time_entities.py                              # time artifacts, entity realism, what history encodes
$PY $D/e5_real_reference.py                             # ULB: HGB vs shallow trees, 3 split seeds
for s in 43 44; do for v in default consistent harder; do sw $v $s core; done; done
for s in 43 44; do for v in default consistent harder; do sw $v $s trust; done; done
for s in 42 43 44; do for v in default harder; do sw $v $s ablation; done; done
for s in 42 43 44; do sw consistent $s ablation; done
for k in k_dest_credit k_dest_noise k_drains k_more_drains k_fraud_balance k_fraud_amounts k_zero_balance \
         k_balance_noise k_mule_legit harder_mule_legit; do
  sw $k 42 pr                                           # one knob at a time: which mechanism moves PR-AUC
done
$PY $D/e1_signatures.py --variant consistent --seed 42
$PY $D/e1_signatures.py --variant harder --seed 42
for k in k_mule_legit harder_mule_legit k_drains k_dest_credit; do sw $k 42 trust; done
$PY $D/summarize.py                                     # tables and the realism scorecard
