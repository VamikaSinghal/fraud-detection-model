Trust part of E6 rerun on `worktree-sprint` after the independent verification, with the evasion attacks as
rewritten there (partial_drain and small_amounts keep the bank's destination booking; split_transaction counts
earlier pieces in the history and never overdraws). Command, from the worktree root:

    $PY scripts/sprint/a02-data-realism/e6_sweep.py --variant <default|consistent> --seed <42|43|44> --part trust --tag _sprint_head

The `hgb`, `ood` and `temporal` blocks equal those in `../sweep/` at every seed; only `evasion` differs. Read with
section 5.5 of docs/data_realism_audit.md. Synthetic PaySim-shaped data.
