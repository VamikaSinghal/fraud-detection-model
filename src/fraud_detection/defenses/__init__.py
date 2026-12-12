"""Unified defense experiments: which defenses work, which fail, which are redundant, and which only work under
unrealistic assumptions.

- `featurize.py`  per-dataset featurizers that recompute native features for edited transactions, with history from
                  the real timeline (so attacks happen in raw transaction space)
- `surfaces.py`   what an attacker can change, per dataset, as a grid of plans split into realistic and unrealistic
                  capabilities
- `attacks.py`    the threat registry (none, non-adaptive, defense-aware, unaware adaptive, adaptive with limited
                  budget, realistic, unconstrained adaptive, white-box bound of the grid) and attack outcomes
- `registry.py`   the defense registry: threat addressed, assumptions, information needed, availability at inference
- `system.py`     a defended system (allow / defer / block) from nine decision-time factors under one review capacity,
                  and its expected costs
- `design.py`     the staged design: single defenses, a 2^(9-2) resolution VI fraction (128 runs), confirmation
- `stats.py`      paired cluster bootstrap (Poisson weights), Holm correction, factorial effects, the stage-3 selection
                  rule
- `process.py`    training-, monitoring- and release-time defenses (cleaning, targeted audits, drift detection,
                  release gates)
- `runner.py`     the experiment runner, configuration and result storage
- `sweep.py`      the review assumptions varied one at a time (analysts' catch rate, step-up stop rate, capacity)
- `rounds.py`     adversarial training in several rounds against an attacker who re-adapts to each retrained model
- `report.py`     docs/defense_comparison.md, docs/defense_ablation_report.md and analysis.json
- `cli.py`        `fraud-defense list | schema | run | sweep | rounds | compare | show | report`
"""
