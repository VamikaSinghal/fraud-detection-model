"""Adversarial red-team study of the fraud detection system.

The question this package answers: if an intelligent fraudster knew our system and could adapt over time, what
would actually stop them? Unlike `adversarial.py`, which edits recorded transactions directly, every attack here
produces transactions a real ledger could record:

- `constraints.py`  what an attacker can and cannot change, and a validator for any transaction
- `simulator.py`    victims, mule accounts and attack campaigns; ledger-consistent transactions with derived history
- `systems.py`      the defended decision systems under test (model, hardened model, deployed stack, full hardened
                    stack, simple rules), each returning allow / review / block with the reason
- `attacks.py`      the attack registry with its threat model, from non-adaptive to adaptive-over-time
- `harness.py`      runs attacks against systems over seeds, stores every attempt, computes the metrics
- `analysis.py`     failure analysis: what changed, which gate let it through, was it preventable
- `report.py`       docs/red_team_report.md
- `cli.py`          `fraud-redteam run | report | show`
"""
