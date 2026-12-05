"""Fraud operations simulator: which decision policy is preferable under which operating conditions.

A discrete-time world (hourly transactions, daily operations) built around the repository's saved models:
legitimate traffic and customers (`traffic`), fraudster archetypes with adaptation and injected novel patterns
(`fraudsters`), scoring and retraining (`models`), a human review team with capacity, fatigue and an explicit
overflow rule (`reviewers`), label regimes that decide what the retrainer sees (`labels`), ten decision policies
(`policies`), label-free monitoring (`monitoring`), the cost model and metrics (`metrics`), the day loop
(`engine`), experiment designs and analysis (`experiments`, `analysis`), and the report (`report`).

Everything this package reports is simulated: it depends on the assumptions listed in each module's docstring and in
docs/operations_simulation.md, and only the model's behaviour on the transactions themselves is measured.
"""
