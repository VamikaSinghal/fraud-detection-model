# 0004. Account-history features use strictly earlier transactions only

- Status: accepted, 2026-11-22
- Evidence: `fraud_detection/sequence.py`, `tests/test_sequence.py`, `reports/ablation.md`

## Context
How often a destination account has received money is a strong mule signal. Computed naively over the whole file,
it leaks the future: a row would see transactions that happen after it, including other frauds into the same account.

## Decision
Compute history per account from transactions at strictly earlier steps, vectorised with a sorted (account, step) key
and `searchsorted`, on the full time-ordered file before splitting. Same-step transactions do not see each other.

## Consequences
- The feature is available at scoring time from a feature store with the same definition; nothing peeks ahead.
- Cumulative counts grow by construction and shift in any time-based split (ADR 0009); the 24-hour windowed count is
  the stationary variant.
- The ablation shows history is the third most valuable feature group, after balance errors and raw balances.
- Audit note (AUD-25): serving computes history from the request only, so a lone transaction always looks like a
  first-time destination; test recall falls from 0.914 to 0.845 when frauds are scored one at a time.
