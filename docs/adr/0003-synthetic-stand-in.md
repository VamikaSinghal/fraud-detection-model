# 0003. Run end to end on a synthetic PaySim-shaped stand-in; stamp every report

- Status: accepted, 2026-11-19
- Evidence: `DATASHEET.md`, `fraud_detection/synth.py`, `fraud_detection/config.py: data_source()`

## Context
PaySim is a Kaggle download that needs credentials. (Since A16-01 an open, checksum-locked copy needs none:
`fraud-benchmark download paysim_mirror`.) Without them nothing downstream could be built, tested or run in CI.

## Decision
Write a generator with the PaySim schema and its main mechanics (fraud only in TRANSFER and CASH_OUT, drained origin
accounts, inconsistent destination balances, reused mule accounts). Every report, the model card, the datasheet and
the results site print which data produced them. `make real` runs the whole pipeline on PaySim once the token exists.

## Consequences
- CI runs the entire stack on 60,000 synthetic rows on every push.
- Synthetic numbers are not a benchmark, and every document says so. The test split has about 60 frauds, which is why
  `reports/confidence.md` reports wide intervals.
- Some findings may be artefacts of the generator (for instance how cleanly balance arithmetic separates fraud). The
  ablation and evasion reports quantify that dependence so it can be checked on the real data.
