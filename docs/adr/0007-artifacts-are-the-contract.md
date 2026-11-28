# 0007. Modules write JSON artifacts; every document is generated from them

- Status: accepted, 2026-11-20
- Evidence: `ARCHITECTURE.md`, `fraud_detection/model_card.py`, `fraud_detection/report.py`, `fraud_detection/lineage.py`

## Context
A model card written by hand drifts from the numbers within a retrain. This project's README did exactly that before
it was generated.

## Decision
Each trust module writes `models/<name>.json` and `reports/<name>.md`. The model card, REPORT.md, the datasheet, the
threat model, the README summary block and the results site are assembled from those files and never compute
anything. A missing artifact is printed as "not run". A lineage check compares artifact write times with the model's
and the data's.

## Consequences
- A number in a document can always be traced to the module that produced it.
- The lineage check found two reports that predated a retrain on its first run.
- Adding a module means adding it to the lineage registry and the generators; `ARCHITECTURE.md` lists the steps.
