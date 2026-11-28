# Architecture decision records

Short records of the choices that shaped this project: what was decided, what else was on the table, and what it
costs. Each one points at the report that is the evidence for it, so a decision can be revisited when the evidence
changes (for example, on the real PaySim run). Format after Michael Nygard's ADR template.

| # | Decision | Status |
|---|---|---|
| [0001](0001-select-by-pr-auc.md) | Select and report models by PR-AUC, not accuracy | Accepted |
| [0002](0002-cost-based-threshold.md) | Decide with a cost-derived threshold on a calibrated probability | Accepted |
| [0003](0003-synthetic-stand-in.md) | Run end to end on a synthetic PaySim-shaped stand-in; stamp every report | Accepted |
| [0004](0004-strictly-earlier-history.md) | Account-history features use strictly earlier transactions only | Accepted |
| [0005](0005-three-way-decision.md) | Three-way decision; novelty forces review | Accepted |
| [0006](0006-llm-writes-never-decides.md) | The language model writes case notes; it never decides | Accepted |
| [0007](0007-artifacts-are-the-contract.md) | Modules write JSON artifacts; every document is generated from them | Accepted |
| [0008](0008-release-gate.md) | Promotion goes through a gate with stated, noise-aware tolerances | Accepted |
| [0009](0009-cumulative-counts-expected-drift.md) | Treat cumulative per-account counts as expected drift | Accepted |
| [0010](0010-hold-the-hardened-model.md) | Do not promote the adversarially hardened model yet | Accepted |
