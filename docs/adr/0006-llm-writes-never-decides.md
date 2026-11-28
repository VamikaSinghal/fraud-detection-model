# 0006. The language model writes case notes; it never decides

- Status: accepted, 2026-11-20
- Evidence: `reports/safety_evals.md`, `fraud_detection/narrate.py`, `tests/test_llm_path.py`

## Context
Analysts read a short note per flagged transaction. A language model writes better notes than a template, and also
invents evidence, borrows numbers, softens decisions and can be steered by text in its input.

## Decision
Claude writes the note from a facts object built from an allow-list of numeric fields and the model's own reasons;
identifiers and free text never reach the prompt. Every note passes a faithfulness gate (numbers must be facts,
signals must be evidence features, the action must match the decision, no unsupported context, no meta-text or
structured text) or it is discarded for the template, with the violations logged.

## Consequences
- The gate is red-teamed: the first run caught 71% of fabricated notes; two holes were fixed and later a third
  (echoed structured text) found by the injection corpus.
- A fluent, faithful but misleadingly emphasised note passes every rule. Analysts are told the note summarises the
  evidence; it is not an assessment.
