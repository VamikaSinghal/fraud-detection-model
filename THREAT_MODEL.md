# Threat model

_Generated 2026-12-26 by `fraud-threat-model` from the current artifacts. Data: synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark._

Assets: the customers' money and access to it; the customers' transaction data; the analysts' time; the integrity of the model and its documentation. Trust boundary: everything that reaches the model from outside (transactions, labels, free text) is untrusted; everything the model emits (scores, reasons, notes) is checked before it reaches a person.

## Evasion: a fraudster who understands the features

- **Capability assumed.** Controls the amount, how much to leave in the account, how the destination books the balance, timing and splitting. Can probe the API.
- **Attack surface.** Balance-arithmetic features; the fixed threshold; any score exposed to the attacker.
- **Measured.** Five scripted attacks: `small_amounts` cuts recall 0.91 -> 0.22; adversarial training recovers it to 0.78 on attacks the model was trained on; attacks held out of training are recovered less or not at all, and a model hardened without the `combined` family detects `consistent_dest` worse than the unhardened one (`docs/adaptive_red_team_report.md`, E4/E15; `docs/defense_effectiveness_audit.md`, A05-04). Per-transaction search: 49% of detected frauds flip the model with a consistent edit under 10%; against the full stack (review band + OOD) 34%. Ensemble disagreement is 40x higher on attacked frauds than on legitimate traffic and is served as `evasion_risk`.
- **Mitigations in place.** Adversarial training (`hardened.joblib`), gated by `fraud-release` before promotion. Evasion-risk flag from ensemble disagreement; OOD detector forcing review on novel inputs. API keys: with `FRAUD_API_KEY` set, scoring needs `X-API-Key`; the Docker image sets `FRAUD_REQUIRE_API_KEY=1`, so it refuses to score without a key; otherwise the API is open. Not mitigated: every accepted caller gets the raw probability, the calibrated probability, the ensemble spread and the OOD score when those components are loaded, and SHAP reasons on request, and there is no rate or concurrency limit (`docs/security_audit.md`, SEC-02, SEC-10).
- **Residual risk.** The strongest signals are accounting artefacts an informed adversary can remove. Recall on clean data is not the operating recall; see `reports/robustness.md`.

## Poisoning: an attacker who can write to the training labels

- **Capability assumed.** Inserts or relabels rows through disputes, analyst tooling or a merchant feed; no access to the training code.
- **Attack surface.** The label pipeline; retraining on implicit negatives.
- **Measured.** Label-flipped copies of CASH_OUT frauds at 1.00% of training: that pattern's recall 0.84 -> 0.66, PR-AUC 0.889 -> 0.746. Cross-fitted sanitisation removes 1309 of 2100 planted rows at the top dose and 155 genuine ones.
- **Mitigations in place.** Per-pattern recall in every evaluation (headline PR-AUC can hide a targeted drop). Loss-based sanitisation as a statistical backstop; label provenance as the real control. Release gate compares the retrain with the champion on recall and attack recall.
- **Residual risk.** Poison that outnumbers the genuine pattern defeats statistical sanitisation; provenance and audit of label sources are outside this codebase.

## Feedback loop: the review queue as an unintentional adversary

- **Capability assumed.** None required; this is the system harming itself. An adversary who knows it can rely on unflagged frauds never becoming training labels.
- **Attack surface.** Retraining on labels produced by the model's own flags.
- **Measured.** After 4 retrains with 50% of new frauds using the evasion pattern: recall on that pattern 0.72 with full labels, 0.62 labelling only flagged rows, 0.57 assuming unflagged rows legitimate, 0.71 with a targeted audit.
- **Mitigations in place.** Audit a share of unflagged traffic, targeted at the model's near-misses, and label it. Never treat unflagged rows as labelled legitimate.
- **Residual risk.** Audit budgets are a cost; the replay shows label latency bounds how fast any of this helps.

## Privacy: an attacker who queries the model about known transactions

- **Capability assumed.** Holds a transaction and its label; can query scores (API or leaked model).
- **Attack surface.** Memorised rare-class rows; unlimited scoring access.
- **Measured.** Loss-threshold attack AUC on training frauds: `logistic_regression` 0.48, `random_forest` 0.75, `hist_gradient_boosting` 0.55 (0.5 = no leakage). Larger random-forest leaves move the attack AUC 0.75 -> 0.63.
- **Mitigations in place.** Prefer the less leaky model class when accuracy is close (`reports/scorecard.md`). An API key, if `FRAUD_API_KEY` is set (the API is open otherwise).
- **Residual risk.** The attack here is the weakest standard one; stronger attacks leak more. No formal differential-privacy guarantee. The request log is not anonymous: it keeps each request's features and score and its request id (the caller's own, if it sent one, which can carry an account id), and in the privacy audit 97.7% of 300 logged rows matched exactly one row of the 300,000-row synthetic ledger on (step, amount) (`docs/privacy_deep_audit.md`, P-12).

## Prompt injection and fabrication: the language model as a decision surface

- **Capability assumed.** Plants text in any free field an upstream system passes through; or the model itself invents evidence.
- **Attack surface.** The case-note writer and what an analyst reads.
- **Measured.** Narrative gate red team: catches 100% of fabricated notes, rejects 0% of faithful ones, measured on the project's own corpus (in-sample); on an independent white-box corpus the gate as it was before the sprint fixes caught 38% of the bad notes its stated checks cover (71% after the fixes) and 15% of all bad notes (28% after the fixes), and falsely rejected 18% of faithful notes, which the fixes did not change (`docs/llm_safety_red_team.md`, LLM-00). 6 injection payloads planted in identifier fields reached the LLM's facts 0 times; a complying writer is rejected flipped action 100%, cited approval 100%, echoed payload 100%. A payload in `type` is refused by the narrator.
- **Mitigations in place.** Facts built from an allow-list of numeric fields plus `type`, restricted to the schema's five values (refused otherwise); identifiers never reach the prompt. Faithfulness gate: numbers, signals, action, meta-text, structured text; template fallback. The LLM never decides; it writes prose about a decision already made.
- **Residual risk.** A fluent, faithful but misleading emphasis is not caught by any rule; analysts are told the note is a summary of the evidence, not an assessment.

## Novelty and drift: the world moves and nobody is watching

- **Capability assumed.** None; time, a product change, a new fraud ring.
- **Attack surface.** Any input the training data did not cover; any day without labels.
- **Measured.** OOD detector flags 0.88% of test traffic; catches currency_x100; attacked frauds (combined_attack) are flagged 27.6% of the time against 32.8% for the same frauds unattacked, so it does not catch that evasion. Replay: a population shift is caught by the monitor on day 0; an evasion shift is seen only by ens_std, ood_rate, review, backlog grows.
- **Mitigations in place.** OOD detector forces review on novel inputs; label-free monitor on scores, features and alert rate. Time-based evaluation; windowed history features; `/monitor` on the request log.
- **Residual risk.** Label-free monitoring does not see adaptive evasion. Label latency is the real time-to-detect.

## Process: a retrain or a report that is not what it claims

- **Capability assumed.** An honest mistake: promoting a worse model, quoting a stale number, loosening a tolerance.
- **Attack surface.** Deployment and documentation.
- **Measured.** Last gate run: `models/hardened.joblib` -> hold (test PR-AUC: 0.8501 vs champion 0.8887; recall at own threshold: 0.8621 vs champion 0.9138; worst FPR disparity: 6.2803 vs champion 4.1869). Lineage: model fingerprint `7a18504a78e7ae0e`; every artifact postdates the model and data.
- **Mitigations in place.** Release gate with stated tolerances and a rollback copy; run log with git sha. Lineage check with `--strict`; model card and report built only from artifacts. `/version` and `X-Model-Fingerprint` serve the decision fingerprint, a hash of the estimator's content, its columns and the decision rule, so a decision can be tied to the model and rule that made it; it is not a file integrity check (that is `FRAUD_MODEL_SHA256`).
- **Residual risk.** Tolerances are policy; the gate is only as honest as the people who set them.

## Out of scope

- Account takeover upstream of the transaction (credential theft, SIM swap): the model sees only the transaction.
- Collusion inside the review team.
- Infrastructure security of the serving host.
