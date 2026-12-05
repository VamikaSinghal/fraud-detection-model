# Privacy deep audit: membership inference and the request log (sprint A08)

_Status: DRAFT. Sections marked PENDING wait for queued runs._

Everything here is measured on SYNTHETIC PaySim-shaped data from `fraud_detection.synth` (300,000 rows, 0.13%
fraud). Nothing is a statement about real customers. The attacker in the strong attacks samples from the same
generator as the defender, which is the best case for an attacker. Branch `sprint/a08-privacy`; machine-readable
results in `experiments/results/a08-privacy/`, tables in `experiments/results/a08-privacy/tables.md`.

## 1. Summary

PENDING (written last).

## 2. What `privacy.py` did, read line by line

The module (as found, commit c94feb0) runs one attack on one trained model and one split.

| Question | What the code did | Consequence |
|---|---|---|
| Which attack | Loss threshold (Yeom et al. 2018): score = minus the log loss of the row under its true label (`per_example_loss`, probability clipped at 1e-7) | The weakest standard attack. It uses one threshold for every row, so it cannot tell "low loss because memorised" from "low loss because easy" |
| Members / non-members | Training-split rows against test-split rows of the shipped random 70/15/15 split | For frauds that is 273 against 58. The 59 validation frauds were not used |
| Balancing | `_balanced` drew min(n_in, n_out) rows from each side without replacement: 58 of the 273 training frauds, one seed | Four member frauds in five were thrown away and the published number depended on the draw (finding P-02) |
| Threshold | None for the AUC. The "advantage" is max(TPR - FPR) over all thresholds, chosen on the very rows it is reported on | Positive even when nothing leaks (finding P-03). No threshold was ever calibrated on separate data and no true-positive rate at a fixed false-positive rate was reported |
| Metrics | ROC-AUC and advantage for all rows, frauds, legitimate rows; mean loss on train and test over all rows | No intervals. The "all rows" AUC is the legitimate-row AUC (99.87% of rows). The train/test loss columns hide the fraud gap for the same reason |
| Attacker knowledge | The exact engineered feature vector including account-history features, the label, the raw probability at full precision, no shadow models | A reasonable weak attacker. The report said the numbers are "a lower bound"; it did not say how loose |
| Members of the booster | Every training-split row | `HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1)` holds out a stratified tenth of what it is given and grows no tree on it: 27 of the 273 "member" frauds are in no tree (finding P-05) |
| Leaf-size sweep | Random forest with 100 trees (the saved forest has 150), one seed, attack on the same 58 test frauds, recommended leaf picked by test PR-AUC | Already reported by A01 (test-selected) and AUD-17 (underpowered). Section 9 measures it across ten worlds |

## 3. Method of this study

**Worlds.** A world is one fresh generator draw (300,000 rows, 390 frauds) pushed through the repository's own
pipeline (`synth.generate` -> drop leakage -> account history on the whole file -> stratified 70/15/15 split ->
`engineer` -> matrix), with the data seed also used as split seed and training seed, exactly as the shipped run uses
42. Members are the 210,000 training rows (273 frauds); non-members are the validation and test rows (117 frauds),
which nothing in this study tunes or calibrates on. The split is random, so members and non-members are exchangeable
before training: any separation between them is caused by training. World 42 is the shipped data and reproduces the
shipped models exactly (refit difference 0.0 for all three; the labels and 26 of 28 feature columns are bit-identical,
`dest_prior_amount` and `orig_prior_amount` differ by at most 3.4e-7 because the shipped parquet predates the
running-sum fix in `sequence.add_history`).

**Models.** `lr`, `rf` and `hgb` are the repository's definitions (`train.build_models`), `hgb` with the tuned
hyperparameters of the served model (`models/tuned_params.json`).

**Attacks.** The signal is phi = logit of the probability the model gives the true class (a monotone transform of the
loss; the raw decision function where there is one, so nothing saturates).

- `loss_global`: one threshold on phi for everybody. This is `privacy.py`'s attack.
- `confidence_no_label`: one threshold on max(p, 1 - p); the attacker does not know the label.
- `lira_offline` (the primary strong attack, chosen before looking at results): Carlini et al. 2022, offline
  variant. For each target row the attacker scores it with shadow models that never saw it and asks how many
  standard deviations the target model's phi sits above their mean. `lira_offline_gsd` uses one pooled standard
  deviation (it ranks rows exactly like phi minus the shadow mean, so `difficulty_offset` is the same attack and is
  not listed separately below); `lira_offline_4sh` uses only four shadow models.
- `shadow_classifier`: a Shokri-style attack model on (phi, the 28 features), trained on other worlds' rows with
  known membership, five folds by world.
- `lira_online` (section 10): the attacker additionally holds the candidate pool and trains shadow models with and
  without each row.

Shadow models are simply the other worlds' models: the same recipe trained on disjoint synthetic draws with new seeds
(1001 to 1040). The shipped world is never used as a shadow.

**What the attacker is assumed to know.** The model recipe, a sampler for the data distribution, the target row's
engineered features as the model saw them (including the six account-history features), its label, and the raw score
at full precision. On real data the attacker's distribution would not match the defender's exactly and the attack
would be weaker; this study cannot say by how much.

**Evaluation.** Every (world, row) instance of the 40 attacker worlds goes on one ROC: 10,920 member and 4,680
non-member fraud instances, and 40,000 + 40,000 sampled legitimate instances. Reported: AUC and TPR at FPR 0.1%, 1%
and 5%, read off the pooled ROC with ties counted against the attacker (`mi_lib.tpr_at_fpr`). Intervals are a
two-stage bootstrap (worlds, then rows within worlds; 400 replicates for frauds, 100 for legitimate rows), so they
include data-draw, split and training-seed variation, which a row bootstrap on one model leaves out. Separately,
thresholds are calibrated on other worlds and applied to held-out worlds (five folds), which is what an attacker can
actually do; the realized false-positive rate is reported next to the target. TPR at 0.1% FPR on frauds rests on four
allowed false positives among 4,680 non-members: its order of magnitude is informative, its second digit is not.

PENDING: sections 4 to 14.
