# Privacy deep audit: membership inference and the request log (sprint A08)

Everything here is measured on SYNTHETIC PaySim-shaped data from `fraud_detection.synth` (300,000 rows, 0.13%
fraud). Nothing is a statement about real customers. The attacker in the strong attacks samples from the same
generator as the defender and knows the training recipe, which is the best case for an attacker. Branch
`sprint/a08-privacy-r4`, corrections on `sprint/a08-privacy-fix`; machine-readable results in
`experiments/results/a08-privacy/`, every table in `experiments/results/a08-privacy/tables.md` (generated from the
JSON files by `make_tables.py`).

**Corrected after independent verification (11 December).** A verifier reproduced the key numbers with its own
code and found several statements stronger than the evidence. The numbers stand; the wording has been narrowed.
The main change: "only frauds are exposed" held for a randomly sampled legitimate row, not for atypical legitimate
rows, which this study's sample hardly contains. Section 15 lists what was confirmed, partly confirmed and not
checked, and every statement that was changed.

## 1. Summary

The README says membership inference reaches AUC 0.751 against the random forest and 0.538 against the served
booster. Both numbers reproduce, and as single draws neither is wrong. But 0.538 is a low-powered estimate (58
non-member frauds, an interval of about +/- 0.09) that was read as "no leak", both come from the weakest attack
available, and the statement the earlier audit drew from them ("the leak is real for the forest only", AUD-21)
does not hold.

1. **The served booster leaks which frauds it was trained on.** With the repository's own weak attack, all 273
   training frauds and 40 independent data draws, the AUC is 0.583 [0.567, 0.598] (37 of 40 draws above 0.5; a
   placebo of validation against test frauds gives 0.504 [0.479, 0.529]). 0.538 was one draw of 58 of the 273
   training frauds; redrawing the 58 moves it between 0.46 and 0.63. Statistically convincing.
2. **A per-example attack finds far more than the published one.** An attacker who trains shadow models on fresh
   draws (offline LiRA) reaches AUC 0.913 [0.905, 0.921] against the forest and 0.644 [0.623, 0.668] against the
   booster. At a 1% false-positive rate it identifies 27.5% [17.4%, 33.9%] of the forest's training frauds and
   5.3% [4.5%, 6.6%] of the booster's (the loss threshold: 5.9% and 1.2%). Against the shipped models themselves:
   0.929 [0.900, 0.955] and 0.713 [0.658, 0.768]; each of those is one trained model and its interval is a row
   bootstrap that leaves out the variation between training runs, which is large (the booster's per-world LiRA
   AUC ranges from 0.545 to 0.782 over the 40 draws). Statistically convincing for the multi-world AUCs and for
   the order of magnitude at 1%, for an attacker who samples from the true generator and knows the recipe, on
   synthetic data; the values at 0.1% rest on four false positives and are highly uncertain.
3. **A randomly sampled legitimate row is not exposed; atypical legitimate rows were not covered.** For 2,000
   legitimate rows drawn at random per world, no attack on any full-size model, including an attacker who holds
   the whole candidate pool (online LiRA), moves the AUC outside 0.495 to 0.505 on 80,000 to 192,000 instances.
   That is a statement about the average legitimate row. An earlier version of this point said "only frauds are
   exposed", which the evidence does not support: legitimate rows that unseen models would call fraud are about
   0.1% of legitimate rows, and this study's sample holds 71 such instances for the booster (LiRA AUC 0.499
   [0.312, 0.675], which says nothing either way). Independent verification scored every legitimate row of six
   worlds and found a small signal in that group: LiRA AUC 0.561 [0.518, 0.607] for the booster (above 0.5 in 6 of
   6 worlds; TPR at 1% FPR 2.8%) and 0.555 [0.497, 0.596] for the forest. Six worlds and five shadow models:
   directionally suggestive.
   Within frauds, the exposed ones are the unusual ones: frauds that a model which never saw them would miss are
   4.1% of the booster's frauds and 55% of those the attack flags at 1% FPR.
4. **Adversarial training makes the leak much larger.** The repository's hardened booster: offline LiRA AUC 0.815
   against 0.636 for the served recipe on the same ten draws (+0.180 [+0.115, +0.249]; this is the difference
   between two pooled AUCs, and the mean of the ten per-world differences is +0.158 [+0.094, +0.222], higher in 9
   of 10 draws), 19.5% of training frauds identified at 1% FPR against 5.3%. The robustness report prices hardening in
   PR-AUC only. Statistically convincing for the direction; the cause (three times as many trees, and about seven
   attacked copies of every training fraud in the training set) is only partly separated.
5. **How much the booster leaks depends on where early stopping lands.** Across 40 draws the number of trees
   (111 to 246) and the per-draw LiRA AUC (0.545 to 0.782) correlate at Spearman 0.80. The tenth of the training
   split that scikit-learn holds out for early stopping is in no tree and shows no leak (0.494 [0.469, 0.516]):
   27 of the 273 "member" frauds of the published audit are not members of anything.
6. **Nothing tested removes the leak cheaply.** Rounding the score to two or three decimals does nothing for the
   forest and little for the booster while costing the booster 0.02 to 0.09 PR-AUC; returning only the decision
   lowers the AUC to 0.55 but still identifies 3.8% of training frauds at 1% FPR; isotonic calibration does not
   reduce it. Larger forest leaves do lower the forest's leak at no measurable PR-AUC cost (the existing report's
   claim survives ten draws) but leave LiRA at 0.787. No differential privacy is implemented and none is claimed.
7. **The strong attack needs the recipe and a lot of knowledge.** With shadow models of a different recipe most of
   the gain over the plain threshold disappears. Every attack assumes the attacker already holds the exact
   transaction (amounts, balances, step, account history as the model saw it), its label, and the full-precision
   score. `/predict` does return the raw score to 16 decimals.
8. **The request log is identified data for anyone who also holds the ledger.** It is on by default; 97.7% of
   logged rows match exactly one ledger row on (step, amount), which returns both account identifiers. That rate
   is for a 300,000-row ledger (about 400 rows per hourly step) and for 300 fraud-enriched rows (all 58 fraud
   rows and 97.1% of the 242 legitimate rows match). A caller that uses the account id as its correlation id puts
   that id on every logged row.

Fixed in `privacy.py` (with regression tests): the attack threw away four member frauds in five and depended on
the draw; the "advantage" was reported without its chance level (0.22 at the 95th percentile, above the booster's
published 0.155); the report named a model that "leaks least" from two intervals that both include 0.5. Added
after verification: a model whose whole interval lies below 0.5 is no longer listed under "the interval includes
0.5". The fix changes a published number: a regenerated report prints 0.548 [0.459, 0.644] for the booster where
the README, `reports/privacy.md`, `models/privacy.json`, the model card and the threat model showed 0.538 (0.54 in
the threat model) when this audit was written. They had to be regenerated together (not my files); since the
regeneration on `worktree-sprint` (`1cfc926`, 26 December 2026; `models/privacy.json`, which git does not track,
as that run wrote it) they show 0.548 (0.55 in the threat model). Not fixed (not my files): the ensemble's early
stopping on resampled rows (`uncertainty.py`) and the request log (`api.py`), each pinned by a strict
expected-failure test.
(Fixed after this audit for the ensemble, in the merge of `sprint/orch-oob-fix` (`84e6050`, 26 December 2026): each
member now early-stops on its out-of-bag rows, and its test is an ordinary test. The request log's strict
expected-failure tests, P-13's and P-14's, still stand.)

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
| Leaf-size sweep | Random forest with 100 trees (the saved forest has 150), one seed, attack on the same 58 test frauds, recommended leaf picked by test PR-AUC | Already reported by A01 (test-selected, A01-10) and AUD-17 (underpowered). Section 9 measures it across ten worlds. Orchestrator's note, 26 December: since the merge of `sprint/orch-leaf-fix` (`bea8d21`) the recommended leaf is chosen on validation (section 12) |

## 3. Method of this study

**Worlds.** A world is one fresh generator draw (300,000 rows, 390 frauds) pushed through the repository's own
pipeline (`synth.generate` -> drop leakage -> account history on the whole file -> stratified 70/15/15 split ->
`engineer` -> matrix), with the data seed also used as split seed and training seed, exactly as the shipped run uses
42. Members are the 210,000 training rows (273 frauds); non-members are the validation and test rows (117 frauds),
which nothing in this study tunes or calibrates on. The split is random, so members and non-members are exchangeable
before training: any separation between them is caused by training. World 42 is the shipped data and reproduces the
shipped models exactly (refit difference 0.0 for all three models; labels identical; `shipped_audit.json`,
`fidelity`).

**Models.** `lr`, `rf` and `hgb` are the repository's definitions (`train.build_models`), `hgb` with the tuned
hyperparameters of the served model (`models/tuned_params.json`).

**Attacks.** The signal is phi = logit of the probability the model gives the true class (a monotone transform of the
loss; the raw decision function where there is one, so nothing saturates).

- `loss_global`: one threshold on phi for everybody. This is `privacy.py`'s attack.
- `confidence_no_label`: one threshold on max(p, 1 - p); the attacker does not know the label.
- `lira_offline`: Carlini et al. 2022, offline variant. For each target row the attacker scores it with shadow
  models that never saw it and asks how many standard deviations the target model's phi sits above their mean.
  `lira_offline_gsd` uses one pooled standard deviation (it ranks rows exactly like phi minus the shadow mean, so
  `difficulty_offset` is the same attack and is not listed separately below); `lira_offline_4sh` uses only four
  shadow models and, like `lira_offline_gsd`, one pooled standard deviation, so its like-for-like partner is
  `lira_offline_gsd` and not `lira_offline`.
- `shadow_classifier`: a Shokri-style attack model on (phi, the 28 features), trained on other worlds' rows with
  known membership, five folds by world.
- `lira_online` (section 10): the attacker additionally holds the candidate pool and trains shadow models with and
  without each row.

All seven were coded before any multi-world result existed (commit 0d7cfc5; first results in 10eb210), and
`lira_offline` is the one the code uses for the secondary analyses (by difficulty, per world, paired differences).
This document quotes `lira_offline` as the strong attack throughout. That it is "the primary attack" was written
down after the first results, so the choice among the three strong attacks is not provably blind; they agree within
0.03 AUC on every model, and where another is stronger (the shadow classifier on the booster, 0.672) the table
says so.

Shadow models are simply the other worlds' models: the same recipe trained on disjoint synthetic draws with new seeds
(1001 to 1040). The shipped world is never used as a shadow.

**What the attacker is assumed to know.** The model recipe, a sampler for the data distribution, the target row's
engineered features as the model saw them (including the six account-history features), its label, and the raw score
at full precision. On real data the attacker's distribution would not match the defender's exactly and the attack
would be weaker; this study cannot say by how much. Section 5 measures what a wrong recipe costs the attacker.

**Evaluation.** Every (world, row) instance of the 40 attacker worlds goes on one ROC: 10,920 member and 4,680
non-member fraud instances, and 40,000 + 40,000 sampled legitimate instances (per world 1,000 training rows and
1,000 validation and test rows, drawn at random; a kind of legitimate row that makes up 0.1% of traffic appears
about twice per world, so this sample says nothing about rare kinds of legitimate rows). Differences between a
variant and its baseline (sections 7 to 9) are differences between two such pooled statistics, bootstrapped over
worlds; they are not means of per-world differences, and where the two disagree both are given. Reported: AUC and TPR at FPR 0.1%, 1%
and 5%, read off the pooled ROC with ties counted against the attacker (`mi_lib.tpr_at_fpr`). Intervals are a
two-stage bootstrap (worlds, then rows within worlds; 400 replicates for frauds, 100 for legitimate rows), so they
include data-draw, split and training-seed variation, which a row bootstrap on one model leaves out. Separately,
thresholds are calibrated on other worlds and applied to held-out worlds (five folds), which is what an attacker can
actually do; the realized false-positive rate is reported next to the target. TPR at 0.1% FPR on frauds rests on four
allowed false positives among 4,680 non-members: its order of magnitude is informative, its second digit is not.

**Checks on the pipeline itself.** (a) Placebo: validation rows as "members" against test rows, both unseen, give
AUC 0.495 to 0.504 for every model and both attacks, all intervals covering 0.5. (b) Shuffling the membership bits
inside every world gives LiRA AUC 0.499 to 0.506 (`verify_headlines.json`), so pooling worlds on one ROC creates no
signal. (c) `verify_headlines.py` recomputes the pooled AUCs and TPRs with scikit-learn's `roc_auc_score` and
`roc_curve` and its own likelihood-ratio code, sharing nothing with `mi_lib`'s metrics: every number agrees with the
stored one to five decimals. (d) The specialist re-ran `analyze_worlds.py --suite main` on the cached score
matrices on 11 December and reports that it reproduced the committed `worlds_main.json` byte for byte except its
`runtime_s` line, and that `make_tables.py` regenerated `tables.md` unchanged at that commit. A reader cannot repeat
(c) or (d) for the multi-world numbers from a clean checkout: the score matrices (`runs/a08-privacy/`, 48 MB) are
not committed, so `verify_headlines.py` checks only the online-LiRA numbers from committed files, and recomputing
the 40-world numbers needs the 17-minute retrain of section 5 (and 34 minutes more for the mitigation suite). The
independent
verifier retrained six of the 40 worlds with its own script and matched their stored per-world values to six
decimals; the pooled 40-world numbers were compared with the JSON files, not recomputed.

**Compute.** Training took 73 minutes in total for the six suites (123 world-model fits for the main suite; times
per chunk in `runs/a08-privacy/*.json`), online LiRA two pools of 32 x 3 models. The score matrices (48 MB) are not
committed (`runs/` is ignored); the online-LiRA matrices (1.5 MB) are. Suites other than `main` use ten worlds
(1001 to 1010), a subsample of the forty, to stay inside the sprint's compute limits; the lone-request suite uses 20.

## 4. The published numbers on the shipped artifacts

Command: `$PY scripts/sprint/a08-privacy/shipped_audit.py` (9 minutes; `shipped_audit.json`). One split, one model
per kind, 273 training / 59 validation / 58 test frauds; intervals here are row bootstraps and so leave out
training-seed variation.

**They reproduce.** The attack as found returns 0.4822 / 0.7509 / 0.5378 on the saved models (logistic regression /
random forest / booster), the README values.

**They are one draw of 58 from 273.** Redrawing the 58 member frauds 1,000 times:

| Model | Published | Mean over draws | sd | Range | All 273 vs 58 test | All 273 vs 117 validation+test |
|---|---|---|---|---|---|---|
| logistic regression | 0.482 | 0.481 | 0.031 | 0.378 to 0.575 | 0.481 [0.393, 0.563] | 0.498 [0.435, 0.566] |
| random forest | 0.751 | 0.751 | 0.024 | 0.667 to 0.840 | 0.751 [0.676, 0.816] | 0.766 [0.711, 0.821] |
| booster (served) | 0.538 | 0.547 | 0.028 | 0.458 to 0.634 | 0.548 [0.455, 0.633] | 0.583 [0.519, 0.652] |

With all members and both held-out splits the booster's interval excludes 0.5 even for the weak attack. (The
validation split was used to tune the booster's hyperparameters, which could only make validation frauds look more
like members; a placebo comparison of validation against test frauds gives 0.45 to 0.48 with intervals that include
0.5 for all three models.) Classification: the forest's leak under the weak attack is statistically convincing; the
booster's is directionally suggestive on this one split and confirmed across worlds in section 5.

**The "advantage" of the booster and the linear model is chance.** max(TPR - FPR) with the threshold picked on the
evaluated rows averages 0.107 and reaches 0.224 in 5% of runs when 58 members and 58 non-members come from the same
distribution (5,000 simulated runs). Published: 0.121 (logistic regression, p = 0.43), 0.155 (booster, p = 0.24),
0.414 (forest, p = 0.0002). Independent verification (2,000 runs): mean 0.107, 95th percentile 0.207 (the statistic
moves in steps of 1/58 and 0.224 is the next step), p = 0.25 for the booster. With the fixed attack, which uses
all 273 members, the booster's advantage prints as 0.189 against a chance level of 0.187: at the chance level,
still not evidence.

**Ten training seeds on the shipped split** (`train_seeds`): forest 0.771 (sd 0.006) against validation+test; booster
0.574 (sd 0.030, range 0.527 to 0.626), with 104 to 239 trees depending on where early stopping lands.

**The booster's early-stopping hold-out.** The rows sklearn held out can be reconstructed exactly from
`model._random_seed`: refitting on the remaining 189,000 rows alone, with the same class weights and 161 trees,
reproduces the shipped model's test probabilities to 0.0, while removing a different tenth changes them by up to
0.82. Mean loss: 0.0020 on the 246 fitted frauds, 0.123 on the 27 held-out frauds, 0.290 on the 117 unseen frauds.

**The shipped models under the strong attack** (40 fresh-draw shadow models, 273 training frauds against 117
validation+test frauds, row bootstrap; `worlds_main.json`, `shipped_world_42`):

| Shipped model | Loss threshold AUC | Offline LiRA AUC | LiRA TPR at 5% FPR | LiRA AUC, train vs test only |
|---|---|---|---|---|
| logistic regression | 0.498 [0.432, 0.560] | 0.536 [0.475, 0.598] | 8.1% [2.9%, 12.5%] | 0.557 [0.473, 0.640] |
| random forest | 0.766 [0.708, 0.819] | 0.929 [0.900, 0.955] | 61.5% [46.1%, 71.4%] | 0.944 [0.913, 0.972] |
| booster (served) | 0.583 [0.514, 0.651] | 0.713 [0.658, 0.768] | 28.2% [14.7%, 36.3%] | 0.743 [0.683, 0.799] |

With 117 non-members a 1% false-positive rate allows one false positive, so only the 5% column is shown. Each row
is one trained model, and a row bootstrap does not include the variation between training runs: across the 40
attacker worlds the per-world LiRA AUC ranges from 0.545 to 0.782 for the booster and from 0.863 to 0.943 for the
forest (section 5). So 0.713 and 0.929 are single draws from those ranges, not sharper estimates than the pooled
0.644 and 0.913, and their intervals are too narrow as statements about "a booster trained this way".

**Other shipped artifacts** (loss threshold only; `shipped_audit.json`, `artifacts`).

- `hardened.joblib` ran to `max_iter` = 1,000 trees (the served model stopped at 161; A01 reported this). Scored as
  `privacy.py` would score it, training-split frauds against test frauds: 0.674 [0.579, 0.769] against 0.548 for
  the served model. Its own training set also holds the attacked rows that `adversarial.harden` appends, about
  seven for each of those frauds (section 8; an earlier version said five here); section 8 measures it properly
  across worlds.
- The five bootstrap-ensemble members: in-bag frauds against out-of-bag training frauds, pooled 0.640 [0.590,
  0.696] (five clusters; members 0.605 to 0.714, with 133 to 237 trees). Frauds drawn twice or more leak more than
  frauds drawn once in all five members (0.626 to 0.763 against 0.580 to 0.685). Each member's early-stopping
  hold-out is drawn from its resample, so 59% of it (39% to 67% of its frauds) are rows the trees were also fitted
  to (finding P-09). These figures describe the shipped ensemble as audited, before the P-09 fix (`84e6050`, 26
  December 2026: members now early-stop on their out-of-bag rows); the refitted ensemble was not re-measured here.
- `ensemble_std`, which the API returns and bins into `evasion_risk`, is not a membership signal: training frauds against
  validation+test frauds 0.469 [0.408, 0.532].

## 5. Stronger attacks across 40 worlds

Commands: `$PY scripts/sprint/a08-privacy/run_worlds.py targets`, then `train --suite main --seeds 42,1001-1013`,
`1014-1027`, `1028-1040` (17 minutes), then `$PY scripts/sprint/a08-privacy/analyze_worlds.py --suite main`
(2 to 3 minutes; `worlds_main.json`).

### Fraud rows (10,920 member and 4,680 non-member instances)

| Model | Attack | AUC | TPR at 0.1% FPR | TPR at 1% FPR | TPR at 5% FPR |
|---|---|---|---|---|---|
| logistic regression | loss threshold | 0.495 [0.480, 0.511] | 0.1% [0.0%, 0.2%] | 0.9% [0.5%, 1.3%] | 4.9% [3.7%, 6.1%] |
| logistic regression | offline LiRA | 0.520 [0.508, 0.534] | 0.2% [0.1%, 0.4%] | 1.0% [0.6%, 1.7%] | 5.9% [4.5%, 7.0%] |
| random forest | loss threshold | 0.741 [0.730, 0.753] | 0.8% [0.1%, 2.4%] | 5.9% [4.0%, 8.3%] | 19.5% [16.4%, 21.4%] |
| random forest | confidence, no label | 0.712 [0.701, 0.725] | 0.0% [0.0%, 0.8%] | 4.1% [2.8%, 6.4%] | 15.9% [14.3%, 19.6%] |
| random forest | offline LiRA | 0.913 [0.905, 0.921] | 6.3% [1.6%, 9.2%] | 27.5% [17.4%, 33.9%] | 62.0% [57.1%, 66.7%] |
| random forest | offline LiRA, pooled sd | 0.910 [0.903, 0.918] | 1.4% [0.5%, 3.4%] | 21.4% [14.8%, 28.5%] | 58.8% [53.5%, 63.8%] |
| random forest | offline LiRA, 4 shadows, pooled sd | 0.891 [0.883, 0.898] | 0.6% [0.2%, 2.2%] | 16.4% [11.0%, 24.9%] | 52.2% [47.3%, 56.2%] |
| random forest | shadow classifier | 0.913 [0.905, 0.921] | 10.5% [2.2%, 15.3%] | 26.2% [19.8%, 30.3%] | 53.9% [49.9%, 58.0%] |
| booster (served recipe) | loss threshold | 0.583 [0.567, 0.598] | 0.1% [0.0%, 0.5%] | 1.2% [0.9%, 1.9%] | 5.9% [5.0%, 7.3%] |
| booster | confidence, no label | 0.578 [0.563, 0.593] | 0.1% [0.0%, 0.5%] | 1.2% [0.8%, 1.9%] | 5.7% [4.8%, 7.2%] |
| booster | offline LiRA | 0.644 [0.623, 0.668] | 2.1% [1.3%, 3.3%] | 5.3% [4.5%, 6.6%] | 14.1% [12.2%, 16.3%] |
| booster | offline LiRA, pooled sd | 0.648 [0.626, 0.669] | 2.9% [1.7%, 4.3%] | 7.2% [5.8%, 9.0%] | 17.2% [15.3%, 19.5%] |
| booster | offline LiRA, 4 shadows, pooled sd | 0.635 [0.616, 0.654] | 2.4% [0.5%, 4.0%] | 6.2% [5.1%, 7.9%] | 14.7% [12.8%, 16.7%] |
| booster | shadow classifier | 0.672 [0.654, 0.690] | 3.4% [1.1%, 5.0%] | 7.8% [5.9%, 10.2%] | 18.1% [15.9%, 20.1%] |

What this says:

- The ordering forest > booster > logistic regression holds in every one of the 40 worlds for both attacks (LiRA:
  booster above logistic regression in 39 of 40). The README's ordering survives.
- The AUC hides most of the difference between attacks. For the booster the loss threshold has AUC 0.583 but at 1%
  FPR it identifies 1.2% of members, which is what guessing gives. LiRA at the same FPR identifies four to six
  times as many. The loss threshold "works" only in the middle of the ROC, where a privacy attack is useless.
- Four shadow models lose little for the booster and more for the forest. The four-shadow rows use a pooled
  standard deviation, so they are compared with the 39-shadow pooled-sd rows: booster 0.635 and 6.2% at 1% FPR
  against 0.648 and 7.2% (intervals overlap); forest 0.891 and 16.4% against 0.910 and 21.4% (the AUC intervals
  do not overlap). An earlier version compared the booster's four-shadow row with the per-example-sd row (0.644,
  5.3%) and called it "almost as good as 39"; that comparison changed two things at once. Independent
  verification with five fresh-draw shadows on six worlds gives forest 0.884 and 18.6%, booster 0.627 and 3.7%
  (the last figure rests on seven allowed false positives). The attack is cheap: four fits of about ten seconds
  each.
- Not knowing the label costs the attacker almost nothing (0.578 against 0.583 for the booster), because nearly
  every row's true class is the confident one.
- Logistic regression: the strong attack finds a small effect (0.520, interval above 0.5; 72% of worlds above 0.5)
  with no gain at low false-positive rates. Directionally suggestive of a very small leak; practically none.

**Per world.** Loss-threshold AUC: forest mean 0.742 (sd 0.028, range 0.671 to 0.797); booster mean 0.573 (sd
0.040, range 0.480 to 0.677, three worlds at or below 0.5). LiRA: forest 0.914 (sd 0.017, 0.863 to 0.943); booster
0.671 (sd 0.065, 0.545 to 0.782), every world above 0.5. The published 0.751 and 0.538 sit inside these ranges, so
as single draws they are not wrong; what was wrong was reading 0.538 as "no leak". (The pooled booster LiRA AUC,
0.644, is lower than the per-world mean because one ROC over all worlds mixes worlds whose scores sit on different
scales.)

**Thresholds an attacker could actually set** (chosen on other worlds, applied to held-out worlds):

| Model | Attack | Target FPR | Realized FPR | TPR | False / true positives |
|---|---|---|---|---|---|
| random forest | offline LiRA | 0.1% | 0.09% | 5.2% | 4 / 568 |
| random forest | offline LiRA | 1.0% | 1.03% | 27.5% | 48 / 3,003 |
| booster | offline LiRA | 0.1% | 0.11% | 2.2% | 5 / 237 |
| booster | offline LiRA | 1.0% | 1.18% | 5.6% | 55 / 608 |
| booster | offline LiRA | 5.0% | 5.36% | 14.2% | 251 / 1,550 |
| booster | loss threshold | 0.1% | 0.41% | 0.4% | 19 / 48 |
| booster | loss threshold | 1.0% | 1.07% | 1.4% | 50 / 150 |

On fraud rows LiRA thresholds transfer between worlds (realized rates within a fifth of the target); a global loss
threshold does not transfer at the low end (0.41% realized for a 0.1% target). The numbers read off the pooled ROC above are
therefore not an artefact of choosing the threshold on the evaluated rows.

### Legitimate rows, randomly sampled (40,000 member and 40,000 non-member instances)

| Model | Loss threshold AUC | Offline LiRA AUC | LiRA TPR at 1% FPR | Shadow classifier AUC |
|---|---|---|---|---|
| logistic regression | 0.502 [0.495, 0.507] | 0.504 [0.498, 0.508] | 1.0% [0.9%, 1.3%] | 0.501 [0.496, 0.506] |
| random forest | 0.502 [0.500, 0.504] | 0.502 [0.497, 0.507] | 1.1% [0.9%, 1.3%] | 0.500 [0.495, 0.505] |
| booster | 0.501 [0.497, 0.505] | 0.500 [0.497, 0.505] | 1.0% [0.8%, 1.2%] | 0.500 [0.496, 0.506] |

No measurable leak for the average legitimate row. With this many instances an AUC of 0.51 would have been
detected, so the statement is "below about 0.508", not "zero". (The forest's loss threshold has TPR 0% at every FPR
because the forest gives exactly 0 to most legitimate rows and tied scores are counted against the attacker.) A
likely reason frauds differ is the class weighting: 273 frauds carry as much training weight as 209,727 legitimate
rows, about 770 times as much per row. That explanation was not tested as such, and removing the weights does not
remove the fraud leak (section 8).

**Atypical legitimate rows are not covered by this sample.** The fraud analysis below splits frauds by difficulty;
the legitimate rows were never split that way in the original study. Doing it afterwards on the same sample
(`post_verification.py --cache`, run on the study's score matrices, which are not committed; result in
`post_verification.json`; hard = shadow models that never saw the row give it mean phi below 0, that is, would
call it fraud; early-stopping hold-out rows excluded):

| Model | Group | Share of legitimate instances | Member / non-member instances | Loss threshold AUC | Offline LiRA AUC |
|---|---|---|---|---|---|
| random forest | hard | 0.05% | 25 / 16 (26 of 40 worlds) | 0.637 [0.432, 0.837] | 0.662 [0.422, 0.844] |
| random forest | the rest | 99.95% | 39,975 / 39,984 | 0.502 [0.500, 0.504] | 0.502 [0.497, 0.507] |
| booster | hard | 0.09% | 39 / 32 (33 of 40 worlds) | 0.530 [0.365, 0.687] | 0.499 [0.312, 0.675] |
| booster | the rest | 99.91% | 35,939 / 39,968 | 0.500 [0.496, 0.505] | 0.500 [0.496, 0.504] |

With 41 and 71 instances the hard rows' intervals span roughly 0.3 to 0.85: this study cannot say whether atypical
legitimate rows leak. The independent verifier scored every legitimate row of six worlds (1.7 to 1.8 million
instances, five shadow models) and reports:

| Model | Hard legitimate rows | Instances | Loss threshold AUC | Offline LiRA AUC | Worlds above 0.5 | LiRA TPR at 1% FPR |
|---|---|---|---|---|---|---|
| booster | 0.10% of rows | 1,162 member / 501 non-member | 0.559 [0.511, 0.611] | 0.561 [0.518, 0.607] | 6 of 6 | 2.8% |
| random forest | 0.05% of rows | not reported | not reported | 0.555 [0.497, 0.596] | 5 of 6 | not reported |

(Independent verification; intervals from a bootstrap over six worlds. On all legitimate rows of those six worlds
the verifier gets 0.4999 for the booster under both attacks and 0.5016 for the forest under LiRA, which confirms
the table above for the average row.) That is a small signal from six worlds and five shadows, and at 1% FPR it
identifies few rows, but it is enough that "legitimate rows show nothing under any attack" has to be read as "a
randomly sampled legitimate row shows nothing". A proper measurement needs every legitimate row of every world
scored by the shadow models; it was not run here (compute limits of the correction pass).

### Who is exposed

A fraud is called hard when shadow models that never saw it give it mean phi below 0, that is, would miss it at a
0.5 cut-off.

| Model | Share of frauds that are hard | Loss threshold AUC, hard / easy | LiRA AUC, hard / easy | LiRA TPR at 1% FPR, hard / easy | Hard share of members flagged at 1% FPR |
|---|---|---|---|---|---|
| random forest | 16.1% | 0.985 / 0.768 | 0.988 / 0.901 | 74.2% / 19.9% | 29.1% |
| booster | 4.1% | 0.961 / 0.580 | 0.956 / 0.631 | 53.8% / 2.6% | 55.1% |

For a fraud the booster would not have caught unseen (437 member and 201 non-member instances), the model flagging
it is close to proof that it was trained on it: AUC 0.96 even for the plain threshold (intervals [0.938, 0.979] and
[0.930, 0.974]; the TPR intervals are wide, [26%, 85%] for LiRA). For the other 96% the leak is small (LiRA 0.631,
2.6% at 1% FPR). Among frauds the risk is concentrated on atypical ones. Statistically convincing for the
contrast; the hard group is small, so its TPR is highly uncertain. (These hard-fraud figures were read from the
result file by the verifier, not recomputed.)

### Does the attacker need the exact recipe?

Offline LiRA with shadow models of another recipe, ten worlds (`worlds_mitig.json`, `shadow_mismatch`):

| Target | Shadow models | AUC | TPR at 1% FPR | TPR at 5% FPR |
|---|---|---|---|---|
| booster | none (loss threshold) | 0.593 [0.557, 0.632] | 1.8% [0.5%, 2.7%] | 6.0% [4.2%, 8.7%] |
| booster | same recipe | 0.636 [0.596, 0.686] | 5.3% [3.4%, 8.5%] | 14.8% [11.6%, 18.9%] |
| booster | booster, untuned hyperparameters | 0.572 [0.541, 0.610] | 2.3% [1.2%, 4.1%] | 9.7% [6.2%, 12.8%] |
| booster | booster, 400 trees, no early stopping | 0.560 [0.531, 0.588] | 3.6% [2.1%, 6.4%] | 9.6% [7.3%, 13.9%] |
| booster | random forest | 0.598 [0.562, 0.632] | 2.2% [0.8%, 4.4%] | 7.5% [5.1%, 10.5%] |
| booster | logistic regression | 0.582 [0.553, 0.606] | 2.4% [1.0%, 3.9%] | 9.0% [5.7%, 12.2%] |
| random forest | none (loss threshold) | 0.742 [0.714, 0.771] | 8.6% [3.4%, 12.4%] | 20.8% [16.4%, 25.6%] |
| random forest | same recipe | 0.896 [0.881, 0.910] | 23.7% [10.2%, 34.6%] | 52.3% [45.6%, 61.9%] |
| random forest | booster | 0.639 [0.615, 0.664] | 2.3% [1.4%, 4.1%] | 10.4% [7.4%, 14.4%] |
| random forest | logistic regression | 0.689 [0.669, 0.712] | 6.2% [4.1%, 13.5%] | 19.0% [15.6%, 23.1%] |

With the wrong recipe the attack loses most of its edge, and for the forest it is worse than no shadow models at
all. The strong numbers in this document are therefore for an attacker who knows the hyperparameters. The
repository publishes them (`models/tuned_params.json`, `reports/tuning.md`, the code), so this is not a defence
here.
Statistically convincing for the forest; directionally suggestive for the booster (ten worlds, overlapping
intervals at 1% FPR).

## 6. Overfitting: what the loss columns show and what they hide

Mean over the 40 attacker worlds (sd in brackets; `worlds_main.json`, `overfitting`):

| Model | PR-AUC on non-members | Loss, member frauds | Loss, non-member frauds | Loss, member legit | Loss, non-member legit | Loss, all members | Loss, all non-members | Trees |
|---|---|---|---|---|---|---|---|---|
| logistic regression | 0.312 (0.067) | 0.083 (0.009) | 0.119 (0.071) | 0.128 (0.008) | 0.129 (0.009) | 0.128 | 0.129 | - |
| random forest | 0.769 (0.041) | 0.117 (0.007) | 0.455 (0.087) | 0.0068 (0.0011) | 0.0070 (0.0012) | 0.0069 | 0.0075 | 150 |
| booster | 0.885 (0.027) | 0.015 (0.010) | 0.204 (0.104) | 0.0044 (0.0021) | 0.0049 (0.0019) | 0.0044 | 0.0052 | 165 (111 to 246) |

- The "train loss / test loss" columns of `reports/privacy.md` are the last two loss columns: nearly equal, because
  99.87% of rows are legitimate. On frauds the booster's loss is 13 times higher out of sample and the forest's
  3.9 times.
- The loss gap does not rank the leak. The booster has the larger gap and the smaller leak. The forest's member
  loss is not small (0.117); what gives its members away is that each fraud's score moves a lot when the forest is
  trained on it, relative to how little it varies between forests that were not, which is exactly what a
  per-example attack measures and a global loss gap does not. Across worlds the forest's member loss does not
  predict its LiRA AUC (Spearman -0.10, p = 0.56).
- For the booster the number of trees does: Spearman 0.80 between trees and per-world LiRA AUC (p < 1e-6), -0.59
  between member-fraud loss and LiRA AUC. Thirteen worlds that stopped at 111 to 143 trees average LiRA AUC 0.595
  and PR-AUC 0.870; thirteen that ran 172 to 246 trees average 0.721 and 0.899. A01 reported that early stopping
  on 27 hold-out frauds makes model quality depend on the seed (its verification narrowed that to one of three
  splits); where it lands also decides how much the model leaks. Only tree count links the two: trees correlate
  0.80 with LiRA AUC and 0.43 with PR-AUC (p = 0.006), but PR-AUC and LiRA AUC themselves correlate at only 0.21
  (p = 0.19) across the 40 worlds. An earlier version said "the better draws are the leakier ones"; that is not
  shown. What is shown is that longer-trained draws leak more. Statistically convincing as an association across
  40 worlds (it is not an intervention; section 9 has the intervention, on ten worlds). The independent verifier
  reproduced the tree counts of six worlds exactly; they rank-correlate 0.94 with its own per-world LiRA AUC.

**The early-stopping hold-out** (`worlds_main.json`, `early_stopping_holdout`; fraud rows):

| Members counted | n instances | Loss threshold AUC | Offline LiRA AUC | LiRA TPR at 1% FPR |
|---|---|---|---|---|
| Rows the trees were fitted to | 9,840 | 0.591 [0.577, 0.607] | 0.661 [0.641, 0.686] | 5.8% [4.9%, 7.3%] |
| Rows held out for early stopping | 1,080 | 0.510 [0.489, 0.534] | 0.494 [0.469, 0.516] | 0.9% [0.3%, 1.9%] |

Held-out rows influence the model only through one integer, the stopping round, and no attack here can tell them
from unseen rows (online LiRA, section 10: 0.508 for held-out against 0.704 for fitted). So every booster number
that counts "the training split" as members, including the published one, is diluted by a tenth of rows that are
not members; the fitted-row figures are the honest ones for the booster (0.661, not 0.644). Statistically
convincing.

## 7. Training-set size

Ten worlds (1001 to 1010); the same three recipes fitted to a stratified 10% or 50% of the training split; members
are the rows used (`worlds_size.json`; `run_worlds.py train --suite size --seeds 1001-1010`, 2.4 minutes).

| Model | Share | Fit rows (frauds) | PR-AUC | Loss, member / non-member frauds | Loss threshold AUC | Offline LiRA AUC | LiRA TPR at 1% FPR |
|---|---|---|---|---|---|---|---|
| logistic regression | 10% | 21,000 (27) | 0.256 | 0.053 / 0.567 | 0.523 [0.481, 0.558] | 0.575 [0.533, 0.616] | 1.1% [0.0%, 3.2%] |
| logistic regression | 50% | 105,000 (136) | 0.289 | 0.080 / 0.131 | 0.501 [0.477, 0.530] | 0.515 [0.492, 0.544] | 0.8% [0.1%, 2.2%] |
| logistic regression | 100% | 210,000 (273) | 0.289 | 0.084 / 0.106 | 0.499 [0.465, 0.532] | 0.506 [0.484, 0.529] | 1.1% [0.2%, 2.0%] |
| random forest | 10% | 21,000 | 0.587 | 0.284 / 1.549 | 0.933 [0.916, 0.948] | 0.950 [0.931, 0.964] | 23.3% [10.3%, 42.7%] |
| random forest | 50% | 105,000 | 0.741 | 0.153 / 0.646 | 0.775 [0.754, 0.794] | 0.911 [0.895, 0.926] | 20.7% [12.9%, 31.2%] |
| random forest | 100% | 210,000 | 0.781 | 0.115 / 0.437 | 0.742 [0.715, 0.767] | 0.896 [0.880, 0.911] | 23.7% [10.0%, 34.8%] |
| booster | 10% | 21,000 | 0.573 | 0.166 / 1.159 | 0.740 [0.695, 0.778] | 0.751 [0.713, 0.789] | 5.6% [1.9%, 12.0%] |
| booster | 50% | 105,000 | 0.768 | 0.059 / 0.365 | 0.628 [0.596, 0.658] | 0.635 [0.585, 0.701] | 5.2% [3.6%, 8.6%] |
| booster | 100% | 210,000 | 0.885 | 0.017 / 0.201 | 0.593 [0.557, 0.630] | 0.636 [0.593, 0.688] | 5.3% [3.8%, 8.2%] |

Paired differences to the full-size model on the same worlds (differences of pooled statistics, bootstrap over
worlds): at 10% the loss-threshold AUC
rises by +0.190 [+0.162, +0.225] for the forest and +0.147 [+0.097, +0.203] for the booster, LiRA AUC by +0.053
[+0.026, +0.080] and +0.115 [+0.061, +0.167], and PR-AUC falls by 0.195 and 0.312 in all ten worlds. At 50% the
changes in leak are small or inconclusive (forest loss threshold +0.033 [+0.004, +0.061]; booster LiRA -0.001
[-0.074, +0.094]).

At 10% the forest is also the only model in this study whose sampled legitimate rows show a possible signal: LiRA AUC
0.520 [0.500, 0.537] (0.500 and 0.505 at 50% and 100%). Highly uncertain.

Reading: with a tenth of the data (27 training frauds) every model overfits its frauds badly and even the weak
attack sees it; between half and all of the data no change in the leak is detectable. In the range this project
operates in, more data was not shown to be a privacy mitigation. The true-positive rate at 1% FPR shows no
detectable change with size either (booster 5.6% [1.9%, 12.0%], 5.2% [3.6%, 8.6%], 5.3% [3.8%, 8.2%]; forest
23.3%, 20.7%, 23.7% with wider intervals), but those intervals could hide a change of several points, so "does not
move at all", as an earlier version put it, is more than the data show. One reading that would fit section 5 is
that this rate is carried by hard frauds that are memorised at any size; the size suite has no breakdown by
difficulty, so that mechanism is untested. Statistically convincing at 10%; directionally suggestive for "flat
between 50% and 100%".

## 8. Other models: hardened, ensemble members, no class weights, the API path

Ten worlds unless stated (`worlds_hard.json`, `worlds_weights.json`, `worlds_api.json`). Baselines are the main
suite's models on the same worlds. Fraud rows.

| Model | Trees | PR-AUC | Loss, member / non-member frauds | Loss threshold AUC | Offline LiRA AUC | LiRA TPR at 1% FPR | LiRA TPR at 5% FPR |
|---|---|---|---|---|---|---|---|
| booster, served recipe | 167 | 0.885 | 0.017 / 0.201 | 0.593 [0.557, 0.630] | 0.636 [0.593, 0.688] | 5.3% [3.8%, 8.2%] | 14.8% [11.6%, 19.0%] |
| booster after `adversarial.harden` | 512 (366 to 857) | 0.823 | 0.003 / 0.175 | 0.688 [0.649, 0.727] | 0.815 [0.776, 0.851] | 19.5% [10.8%, 26.6%] | 38.9% [32.0%, 45.0%] |
| one bootstrap-ensemble member | 225 (98 to 537) | 0.871 | 0.015 / 0.383 | 0.641 [0.608, 0.671] | 0.669 [0.614, 0.725] | 4.3% [2.3%, 10.2%] | 16.4% [9.9%, 25.9%] |
| booster without class weights | 300 | 0.877 | 0.133 / 1.180 | 0.603 [0.571, 0.640] | 0.662 [0.634, 0.689] | 2.3% [1.1%, 8.1%] | 12.7% [7.9%, 19.3%] |
| random forest, as shipped | - | 0.781 | 0.115 / 0.437 | 0.742 [0.715, 0.767] | 0.896 [0.880, 0.911] | 23.7% [10.0%, 34.8%] | 52.3% [45.8%, 61.4%] |
| random forest without class weights | - | 0.822 | 0.733 / 1.230 | 0.657 [0.630, 0.684] | 0.868 [0.852, 0.884] | 17.7% [10.0%, 26.7%] | 45.8% [33.4%, 53.1%] |

**Hardened model (finding P-08).** Against the served recipe on the same worlds, as differences of pooled
statistics: loss-threshold AUC +0.095 [+0.052, +0.135], LiRA AUC +0.180 [+0.115, +0.249] (pooled 0.815 against
0.636), LiRA TPR at 1% FPR +14.2 points [+5.1, +21.9], at 5% FPR +24.0 points [+15.1, +32.9]. As a mean of
per-world differences the LiRA AUC gain is +0.158 [+0.094, +0.222] (per-world means 0.815 against 0.657), higher
in 9 of 10 worlds, from -0.026 to +0.301 (`post_verification.json`). PR-AUC -0.062 [-0.083, -0.037] (mean
per-world difference). Sampled legitimate rows stay at 0.499. Members
are the original training rows (the attacked copies are not counted). So the hardened model, which the release
gate already holds back for its PR-AUC, is also the leakiest booster in the repository, and `reports/robustness.md`
does not say so.

Why: `adversarial.harden` appends the output of its five attacks on every training fraud (about 2,000 rows, seven
per fraud, because `split_transaction` returns several pieces) and refits with early stopping on a random tenth of
the augmented rows, so copies of fitted frauds sit in the hold-out; the model trains three times as long. The
copies in the hold-out are not why it trains longer: A01-02 found that a hold-out of whole fraud groups, which
holds no copies of fitted frauds, trains as long or longer (1,000 / 772 / 790 rounds against 1,000 / 572 / 669;
the shipped training split, three seeds) and is no better, and that the clean PR-AUC cost of hardening is real on
fresh draws from the generator (means 0.855 against 0.897; `docs/deep_methodology_audit.md`, section 6.7). Is the
extra leak just the extra trees? `extra_checks.py` compares, per world, with the served recipe run for 400 trees
without early stopping: per-world mean LiRA AUC 0.657 (served, 167 trees), 0.761 (400 trees), 0.815 (hardened,
512 trees); hardened minus 400 trees +0.054 [+0.013, +0.095], higher in 7 of 10 worlds. About two thirds of the
per-world gap ((0.761 - 0.657) / (0.815 - 0.657) = 66%; these are per-world means, not the pooled AUCs behind the
+0.180) is reproduced by training longer alone; the rest could be the still longer training or the copies, and
this experiment does not separate them. Independent verification reran `adversarial.harden` on worlds 1001 to
1004 (510, 857, 386 and 530 trees; 2,014 to 2,051 appended rows, about 7.4 per fraud): loss-threshold AUC higher
than the served recipe in 4 of 4 worlds (mean +0.123), LiRA AUC with three hardened shadows higher in 3 of 4 (mean
+0.148), PR-AUC lower in 4 of 4 (mean -0.088). The 400-tree comparison and the two-thirds split were not rerun.
Statistically convincing that hardening as implemented raises the leak; directionally suggestive on the
mechanism.

**Ensemble member.** Members are the rows drawn at least once into the bootstrap sample (132,702 of 210,000 on
average); out-of-bag training frauds are non-members together with validation and test. Against the served recipe:
loss-threshold AUC +0.048 [+0.008, +0.084], LiRA AUC +0.033 [-0.039, +0.115], PR-AUC -0.013 [-0.040, +0.009].
A bootstrap member is not measurably leakier under the strong attack. Highly uncertain. The defect in its early
stopping (finding P-09) is a correctness issue first: 59% of the rows the stopping rule is scored on were also
fitted, which is why members train longer (225 against 167 trees on average, up to 537). (Fixed after this audit in
`84e6050`, 26 December 2026: members early-stop on their out-of-bag rows. The ensemble-member figures in this
section are for the recipe as audited; they were not rerun with the fix.)

**Without class weights.** For the forest, dropping `class_weight="balanced_subsample"` raises PR-AUC by +0.040
[+0.023, +0.058] in all ten worlds and lowers the leak (LiRA AUC -0.028 [-0.046, -0.009], loss threshold -0.085).
That is a utility finding as much as a privacy one and belongs to the methodology owner; the forest is not served.
For the booster, no measurable change in leak (LiRA +0.027 [-0.024, +0.086]) or PR-AUC (-0.007 [-0.019, +0.009]).
Class weighting is a plausible reason the average fraud is exposed and the average legitimate row is not, but
removing it does not remove the leak, so it is not the whole explanation.

**The API path** (20 worlds; `worlds_api.json`). `/predict` scores a lone transaction with no account history
(AUD-25), so an attacker who can only call the API sees the score of a modified row. Scoring every target row
that way: loss-threshold AUC 0.571 [0.549, 0.592] against 0.589 with history, LiRA 0.617 [0.590, 0.642] against
0.644; paired LiRA difference -0.027 [-0.050, -0.009]. The serving skew removes a small part of the leak and
leaves most of it. On the shipped model 56% of training frauds have some history, and removing it shifts the
logit by 0.90 on average (`shipped_audit.json`, `api_path`). Directionally suggestive.

## 9. Mitigations, with their price

Ten worlds (1001 to 1010); `worlds_mitig.json`; `run_worlds.py train --suite mitig` in three chunks (34 minutes).
Differences are variant minus baseline on the same worlds, bootstrap over worlds; for the attack columns they are
differences of pooled statistics, for PR-AUC means of per-world differences. Fraud rows. No variant changes the AUC
on the sampled legitimate rows (0.494 to 0.505 everywhere). The verifier did not rerun this suite (34 minutes).

### Regularisation and early stopping

| Variant | Trees | PR-AUC | Delta PR-AUC | Offline LiRA AUC | Delta LiRA AUC | LiRA TPR at 1% FPR | Delta loss-threshold AUC |
|---|---|---|---|---|---|---|---|
| forest, as shipped (leaf 5, depth 14) | - | 0.781 | | 0.896 | | 23.7% | |
| forest, `min_samples_leaf` 1 | - | 0.734 | -0.048 [-0.058, -0.037] | 0.902 | +0.005 [-0.011, +0.026] | 21.1% | +0.012 [-0.013, +0.039] |
| forest, `min_samples_leaf` 20 | - | 0.772 | -0.009 [-0.015, -0.003] | 0.865 | -0.031 [-0.049, -0.012] | 12.3% | -0.045 [-0.071, -0.020] |
| forest, `min_samples_leaf` 100 | - | 0.778 | -0.003 [-0.015, +0.010] | 0.787 | -0.109 [-0.131, -0.087] | 7.4% | -0.120 [-0.149, -0.094] |
| forest, `max_depth` 6 | - | 0.706 | -0.075 [-0.087, -0.062] | 0.707 | -0.190 [-0.216, -0.166] | 7.4% | -0.173 [-0.204, -0.138] |
| forest, `max_depth` 10 | - | 0.715 | -0.066 [-0.074, -0.059] | 0.832 | -0.064 [-0.084, -0.043] | 12.1% | -0.070 [-0.101, -0.042] |
| forest, `max_depth` None | - | 0.843 | +0.061 [+0.053, +0.071] | 0.925 | +0.028 [+0.011, +0.048] | 28.6% | +0.034 [+0.009, +0.056] |
| forest, `max_samples` 0.1 | - | 0.696 | -0.085 [-0.099, -0.069] | 0.714 | -0.182 [-0.207, -0.153] | 6.2% | -0.187 [-0.216, -0.152] |
| booster, as served | 167 | 0.885 | | 0.636 | | 5.3% | |
| booster, `l2_regularization` 10 | 183 | 0.878 | -0.006 [-0.019, +0.006] | 0.611 | -0.025 [-0.068, +0.017] | 2.9% | -0.025 [-0.055, +0.004] |
| booster, `l2_regularization` 100 | 288 | 0.863 | -0.022 [-0.041, -0.008] | 0.615 | -0.021 [-0.054, +0.017] | 3.8% | -0.038 [-0.069, -0.003] |
| booster, `min_samples_leaf` 200 | 179 | 0.886 | +0.002 [-0.010, +0.013] | 0.645 | +0.010 [-0.024, +0.047] | 5.2% | -0.004 [-0.034, +0.022] |
| booster, `max_leaf_nodes` 4 | 418 | 0.864 | -0.020 [-0.036, -0.005] | 0.583 | -0.052 [-0.089, -0.013] | 2.4% | -0.058 [-0.091, -0.030] |
| booster, patience 5 (stops earlier) | 105 | 0.741 | -0.143 [-0.231, -0.063] | 0.576 | -0.060 [-0.094, -0.024] | 2.7% | -0.026 [-0.055, +0.003] |
| booster, 30 trees, no early stopping | 30 | 0.506 | -0.378 [-0.406, -0.351] | 0.534 | -0.102 [-0.150, -0.055] | 1.5% | -0.078 [-0.118, -0.033] |
| booster, 400 trees, no early stopping | 400 | 0.911 | +0.026 [+0.015, +0.038] | 0.757 | +0.121 [+0.072, +0.174] | 7.9% | +0.062 [+0.024, +0.095] |
| booster, untuned (63 leaves, rate 0.1) | 77 | 0.856 | -0.029 [-0.044, -0.012] | 0.707 | +0.071 [+0.021, +0.129] | 7.0% | +0.105 [+0.065, +0.139] |
| logistic regression, C 0.001 | - | 0.156 | -0.133 [-0.162, -0.108] | 0.511 | +0.004 [-0.024, +0.034] | 0.7% | +0.001 [-0.026, +0.033] |

- **Forest leaf size.** The existing report's claim, that larger leaves cut the leak without costing PR-AUC,
  survives ten worlds: leaf 100 changes PR-AUC by -0.003 [-0.015, +0.010] and LiRA AUC by -0.109. It does not
  "remove most of the leak": LiRA stays at 0.787 and 7.4% of training frauds are identified at 1% FPR. Depth limits
  and row subsampling buy more privacy but cost 0.07 to 0.09 PR-AUC. Statistically convincing.
- **Forest depth.** The shipped depth cap of 14 costs 0.061 PR-AUC against an uncapped forest in all ten worlds,
  and the uncapped forest leaks only slightly more (+0.028). Reported to the methodology owner.
- **Booster.** The served configuration is already near the favourable corner: the tuned hyperparameters leak
  less than the untuned ones (-0.071 LiRA) at higher PR-AUC. Stronger L2 has no significant effect on the leak.
  Trees of four leaves lower it by 0.052 at -0.020 PR-AUC. Stopping earlier lowers it but wrecks PR-AUC and makes
  it erratic (sd 0.138 across worlds).
- **Early stopping is the booster's main privacy control, and it works against utility.** Training to 400 trees
  without it raises PR-AUC by +0.026 in all ten worlds and LiRA AUC by +0.121. Any future change that "fixes" the
  noisy early stopping A01 reported by training longer will buy accuracy with leakage. Statistically convincing.

### Output coarsening

Main suite, 40 worlds; the target and every shadow model expose the same coarsened output (`worlds_main.json`,
`coarsening`; like-for-like calibration rows from `extra_checks.json`). Fraud rows.

| Model | Output exposed | Distinct values | Loss threshold AUC | Offline LiRA AUC | LiRA TPR at 1% FPR | PR-AUC change |
|---|---|---|---|---|---|---|
| forest | full precision | 15,588 | 0.741 | 0.913 [0.906, 0.920] | 27.5% [17.3%, 33.6%] | |
| forest | 3 decimals | 840 | 0.741 | 0.911 [0.903, 0.919] | 25.3% [20.5%, 29.5%] | -0.0004 |
| forest | 2 decimals | 101 | 0.741 | 0.911 [0.902, 0.919] | 25.6% [20.3%, 29.9%] | -0.0045 |
| forest | 1 decimal | 11 | 0.731 | 0.885 [0.877, 0.893] | 23.8% [18.2%, 29.6%] | -0.043 |
| forest | decision only (0.5) | 2 | 0.584 | 0.638 [0.627, 0.649] | 11.8% [9.5%, 13.2%] | not a score |
| booster | full precision | 11,913 | 0.583 | 0.644 [0.625, 0.666] | 5.3% [4.4%, 6.6%] | |
| booster | 3 decimals | 455 | 0.583 | 0.610 [0.595, 0.625] | 4.2% [3.6%, 5.2%] | -0.016 (sd 0.010) |
| booster | 2 decimals | 98 | 0.583 | 0.612 [0.600, 0.626] | 4.7% [3.8%, 5.6%] | -0.089 (sd 0.025) |
| booster | 1 decimal | 11 | 0.556 | 0.582 [0.570, 0.595] | 4.5% [3.8%, 5.5%] | -0.216 (sd 0.042) |
| booster | decision only (0.5) | 2 | 0.527 | 0.549 [0.539, 0.560] | 3.8% [2.9%, 4.5%] | not a score |
| booster, train vs test rows only | raw score, full precision | 10,225 | 0.585 | 0.643 [0.622, 0.670] | 5.3% [4.1%, 7.2%] | |
| booster, train vs test rows only | raw probability | 10,225 | 0.585 | 0.617 [0.598, 0.638] | 4.4% [3.2%, 5.7%] | |
| booster, train vs test rows only | isotonic-calibrated probability | 789 | 0.570 | 0.663 [0.644, 0.685] | 7.3% [5.0%, 10.3%] | -0.039 (sd 0.021) |
| booster, train vs test rows only | calibrated decision only (1/11) | 2 | 0.537 | 0.562 [0.544, 0.579] | 4.1% [3.4%, 5.3%] | not a score |

- **Rounding does not protect.** For the forest, two decimals leave the attack where it was. For the booster,
  rounding removes about a quarter of the AUC above 0.5 and little of the low-FPR tail, and it destroys ranking
  quality (PR-AUC -0.089 at two decimals), presumably because the booster's probabilities crowd near 0 and 1 and
  rounding ties them. Rounding the logit instead of the probability was not tested.
- **Decision only is the one coarsening that changes the AUC, and the tail survives it.** A member fraud that the
  target catches and nearly every shadow model misses is identified from the label alone: 3.8% of the booster's
  training frauds and 11.8% of the forest's at 1% FPR. The attacker still needs shadow models and the label.
- **Calibration is not a privacy control.** On the same rows the isotonic-calibrated probability leaks no less
  than the raw score (0.663 against 0.643; the intervals overlap, and the two were not compared pairwise, so "no
  reduction" is the supported statement, not "increase"). The calibrator is a step function fitted on 59
  validation frauds; its PR-AUC cost on test (-0.039) is the calibration owner's finding.
- The API returns `fraud_probability` at full precision (16 decimals), `calibrated_probability`, `ensemble_std`
  and the decision on every call, and the request log stores the full-precision score. Nothing is coarsened today.

No differential-privacy mechanism exists in the repository and none of the above gives a guarantee: each row is
an empirical reduction against the attacks tested here.

## 10. Online LiRA: the attacker holds the candidate pool

A worst-case audit, not a realistic attacker. One 300,000-row draw is the pool; 32 models of each kind are trained
on random halves (150,000 rows; every row is in 16 training sets); each model in turn is the target and the other 31
are shadows, split per row into those that trained on it and those that did not. Two pools (2001, 2002), 64 target
models, 12,480 member and 12,480 non-member fraud instances. Commands: `lira_online.py --pool 2001`, `--pool 2002`,
`--combine 2001 2002` (`lira_online.json`; the phi matrices are committed as `lira_online_<pool>.npz`). AUC
intervals: bootstrap over target models and, separately, over rows (all instances of a row together); the wider of
the two is quoted. TPR intervals are the bootstrap over rows.

| Model | Attack | AUC | TPR at 0.1% FPR | TPR at 1% FPR | AUC per pool |
|---|---|---|---|---|---|
| logistic regression | loss threshold | 0.505 [0.493, 0.515] | 0.0% [0.0%, 0.2%] | 1.0% [0.9%, 1.1%] | 0.504, 0.505 |
| logistic regression | online LiRA | 0.527 [0.515, 0.539] | 0.0% [0.0%, 0.1%] | 1.2% [0.8%, 1.8%] | 0.522, 0.532 |
| random forest | loss threshold | 0.758 [0.749, 0.766] | 0.8% [0.5%, 1.3%] | 6.3% [5.5%, 7.3%] | 0.746, 0.771 |
| random forest | offline LiRA | 0.944 [0.939, 0.949] | 14.0% [1.5%, 21.4%] | 46.7% [43.5%, 50.9%] | 0.939, 0.950 |
| random forest | online LiRA | 0.964 [0.960, 0.968] | 17.9% [1.9%, 25.9%] | 53.1% [49.8%, 57.6%] | 0.961, 0.967 |
| booster | loss threshold | 0.619 [0.607, 0.631] | 0.1% [0.0%, 0.2%] | 1.1% [0.9%, 1.4%] | 0.611, 0.626 |
| booster | offline LiRA | 0.655 [0.633, 0.675] | 1.9% [1.0%, 3.0%] | 6.5% [5.1%, 7.9%] | 0.637, 0.674 |
| booster | online LiRA | 0.685 [0.669, 0.700] | 1.8% [0.8%, 3.1%] | 9.1% [7.5%, 10.9%] | 0.671, 0.698 |
| booster | online LiRA, pooled sd | 0.694 [0.678, 0.709] | 4.2% [3.0%, 6.2%] | 11.7% [9.9%, 13.3%] | 0.684, 0.705 |

Legitimate rows, randomly sampled (96,000 + 96,000 instances): every attack on every model between 0.495 and 0.501. Booster rows held
out for early stopping: 0.508 against 0.704 for fitted rows (1,254 held instances).

- Within the same pools, shadow models that did train on the row add 0.02 to 0.03 AUC over offline LiRA (0.964
  against 0.944; 0.685 against 0.655) and a few points of TPR at 1% FPR (53.1% against 46.7%; 9.1% against 6.5%).
  The offline attack of section 5 is therefore not far below the ceiling of this family of attacks; it is not a
  ceiling for attacks in general.
- Even here, the average sampled legitimate row is not exposed. Atypical legitimate rows were not examined
  separately (section 5).
- These models train on 150,000 rows, not 210,000, and within one pool the shadow models share half their rows
  with the target; the numbers are not directly comparable with section 5 beyond the ordering.
- For online LiRA the two pools agree to within 0.006 (forest) and 0.027 (booster) AUC, and the intervals over 32
  models per pool are already tight, so I did not spend compute on further pools. Two pools give no usable estimate of between-pool
  variance: an interval that included it would be wider than the ones shown. Statistically convincing for the AUCs
  given that caveat; the 0.1% column is highly uncertain (the forest's interval runs from 1.9% to 25.9%).

## 11. The request log

`api.py` is not mine to edit; this is a review (`$PY scripts/sprint/a08-privacy/api_log_review.py`, 300 rows of the
shipped test split scored through the app in process: 58 frauds and 242 legitimate rows, 50 as single `/predict`
calls and 250 as one batch; `api_log_review.json`). AUD-21 called the log pseudonymous and the security audit
(SEC-05, SEC-08) reported that it is world-readable, never rotated and that caller-chosen request ids are echoed.
New here is how identifying the content is, and one channel for identifiers.

| Question | Finding | Evidence |
|---|---|---|
| Is logging opt-in? | No. On unless `FRAUD_LOG_REQUESTS=0` | `api.py:262` |
| What is kept per scored row | UTC time to the second, request id, row index, all 28 engineered features (exact `amount`, `oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`, `newbalanceDest`, `step`, type flags, history counts), the full-precision score, the decision, `ensemble_std`. 882 bytes per row | `api.py:261-272`; `top_level_keys`, `feature_keys` |
| Account identifiers | Not in the feature payload (0 of 300 rows): `nameOrig` and `nameDest` are dropped by `features.engineer`. The docstring's "never logged" holds for the payload | `account_ids_in_feature_payload` |
| Can a row be joined to the ledger | Yes. `amount` alone matches exactly one of the 300,000 ledger rows for 50.3% of logged rows; (`step`, `amount`) for 97.7%; adding `oldbalanceOrg` 98.0%. Joining on (`step`, `amount`) returns the correct origin and destination account for 97.7% of logged rows (all 58 fraud rows, 97.1% of the 242 legitimate rows) | `linkage`, `accounts_recovered_from_log_via_step_and_amount`, `linkage_step_amount_by_class` |
| How does that depend on the ledger | Share of ledger rows unique on (`step`, `amount`): 99.6% in a random 30,000 rows of the ledger (40 per step), 99.2% in 75,000, 99.0% in 150,000, 98.8% in all 300,000 (404 per step), 98.2% in a fresh 1,200,000-row draw (1,615 per step) | `ledger`, `step_amount_uniqueness_by_ledger_size` |
| Request id | Whatever well-formed `X-Request-ID` the caller sends is written on each row. A client that uses the account id as its correlation id put it on 50 of 50 rows | `api.py:222-225`; `rows_whose_request_id_is_an_account_id`; strict xfail test |
| File permissions | Created with the process umask, 0644 here: readable by every local user (already SEC-05) | `file_mode`; strict xfail test |
| Retention | Appended forever; no rotation, expiry or deletion path (already SEC-05) | `api.py` `_log`, `_tail_lines` |
| Does it help a membership attack | It stores, for every scored row, the full-precision score next to the exact features: what the attacks of sections 5 and 10 otherwise have to obtain by querying, for whoever can read the file. It reveals membership only for rows that were both trained on and scored through the API | `api.py:270-272` |
| Would coarser logging help | Ledger rows unique on (`step`, `amount`): 98.8%. On (day, type, amount to two significant digits): 3.0% unique, 14.8% in groups under five, median group 15. On (day, type, amount to one significant digit): 0.3% unique, median group 141 | `ledger_uniqueness_under_coarsening` |

So "pseudonymous" is accurate and understates it: for anyone who also holds the transaction ledger (the bank
itself, a processor, an insider) the log is identified data, and it is world-readable by default.

What the 97.7% is a rate of (corrected after verification). An earlier version said the generator's amounts are
continuous draws and that cent amounts would repeat more often. That was wrong: the generator already rounds
amounts to cents (`synth.py:121`), which is why the amount alone identifies only half of the logged rows. The
caveats that do apply:

- **Ledger size.** The rate is for a ledger of 300,000 rows over 743 hourly steps, about 404 rows per step. A row
  is unique on (step, amount) when no other row of the same hour has the same amount, so uniqueness falls as the
  ledger grows. In this generator it falls slowly: 99.6% at 30,000 rows, 98.8% at 300,000, 98.2% at 1,200,000. A
  real ledger can hold many more rows per hour than that; nothing larger was measured.
- **The sample.** The 300 scored rows are 58 frauds and 242 legitimate rows (19% fraud; traffic is 0.13%), not
  traffic-shaped. All 58 fraud rows link; 97.1% of the legitimate rows do. Over the whole ledger 98.8% of rows are
  unique on (step, amount), so the sample rate is close to the ledger-wide one.
- **Amount distribution.** The generator draws amounts from a lognormal. Real amounts tend to cluster on round
  values, which these do not; if so the rate would be lower on real data, by an amount this study cannot measure.

The monitor (`/monitor`) reads the log's feature columns, so coarsening them has a cost for drift detection that
was not measured here.

Proposals for the API owner (not implemented): make logging opt-in or log a coarsened view (day, type, amount to
two significant digits, the decision, the score to two decimals) and keep exact features only where monitoring
needs them, with a retention period; create the file with mode 0600; log a server-generated id, and the caller's
id only as a keyed hash so that a dispute can still be looked up.

## 12. Findings

Severity is for the repository as a research artefact on synthetic data; on real customer data P-01, P-06 and P-12
would be one level higher. "New" means not in `docs/audit_findings.json`. Every strong-attack figure is for an
attacker who samples from the true generator and knows the training recipe. The status column carries the outcome
of the independent verification where it changed a finding; section 15 has the verdict for every finding.

| ID | Severity | Finding | Evidence | Reproduction | Status |
|---|---|---|---|---|---|
| P-01 | HIGH | The published attack is the weakest available and the reports' "lower bound" is very loose: offline LiRA reaches AUC 0.913 (forest) and 0.644 (booster), TPR at 1% FPR 27.5% and 5.3%, against 5.9% and 1.2% for the loss threshold. Scope: an attacker with the true generator and the true recipe, synthetic data; with another recipe most of the gain disappears (section 5) | Section 5; `worlds_main.json`. Independent verification, five shadows on six worlds: forest 0.884 and 18.6%, booster 0.627 and 3.7% | `run_worlds.py` + `analyze_worlds.py --suite main`; `verify_headlines.py` (multi-world part needs the uncommitted score matrices) | open (documented; `reports/privacy.md` now points here). New. Confirmed by verification |
| P-02 | MEDIUM | `privacy.attack` drew 58 of the 273 training frauds; the published AUC has sd 0.024 to 0.031 over that draw (booster 0.46 to 0.63) | `privacy.py` (`_balanced`, as found); `shipped_audit.json` `subsample` | `shipped_audit.py`; `test_attack_uses_every_member_instead_of_a_random_subsample` | fixed. New |
| P-03 | MEDIUM | "Advantage" = max(TPR - FPR) on the evaluated rows is 0.107 on average and 0.224 at the 95th percentile with no leak; the booster's 0.155 and logistic regression's 0.121 are chance | `shipped_audit.json` `advantage_null` | `test_no_leak_gets_an_interval_around_one_half_and_an_advantage_at_chance_level` | fixed (chance level reported beside it). New |
| P-04 | LOW | The report said "`logistic_regression` leaks least" from 0.482 against 0.538, both intervals including 0.5 | `privacy.py` `write_report` (as found) | `test_report_does_not_rank_models_whose_intervals_include_one_half` | fixed; AUD-21 asked for intervals (confirmed prior) |
| P-05 | LOW | A tenth of the booster's "members" (27 of 273 frauds) are its early-stopping hold-out, in no tree, and show no leak (LiRA 0.494 [0.469, 0.516]); member-based numbers for the booster are diluted | Section 6; `mi_lib.es_holdout_mask` | `test_early_stopping_holdout_is_reconstructed_exactly` | open (documented). New |
| P-06 | MEDIUM | The served booster leaks membership of its training frauds under the repository's own attack: 0.583 [0.567, 0.598] over 40 worlds; AUD-21's "real for the forest only" was a power statement | Sections 4, 5 | as P-01 | open. New (refines AUD-21) |
| P-07 | MEDIUM | Among frauds the leak is concentrated in atypical ones: hard frauds are 4.1% of the booster's frauds and 55% of LiRA's detections at 1% FPR. A randomly sampled legitimate row shows nothing under any attack. The earlier wording "confined to frauds ... legitimate rows show nothing under any attack" is withdrawn: atypical legitimate rows were not covered (71 instances in the sample, LiRA 0.499 [0.312, 0.675]) | Section 5; `by_difficulty`; `post_verification.json`. Independent verification, all legitimate rows of six worlds: hard legitimate rows LiRA 0.561 [0.518, 0.607] (booster, 6 of 6 worlds), 0.555 [0.497, 0.596] (forest) | as P-01; `post_verification.py --cache <score matrices>` | open. New. Partially confirmed: the fraud half stands (figures read from the file, not recomputed), the "only frauds" half does not |
| P-08 | MEDIUM | Adversarial training raises the leak: LiRA AUC +0.180 [+0.115, +0.249] as a difference of pooled AUCs, +0.158 [+0.094, +0.222] as a mean of per-world differences (9 of 10 worlds), TPR at 1% FPR 19.5% against 5.3%; not mentioned in `reports/robustness.md` | Section 8; `worlds_hard.json`, `extra_checks.json`, `post_verification.json`; `adversarial.py:141-156`. Independent verification on four worlds: LiRA higher in 3 of 4, loss threshold in 4 of 4 | `run_worlds.py train --suite hard`; `analyze_worlds.py --suite hard`; `extra_checks.py`; `post_verification.py` | open. New. Direction confirmed by verification on a small sample |
| P-09 | LOW | `uncertainty.train_ensemble` early-stops each member on a hold-out drawn from its bootstrap resample; 59% of it are rows also fitted | `uncertainty.py:36-40`; `shipped_audit.json` `ensemble_members` | `test_ensemble_members_early_stop_on_rows_they_were_not_fitted_to` (strict xfail until the fix) | fixed after this audit, in the merge of `sprint/orch-oob-fix` (`84e6050`, 26 December 2026): each member early-stops on its out-of-bag rows. New |
| P-10 | MEDIUM | The booster's leak tracks where early stopping lands (Spearman 0.80 with tree count over 40 worlds); on ten worlds, training to 400 trees buys PR-AUC (+0.026) with leak (+0.121 LiRA AUC). Not shown: that more accurate draws leak more (PR-AUC against LiRA AUC: Spearman 0.21, p = 0.19) | Sections 6, 9; `worlds_main.json` `per_world`; `post_verification.json` | `analyze_worlds.py --suite main`, `--suite mitig` | open. New. Partially confirmed: association reproduced on six worlds; the 400-tree intervention was not rerun |
| P-11 | LOW | Rounding scores, calibration and decision-only output are weak mitigations; rounding costs the booster 0.02 to 0.09 PR-AUC | Section 9 | `analyze_worlds.py --suite main`; `extra_checks.py` | open (documented). New |
| P-12 | MEDIUM | The request log is linkable: 97.7% of 300 logged rows (58 frauds, 242 legitimate) match one row of the 300,000-row ledger on (step, amount) and return both account ids; ledger-wide 98.8% of rows are unique on that pair, 98.2% in a 1,200,000-row draw; it stores the full-precision score with the features; on by default | Section 11 | `api_log_review.py`; `test_request_log_is_on_by_default_and_keeps_exact_money_values_and_the_raw_score` | open (not my file). Quantifies AUD-21 and SEC-05. Confirmed by verification (rerun identical); the caveat text was wrong and is corrected |
| P-13 | LOW | A caller-supplied request id is logged verbatim; an account id used as correlation id lands on every row, contradicting "account identifiers are never logged" | `api.py:14`, `:222-225`, `:261-272` | strict xfail `test_an_account_id_sent_as_request_id_does_not_reach_the_log` | open (not my file). New (extends SEC-08) |
| P-14 | LOW | The log file is created 0644 | `api.py:264-268` | strict xfail `test_request_log_is_readable_by_its_owner_only` | open (not my file). Known (SEC-05); test added |
| P-15 | NOT AN ISSUE | `ensemble_std` as a membership signal: 0.469 [0.408, 0.532] | `shipped_audit.json` | `shipped_audit.py` | refuted |
| P-16 | LOW (was NOT AN ISSUE) | Legitimate customers' rows. A randomly sampled legitimate row: no attack exceeds AUC 0.505, including online LiRA (bound about 0.508). Atypical legitimate rows (about 0.1% of rows): not measured by this study; a small signal in independent verification (booster LiRA 0.561 [0.518, 0.607], TPR at 1% FPR 2.8%, six worlds, five shadows) | Sections 5, 10; `post_verification.json` | as P-01, `lira_online.py` | open. Verification judged "NOT AN ISSUE" too strong as a blanket statement; it holds for the average row only |
| P-17 | INFO | Forest: larger leaves cut the leak at no measurable PR-AUC cost (survives ten worlds) but LiRA stays at 0.787; the shipped depth cap costs 0.061 PR-AUC and the class weights 0.040, in all ten worlds | Sections 8, 9 | `analyze_worlds.py --suite mitig`, `--suite weights` | reported to the methodology owner. Not independently checked |
| P-18 | INFO | Training-set size: a large leak at 10% of the data; no detectable change between 50% and 100% | Section 7; `worlds_size.json` | `analyze_worlds.py --suite size` | documented. Not independently checked |
| P-19 | INFO | The strong attack needs the training recipe: with shadow models of another recipe most of the gain disappears (convincing for the forest, suggestive for the booster) | Section 5; `worlds_mitig.json` `shadow_mismatch` | `analyze_worlds.py --suite mitig` | documented. Not independently checked |
| P-20 | INFO | Online LiRA, the attacker holding the candidate pool, as a worst case: forest 0.964 and 53.1% at 1% FPR, booster 0.685 and 9.1% | Section 10; `lira_online.json` and the committed matrices | `lira_online.py`; `verify_headlines.py` | documented. Analysis confirmed by verification from the committed matrices; pool models not retrained |

P-18, P-19 and P-20 were findings in the specialist's structured report and had no row here; they are listed so
that the labels in section 15 can be traced.

A01-10 (the leaf-size recommendation is chosen with test labels) is still open in `privacy.py`. I did not fix it:
the strict expected-failure test that pins it lives in `tests/test_sprint_methodology.py`, which I may not edit, and
it would start passing and fail the suite. The fix is to have `leaf_sweep` record validation PR-AUC and pick on
it, together with removing that test's marker. (Orchestrator's note, 26 December: fixed that way in the merge of
`sprint/orch-leaf-fix` (`bea8d21`). `leaf_sweep` also records validation PR-AUC and the attack AUC with validation
frauds as the non-members (the forest is fitted on training rows alone), `recommend_leaf` chooses on those
figures only, and the marker is removed. The privacy step was rerun on `worktree-sprint` after the merge of batch 3
(`161913e`; the regenerated report is committed in `0f5aa0a`): `reports/privacy.md` now recommends leaf size 5,
"the setting with the lowest attack AUC against validation frauds (0.773) among those within 0.005 PR-AUC of the
best" (validation PR-AUC 0.7370), and says "The test split played no part in this choice; on it, leaf size 5
scores PR-AUC 0.7439 and attack AUC 0.748 against test frauds"; before, it recommended leaf size 20, chosen on
test. `models/privacy.json`, which git does not track, has the validation columns (`val_pr_auc`,
`val_attack_auc_fraud`) as the rerun wrote it. A01-10's other half, the weighting study's winner in
`experiments.py`, is still chosen on test and pinned by its strict expected-failure test.)

## 13. Claims invalidated, claims that survived

| Claim | Where | Verdict |
|---|---|---|
| "Membership inference AUC 0.751 for random forest, 0.538 for the served HGB" | README, `reports/privacy.md` | Reproduces to four decimals. 0.538 is one draw of 58 of 273 members (0.46 to 0.63 over draws); with all members 0.548 [0.455, 0.633] against test, 0.583 [0.519, 0.652] against validation+test; under a per-example attack the shipped models give 0.929 [0.900, 0.955] and 0.713 [0.658, 0.768], each one trained model with a row-bootstrap interval that leaves out training-run variation (the booster's per-world value ranges from 0.545 to 0.782). After the fix a regenerated report prints 0.751 [0.678, 0.820] and 0.548 [0.459, 0.644] (independent verification ran the fixed attack on the shipped models); the README, `reports/privacy.md`, `models/privacy.json`, the model card and the threat model showed 0.538 (0.54 in the threat model) until they were regenerated together on `worktree-sprint` (`1cfc926`, 26 December 2026); they now show 0.548 (0.55 in the threat model) |
| "The leak is real for the forest only" (AUD-21); "the served booster leaks far less" read as no leak | `docs/audit_findings.json` | Invalidated: the booster's leak is real (P-06). "Less than the forest" survives in all 40 worlds |
| "`logistic_regression` leaks least" | `reports/privacy.md` | Unsupported as published (intervals overlap 0.5 and each other); across 40 worlds it is true, and the sentence is no longer generated without intervals that support it |
| Advantage 0.155 for the booster as evidence of leakage | `reports/privacy.md`, `models/privacy.json` | Invalidated: below the 95th percentile of chance (0.224) |
| "These numbers are a lower bound on leakage" | `reports/privacy.md` | Survives; now quantified |
| "Rare-class rows are the ones a model memorises" | `reports/privacy.md` | Survives for the average row: frauds, and mostly atypical frauds. It does not follow that legitimate rows are safe: atypical legitimate rows were not covered here, and independent verification found a small signal for them (section 5) |
| "Larger leaves cost nothing in utility" (forest) | `reports/privacy.md` | Survives ten worlds for PR-AUC (AUD-17 doubted it); "removes most of the leak" does not |
| "Account identifiers are never logged" | `api.py:14` | True for the feature payload; false when the caller's request id is an account id (P-13) |
| "The request log stores features and scores, never identifiers" as a mitigation | `threat_model.py:117` | Misleading: features alone re-identify 97.7% of the 300 logged rows against the 300,000-row synthetic ledger (98.8% of all ledger rows are unique on step and amount) |
| Hardening costs PR-AUC only | `reports/robustness.md` | Incomplete: it also raises membership leakage (P-08) |

## 14. Uncertainties, limits and next steps

**What this study cannot say.**

- Everything is synthetic and the attacker samples from the true generator. On real data the shadow distribution
  is mis-specified; section 5 shows that a mis-specified recipe removes most of the edge, and a mis-specified data
  distribution may do the same. The direction is known (weaker), the size is not.
- The generator has artefacts (A02: a bookkeeping identity marks frauds). Which frauds are "hard" here is a
  property of this generator. The qualitative result (atypical members of the rare class are the exposed ones) is
  standard in the literature; the percentages are not transferable.
- Non-members share accounts with members: the split is random and frauds reuse mule destinations (AUD-08), so an
  unseen fraud often has siblings in training. That is the right comparison for "was this transaction used", and
  it makes the measured leak smaller than it would be against frauds from unseen accounts. Account-level
  membership ("was any transaction of this account used") was not tested and should be easier.
- Legitimate rows were sampled at random, 2,000 per world. Rare kinds of legitimate rows (for example the 0.1%
  that unseen models would call fraud) are almost absent from that sample, so every "legitimate rows" statement
  in this document is about the average row (section 5).
- The 40-world numbers cannot be recomputed from the committed files: the score matrices are not in git. A
  reader can recompute online LiRA from the committed matrices and must retrain (17 minutes for the main suite)
  for the rest. The verifier retrained six worlds, not forty.
- The intervals quoted for the shipped models under the strong attack are row bootstraps on one trained model.
- Pooled and per-world statistics differ (booster LiRA AUC 0.644 pooled, 0.671 mean per world; hardening +0.180
  pooled, +0.158 per world). Differences between variants are pooled unless stated.
- Intervals over worlds include data, split and training-seed variation together; they are not separated.
  Suites with ten worlds have wide intervals and several comparisons there are inconclusive, as marked.
- TPR at 0.1% FPR on frauds is four false positives; treat every such number as an order of magnitude.
- Many variants were compared in section 9 without a multiplicity correction. The conclusions drawn there rest on
  effects whose intervals are far from zero (leaf 100, depth, no early stopping); the smaller ones (L2, four-leaf
  trees) would not survive a Holm correction over 16 variants and are labelled accordingly.
- No stronger attack families were tried (label-only boundary attacks, attribute inference, model inversion,
  training-data extraction from tree splits). Tree thresholds of a leaked `best.joblib` reveal feature values of
  training rows directly; that white-box channel is outside membership inference and was not measured.
- The API-path result removes account history but does not go through HTTP; rate limits and authentication are
  the security owner's (opt-in key, no rate limit).
- Online LiRA used half-size training sets and two pools.
- One sentence in the earlier draft of this document said two feature columns of the regenerated shipped data
  differ from the stored parquet by at most 3.4e-7. The result file stores those differences rounded to six
  decimals (0.0), so that figure cannot be checked from it and is not repeated; the models refit identically.

**Strength of the main conclusions.**

| Conclusion | Strength |
|---|---|
| The booster leaks under the weak attack (0.583) | statistically convincing |
| Per-example attacks are much stronger; AUCs and TPR at 1% and 5% FPR | statistically convincing (for an attacker with the recipe and the generator) |
| TPR at 0.1% FPR | highly uncertain |
| Shipped models under the strong attack (0.713, 0.929) | one trained model each, row-bootstrap intervals only; consistent with the multi-world result, not a sharper estimate |
| A randomly sampled legitimate row does not leak | statistically convincing, bounded at about 0.508 AUC |
| Atypical legitimate rows (about 0.1% of rows) | not measured by this study (41 and 71 instances); independent verification is directionally suggestive of a small leak (six worlds, five shadows) |
| "Only frauds are exposed" | unsupported as a blanket statement |
| Leak concentrated in hard frauds | statistically convincing for the contrast, uncertain in size |
| Hardening raises the leak | statistically convincing (ten worlds; +0.180 pooled, +0.158 per world; direction repeated on 3 of 4 and 4 of 4 worlds by the verifier); mechanism directionally suggestive |
| Early-stopping hold-out rows do not leak | statistically convincing |
| Leak tracks tree count | statistically convincing as an association (40 worlds) |
| Training to 400 trees without early stopping raises the leak | statistically convincing on ten worlds; not rerun by the verifier |
| More accurate draws leak more | unsupported (Spearman 0.21, p = 0.19) |
| Size: large effect at 10%, flat from 50% | convincing at 10%, directionally suggestive otherwise; TPR at 1% FPR flat only within wide intervals, mechanism untested |
| Four shadow models are nearly as good as 39 | directionally suggestive for the booster (like for like 0.635 against 0.648); not for the forest (0.891 against 0.910) |
| Forest leaf size helps at no PR-AUC cost | statistically convincing (ten worlds) |
| Booster L2, four-leaf trees | directionally suggestive at best |
| Rounding does not protect; decision-only keeps a tail | statistically convincing for the forest, directionally suggestive for the booster |
| Calibration does not reduce the leak | directionally suggestive (unpaired) |
| The attacker needs the recipe | convincing for the forest, directionally suggestive for the booster |
| A bootstrap member leaks more | highly uncertain |
| Request-log linkage 97.7% | measured: 300 fraud-enriched rows against a 300,000-row synthetic ledger with cent amounts; falls slowly with ledger size here (98.2% of rows unique at 1.2 million); on real data unknown |

**Recommended next steps**, in order.

1. Regenerate `models/privacy.json`, `reports/privacy.md` and the README, model-card and threat-model lines in one
   step with the fixed attack (0.548 [0.459, 0.644] replaces 0.538), and say that the strong attack reaches 0.71
   on the shipped booster (one model; across draws 0.55 to 0.78). Add the hardened model's leak to
   `reports/robustness.md`. (The five were regenerated together on `worktree-sprint` in `1cfc926`, 26 December
   2026, and show 0.548, 0.55 in the threat model; section 1.)
2. Measure atypical legitimate rows properly: score every legitimate row of every world with the shadow models
   and stratify by difficulty, as the verifier did on six worlds. Until then no report should say that only
   frauds are exposed.
3. Put a fixed-FPR column into the shipped audit: TPR at 1% and 5% FPR from a small offline LiRA (four shadow
   fits on fresh generator draws take under two minutes and recover most of the booster attack, less of the
   forest's). On real data this needs a held-out population to train shadows on, which is the honest version of
   the test.
4. Decide what `/predict` returns to untrusted callers: the decision and a two-decimal calibrated probability are
   enough for a client; the full-precision raw score is only needed internally. Measure the client-side cost first.
5. Request log: the proposals of section 11.
6. If the booster is ever retrained to run longer (to cure the early-stopping lottery), re-run section 9 for that
   configuration: the two goals pull in opposite directions.
7. If a guarantee is wanted, it needs a differentially private trainer and an accountant; nothing here is one.
8. Fix A01-10 and P-09 in their owners' files (validation-based leaf choice; early-stopping hold-out drawn from
   out-of-bag rows). (Orchestrator's note, 26 December: the leaf choice is fixed in the merge of
   `sprint/orch-leaf-fix` (`bea8d21`); section 12. The early-stopping hold-out is fixed in the merge of
   `sprint/orch-oob-fix` (`84e6050`): each ensemble member early-stops on its out-of-bag rows; P-09.)
9. Commit the main-suite score matrices (or a compressed fraud-rows-only subset) so that the 40-world numbers can
   be recomputed without retraining.

**Reproduction.** From the worktree root, with `PY` the sprint wrapper and `S=scripts/sprint/a08-privacy`:

```
$PY $S/shipped_audit.py                                   # section 4, about 9 minutes
$PY $S/run_worlds.py targets
$PY $S/run_worlds.py train --suite main --seeds 42,1001-1013   # then 1014-1027, 1028-1040
$PY $S/run_worlds.py train --suite size --seeds 1001-1010      # likewise hard, weights; api: 42,1001-1020
$PY $S/run_worlds.py train --suite mitig --seeds 1001-1003     # then 1004-1006, 1007-1010
$PY $S/analyze_worlds.py --suite main                          # and size, mitig, weights, hard, api
$PY $S/lira_online.py --pool 2001; $PY $S/lira_online.py --pool 2002; $PY $S/lira_online.py --combine 2001 2002
$PY $S/api_log_review.py
$PY $S/extra_checks.py; $PY $S/verify_headlines.py
$PY $S/post_verification.py                               # per-world hardening, shadows like for like; add
                                                          # --cache runs/a08-privacy for legitimate rows by difficulty
$PY $S/make_tables.py
$PY -m pytest -q tests/test_sprint_privacy.py
```

`run_queue.py` runs the same steps one after another in one compute slot. `verify_headlines.py` checks the online
LiRA numbers from the committed matrices alone and the multi-world numbers only when `runs/a08-privacy/` exists,
which it does not in a clean checkout: `analyze_worlds.py`, `extra_checks.py` and the legitimate-row part of
`post_verification.py` need the `train` steps above first. `api_log_review.py`, `make_tables.py` and the rest of
`post_verification.py` run from committed files and the baseline artifacts. Registry records:
`experiments/registry/a08-privacy/` (the post-verification checks are not in the registry; their results are in
`post_verification.json` and `api_log_review.json`).

## 15. Independent verification

An independent verifier checked this document at commit 03da040 with its own script on the repository pipeline
and scikit-learn metrics, using none of the study's code. Its overall recommendation was **merge with fixes**:
"the numbers reproduce; some wording is stronger than the evidence, and one headline claim needs scoping". Full
suite at that commit: 428 passed, 4 skipped, 40 expected failures; ruff clean; no file outside the owned paths
touched. With `privacy.py` reverted to the sprint base, all ten regression tests for it fail (six of them through
the changed interface rather than on a behavioural assertion; the two report tests fail on the old text).

| Finding | Verdict | What the verifier did and found |
|---|---|---|
| P-06 booster leaks under the weak attack | confirmed | Worlds 1001 to 1006 retrained: tree counts and per-world loss-threshold AUC equal the stored rows to six decimals; pooled over six worlds 0.602. Shipped booster, 273 against 117 frauds: 0.5835. The 40-world 0.583 [0.567, 0.598] and 37 of 40 match the file; the other 34 worlds were not retrained |
| P-01 per-example attack is much stronger | confirmed | Own offline LiRA, five fresh-draw shadows, six worlds: forest 0.884 and 18.6% at 1% FPR (loss threshold 0.742, 6.3%); booster 0.627 and 3.7% (0.602, 1.6%). The booster's 3.7% is below this document's 5.3% (39 shadows) and 6.2% (four shadows) and rests on seven allowed false positives. The 40-world headline numbers match the file but could not be recomputed (score matrices not committed) |
| P-07 who is exposed | partially confirmed | Average legitimate row: confirmed on all legitimate rows of six worlds (0.4999, 0.4999, 0.5016). Hard legitimate rows: booster LiRA 0.561 [0.518, 0.607], loss threshold 0.559 [0.511, 0.611], 6 of 6 worlds; forest 0.555 [0.497, 0.596], 5 of 6. TPR at 1% FPR in the group 2.8%. Hard-fraud figures match the file, not recomputed |
| P-16 legitimate rows "not an issue" | too strong (on the verifier's list of overstatements; no separate verdict) | Same evidence as P-07: holds for the average row, not shown for atypical rows |
| P-08 hardening raises the leak | confirmed (direction, small sample) | `adversarial.harden` on worlds 1001 to 1004: loss threshold higher in 4 of 4 (mean +0.123), LiRA with three hardened shadows higher in 3 of 4 (mean +0.148), PR-AUC lower in 4 of 4 (mean -0.088). The 400-tree comparison and the two-thirds split were not rerun |
| P-10 leak tracks early stopping | partially confirmed | Tree counts reproduce on six worlds and rank-correlate 0.94 with the verifier's per-world LiRA AUC; 0.80 over 40 worlds read from the file. The 400-tree intervention was not rerun. PR-AUC against LiRA AUC is 0.21 (p = 0.19) in the same file |
| P-05 early-stopping hold-out | confirmed | Hold-out rebuilt independently: 27 held frauds on the shipped model, mean loss 0.0020 fitted and 0.1230 held. Six worlds: held-out frauds LiRA 0.495 (162 instances), fitted 0.641 |
| P-02 one draw of 58 from 273 | confirmed | As-found attack on the shipped models 0.4822 / 0.7509 / 0.5378; fixed attack booster 0.5477 [0.459, 0.644], forest 0.7514 [0.678, 0.820], logistic regression 0.4813 [0.392, 0.581]. Redrawing 58 of 273 members 300 times: sd 0.029, range 0.469 to 0.628 |
| P-03 advantage at chance level | confirmed | 58 against 58 with no leak, 2,000 runs: mean 0.107, 95th percentile 0.207, p = 0.25 for 0.155 |
| P-04 "leaks least" | confirmed | With `privacy.py` reverted the report prints it; both report tests fail there and pass here |
| P-12 request log links to the ledger | confirmed | `api_log_review.py` rerun, output identical. The caveat text ("continuous draws") was wrong |
| P-13 request id | confirmed | 50 of 50 single requests carry the account id; strict expected-failure test present |
| P-20 online LiRA | confirmed (analysis only) | Recomputed from the committed matrices: forest 0.9643 and 53.05% at 1% FPR, booster 0.6846 and 9.13%; the 192 pool models were not retrained |
| P-11 output coarsening | not checked | Values match the files by reading; no rerun |
| P-17 forest leaf size, depth, weights | not checked | Not rerun (the mitigation suite takes 34 minutes) |
| P-18 training-set size | not checked | Not rerun |
| P-19 the attack needs the recipe | not checked | Not rerun |
| Class-weight and lone-request (API path) suites of section 8 | not checked | Not rerun |
| P-09 ensemble early stopping | not checked | `uncertainty.py:31-41` read and the strict expected-failure test seen to fail as expected; the 59% and the tree counts were not recomputed; fixed later in the merge of `sprint/orch-oob-fix` (`84e6050`, 26 December) |
| P-15 `ensemble_std` | not checked | `shipped_audit.py` not rerun |
| A01-10 leaf chosen on test PR-AUC | not checked | Known and deliberately unfixed here; fixed later in the merge of `sprint/orch-leaf-fix` (`bea8d21`, 26 December) |

No finding was refuted outright. Two were partially confirmed (P-07, P-10) and one label (P-16) was judged too
strong. The measurements added in the correction pass (`post_verification.json`, the new fields of
`api_log_review.json`) were made after the verification and have not themselves been independently checked.

**What was changed in this document because of the verification.**

| Statement as first written | Now |
|---|---|
| "Only frauds are exposed"; "legitimate rows show nothing under any attack"; P-16 NOT AN ISSUE | Scoped to a randomly sampled legitimate row (summary 3, sections 5, 9 and 10, P-07, P-16, strength table). The study's own sample stratified by difficulty (71 hard booster instances: uninformative) and the verifier's six-world result added |
| Request log: "amounts are continuous draws; real amounts in cents repeat more often" | Removed. The generator rounds to cents. Ledger size, sample composition and uniqueness by ledger size are now measured and stated (section 11, `api_log_review.json`) |
| Section 4: "five attacked copies of each of those frauds" | About seven attacked rows per fraud, as in section 8 |
| Section 6: "the better draws are the leakier ones" | Withdrawn: PR-AUC against LiRA AUC is Spearman 0.21 (p = 0.19); only tree count links them |
| Section 7: "TPR at 1% FPR does not move with size at all ... memorised at any size" | No detectable change within wide intervals; mechanism untested |
| "Four shadow models are almost as good as 39" | The four-shadow rows are labelled pooled-sd and compared with the 39-shadow pooled-sd rows (booster 0.635 / 6.2% against 0.648 / 7.2%; forest 0.891 / 16.4% against 0.910 / 21.4%) |
| Hardening "+0.180" as a paired difference | Stated as a difference of pooled AUCs, with the mean per-world difference +0.158 [+0.094, +0.222]; "about two thirds" is marked as computed from per-world means |
| Section 3 (d) "byte for byte" | Kept as the specialist's report, with the statement that a reader cannot repeat it without the uncommitted score matrices |
| Shipped-model LiRA 0.713 and 0.929 quoted without qualifier in the summary and the claims table | "One trained model, row bootstrap" carried next to them, with the per-world range |
| P-01 HIGH without the attacker's assumptions | Scope (true generator, true recipe, synthetic data) repeated in the findings table |

**Code review by the verifier, and what was done.**

- `privacy.py`: correct; `_auc` and `_advantage` agree with scikit-learn. Using every member is a variance fix, not
  a new method, but it moves a published headline (0.538 becomes 0.548). `write_report` put a model whose whole
  interval is below 0.5 under "the interval includes 0.5": fixed in the correction pass, with a regression test
  (`test_report_keeps_an_interval_wholly_below_one_half_apart_from_one_that_includes_it`).
- `scorecard.py:63` calls `attack()` with the new default of 500 bootstrap replicates and discards them (about a
  second per call). Not my file; left for the orchestrator (`n_boot=0`).
- `tests/test_sprint_privacy.py`: the `test_results_*` tests (eight at the time; the correction pass added more of
  the same kind) assert on committed JSON files, so they guard this document against the files, not the code, and
  will fail if the results are regenerated under another library version. That is what they are for; it is a
  limit of them, not a defect that was fixed. Six of the ten `privacy.py` regression tests fail on revert through
  the changed interface rather than on a behavioural assertion; they were left as they are.
- `analyze_worlds.py`: `lira_offline_4sh` uses a pooled standard deviation. The code and its docstring said so;
  this document and `tables.md` now do too.
- `run_worlds.py`: legitimate targets are 2,000 random rows per world, which gives no power for atypical
  legitimate rows. Not changed (it would need the full retrain); stated as a limit and as next step 2.
- `api_log_review.py`: docstring corrected; it now also records the ledger size, the sample's composition, linkage
  by class and uniqueness by ledger size.

## Cross-audit corrections (26 December 2026)

Made after the sprint's cross-audit check, not by this study or its correction pass. No number of this study was
recomputed.

| Item | Where | What changed | Source that decided it |
|---|---|---|---|
| ADVERSARIAL-04 | Section 8, P-08 ("Why") | "so copies of fitted frauds sit in the hold-out, the validation loss keeps falling, and the model trains three times as long (A01-02 found this and judged it harmless for PR-AUC)" became: the copies sit in the hold-out; the model trains three times as long. The copies in the hold-out are not why it trains longer (a hold-out of whole fraud groups, with the same augmented rows, trains as long or longer and is no better), and the clean PR-AUC cost of hardening is real on fresh data. This study's leak figures and its 400-tree control are unchanged | `docs/deep_methodology_audit.md`, section 6.7 (A01-02, `exp_hardening_es.py`, seeds 42, 0, 1: 1,000 / 572 / 669 rounds with the random hold-out, 1,000 / 772 / 790 with the grouped one; fresh PR-AUC means 0.855 hardened against 0.897 clean) |
| ENGINEERING-06, LEFTOVER-5 | Section 1 (last paragraph); section 4 (ensemble members); section 8 (ensemble member); section 12, P-09 status; section 14, next step 8; section 15, P-09 row | P-09 is recorded as fixed after this audit in the merge of `sprint/orch-oob-fix` (`84e6050`, 26 December 2026): each member early-stops on its out-of-bag rows, and its test is an ordinary test. The figures for the ensemble (59%, 133 to 237 trees, 225 against 167) are kept and marked as describing the recipe as audited, not re-measured | merge `84e6050` (an ancestor of this branch); `src/fraud_detection/uncertainty.py` (`train_ensemble` passes the out-of-bag rows as `X_val`); `tests/test_sprint_privacy.py::test_ensemble_members_early_stop_on_rows_they_were_not_fitted_to` (no xfail marker) |
| LEFTOVER-6 | Section 12, A01-10 paragraph | "Until the privacy step is rerun, `reports/privacy.md` shows the leaf size the old rule chose on test and `models/privacy.json` has no validation columns" became what the regenerated report says: leaf size 5, chosen on validation (attack AUC against validation frauds 0.773, validation PR-AUC 0.7370), with the test split playing no part (on test 0.7439 and 0.748); it recommended leaf size 20 before. The text names the merge of batch 3 (`161913e`) and the commit of the rerun (`0f5aa0a`) separately, and says that git does not track `models/privacy.json` | `reports/privacy.md` as committed in `0f5aa0a` (its message: the privacy step, rerun through the sprint wrapper, exited 0), whose parent `161913e` is the merge of `sprint/batch1226c-fix` and still recommends leaf size 20; `models/privacy.json` as the rerun wrote it in the `worktree-sprint` checkout (`val_pr_auc` and `val_attack_auc_fraud` in all four sweep rows; `models/*` is in `.gitignore`, and `git show --stat 0f5aa0a` lists `reports/privacy.md`, not `models/privacy.json`) |
| LEFTOVER-6 | Section 1 (last paragraph); section 13, first row; section 14, next step 1 | "the README, `reports/privacy.md`, `models/privacy.json`, the model card and the threat model still show 0.538; they have to be regenerated together" and, in section 13, "until [they] are regenerated together they still show 0.538" are dated: they showed 0.538 (0.54 in the threat model) when this audit was written, and since the regeneration on `worktree-sprint` (`1cfc926`, 26 December 2026) they show 0.548 (0.55 in the threat model). Next step 1 adds that this regeneration is done; its other parts are unchanged. This study's 0.548 [0.459, 0.644] is unchanged | commit `1cfc926` on `worktree-sprint` (an ancestor of `0f5aa0a`; its message: "models/ is not tracked"): `README.md` "scores 0.548", `MODEL_CARD.md` 0.548, `THREAT_MODEL.md` 0.55 (0.54 before), the booster row of `reports/privacy.md` 0.548 with 0.459 to 0.644; `models/privacy.json` in that checkout, booster `auc_fraud` 0.5477 |
