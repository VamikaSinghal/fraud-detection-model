# Privacy deep audit: membership inference and the request log (sprint A08)

Everything here is measured on SYNTHETIC PaySim-shaped data from `fraud_detection.synth` (300,000 rows, 0.13%
fraud). Nothing is a statement about real customers. The attacker in the strong attacks samples from the same
generator as the defender and knows the training recipe, which is the best case for an attacker. Branch
`sprint/a08-privacy-r4`; machine-readable results in `experiments/results/a08-privacy/`, every table in
`experiments/results/a08-privacy/tables.md` (generated from the JSON files by `make_tables.py`).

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
   0.929 [0.900, 0.955] and 0.713 [0.658, 0.768]. Statistically convincing for the AUCs and for the order of
   magnitude at 1%; the values at 0.1% rest on four false positives and are highly uncertain.
3. **Only frauds are exposed.** For legitimate rows no attack on any full-size model, including an attacker who
   holds the whole candidate pool (online LiRA), moves the AUC outside 0.495 to 0.505 on 80,000 to 192,000
   instances.
   Within frauds, the exposed ones are the unusual ones: frauds that a model which never saw them would miss are
   4.1% of the booster's frauds and 55% of those the attack flags at 1% FPR.
4. **Adversarial training makes the leak much larger.** The repository's hardened booster: offline LiRA AUC 0.815
   against 0.636 for the served recipe on the same ten draws (paired difference +0.180 [+0.115, +0.249], 9 of 10
   draws), 19.5% of training frauds identified at 1% FPR against 5.3%. The robustness report prices hardening in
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
   logged rows match exactly one ledger row on (step, amount), which returns both account identifiers. A caller
   that uses the account id as its correlation id puts that id on every logged row.

Fixed in `privacy.py` (with regression tests): the attack threw away four member frauds in five and depended on
the draw; the "advantage" was reported without its chance level (0.22 at the 95th percentile, above the booster's
published 0.155); the report named a model that "leaks least" from two intervals that both include 0.5. Not
fixed (not my files): the ensemble's early stopping on resampled rows (`uncertainty.py`) and the request log
(`api.py`), each pinned by a strict expected-failure test.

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
| Leaf-size sweep | Random forest with 100 trees (the saved forest has 150), one seed, attack on the same 58 test frauds, recommended leaf picked by test PR-AUC | Already reported by A01 (test-selected, A01-10) and AUD-17 (underpowered). Section 9 measures it across ten worlds |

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
  shadow models.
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
non-member fraud instances, and 40,000 + 40,000 sampled legitimate instances. Reported: AUC and TPR at FPR 0.1%, 1%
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
stored one to five decimals. (d) Re-running `analyze_worlds.py --suite main` on the cached score matrices on
11 December reproduces the committed `worlds_main.json` byte for byte except its `runtime_s` line, and
`make_tables.py` regenerates `tables.md` unchanged, so no table below describes a file that was later overwritten.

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
0.414 (forest, p = 0.0002).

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

With 117 non-members a 1% false-positive rate allows one false positive, so only the 5% column is shown.

**Other shipped artifacts** (loss threshold only; `shipped_audit.json`, `artifacts`).

- `hardened.joblib` ran to `max_iter` = 1,000 trees (the served model stopped at 161; A01 reported this). Scored as
  `privacy.py` would score it, training-split frauds against test frauds: 0.674 [0.579, 0.769] against 0.548 for
  the served model. Its own training set also holds five attacked copies of each of those frauds; section 8
  measures it properly across worlds.
- The five bootstrap-ensemble members: in-bag frauds against out-of-bag training frauds, pooled 0.640 [0.590,
  0.696] (five clusters; members 0.605 to 0.714, with 133 to 237 trees). Frauds drawn twice or more leak more than
  frauds drawn once in all five members (0.626 to 0.763 against 0.580 to 0.685). Each member's early-stopping
  hold-out is drawn from its resample, so 59% of it (39% to 67% of its frauds) are rows the trees were also fitted
  to (finding P-09).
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
| random forest | offline LiRA, 4 shadows | 0.891 [0.883, 0.898] | 0.6% [0.2%, 2.2%] | 16.4% [11.0%, 24.9%] | 52.2% [47.3%, 56.2%] |
| random forest | shadow classifier | 0.913 [0.905, 0.921] | 10.5% [2.2%, 15.3%] | 26.2% [19.8%, 30.3%] | 53.9% [49.9%, 58.0%] |
| booster (served recipe) | loss threshold | 0.583 [0.567, 0.598] | 0.1% [0.0%, 0.5%] | 1.2% [0.9%, 1.9%] | 5.9% [5.0%, 7.3%] |
| booster | confidence, no label | 0.578 [0.563, 0.593] | 0.1% [0.0%, 0.5%] | 1.2% [0.8%, 1.9%] | 5.7% [4.8%, 7.2%] |
| booster | offline LiRA | 0.644 [0.623, 0.668] | 2.1% [1.3%, 3.3%] | 5.3% [4.5%, 6.6%] | 14.1% [12.2%, 16.3%] |
| booster | offline LiRA, pooled sd | 0.648 [0.626, 0.669] | 2.9% [1.7%, 4.3%] | 7.2% [5.8%, 9.0%] | 17.2% [15.3%, 19.5%] |
| booster | offline LiRA, 4 shadows | 0.635 [0.616, 0.654] | 2.4% [0.5%, 4.0%] | 6.2% [5.1%, 7.9%] | 14.7% [12.8%, 16.7%] |
| booster | shadow classifier | 0.672 [0.654, 0.690] | 3.4% [1.1%, 5.0%] | 7.8% [5.9%, 10.2%] | 18.1% [15.9%, 20.1%] |

What this says:

- The ordering forest > booster > logistic regression holds in every one of the 40 worlds for both attacks (LiRA:
  booster above logistic regression in 39 of 40). The README's ordering survives.
- The AUC hides most of the difference between attacks. For the booster the loss threshold has AUC 0.583 but at 1%
  FPR it identifies 1.2% of members, which is what guessing gives. LiRA at the same FPR identifies four to six
  times as many. The loss threshold "works" only in the middle of the ROC, where a privacy attack is useless.
- Four shadow models are almost as good as 39 for the booster. The attack is cheap: four fits of about ten seconds each.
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

### Legitimate rows (40,000 member and 40,000 non-member instances)

| Model | Loss threshold AUC | Offline LiRA AUC | LiRA TPR at 1% FPR | Shadow classifier AUC |
|---|---|---|---|---|
| logistic regression | 0.502 [0.495, 0.507] | 0.504 [0.498, 0.508] | 1.0% [0.9%, 1.3%] | 0.501 [0.496, 0.506] |
| random forest | 0.502 [0.500, 0.504] | 0.502 [0.497, 0.507] | 1.1% [0.9%, 1.3%] | 0.500 [0.495, 0.505] |
| booster | 0.501 [0.497, 0.505] | 0.500 [0.497, 0.505] | 1.0% [0.8%, 1.2%] | 0.500 [0.496, 0.506] |

No measurable leak. With this many instances an AUC of 0.51 would have been detected, so the statement is "below
about 0.508", not "zero". (The forest's loss threshold has TPR 0% at every FPR because the forest gives exactly 0 to
most legitimate rows and tied scores are counted against the attacker.) The class weighting is the reason frauds
are different: 273 frauds carry as much training weight as 209,727 legitimate rows, about 770 times as much per
row.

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
2.6% at 1% FPR). The risk is concentrated on atypical frauds. Statistically convincing for the contrast; the hard
group is small, so its TPR is highly uncertain.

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
  and PR-AUC 0.870; thirteen that ran 172 to 246 trees average 0.721 and 0.899. A01 showed early stopping on 27
  hold-out frauds makes model quality a seed lottery; it makes the leak one too, with the same sign: the better
  draws are the leakier ones. Statistically convincing as an association across 40 worlds (it is not an
  intervention; section 9 has the intervention).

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

Paired differences to the full-size model on the same worlds (bootstrap over worlds): at 10% the loss-threshold AUC
rises by +0.190 [+0.162, +0.225] for the forest and +0.147 [+0.097, +0.203] for the booster, LiRA AUC by +0.053
[+0.026, +0.080] and +0.115 [+0.061, +0.167], and PR-AUC falls by 0.195 and 0.312 in all ten worlds. At 50% the
changes in leak are small or inconclusive (forest loss threshold +0.033 [+0.004, +0.061]; booster LiRA -0.001
[-0.074, +0.094]).

At 10% the forest is also the only model in this study whose legitimate rows show a possible signal: LiRA AUC
0.520 [0.500, 0.537] (0.500 and 0.505 at 50% and 100%). Highly uncertain.

Reading: with a tenth of the data (27 training frauds) every model overfits its frauds badly and even the weak
attack sees it; between half and all of the data the leak barely moves. More data is not a privacy mitigation in
the range this project operates in. The true-positive rate at 1% FPR does not move with size at all, which fits
section 5: it is carried by the hard frauds, and those are memorised at any size. Statistically convincing at 10%;
directionally suggestive for "flat between 50% and 100%".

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

**Hardened model (finding P-08).** Paired against the served recipe on the same worlds: loss-threshold AUC +0.095
[+0.052, +0.135], LiRA AUC +0.180 [+0.115, +0.249] (9 of 10 worlds), LiRA TPR at 1% FPR +14.2 points [+5.1, +21.9],
at 5% FPR +24.0 points [+15.1, +32.9]; PR-AUC -0.062 [-0.083, -0.037]. Legitimate rows stay at 0.499. Members
are the original training rows (the attacked copies are not counted). So the hardened model, which the release
gate already holds back for its PR-AUC, is also the leakiest booster in the repository, and `reports/robustness.md`
does not say so.

Why: `adversarial.harden` appends the output of its five attacks on every training fraud (about 2,000 rows, seven
per fraud, because `split_transaction` returns several pieces) and refits with early stopping on a random tenth of
the augmented rows, so copies of fitted frauds sit in the hold-out, the validation loss keeps
falling, and the model trains three times as long (A01-02 found this and judged it harmless for PR-AUC). Is the
extra leak just the extra trees? `extra_checks.py` compares, per world, with the served recipe run for 400 trees
without early stopping: per-world mean LiRA AUC 0.657 (served, 167 trees), 0.761 (400 trees), 0.815 (hardened,
512 trees); hardened minus 400 trees +0.054 [+0.013, +0.095], higher in 7 of 10 worlds. About two thirds of the
gap is reproduced by training longer alone; the rest could be the still longer training or the copies, and this
experiment does not separate them. Statistically convincing that hardening as implemented raises the leak;
directionally suggestive on the mechanism.

**Ensemble member.** Members are the rows drawn at least once into the bootstrap sample (132,702 of 210,000 on
average); out-of-bag training frauds are non-members together with validation and test. Against the served recipe:
loss-threshold AUC +0.048 [+0.008, +0.084], LiRA AUC +0.033 [-0.039, +0.115], PR-AUC -0.013 [-0.040, +0.009].
A bootstrap member is not measurably leakier under the strong attack. Highly uncertain. The defect in its early
stopping (finding P-09) is a correctness issue first: 59% of the rows the stopping rule is scored on were also
fitted, which is why members train longer (225 against 167 trees on average, up to 537).

**Without class weights.** For the forest, dropping `class_weight="balanced_subsample"` raises PR-AUC by +0.040
[+0.023, +0.058] in all ten worlds and lowers the leak (LiRA AUC -0.028 [-0.046, -0.009], loss threshold -0.085).
That is a utility finding as much as a privacy one and belongs to the methodology owner; the forest is not served.
For the booster, no measurable change in leak (LiRA +0.027 [-0.024, +0.086]) or PR-AUC (-0.007 [-0.019, +0.009]).
Class weighting explains why frauds and not legitimate rows are exposed, but removing it does not remove the leak.

**The API path** (20 worlds; `worlds_api.json`). `/predict` scores a lone transaction with no account history
(AUD-25), so an attacker who can only call the API sees the score of a modified row. Scoring every target row
that way: loss-threshold AUC 0.571 [0.549, 0.592] against 0.589 with history, LiRA 0.617 [0.590, 0.642] against
0.644; paired LiRA difference -0.027 [-0.050, -0.009]. The serving skew removes a small part of the leak and
leaves most of it. On the shipped model 56% of training frauds have some history, and removing it shifts the
logit by 0.90 on average (`shipped_audit.json`, `api_path`). Directionally suggestive.

## 9. Mitigations, with their price

Ten worlds (1001 to 1010); `worlds_mitig.json`; `run_worlds.py train --suite mitig` in three chunks (34 minutes).
Differences are variant minus baseline on the same worlds, bootstrap over worlds. Fraud rows. No variant changes the
legitimate-row AUC (0.494 to 0.505 everywhere).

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

Legitimate rows (96,000 + 96,000 instances): every attack on every model between 0.495 and 0.501. Booster rows held
out for early stopping: 0.508 against 0.704 for fitted rows (1,254 held instances).

- Within the same pools, shadow models that did train on the row add 0.02 to 0.03 AUC over offline LiRA (0.964
  against 0.944; 0.685 against 0.655) and a few points of TPR at 1% FPR (53.1% against 46.7%; 9.1% against 6.5%).
  The offline attack of section 5 is therefore not far below the ceiling of this family of attacks; it is not a
  ceiling for attacks in general.
- Even here, legitimate rows are not exposed.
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
| Can a row be joined to the ledger | Yes. `amount` alone matches exactly one of the 300,000 ledger rows for 50.3% of logged rows; (`step`, `amount`) for 97.7%; adding `oldbalanceOrg` 98.0%. Joining on (`step`, `amount`) returns the correct origin and destination account for 97.7% of logged rows | `linkage`, `accounts_recovered_from_log_via_step_and_amount` |
| Request id | Whatever well-formed `X-Request-ID` the caller sends is written on each row. A client that uses the account id as its correlation id put it on 50 of 50 rows | `api.py:222-225`; `rows_whose_request_id_is_an_account_id`; strict xfail test |
| File permissions | Created with the process umask, 0644 here: readable by every local user (already SEC-05) | `file_mode`; strict xfail test |
| Retention | Appended forever; no rotation, expiry or deletion path (already SEC-05) | `api.py` `_log`, `_tail_lines` |
| Does it help a membership attack | It stores, for every scored row, the full-precision score next to the exact features: what the attacks of sections 5 and 10 otherwise have to obtain by querying, for whoever can read the file. It reveals membership only for rows that were both trained on and scored through the API | `api.py:270-272` |
| Would coarser logging help | Ledger rows unique on (`step`, `amount`): 98.8%. On (day, type, amount to two significant digits): 3.0% unique, 14.8% in groups under five, median group 15. On (day, type, amount to one significant digit): 0.3% unique, median group 141 | `ledger_uniqueness_under_coarsening` |

So "pseudonymous" is accurate and understates it: for anyone who also holds the transaction ledger (the bank
itself, a processor, an insider) the log is identified data, and it is world-readable by default. The numbers are
from this generator, whose amounts are continuous draws; real amounts in cents repeat more often, so the 97.7%
would be lower on real data, by an amount this study cannot measure. The monitor (`/monitor`) reads the log's
feature columns, so coarsening them has a cost for drift detection that was not measured here.

Proposals for the API owner (not implemented): make logging opt-in or log a coarsened view (day, type, amount to
two significant digits, the decision, the score to two decimals) and keep exact features only where monitoring
needs them, with a retention period; create the file with mode 0600; log a server-generated id, and the caller's
id only as a keyed hash so that a dispute can still be looked up.

## 12. Findings

Severity is for the repository as a research artefact on synthetic data; on real customer data P-01, P-06 and P-12
would be one level higher. "New" means not in `docs/audit_findings.json`.

| ID | Severity | Finding | Evidence | Reproduction | Status |
|---|---|---|---|---|---|
| P-01 | HIGH | The published attack is the weakest available and the reports' "lower bound" is very loose: offline LiRA reaches AUC 0.913 (forest) and 0.644 (booster), TPR at 1% FPR 27.5% and 5.3%, against 5.9% and 1.2% for the loss threshold | Section 5; `worlds_main.json` | `run_worlds.py` + `analyze_worlds.py --suite main`; `verify_headlines.py` | open (documented; `reports/privacy.md` now points here). New |
| P-02 | MEDIUM | `privacy.attack` drew 58 of the 273 training frauds; the published AUC has sd 0.024 to 0.031 over that draw (booster 0.46 to 0.63) | `privacy.py` (`_balanced`, as found); `shipped_audit.json` `subsample` | `shipped_audit.py`; `test_attack_uses_every_member_instead_of_a_random_subsample` | fixed. New |
| P-03 | MEDIUM | "Advantage" = max(TPR - FPR) on the evaluated rows is 0.107 on average and 0.224 at the 95th percentile with no leak; the booster's 0.155 and logistic regression's 0.121 are chance | `shipped_audit.json` `advantage_null` | `test_no_leak_gets_an_interval_around_one_half_and_an_advantage_at_chance_level` | fixed (chance level reported beside it). New |
| P-04 | LOW | The report said "`logistic_regression` leaks least" from 0.482 against 0.538, both intervals including 0.5 | `privacy.py` `write_report` (as found) | `test_report_does_not_rank_models_whose_intervals_include_one_half` | fixed; AUD-21 asked for intervals (confirmed prior) |
| P-05 | LOW | A tenth of the booster's "members" (27 of 273 frauds) are its early-stopping hold-out, in no tree, and show no leak (LiRA 0.494 [0.469, 0.516]); member-based numbers for the booster are diluted | Section 6; `mi_lib.es_holdout_mask` | `test_early_stopping_holdout_is_reconstructed_exactly` | open (documented). New |
| P-06 | MEDIUM | The served booster leaks membership of its training frauds under the repository's own attack: 0.583 [0.567, 0.598] over 40 worlds; AUD-21's "real for the forest only" was a power statement | Sections 4, 5 | as P-01 | open. New (refines AUD-21) |
| P-07 | MEDIUM | The leak is confined to frauds and concentrated in atypical frauds: hard frauds are 4.1% of the booster's frauds and 55% of LiRA's detections at 1% FPR; legitimate rows show nothing under any attack | Section 5; `by_difficulty` | as P-01 | open. New |
| P-08 | MEDIUM | Adversarial training raises the leak: LiRA AUC +0.180 [+0.115, +0.249], TPR at 1% FPR 19.5% against 5.3%; not mentioned in `reports/robustness.md` | Section 8; `worlds_hard.json`, `extra_checks.json`; `adversarial.py:141-156` | `run_worlds.py train --suite hard`; `analyze_worlds.py --suite hard`; `extra_checks.py` | open. New |
| P-09 | LOW | `uncertainty.train_ensemble` early-stops each member on a hold-out drawn from its bootstrap resample; 59% of it are rows also fitted | `uncertainty.py:36-40`; `shipped_audit.json` `ensemble_members` | strict xfail `test_ensemble_members_early_stop_on_rows_they_were_not_fitted_to` | open (not my file). New |
| P-10 | MEDIUM | The booster's leak tracks where early stopping lands (Spearman 0.80 with tree count over 40 worlds); training longer buys PR-AUC (+0.026) with leak (+0.121 LiRA AUC) | Sections 6, 9 | `analyze_worlds.py --suite main`, `--suite mitig` | open. New |
| P-11 | LOW | Rounding scores, calibration and decision-only output are weak mitigations; rounding costs the booster 0.02 to 0.09 PR-AUC | Section 9 | `analyze_worlds.py --suite main`; `extra_checks.py` | open (documented). New |
| P-12 | MEDIUM | The request log is linkable: 97.7% of rows match one ledger row on (step, amount) and return both account ids; it stores the full-precision score with the features; on by default | Section 11 | `api_log_review.py`; `test_request_log_is_on_by_default_and_keeps_exact_money_values_and_the_raw_score` | open (not my file). Quantifies AUD-21 and SEC-05 |
| P-13 | LOW | A caller-supplied request id is logged verbatim; an account id used as correlation id lands on every row, contradicting "account identifiers are never logged" | `api.py:14`, `:222-225`, `:261-272` | strict xfail `test_an_account_id_sent_as_request_id_does_not_reach_the_log` | open (not my file). New (extends SEC-08) |
| P-14 | LOW | The log file is created 0644 | `api.py:264-268` | strict xfail `test_request_log_is_readable_by_its_owner_only` | open (not my file). Known (SEC-05); test added |
| P-15 | NOT AN ISSUE | `ensemble_std` as a membership signal: 0.469 [0.408, 0.532] | `shipped_audit.json` | `shipped_audit.py` | refuted |
| P-16 | NOT AN ISSUE | Legitimate customers' rows: no attack exceeds AUC 0.505, including online LiRA | Sections 5, 10 | as P-01, `lira_online.py` | no leak detected (bound about 0.508) |
| P-17 | INFO | Forest: larger leaves cut the leak at no measurable PR-AUC cost (survives ten worlds) but LiRA stays at 0.787; the shipped depth cap costs 0.061 PR-AUC and the class weights 0.040, in all ten worlds | Sections 8, 9 | `analyze_worlds.py --suite mitig`, `--suite weights` | reported to the methodology owner |

A01-10 (the leaf-size recommendation is chosen with test labels) is still open in `privacy.py`. I did not fix it:
the strict expected-failure test that pins it lives in `tests/test_sprint_methodology.py`, which I may not edit, and
it would start passing and fail the suite. The fix is to have `leaf_sweep` record validation PR-AUC and pick on
it, together with removing that test's marker.

## 13. Claims invalidated, claims that survived

| Claim | Where | Verdict |
|---|---|---|
| "Membership inference AUC 0.751 for random forest, 0.538 for the served HGB" | README, `reports/privacy.md` | Reproduces to four decimals. 0.538 is one draw of 58 of 273 members (0.46 to 0.63 over draws); with all members 0.548 [0.455, 0.633] against test, 0.583 [0.519, 0.652] against validation+test; under a per-example attack the shipped models give 0.929 and 0.713. After the fix a regenerated report will print 0.751 and 0.548 with intervals |
| "The leak is real for the forest only" (AUD-21); "the served booster leaks far less" read as no leak | `docs/audit_findings.json` | Invalidated: the booster's leak is real (P-06). "Less than the forest" survives in all 40 worlds |
| "`logistic_regression` leaks least" | `reports/privacy.md` | Unsupported as published (intervals overlap 0.5 and each other); across 40 worlds it is true, and the sentence is no longer generated without intervals that support it |
| Advantage 0.155 for the booster as evidence of leakage | `reports/privacy.md`, `models/privacy.json` | Invalidated: below the 95th percentile of chance (0.224) |
| "These numbers are a lower bound on leakage" | `reports/privacy.md` | Survives; now quantified |
| "Rare-class rows are the ones a model memorises" | `reports/privacy.md` | Survives and is sharpened: only frauds, and mostly atypical frauds |
| "Larger leaves cost nothing in utility" (forest) | `reports/privacy.md` | Survives ten worlds for PR-AUC (AUD-17 doubted it); "removes most of the leak" does not |
| "Account identifiers are never logged" | `api.py:14` | True for the feature payload; false when the caller's request id is an account id (P-13) |
| "The request log stores features and scores, never identifiers" as a mitigation | `threat_model.py:117` | Misleading: features alone re-identify 97.7% of rows against the ledger |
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
| Legitimate rows do not leak | statistically convincing, bounded at about 0.508 AUC |
| Leak concentrated in hard frauds | statistically convincing for the contrast, uncertain in size |
| Hardening raises the leak | statistically convincing (ten worlds, paired); mechanism directionally suggestive |
| Early-stopping hold-out rows do not leak | statistically convincing |
| Leak tracks tree count; no early stopping raises it | statistically convincing |
| Size: large effect at 10%, flat from 50% | convincing at 10%, directionally suggestive otherwise |
| Forest leaf size helps at no PR-AUC cost | statistically convincing (ten worlds) |
| Booster L2, four-leaf trees | directionally suggestive at best |
| Rounding does not protect; decision-only keeps a tail | statistically convincing for the forest, directionally suggestive for the booster |
| Calibration does not reduce the leak | directionally suggestive (unpaired) |
| The attacker needs the recipe | convincing for the forest, directionally suggestive for the booster |
| A bootstrap member leaks more | highly uncertain |
| Request-log linkage 97.7% | measured, synthetic amounts; lower on real data by an unknown amount |

**Recommended next steps**, in order.

1. Regenerate `reports/privacy.md` and the README line with the fixed attack, and say in both that the strong
   attack reaches 0.71 on the shipped booster. Add the hardened model's leak to `reports/robustness.md`.
2. Put a fixed-FPR column into the shipped audit: TPR at 1% and 5% FPR from a small offline LiRA (four shadow
   fits on fresh generator draws take under two minutes and recover most of the attack). On real data this needs
   a held-out population to train shadows on, which is the honest version of the test.
3. Decide what `/predict` returns to untrusted callers: the decision and a two-decimal calibrated probability are
   enough for a client; the full-precision raw score is only needed internally. Measure the client-side cost first.
4. Request log: the proposals of section 11.
5. If the booster is ever retrained to run longer (to cure the early-stopping lottery), re-run section 9 for that
   configuration: the two goals pull in opposite directions.
6. If a guarantee is wanted, it needs a differentially private trainer and an accountant; nothing here is one.
7. Fix A01-10 and P-09 in their owners' files (validation-based leaf choice; early-stopping hold-out drawn from
   out-of-bag rows).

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
$PY $S/extra_checks.py; $PY $S/verify_headlines.py; $PY $S/make_tables.py
$PY -m pytest -q tests/test_sprint_privacy.py
```

`run_queue.py` runs the same steps one after another in one compute slot. `verify_headlines.py` checks the online
LiRA numbers from the committed matrices alone and the multi-world numbers when `runs/a08-privacy/` exists.
Registry records: `experiments/registry/a08-privacy/`.
