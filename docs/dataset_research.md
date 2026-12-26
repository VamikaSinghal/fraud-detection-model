# Dataset research: public fraud datasets, two new loaders, and what they show (A16)

_Sprint specialist A16, branch `sprint/a16-datasets`, 2026-11-28; corrected on 2026-12-15 after an independent
verification (branch `sprint/a16-datasets-fix`, section 13). Every number below comes from a command listed next
to it or from a file named next to it; numbers the verifier measured are attributed to "independent verification".
Results are labelled by data. `paysim_mirror` and `synthetic_paysim` are SYNTHETIC. `elliptic` is REAL, ANONYMIZED
Bitcoin data whose labels attribute transactions to illicit entities. None of it is payment-card data from a bank._

## Summary: what matters most

Independent verification reproduced every finding it checked and refuted none. It found four statements stronger
than the evidence, corrected below: the reserved PaySim holdout's labels were counted (no model scored it, but it was
not "unexamined"); the generator-to-PaySim interval held the model seeds fixed and does not measure the gap's size;
the reason given for the PaySim balance ablation was untested (it is now tested, section 7.2); and the Elliptic
random-split comparison rests on one random partition.

1. **PaySim does not need a Kaggle account.**
   - The project was built to imitate PaySim. The brief, ADR 0003 and `docs/dataset_provenance.md` all say it is
     unavailable without credentials.
   - Its licence (CC BY-SA 4.0) allows redistribution, and a Hugging Face copy holds a CSV with Kaggle's exact byte
     count (493,534,783). That CSV is byte-identical to an independent upload (SHA-256 `16910f90…`), and it has the
     published 6,362,620 rows and 8,213 frauds.
   - It is now the registry entry `paysim_mirror`, checksum-locked at 185 MB.
   - The audit's proposal 8 calls a frozen evaluation on PaySim "the most valuable single step". To keep that
     possible, I reserved PaySim steps 355-743 (the last 20% of rows, holding 52% of the frauds): no model here was
     fitted on them or scored them.
   - The holdout is unscored, not unexamined. The label statistics of `verify_provenance.py` (the
     `amount == oldbalanceOrg` rule, `isFlaggedFraud`, merchant balances, row and fraud counts) read all 743 steps,
     holdout included, so its labels were counted in aggregate and the label rule is known to hold there.
   - (A16-01, section 5)
2. **The generator is not a stand-in for PaySim** (both are SYNTHETIC).
   - On the same native features and protocol, a model trained on the generator reaches PR-AUC 0.56 on PaySim
     (seeds: 0.35 to 0.69), against 1.00 for a model trained on PaySim.
   - The gap is positive on every seed, but its size is uncertain: 0.65, 0.31 and 0.36 for seeds 0, 1 and 2. The
     interval reported before, +0.441 [+0.410, +0.472], resampled rows with the three model seeds fixed; it covers
     none of the three per-seed gaps and does not measure the gap's size.
   - The reverse transfer reaches 0.017 on every seed (gap 0.885 to 0.897).
   - The generator's mule pool, which carries 70% of its frauds and causes the AUD-08 leak, does not exist in PaySim:
     2% of PaySim frauds go to the 60 busiest destinations.
   - The generator's fraud amounts sit 28x above the legitimate median, against 2.4x in PaySim.
   - The headline ablation does not carry over. Removing the balance-error group costs 0.61 on the generator and
     almost nothing on PaySim (+0.002 [0.000, +0.006]). A follow-up ablation shows why: the balance columns left
     after that removal still carry the one equality. Replacing all of them with the single flag
     `amount == oldbalanceOrg` gives PR-AUC 0.995 (0.994 to 0.996 across seeds) against 0.998 with the five columns
     it replaces; `amountToOrigBalance` alone gives 0.991 and the four raw balances alone 0.920 (section 7.2).
   - (A16-03, A16-04, sections 7.1-7.3)
3. **One equality of raw columns identifies 97.8% of PaySim's frauds.**
   - `amount == oldbalanceOrg` holds for 8,034 of 8,213 frauds and for none of the 2,762,196 legitimate TRANSFER and
     CASH_OUT rows: precision 1.0, recall 0.978, with no model. The other 179 frauds (2.2%) do not satisfy it.
   - These counts cover all 743 steps, the reserved holdout included. On steps 1-354 alone the recall is 0.981
     (3,881 of 3,955 frauds).
   - With the balance columns the benchmark model scores PR-AUC 1.0000. Without them, as the PaySim author
     instructs, it scores 0.154.
   - (A16-02)
4. **A second real dataset, with long-range time: Elliptic** (REAL, anonymized Bitcoin transactions, CC BY-NC-ND 4.0;
   a PyG copy byte-identical to two independent uploads).
   - The loader reproduces the dataset paper's random-forest baseline approximately: F1 0.812 against the published
     0.788.
   - On identical transactions, **a random split overstates PR-AUC by +0.17** ([+0.13, +0.21]; still positive when
     whole time steps are resampled). Both intervals come from one random partition (seed 0) and leave out
     partition-to-partition variance; independent verification, with its own code and a different partition, found
     +0.147, inside the interval.
   - **After the time-step-43 dark-market shutdown, recall falls from 0.87 to 0.03.**
   - Meanwhile the calibrated expected count of illicit transactions over steps 43-49 is within 7% of the truth,
     because per-step errors cancel. A volume check would have passed while the detector was blind. This rests on
     one shift, one model and a calibrator fitted on 60 illicit rows: directionally suggestive.
   - (A16-05 to A16-08, section 6)
5. **Smaller items.**
   - Two loader bugs fixed, each with a regression test that fails on the old code: a leaked full-size temporary file
     on a failed download (A16-10), and IEEE-CIS skipping the checksum (A16-11).
   - One integration gap: the benchmark's `NATIVE` feature map had no entry for the new keys (A16-09). It was pinned
     here with a strict xfail; the orchestrator has since fixed it on `worktree-sprint` (25574c3), and the test is
     now an ordinary regression test.
   - The survey found two more datasets that meet every condition (BankSim's open copy and BitcoinHeist). The large
     AML sets fail on size or credentials, and Elliptic++ and the review graphs on licence.

## 1. Method

1. **Survey.** I checked each candidate against its primary page and Kaggle's public dataset metadata
   (`https://www.kaggle.com/api/v1/datasets/view/<owner>/<name>`), which returns licence and byte count without an
   account. Mirror file lists and sizes came from the Hugging Face API and HTTP `HEAD` requests. Archive contents were
   read with HTTP range requests (`scripts/sprint/a16-datasets/remote_zip_listing.py`), so nothing was downloaded
   before its size and layout were known.
2. **Selection rule** (from the brief): a licence that clearly allows research use, a download without credentials,
   under 200 MB, and at most two datasets. Two other candidates also qualified (BankSim's open copy and
   BitcoinHeist); section 4 says why these two were chosen.
3. **Provenance.** For each copy I checked the byte count against the publisher's metadata. I hashed each member
   streamed from the archive, without extracting anything, and compared it with independent re-uploads. I compared
   published counts with the data itself (`scripts/sprint/a16-datasets/verify_provenance.py`, standard library only,
   run with `python3 -I`).
4. **Implementation.** I added registry entries, zip-streaming loaders, a multi-file checksum lock and a provenance
   section, with offline tests on fake files (`tests/test_sprint_datasets.py`).
5. **Experiments.**
   - Elliptic: a replication of the dataset paper's baseline, the benchmark's own protocol, and the time-step-43
     shift.
   - PaySim: the fraud signature and the transfer between PaySim and this project's generator.
   - Added by the correction pass after the independent verification: the per-seed differences behind every paired
     PaySim interval (`scripts/sprint/a16-datasets/seed_gaps.py`, from the committed runs), and an ablation that
     isolates which PaySim balance columns carry the fraud rule (`paysim_balance_isolation.py`, section 7.2).
   - Thresholds are chosen on validation and calibrators fitted on a separate calibration partition. Nothing is
     tuned on test.

## 2. Findings

"New" means not in `docs/audit_findings.json`. Data: P = PaySim (SYNTHETIC), G = this project's generator
(SYNTHETIC), E = Elliptic (REAL, anonymized).

| ID | Severity | Finding | Evidence | Reproduce | Status |
|---|---|---|---|---|---|
| A16-01 | INFO (removes a stated limitation) | PaySim can be downloaded without credentials, legally, with provenance checks anyone can repeat. The project's docs say it cannot | Licence CC BY-SA 4.0. The copy's CSV is 493,534,783 bytes (Kaggle's figure) and its SHA-256 equals an independent upload's. Counts 6,362,620 / 8,213 (section 5) | `python3 -I scripts/sprint/a16-datasets/verify_provenance.py` | **fixed**: `paysim_mirror`. Steps 355-743 are reserved: no model was fitted on them or scored them, but `verify_provenance.py` counted their labels (A16-02, A16-12). Confirmed by independent verification. New |
| A16-02 | HIGH | P: one equality of raw columns, `amount == oldbalanceOrg`, identifies 97.8% of frauds with no model: precision 1.0, recall 0.978. The other 179 frauds do not satisfy it. The benchmark model scores PR-AUC 1.0000 with balance columns and 0.154 without them | 8,034/8,213 frauds against 0/2,762,196 legitimate TRANSFER and CASH_OUT rows, over all 743 steps, the reserved holdout included (`provenance_checks.json`). Steps 1-354 alone: 0.981 of frauds, 0.000 of legitimate rows (`paysim_vs_generator.json`). Paired difference +0.846 [+0.815, +0.873], a row bootstrap with the 3 model seeds fixed; per seed +0.832, +0.850, +0.854 (section 7.2) | `verify_provenance.py`; `paysim_vs_generator.py` | confirmed, also by independent verification (a data property; nothing to fix). New: quantifies a qualitative remark in `dataset_provenance.md` |
| A16-03 | HIGH | G is not a stand-in for P. A model trained on G scores PR-AUC 0.559 on P (seeds 0.35 to 0.69), against 1.000 for a model trained on P; P to G scores 0.017 | Own minus transfer on P's test rows: +0.441 on average; per seed +0.654, +0.312, +0.357 (seeds 0, 1, 2). The row-bootstrap interval [+0.410, +0.472] held the seeds fixed and covers none of the three, so it does not measure the gap's size. On G's test rows +0.892; per seed +0.897, +0.885, +0.894 (row interval [+0.830, +0.941], seeds fixed) (section 7.3; `paysim_seed_gaps.json`) | `$PY scripts/sprint/a16-datasets/paysim_vs_generator.py`; `python3 -I scripts/sprint/a16-datasets/seed_gaps.py` | open. Partially confirmed by independent verification: seed 0 reproduces exactly and the sign holds on every seed; the size of the G-to-P gap and the 0.559 level are not established. Severity kept HIGH because the smallest per-seed gap is 0.31 and the reverse gap is stable. New: the first direct measurement of what AUD-20 suspected |
| A16-04 | MEDIUM | G invents the mule pool and exaggerates the amount gap, and the headline balance-error ablation does not carry over to P. On P, the balance columns left after that ablation still carry the one equality `amount == oldbalanceOrg`, mostly through `amountToOrigBalance` | 70% of G's frauds go to 60 accounts, against 2% of P's. Median amount ratio 28x against 2.4x. Dropping the balance-error group: G -0.614 [-0.697, -0.520] (per seed -0.647, -0.555, -0.639), P -0.002 [-0.006, 0.000] (row intervals, seeds fixed). Follow-up ablation on P, 3 seeds: `amountToOrigBalance` as the only balance column 0.982 to 0.996; the four raw balances only 0.920 to 0.921; no balance column but the flag `amount == oldbalanceOrg` 0.994 to 0.996; no balance column 0.146 to 0.168 (sections 7.1-7.2; `paysim_balance_isolation.json`) | `paysim_vs_generator.py`; `$PY scripts/sprint/a16-datasets/paysim_balance_isolation.py` | open. Partially confirmed by independent verification: the statistics and the seed-0 ablation reproduce; the stated cause was untested, and the follow-up ablation now tests it. New: AUD-08's leak mechanism is absent from P |
| A16-05 | MEDIUM | E: on identical transactions a random split overstates PR-AUC by **+0.169** | Row bootstrap [+0.127, +0.213]; time-step block [+0.059, +0.382]; the random-split model is higher at 12 of 14 steps (sections 6.2, 6.4). Both intervals condition on one random partition (seed 0). Independent verification (its own code, a different stratified partition, two model seeds): +0.149 and +0.145 on 3,291 shared rows (209 illicit) | `$PY scripts/sprint/a16-datasets/elliptic_experiments.py`; `elliptic_step_robustness.py` | open: the main pipeline still evaluates on a random split. Confirmed by independent verification (same sign, size inside the row interval). New real-data evidence on the risk behind AUD-08 |
| A16-06 | MEDIUM | E: after the step-43 shutdown recall falls from 0.870 to 0.034, while the calibrated expected illicit count over 43-49 is within 7% of the truth only because per-step errors cancel | Recall -0.836 (block [-0.911, -0.756]). Expected 181 against 169 observed. Step 45 expects 33 and has 5; step 49 expects 13 and has 56 (section 6.3). Independent verification, two seeds: recall 0.868 and 0.869 before, 0.041 and 0.030 after | `elliptic_experiments.py` | open. Confirmed by independent verification. The volume-check point is directionally suggestive: one shift, one model, a calibrator fitted on 60 illicit rows. New |
| A16-07 | INFO | E: the loader reproduces the published baseline approximately, not exactly | RF all features F1 0.812 [0.794, 0.829] against 0.788 published; local 0.778 against 0.694 (section 6.1). Independent verification, seed 0: 0.815 and 0.790 | `elliptic_experiments.py` | confirmed, also by independent verification. New |
| A16-08 | NOT AN ISSUE | E: the absolute time step in the published feature set has no measurable effect | RF F1 difference [-0.004, +0.004]; booster PR-AUC difference [-0.0000006, +0.0000016] | `elliptic_experiments.py` | refuted (the AUD-07-style concern). Not re-run by the independent verification; the committed results are consistent with it. New |
| A16-09 | LOW | `benchmark/features.py` `NATIVE` had no builder for `elliptic` or `paysim_mirror`, so `runner.prepare()` raised `KeyError` | `features.native`: `NATIVE[spec.key](df)` | `tests/test_sprint_datasets.py::test_every_registered_dataset_has_a_native_feature_builder` | **fixed** by the orchestrator on `worktree-sprint` (25574c3); the strict xfail that pinned it is now an ordinary regression test. New |
| A16-10 | LOW | `download()` left a full-size temporary file after a checksum mismatch or a failed transfer | Regression test fails on 4e58709's `loaders.py`: one stray `tmp*` file | `test_failed_single_file_download_leaves_no_temporary_file` | **fixed**. Confirmed by independent verification: the test fails when only the fix is reverted. New |
| A16-11 | LOW | `load_ieee_cis()` skipped the checksum check | Regression test fails on the old loader ("DID NOT RAISE ChecksumMismatch") | `test_ieee_cis_file_is_checksum_locked_like_every_other_dataset` | **fixed**. Confirmed by independent verification as for A16-10. The check is trust on first use: with no `ieee_cis` entry in the lock, the first load records the file's hash (section 8). New |
| A16-12 | INFO | P documentation corrections | `isFlaggedFraud` is set on 16 of 409,110 qualifying transfers. All 2,151,495 merchant-destination rows have zero balances. 743 steps, not 744. These counts read all rows, the reserved holdout included. 0.12% of origins repeat (steps 1-354) | `verify_provenance.py`; `paysim_vs_generator.py` | **fixed** in `dataset_provenance.md`. Confirmed by independent verification. New |
| A16-13 | INFO | Survey: only BankSim's open copy and BitcoinHeist also meet every condition | Section 3 | - | proposal. Not re-checked by the independent verification, apart from the PaySim and Elliptic licences and byte counts, which match |

## 3. The survey

Nature follows the registry's vocabulary:

- *synthetic*: generated by a program;
- *synthetic-from-real*: a generator fitted to real data;
- *real-anonymized*: real records with transformed or hidden features;
- *real*: real records with interpretable features.

Being on Kaggle, OpenML or Hugging Face says nothing about nature. Byte counts are from Kaggle's metadata unless stated.

| Dataset | Who made it, how | Nature | Licence | Size | Time | Entities | Label, and known problems | Where, without an account? |
|---|---|---|---|---|---|---|---|---|
| ULB credit card (OpenML 1597) | Worldline and ULB MLG; two days of European card transactions, 2013 | real-anonymized (28 PCA components) | OpenML public; Kaggle ODbL/DbCL | 284,807 rows, 492 frauds; 73 MB parquet | 2 days, seconds, origin unknown | none | Fraud flag. PCA fitted on all rows; no ids | OpenML, yes (in use) |
| BAF Base (Feedzai, NeurIPS 2022) | CTGAN fitted to real bank-account applications, noise added | synthetic-from-real | CC BY-NC-ND 4.0 (datasheet) vs CC BY-NC-SA 4.0 (Kaggle) | 1M rows, 11,029 frauds; Kaggle suite 1.36 GB | 8 months | none | Application fraud, not payments | OpenML mirror, yes (in use; mirror version unverified) |
| IEEE-CIS (Vesta, 2019) | Real e-commerce transactions, masked and engineered columns | real-anonymized | Competition rules: non-commercial, no redistribution (rules page needs a signed-in browser; not re-checked) | 590,540 training rows, 20,663 frauds | about 6 months, offset of unknown origin | heuristic (card and address fields) | Labels propagated from chargebacks to linked transactions | No: Kaggle and rules acceptance; third-party copies conflict with the rules |
| PaySim (Lopez-Rojas et al., EMSS 2016) | Agent-based simulator calibrated on aggregates of one month of African mobile-money logs | synthetic | CC BY-SA 4.0 | 6,362,620 rows, 8,213 frauds; 493,534,783 bytes | 743 hourly steps | origin, destination accounts | Injected takeovers. 97.8% of frauds have `amount == oldbalanceOrg`, 0 legitimate rows do. The author says the balances must not be used | **Yes**: Hugging Face copy verified byte for byte against an independent copy (`paysim_mirror`, added) |
| BankSim (Lopez-Rojas, Axelsson, EMSS 2014) | Agent-based, calibrated on aggregates from a Spanish bank | synthetic | CC BY-NC-SA 4.0 | 594,643 rows, 7,200 frauds; 81,651,988 bytes | 180 daily steps | customer, merchant | Injected card thieves | Yes: Hugging Face copy whose member sizes match Kaggle's byte count exactly (contents not hashed; not added) |
| Sparkov (Kaggle `kartik2112`) | Sparkov generator (MIT, Faker profiles), 1,000 customers, 800 merchants | synthetic | CC0 | 501,592,535 bytes; about 1.85M rows (**unverified**) | 2019-01-01 to 2020-12-31 timestamps | card, merchant; fake PII | Fraud profiles | Copies on Hugging Face, unchecked; over 200 MB |
| IBM TabFormer (Padhi et al., ICASSP 2021) | IBM multi-agent world, 2,000 synthetic users | synthetic | Apache 2.0 | 24M transactions; `transactions.tgz` 278,576,638 bytes (LFS pointer) | decades | user, card, merchant | Fraud flag | GitHub LFS; over 200 MB |
| IBM AMLworld (Altman et al., NeurIPS 2023) | Agent-based world of people, firms and banks; laundering traced from illicit sources | synthetic | CDLA-Sharing-1.0 | 5M to 180M transactions per set; 41.6 GB total | 10 to 97 days | accounts, banks | Laundering, complete labels. Transactions after the stated period are all laundering (Kaggle discussion) | No: Kaggle; smallest set about 5M rows |
| SAML-D (Oztas et al., ICEBE 2023) | Typology-based AML generator, 28 typologies | synthetic | CC BY-NC-SA 4.0 | 9,504,852 transactions, 0.1039% suspicious; 996 MB | dates and times | sender, receiver accounts | Generated typologies | No: Kaggle; over 200 MB |
| Elliptic (Weber et al., KDD-ADF 2019) | Real Bitcoin transactions; Elliptic's entity attribution | real-anonymized | CC BY-NC-ND 4.0 | 203,769 transactions, 4,545 illicit, 42,019 licit, 157,205 unlabelled; 697,459,499 bytes | 49 steps about 2 weeks apart | none (transaction graph, 234,355 edges) | Label is the creating entity's category. Neighbour aggregates include later transactions. Shift at step 43 | **Yes**: PyG archives, members byte-identical to two independent copies (`elliptic`, added) |
| Elliptic++ (Elmougy and Liu, KDD 2023) | Elliptic plus 822,942 wallet addresses | real-anonymized | none stated | about 1.3M wallet-transaction nodes | 49 steps | wallets | As Elliptic, plus wallet labels | Google Drive; **no licence**, excluded |
| BitcoinHeist (UCI 526; creators not named on the UCI page, believed Akcora et al., **unverified**) | Daily Bitcoin address features, ransomware labels from three studies | real (public chain), heuristic labels | CC BY 4.0 | 2,916,697 rows; 110.7 MB zip | 2009-2018, daily | address | "White" means not known to be ransomware and is capped at 1,000 per day: prevalence is a sampling choice | Yes: UCI (qualifies; not added) |
| YelpChi, Amazon (CARE-GNN; Rayana and Akoglu 2015, McAuley and Leskovec 2013) | Review graphs | real | data licence unclear | 45,954 reviews (14.5% filtered); 11,944 users (6.9% fraud) | none in the graph release | review, user | Yelp's filter; helpful-vote ratio heuristic | GitHub/DGL; not payments, licence unclear |
| Vehicle insurance claims (Kaggle `shivamb`) | Unknown (believed Angoss sample data, **unverified**) | unknown | CC0 asserted by an uploader who is not the source | 3.6 MB | claim dates | policy | `FraudFound_P` | No: Kaggle; provenance unclear |
| E-commerce fraud (Kaggle `vbinh002`) | Unknown | unknown | "Unknown" | 21 MB | sign-up and purchase times (**unverified**) | user, device, IP (**unverified**) | Unknown | No: Kaggle; no licence |
| Fraud Detection Handbook simulator | Le Borgne et al., ULB; documented generative process | synthetic | GPL-3.0 code, CC BY-SA prose | regenerated: 1,793,204 rows | 183 days | customer, terminal | Three rule-based scenarios | Regenerated here (in use) |

Sources:

- Kaggle metadata JSON, fetched 2026-11-28: licence, byte counts, creators and descriptions for PaySim, BankSim, Sparkov,
  TabFormer, AMLworld, SAML-D, BAF, Elliptic, the vehicle claims and the e-commerce set.
- Primary pages and papers: Weber et al. (arXiv:1908.02591), Altman et al. (arXiv:2306.16424), the UCI BitcoinHeist
  page, GitHub repositories (TabFormer, EllipticPlusPlus, CARE-GNN, Sparkov) and the Hugging Face API.

## 4. Capability matrix

What each dataset can test here.

- **Temporal**: a span long enough for a train-to-test gap and real drift.
- **Account-level**: stable entity ids that repeat, for history features and grouped splits.
- **Robustness**: interpretable raw fields an attacker plausibly controls, so attacks can be written in raw space.
- **Cross-dataset**: shared semantics with the other datasets (amount, time of day, entity activity), so the common
  schema has content.

| Dataset | Access here | Temporal | Account-level | Robustness / attack | Cross-dataset |
|---|---|---|---|---|---|
| `synthetic_paysim` | generated | no (steps uniform at random) | destinations (mule pool) | yes (the project's attack library) | amount, entity counts; same schema as PaySim |
| `handbook_sim` | generated | yes (183 days, campaigns, 7-day label delay) | yes | partial (amount, terminal) | amount, entity counts |
| `ulb_creditcard` | open | weak (2 days) | no | no (PCA) | amount percentile only |
| `baf_base` | open | yes (8 months, monthly) | no | partial (application fields) | none |
| **`paysim_mirror` (new)** | **open, verified** | weak (30 days) | destinations only | yes (raw balances; same schema as the project) | **identical native schema with `synthetic_paysim`** |
| **`elliptic` (new)** | **open, verified** | **yes (49 steps, documented shift)** | no | no (undocumented features) | none |
| `ieee_cis` | rules + account | yes (about 6 months) | heuristic ids | partial | amount, time of day of unknown origin |
| BankSim | open copy, not added | partial (180 days) | yes | partial (amount, category) | amount, entity counts |
| BitcoinHeist | open, not added | yes (10 years) | addresses | partial (interpretable graph features) | none |
| Sparkov, TabFormer | over 200 MB | yes | yes | partial | amount, time of day |
| AMLworld, SAML-D | account, GBs | partial / yes | yes | yes (laundering patterns) | amount; a different task |

Why these two:

- **PaySim** is the simulator the whole project imitates. It has the same schema, so it tests the generator directly,
  not through a reduced common schema.
- **Elliptic** is real and has long-range time, which the existing real dataset (two days) lacks. Of the qualifying
  real candidates, it is the only one with a documented external shift and a published baseline to replicate, so the
  loader can be checked against someone else's numbers.
- **Not added.** BankSim would add a third simulator with real repeat customers. BitcoinHeist would add real data with
  addresses, under the clearest licence (CC BY 4.0), but its negative class is a capped daily sample. Both are the
  next candidates.

## 5. What was built

| Piece | Where |
|---|---|
| `paysim_mirror`: PaySim from the pinned Hugging Face revision; streams `paysim.csv` from the zip; optional `types=` filter | `src/fraud_detection/benchmark/registry.py`, `loaders.load_paysim_mirror` |
| `elliptic`: three archives; labelled rows only; time step kept out of the features; `features="local"` option; edges via `load_elliptic_edges()` | `registry.py`, `loaders.load_elliptic` |
| One PaySim reader with fixed dtypes, shared by the Kaggle path and the copy, so both give the same canonical frame (tested) | `loaders._read_paysim` |
| Multi-file checksum lock; single-file entries keep their old shape | `loaders.download`, `loaders.verify`, `benchmarks/datasets.lock.json` |
| Zip members streamed, never extracted; an archive without the expected member is refused | `loaders.read_zip_csv` |
| Offline tests on fake archives, fake downloads and checksum tampering; regression tests for the two loader bugs | `tests/test_sprint_datasets.py` |
| Provenance checks (standard library only), remote zip listing, Hugging Face listing | `scripts/sprint/a16-datasets/` |

Measured on the real files with `scripts/sprint/a16-datasets/measure_loader.py`:

| Dataset | Rows | Positives | Frame | Load time | Peak RSS |
|---|---|---|---|---|---|
| `elliptic` | 46,564 labelled | 4,545 | 64 MB | 10.7 s | 565 MB |
| `paysim_mirror` | 6,362,620 | 8,213 | 766 MB | 13.4 s | 926 MB |

Both frames pass `schema.validate_canonical`. Elliptic gets the expected warnings (no amount, no entity ids).

### Provenance of the two copies (`experiments/results/a16-datasets/provenance_checks.json`)

| Check | PaySim copy (`paysim_mirror`) | Elliptic copy (`elliptic`) |
|---|---|---|
| Publisher's byte count (Kaggle metadata) | 493,534,783 | 697,459,499 |
| Bytes in the copy's members | 493,534,783 (equal) | 697,459,499 (equal) |
| Independent copies with identical bytes | 1 (theman10/paysim, SHA-256) | 2 per file (SuodhanJ6/*, yhoma/*; SHA-256 or blob SHA-1) |
| Member timestamps | 2019-09-20 (re-zipped by a third party) | 2019-07-31 (the Kaggle release date) |
| Counts against the description | 6,362,620 rows, 8,213 frauds (literature) | 203,769 / 234,355 / 4,545 / 42,019 (Kaggle text) |
| Archive SHA-256 locked | `75752bf7…79be4` | `d33d6215…b3e`, `4ca957f0…7ba`, `a2f9f6b6…4ec` |

What this does not show:

- Neither copy was compared with Kaggle's own bytes, which needs an account.
- Two uploads that agree could both descend from one altered file. That is unlikely for PaySim: the byte count is
  Kaggle's, and the counts match published figures.

## 6. Elliptic (REAL, anonymized Bitcoin data)

Command: `$PY scripts/sprint/a16-datasets/elliptic_experiments.py --seeds 0 1 2 --boot 1000`. Output is in
`experiments/results/a16-datasets/elliptic_results.json` and `elliptic_per_step.csv`. The run took 760 s on a
machine shared with about twenty processes; peak RSS was 603 MB.

- Labelled rows: 46,564, of which 4,545 are illicit.
- Features: 165 (93 local, 72 aggregates). The time step is kept out unless a row says otherwise.
- Intervals: 95% bootstrap over test rows, seed-averaged; paired comparisons use one resample for both models.
- Section 6.4 repeats the main intervals with whole time steps as the resampling unit, because transactions within a
  step are not independent.

### 6.1 E1: does the loader reproduce the dataset paper?

Protocol of Weber et al. (2019): scikit-learn random forest (50 trees, `max_features=50`), trained on the labelled
rows of steps 1-34 (29,894 rows, 3,462 illicit), tested on steps 35-49 (16,670 rows, 1,083 illicit), default 0.5
decision. AF means all features and LF local features; the paper's versions include the time step.

| Features | Precision | Recall | F1 (mean of 3 seeds) [95% CI] | Published P / R / F1 |
|---|---|---|---|---|
| AF with time step (166) | 0.927 | 0.723 | **0.812** [0.794, 0.829] | 0.956 / 0.670 / 0.788 |
| LF with time step (94) | 0.875 | 0.701 | **0.778** [0.759, 0.797] | 0.803 / 0.611 / 0.694 |
| AF without time step (165) | 0.930 | 0.721 | 0.812 [0.794, 0.830] | - |
| LF without time step (93) | 0.863 | 0.701 | 0.774 [0.754, 0.793] | - |

Paired F1 differences:

- AF minus LF: [+0.025, +0.044].
- With minus without the time step: AF [-0.004, +0.004], LF [-0.001, +0.011].

What this shows:

- **The loader is consistent with the published baseline.** F1 lands within 0.02 (AF) and 0.08 (LF) of the paper,
  far above the 6.5% illicit share of the test window. Labels and features are aligned; a shuffled or inverted
  mapping could not do this.
- **The match is not exact.** We get higher F1 with lower precision and higher recall, and the published values lie
  outside our intervals (seed sd 0.006 to 0.010).
  - Plausible causes: scikit-learn has changed since 2019, and the paper's random state is not reported.
  - I did not establish which. *Directionally suggestive.*
  - Independent verification, with its own random forest (same settings, seed 0): AF with time step P / R / F1
    0.937 / 0.722 / 0.815, LF with time step 0.878 / 0.717 / 0.790. The same approximate, not exact, replication.
- **The time step, an absolute-time feature in the published feature set, changes nothing measurable** (both
  intervals include zero). For this protocol it is not an issue. *Statistically convincing for the null at this
  precision.*

### 6.2 E2: the benchmark's protocol, and random-split optimism on real data

Protocol:

- Model: the benchmark's HistGradientBoosting configuration (`benchmarks/configs/benchmark.toml`), cost-optimal
  threshold on validation, isotonic calibrator on the calibration partition.
- Temporal split: train steps 1-30 (26,905 rows, 2,954 illicit), validation 31-32 (2,033 / 448), calibration 33-34
  (956 / 60), test 35-49 (16,670 / 1,083).
- Random split: stratified 60/10/10/20, seed 0 (test 9,314 / 910).

| Split / features | PR-AUC [95% CI] (seed sd) | ROC-AUC | Precision | Recall | Threshold | Brier raw -> calibrated |
|---|---|---|---|---|---|---|
| temporal / all | **0.792** [0.771, 0.812] (0.006) | 0.934 | 0.654 | 0.739 | 0.526 | 0.0362 -> 0.0258 |
| temporal / local | 0.772 [0.750, 0.793] (0.003) | 0.921 | 0.387 | 0.770 | 0.325 | 0.0484 -> 0.0312 |
| temporal / all + time step | 0.792 (equal to 4 decimals) | 0.934 | 0.654 | 0.739 | 0.526 | 0.0362 -> 0.0258 |
| random / all | **0.982** [0.977, 0.987] (0.001) | 0.996 | 0.814 | 0.967 | 0.194 | 0.0092 -> 0.0082 |
| random / local | 0.975 [0.968, 0.981] (0.001) | 0.995 | 0.827 | 0.959 | 0.324 | 0.0132 -> 0.0106 |

**Paired, on identical rows.** The 3,359 random-split test rows that fall in steps 35-49 (215 illicit) were scored
by both models:

| Model | PR-AUC on those rows |
|---|---|
| Random-split model | 0.952 |
| Temporal model | 0.783 |
| Difference | **+0.169** [+0.127, +0.213] |

**On real data, a random split overstates PR-AUC by about 0.17 on the same transactions.**

- The random-split model trained on other transactions of the same time steps, which share counterparties and
  entities. The aggregated features also summarise neighbours that the random split puts in training.
- This is the real-data counterpart of AUD-08 (a random split shares mule destinations). It is larger than the split
  effects the synthetic benchmark found; for example, 0.762 against 0.711 for the Handbook simulator's temporal and
  entity-grouped splits (`reports/benchmark_datasets.md`).
- On this project's generator the README reports the opposite ordering: temporal 0.9381 against random 0.8887. The
  generator draws time independently of everything else, so that comparison says nothing about random-split optimism
  on data with temporal structure.
- **One partition.** The random split is a single stratified partition (seed 0); the three seeds vary only the
  model. Both the row interval and the step-block interval of section 6.4 condition on that partition, so
  partition-to-partition variance is in neither.
- **Independent verification** used its own loading, model and threshold code and a different stratified partition
  (scikit-learn `train_test_split`, seed 7), with two model seeds. On the 3,291 random-split test rows in steps
  35-49 (209 illicit), the random-split model scored 0.940 and 0.935 and the temporal model 0.791 and 0.790: a
  difference of about +0.147, inside the row interval above. The random-split model was higher at 14 and 13 of the
  evaluable steps (one count per seed).
- *Statistically convincing* for the sign: both intervals exclude zero, and a second partition agrees. The size,
  +0.17, is one partition's; the one other partition measured gave +0.15, and partition variance is otherwise
  unmeasured.

Other paired results (temporal split):

- All features minus local features: PR-AUC [+0.015, +0.026]. *Directionally suggestive* (see section 6.4). The
  aggregates' gain is an upper bound for a real-time scorer, because some aggregates use later transactions.
- With minus without the time step: [-0.0000006, +0.0000016]. The booster never makes a split on it that matters.
- Isotonic calibration lowers Brier from 0.0362 to 0.0258, [-0.0111, -0.0095] over the whole test window. The
  calibrator was fitted on 60 illicit rows. Section 6.3 shows calibrated probabilities that are uninformative after
  the shift; raw against calibrated Brier after the shift alone was not computed.

### 6.3 E3: the time-step-43 shift (dark-market shutdown)

Temporal / all model, 3 seeds, threshold from validation (`elliptic_per_step.csv`):

| Test steps | Rows | Illicit (share) | Recall | PR-AUC | Calibrated expected illicit |
|---|---|---|---|---|---|
| 35-42 | 9,983 | 914 (9.2%) | **0.870** | 0.915 | 986 |
| 43-49 | 6,687 | 169 (2.5%) | **0.034** | 0.040 | 181 |
| after minus before | | | -0.836 [-0.866, -0.804] | -0.875 [-0.889, -0.856] | Brier (calibrated) +0.014 [+0.009, +0.018] |

- Per step, recall is 0.67 to 0.97 at every step from 35 to 42.
- From 43 onward it is 0.00 to 0.11, except step 46, which has 0.5 on its two illicit transactions.
- At steps 48 and 49 the illicit share is back at 7.6% and 11.8%, yet recall is 0.00 and 0.02.
- The model flags 4 to 84 transactions per step after the shutdown, against 31 to 242 before. Precision after it is
  0.00 to 0.07.

This replicates the paper's qualitative finding with this project's model and loader: after the shutdown, the
detector misses almost every illicit transaction. *Statistically convincing.* Independent verification, with its own
code and two seeds, found recall 0.868 and 0.869 before step 43 and 0.041 and 0.030 after, and PR-AUC 0.913 before
against 0.039 after.

**A trap for label-free monitoring.**

- Over steps 43-49 the calibrated probabilities add up to 181 expected illicit transactions against 169 observed, a
  7% error, while recall is 3%.
- The total is close only because per-step errors cancel: step 45 expects 33 and has 5, while step 49 expects 13 and
  has 56.
- A monitor that compares predicted and later-confirmed fraud *volumes* over a window would have seen nothing wrong.
- The alert rate did fall: 0.9% to 5.3% of each step's traffic after step 43, against 4.2% to 15.3% before. An
  alert-rate test like the one in `monitor.py` could notice that. I did not run `monitor.py` on Elliptic. The two
  ranges do overlap (independent verification), so a single step's alert rate would not always separate them.
- *Directionally suggestive*: it is one shift, one model, and a calibrator fitted on 60 illicit rows.

### 6.4 Intervals that respect time-step dependence

Transactions inside one Elliptic time step form one connected component and often share an entity, so a row
bootstrap is too narrow for claims about new time steps.

- Command: `$PY scripts/sprint/a16-datasets/elliptic_step_robustness.py --boot 2000`, output in
  `elliptic_step_robustness.json`.
- It refits the same models; their PR-AUC equals `elliptic_results.json` exactly, which the script asserts.
- It resamples whole test steps.

| Quantity | Row bootstrap | Time-step block bootstrap | Step-level count |
|---|---|---|---|
| temporal / all PR-AUC | [0.771, 0.812] | **[0.578, 0.897]** | - |
| random-split minus temporal model, same rows | [+0.127, +0.213] | [+0.059, +0.382] | random model higher at 12 of 14 steps, lower at 1 (step 37: 0.964 vs 0.979) |
| all features minus local | [+0.015, +0.026] | [+0.010, +0.034] | - |
| recall, 43-49 minus 35-42 | [-0.866, -0.804] | [-0.911, -0.756] | recall >= 0.6 at all 8 earlier steps; <= 0.15 at 6 of 7 later steps |
| PR-AUC, 43-49 minus 35-42 | [-0.889, -0.856] | [-0.925, -0.802] | - |

Every comparison keeps its sign under the block bootstrap.

- The block bootstrap resamples test steps, not random partitions or model seeds. Like the row interval, the
  random-split row conditions on the one random partition (seed 0) of section 6.2.
- The single-model PR-AUC is far less certain than the row interval suggests: 0.58 to 0.90, because performance
  depends on which steps are drawn.
- The random-split model's advantage is largest after the shutdown: 0.36 to 1.00 against 0.03 to 0.36 at steps
  43-49. It had seen other post-shutdown illicit transactions in training. That is the random split leaking the
  future.
- So "all features minus local" is *directionally suggestive* rather than settled: it is small and stays above zero,
  but depends on a few steps.

## 7. PaySim and this project's generator (both SYNTHETIC)

Command: `$PY scripts/sprint/a16-datasets/paysim_vs_generator.py --seeds 0 1 2 --boot 500`. Output is in
`experiments/results/a16-datasets/paysim_vs_generator.json` and `paysim_vs_generator_runs.csv`. The run took 229 s;
peak RSS was 1,164 MB, or 1,220 MB by `/usr/bin/time`. Before training, the script checks that its memory-lean
features equal `benchmark.features.native` exactly on `synthetic_paysim`.

**Reserved holdout.**

- The 0.8 row quantile of `step` falls at step 355. PaySim steps 355-743 (1,293,523 rows, **4,258 frauds, 52% of all
  PaySim frauds**) were never scored by any model here: no model, threshold or calibrator was fitted on them or
  evaluated on them.
- They were not left unexamined, though. `verify_provenance.py` reads every row of the file, so the row, fraud and
  type counts, the `amount == oldbalanceOrg` statistics of A16-02 and the `isFlaggedFraud` and merchant-balance
  counts of A16-12 include the holdout. By subtracting the steps 1-354 counts below from those all-row counts, 4,153
  of the holdout's 4,258 frauds (97.5%) and none of its legitimate TRANSFER and CASH_OUT rows satisfy the rule. Its
  labels have been counted in aggregate; the label rule is known to hold there.
- Everything below uses steps 1-354: 5,069,097 rows and 3,955 frauds.
- The last fifth of the rows holds half the frauds because PaySim's legitimate volume falls later in the month while
  fraud continues at roughly the same rate per step.

**Protocol.**

- Both datasets: the TRANSFER and CASH_OUT rows, a temporal 60/10/10/20 split, the benchmark's HistGradientBoosting
  configuration, the threshold chosen on validation and the calibrator fitted on calibration.
- Test windows: PaySim 451,532 rows with 562 frauds; generator 25,945 rows with 71 frauds.
- The PaySim training partition keeps all 2,635 of its frauds and a fixed 20% of its legitimate rows: 268,256 rows
  in all.

### 7.1 The fraud signature the generator was written to copy

Shares among frauds, and among legitimate TRANSFER and CASH_OUT rows. Exact counts on steps 1-354 for PaySim and on
all 300,000 generator rows.

| Statistic | Generator: fraud / legit | PaySim: fraud / legit |
|---|---|---|
| `amount == oldbalanceOrg` (account emptied exactly) | 0.700 / 0.080 | **0.981 / 0.000** |
| balance arithmetic exact at the origin (abs. error < 0.01) | 1.000 / 0.642 | 0.992 / **0.093** |
| origin balance zero before the transaction | 0.000 / 0.300 | 0.007 / 0.477 |
| destination balances both zero | 0.195 / 0.022 | 0.491 / 0.001 |
| destination balance unchanged | 0.777 / 0.022 | 0.492 / 0.001 |
| median amount (ratio fraud / legit) | 19,860 / 701 (**28x**) | 411,567 / 172,162 (**2.4x**) |
| frauds at exactly 10,000,000 (PaySim's per-transfer cap) | 0 | 86 |
| share of frauds sent to the 60 busiest fraud destinations | **0.697** | **0.021** |
| fraud destinations that receive two or more frauds | 0.315 | 0.006 |
| origin accounts seen more than once | 0.00015 | 0.0012 |
| type shares (CASH_OUT, PAYMENT, CASH_IN, TRANSFER, DEBIT) | .35 / .34 / .22 / .08 / .01 | .35 / .34 / .22 / .08 / .01 |

What the generator gets right, and wrong:

- **Copied.** Frauds only in TRANSFER and CASH_OUT, split evenly; the type mix; origins that almost never repeat; and
  the direction of every balance signal.
- **Mule pool: invented.** The generator sends 70% of frauds to a pool of 60 accounts. PaySim's frauds go to
  practically unique destinations (2% to the busiest 60; 0.6% of destinations receive a second fraud).
  - Audit AUD-08 says the random split shares mule destinations. That leak rests on a mechanism PaySim does not
    have. So does whatever the main pipeline's destination-history features learn from repeat mule destinations.
- **Amount gap: exaggerated by an order of magnitude.** The fraud-to-legitimate median ratio is 28x in the
  generator against 2.4x in PaySim.
- **Balance artefact: different in kind.**
  - In PaySim the giveaway is that *legitimate* rows almost never balance: 91% have inconsistent origin arithmetic,
    typically an amount larger than the balance. Frauds always balance, and 98% empty the account exactly.
  - In the generator, legitimate rows mostly balance (64%), and the giveaway is the drained origin and the untouched
    destination.
- *Statistically convincing* as descriptions of the two generators: these are counts, not estimates. This table
  reads PaySim steps 1-354 only (0.981 of frauds satisfy `amount == oldbalanceOrg` here: 3,881 of 3,955). The
  all-row figures of A16-02 (0.978) and A16-12 come from `verify_provenance.py` and include steps 355-743, which no
  model has scored (see "Reserved holdout" above).

### 7.2 Within each dataset, and the balance ablations

| Data | Features | PR-AUC, mean (seed sd) | Recall | Precision | FP / 1,000 |
|---|---|---|---|---|---|
| PaySim | native (26) | **1.0000** (0.0000), CI [1.000, 1.000] | 0.998 | 1.000 | 0.00 |
| PaySim | without the balance-error group (21) | 0.9982 (0.0000) | 1.000 | 0.997 | 0.00 |
| PaySim | without any balance column (16) | **0.154** (0.012) | 0.435 | 0.096 | 5.12 |
| generator | native (26) | **0.909** (0.007), CI [0.876, 0.940] | 0.878 | 0.814 | 0.55 |
| generator | without the balance-error group (21) | 0.296 (0.045) | 0.606 | 0.326 | 3.74 |
| generator | without any balance column (16) | 0.356 (0.070) | 0.507 | 0.359 | 2.72 |

The CIs in this table resample test rows with the three model seeds fixed; the seed sd is the spread the model seed
adds.

Paired differences on the same test rows. The point estimate is the mean of the three per-seed differences. The
interval is a Poisson bootstrap over test rows with the three model seeds fixed, so seed-to-seed variance is not in
it. The per-seed differences (seeds 0, 1, 2; `paysim_seed_gaps.json`, from `python3 -I
scripts/sprint/a16-datasets/seed_gaps.py`) are given next to it; in this table every interval covers all three.

| Data | native minus no balance-error group | native minus no balance column |
|---|---|---|
| PaySim | +0.002 [0.000, +0.006]; per seed +0.002, +0.002, +0.002 | **+0.846** [+0.815, +0.873]; per seed +0.832, +0.850, +0.854 |
| generator | **+0.614** [+0.520, +0.697]; per seed +0.647, +0.555, +0.639 | +0.553 [+0.434, +0.660]; per seed +0.621, +0.470, +0.568 |

The balance-error group is the one the main ablation names (`errorBalanceOrig`, `errorBalanceDest`, `deltaOrig`,
`deltaDest`, `origEmptiedOut`).

- **On PaySim, fraud is perfectly separable with the benchmark's native features:** PR-AUC 1.0000 with 562 test
  frauds, every seed, zero false positives.
- **The main pipeline's headline ablation does not carry over.**
  - The README says removing the balance-error group costs 0.408 PR-AUC; this protocol gives 0.61 on the generator.
  - On PaySim the same removal costs almost nothing (+0.002), because the balance columns that remain still carry the
    one equality `amount == oldbalanceOrg`. The first version of this document gave that reason without testing it
    ("`amountToOrigBalance` and the raw balances encode the same rule"); the follow-up ablation below tests it. It
    holds for `amountToOrigBalance` and only partly for the raw balances.
  - What does carry over is the dependence on balance columns as a whole. Without any of them, PaySim drops to 0.154,
    and the PaySim author says these columns must not be used.
  - *Statistically convincing* for this protocol (temporal split, TRANSFER and CASH_OUT rows, benchmark model): every
    per-seed difference agrees with the interval. The main pipeline uses a random split, 28 features and all types,
    which I did not run on PaySim.

**Which balance columns carry the rule on PaySim** (follow-up ablation, added after the independent verification).
`$PY scripts/sprint/a16-datasets/paysim_balance_isolation.py --seeds 0 1 2 --boot 500` uses the data, split, model,
seeds and reserved holdout of `paysim_vs_generator.py` and writes `paysim_balance_isolation.json` (137 s, peak RSS
1.41 GB). Its two feature sets that `paysim_vs_generator.py` also ran reproduce the committed per-seed PR-AUC exactly.

| PaySim feature set (balance columns kept) | Columns | PR-AUC per seed (mean) | 21-column set minus this set: paired [interval, seeds fixed]; per seed |
|---|---|---|---|
| without the balance-error group (the four raw balances and `amountToOrigBalance`) | 21 | 0.998, 0.998, 0.998 (0.998) | - |
| `amountToOrigBalance` only | 17 | 0.982, 0.994, 0.996 (0.991) | +0.007 [+0.001, +0.015]; +0.016, +0.004, +0.002 |
| the four raw balances only | 20 | 0.920, 0.920, 0.921 (0.920) | +0.078 [+0.061, +0.097]; +0.078, +0.078, +0.077 |
| no balance column, plus the flag `amount == oldbalanceOrg` | 17 | 0.994, 0.994, 0.996 (0.995) | +0.004 [-0.002, +0.010]; +0.004, +0.004, +0.002 |
| no balance column | 16 | 0.168, 0.150, 0.146 (0.154) | +0.844 [+0.814, +0.872]; +0.830, +0.849, +0.852 |

The flag scored on its own, with no model, has PR-AUC 0.989 on the same test window: precision 1.0, recall 0.989
(556 of 562 frauds).

- **The one equality is what the remaining balance columns carry.** Replacing all five with the single flag costs
  0.002 to 0.004 PR-AUC per seed, and the paired interval includes zero.
- **`amountToOrigBalance` alone carries nearly all of it** (0.991). From the four raw balances alone the model
  reaches 0.920, 0.077 to 0.078 below the 21-column set on every seed: they carry most of the rule, not all of it.
- *Statistically convincing* for this protocol: each conclusion holds on every seed, though the intervals hold the
  seeds fixed. `amountToOrigBalance` alone varies most with the seed (0.982 to 0.996), and seed 0's difference,
  +0.016, lies just outside its row interval. Why the raw balances fall short (for instance, how well a tree
  approximates an equality between two columns) was not tested.

### 7.3 Does a model trained on the generator detect PaySim fraud, and the reverse?

| Train -> evaluate | Threshold and calibrator | PR-AUC per seed (mean) | Recall | Precision | FP / 1,000 |
|---|---|---|---|---|---|
| generator -> PaySim | zero-shot (generator's own) | 0.346, 0.688, 0.643 (**0.559**) | 0.734 | 0.170 | 13.2 |
| generator -> PaySim | target-adapted (PaySim validation and calibration) | same ranking (0.559) | 0.566 | 0.776 | 0.30 |
| PaySim -> generator | zero-shot or target-adapted | 0.017, 0.017, 0.018 (**0.017**) | 0.704 | 0.023 | 83.4 |
| PaySim -> PaySim | own | 1.000 | 0.998 | 1.000 | 0.00 |
| generator -> generator | own | 0.909 | 0.878 | 0.814 | 0.55 |

Paired, on the same test rows (point estimate: mean of the per-seed differences; interval: Poisson bootstrap over
test rows with the three model seeds fixed; per seed from `paysim_seed_gaps.json`):

| Test rows | Own model minus transfer | Per seed 0, 1, 2 | Row interval (seeds fixed) |
|---|---|---|---|
| PaySim | +0.441 | **+0.654, +0.312, +0.357** | [+0.410, +0.472]: covers none of the three |
| generator | +0.892 | +0.897, +0.885, +0.894 | [+0.830, +0.941]: covers all three |

- On PaySim the seed decides most of the gap. The row interval measures only the resampling of test rows for these
  three models (about +/-0.03); it says nothing about another seed, and the per-seed gaps differ by up to 0.34.
  Independent verification reran seed 0 alone and reproduced its +0.654 bit for bit.
- The generator's test prevalence is 0.27%, so PaySim's model has a lift of only about 6 there.

What this shows:

- **The generator is not a stand-in for PaySim.**
  - A detector trained on it ranks PaySim fraud far worse than one trained on PaySim, on every seed: the gap is
    0.31 to 0.65, and which of three seeds is used moves the transfer PR-AUC between 0.35 and 0.69.
  - A detector trained on PaySim is nearly useless on the generator, on every seed.
- So the main pipeline's numbers, all measured on the generator, cannot be read as PaySim numbers. AUD-20 suspected
  this; this is the first direct measurement against PaySim itself.
- The sign holds on every seed in both directions; the size of the generator-to-PaySim gap is uncertain, and
  +0.441 [+0.410, +0.472] should not be read as its size. The reverse gap is stable across seeds (0.885 to 0.897).
  *Highly uncertain* for the level of the generator-to-PaySim transfer (seed sd 0.19); three seeds cannot pin it down.

## 8. Bugs fixed, and one integration gap (fixed by the orchestrator)

| ID | What | Evidence | Fix and regression test |
|---|---|---|---|
| A16-10 (LOW, fixed) | `download()` wrote to `NamedTemporaryFile(delete=False)` and never removed it, so a full-size stray file stayed in `data/benchmarks/<key>/` after a checksum mismatch or a failed transfer | Old `loaders.py` (commit 4e58709): `download()` raised `ChecksumMismatch` after the temporary file was written, with no cleanup | `loaders._fetch` removes the temporary file in a `finally`. `tests/test_sprint_datasets.py::test_failed_single_file_download_leaves_no_temporary_file` fails on the old code: one stray file per attempt |
| A16-11 (LOW, fixed) | `load_ieee_cis()` never called `verify()`, although the module promises every dataset is checked against the lock file. A changed local file went unnoticed | Old `loaders.py`: `load_ieee_cis` reads `train_transaction.csv` directly | `verify("ieee_cis")` added; `test_ieee_cis_file_is_checksum_locked_like_every_other_dataset`. The check is trust on first use, like every loader's: when the lock file has no `ieee_cis` entry, `verify()` records the local file's hash into the tracked lock file, so a changed file is caught only from the second load on (independent verification; pre-existing behaviour, not changed here) |
| A16-09 (LOW, fixed by the orchestrator) | `benchmark/features.py` maps dataset keys to native feature builders in `NATIVE`, with no default. The two new datasets had no entry, so `runner.prepare()` raised `KeyError` for them. That file is not owned by this branch | `features.py`: `NATIVE[spec.key](df)` | Pinned here by a strict xfail. The orchestrator added `NATIVE["elliptic"] = _native_raw` and `NATIVE["paysim_mirror"] = _native_paysim` on `worktree-sprint` (25574c3), and `test_every_registered_dataset_has_a_native_feature_builder` is now an ordinary regression test. Proposal 2 still applies: `_native_paysim` is not memory-lean |

How the two fixes were checked: the pre-fix `loaders.py` from commit 4e58709 was placed in a scratch copy of the
source tree and the two regression tests were run against it. Both fail, the first with one leftover `tmpy7zw2boa`
file, the second with "DID NOT RAISE ChecksumMismatch". Both pass on this branch. Independent verification
reverted only each fix in place on the current code: the first test then fails with a stray `.download-*` file, the
second with "DID NOT RAISE ChecksumMismatch".

## 9. Claims invalidated

| Claim | Where | What the data say |
|---|---|---|
| "Real PaySim needs Kaggle credentials and is not available" | Sprint brief; ADR 0003 ("PaySim is a Kaggle download that needs credentials"); `dataset_provenance.md` section 2.1 (before this branch) | A licence-compatible copy, verified as far as it can be without an account, downloads with no credentials (A16-01). It is still true that there is no *official* non-Kaggle copy |
| The generator "mimics ... its [PaySim's] fraud signature (drained origin, unchanged destination balance, a pool of mule accounts)" | `benchmark/registry.py` (before this branch; corrected here) | PaySim has no mule pool. The drained origin and the untouched destination are there, but in different proportions, and in PaySim almost every untouched destination has both balances at zero (0.492 of frauds leave the destination untouched and 0.491 have both balances at zero; in the generator 0.777 and 0.195), so the destination signal differs in kind (section 7.1) |
| "Removing balance-error features costs 0.408 PR-AUC", read as a property of PaySim-like data | README headline (main pipeline, generator) | It is a property of the generator. Under one protocol, the same removal costs 0.61 on the generator and 0.002 [0.000, 0.006] on PaySim (A16-04), where the remaining balance columns still carry the equality `amount == oldbalanceOrg` (section 7.2). The broader dependence on balance columns does hold on PaySim, and more strongly (A16-02) |
| "Temporal split PR-AUC 0.9381 vs random 0.8887", if read as "a random split is not optimistic" | README headline | On real data with temporal structure (Elliptic), a random split is optimistic by +0.17 PR-AUC on identical rows (A16-05; one random partition, and an independent partition gave +0.15). The synthetic comparison cannot speak to it, because the generator draws time independently |
| "Only one dataset here is real" | `dataset_provenance.md` section 3 (before this branch) | Two now: `ulb_creditcard` and `elliptic`, both anonymized |
| PaySim has "744 steps"; counts "unverified" | `dataset_provenance.md` section 2.1 (before this branch) | 743 steps (1-743); 6,362,620 rows and 8,213 frauds, verified on the file |

## 10. Claims that survived

- **PaySim's documented artefacts are real, and stronger than stated.** "amount == oldbalanceOrg separates fraud
  almost perfectly" is exact: precision 1.0, recall 0.978 over all 743 steps (0.981 on steps 1-354). Also confirmed: `isFlaggedFraud` is inconsistent (16 of
  409,110), merchant balances are empty, origins rarely repeat, and the author's warning about the balance columns
  (without them, PR-AUC 0.154).
- **The benchmark's choice to keep absolute time out of the features (AUD-07)** costs nothing on Elliptic, in either
  direction (A16-08).
- **The published qualitative findings on Elliptic hold with this project's code.**
  - Neighbourhood aggregates help a little: random forest F1 +0.034 [+0.025, +0.044]; booster PR-AUC +0.020, block
    interval [+0.010, +0.034].
  - Every detector fails after time step 43.
- **Benchmark conclusion C3 ("isotonic calibration improves Brier") holds on Elliptic over the whole test window**
  (-0.0104 [-0.0111, -0.0095]).
  - Whether it holds after the shift alone was not computed. Calibrated Brier is 0.014 worse after step 43 than
    before [+0.009, +0.018].
  - A17-01 (as corrected) attributes part of C3's Brier gain to class weighting (about half on ULB and
    `synthetic_paysim`, nearly all on BAF and Handbook; isotonic still lowers Brier beyond a label-free correction in
    8 of 8 runs); I did not separate the two here.

## 11. Open uncertainties

- **Copy fidelity.**
  - Both copies match the publisher's byte counts and independent uploads, but neither was compared with Kaggle's own
    bytes.
  - For Elliptic, three sources agree and the member timestamps equal the release date.
  - For PaySim, two uploads agree. One of them mislabels the licence, so the uploaders may be careless; a shared
    altered ancestor is possible in principle, though unlikely given the exact byte count and the published counts.
- **Elliptic labels.**
  - They come from Elliptic's heuristic attribution of transactions to entities, not from confirmed crime.
  - The 77% unlabelled transactions are dropped, and the labelled subset is whatever Elliptic could attribute.
  - Nothing here estimates how wrong the labels are.
- **Undocumented features.** I cannot tell which of Elliptic's 72 aggregates look forward in time, so "all features"
  overstates what a real-time scorer would have.
- **The replication gap** (F1 0.812 against 0.788 and 0.778 against 0.694) is unexplained.
- **PaySim scope.**
  - The models saw only steps 1-354 and only TRANSFER and CASH_OUT rows.
  - The training partition used one fixed 20% sample of legitimate rows, so the seed spread does not include
    sampling variance.
  - The generator-to-PaySim transfer level moves from 0.35 to 0.69 across three seeds, and the own-minus-transfer
    gap from 0.31 to 0.65. Neither the mean level (0.559) nor the mean gap (0.441) is a stable number; more seeds
    would be needed to pin them down.
  - The reserved holdout (steps 355-743) is unscored but not unexamined: its labels were counted in aggregate by
    `verify_provenance.py`, and the label rule is known to hold there (section 7, "Reserved holdout").
  - The main pipeline itself (random split, 28 features, all types, its tuned model) has not been run on PaySim.
- **Intervals.**
  - PaySim intervals use a row bootstrap over a simulated test window with the three model seeds fixed: seed
    variance is not in them. For the generator-to-PaySim transfer that variance dominates (section 7.3). For the
    other comparisons of `paysim_vs_generator.py` every per-seed value falls inside the interval; in the follow-up
    ablation one does not (`amountToOrigBalance` only, seed 0: +0.016 against [+0.001, +0.015]).
  - For Elliptic, the step-block intervals (section 6.4) are the honest ones for claims about new periods; there are
    only 15 test steps.
  - Every Elliptic random-split result rests on one random partition (seed 0); partition-to-partition variance is in
    none of the intervals. One other partition, run by the independent verification, gave +0.15 against +0.17.
- **Resources.**
  - Downloads are under 200 MB (153 MB and 185 MB). The archived CSVs are larger: 697 MB and 494 MB, read from the
    archives and never extracted.
  - The Elliptic experiment took 760 s on a heavily shared, swapping machine, longer than the 10-minute guidance;
    almost all of it was bootstrap loops.
  - The PaySim experiment peaked at 1.16 GB; the follow-up balance ablation at 1.41 GB (1.48 GB by
    `/usr/bin/time`).

## 12. Recommended next steps (proposals; nothing here was changed outside this branch's files)

1. **Wire the two datasets into the benchmark (A16-09).** Done by the orchestrator on `worktree-sprint` (25574c3):
   `NATIVE` has entries for both, and the strict xfail is an ordinary regression test. What remains is proposals 2
   and 3.
2. **Before putting `paysim_mirror` in `benchmarks/configs/benchmark.toml`,** make the native PaySim builder
   memory-lean.
   - `features.engineer()` copies the frame several times (`add_account_history(df.copy())`, and `out = df.copy()`
     in `sequence.add_history`).
   - I did not run it on all 6.4M rows. `scripts/sprint/a16-datasets/paysim_features.py` computes identical features
     from compact arrays (tested) and could replace it.
3. **Let the benchmark config express step boundaries.** `runner.split_spec` only reads `time_boundaries_months`.
   Elliptic's natural split (train 1-30, validation 31-32, calibration 33-34, test 35-49) needs boundaries in
   seconds or in steps.
4. **Run proposal 8 of `docs/proposed_methodology_changes.md`.**
   - First freeze the code, hyperparameters, thresholds and report text.
   - Then evaluate the frozen main pipeline once on PaySim steps 355-743, which no model here has scored: 1,293,523
     rows and 4,258 frauds. Their labels have been counted in aggregate (the rule `amount == oldbalanceOrg` holds
     for 97.5% of their frauds and none of their legitimate TRANSFER and CASH_OUT rows), so the holdout is fresh for
     a model's ranking and threshold, not for questions about that label rule.
   - Report every number with and without the balance columns, as the PaySim author asks.
   - Extracting `paysim.csv` to `data/raw/PS_20174392719_1491204439457_log.csv` (`config.RAW_CSV`) lets the main
     pipeline run on PaySim from its `splits` step onward. The `data` step itself calls the Kaggle CLI. That would use
     all rows, and so spend the holdout.
5. **Treat every generator-based conclusion that involves destination history, mule accounts, amount size or the
   balance-error group as a generator artefact until it is re-measured on PaySim.** The README items this touches
   are the ablation headline, the amount-based evasion results (the generator's amount gap is 28x against PaySim's
   2.4x), AUD-08 and the destination-history features. None of them was re-measured here.
6. **Use Elliptic steps 43-49 as the project's first real shift test** for calibration, conformal coverage, the
   label-free monitor and the release gate. Every guarantee that assumes exchangeability should be re-measured per
   step.
7. **Next datasets.**
   - BankSim: hash its two members against a second copy first. It has repeat customers, so it would test
     account-level modelling on a third simulator.
   - BitcoinHeist: real addresses, CC BY 4.0. Its negative class is a capped daily sample, so report prevalence as a
     design choice.
8. **Owner-owned documents.** They still say PaySim is unavailable (README, ADR 0003, the sprint brief). I left them
   untouched, as the ownership rules require.

## 13. Independent verification

An independent verifier reproduced the key findings at the specialist's head (8a6d748): full suite 204 passed and
16 xfailed, `ruff` clean, and all 28 paths changed since the fork point 4e58709 owned by this branch. It refuted
nothing. Its recommendation: **merge with fixes**, four of them, all wording. Its scripts were not committed; the
numbers attributed to it in this document are quoted from its verdict. Sections 1-12 carry the corrections.

| ID | Verdict | What the verifier did | Result |
|---|---|---|---|
| A16-01 | confirmed | Kaggle metadata; Hugging Face etag and size at the pinned revision; PyG content lengths; local SHA-256s; `paysim.csv` SHA-256 against theman10's LFS oid | All match. The second independent Elliptic uploads were not re-checked |
| A16-02 | confirmed | Its own count over all rows; seed 0 of `paysim_vs_generator.py` | 8,034/8,213 frauds and 0/2,762,196 legitimate rows satisfy the rule: precision 1.0, recall 0.978; 0.981 on steps 1-354. Seed 0 reproduces bit for bit (native 1.0, without balance columns 0.1677). The all-row figures include the reserved holdout |
| A16-03 | partially confirmed | Seed 0 rerun; per-seed spread | Seed 0 reproduces exactly (transfer PR-AUC 0.3464, gap +0.654; reverse 0.0172, gap +0.897). The sign holds on every seed (gap at least 0.31). The +0.441 [+0.410, +0.472] interval conditions on three fixed seeds and overstates the precision of the gap; neither the 0.559 level nor the 0.441 gap is established |
| A16-04 | partially confirmed | Its own PaySim statistics on steps 1-354; seed-0 ablation | Top-60 destinations take 0.021 of frauds; 0.0058 of fraud destinations get 2 or more; amount ratio 2.39; exact origin arithmetic 0.992 (fraud) and 0.093 (legitimate). Generator ablation 0.647 and PaySim +0.0018 on seed 0. The stated cause was untested; section 7.2 now tests it |
| A16-05 | confirmed | Its own code, a different stratified partition (seed 7), two model seeds | Temporal test PR-AUC 0.789 and 0.788; random-split own test 0.985 and 0.983; on 3,291 shared rows (209 illicit) +0.147, inside the row interval; the random-split model higher at 14 and 13 of the evaluable steps. Both reported intervals condition on one partition |
| A16-06 | confirmed | The same independent run | Recall 0.868 and 0.869 before step 43, 0.041 and 0.030 after; PR-AUC 0.913 against 0.039. Steps 35-42: 914 illicit, 985.5 expected; steps 43-49: 169 and 181.0 (step 45: 5 against 33.4; step 49: 56 against 13.0). Alert-rate ranges overlap. The volume-check point rests on one shift, one model and a 60-illicit-row calibrator, and is correctly labelled directionally suggestive |
| A16-07 | confirmed | Its own random forest, seed 0 | AF with time step P / R / F1 0.937 / 0.722 / 0.815; LF with time step 0.878 / 0.717 / 0.790 (reported 0.812 and 0.778): an approximate replication, as stated |
| A16-08 | not checked | Not rerun | The committed results are consistent with the claim (identical temporal PR-AUC with and without the time step) |
| A16-09 | confirmed | Checked the strict xfail | Present and xfailing on the specialist's branch; fixed since by the orchestrator (25574c3) |
| A16-10 | confirmed | Reverted only the `finally` cleanup | The regression test fails with a stray `.download-*` file |
| A16-11 | confirmed | Deleted only `verify("ieee_cis")` | The regression test fails ("DID NOT RAISE ChecksumMismatch"). The lock check is trust on first use (section 8) |
| A16-12 | confirmed | Its own counts | `isFlaggedFraud` on 16 rows, all frauds; 409,110 TRANSFERs above 200,000 (2,740 frauds); 2,151,495 merchant rows, all with zero balances; 743 steps; holdout 1,293,523 rows and 4,258 frauds, prefix ending at step 354 |
| A16-13 | not checked | Not re-queried | Only the PaySim and Elliptic licences and byte counts were checked; they match |

What the verifier found overstated, and what changed:

| Before | After |
|---|---|
| "PaySim's steps 355-743 were deliberately not examined" (section 7.1; the structured report: "were not examined") | No model was fitted on them or scored them, but the label statistics of `verify_provenance.py` (A16-02, A16-12) read all 743 steps; 97.5% of the holdout's frauds satisfy the rule. Summary, A16-01, sections 7 and 7.1, proposal 4 and `dataset_provenance.md` say so |
| A16-03: "+0.441 [+0.410, +0.472]" and "*Statistically convincing* for the gap" | The interval is labelled as conditional on three fixed model seeds, with the per-seed gaps +0.654, +0.312 and +0.357 beside it; "the sign holds on every seed; the size is uncertain" (summary, table, section 7.3). Every paired PaySim interval now carries its per-seed values (`seed_gaps.py`, `paysim_seed_gaps.json`) |
| A16-04: "because `amountToOrigBalance` and the raw balances encode the same rule" | Tested with a new ablation (`paysim_balance_isolation.py`): the flag `amount == oldbalanceOrg` alone restores 0.995, `amountToOrigBalance` alone 0.991, the raw balances alone 0.920. The explanation holds for `amountToOrigBalance` and only partly for the raw balances (section 7.2) |
| A16-05: intervals given without partition variance | One random partition (seed 0) is stated, and the verifier's +0.147 on another partition is added (summary, table, sections 6.2, 6.4, 11) |
| Summary: "PaySim's fraud label is one equality" | "One equality of raw columns identifies 97.8% of PaySim's frauds"; the other 179 frauds do not satisfy it |
| Structured report: the test file gives "15 passed, plus 1 strict xfail" | At the specialist's head it gave 14 passed and 1 strict xfail (15 items). The report file is the orchestrator's to correct |

Also corrected while applying the fixes (not raised by the verifier): two means in sections 7.2 and 7.3 had been
rounded twice. PaySim without any balance column is 0.154 (0.15446), not 0.155, and the generator's native PR-AUC
is 0.909 (0.90947), not 0.910 (`paysim_vs_generator.json`, `summary`).

Not checked by anyone but the specialist: A16-08, the survey behind A16-13 beyond two licences and byte counts, and
the second independent Elliptic uploads. The follow-up ablation in section 7.2 was added by the correction pass and
has not been independently verified; its two feature sets shared with `paysim_vs_generator.py` reproduce the
committed per-seed values exactly.

## Cross-audit corrections (26 December 2026)

Made after the sprint's cross-audit check, not by this study or its verifier.

| Item | Where | What changed | Source that decided it |
|---|---|---|---|
| POSITIONING-01 | Section 10, the C3 bullet | "A17-01 attributes most of C3 to class weighting" became A17-01's corrected reading: part of C3's Brier gain (about half on ULB and `synthetic_paysim`, nearly all on BAF and Handbook), with isotonic still lowering Brier beyond a label-free correction in 8 of 8 runs | A17-01 in `docs/research_novelty_audit.md` (LOW after its verification; label-free share of the isotonic Brier gain: ULB 0.53, BAF 1.00, Handbook 1.00, synthetic 0.49; isotonic beyond the correction: interval excludes zero in 8 of 8 runs) |
| POSITIONING-12 | Section 9, the registry row | added that almost every untouched PaySim destination has both balances at zero, so the destination signal differs in kind | section 7.1 of this document (PaySim frauds: destination untouched 0.492, both balances zero 0.491; generator: 0.777 and 0.195) |
