# Dataset provenance

_Last checked 2026-11-28 (sections 2.1, 2.6 and 2.7 updated by the dataset research in `docs/dataset_research.md`;
sections 1 and 2.1 corrected on 2026-12-15 after its independent verification).
Sources are linked inline. Statements marked **unverified** were reported by secondary sources or could not be
checked against a primary one. Being hosted on Kaggle, OpenML, Hugging Face or GitHub says nothing about whether data
is real; each entry below states its nature from the original paper or page._

## 1. What this project has used so far

Every result in `REPORT.md`, `MODEL_CARD.md` and the trust-layer reports before the benchmark comes from
**`data/raw/synthetic.csv`**, a 300,000-row file written by this repository's own generator,
`src/fraud_detection/synth.py`. It is not PaySim, and it is not real.

| Question | Answer |
|---|---|
| Where it originated | `synth.generate(rows=300_000, fraud_rate=0.0013, seed=42)`, written to stand in for PaySim while no Kaggle credentials were available. |
| Real, anonymized, simulated or synthetic | Fully synthetic. No real transaction and no real statistic went into it; its parameters were chosen by hand to look PaySim-shaped. |
| Data-generating process | Legitimate rows: five types with fixed shares; log-normal amounts; 30% of origins start at a zero balance; balances updated consistently, except 25% of destination balances replaced by noise and 8% of TRANSFER and CASH_OUT origins drained. Fraud rows: TRANSFER or CASH_OUT; origin balance log-normal and never zero; 70% drain the account completely, 30% take 50-95%; 80% leave the destination balance unchanged; 70% go to a pool of 60 "mule" destination accounts. `step` is uniform over 1-743 for both classes. |
| What it represents | The generator's own definition of fraud. A classifier that recovers that definition is measuring the generator. |
| Temporal structure | None that matters: steps are drawn uniformly at random and independently for every row, so there is no seasonality, no trend, and no fraud campaign over time. A temporal split is technically possible but tests nothing about drift. |
| Fraud patterns representative? | No evidence that they are. They copy the two PaySim artefacts the PaySim author warns about (balance arithmetic and destination balances), on purpose. Measured against PaySim itself (`docs/dataset_research.md`, section 7), the copy is loose. The mule pool is the generator's invention, the fraud-to-legitimate amount gap is 28x instead of 2.4x, and models do not transfer: one trained on the generator reaches PR-AUC 0.35 to 0.69 on PaySim across three model seeds (mean 0.56, a level three seeds cannot pin down), against 1.00 for one trained on PaySim. |
| Features available in deployment? | Amount, type and time: yes. Account history: only with a feature store (audit AUD-25). Balances before and after: depends on the ledger; the PaySim author says they should not be used (section 2.1). |
| License | Same as this repository. |

Consequences, already in the independent audit (`docs/independent_audit.md`, AUD-20): feature importance, the
ablation, the evasion results and the fragility numbers describe this generator; nothing in them is evidence about
real fraud until another dataset reproduces it.

## 2. Candidate datasets

### 2.1 PaySim (Kaggle `ealaxi/paysim1`)

- **Provenance.** Lopez-Rojas, Elmir and Axelsson, "PaySim: a financial mobile money simulator for fraud detection",
  EMSS 2016 ([PDF](https://msc-les.org/proceedings/emss/2016/EMSS2016_249.pdf)). Agent-based simulator (MASON, Java)
  calibrated on aggregated logs of a mobile-money service "implemented in an African country", provided by Ericsson.
  The Kaggle description speaks of one month of logs from a multinational provider.
- **Nature.** Synthetic. Only aggregate statistics come from real logs (per-step counts, per-type means and standard
  deviations, initial balances, repetition frequencies).
- **Size (measured on the verified copy below).** One CSV of 493,534,783 bytes, 11 columns, scaled down to a quarter
  "just for Kaggle". 6,362,620 rows and 8,213 frauds (0.129%): 4,097 TRANSFER and 4,116 CASH_OUT, none of another
  type. Type counts: CASH_OUT 2,237,500, PAYMENT 2,151,495, CASH_IN 1,399,284, TRANSFER 532,909, DEBIT 41,432.
- **Time.** `step` is one hour. The file has steps 1-743 (743 distinct values; the Kaggle text says 744 steps, 30
  days). The first two weeks are busier.
- **How fraud is injected.** Fraudulent agents take over customer accounts, transfer the balance out and cash it out.
  Detail is in the author's thesis (urn:nbn:se:bth-12932; **unverified**).
- **Known limitations (measured unless stated).**
  - The Kaggle author warns that the four balance columns "must not be used", because detected frauds were cancelled.
  - Merchant destinations (`M...`): all 2,151,495 such rows have both destination balances at zero.
  - `amount == oldbalanceOrg` holds for 8,034 of the 8,213 frauds (97.8%) and for none of the 2,762,196 legitimate
    TRANSFER and CASH_OUT rows, counted over all 743 steps: one equality test is a rule with precision 1.0 and
    recall 0.978 (0.981 on steps 1-354). The other 179 frauds do not satisfy it. This is leakage from the
    simulator's injection rule (the fraudster empties the account).
  - `isFlaggedFraud` is meant to flag transfers above 200,000. It is set on 16 rows, all of them frauds and TRANSFERs
    above 200,000, but 409,110 TRANSFERs exceed 200,000 (2,740 of them frauds): the rule is applied to 0.004% of the
    rows it describes.
  - Origin accounts almost never repeat: 0.12% of the origin accounts in steps 1-354 appear more than once. There is
    effectively no origin history.
  - Fraud destinations do not repeat either: only 0.6% of the accounts that receive a fraud in steps 1-354 receive
    a second one, and the 60 busiest take 2% of the frauds. This project's generator sends 70% of its frauds to a
    pool of 60 mule accounts, a mechanism PaySim does not have (`docs/dataset_research.md`, section 7.1).
- **License.** CC BY-SA 4.0 (Kaggle metadata). [EdgarLopezPhD/PaySim](https://github.com/EdgarLopezPhD/PaySim)
  (GPL-3.0) can regenerate data, but not byte-identical to the Kaggle file.
- **Download.**
  - Kaggle: account required (registry entry `paysim`, file in `data/raw/`).
  - **Without credentials (registry entry `paysim_mirror`).** The licence allows redistribution with attribution and
    share-alike, and the Hugging Face repository
    [LordNR/AMLGraphX-Paysim](https://huggingface.co/datasets/LordNR/AMLGraphX-Paysim) re-shares the file under it.
    Its README names PaySim, the licence, and that it is not the publisher. The loader pins revision
    `9dc258656e186b03c4fad26ecb02c3ca9d19c337`.
    - `paysim.zip` is 185,380,299 bytes, SHA-256 `75752bf7…79be4`, recorded in `benchmarks/datasets.lock.json`.
    - The archive holds `paysim.csv`, which the loader streams without extracting, and a 212-byte macOS resource fork,
      which the loader ignores.
  - **Why the copy is believed verbatim.**
    - `paysim.csv` has exactly the byte count Kaggle's public metadata gives for the dataset (493,534,783).
    - Its SHA-256 `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b` equals that of an independent
      upload, [theman10/paysim](https://huggingface.co/datasets/theman10/paysim), which mislabels the licence as MIT.
    - Its row, fraud and type counts match the figures the literature reports.
    - It is not compared with Kaggle's own bytes, which needs an account.
    - Checks: `python3 -I scripts/sprint/a16-datasets/verify_provenance.py`, output in
      `experiments/results/a16-datasets/provenance_checks.json`.
  - **A reserved holdout.** No model in the dataset research was fitted on or scored on the last 20% of PaySim rows
    by time (steps 355-743: 1,293,523 rows, 4,258 frauds). They are kept for the frozen evaluation that
    `docs/proposed_methodology_changes.md` (proposal 8) calls the most valuable single step. They are unscored, not
    unexamined: the counts and label statistics above (rows, frauds, types, steps, `amount == oldbalanceOrg`,
    `isFlaggedFraud`, merchant balances) read every row, holdout included. Its labels have been counted in
    aggregate, and the label rule is known to hold there: 4,153 of its 4,258 frauds (97.5%) and none of its
    legitimate TRANSFER and CASH_OUT rows satisfy it (`docs/dataset_research.md`, section 7).
- **Supports:**
  - temporal split: weakly;
  - grouped split and account history: no;
  - calibration: yes;
  - evasion on amount and type: yes;
  - the common schema: amount and assumed hour;
  - a direct test of this project's generator, which copies PaySim's schema, so the native features are the same.

  The registry entry `paysim` reads the CSV once you place it in `data/raw/`; `paysim_mirror` downloads the verified
  copy. Both go through the same reader and give the same canonical frame (`tests/test_sprint_datasets.py`). The
  benchmark's native feature map has had an entry for `paysim_mirror` since commit 25574c3 (A16-09), but that
  builder runs `features.engineer()`, which copies the 6.4M-row frame several times; see proposal 2 in
  `docs/dataset_research.md` before adding the dataset to `benchmarks/configs/benchmark.toml`.

### 2.2 ULB / Worldline credit card fraud (Kaggle `mlg-ulb/creditcardfraud`, OpenML 1597)

- **Provenance.** Real card transactions by European cardholders over two days in September 2013, from a Worldline -
  ULB Machine Learning Group collaboration ([Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud),
  [OpenML 1597](https://www.openml.org/d/1597)).
- **Nature.** Real, anonymized: 28 features are principal components; only `Time` and `Amount` are untransformed.
- **Size (measured).** 284,807 rows, 31 columns, 492 frauds (0.173%). `Time` runs from 0 to 172,792 seconds;
  amounts from 0 to 25,691.16, median 22.
- **Known limitations.**
  - The PCA was fitted on the whole dataset: the `V*` features leak information across the split and cannot be
    computed at decision time.
  - There are no entity ids, so no grouped split and no history.
  - Two days only, so temporal shift is short-range.
  - The currency and the clock time of `Time = 0` are not documented, so time of day is unknown.
  - OpenML marks `Time` as a row id, so loaders that respect that drop it; this project's loader keeps it.
- **License.** OpenML: "Public"; Kaggle: ODbL / DbCL. Cite Dal Pozzolo, Caelen, Johnson, Bontempi, "Calibrating
  Probability with Undersampling for Unbalanced Classification", IEEE CIDM 2015.
- **Download.** No credentials: `https://data.openml.org/datasets/0000/1597/dataset_1597.pq`. Size 73,231,184 bytes,
  SHA-256 `b7efcb35a428bbe22347a05d2437d9177bab07ce61e51214a17bec584ad9496d` (recorded in
  `benchmarks/datasets.lock.json`).
- **Supports:**
  - temporal split: within two days;
  - calibration: yes;
  - grouped split and history: no;
  - evasion: on amount only;
  - the common schema: amount percentile only.

### 2.3 IEEE-CIS Fraud Detection (Kaggle competition, Vesta)

- **Provenance.** Real e-commerce transactions from Vesta Corporation; IEEE Computational Intelligence Society
  competition, 2019.
- **Nature.** Real, with masked and engineered columns.
- **Size.**
  - Training transactions: 590,540 rows, 20,663 frauds (3.50%), per an OpenML mirror's statistics.
  - Test set: about 506,000 rows (**unverified**). Test labels were never released.
- **Time.** `TransactionDT` is a time delta from an undisclosed reference. It is probably in seconds and spans about
  six months (**unit unverified**).
- **Entities.** There is no customer id. Users approximate one heuristically, for example from card and address
  fields. Labels are propagated from a chargeback to linked transactions, which inflates random-split scores.
- **License and restrictions** ([rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules)):
  - non-commercial use only, including academic research;
  - no redistribution;
  - download requires accepting the rules.

  The OpenML and Hugging Face copies are third-party re-uploads that appear to conflict with the no-redistribution
  rule. This project does not use them.
- **Supports:**
  - temporal split: yes;
  - grouped split and history: approximately (heuristic ids, and history partly pre-built into the `C`/`D`/`V`
    columns);
  - calibration: yes;
  - the common schema: amount and an unknown-origin time of day.

  The registry entry `ieee_cis` reads `train_transaction.csv` once you place it in `data/benchmarks/ieee_cis/`.

### 2.4 Bank Account Fraud (BAF) suite, NeurIPS 2022 (Feedzai)

- **Provenance.** Generated with a CTGAN trained on a real, anonymised bank-account-opening dataset covering eight
  months. Before training, noise was added and age and income were bucketed. Generated rows matching real ones were
  removed ([datasheet](https://github.com/feedzai/bank-account-fraud/blob/main/documents/datasheet.pdf),
  [paper](https://arxiv.org/abs/2211.13358)).
- **Nature.** Synthetic, generated from real data. **These are account applications, not payment transactions.**
- **Size (measured, Base variant).**
  - 1,000,000 rows, 32 columns, 11,029 frauds (1.10%).
  - `month` runs 0-7. The fraud rate moves between 0.87% (month 2) and 1.47% (month 7), climbing through the last four months: a real temporal shift.
- **Known limitations.**
  - There is no amount, no time of day and no entity id, so only within-dataset experiments are meaningful.
  - Time resolution is monthly.
  - The datasheet license (CC BY-NC-ND 4.0) and the Kaggle license (CC BY-NC-SA 4.0) disagree. Both are
    non-commercial.
  - The OpenML copy used here (data id 46793, "BAF_base" v2) is a third-party mirror. Its license field holds an
    author's name rather than a license, and which Kaggle version it carries is **unverified**.
- **Download.** No credentials: `https://data.openml.org/datasets/0004/46793/dataset_46793.pq`. Size 69,498,475 bytes,
  SHA-256 `217e2fbd62a0f501c05ece5560841bdba6f4d7a3d302383c662c4d9efb22a872`.
- **Supports:**
  - temporal split by month: yes, with train months 0-3, validation 4, calibration 5 and test 6-7;
  - calibration: yes;
  - fairness work: yes (protected attributes exist, unused here);
  - transfer: no.

### 2.5 Fraud Detection Handbook simulator (ULB)

- **Provenance.** Le Borgne, Siblini, Lebichot and Bontempi, "Reproducible Machine Learning for Credit Card Fraud
  Detection - Practical Handbook", ULB, chapter 3
  ([simulated dataset](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/SimulatedDataset.html)).
  - Customers and terminals sit on a 100x100 plane.
  - Each customer has a mean amount ~U(5,100), a standard deviation of half that, and ~U(0,4) transactions per day.
  - A customer uses the terminals within radius 5; volumes are Poisson.
  - Times of day ~N(12:00, 20,000 s); amounts are normal.
  - Three fraud scenarios: amount > 220; two terminals compromised per day for 28 days; three customers compromised
    per day for 14 days, with one third of their transactions multiplied by 5.
  - The handbook's own run: 5,000 customers, 10,000 terminals, 183 days from 2018-04-01, 1,754,155 transactions,
    14,681 frauds (0.84%).
- **Nature.** Synthetic, from a simple documented generative model. Fraud is independent of time of day by
  construction.
- **How this project uses it.** `src/fraud_detection/benchmark/handbook.py` re-implements the documented process; it is
  original code written from the description, not a copy of the GPL code. With the handbook's parameters it produces
  1,793,204 transactions and 15,083 frauds (0.84%). This matches the handbook's statistics but is not byte-identical,
  because the random streams differ.
- **Why not the published files.** The handbook publishes the data as pandas pickles
  ([simulated-data-raw](https://github.com/Fraud-Detection-Handbook/simulated-data-raw), 183 files, about 107 MB).
  Unpickling a downloaded file can execute code, so this project regenerates the data instead.
- **License.** Handbook code GPL-3.0, prose CC BY-SA 4.0. The data repositories carry no license file.
- **Supports:**
  - temporal split with a label-feedback delay: yes, the handbook's own protocol uses a 7-day delay;
  - grouped split by customer or terminal: yes;
  - account history: yes;
  - calibration: yes;
  - the common schema: amount percentile, time of day (uninformative), and sender and receiver activity.

### 2.6 Other candidates (documented, not used)

Licences and sizes come from Kaggle's public dataset metadata (`https://www.kaggle.com/api/v1/datasets/view/<ref>`,
no account needed), from file listings fetched without downloading, or from the source named. The full survey,
with a capability matrix, is in `docs/dataset_research.md`.

| Dataset | Nature | Notes | Why not used |
|---|---|---|---|
| BankSim (Kaggle `ealaxi/banksim1`) | Synthetic (agent-based, aggregates from a Spanish bank) | 594,643 rows, 7,200 frauds (1.21%), 180 daily steps, customer and merchant ids. CC BY-NC-SA 4.0, 81,651,988 bytes. A Hugging Face copy ([LordNR/AMLGraphX-Banksim](https://huggingface.co/datasets/LordNR/AMLGraphX-Banksim), 13.7 MB zip) holds two CSVs whose sizes add up to exactly Kaggle's byte count (contents not checked) | Qualifies (open copy, licence allows non-commercial sharing, small); not added because at most two datasets were in scope |
| BitcoinHeist ([UCI 526](https://archive.ics.uci.edu/dataset/526/bitcoinheistransomwareaddressdataset), OpenML 42553) | Real (public Bitcoin graph, heuristic labels) | 2,916,697 address-days, 2009-2018, ransomware labels from three studies; "white" means not known to be ransomware and is capped at 1,000 addresses per day, so prevalence is set by sampling. CC BY 4.0, 110.7 MB zip | Qualifies; not added (two-dataset cap); ransomware, not payment fraud |
| Sparkov (Kaggle `kartik2112/fraud-detection`) | Synthetic (Sparkov generator, MIT; Faker profiles) | 1,000 customers, 800 merchants, 2019-01-01 to 2020-12-31, card and merchant ids, fake PII. CC0, 501,592,535 bytes on Kaggle; about 1.85M rows (**unverified**). Hugging Face copies exist but none was checked against Kaggle | Over 200 MB; adds another easy synthetic generator |
| IBM TabFormer card transactions ([repo](https://github.com/IBM/TabFormer)) | Synthetic (multi-agent world) | 24M transactions, 2,000 synthetic users. Apache 2.0. `transactions.tgz` is 278,576,638 bytes in Git LFS (pointer file read); Kaggle copy 2.35 GB | Over 200 MB |
| IBM AMLworld (Kaggle `ealtman2019/ibm-transactions-for-anti-money-laundering-aml`; [paper](https://arxiv.org/abs/2306.16424)) | Synthetic (agent-based, calibrated) | Six sets, 5M to 180M transactions, laundering 1 in 807 to 1 in 1,948; complete labels; 60/20/20 chronological split recommended. Kaggle notes transactions after the stated period are all laundering. CDLA-Sharing-1.0, 41.6 GB in total | Kaggle account; smallest set is about 5M rows; money laundering, not fraud |
| SAML-D (Kaggle `berkanoztas/synthetic-transaction-monitoring-dataset-aml`) | Synthetic (typology generator) | 9,504,852 transactions, 0.1039% suspicious, 28 typologies. CC BY-NC-SA 4.0, 996 MB | Kaggle account; over 200 MB; AML |
| Elliptic++ ([git-disl/EllipticPlusPlus](https://github.com/git-disl/EllipticPlusPlus)) | Real, anonymized | Elliptic's transactions plus 822,942 wallet addresses and their interactions | No licence file; data on Google Drive |
| YelpChi and Amazon fraud graphs (CARE-GNN, DGL) | Real reviews and users | YelpChi: 45,954 reviews, 14.5% filtered by Yelp. Amazon: 11,944 users, 6.9% labelled fraudulent from helpful-vote ratios (threshold **unverified**) | Review spam with heuristic labels, not payments; licence of the data unclear |
| Vehicle insurance claims (Kaggle `shivamb/vehicle-claim-fraud-detection`) | Unknown | Vehicle, policy and accident fields with the label `FraudFound_P`; CC0 claimed by the uploader, who does not say where the data comes from (believed to be Angoss KnowledgeSEEKER sample data, **unverified**). 3.6 MB | Provenance unclear; insurance claims |
| E-commerce fraud (Kaggle `vbinh002/fraud-ecommerce`) | Unknown | No description on Kaggle; sign-up and purchase times, user, device and IP columns (**unverified**). Licence "Unknown". 21 MB | No licence; unknown origin |
| CaixaBank INFINITECH express loans ([Zenodo 7418458](https://zenodo.org/records/7418458)) | Synthetic from real loans | CC BY 4.0, 7.6 MB, no login | Loans, not payments; schema not inspected |
| OpenML 45955 `card_transdata`, Zenodo IBT-FD | Unknown | Minimal provenance | Excluded for weak provenance |

### 2.7 Elliptic Bitcoin transaction graph (Kaggle `ellipticco/elliptic-data-set`; PyG copy)

- **Provenance.** Weber, Domeniconi, Chen, Weidele, Bellei, Robinson and Leiserson, "Anti-Money Laundering in Bitcoin:
  Experimenting with Graph Convolutional Networks for Financial Forensics", KDD 2019 Workshop on Anomaly Detection in
  Finance ([arXiv:1908.02591](https://arxiv.org/abs/1908.02591)). Published by Elliptic on
  [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) on 2019-07-31.
- **Nature.** Real, anonymized. The transactions are real Bitcoin transactions. The features are undocumented "due
  to intellectual property issues" and appear standardised, and the transaction ids are anonymised.
- **Labels.** The labels are not confirmed fraud.
  - A transaction is *illicit* if the entity that created it belongs to an illicit category (scams, malware,
    terrorist organisations, ransomware, Ponzi schemes).
  - It is *licit* if that entity belongs to a licit category (exchanges, wallet providers, miners, licit services).
  - The attribution comes from "a heuristics-based reasoning process" (paper); mixers are ignored.
- **Size (measured).**
  - 203,769 transactions, each a row of 167 columns: id, time step, 93 local features, 72 aggregated features.
  - 234,355 directed edges.
  - 4,545 illicit, 42,019 licit and 157,205 unknown (77%). Among the labelled rows the illicit share is 9.8%.
  - 49 time steps, with 1,089 to 7,880 transactions per step.
- **Time.** Time steps 1-49 are "evenly spaced with an interval of about two weeks". Each is one connected component
  of transactions that appeared on the blockchain within less than three hours. No edge connects two time steps. The
  loader maps step s to `event_time` = (s - 1) x 14 days; only the order matters.
- **Features and leakage.**
  - The published local features include the time step. The loader keeps it out of the features (absolute time, audit
    AUD-07); Weber et al. used it.
  - The 72 aggregated features summarise one-hop backward and forward neighbours (maximum, minimum, standard
    deviation, correlation).
  - Forward neighbours spend this transaction's outputs later, so those aggregates do not exist when the transaction
    is broadcast. Which columns are forward aggregates is undocumented.
- **Known shift.** A dark market shut down at time step 43. After it, every method in the paper failed to detect new
  illicit transactions, including a random forest retrained at every step.
- **License.** CC BY-NC-ND 4.0 (Kaggle listing): non-commercial use with attribution; unmodified copies may be
  shared; adapted versions may not be distributed. This project downloads it for local, non-commercial research and
  commits only aggregate results, never rows.
- **Download (registry entry `elliptic`).** No credentials: three archives from PyG's dataset host
  (`https://data.pyg.org/datasets/elliptic/`), 150,601,883 + 925,698 + 1,690,631 bytes, SHA-256 in
  `benchmarks/datasets.lock.json`. The loader streams the CSVs from the archives without extracting them.
- **Why the copy is believed verbatim.**
  - The archives' members add up to 697,459,499 bytes, exactly the size Kaggle's metadata gives.
  - The members are dated 2019-07-31, the Kaggle release date.
  - Each member is byte-identical to two independent Hugging Face uploads (SuodhanJ6/elliptic_txs_*,
    yhoma/elliptic-bitcoin-dataset). The features CSV's SHA-256 is
    `fd7f83573443c9e302e371d3f110e3b6224160f5d1ed8a287757936127800ff0`; the small files match by blob SHA-1.
  - Node, edge and class counts equal the Kaggle description.
- **Supports:**
  - temporal split: yes, 49 steps with a documented shift;
  - grouped split and account history: no (no entity ids; there are transaction-to-transaction edges);
  - calibration: yes;
  - evasion: no (the features are undocumented);
  - the common schema: nothing (no amount, no time of day, no entity ids), so it is excluded from cross-dataset
    transfer.

## 3. What the benchmark can and cannot conclude

- **Two datasets here are real, both anonymized.**
  - `ulb_creditcard` is anonymized by a whole-dataset PCA, covers two days and has no entity ids. It can test whether
    ranking, calibration and abstention conclusions survive on real transactions. It cannot test account history,
    entity leakage or long-range drift.
  - `elliptic` adds about two years of real Bitcoin transactions in 49 steps, with a documented shift (time step 43).
    It is the first real dataset here that can test long-range temporal claims. Its labels attribute transactions to
    illicit entities, which is not payment fraud, its features are undocumented, and it has no entity ids or amounts.
- **BAF** is synthetic but fitted to real data, and has a genuine eight-month shift in fraud rate. It tests whether
  conclusions survive a different domain and a real temporal shift, but not anything about payments.
- **The two simulators** differ completely in how fraud is generated (balance arithmetic and mule accounts against
  amount thresholds and compromised terminals and customers). Agreement between them is weak evidence; disagreement
  is strong evidence that a conclusion depends on the generator.
- **PaySim** (`paysim_mirror`) is the simulator this project's generator imitates. With the same schema it tests
  directly whether the generator stands in for PaySim; it is still synthetic, so it says nothing about real fraud.
- **IEEE-CIS** would add real e-commerce data with six months of time. It needs a Kaggle account and the competition
  rules accepted; the benchmark records it as unavailable and produces no numbers for it until the file is placed
  locally.

## 4. Reproducing the data

```bash
uv run fraud-benchmark download
```

```bash
uv run fraud-benchmark list
```

The first command fetches the open datasets into `data/benchmarks/<key>/` and checks them against
`benchmarks/datasets.lock.json`; a changed upstream file stops the benchmark. The generated datasets are rebuilt from
the seeds in `benchmarks/configs/benchmark.toml`. Data files are never committed.

Without arguments, `download` now also fetches `elliptic` (153.2 MB in three archives) and `paysim_mirror`
(185.4 MB). To fetch only some datasets, name them:

```bash
uv run fraud-benchmark download ulb_creditcard baf_base
```

The provenance checks for the two copies need no project code:

```bash
python3 -I scripts/sprint/a16-datasets/verify_provenance.py
```
