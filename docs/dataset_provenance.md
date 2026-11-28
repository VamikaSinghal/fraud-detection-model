# Dataset provenance

_Last checked 2026-11-27. Sources are linked inline. Statements marked **unverified** were reported by secondary
sources or could not be checked against a primary one. Being hosted on Kaggle, OpenML or GitHub says nothing about
whether data is real; each entry below states its nature from the original paper or page._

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
| Fraud patterns representative? | No evidence that they are. They copy the two PaySim artefacts the PaySim author warns about (balance arithmetic and destination balances), on purpose. |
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
- **Size.** One 493.5 MB CSV, 11 columns, scaled down to a quarter "just for Kaggle". About 6,362,620 rows and 8,213
  frauds (0.13%), all TRANSFER or CASH_OUT (**counts unverified**, from secondary sources such as
  [arXiv 2312.00586](https://arxiv.org/html/2312.00586v1)).
- **Time.** `step` is one hour; 744 steps, 30 days. The first two weeks are busier.
- **How fraud is injected.** Fraudulent agents take over customer accounts, transfer the balance out and cash it out.
  Detail is in the author's thesis (urn:nbn:se:bth-12932; **unverified**).
- **Known limitations.**
  - The Kaggle author warns that the four balance columns "must not be used", because detected frauds were cancelled.
  - Merchant destinations (`M...`) have empty balances.
  - "amount == oldbalanceOrg" separates fraud almost perfectly, which is leakage.
  - `isFlaggedFraud` follows a 200,000 rule that is not applied consistently.
  - Only about 0.15% of accounts appear more than once, so there is effectively no account history.
- **License.** CC BY-SA 4.0. **Download:** Kaggle account required; there is no official non-Kaggle copy.
  [EdgarLopezPhD/PaySim](https://github.com/EdgarLopezPhD/PaySim) (GPL-3.0) can regenerate data, but not
  byte-identical to the Kaggle file.
- **Supports:**
  - temporal split: weakly;
  - grouped split and account history: no;
  - calibration: yes;
  - evasion on amount and type: yes;
  - the common schema: amount and assumed hour.

  The registry entry `paysim` reads the CSV once you place it in `data/raw/`.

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

| Dataset | Nature | Notes | Why not used |
|---|---|---|---|
| Sparkov (Kaggle `kartik2112/fraud-detection`) | Synthetic (profile-based generator, MIT) | About 1.85M rows, real timestamps over 2019-2020, card and merchant ids, fake PII; fraud profiles are far faster and larger, so fraud is trivially separable (counts **unverified**) | Kaggle account required; adds another easy synthetic generator |
| BankSim (Kaggle `ealaxi/banksim1`) | Synthetic (agent-based, aggregates from a Spanish bank) | 594,643 rows, 7,200 frauds (1.21%), 180 daily steps, customer and merchant ids | Kaggle account required; CC BY-NC-SA 4.0 |
| IBM TabFormer card transactions ([repo](https://github.com/IBM/TabFormer)) | Synthetic (rule-based) | About 24M transactions, user and card ids, timestamps, MCC; user count and fraud rate **unverified** | Large Git LFS download; download path untested |
| CaixaBank INFINITECH express loans ([Zenodo 7418458](https://zenodo.org/records/7418458)) | Synthetic from real loans | CC BY 4.0, 7.6 MB, no login | Loans, not payments; schema not inspected |
| OpenML 45955 `card_transdata`, Zenodo IBT-FD | Unknown | Minimal provenance | Excluded for weak provenance |

## 3. What the benchmark can and cannot conclude

- **Only one dataset here is real**, `ulb_creditcard`, and it is anonymized by a whole-dataset PCA, covers two days
  and has no entity ids. It can test whether ranking, calibration and abstention conclusions survive on real
  transactions. It cannot test account history, entity leakage or long-range drift.
- **BAF** is synthetic but fitted to real data, and has a genuine eight-month shift in fraud rate. It tests whether
  conclusions survive a different domain and a real temporal shift, but not anything about payments.
- **The two simulators** differ completely in how fraud is generated (balance arithmetic and mule accounts against
  amount thresholds and compromised terminals and customers). Agreement between them is weak evidence; disagreement
  is strong evidence that a conclusion depends on the generator.
- **IEEE-CIS and PaySim** would add real e-commerce data with six months of time and the simulator the project was
  designed for. Both need a Kaggle account (IEEE-CIS also needs the competition rules accepted). The benchmark
  records them as unavailable and produces no numbers for them until the files are placed locally.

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
