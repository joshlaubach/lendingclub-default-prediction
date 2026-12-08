# Consumer Credit Default Prediction

This project estimates the probability that a personal loan charges off within 24
months of issue, using only what an applicant supplies before underwriting. It uses
historical LendingClub data to show how a lender could build, test, explain and
monitor a credit-risk model. The raw file holds 2,260,668 accepted loans issued 2007
to 2018. The 1,116,432 issued 2007 to June 2016 that are old enough to label form the
training, validation and primary test sets (`reports/metrics/m2/population_counts.csv`).
The 202,666 loans of July to December 2016 form a secondary test block with less
mature labels.

The deployed model is `pd-app-v1`: a 12-input weight-of-evidence (WOE) logistic
regression, served from a JSON artifact. It is a research model and a technical
deployment candidate. It is not approved for lending decisions, and its results on
2016 loans say nothing about how it would perform on applications today.

## Results

All test numbers come from one scoring of the frozen model on each 2016 block
(`reports/metrics/m2/test/`). Intervals are 95% bootstrap intervals (1,000 resamples).

| Model | Inputs | Primary test AUC (Jan to Jun 2016) | Secondary test AUC (Jul to Dec 2016) |
|---|---|---|---|
| `pd-app-v1` (deployed) | 12 application inputs | 0.6692 (0.6662 to 0.6723) | 0.6516 |
| Grade only | LendingClub `grade` | 0.6879 (0.6849 to 0.6907) | 0.6607 |
| Sub-grade and interest rate | `sub_grade`, `int_rate` | 0.6942 (0.6911 to 0.6971) | 0.6672 |
| Pricing-aware LR | application inputs plus underwriting outputs | 0.7108 (0.7079 to 0.7136) | 0.6865 |
| Application-time LightGBM (exploratory challenger, not deployed) | all application inputs | 0.7033 (0.7004 to 0.7062) | 0.6876 |
| FICO only | `fico_score` | 0.5963 (0.5932 to 0.5994) | 0.5831 |

Sources: `metrics_primary.csv`, `metrics_secondary.csv`, `metric_intervals_primary.csv`.

What these numbers say:

1. LendingClub's grade separates risk better than `pd-app-v1` does (by 0.0187 AUC on
   the primary block, interval 0.0160 to 0.0215, `paired_differences_primary.csv`).
   That is expected. The grade is the output of LendingClub's underwriting, which saw
   the full credit report; `pd-app-v1` sees 12 form fields.
2. The model adds information the grade does not hold. A logistic regression on one-hot
   `sub_grade` reaches 0.6972 AUC on the primary block, and adding `pd-app-v1`'s logit
   raises it to 0.7046: a gain of 0.0073 (0.0063 to 0.0083). On the secondary block the
   gain is 0.0108 (0.0093 to 0.0121). Both combiners were fitted on 2015 and applied
   unchanged (`incremental_primary.csv`, `incremental_secondary.csv`, ADR-010). The
   interval excludes zero, so the gain is not noise, but it is small, and whether it is
   worth anything commercially depends on volumes and margins this project does not
   model.
3. The interpretable 12-input model gives up 0.034 AUC to the application-time LightGBM
   on the primary block (`paired_differences_primary.csv`). ADR-011 records why that
   cost was accepted.
4. The model under-predicts default on both test blocks. Mean predicted PD is 12.75%
   against an observed 13.74% on the primary block (0.99 percentage points low), and
   12.59% against 13.54% on the secondary block (0.95 points low) (`metrics_primary.csv`, `metrics_secondary.csv`). Observed default
   exceeds prediction in 9 of 10 deciles on the primary block, by at most 2.2 points
   (`calibration_deciles_primary.csv`). The calibrator was fitted on 2015, when the
   default rate was 13.38%, so a rise in default between years shows up as
   under-prediction.
5. PSI of the predicted PD against 2015 is 0.009 on the primary block and 0.018 on the
   secondary block, far below the 0.25 alert level (`psi_primary.csv`,
   `psi_secondary.csv`).

## Why grade, sub-grade and interest rate are not inputs

The model is meant to score an application before LendingClub's underwriting runs
(ADR-001). `grade`, `sub_grade`, `int_rate`, `installment`, the funded amounts and
`verification_status` are outputs of that underwriting, so they do not exist yet at
that point. `int_rate` can also be rebuilt from `installment`, `funded_amnt` and `term`,
so those are excluded as well. The full list, with a reason for each column, is in
`config/config.yaml` under `application_model`, and a test checks it. The underwriting
outputs appear only in the benchmarks above.

## The model

- **Inputs (12):** FICO score (midpoint of the reported range), annual income, DTI,
  loan amount, revolving utilization, inquiries in the last 6 months, length of credit
  history, delinquencies in the last 2 years, accounts opened in the last 24 months,
  term, purpose and employment length. The set was fixed in advance for being
  explainable on a short form (ADR-009). `home_ownership` was left out: it raised 2015
  AUC by 0.004 and lowered renters' adverse impact ratio below the four-fifths guideline
  at a 70% approval rate (ADR-011).
- **Fit:** each input is binned and WOE-encoded, then an L2 logistic regression
  (lbfgs, C = 0.1, chosen by 2015 validation AUC) is fitted on 405,287 loans issued
  July 2012 to December 2014.
- **Calibration:** an intercept shift fitted on 2015. It was chosen over no calibration
  and Platt scaling by log loss on the second half of 2015 (`calibration_choice.csv`).
- **Serving:** `models/pd-app-v1/artifact.json` holds the bin edges, WOE values,
  coefficients and calibration. `src/serving/scorer.py` scores it with numpy only,
  after checking its SHA-256 against `manifest.json`. On 20,000 validation rows it
  matches scikit-learn to 1.7e-16 (`reports/metrics/m2/parity.json`).
- **Reason codes:** each input's contribution to the log-odds is
  `coefficient * (WOE - average WOE)`. The batch scorer lists the three inputs that
  raised an applicant's estimate most. These are illustrative and have not had the
  legal review that adverse action notices need.

The model card is [MODEL_CARD.md](MODEL_CARD.md). Decisions and their reasons are in
[docs/DECISIONS.md](docs/DECISIONS.md).

## How the study is designed

- **Target.** A labeled loan is bad (1) if its status is Charged Off or Default and it
  either never made a payment or made its last payment within 24 months of issue. It is
  good (0) if its status is Fully Paid, Current, In Grace Period or Late, or if it
  charged off later than that. The data has no charge-off date, so the last payment
  date stands in for it. A charged-off loan keeps its bad label even when the borrower
  later settled the balance. A production version would use dated performance records.
- **Maturity.** A loan is labeled only once 30 months (the 24-month window plus a
  6-month buffer for charge-offs to be recorded) have passed by the data cutoff,
  2018-12-31. Younger loans are held out as unresolved, not counted as good. The 2,749
  loans with the old "Does not meet the credit policy" statuses are old enough but are
  left unlabeled.
- **Leakage.** 38 columns known only after funding (payments, recoveries, hardship and
  settlement fields, later credit pulls) are removed before any modeling
  (`reports/leakage_audit.md`).
- **Time-based splits.** Train 2007 to 2014 (the deployed model uses July 2012 onward),
  validation 2015, primary test January to June 2016, secondary test July to December
  2016. The secondary block uses a 0-month maturity buffer, because a 6-month buffer
  would run past the data cutoff, so its labels are less mature (ADR-007).
- **Test discipline.** Every selection, tuning and calibration choice used 2015.
  `src/pipeline/evaluate_test.py` scored each test block once, after the model was
  frozen, and logged the attempt in `reports/metrics/m2/test/attempt_log.csv`. Earlier
  versions of the project had been scored on the primary block before M2, so that block
  is not untouched (ADR-007, ADR-010).
- **Fairness screening.** Adverse impact ratios by housing status and Census region at
  hypothetical approval rates of 70%, 80% and 90%. On the primary test block the lowest
  ratio is 0.891 (renters at a 70% approval rate) and no group falls below the
  four-fifths guideline (`m2/test/fairness_primary.csv`). This is a screen on proxies,
  not a fair-lending test: the data has no protected-class fields.
- **Accepted loans only.** The model learns from loans LendingClub approved, so its PD
  is conditional on approval under LendingClub's historical policy. No reject inference
  is attempted (ADR-008).

## The notebooks and the origination-time benchmark

Notebooks 1 to 5 build the data, labels, causal analysis and WOE binning the whole
project uses. Notebooks 6 to 12 predate M2. They fit, evaluate, explain and score the
**origination-time benchmark** `models/lr_model_v1.pkl`, a 27-input logistic regression
that uses `grade`, `sub_grade`, `int_rate` and `verification_status`, and a LightGBM
comparison. Their reports (`reports/model_card.md`, `reports/fairness_report.md`,
`reports/adverse_action_samples.md`, `reports/deployment.md`,
`reports/sample_summaries.md`) are labeled as benchmark reports. Their numbers are not
evidence about `pd-app-v1`.

| # | Notebook | Question answered |
|---|---|---|
| 1 | `01_eda.ipynb` | What does the historical loan data look like? |
| 2 | `02_leakage_audit.ipynb` | Which fields are safe to use, and which loans have enough history? |
| 3 | `03_causal_dag.ipynb` | Which factors may be related to default? |
| 4 | `04_propensity_matching.ipynb` | How does debt burden relate to default after selected adjustments? |
| 5 | `05_woe_binning.ipynb` | How are model inputs grouped and screened? |
| 6 | `06_modeling_lr.ipynb` | The origination-time benchmark logistic regression |
| 7 | `07_modeling_gbm.ipynb` | How much does a LightGBM comparison add? |
| 8 | `08_evaluation.ipynb` | Benchmark accuracy and calibration on 2016 |
| 9 | `09_fairness.ipynb` | Benchmark fairness screen |
| 10 | `10_shap_explanations.ipynb` | Benchmark SHAP explanations and reason codes |
| 11 | `11_open_book_scoring.ipynb` | Benchmark risk for loans without final outcomes |
| 12 | `12_deployment_pipeline.ipynb` | Benchmark batch scoring, PSI and template summaries |

## Reproduce

Measured on one Windows 11 machine with Python 3.14.6. Times and memory are
approximate and depend on the machine.

### 1. Environment

```
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS or Linux
pip install -r requirements.txt
```

Work inside a git checkout of this repository: the M2 commands record the commit SHA in
their outputs.

### 2. Data

Download the accepted and rejected loan files from
[Lending Club Loan Data on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)
and save them as:

```
data/raw/accepted_loans.csv
data/raw/rejected_loans.csv
```

The folders `data/interim/`, `data/processed/`, `models/`, `reports/figures/` and
`reports/metrics/` are kept in git with `.gitkeep` files. Raw data and model files are
never committed.

### 3. Notebooks 1 to 12

Run them in order, each in a fresh kernel, from the `notebooks/` folder. Each reads
files the earlier ones write: Notebook 2 writes the splits to `data/processed/`,
Notebook 5 the WOE map and Notebook 6 the benchmark `lr_model_v1.pkl`. All twelve took
about 1 hour 40 minutes; Notebooks 4, 7 and 9 take 15 to 30 minutes each.

```
cd notebooks
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 01_eda.ipynb
```

Repeat for each notebook, 01 to 12.

### 4. The application-time model (M2)

From the project root, after Notebooks 1 to 6:

```
python -m src.pipeline.select run
python -m src.pipeline.select reject-compare
python -m src.pipeline.finalize
```

- `select run` fits every candidate and benchmark on 2007 to 2014 and writes the 2015
  validation comparison to `reports/metrics/m2/` (about 18 minutes; peak memory roughly
  6 to 9 GB). It caches the populations in `data/interim/m2/`. It also scores the
  benchmark `lr_model_v1.pkl` from Notebook 6 for one comparison row, and skips that row
  with a warning if the file is missing.
- `reject-compare` compares accepted and rejected applicants (about 2 minutes).
- `finalize` reads `final_model` in `config/config.yaml`, fits `pd-app-v1`, and writes
  `models/pd-app-v1/` (artifact, manifest and the frozen comparison models) and
  `reports/metrics/m2/final_model_summary.json` (about 5 minutes). It refuses to
  overwrite an existing model folder.

A rebuild gives the same coefficients, bins and calibration. The artifact's SHA-256
still changes, because its metadata records the build time and commit.

### 5. The frozen test evaluation

```
python -m src.pipeline.evaluate_test --artifact models/pd-app-v1 --confirm-frozen
```

This has been run once, and its results are in `reports/metrics/m2/test/`. Do not run
it again to look at results: CLAUDE.md section 3 allows one scoring of each test block.
A further run needs `--rerun-reason`, is logged in `attempt_log.csv`, and must be
recorded in `docs/DECISIONS.md`.

### 6. Score and monitor new loan files

```
python scripts/run_pipeline.py --input new_loans.csv --output scores.csv
python scripts/compute_psi.py --new_data new_loans.csv
```

Both use `pd-app-v1`. The input is a CSV in the LendingClub column format with at least
`fico_range_low`, `fico_range_high`, `annual_inc`, `dti`, `loan_amnt`, `revol_util`,
`inq_last_6mths`, `earliest_cr_line`, `issue_d`, `delinq_2yrs`, `acc_open_past_24mths`,
`term`, `purpose` and `emp_length`.

- `run_pipeline.py` writes `predicted_pd`, an illustrative `risk_tier` and `reason_1` to
  `reason_3`. The tier boundaries are in `config.yaml` under `scoring` and are not a
  real lending policy.
- `compute_psi.py` compares the new file's predicted PDs with those of the 2015
  validation loans (`data/processed/val.csv`, from Notebook 2) and reports an alert
  above 0.25. `--reference` compares with a different file.
- Both stop with a message for an empty file, missing columns, non-numeric or infinite
  numbers, impossible values (negative amounts or counts, a FICO score outside 300 to
  850) and dates not in `Mon-YYYY` form. Missing values are scored with the model's
  missing bin. Categories not seen in training and values outside the training range
  are scored and reported as warnings.

### 7. Tests

```
pytest tests/
```

The tests use synthetic data and need no raw files.

## Project structure

```
config/             Paths, date ranges, column rules, model selection rules, final model
data/               raw/ (LendingClub CSVs), interim/, processed/ (not committed)
notebooks/          Numbered analysis stages 01 to 12
src/data/           Loading, leakage audit, labels, splits, reject comparison
src/features/       Application features and WOE binning
src/models/         Training, calibration, metrics, benchmarks, incremental value
src/causal/         Exploratory DTI causal analysis (Notebooks 3 and 4)
src/fairness/       Adverse impact ratios
src/explainability/ SHAP and reason-code labels
src/monitoring/     PSI
src/pipeline/       M2 selection, finalize, test evaluation, batch scoring, summaries
src/serving/        JSON artifact export and the numpy scorer
src/visualization/  Charts
scripts/            Batch scoring and PSI command-line tools
tests/              Synthetic-data tests
models/             Model artifacts (not committed)
reports/            Reports, figures and metrics
docs/               Requirements, roadmap, decisions, audit, progress
```

## Data source and licence

The data is LendingClub's historical loan data as published on Kaggle
(`wordsforthewise/lending-club`). Its use is governed by the terms on that page; check
them before reusing the data. This repository does not redistribute it, and LendingClub
is not affiliated with this project. Files in `reports/` hold aggregate statistics and a
few example loans identified only by row position, with no borrower names or IDs.

The code is under the MIT licence (`LICENSE`), which does not cover the data.

## Limits

- Historical data only: loans issued 2007 to 2016, observed to the end of 2018. Nothing
  here measures performance on current applications or in another credit cycle.
- Accepted loans only, with no reject inference.
- The label uses the last payment date as a stand-in for the charge-off date.
- The model under-predicts default by 0.99 percentage points on the primary 2016 block.
- Fairness is screened on two proxies at hypothetical approval rates. It is not a
  fair-lending test, and no legal or compliance review has been done.
- Reason codes are illustrative, not adverse action notices.
- There is no decision service, approval policy, outcome monitoring or retraining
  process.

## Glossary

- **PD:** probability of default, the model's estimate of the chance a loan charges off.
- **DTI:** monthly debt payments divided by monthly income, in percent.
- **Leakage:** using information that is not available when the decision is made.
- **WOE:** weight of evidence, ln(share of goods / share of bads) in a bin, used as the
  numeric value of that bin.
- **IV:** information value, a screen for how well an input separates goods from bads.
- **AUC, KS:** measures of how well a model ranks riskier loans above safer ones.
- **Calibration:** whether predicted PDs match observed default rates.
- **PSI:** population stability index, how far a score distribution has moved from a
  reference.
- **Adverse impact ratio:** a group's approval rate divided by the highest group's.
  Below 0.8 fails the four-fifths guideline.
