# Consumer Credit Default Prediction

This project estimates the chance that a loan will default when the borrower
applies. It uses historical LendingClub loan data to demonstrate how a lender
could build, test, explain, and monitor a credit-risk model.

It is a research project and a deployment candidate, not an approved automated
lending decision system. The model needs further validation, fairness review,
and governance approval before it can be used to make real credit decisions.

## What This Project Does

- Uses only information intended to be available when a loan application is
  reviewed. It removes payment, collections, hardship, and settlement details
  that appear after a loan is funded.
- Holds out loans that do not yet have enough observed history instead of
  treating them as successful loans.
- Trains on older loans and tests on later loans. This better reflects how a
  model is used in practice than randomly mixing old and new loans.
- Compares a simple, explainable model with a more complex model that may find
  additional patterns. The simpler model is the deployment candidate.
- Checks for differences in results across geographic regions and housing
  status. These checks identify possible fairness concerns. They do not prove
  that the model is fair.
- Produces standard model reports, reason codes, and change-monitoring outputs.

## Important Limits

- The historical test set contains loans issued from January to June 2016. It
  does not show how well the model would work for applications in 2026.
- The default label marks a loan as bad when it charged off within 24 months of
  issue, or when it charged off without ever making a payment. The raw data has
  no charge-off date, so the date of the last payment
  stands in for it. A production version should use dated performance records
  to measure default at the exact 24-month deadline for every loan.
- The primary test set covers loans issued from January to June 2016. Loans
  issued from July to December 2016 form a secondary test block. Their labels
  use no maturity buffer, because a 6-month buffer would push them past the
  data cutoff, so the block carries more label bias (ADR-007 in
  `docs/DECISIONS.md`).
- The fairness report identifies a potential concern for renters under its
  example approval rule. That result needs formal review before any release.
- The project can score files in batches. It does not include a production
  decision service, approval policy, or automated retraining process.

## How The Historical Study Is Designed

- **Observation period:** A loan is eligible for the historical analysis only
  after at least 30 months have passed since its issue date: the 24-month
  window plus a 6-month buffer for charge-offs to be recorded. More recent loans
  are kept as an unresolved portfolio, rather than marked as non-defaults.
- **Time-based split:** The model learns from 2007 to 2014 loans, is checked on
  2015 loans, and is tested on 2016 loans. This avoids random mixing of credit
  conditions from different years.
- **Automatic grouping:** The project groups numeric values into data-driven
  ranges so the simple model can use them consistently. It does not hand-pick
  score ranges for the model.
- **Cause-and-effect research:** Separate notebooks explore whether debt burden
  may affect default after accounting for selected related factors. This work
  is exploratory. It does not prove that any model feature causes default.
- **Two models:** Logistic Regression is the explainable candidate. LightGBM is
  a comparison model used to estimate the performance available from a more
  complex method.

## Project Structure

```
config/                 Paths, date ranges, field rules, and monitoring settings
data/
  raw/                  Original LendingClub CSVs (not committed)
  interim/              Intermediate files and unresolved-loan data
  processed/            Train, validation, and test datasets
notebooks/              Numbered analysis stages
src/
  data/                 Data loading, field review, labels, and time splits
  causal/               Exploratory cause-and-effect analysis
  features/             Automatic variable grouping and feature screening
  models/               Model training and evaluation
  explainability/       Reason-code generation
  fairness/             Fair-treatment screening
  monitoring/           Population-change monitoring
  pipeline/             Batch scoring and borrower summaries
tests/                  Automated checks
models/                 Serialized model artifacts (not committed)
reports/                Reports, figures, metrics, and scoring outputs
scripts/                Command-line entry points
```

## Notebooks

| # | Notebook | Question answered |
|---|---|---|
| 1 | `01_eda.ipynb` | What does the historical loan data look like? |
| 2 | `02_leakage_audit.ipynb` | Which fields are safe to use, and which loans have enough history? |
| 3 | `03_causal_dag.ipynb` | Which factors may be related to default? |
| 4 | `04_propensity_matching.ipynb` | How does debt burden relate to default after selected adjustments? |
| 5 | `05_woe_binning.ipynb` | How are model inputs grouped and screened? |
| 6 | `06_modeling_lr.ipynb` | How does the explainable candidate model perform? |
| 7 | `07_modeling_gbm.ipynb` | How much performance does a complex comparison model add? |
| 8 | `08_evaluation.ipynb` | How accurate and well calibrated are the models? |
| 9 | `09_fairness.ipynb` | Are there potential differences across proxy groups? |
| 10 | `10_shap_explanations.ipynb` | Which factors most affect an individual risk estimate? |
| 11 | `11_open_book_scoring.ipynb` | What does risk look like for loans without final outcomes? |
| 12 | `12_deployment_pipeline.ipynb` | How would batch scoring and monitoring work? |

## Plain-Language Glossary

- **Default probability (PD):** The model's estimate of the chance that a loan
  will default.
- **Debt-to-income ratio (DTI):** A borrower's monthly debt compared with
  income.
- **FICO score:** A commonly used credit score.
- **Leakage:** Using information that was not available when the lending
  decision was made. Leakage can make a model look better than it really is.
- **Weight of Evidence (WOE):** A way to convert a value range or category into
  a number that a simple credit model can use.
- **Information Value (IV):** A measure used to screen for inputs that may help
  separate higher- and lower-risk loans.
- **Calibration:** Whether predicted risk matches what happens over time. For
  example, loans predicted to have 5% default risk should default about 5% of
  the time over a comparable period.
- **Population Stability Index (PSI):** A measure of how much the mix of new
  applications differs from the mix used to train the model.
- **AUC and KS:** Measures of how well a model separates higher-risk and
  lower-risk loans. Higher values generally mean better separation.
- **Fairness proxy:** A field that is not a protected characteristic itself but
  may be related to one, such as geography or housing status.
- **Adverse action notice:** A notice explaining the main reasons for an
  unfavorable credit decision.
- **ECOA:** The Equal Credit Opportunity Act, a United States law that prohibits
  discrimination in credit decisions.

## Dataset

This project uses historical LendingClub accepted and rejected loan data.

- [Lending Club Loan Data on Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

Download the accepted and rejected loan files and place them in `data/raw/`:

```
data/raw/accepted_loans.csv
data/raw/rejected_loans.csv
```

The paths are configured in [config/config.yaml](config/config.yaml). The raw
files are excluded from version control because they are large and subject to
data-licensing terms.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The borrower-summary fallback can use an Anthropic API key. Copy `.env.example`
to `.env` and set `ANTHROPIC_API_KEY` only when you want to use that optional
fallback. Template-based summaries work without an API key.

## Running The Project

Run notebooks 1 through 12 in order. Each notebook reads output from an
earlier stage. Once model artifacts exist, score a new loan file directly:

```
python scripts/run_pipeline.py --input new_loans.csv --output scores.csv
python scripts/compute_psi.py --new_data new_loans.csv
```

## Tests

```
pytest tests/
```
