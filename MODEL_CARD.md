# Model Card: pd-app-v1

This card replaces `reports/model_card.md`, which now describes only the origination-time
benchmark from Notebooks 6 to 8. Every number below comes from a file in
`reports/metrics/m2/`, named next to it. Test numbers come from the single frozen
evaluation of 2026-12-05 (`test/attempt_log.csv`).

## 1. Purpose and status

- **Estimates:** the probability that a personal loan charges off within 24 months of
  issue, or never makes a payment, from information the applicant supplies before
  underwriting (ADR-001).
- **Status:** a research model and a technical deployment candidate. It is not approved
  for lending decisions. No model risk, fair-lending, legal or compliance review has been
  done.
- **Population:** LendingClub loans that were approved and funded. The PD is conditional
  on approval under LendingClub's historical policy (ADR-008). Applicants unlike past
  approvals are outside the data the model learned from.
- **Not for:** automated approval or decline, pricing, adverse action notices, or any
  use on current applications without revalidation.

## 2. Data and label

| Item | Value | Source |
|---|---|---|
| Training loans | 405,287, issued July 2012 to December 2014 | `final_model_summary.json` |
| Training default rate | 11.47% | `final_model_summary.json` |
| Validation loans (2015) | 421,095, default rate 13.38% | `final_model_summary.json` |
| Primary test (Jan to Jun 2016) | 231,741, default rate 13.74% | `test/test_evaluation.json` |
| Secondary test (Jul to Dec 2016) | 202,666, default rate 13.54% | `test/test_evaluation.json` |

Label: 1 if the status is Charged Off or Default and the loan never paid or made its last
payment within 24 months of issue; 0 if Fully Paid, Current, In Grace Period or Late, or
charged off after that. The last payment date stands in for the charge-off date, which
the data does not have. Loans are labeled only after 30 months (24 plus a 6-month
buffer) have passed by 2018-12-31. The secondary block uses a 0-month buffer, so some of
its loans may yet charge off within the window and its labels are less mature (ADR-007).
Loans that settled after charge-off keep their bad label.

## 3. Inputs

Twelve inputs, fixed in advance (ADR-009): `fico_score` (midpoint of `fico_range_low`
and `fico_range_high`), `annual_inc`, `dti`, `loan_amnt`, `revol_util`, `inq_last_6mths`,
`credit_history_months` (months from `earliest_cr_line` to issue), `delinq_2yrs`,
`acc_open_past_24mths`, `term`, `purpose`, `emp_length`.

Excluded on purpose:

- LendingClub underwriting outputs: `grade`, `sub_grade`, `int_rate`, `installment`,
  `funded_amnt`, `funded_amnt_inv`, `verification_status` and others listed in
  `config/config.yaml` (`application_model`). They do not exist before underwriting,
  and `int_rate` can be rebuilt from `installment`, `funded_amnt` and `term`.
- `addr_state` and `zip_code`: geographic fairness proxies.
- `home_ownership`: on 2015 it added 0.0041 AUC (0.6741 against 0.6700,
  `candidates_validation.csv`) and, at a 70% approval rate, put renters' adverse impact
  ratio at 0.745, below the four-fifths guideline (`fairness.csv`, ADR-011).

## 4. Method

- WOE binning of each input (10 initial bins, at least 5% of loans per bin), then an L2
  logistic regression (lbfgs, unpenalized intercept). C = 0.1 had the best 2015 AUC in a
  grid from 1e-5 to 10 (`lr_grids.csv`). All 12 coefficients are negative on WOE, the
  expected sign (`coefficients.csv`).
- Training window: 2012-07 was chosen over 2007-06 because the 2015 AUC difference had an
  interval that included zero (+0.00004, -0.00023 to +0.00030), and the rule then takes
  the later window (`window_comparison.csv`, ADR-010).
- Calibration: intercept shift (+0.1494 on the logit), fitted on 2015. On the second half
  of 2015 it lowered log loss by 0.0014 against no calibration; Platt scaling did not
  improve on it by more than the 0.0001 tolerance (`calibration_choice.csv`).
- Serving: a JSON artifact scored with numpy (`src/serving/scorer.py`) after a SHA-256
  check against the manifest. Parity with scikit-learn on 20,000 validation rows:
  maximum difference 1.7e-16 (`parity.json`).

## 5. Performance

| Metric | Validation 2015 | Primary test | Secondary test |
|---|---|---|---|
| ROC-AUC | 0.6700 | 0.6692 (0.6662 to 0.6723) | 0.6516 |
| KS | 0.2456 | 0.2434 (0.2383 to 0.2494) | 0.2174 |
| PR-AUC | 0.2298 | 0.2360 | 0.2188 |
| Brier | 0.1109 | 0.1135 (0.1125 to 0.1144) | 0.1131 |
| Mean predicted PD | 13.38% | 12.75% | 12.59% |
| Observed default rate | 13.38% | 13.74% | 13.54% |
| Calibration slope | 1.05 | 1.05 | 0.97 |

Sources: `final_model_summary.json`, `test/metrics_primary.csv`,
`test/metric_intervals_primary.csv`, `test/metrics_secondary.csv`. Validation numbers
are in-sample for the calibrator, which was fitted on 2015.

Comparison on the primary block (AUC differences, `test/paired_differences_primary.csv`):

| Against | pd-app-v1 minus comparison | 95% interval |
|---|---|---|
| Grade only (0.6879) | -0.0187 | -0.0215 to -0.0160 |
| Sub-grade and interest rate (0.6942) | -0.0249 | -0.0279 to -0.0222 |
| Pricing-aware LR (0.7108) | -0.0415 | -0.0437 to -0.0395 |
| Application-time LightGBM (0.7033) | -0.0340 | -0.0360 to -0.0322 |
| Compact with `home_ownership` (0.6740) | -0.0048 | -0.0054 to -0.0042 |
| FICO only (0.5963) | +0.0729 | +0.0699 to +0.0763 |

Incremental value over LendingClub's sub-grade (`test/incremental_*.csv`): a logistic
regression on one-hot `sub_grade`, with and without `pd-app-v1`'s logit as an extra term,
both fitted on 2015 and applied unchanged. Primary block: AUC 0.6972 to 0.7046, gain
0.0073 (0.0063 to 0.0083). Secondary block: 0.6696 to 0.6804, gain 0.0108 (0.0093 to
0.0121). The gain is reliably above zero and small. The likelihood-ratio statistics in
the same files refit on each block, so they show only that the term is not zero there.

## 6. Calibration

The model under-predicts on both test blocks: calibration-in-the-large is -0.0099
(primary, 12.75% predicted against 13.74% observed, 0.99 percentage points) and -0.0095
(secondary, 12.59% against 13.54%). Observed default exceeds the prediction in 9 of 10
deciles on the primary block and 10 of 10 on the secondary block, by at most 2.2 and 1.4
percentage points (`test/calibration_deciles_*.csv`). The calibrator was fitted on 2015
(13.38% default), and default was higher in 2016. A user of the PDs as levels, for
example for expected loss, would need to recalibrate on recent outcomes. Rankings are
not affected.

## 7. Fairness screen

Adverse impact ratio (a group's approval rate over the highest group's) under a
hypothetical rule that approves the lowest-PD 70%, 80% or 90% of loans. Groups: housing
status and Census region from `addr_state`. Only groups of at least 1,000 loans can be
the reference.

| Block | Lowest ratio, housing (renters) | Lowest ratio, region | Groups below 0.8 |
|---|---|---|---|
| Validation 2015 | 0.890 at 70% | 0.922 at 70% (Midwest) | none |
| Primary test | 0.891 at 70% | 0.924 at 70% | none |
| Secondary test | 0.905 at 70% | 0.923 at 70% | none |

Sources: `fairness.csv` (rows for `compact_no_home`), `test/fairness_primary.csv`,
`test/fairness_secondary.csv`. Renters default more often (16.7% against 11.9% for owners
and mortgage holders on the primary block), so some gap in approval rates follows from
the outcome. This is a screen on two proxies with made-up approval rules. The data has no
race, sex or age fields, so it cannot show the model is fair, and it is not a
fair-lending test.

## 8. Explainability

Each input's contribution to the log-odds is `coefficient * (WOE - training-mean WOE)`,
computed by `ArtifactScorer.contributions`. `scripts/run_pipeline.py` lists the three
inputs with the largest positive contribution as reason codes. They are faithful to the
model but are not adverse action reasons: those need wording and a reason mapping that
have had legal review.

## 9. Monitoring

PSI of the predicted PD against 2015: 0.0087 (primary) and 0.0177 (secondary). Input PSI
is below 0.05 for every input on both blocks; the largest is `loan_amnt` on the secondary
block, 0.0446 (`test/psi_*.csv`). `scripts/compute_psi.py` computes the score PSI for any
new file against 2015, with an alert above 0.25. Only inputs and scores are monitored:
the project receives no outcomes, so it cannot monitor accuracy.

## 10. Limitations

- Historical data (issued 2007 to 2016, observed to 2018). The results do not describe
  current applicants or another credit cycle.
- Accepted loans only; no reject inference.
- Label proxy: last payment date for charge-off date; settled charge-offs stay bad.
- Under-prediction of 0.99 percentage points on the primary 2016 block.
- The primary test block had been used to score earlier, different models before M2
  (ADR-007). No choice for this model used it.
- Validation is a single year; the bootstrap resamples loans independently and ignores
  correlation within a month.
- WOE bins are fixed at fit time. A shift in an input's relation to default would need a
  refit, and PSI does not detect such a shift.

## 11. Provenance

| Item | Value |
|---|---|
| Version | `pd-app-v1` (`config/config.yaml`, `final_model`) |
| Artifact SHA-256 scored in the test evaluation | `daee6bdf...32e1c` (`test/test_evaluation.json`) |
| Commit when fitted | `2bc8141` (`final_model_summary.json`) |
| Raw data SHA-256 | `3eae03c2...1f36a` (`final_model_summary.json`) |

`python -m src.pipeline.finalize` rebuilds the artifact with identical coefficients, bins
and calibration. Its SHA-256 differs, because the metadata records the build time and
commit.
