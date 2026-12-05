# Model Card

## Purpose

This project compares two ways to estimate loan default risk. The logistic regression is
the candidate for use because its result can be traced back to clear input factors. The
LightGBM model is a benchmark that shows what a more complex model can achieve on the
same historical data, and is not itself a deployment candidate.

These results are historical, from loans issued through mid-2016. They do not show how
either model would perform on current applications.

## Test Performance (2016, held out from all fitting and tuning)

| model | Test AUC | Test KS | Test Brier |
| --- | --- | --- | --- |
| lightgbm | 0.7155 (0.7128 to 0.7184) | 0.3160 (0.3108 to 0.3215) | 0.1110 (0.1100 to 0.1120) |
| logistic_regression | 0.7102 (0.7074 to 0.7131) | 0.3071 (0.3020 to 0.3132) | 0.1115 (0.1105 to 0.1125) |

LightGBM separates risk better on every metric, with a test-set edge of
0.0053 AUC (0.0043 to 0.0062), and its intervals
exclude zero on AUC, KS, and Brier alike (Notebook 8, Section 4). None of these gaps is
large enough to outweigh the logistic regression's interpretability advantage. On the
validation split the same comparison gave a gap of 0.0049 AUC (0.7098 for LightGBM on
all 103 features against 0.7049 for the logistic regression, `reports/metrics/gbm_comparison.csv`).

## Calibration

| model | mean predicted default rate | actual test default rate | buckets that underestimate (of 10) |
| --- | --- | --- | --- |
| logistic_regression | 11.26% | 13.74% | 8 |
| lightgbm | 10.72% | 13.74% | 10 |

Both models underestimate default risk across most of the test set: the logistic
regression's mean predicted rate is 11.3%
and LightGBM's is 10.7%, against an
actual test default rate of 13.7%. Underestimating risk is the non-conservative
direction for a lender: it approves borrowers who are riskier than their score suggests.
Overestimation would only decline more borrowers than necessary. A production use of
either model would need a compensating margin on top of the raw score, not just the
score itself. See Notebook 8, Section 5.

A bucket counts as underestimating when its mean predicted default rate is below the
lower end of the 95% bootstrap interval for its observed default rate.

## Candidate Model: Logistic Regression

- Inputs: 27 automatically grouped and screened WOE variables.
- Training settings: `{'l1_ratio': 0.0, 'C': 0.001}`.
- Why this is the candidate: each input has a coefficient that can be read on its own and
  turned into an adverse-action reason under ECOA. It is not yet approved for production
  credit decisions.

## Comparison Model: LightGBM

- Inputs: 103 raw candidate variables.
- Training settings: `{'learning_rate': 0.2, 'max_depth': 1, 'min_child_samples': 200, 'best_iteration': 618}`.
- Why this is not the candidate: it has no single coefficient per input, so a separate
  explanation method (Notebook 10) is needed for every individual prediction, and that
  explanation is a local approximation, not an exact account of the model's logic.

## Trade-Off

The project accepts a 0.0053 AUC gap, and the smaller but real KS and
Brier gaps alongside it, in exchange for a model whose coefficients can be read one at a
time. Fairness is checked separately in Notebook 9, for the logistic regression and for
LightGBM as a benchmark comparison.
