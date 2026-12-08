# Adverse-Action Reason Codes: Origination-Time Benchmark

> **Origination-time benchmark.** This report is written by Notebook 10. It describes the legacy logistic regression `models/lr_model_v1.pkl`, whose 27 inputs include LendingClub's `grade`, `sub_grade`, `int_rate` and `verification_status`. It is not the application-time model `pd-app-v1`; for that model see `MODEL_CARD.md`.

## Purpose and Limit

This report illustrates the reason-code mechanism a logistic regression can use for
ECOA adverse-action notices. It is a methodology demonstration on historical test
loans, not real notices sent to real borrowers, and not an approved production process.

Every reason code comes from a loan's SHAP values: the exact, additive decomposition of
that loan's predicted log-odds of default into a contribution from each of the 27 WOE
features (Notebook 10, Section 1.1). Only features that pushed the prediction toward
higher risk are listed, largest contribution first, deduplicated by label so the two FICO
columns never appear as two separate reasons for the same thing.

## How Often Each Feature Is a Reason

Across all 231,741 test loans, every one gets at least one reason code; none
falls back to "no single factor stood out."

| feature | share of loans |
| --- | --- |
| grade_woe | 49.6% |
| annual_inc_woe | 46.7% |
| int_rate_woe | 43.5% |
| acc_open_past_24mths_woe | 43.2% |
| dti_woe | 37.9% |
| home_ownership_woe | 32.9% |
| mo_sin_old_rev_tl_op_woe | 25.1% |
| num_tl_op_past_12m_woe | 25.0% |
| mths_since_recent_bc_woe | 22.1% |
| verification_status_woe | 21.7% |

`debt-to-income ratio` and `home ownership status` are both common reasons and both carry
caveats beyond this report. Notebook 4 could not rule out a moderate unmeasured
confounder for debt-to-income, so a SHAP-based reason there describes the model's
reliance on the input, not a causal claim about what changing it would do. Notebook 9
found that renters are approved at a meaningfully lower rate than owners and
mortgage-holders under a hypothetical policy, and traced part of that gap to
`home_ownership_woe` being a real, sizeable model input.

## Example Notices

Twelve loans spread across the predicted-risk range, from Notebook 10, Section 6:

| loan | predicted_pd | decision | notice |
| --- | --- | --- | --- |
| 148383 | 3.0% | approved | (1) total revolving credit limit; (2) income verification status; (3) credit sub-grade; (4) annual income; (5) time since most recent revolving account opened. |
| 149401 | 4.0% | approved | (1) annual income; (2) age of the oldest revolving account; (3) available bankcard credit; (4) credit sub-grade; (5) number of mortgage accounts. |
| 193907 | 5.1% | approved | (1) credit score; (2) age of the oldest revolving account; (3) number of mortgage accounts; (4) share of bankcards over 75% utilization; (5) time since most recent credit inquiry. |
| 149307 | 6.3% | approved | (1) debt-to-income ratio; (2) available bankcard credit; (3) income verification status; (4) share of bankcards over 75% utilization; (5) time since most recent credit inquiry. |
| 157012 | 7.4% | approved | (1) annual income; (2) number of accounts opened in the last 12 months; (3) time since most recent account opened; (4) average balance across accounts; (5) total high credit limit. |
| 172486 | 8.6% | approved | (1) credit grade; (2) annual income; (3) loan term; (4) age of the oldest revolving account; (5) income verification status. |
| 105037 | 10.0% | declined | (1) number of accounts opened in the last 24 months; (2) age of the oldest revolving account; (3) number of accounts opened in the last 12 months; (4) income verification status; (5) average balance across accounts. |
| 70557 | 11.6% | declined | (1) credit grade; (2) interest rate assigned; (3) home ownership status; (4) total high credit limit; (5) number of accounts opened in the last 12 months. |
| 186491 | 13.5% | declined | (1) interest rate assigned; (2) credit grade; (3) debt-to-income ratio; (4) loan term; (5) number of accounts opened in the last 24 months. |
| 67057 | 15.7% | declined | (1) interest rate assigned; (2) credit grade; (3) annual income; (4) age of the oldest revolving account; (5) loan term. |
| 123100 | 18.8% | declined | (1) interest rate assigned; (2) credit grade; (3) annual income; (4) home ownership status; (5) loan term. |
| 169297 | 24.0% | declined | (1) interest rate assigned; (2) credit grade; (3) number of accounts opened in the last 24 months; (4) number of credit inquiries in the last 6 months; (5) number of accounts opened in the last 12 months. |

## What These Notices Are and Are Not

The reasons are factual (named features, not group membership) and actionable
(debt-to-income, utilization, and recent account activity are things a borrower can act
on). They are not proof the model is fair: Notebook 9's fairness audit and the causal
caveats above apply to this report's content just as they apply to the model that
produced it.
