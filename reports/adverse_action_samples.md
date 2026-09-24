# Adverse-Action Reason Codes (Logistic Regression)

## Purpose and Limit

This report illustrates the reason-code mechanism the deployed logistic regression would
use for ECOA adverse-action notices. It is a methodology demonstration on historical test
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
| annual_inc_woe | 46.6% |
| int_rate_woe | 43.5% |
| acc_open_past_24mths_woe | 43.4% |
| dti_woe | 37.3% |
| home_ownership_woe | 33.0% |
| num_tl_op_past_12m_woe | 25.4% |
| mo_sin_old_rev_tl_op_woe | 24.3% |
| mths_since_recent_bc_woe | 22.2% |
| tot_hi_cred_lim_woe | 22.0% |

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
| 119201 | 3.2% | approved | (1) loan term; (2) time since most recent account opened; (3) credit sub-grade; (4) credit score; (5) total revolving credit limit. |
| 187674 | 4.3% | approved | (1) time since most recent revolving account opened; (2) share of bankcards over 75% utilization; (3) time since most recent account opened; (4) time since most recent credit inquiry; (5) total revolving credit limit. |
| 112853 | 5.4% | approved | (1) home ownership status; (2) total high credit limit; (3) average balance across accounts; (4) time since most recent bankcard account; (5) credit score. |
| 207816 | 6.7% | approved | (1) number of accounts opened in the last 24 months; (2) number of accounts opened in the last 12 months; (3) time since most recent bankcard account; (4) time since most recent account opened; (5) home ownership status. |
| 197396 | 7.8% | approved | (1) number of accounts opened in the last 24 months; (2) number of accounts opened in the last 12 months; (3) home ownership status; (4) age of the oldest revolving account; (5) time since most recent bankcard account. |
| 228650 | 9.0% | approved | (1) annual income; (2) debt-to-income ratio; (3) number of credit inquiries in the last 6 months; (4) home ownership status; (5) loan term. |
| 148013 | 10.5% | declined | (1) annual income; (2) debt-to-income ratio; (3) number of credit inquiries in the last 6 months; (4) home ownership status; (5) total high credit limit. |
| 63249 | 12.1% | declined | (1) credit grade; (2) interest rate assigned; (3) loan term; (4) total high credit limit; (5) income verification status. |
| 221946 | 14.0% | declined | (1) interest rate assigned; (2) credit grade; (3) number of accounts opened in the last 24 months; (4) debt-to-income ratio; (5) time since most recent bankcard account. |
| 91989 | 16.3% | declined | (1) interest rate assigned; (2) credit grade; (3) age of the oldest revolving account; (4) loan term; (5) income verification status. |
| 216600 | 19.4% | declined | (1) interest rate assigned; (2) credit grade; (3) debt-to-income ratio; (4) home ownership status; (5) loan term. |
| 3686 | 24.6% | declined | (1) interest rate assigned; (2) credit grade; (3) number of accounts opened in the last 24 months; (4) number of credit inquiries in the last 6 months; (5) annual income. |

## What These Notices Are and Are Not

The reasons are factual (named features, not group membership) and actionable
(debt-to-income, utilization, and recent account activity are things a borrower can act
on). They are not proof the model is fair: Notebook 9's fairness audit and the causal
caveats above apply to this report's content just as they apply to the model that
produced it.
