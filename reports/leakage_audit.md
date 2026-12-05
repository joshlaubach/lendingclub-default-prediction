# Leakage Audit Report

## Purpose

This review removes fields that would not be known when a loan application is reviewed. Using later payment or collections information would make the model look more accurate than it would be in a real lending decision.

The source data has 151 columns. The project removed 38 later-life fields, 6 fields excluded by policy, and 0 fields dropped after the empirical screen, leaving 107 columns for further review. Two of them, `issue_d` and `loan_status`, define the label and the splits, so the empirical screen skips them (`LABEL_COLUMNS` in `src/data/leakage_audit.py`). That leaves 105 columns to screen.

## Default label

A loan is labeled 1 when it charged off or defaulted with its last payment within 24 months of issue, or never made a payment. Every other labeled loan is 0. Loans are labeled only after 24 months plus a 6-month buffer have passed before the 2018-12-31 data cutoff, so a recent charge-off that has not yet been recorded is not counted as a success. The raw data has no charge-off date, so the date of the last payment is used as a proxy.

Of 2,260,701 loans, 1,119,181 are old enough to label and 1,141,520 are held out as the unresolved portfolio.

## Splits

The study trains on older loans and checks results on later loans. Default rate is the share of loans labeled 1 in each group.

```
split        issue_dates  n_rows  default_rate (%)
train 2007-06 to 2014-12  463596             11.35
  val 2015-01 to 2015-12  421095             13.38
 test 2016-01 to 2016-06  231741             13.74
```

## Empirical screen

105 columns were screened on the training split. The highest single-feature AUC is 0.654 (int_rate). 5 columns were flagged for review and each has a recorded decision.

```
            pct_missing  default_rate_if_missing  default_rate_if_present       auc  missing_gap decision                                                                                                                                                             reason
column                                                                                                                                                                                                                                                                      
int_rate           0.00                      NaN                     11.4  0.654346          NaN     keep  Set by LendingClub at origination, so not leakage. It encodes the platform's own credit model, which limits how its coefficient can be read (Notebook 01, 5.3).\n
grade              0.00                      NaN                     11.4  0.647453          NaN     keep                                                                                                             Assigned at origination; same circularity as int_rate.
sub_grade          0.00                      NaN                     11.4  0.653763          NaN     keep                                                                                                             Assigned at origination; same circularity as int_rate.
emp_title          5.88                     14.4                     11.2  0.530844          3.2     keep                                      Entered on the application. The raw string is excluded from models as free text; no code derives occupation groups from it.\n
emp_length         4.50                     14.9                     11.2  0.520447          3.7     keep        A null means the borrower left it blank on the application, which is known at origination. The higher default rate for blanks is a real applicant signal.\n
```

## Dropped columns

The detailed list preserves the raw column names for audit traceability. Fields marked `leakage` are known only after the loan is funded. Fields marked `excluded` are removed because they are identifiers, administrative fields, or high-risk proxies.

```
                                    column   status                                                                                                                                                                                                                          reason
                                        id excluded                                                                                                                                                                                                                      Identifier
                                 member_id excluded                                                                                                                                                                                                                      Identifier
                               policy_code excluded                                                                                                                                                                                                                  Administrative
                                     title excluded                                                                                                                          Free-text loan title that largely duplicates purpose; very high cardinality and no signal beyond it.\n
                                       url excluded                                                                                                                                                                                                                      Identifier
                                  zip_code excluded Masked to a 3-digit prefix (e.g. "190xx"); redundant with addr_state at that resolution, cannot be joined to external income/demographic data, and carries elevated redlining-proxy risk with no offsetting predictive value.\n
                   collection_recovery_fee  leakage                                                                                                                                                                                                          post-origination field
                      debt_settlement_flag  leakage                                                                                                                                                                                                          post-origination field
                 debt_settlement_flag_date  leakage                                                                                                                                                                                                          post-origination field
                             deferral_term  leakage                                                                                                                                                                                                          post-origination field
                           hardship_amount  leakage                                                                                                                                                                                                          post-origination field
                              hardship_dpd  leakage                                                                                                                                                                                                          post-origination field
                         hardship_end_date  leakage                                                                                                                                                                                                          post-origination field
                             hardship_flag  leakage                                                                                                                                                                                                          post-origination field
              hardship_last_payment_amount  leakage                                                                                                                                                                                                          post-origination field
                           hardship_length  leakage                                                                                                                                                                                                          post-origination field
                      hardship_loan_status  leakage                                                                                                                                                                                                          post-origination field
            hardship_payoff_balance_amount  leakage                                                                                                                                                                                                          post-origination field
                           hardship_reason  leakage                                                                                                                                                                                                          post-origination field
                       hardship_start_date  leakage                                                                                                                                                                                                          post-origination field
                           hardship_status  leakage                                                                                                                                                                                                          post-origination field
                             hardship_type  leakage                                                                                                                                                                                                          post-origination field
                        last_credit_pull_d  leakage                                                                                                                                                                                                          post-origination field
                      last_fico_range_high  leakage                                                                                                                                                                                                          post-origination field
                       last_fico_range_low  leakage                                                                                                                                                                                                          post-origination field
                           last_pymnt_amnt  leakage                                                                                                                                                                                                          post-origination field
                              last_pymnt_d  leakage                                                                                                                                                                                                          post-origination field
                              next_pymnt_d  leakage                                                                                                                                                                                                          post-origination field
orig_projected_additional_accrued_interest  leakage                                                                                                                                                                                                          post-origination field
                                 out_prncp  leakage                                                                                                                                                                                                          post-origination field
                             out_prncp_inv  leakage                                                                                                                                                                                                          post-origination field
                   payment_plan_start_date  leakage                                                                                                                                                                                                          post-origination field
                                pymnt_plan  leakage                                                                                                                                                                                                          post-origination field
                                recoveries  leakage                                                                                                                                                                                                          post-origination field
                         settlement_amount  leakage                                                                                                                                                                                                          post-origination field
                           settlement_date  leakage                                                                                                                                                                                                          post-origination field
                     settlement_percentage  leakage                                                                                                                                                                                                          post-origination field
                         settlement_status  leakage                                                                                                                                                                                                          post-origination field
                           settlement_term  leakage                                                                                                                                                                                                          post-origination field
                               total_pymnt  leakage                                                                                                                                                                                                          post-origination field
                           total_pymnt_inv  leakage                                                                                                                                                                                                          post-origination field
                             total_rec_int  leakage                                                                                                                                                                                                          post-origination field
                        total_rec_late_fee  leakage                                                                                                                                                                                                          post-origination field
                           total_rec_prncp  leakage                                                                                                                                                                                                          post-origination field
```
