# Fairness Report: Origination-Time Benchmark

> **Origination-time benchmark.** This report is written by Notebook 9. It describes the legacy logistic regression `models/lr_model_v1.pkl`, whose 27 inputs include LendingClub's `grade`, `sub_grade`, `int_rate` and `verification_status`. It is not the application-time model `pd-app-v1`; for that model see `MODEL_CARD.md`.

The fairness screen for `pd-app-v1` is `reports/metrics/m2/fairness.csv` (validation) and
`reports/metrics/m2/test/fairness_primary.csv` (test), summarized in `MODEL_CARD.md`.

## Purpose and Limit

This report screens a hypothetical approval policy for large differences in outcomes
across two proxy groupings: Census region and housing status. It is a screening result,
not proof that the model or any lending policy is fair or unfair. The historical data is
LendingClub's accepted-loan population, not every applicant, so this cannot certify a
real lending decision.

The rule: approve a loan when predicted default risk is at or below the 2016 test set's
median score. The overall approval rate under this rule is 0.5000. Every
interval below comes from a 1,000-resample bootstrap (95% confidence), and Section 3 of
Notebook 9 checks whether the finding holds at other approval rates.

## By Region (addr_state)

| group | n | approval_rate | observed_default_rate | adverse_impact_ratio | flagged |
| --- | --- | --- | --- | --- | --- |
| South | 84315 | 0.4860 (0.4827 to 0.4895) | 0.1406 (0.1381 to 0.1429) | 0.9379 (0.9274 to 0.9486) | False |
| Midwest | 43021 | 0.4934 (0.4887 to 0.4980) | 0.1342 (0.1311 to 0.1379) | 0.9521 (0.9403 to 0.9642) | False |
| West | 57863 | 0.5106 (0.5065 to 0.5146) | 0.1365 (0.1336 to 0.1393) | 0.9853 (0.9739 to 0.9975) | False |
| Northeast | 46542 | 0.5182 (0.5138 to 0.5229) | 0.1360 (0.1328 to 0.1390) | 1.0000 (1.0000 to 1.0000) | False |

No region is flagged, and none is flagged at any approval rate from 10% to 90% (Notebook
9, Section 3).

## By Home Ownership

| group | n | approval_rate | observed_default_rate | adverse_impact_ratio | flagged |
| --- | --- | --- | --- | --- | --- |
| RENT | 89221 | 0.4035 (0.4003 to 0.4066) | 0.1667 (0.1643 to 0.1691) | 0.7200 (0.7133 to 0.7263) | True |
| OWN_OR_MORTGAGE | 142520 | 0.5604 (0.5579 to 0.5630) | 0.1191 (0.1173 to 0.1209) | 1.0000 (1.0000 to 1.0000) | False |

`RENT` is flagged. Its approval rate, 0.4035, is well below
`OWN_OR_MORTGAGE`'s, 0.5604, and the resulting ratio,
0.7200, sits below the 0.80 review line with an interval
that does not cross it. This holds across approval rates from 10% to 65% and only
disappears once the policy is lenient enough to approve most applicants (Notebook 9,
Section 3).

## Legitimate Risk Factor or Proxy?

`RENT` borrowers have a higher observed default rate (0.1667)
than `OWN_OR_MORTGAGE` borrowers (0.1191), a ratio of about
1.40. That may explain part of the approval-rate gap, but it does not
settle the fairness question: housing status is a well-documented socioeconomic-status
proxy, and part of the gap could still reflect the model over-weighting features that
correlate with it. `home_ownership` is itself a model input: `home_ownership_woe` has a coefficient of
-0.2464, the sixth largest of the 27 features by absolute size (5.9% of total weight, `weight_share` 0.0591 in
`reports/metrics/lr_coefficients.csv`, Notebook 6, Section 3). Part of the approval-rate gap therefore comes from the model reading
housing status directly, not only from other correlated features.

## Comparison With the Benchmark Model

LightGBM is not a deployment candidate (see the model card), but its fairness properties
were checked once, at the same median threshold, to see whether the interpretability
trade-off comes with an offsetting fairness benefit. It does not:

| group | LightGBM AIR |
| --- | --- |
| RENT | 0.7047 (0.6981 to 0.7107) |
| OWN_OR_MORTGAGE | 1.0000 (1.0000 to 1.0000) |

LightGBM's `RENT` ratio is close to the logistic regression's and, if anything, slightly
lower. Choosing the logistic regression does not cost anything on this finding.

## Mitigation Options (Documented, Not Implemented)

1. **Threshold adjustment per group**: calibrate separate approval thresholds by
   `home_ownership` group so approval rates equalize, at the cost of no longer using a
   single risk-based cutoff for all applicants (raises its own fair-lending and
   operational questions).
2. **Remove `home_ownership` from the model**: `home_ownership_woe` is a kept feature
   (rank 6 of 27 by coefficient size, Notebook 6, Section 3) and the fairness-audit
   variable flagged above; dropping it trades away whatever legitimate risk signal it
   carries for reduced proxy-discrimination exposure on the one grouping this audit did
   flag. This is the most directly relevant option of the three, since it addresses the
   actual flagged variable rather than one that was not flagged.
3. **Remove `addr_state` from the model**: `addr_state` is not an input to the logistic
   regression (it was screened out in Notebook 5 with an information value of 0.0027,
   `reports/metrics/woe_iv_summary.csv`). Only the LightGBM benchmark uses it. No region
   is flagged here, so this trade is speculative unless a future audit flags one.
4. **Fairness-aware regularization**: add a penalty term during logistic regression
   fitting that constrains the coefficient vector's correlation with group membership,
   trading a small amount of AUC for a smaller disparate-impact gap.

No mitigation is applied here. This is an audit deliverable, not a remediation.

## Required Action Before Release

Do not use this result to set different approval thresholds for groups. A Compliance,
Legal, and model-risk review must compare lawful alternatives, including removing
geographic features, and document whether a less discriminatory approach can meet the
business need.
