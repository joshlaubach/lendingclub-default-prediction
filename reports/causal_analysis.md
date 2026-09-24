# Debt Burden And Default

## Question

How much more likely is default when a borrower carries 10 more percentage points of debt relative to income, after accounting for income, employment length, credit score, and credit history length? This is an adjusted comparison from past loans, not proof that debt causes default.

## Method

A logistic model of default was fitted on 2007-2014 loans, with a flexible term for debt-to-income and an interaction with income so the effect can differ by income level. Results are averaged over borrowers and reported at five income levels. Uncertainty comes from 200 resamples of the data. The model was re-fitted on 2015 loans as a check, and a matching analysis was run as a second method.

## Results

- At $34,000 of income, 10 more points of debt-to-income raises the default rate by 2.2 percentage points (1.9 to 2.4).
- At $120,000 of income, it raises the default rate by 3.2 percentage points (2.8 to 3.7).
- The effect is larger at higher incomes, by 1.0 points between the two (0.5 to 1.5). The 2015 loans show the same pattern (1.1 points), but with a higher overall level.
- Matching high- and low-debt borrowers with similar characteristics gives 2.9 percentage points (against 3.7 before matching).

## Limits

Borrower age is not in the data and probably affects both debt and default. An unmeasured factor that made borrowers about 1.6 times as likely to have high debt-to-income and to default would be enough to remove the effect at $34,000; about 2.0 times as likely would be needed at $120,000. The tables in `reports/metrics/` with the `dti_` prefix hold the full results.
