# Factors Related To Default

## Purpose

This diagram records the project's assumptions about how borrower information may relate to default. It is a research aid, not proof that one factor causes another or a list of approved model inputs. The assumptions were checked against the training data, and the results are below.

![DAG](figures/causal_dag_findings.png)

## Assumed Links

- emp_length -> annual_inc
- annual_inc -> dti
- annual_inc -> default
- dti -> default
- earliest_cr_line_age -> fico_range_low
- fico_range_low -> default
- inq_last_6mths -> default
- unobserved_credit_need -> inq_last_6mths (unobserved)
- unobserved_credit_need -> default (unobserved)

## How The Assumptions Were Checked

Each missing link in the diagram says two factors should be unrelated once certain others are held fixed. There are 14 such statements. Each was tested on 442,612 of the 463,596 training loans, those with every DAG variable. A statement counts as supported when the leftover association is smaller than 0.05 on a scale from -1 to 1, allowing for sampling error.

Of 14 statements, 6 were supported, 1 were inconclusive, and 7 were contradicted. The contradicted statements suggest the diagram is missing links, mainly a factor such as borrower age that affects income, employment length, and credit history length together. The diagram has not been changed to match; the missing links are proposed for review.

## Results

```
                                                    claim  partial_r      verdict
                    emp_length and dti (given annual_inc)      0.078 contradicted
    emp_length and earliest_cr_line_age (given (nothing))      0.273 contradicted
          emp_length and fico_range_low (given (nothing))      0.008    supported
          emp_length and inq_last_6mths (given (nothing))     -0.007    supported
                emp_length and default (given annual_inc)     -0.005    supported
    annual_inc and earliest_cr_line_age (given (nothing))      0.298 contradicted
          annual_inc and fico_range_low (given (nothing))      0.119 contradicted
          annual_inc and inq_last_6mths (given (nothing))      0.063 contradicted
           dti and earliest_cr_line_age (given (nothing))      0.052 inconclusive
                 dti and fico_range_low (given (nothing))     -0.058 contradicted
                 dti and inq_last_6mths (given (nothing))     -0.002    supported
earliest_cr_line_age and inq_last_6mths (given (nothing))     -0.004    supported
  earliest_cr_line_age and default (given fico_range_low)     -0.037    supported
      fico_range_low and inq_last_6mths (given (nothing))     -0.075 contradicted
```

## Limits

The test only checks what the diagram rules out, not the links it draws. It measures monotone association, so it can miss more complex patterns. Recent credit inquiries remain related to default after all observed factors are held fixed, which fits the assumed unobserved cause but does not prove it.
