# Repository Audit (M1)

Audit date: 2026-12-04. Repository state: `main` at `fa6d86e`.

## 1. Method

Four agents ran in parallel. None of them could edit repository files.

| Agent | Model | Scope | Commands run |
|---|---|---|---|
| Tests and dependencies | Haiku | Test suite, coverage, vulnerability scan, imports | `pytest tests/ --cov=src`, `uvx pip-audit -r requirements.txt` |
| Feature timing | Haiku | When each of the 111 columns in `train.csv` becomes known | Read-only |
| Docs and code quality | Haiku | Every number in README, reports and config checked against `reports/metrics/`; code review of `src/` and `scripts/` | Read-only, AST scans |
| Methodology | Sonnet | Label, splits, leakage, model fitting, calibration, test-set use, selection bias | 9 analysis scripts against the local data |

The orchestrator (Opus) re-ran the checks behind the High findings and the claims that most affect M2:
- the `liblinear` solver
- `int_rate` reconstructed from `installment`
- coefficient signs
- the fields that are empty or constant in train

Status values:
- **Verified**: the evidence was read or computed.
- **Verified (computed)**: the methodology agent's analysis scripts produced the number. The scripts are outside the repository, so M2 must reproduce the number in repository code before it appears in any report.
- **Suspected**: the evidence is indirect.

Severity levels:
- **High**: changes the model's validity or a claim made to readers.
- **Medium**: a real defect with bounded impact.
- **Low**: clean-up.

## 2. Baseline results

- **Tests:** 111 passed, 0 failed, 0 skipped, in 19.7 s. Three deprecation warnings come from inside `shap`.
- **Coverage:** 60.1% of `src/` (1,102 of 1,834 statements). Excluding `src/visualization/`, coverage is 84.5% (933 of 1,104). The lowest modules are:
  - `src/causal/dti_effect.py`: 48%
  - `src/data/load_data.py`: 53%
  - `src/models/evaluate.py`: 69%
- **Vulnerabilities:** `pip-audit` reports no known vulnerabilities in the 15 pinned packages.
- **Imports:** every imported third-party package is pinned. `xgboost` 3.4.1 is installed but never imported. `pytest-cov` is installed but not pinned.

## 3. Summary

| ID | Sev. | Finding | Status | Fix in |
|---|---|---|---|---|
| OBJ-01 | High | LendingClub underwriting outputs are model inputs | Verified | M2 |
| OBJ-02 | High | `int_rate` can be rebuilt from `installment`, `funded_amnt` and `term` | Verified | M2 |
| OBJ-03 | High | Trained on accepted loans only; 27.6M rejected applications unused | Verified (computed) | M2, M6 |
| CAL-01 | High | Predictions underestimate default, most in the riskiest decile | Verified (computed) | M2 |
| EVAL-01 | High | The 2016 H1 test set was seen by earlier versions of the pipeline | Suspected | M2 (owner decision) |
| EVAL-02 | Medium | No simple baselines (grade only, FICO only) | Verified | M2 |
| OBJ-04 | Medium | Reference date of nine "months since" bureau fields is undocumented | Suspected | M2 |
| OBJ-05 | Medium | `earliest_cr_line` is treated as a 664-level category, so credit history length is lost | Verified | M2 |
| OBJ-06 | Medium | Several fields are constant or empty in the training years | Verified | M2 |
| OBJ-07 | Medium | Missing bureau data before 2012 is encoded as a borrower signal | Verified (computed) | M2 |
| LBL-01 | Medium | Count reporting mixes "old enough to label" with "labeled" | Verified | M2 |
| LBL-02 | Medium | Label timing uses last payment date, which recoveries can push later | Verified (computed) | M2, M6 |
| LBL-04 | Medium | `unresolved_current.csv` carries a `target` column that is not a valid label | Verified (computed) | M2 |
| FIT-01 | Medium | `liblinear` penalizes the intercept, which biases the base rate | Verified | M2 |
| FIT-02 | Medium | Collinear inputs: FICO entered twice, three wrong-sign coefficients | Verified | M2 |
| DOC-01 | Medium | Model card calls underestimating risk "conservative" | Verified | M2 |
| ENG-01 | Medium | Pickle artifacts with no integrity check | Verified | M3 |
| ENG-02 | Medium | No input schema validation in the scoring path | Verified | M3 |
| ENG-03 | Medium | LLM call has no timeout or error handling; `.env` loaded at import | Verified | M3 |
| ENG-09 | Medium | No packaging, lock file, CI or container | Verified | M4 |
| TEST-02 | Medium | A test depends on a gitignored model file | Verified | M2 |
| LBL-03 | Low | Default-rate rise across splits is mostly real drift | Verified (computed) | M6 |
| OBJ-08 | Low | Information-value screen was tuned with `grade` present | Verified | M2 |
| FIT-03 | Low | Choice of C is within noise | Verified | M2 |
| FIT-04 | Low | LightGBM uses validation for early stopping and the grid; depth 1 is at the grid edge | Verified | M2 |
| FIT-05 | Low | Forced monotonic WOE was never varied | Suspected | M2 |
| FIT-06 | Low | Binning silently falls back to one bin when `qcut` fails | Verified | M2 |
| EVAL-03 | Low | Test covers January to June only | Verified | M6 |
| DOC-02 to DOC-10 | Low | Wording and cross-reference errors in reports | Verified | M2, M6 |
| ENG-04 to ENG-08, ENG-10 | Low | CLI, config, duplication, typing, stale artifact, dtype schema | Verified | M2 to M4 |
| TEST-01 | Low | Weak coverage in three modules | Verified | M2, M3 |

## 4. Findings

### 4.1 Prediction objective and features

**OBJ-01 (High, Verified): LendingClub underwriting outputs are model inputs.**
- Evidence:
  - `reports/metrics/lr_coefficients.csv` includes `grade_woe`, `int_rate_woe`, `sub_grade_woe` and `verification_status_woe`, which hold 25.7% of the coefficient weight together.
  - In LightGBM, `sub_grade`, `grade` and `int_rate` hold 60.9% of total gain (`reports/metrics/gbm_importance.csv`).
  - `config/config.yaml` `screen_decisions` keeps them because they are "set at origination, so not leakage". That is true for leakage. It does not make them available at application.
  - Dropping the three pricing fields lowers validation AUC from 0.7049 to 0.6755 to 0.6765, depending on C. That is about 0.029 AUC (computed; WOE bins not refit).
- Consequence: the current model mostly relearns LendingClub's pricing, and the README's "when the borrower applies" is wrong.
- Remediation: add an explicit allowlist of pre-underwriting fields to config. Exclude `grade`, `sub_grade`, `int_rate`, `installment`, `funded_amnt`, `funded_amnt_inv`, `verification_status`, `verification_status_joint`, `initial_list_status` and `disbursement_method`. Refit WOE, the IV screen, C and LightGBM on the allowlist. Keep the current model as the pricing-aware benchmark.
- Complexity: medium. Depends on: owner approval of ADR-001 (done).
- Acceptance: a test asserts that no excluded column reaches a feature matrix. The model card reports the AUC cost.

**OBJ-02 (High, Verified): `int_rate` can be rebuilt from other columns.**
- Evidence:
  - Solving the annuity formula for the rate, using `installment`, `funded_amnt` and `term` on 20,000 validation loans, gives a correlation of 0.9996 with `int_rate`. The median error is 0.001 points (orchestrator check).
  - `funded_amnt` equals `loan_amnt` in 100% of those rows.
- Consequence: dropping `int_rate` alone does not remove pricing information. A tree model given `installment` rebuilds it.
- Remediation: `installment` and `funded_amnt*` go on the exclusion list (OBJ-01). Add a leakage screen that flags any candidate with single-feature AUC near the benchmark's.
- Acceptance: the screen runs in the training CLI and its output is saved to `reports/metrics/`.

**OBJ-03 (High, Verified (computed)): trained on accepted loans only.**
- Evidence:
  - Accepted loans are 8.3% to 15.1% of applications by year: 2013 15.05%, 2014 10.86%, 2015 12.84%, 2016 8.35%.
  - `data/raw/rejected_loans.csv` has 27,648,741 rows, and nothing reads it (`config/config.yaml:5`, `src/data/load_data.py:26`).
  - The rejected file has eight columns, including FICO (`Risk_Score`), DTI, employment length, amount and state. It has no outcome. `Risk_Score` is filled for 98% of 2013 rows but only 17.9% of 2015 rows.
- Consequence: an application-stage model scores every applicant, but it learned only from the 8% to 15% that LendingClub approved. Approval truncated exactly the features the model uses, such as FICO and DTI. Predictions for applicants unlike past approvals are extrapolation.
- Remediation: state that the PD is conditional on approval under LendingClub's historical policy. Add an accepted-versus-rejected comparison of the shared features by year. The scope of any reject-inference sensitivity is an owner decision (section 5).
- Acceptance: the comparison table is in `reports/metrics/`, and the model card states the population.

**OBJ-04 (Medium, Suspected): nine "months since" bureau fields have no documented reference date.**
- Fields: `mo_sin_old_rev_tl_op`, `mo_sin_rcnt_rev_tl_op`, `mo_sin_rcnt_tl`, `mths_since_recent_bc`, `mths_since_recent_inq` (all five are in the current LR), plus `mo_sin_old_il_acct`, `mths_since_rcnt_il`, `mths_since_recent_bc_dlq` and `mths_since_recent_revol_delinq`.
- Consequence: if these were measured at issue date rather than application date, they carry a few weeks of post-application information. The likely effect is small.
- Remediation: record the assumption in config. The compact public model should avoid these fields where an understandable alternative exists.

**OBJ-05 (Medium, Verified): credit history length is lost.**
- Evidence: `earliest_cr_line` holds strings such as "Sep-1989", with 664 distinct values in train. `feature_dtypes.json` types it as categorical, and its IV is 0.
- Remediation: derive `credit_history_months` as months from `earliest_cr_line` to the issue month, which approximates the application date.

**OBJ-06 (Medium, Verified): some fields are constant or empty in the training years.**
- Evidence (orchestrator check):
  - In train, `application_type` is "Individual" in all 463,596 rows, and `disbursement_method` is "Cash" in all of them.
  - `open_acc_6m` and `annual_inc_joint` are 100% missing.
  - Joint applications first appear in 2015 (511 in validation).
- Consequence: their IV of 0 means "never observed", not "no signal". A model trained on 2007 to 2014 has no policy for joint applications.
- Remediation: exclude these fields explicitly and document why. The public demo accepts individual applications only.

**OBJ-07 (Medium, Verified (computed)): structural missingness becomes a WOE signal.**
- Evidence:
  - Bureau-extension fields such as `tot_cur_bal`, `acc_open_past_24mths` and `bc_open_to_buy` are 100% missing for 2007 to 2011 issues and 0% missing from 2013.
  - Their "missing" bin gets its own WOE, 0.063 to 0.136. That reflects the lower default rate of those older vintages, not borrower behavior.
  - Training from 2012-07 instead changes validation AUC from 0.7049 to 0.7057 (computed).
- Remediation: choose the training window on validation in M2, with 2012-07 as the candidate start. Otherwise, separate structural missingness from borrower missingness.

**OBJ-08 (Low, Verified): the IV screen was tuned with `grade` present.**
- Fields just below the 0.02 cut include `revol_util` (0.0196), `purpose` (0.018) and `emp_length` (0.0085). These are natural inputs for an application-stage model.
- Remediation: refit the IV screen on the allowlist. Choose any changed threshold on validation.

### 4.2 Label and data

**LBL-01 (Medium, Verified): count reporting.**
- Evidence: `reports/leakage_audit.md:13` says 1,119,181 loans are "old enough to label". That is the `resolved` count. 1,116,432 are labeled, and the three splits sum to exactly that.
- The difference has two parts:
  - The 2,749 legacy "Does not meet the credit policy" loans (1,988 paid, 761 charged off, issued 2007 to 2010). They get no label at `src/data/leakage_audit.py:76-78` and are dropped at `:114-116`.
  - 33 blank footer rows with no issue date, which are counted as unresolved.
- Both groups land in `data/interim/unresolved_current.csv`, which Notebook 11 scores as the live book.
- Remediation: report `resolved`, `labeled`, `legacy` and `unparseable` separately. Drop the footer rows at load, and keep legacy loans out of the live book.
- Acceptance: an assertion in the pipeline that labeled plus legacy plus junk plus unresolved equals the raw row count.

**LBL-02 (Medium, Verified (computed)): label timing follows the last payment date.**
- Charged-off loans labeled 0 because their last payment came after month 24:

  | Split | Loans | Share of all bad loans |
  |---|---|---|
  | Train | 23,899 | 31.2% |
  | Validation | 19,462 | 25.7% |
  | Test | 6,894 | 17.8% |

- Recoveries after charge-off can move `last_pymnt_d` later. A rough indicator puts the mis-timed share at 0.21, 0.28 and 0.35 points of default rate by split.
- No Late or Grace-period loan has its last payment at or before month 24, so none hides a 24-month default.
- The label means "stopped paying within 24 months and was charged off before the data cutoff", not "charged off by month 24".
- Remediation: state the definition in the README and model card in those words, and add the sensitivity table to the leakage report.

**LBL-03 (Low, Verified (computed)): the rise in default rate is mostly real.**
- Within 36-month loans the rate is 10.0%, 11.6% and 12.5% across train, validation and test. Within 60-month loans it is 14.9%, 17.0% and 17.3%.
- Early defaults (within 18 months), which censoring cannot affect, also rise: 8.71% for 2014, 10.11% for 2015, 10.89% for 2016.
- Censoring explains at most about 0.13 points of the test rate.
- Remediation: report the early-default rate by vintage alongside the headline rate.

**LBL-04 (Medium, Verified (computed)): the unresolved file carries a `target` column.**
- `data/interim/unresolved_current.csv` has a non-null `target` for 1,141,487 rows that are not resolved, so those values are not valid labels.
- Remediation: `split_resolved_unresolved` should drop `target` for unresolved rows.

### 4.3 Model fitting and calibration

**FIT-01 (Medium, Verified): the intercept is penalized.**
- Evidence: `src/models/train_logistic.py:40` uses `solver="liblinear"`, which applies the L2 penalty to the intercept.
- At the chosen C = 0.001, the mean prediction on train is 11.78% against an actual 11.35%. At C = 1 it matches exactly.
- Calibration slopes at C = 0.001:

  | Split | Slope |
  |---|---|
  | Train | 1.10 |
  | Validation | 1.22 |
  | Test | 1.18 |

- Remediation: use a solver with an unpenalized intercept (`lbfgs`), or refit the intercept after choosing C. Report calibration slope and intercept alongside AUC.
- Acceptance: mean prediction on train equals the base rate within 0.05 points.

**FIT-02 (Medium, Verified): collinear inputs.**
- `fico_range_low` and `fico_range_high` both enter, with correlation 1.000 and identical coefficients (-0.0622). One FICO signal is split across two reason codes.
- Three coefficients have the wrong sign (`reports/metrics/lr_coefficients.csv`): `total_rev_hi_lim` (+0.0448), `mo_sin_rcnt_rev_tl_op` (+0.0419), `bc_util` (+0.0049).
- `tot_cur_bal` and `tot_hi_cred_lim` correlate at 0.964 (VIF 18.0 and 20.5).
- Consequence: AUC is unaffected, but reason codes and `weight_share` double-count, which matters for adverse-action explanations.
- Remediation: keep one field per near-duplicate group, and refit until no coefficient has the wrong sign.
- Acceptance: VIF is below 10, and no coefficient has the wrong sign.

**FIT-03 (Low, Verified): the choice of C is within noise.**
- Validation AUC ranges from 0.7031 to 0.7049 for C from 1e-4 to 10 (`reports/metrics/lr_grid.csv`).
- Remediation: use the one-standard-error rule, or prefer the largest C whose calibration slope is near 1.

**FIT-04 (Low, Verified): LightGBM tuning.**
- Validation drives both early stopping (`src/models/train_gbm.py:44-60`) and the grid choice (`:100-107`).
- The estimated optimism is at most about 0.0005 AUC: five settings lie within 0.0005 of the best, and test AUC (0.7155) exceeds validation AUC (0.7098).
- The chosen depth of 1 is at the edge of the grid, and the rows with learning rate 0.01 hit the 2,000-tree cap.
- Remediation: report depth 1 as the floor of the grid, and raise the tree cap or drop the learning rate of 0.01.

**FIT-05 (Low, Suspected):** WOE bins are forced to be monotonic (`src/features/woe_binning.py:106-118`), which hides non-monotone effects at the tails of income and DTI. The setting was never varied. Remediation: test it on validation in M2.

**FIT-06 (Low, Verified):** when `pd.qcut` raises a `ValueError`, `src/features/woe_binning.py:78-83` silently replaces the bins with a single `[min, max]` bin. Remediation: log the fallback and record it in the saved bin metadata.

**CAL-01 (High, Verified (computed)): predictions underestimate default.**
- On test, the mean prediction is 11.26% against an actual 13.74%. In the riskiest decile it is 25.3% predicted against 33.0% observed.
- The gap is base-rate drift (11.35% on train, 13.74% on test) together with slope shrinkage from heavy regularization (FIT-01).
- Recalibration options:

  | Option | Test mean prediction |
  |---|---|
  | Intercept shift fitted on validation | 12.85% |
  | Platt scaling on validation | 12.79% |
  | Refit on train plus validation | 12.13% |

  None closes the gap, because the drift continues into 2016.
- Consequence: a lender using the raw score would approve borrowers who are riskier than their score suggests.
- Remediation:
  - Fix FIT-01.
  - Choose a recalibration on validation and report calibration-in-the-large and slope on test.
  - Write a recalibration policy tied to the newest matured vintage into the model card.
- Acceptance: calibration slope between 0.9 and 1.1 on validation after recalibration. Test calibration is reported, whatever it is.

### 4.4 Evaluation discipline

**EVAL-01 (High, Suspected): the 2016 H1 test set is not untouched.**
- Notebook 8 says it uses the test set for "the first and only time". The model card says the test set was "held out from all fitting and tuning". Against that:
  - Notebook 8's own text says some results reverse "the earlier version of this notebook" (calibration and the model ranking).
  - Notebook 9 mentions an earlier report with a 110-loan `OTHER` group that no longer exists in the test data.
  - `models/scores_2016.csv` (2026-09-18) has 434,407 rows, which equals the zero-buffer 2016 count. It predates the current split files (2026-09-20).
  - Notebooks 9, 10 and 12 read the test set after Notebook 8.
  - No model or threshold change traces back to the test set. The label and buffer choices in Notebook 2 used label rates, not model scores.
- Consequence: earlier versions of the pipeline were evaluated on the test period, so "untouched" overstates its independence. The new application-stage model has never been scored on it.
- Remediation: record the history in `docs/DECISIONS.md`. The owner chooses the test design for M2 (section 5).

**EVAL-02 (Medium, Verified): no simple baselines.**
- No grade-only, FICO-only or `sub_grade` plus `int_rate` model exists, so nothing shows what each model adds.
- Remediation: these become the M2 benchmarks, together with the incremental-value test.

**EVAL-03 (Low, Verified):** the test split covers January to June 2016 only, so seasonality within a year is not represented. Remediation: state this in the model card.

### 4.5 Documentation

- **DOC-01 (Medium):** `reports/model_card.md:35-38` calls underestimation "a conservative-direction risk", while the same paragraph says it approves riskier borrowers. That is the non-conservative direction.
- **DOC-02:** `reports/model_card.md:20-22`: "validation-confirmed edge of 0.0053" is the test gap (`reports/metrics/eval_paired_diff.csv`). The validation gap is 0.0049 (`reports/metrics/gbm_comparison.csv`).
- **DOC-03:** `reports/model_card.md:61` says fairness was checked for the logistic regression only. `reports/fairness_report.md:54-66` also checks LightGBM.
- **DOC-04:** `README.md:29-30` says the test set has loans "issued through 2016". It is January to June 2016.
- **DOC-05:** `reports/leakage_audit.md:7` says "107 columns for further review", and `:28` says "105 columns were screened". `issue_d` and `loan_status` are excluded by `src/data/leakage_audit.py:185-186`, which the report does not say.
- **DOC-06:** `reports/leakage_audit.md:36`, `config/config.yaml:121-125` and Notebook 2 say `emp_title` is turned into occupation groups in Notebook 5. No code does this. The raw string is excluded at `src/features/woe_binning.py:31`.
- **DOC-07:** `README.md:30-31` and `CLAUDE.md` omit "or never made a payment" from the label definition (929 loans).
- **DOC-08:** `reports/fairness_report.md` and Notebook 9 say `addr_state` is a kept model feature. It is not in the logistic regression (IV 0.0027). Only LightGBM uses it.
- **DOC-09:** `reports/fairness_report.md` sends the reader to the model card for the 5.9% `home_ownership` weight, but the model card has no such figure. Separately, the model card's "buckets that underestimate" count uses a confidence-interval rule that it never defines.
- **DOC-10:** `reports/causal_dag.md:23` calls the 442,612 complete cases "training loans" (the training split has 463,596).

Remediation: fix each one in the reports and README that M2 regenerates. Acceptance: every corrected number traces to a file in `reports/metrics/`.

### 4.6 Engineering

- **ENG-01 (Medium):** `src/pipeline/score.py:24-25`, `src/models/train_logistic.py:77-79`, `src/models/train_gbm.py:172-174` and `src/features/woe_binning.py:263-265` load pickles with no hash check. The files are tied to the installed scikit-learn version. Remediation: JSON serving artifacts with SHA-256 hashes in a manifest (ADR-004).
- **ENG-02 (Medium):** `score_batch` and the CLIs never validate input columns or types. A missing column fails deep inside `transform` with a `KeyError` (`src/features/woe_binning.py:252,254`). Remediation: a schema checked at the boundary, reused by the API.
- **ENG-03 (Medium):** `src/pipeline/summarize.py:103-108` calls the Anthropic API with no timeout, retry or error handling, and assumes the first content block is text. Lines 15 to 17 load `.env` at import time. The docstring says both paths pass the language check, but only the LLM path does (`:118-122`).
- **ENG-04 (Low):**
  - `scripts/run_pipeline.py` output drops the loan ID.
  - `scripts/compute_psi.py` rescores the 247 MB `train.csv` on every run.
  - `scripts/compute_psi.py` exits 0 when the drift alert fires.
- **ENG-05 (Low):** hardcoded values that belong in config:
  - artifact file names (`src/pipeline/score.py:24-25`, `scripts/compute_psi.py:32`)
  - the 0.80 adverse impact threshold (`src/fairness/disparate_impact.py:60`)
  - leakage screen thresholds (`src/data/leakage_audit.py:198,210-211`)
  - model grids and seeds (`src/models/train_logistic.py:19,41`, `src/models/train_gbm.py:23-27`)
  - `max_iter` of 2,000 in `src/features/woe_diagnostics.py:129` versus 1,000 elsewhere
  - `PROJECT_ROOT`, defined three times
- **ENG-06 (Low):** duplication and dead code:
  - identical `save_model` and `load_model` in two modules
  - `calibration_deciles` (`src/models/evaluate.py:51`) has no callers
  - two different `residualize` functions share a name
  - several bootstrap loops are separately implemented
- **ENG-07 (Low):** about 20 public functions lack type hints (for example `src/models/train_gbm.py:37`). There is no `logging` anywhere in `src/`.
- **ENG-08 (Low):** `models/scores_2016.csv` is a stale, pre-buffer output that no current code writes. Delete it locally.
- **ENG-09 (Medium):** no `pyproject.toml`, lock file, pinned Python version, CI workflow or Dockerfile.
- **ENG-10 (Low):** `infer_feature_dtypes` runs on all 2.26M rows, including validation and test. It uses no target information, so there is no leakage, but serving needs a fixed schema. Remediation: commit the schema to config.

Function size and nesting are fine: no function exceeds 50 lines (the longest is 49), and none nests deeper than four levels. No function mutates a caller's DataFrame in the sites checked.

### 4.7 Tests

- **TEST-01 (Low):** coverage is below 80% in `src/causal/dti_effect.py` (48%), `src/data/load_data.py` (53%) and `src/models/evaluate.py` (69%). The serving path in M3 needs its own tests.
- **TEST-02 (Medium):** `tests/test_shap_diagnostics.py:105` opens `models/lr_model_v1.pkl`, which is gitignored. This test is expected to fail on a fresh clone and in CI. That is predicted, not yet observed. Remediation: build the model inside the test from synthetic data.

## 5. Decisions needed from the owner

1. **Test design for the new model (EVAL-01).**
   - Option A: keep January to June 2016 as the final test and document its history.
   - Option B: add July to December 2016 as a second out-of-time block. It has no maturity buffer, which shifts the 2016 rate by about 0.1 point (`reports/metrics/leakage_buffer_sensitivity.csv`).
   - Option C: use only the second-half block.
2. **Reject-inference scope (OBJ-03).**
   - Option A: document the accepted-only population and compare accepted with rejected applicants on the shared features.
   - Option B: Option A plus a reject-inference sensitivity, for example parcelling on FICO and DTI.
   - Option C: no work beyond a stated limitation.

Delegated to M2 and decided on validation evidence, then recorded in `docs/DECISIONS.md`:
- the training window (OBJ-07)
- the recalibration method (CAL-01)
- the IV threshold (OBJ-08)
- the monotonic WOE setting (FIT-05)

## 6. Remediation order

1. **M2, model definition:** OBJ-01, OBJ-02, OBJ-05, OBJ-06, OBJ-07, OBJ-08, EVAL-02, then the EVAL-01 and OBJ-03 decisions.
2. **M2, fitting and calibration:** FIT-01, FIT-02, FIT-03, CAL-01, then FIT-04 to FIT-06.
3. **M2, data and docs:** LBL-01, LBL-02, LBL-04, DOC-01 to DOC-10, TEST-02, ENG-08, ENG-10.
4. **M3:** ENG-01, ENG-02, ENG-03, ENG-04, ENG-05, TEST-01 for the serving path.
5. **M4:** ENG-09.
6. **M6:** LBL-03, EVAL-03, ENG-06, ENG-07 if not already closed.
