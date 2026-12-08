# Decision Records

Each record states the decision, the context, the alternatives considered and the consequences. Status values: proposed, accepted, superseded.

## ADR-001: Predict at the pre-underwriting application stage

- Status: accepted (2026-12-04)
- Context: The existing candidate model uses `grade`, `sub_grade` and `int_rate`. LendingClub's own credit model assigns these after the application is received. In the comparison LightGBM, these three fields account for 61% of total split gain (`sub_grade` 29.1%, `grade` 18.1%, `int_rate` 13.8%, Notebook 7). A model built on them mostly relearns LendingClub's pricing, and no baseline currently shows what it adds.
- Decision: The deployed model uses only fields known before underwriting. A separate pricing-aware benchmark keeps the LendingClub fields and is used to test whether the deployed model adds value beyond them.
- Alternatives:
  - Keep the origination-time model and correct the documentation. This was rejected because the demo would ask visitors to supply a grade and rate, which is circular.
  - Decide after seeing the ablation. This was rejected because the objective should not depend on which version scores higher.
- Consequences: AUC is expected to drop. Fields such as `verification_status` must be checked for whether they are underwriting outputs. The README and reports must describe the new objective.

## ADR-002: Compact public model with preset borrowers

- Status: accepted (2026-12-04)
- Context: 22 of the 27 current model inputs are detailed bureau fields that a website visitor cannot enter, such as `mo_sin_rcnt_tl` and `bc_open_to_buy`.
- Decision: The deployed model uses about 10 to 12 inputs a person understands. Preset hypothetical borrowers sit alongside free entry. The accuracy cost against a full application-time model is measured and reported.
- Alternatives:
  - The full model with hidden default values. This was rejected because most of each prediction would come from assumed values.
  - Historical profiles only. This was rejected because it limits what visitors can explore.
- Consequences: Two application-time models are trained and compared. The demo form, the API schema and the training feature spec share one definition.

## ADR-003: Free-tier hosting on Hugging Face Spaces and Vercel

- Status: accepted (2026-12-04)
- Context: The infrastructure budget is zero.
- Decision: The FastAPI container runs as a Docker Space on Hugging Face. The website stays on Vercel.
- Alternatives:
  - Google Cloud Run, which needs a card on file and has no hard spending cap.
  - Render's free tier, which has a 512 MB memory limit and a cold start of 30 to 60 seconds after 15 idle minutes.
- Consequences: The Space sleeps when idle, so the demo needs a cold-start state and a warm-up request. Deployment pushes from GitHub Actions to the Space repo with a token secret.

## ADR-004: JSON serving artifact instead of pickle

- Status: accepted as a default with the plan (2026-12-04), to be confirmed in M2
- Context: Current artifacts are pickles. Loading a pickle can execute arbitrary code, and pickles break when the scikit-learn version changes.
- Decision: Export the WOE logistic regression as JSON (bin edges, WOE values, coefficients, intercept) and compute predictions with numpy. A test checks parity with scikit-learn within 1e-9.
- Consequences: The serving image does not need scikit-learn, pandas or SHAP. It starts faster and is smaller. Reason codes come directly from coefficient times WOE contributions.

## ADR-005: On-demand LLM summary with a hard spend cap

- Status: superseded by ADR-012 (2026-12-07). Never implemented.
- Context: The existing summarizer calls the Anthropic API. The owner set a limit of 1 to 2 dollars a month.
- Decision: The summary is generated only when a visitor presses a button. Results are cached. A server-side daily cap applies, and a hard spend limit is set in the Anthropic console. When either limit is reached, template text is returned. Only the PD, the tier and the reason labels are sent.
- Alternatives:
  - Template-only summaries in public, at no cost.
  - Removing the summarizer.
- Consequences: The API needs timeouts, error handling and a cap counter. The counter resets when the Space restarts, so the console limit is the real backstop.

## ADR-006: Lightweight MLOps

- Status: accepted (2026-12-04)
- Decision:
  - A config-driven training CLI.
  - Versioned artifacts with a manifest (data hash, config, metrics, git SHA), attached to GitHub Releases.
  - CI and a Docker image.
  - Binned input-drift logging with an offline PSI script.
- Alternatives:
  - MLflow tracking.
  - A full stack with a registry, scheduled jobs and Terraform.
  These were rejected as more to maintain than the project needs.
- Consequences: Drift monitoring covers inputs only. The project does not claim to monitor real-world accuracy, because no outcome labels come back from the demo.

## ADR-007: Two out-of-time test blocks

- Status: accepted (2026-12-04)
- Context: The audit (EVAL-01) found text in Notebooks 8 and 9 showing that earlier versions of the pipeline were evaluated on the January to June 2016 test split. Those versions used different models. No current model or threshold choice traces back to the test split. The new application-stage model has never been scored on any 2016 data.
- Decision:
  - January to June 2016, labeled with the standard 6-month buffer, stays the primary test block. Its history is recorded in this file.
  - July to December 2016 is a secondary out-of-time block that nobody has looked at. It is labeled with a 0-month buffer, because a 6-month buffer would push its maturity past the 2018-12-31 data cutoff. With a 0-month buffer, the 2016 default rate falls from 13.74% to 13.65% (`reports/metrics/leakage_buffer_sensitivity.csv`). The block is reported with that caveat.
  - Both blocks are scored once, after the deployed model is frozen. One evaluation script reads them.
- Alternatives:
  - The first-half block only.
  - The second-half block only, which has the cleanest independence but more label bias.
- Consequences: The training pipeline needs a third labeled block. The second-half loans must leave the unresolved live book.

## ADR-008: Accepted-only population is documented and compared, not corrected

- Status: accepted (2026-12-04)
- Context: The models learn from the 8% to 15% of applicants LendingClub approved (audit OBJ-03). The rejected-applications file has 27.6M rows but only eight columns, has no outcome, and has FICO missing for most rejected applications from 2015 on.
- Decision:
  - The model card states that the PD is conditional on approval under LendingClub's historical policy.
  - M2 adds a by-year comparison of accepted and rejected applicants on the shared fields (FICO, DTI, employment length, amount requested).
  - No reject inference is attempted.
- Alternatives:
  - A parcelling-style reject-inference sensitivity, rejected as too costly for its value given the columns available.
  - A limitation statement only, rejected as too weak an answer to a likely interview question.
- Consequences: Predictions for applicants unlike past approvals are extrapolation, and the demo says so.

## ADR-009: Application-time feature sets

- Status: proposed (2026-12-04). The orchestrator decided this within the approved M2 scope. The owner reviews it at the M2 gate.
- Context: ADR-001 and ADR-002 call for a full application-time model and a compact public model. The audit identified which columns are underwriting outputs (OBJ-01, OBJ-02), which are empty or constant in the training years (OBJ-06), and which encode information badly (OBJ-05, FIT-02).
- Decision:
  - **Excluded as underwriting outputs:** `grade`, `sub_grade`, `int_rate`, `installment`, `funded_amnt`, `funded_amnt_inv`, `verification_status`, `verification_status_joint`, `initial_list_status`, `disbursement_method`.
  - **Excluded as untrainable:** fields 100% missing in 2007 to 2014 (the joint-applicant, `sec_app_*` and newer bureau fields such as `open_acc_6m`) and fields with one value (`application_type`, `disbursement_method`). The demo accepts individual applications only.
  - **Excluded by policy:** `addr_state`, a fairness proxy, on the same grounds as `zip_code`. `emp_title` and `desc` are free text.
  - **Derived:**
    - `fico_score` is the midpoint of `fico_range_low` and `fico_range_high`, which replaces both.
    - `credit_history_months` is months from `earliest_cr_line` to the issue month.
  - **Compact set,** chosen in advance for being understandable, not searched on data: `fico_score`, `annual_inc`, `dti`, `loan_amnt`, `term`, `purpose`, `emp_length`, `revol_util`, `inq_last_6mths`, `credit_history_months`, `delinq_2yrs`, `acc_open_past_24mths`, and `home_ownership` in one of the two variants. That is 12 inputs, or 13 with home ownership.
  - **Full set:** every remaining application-time column, after the IV screen refit on the training window.
- Alternatives:
  - Choosing compact inputs by forward selection on validation AUC. This was rejected because the inputs would be harder to explain and the choice would add selection optimism.
  - Keeping `addr_state`. This was rejected because state is a known redlining proxy and its IV is 0.0027.
- Consequences: The public form has about 12 fields. All exclusions live in `config/config.yaml`, and a test checks them.

## ADR-010: M2 selection methodology

- Status: accepted (2026-12-04). The orchestrator decided these within the approved M2 scope. Each rule was committed to `config/config.yaml` (`model_selection`, commit `ab82c05`) before the first selection run.
- Context: The audit found that `liblinear` penalizes the intercept and that the current model understates risk (FIT-01, CAL-01). It also found that the training years mix two eras of bureau-field coverage (OBJ-06).
- Decision:
  - **Fit.** L2 logistic regression with `lbfgs`, which leaves the intercept unpenalized. L1 is dropped. C is the value with the best validation AUC. The one-standard-error rule is not used, because stronger regularization worsens the calibration slope.
  - **Training window.** The compact model is fitted on 2007-06 onward and on 2012-07 onward. The later window is taken unless the earlier one has a higher validation AUC with a bootstrap interval that excludes zero.
  - **Calibration.** Intercept shift and Platt scaling are fitted on January to June 2015 and compared with no calibration on July to December 2015 by log loss. A more complex method must lower log loss by more than 0.0001. The chosen calibrator is then refitted on all of 2015.
  - **Incremental value.** The base model is one-hot `sub_grade`. The added term is our model's logit. The likelihood-ratio test uses all of 2015, and the out-of-sample AUC gain fits on the first half and scores the second.
  - **Comparison models at test time.** Each comparison model is calibrated on 2015 with the deployed model's method, so Brier score and log loss compare like with like. AUC and KS do not depend on calibration.
  - **Adverse impact reference.** Only groups with at least 1,000 loans can be the reference group (`fairness.min_reference_group_n`). Before this, the 2-loan "OTHER" home-ownership group became the reference in some bootstrap resamples, which made the lower interval bounds of the other groups wrong. The point estimates were not affected.
- Results: `reports/metrics/m2/window_comparison.csv` and `calibration_choice.csv`. The window rule chose 2012-07 because the interval of the AUC difference included zero. The calibration rule chose intercept shift for all three deployable models, because Platt scaling did not clear the tolerance.
- Known limits, raised by the independent M2 review:
  - The out-of-sample incremental test on validation favours our model slightly. Its C and training window were chosen on all of 2015, while the one-hot `sub_grade` base has nothing to tune. The test-block gains have no such bias, because the combiners were fitted on 2015 and applied unchanged.
  - On the test blocks, the likelihood-ratio statistic (`in_sample_*` columns) refits on the block itself. It shows the added term is not zero on that block. The out-of-sample evidence is the AUC gain.
  - The primary block is not untouched. Earlier models were scored on January to June 2016, and its default rate was seen during M1 (ADR-007). No choice for the deployed model used it.
- Consequences: The deployed model trains on 405,287 loans issued from July 2012 to December 2014. Notebook 9's fairness tables keep their old behaviour unless they pass `min_reference_n`.

## ADR-011: Deployed model is the compact set without home ownership

- Status: accepted (2026-12-04, owner decision at the M2 gate).
- Context: On 2015 validation (`reports/metrics/m2/candidates_validation.csv`, `fairness.csv`), adding `home_ownership` raises AUC from 0.6700 to 0.6741. At a hypothetical 80% approval rate it lowers renters' approval rate relative to owners from 0.928 to 0.817, and at 70% to 0.745, below the four-fifths guideline. Renters' observed default rate is 15.9% against 11.7% for owners and mortgage holders.
- Decision:
  - The deployed model is `compact_no_home`: 12 inputs, trained from July 2012, calibrated by intercept shift (ADR-010). Version `pd-app-v1`.
  - The 0.03 AUC gap to the application-time LightGBM is reported as the measured cost of an interpretable, form-sized model. No input is added after seeing validation results. A loan-to-income input is listed as future work.
- Alternatives:
  - The compact model with `home_ownership`. Rejected: a gain of 0.004 AUC does not justify a known wealth and race proxy that pushes renters below the four-fifths guideline.
  - Adding loan-to-income now. Rejected: it would be chosen after seeing validation, which weakens the claim that the inputs were fixed in advance.
- Consequences: The demo form has 12 fields. The model card reports the renter approval ratio and the region ratios. `home_ownership` is still audited as a fairness proxy.

## ADR-012: Template-only summaries, application-model scoring CLIs, and the benchmark notebooks' reuse of 2016

- Status: accepted (2026-12-07, owner approval of the acceptance-audit remediation).
- Context: The final acceptance audit (2026-12-07) found:
  - The summarizer fell back to a paid LLM call for 97.8% of loans, because templates covered 13 of 27 reason codes. Without an API key it raised an error, so Notebook 12 failed. ADR-005's spend cap was never built.
  - `scripts/run_pipeline.py` and `scripts/compute_psi.py` scored the origination-time benchmark `lr_model_v1.pkl`, which uses grade and interest rate.
  - The committed outputs of Notebooks 1 to 12 were older than the code.
- Decision:
  - **Summaries.** One template fills in the PD, the risk tier and the reason-code labels (`src/pipeline/summarize.py`). It names no direction ("higher", "lower") and no approve or decline recommendation, so it says nothing the model output does not contain. The `anthropic` and `python-dotenv` dependencies, `.env.example`, the `llm_summarizer` config and the fallback-rate check are removed.
  - **Scoring CLIs.** Both scripts score `pd-app-v1` from its JSON artifact with `ArtifactScorer`, after the manifest check. They validate input and stop with a message on an empty file, missing columns, non-numeric or infinite numbers, impossible values or unparseable dates. Unseen categories and out-of-range values are scored and reported as warnings. The PSI reference is the 2015 validation population, as in the test evaluation.
  - **Benchmark notebooks and 2016.** Notebooks 8, 9, 10 and 12 score the origination-time benchmark on `data/processed/test.csv` (January to June 2016). They were re-executed on 2026-12-07 so that their committed outputs match the code. This is further use of the primary block, recorded here as CLAUDE.md section 3 requires. Its reason is output reproduction only. No model, input, threshold or calibration choice was made from it, `pd-app-v1` was not scored on any 2016 data, and `evaluate_test` was not run.
- Alternatives:
  - Keep the LLM with a fallback to a generic sentence when no key is set. Rejected: it keeps a paid external call and a dependency for a feature the project no longer needs.
  - Leave the benchmark notebooks' outputs as they were. Rejected: they were produced by older code and did not match it.
- Consequences: Summaries are deterministic and need no key or network. The scoring CLIs and the README describe the same model. The benchmark notebooks' numbers moved by at most a few units in the fourth decimal (for example, benchmark LR test AUC 0.7102 to 0.7101).

