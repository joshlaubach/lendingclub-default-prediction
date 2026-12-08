# Progress

## Current state

- Milestone: M2 complete on `feat/m2-application-model`, plus the approved remediation of 2026-12-07 (uncommitted, awaiting the owner's review). M3 to M5 are not built.
- `pd-app-v1` is the application-time deployment candidate. It is not approved for production lending.

## Log

### 2026-12-07: Remediation after the final acceptance audit

Scope approved by the owner: P0-1, P1-1 to P1-4 and a narrow cleanup. No model, population definition or frozen result changed.

Changes:
- `scripts/run_pipeline.py` and `scripts/compute_psi.py` score with `pd-app-v1` through `ArtifactScorer`, which reads the JSON artifact and checks its SHA-256. Bad input exits with code 2 and a message naming the column and data row.
- The LLM summary path, `anthropic`, `python-dotenv`, `.env.example` and the `llm_summarizer` config are removed. `summarize_loan` fills a fixed template.
- Removed duplicated helpers in `select.py` and `select_reports.py`, `pipeline_diagnostics.py`, and two unused config keys. The population cache key hashes the same as before.
- `psi_bins` rejects an empty input or a constant reference.
- `scipy` and `pytest-cov` are pinned in `requirements.txt`.
- README rewritten with reproduction steps; `MODEL_CARD.md` added; ADR-005 superseded by ADR-012.
- Notebook 05's crash on a deleted file is fixed. Notebooks 01 to 12 were re-executed in fresh kernels. Notebooks 08 to 12 score the legacy benchmark on the 2016 block, recorded in ADR-012. `pd-app-v1` was not scored on 2016 data and `evaluate_test` was not run.

Discrepancies from the audit:
- `leakage_handoff_summary.csv` unresolved count differed by 2,749 rows. The committed file predated commit `493f7a0`, which moved the "Does not meet the credit policy" loans into their own group. Labeled counts were identical.
- The 0.0043 calibration difference in `m2/candidates_validation.csv` sits only in the `legacy_origination_lr` row, because the local legacy pickle predated the current code. All `pd-app-v1` rows matched.

Verified:
- 334 tests pass.
- `models/pd-app-v1/artifact.json` SHA-256 equals the value in `test_evaluation.json`. Nothing under `reports/metrics/m2/` changed.
- Scoring `data/processed/val.csv` through the new CLI path gives AUC 0.670018 against the recorded 0.670019 (float32 storage in the M2 pipeline).
- Benchmark LR test AUC moved from 0.7102 to 0.7101 after the legacy pickle was rebuilt.
- Clean-environment reproduction: a fresh clone of `169efd8` with the remediation applied, a new virtual environment from `requirements.txt` (no `anthropic` or `python-dotenv` installed), README steps 3 and 4 (Notebooks 1 to 6, `select run`, `reject-compare`, `finalize`). Features, bin edges, WOE values, coefficients, intercept, calibration shift, input schema and validation metrics of the rebuilt `pd-app-v1` equal the frozen artifact. Scoring 20,000 validation rows with both gives identical PDs, tiers and reasons. Only metadata differs: build time, commit, dirty flag, and `config_sha256` (whole-file hash; the config lost dead keys). The population-section hash is `7d1482590a41...` in both. In `candidates_validation.csv` only the `legacy_origination_lr` row differs, because the committed row was scored with an older legacy pickle.
- README and MODEL_CARD: population counts now cite `population_counts.csv`, the 0.99-point under-prediction is stated, and LightGBM is labeled an exploratory challenger.

### 2026-12-04: M2 review and close-out

Agents:
- Sonnet `mle-reviewer`, read-only: independent review of the M2 diff at `2089bf8`. Result: approve with warnings, no Critical or High findings, 4 Medium and 11 Low.
- Sonnet, worktree `m2/review-fixes`: fixed the 4 Medium findings and L4, L7, L8, L11.
- Sonnet, worktree `m2/docfix`: fixed DOC-01 to DOC-10 in the reports, the README and the notebook templates that generate them. No notebook was run.
- Opus: confirmed M1 to M3 in the code before delegating, checked both diffs and every number the doc fixes added, merged, and recorded L1, L2 and L10 as known limits in ADR-010.

Review fixes:
- The test-evaluation attempt ledger has a fixed location (`reports/metrics/m2/test/attempt_log.csv`). Any earlier attempt, including a crashed one, blocks a new run without `--rerun-reason`. A rerun writes to `attempt_<n>/` and never overwrites.
- `evaluate_test` refuses an artifact whose `raw_data_sha256` differs from the current raw file. New artifacts also record a hash of the population config sections. `pd-app-v1` predates this, so it gets a warning.
- The adverse impact ratio is undefined (NaN, `no_eligible_reference`) when no group meets the reference floor, instead of using a small group.

Verified by the orchestrator:
- The full suite on the merged branch has 322 passing tests.
- Against the real ledger, with the data loader replaced so it raises, `run_evaluation` refused both the default output folder and a different one. The ledger was unchanged and the loader was never reached. The raw-data hash check passed.
- The validation gap of 0.0049 (`gbm_comparison.csv`) and the `home_ownership` weight share of 0.0591 (`lr_coefficients.csv`), both added to the reports, match their files.
- `models/scores_2016.csv` was deleted locally (ENG-08).

Owner-reported defect, fixed after the pull request opened:
- The validation incremental test built the eval half's `sub_grade` indicators with a separate `get_dummies(drop_first=True)`. When the eval half lacked the fit half's reference level, a different level was dropped, and its loans were scored as the reference.
- Both paths now use one helper, `level_indicators`, coded on the fitted levels. A regression test reproduces the owner's example: before the fix the eval base AUC was 0.346, after it is above 0.6.
- Effect on reported numbers: none. On the real 2015 data, both halves hold all 35 sub-grades with reference A1. The old and new eval-half matrices are identical. The test-block path already used the stored levels.

Deferred:
- L5, input type checks, goes to M3 with the API schema.
- L6, the population cache key, and L9, reporting the achieved approval rate, are recorded here for later.
- Notebook 2, cell 38 still says July to December 2016 is in the live book. It is corrected in M6.

### 2026-12-04: M2 freeze and test evaluation

Owner decision at the M2 gate: the compact model without `home_ownership`, with the LightGBM gap reported and no input added (ADR-011).

Runs:
- `python -m src.pipeline.finalize` at commit `2bc8141`. Parity between the JSON scorer and scikit-learn on 20,000 validation rows: largest difference 1.67e-16 (`reports/metrics/m2/parity.json`). The artifact and comparison-model hashes were re-checked against the manifest by a separate script.
- `python -m src.pipeline.evaluate_test --artifact models/pd-app-v1 --confirm-frozen`, once. `reports/metrics/m2/test/attempt_log.csv` has one row. `test_evaluation.json` records `git_dirty: true`: the only uncommitted files were the untracked finalize outputs `parity.json` and `final_model_summary.json`.

Results are in `reports/metrics/m2/test/`. They are final: nothing is retuned after this run.

### 2026-12-04: M2 selection on validation

Agents:
- Sonnet, worktree `m2/data-layer`: config exclusions, population splits, derived features, accepted vs rejected comparison, TEST-02.
- Sonnet, worktree `m2/model-layer`: `lbfgs` fit, calibration, benchmarks, incremental-value tests, JSON export and numpy scorer with the parity test.
- Sonnet, worktree `m2/select`: the selection CLI.
- Sonnet, worktree `m2/finalize`: the final export and the single-use test evaluation.
- Opus: shared modules (`prepare.py`, `candidates.py`, `metrics.py`), pre-registered rules, reviews, merges, real-data runs, the attempt log and the adverse-impact fix.

Verified by the orchestrator:
- Each agent's test count was re-run in its worktree before merging. After all merges, the full suite has 305 passing tests.
- On the real data, `prepare_populations` reproduces the audit counts exactly: 2,260,701 raw rows, 33 blank rows, 1,116,432 labeled, 2,749 legacy, train 463,596, validation 421,095.
- The application-time LightGBM's validation AUC was checked for leakage. No single input has a validation AUC above 0.61. The largest gain shares are FICO, income, accounts opened in 24 months, term and loan amount.

Runs: `python -m src.pipeline.select run` (twice; the second after the adverse-impact fix, all model metrics identical) and `python -m src.pipeline.select reject-compare`. Outputs are in `reports/metrics/m2/`. The test blocks were not built.

### 2026-12-04: M1 audit

Agents:
- Haiku Explore: test suite and dependencies.
- Haiku Explore: feature timing.
- Haiku Explore: docs and code quality.
- Sonnet general-purpose: methodology review.
- Opus: orchestration, re-checking of the High findings, writing the report.

Tests run:
- `pytest tests/ --cov=src`: 111 passed. Coverage is 60.1% overall and 84.5% excluding plotting code.
- `uvx pip-audit -r requirements.txt`: no known vulnerabilities.

Environment change: `pytest-cov` 7.1.0 installed in `.venv` (owner approved). It will be pinned in M4.

Result: `docs/AUDIT.md` has 5 High, 16 Medium and the rest Low findings. The methodology agent's analysis scripts live in the session scratchpad, not the repository, so M2 reproduces any number it reports.

Doc fixes made during M1:
- `CLAUDE.md` now separates the current model from the target state.
- `docs/ROADMAP.md` now describes the 2,749 legacy loans correctly. They are old enough to label but unlabeled.

### 2026-12-04: Discovery and M0

Discovery:
- Four rounds of questions with the owner, recorded in `docs/REQUIREMENTS.md`.
- Read-only reconnaissance by three Haiku agents covering `src/`, the notebooks, tests, config and the environment.
- A read-only review of the portfolio repo.

Environment facts found:
- Python 3.14.6 in `.venv`. Every pin in `requirements.txt` is installed at its exact version. xgboost 3.4.1 is also installed but not pinned.
- Raw data and model artifacts exist locally, so retraining is possible.
- The test suite has 106 test functions in 16 files. They were not run during discovery.

M0 actions:
- Discarded the kernel-metadata-only changes in notebooks 3 and 4 (owner approved).
- Fast-forwarded `main` to `origin/main` (commit `9dd1e44`).
- Created `CLAUDE.md`, `docs/REQUIREMENTS.md`, `docs/ROADMAP.md`, `docs/DECISIONS.md` and `docs/PROGRESS.md`.

Tests run: none (documentation only).

Agents used: Opus 5.5 as orchestrator. Haiku Explore agents (3, read-only) for reconnaissance.

## Open items

See `docs/REQUIREMENTS.md`, section 5.
