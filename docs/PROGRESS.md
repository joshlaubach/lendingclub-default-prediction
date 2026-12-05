# Progress

## Current state

- Milestone: M2 close-out. The model `pd-app-v1` is frozen and both 2016 test blocks have been scored once.
- Next: independent review of the M2 diff, the report fixes DOC-01 to DOC-10, then the M2 pull request.

## Log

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
