# Progress

## Current state

- Milestone: M1 done (audit accepted 2026-12-04, PR #2). Decisions recorded as ADR-007 (two test blocks) and ADR-008 (accepted-only population documented and compared).
- Next: M2, ML remediation and model selection.

## Log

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
