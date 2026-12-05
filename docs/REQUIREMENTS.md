# Requirements

Approved by the project owner on 2026-12-04. Changes need the owner's approval and a dated entry in section 6.

## 1. Purpose

Turn this research project into a production-style ML system that supports applications for ML Engineer and Data Scientist roles. The owner must be able to explain and defend every part of it in a technical interview.

## 2. Confirmed requirements

| Area | Requirement |
|---|---|
| Target roles | ML Engineer and Data Scientist, weighted equally. |
| Prediction objective | Probability of charge-off within 24 months of issue, estimated at the pre-underwriting application stage. LendingClub's `grade`, `sub_grade`, `int_rate`, `installment` and other underwriting outputs are excluded from the deployed model. |
| Benchmark | A separate pricing-aware model that includes LendingClub's grade and rate, used to test whether the deployed model adds predictive value beyond LendingClub's own assessment. |
| Public model | A compact model with about 10 to 12 inputs a website visitor can understand and enter, plus preset hypothetical borrowers. Its accuracy cost against a full application-time model is measured and reported. |
| `home_ownership` | Fit with and without it on train and validation only. Report the change in AUC and in the adverse impact ratio. The owner decides at the M2 gate. |
| LLM summary | Kept as an on-demand button, using a low-cost model, with caching, a server-side daily cap and a hard spend limit of 1 to 2 dollars a month set in the Anthropic console. Falls back to template text when the cap is reached. |
| Hosting | API on Hugging Face Spaces (Docker, free tier). Website on Vercel. No other paid infrastructure. |
| Website | Portfolio repo `joshlaubach/joshua-laubach-portfolio` (Vite, React, TypeScript, shadcn/ui, Tailwind, synced with Lovable). A new `/projects/lendingclub` page following the existing project page pattern. Changes arrive as a pull request. |
| MLOps | Config-driven training CLI, versioned artifacts with a manifest (data hash, config, metrics, git SHA), artifacts attached to GitHub Releases, CI, Docker image, binned input-drift logging. No MLflow, no infrastructure as code. |
| Workflow | One milestone at a time, with each significant decision explained. One branch and pull request per milestone. The owner approves each milestone gate. |
| Timeline | A live, linked demo in 2 to 3 weeks from 2026-12-04. |

## 3. Defaults approved with the plan

- The public API has no authentication. It has a per-IP rate limit, a request body size limit, and CORS restricted to the Vercel site (plus localhost during development).
- Requests are never stored. Logs hold a request ID, latency, model version and binned feature values for drift checks. Raw inputs and IP addresses are not logged. The demo tells visitors not to enter real personal data.
- The served logistic regression is exported to JSON (bin edges, WOE values, coefficients, intercept). The API does not unpickle files. A test checks that JSON-based predictions match scikit-learn's within 1e-9.
- Reason codes are exact per-input contributions of the form `coefficient × (WOE − reference WOE)`, computed at serving time. Their wording does not imply causation.
- Risk tier cut points are kept only with a documented rationale. Tiers are labeled as educational.
- All selection uses the 2015 validation split.
- Two test blocks are scored once each, after the model is frozen at the end of M2 (ADR-007):
  - January to June 2016 (primary), with its earlier reuse documented.
  - July to December 2016 (secondary), labeled with a 0-month buffer.
- Test coverage of at least 80% on pipeline, feature, serving and API code. Plotting code is exempt.

## 4. Exclusions

- No approval policy, decision service or automated retraining.
- No public batch-scoring endpoint (batch scoring stays a CLI).
- No storage of visitor data.
- No Kubernetes, feature store, MLflow server or infrastructure as code.
- The demo is an educational portfolio piece and is never presented as a validated lending system.

## 5. Open items

| Item | Needed by |
|---|---|
| Live Vercel URL or custom domain (for CORS) | M3 |
| Hugging Face username and a write token stored as a GitHub secret | M4 |
| Confirmation that `.env` holds a valid Anthropic key, and that the console spend limit is set | M3 |

## 6. Change log

| Date | Change | Approved by |
|---|---|---|
| 2026-12-04 | Initial requirements | Owner |
| 2026-12-04 | M1 gate: two out-of-time test blocks (ADR-007); accepted-only population documented and compared, no reject inference (ADR-008) | Owner |
| 2026-12-04 | M2 gate: deployed model is the compact set without `home_ownership`; the LightGBM gap is reported, no input added (ADR-011) | Owner |
