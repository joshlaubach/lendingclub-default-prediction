# Deployment Demo (Origination-Time Benchmark)

This report is written by Notebook 12. It describes the notebook's demo pipeline for the
origination-time benchmark, `models/lr_model_v1.pkl`, which uses LendingClub's grade and
interest rate. The application-time model, `pd-app-v1`, is scored by
`scripts/run_pipeline.py` and monitored by `scripts/compute_psi.py`; see `README.md` and
`MODEL_CARD.md`. Neither is approved for lending decisions.

## Batch Scoring

`score_legacy_batch` in `src/pipeline/score.py` loads `models/woe_map_v1.pkl` and
`models/lr_model_v1.pkl` (no refitting), applies the WOE transform and scores with the LR
model. Risk-tier boundaries are in `config.yaml` under `scoring` and are an illustrative
policy.

## Drift Monitoring

PSI of the January to June 2016 predicted-PD distribution against the 2007 to 2014 train
population, alert threshold 0.25:
0.0332 (within threshold).

## Model Versioning

The WOE map and LR model (`woe_map_v1.pkl`, `lr_model_v1.pkl`) are fitted together and
must be kept in sync. They are rebuilt by Notebooks 5 and 6.

## Borrower Summaries

`src/pipeline/summarize.py` fills one template from the predicted PD, the risk tier and
the reason codes. It needs no API key and calls no external service. The text is
illustrative and is not an adverse action notice. Examples: `reports/sample_summaries.md`.
