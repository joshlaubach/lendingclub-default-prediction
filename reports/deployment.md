# Deployment

## Purpose and Limit

This is a demo of the batch scoring pipeline, drift monitoring, and borrower-summary
generator, not a complete production release process. It does not authorize automated
lending decisions.

## Batch Scoring

`python scripts/run_pipeline.py --input new_loans.csv --output scores.csv` loads
`models/woe_map_v1.pkl` and `models/lr_model_v1.pkl` (no refitting), applies the WOE
transform, and scores with the LR model. Risk-tier boundaries are in `config.yaml` under
`scoring`.

## Drift Monitoring

`python scripts/compute_psi.py --new_data new_loans.csv` computes the PSI of the new
population's predicted-PD distribution against train. Alert threshold: 0.25. Test (2016)
vs. train PSI in this run: 0.0331 (within threshold).

## Model Versioning

Models are tagged by version (`lr_model_v1.pkl`, `woe_map_v1.pkl`) and must be kept in
sync: the WOE map and LR model are fit together and are not interchangeable across
versions.

## Borrower Summaries

Hybrid template/LLM (`src/pipeline/summarize.py`). The template path needs no API key;
the LLM fallback requires `ANTHROPIC_API_KEY` and fires whenever a loan's reason codes
are not all covered by `SENTENCE_TEMPLATES`. Measured directly on the full 2016 test set
(Notebook 12, Section 3): 97.8% of loans need the fallback, only 2.2% are covered by
templates alone. `SENTENCE_TEMPLATES` would need to cover more of the frequent reason
codes in Notebook 10's frequency table, starting with `acc_open_past_24mths`, for the
template path to be the common case it was designed to be.

In a live run of twelve real loans (Notebook 12, Section 4), 3 of 12 LLM outputs (25%)
were caught by the non-discriminatory language check and replaced with a safe generic
sentence, a real catch, not a theoretical one.
