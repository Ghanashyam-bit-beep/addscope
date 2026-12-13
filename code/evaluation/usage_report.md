# Model token usage and cost report

## Final full-dataset run

- Requests processed: 500
- External LLM provider/model: none (not configured)
- External VLM provider/model: none (not configured; optional image analysis remains disabled)
- External model calls: 0
- Input tokens: 0
- Output tokens: 0
- Total tokens: 0
- Estimated API cost: $0.00
- Average external model tokens per request: 0
- Average external API cost per request: $0.00

## Local machine-learning component

- Model: scikit-learn `ExtraTreesRegressor`
- Training: campaign-local historical delivery records with the same qualifying event, published and settled by the request cutoff; current case scopes are excluded from training.
- Candidate estimates generated: 1,107 across the 500 scored requests.
- Model inference calls: local Python calls; no provider tokens or API charges.

## Other local components

- Statistical aggregation, A/B arm reconstruction, budget optimization and validation: local Python.
- Creative evidence: ad copy/CTA metadata, local image metadata and supplied video-segment metrics.
- No hosted vision calls were made.

This report records actual usage for the submitted run. If hosted image understanding is enabled later, rerun all 500 requests and replace this report with actual provider-reported token usage and costs. Do not estimate or invent usage.
