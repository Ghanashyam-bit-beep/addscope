# AdScope AI

Evidence-grounded marketing campaign planning agent for HackerRank Orchestrate December 2026.

## Setup

From repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r code/requirements.txt
```

Optional remote image understanding:

```bash
cp code/.env.example code/.env
# Set OPENAI_API_KEY and ENABLE_VISION=1. Keep .env private.
```

The default run is offline and reproducible. It reads the supplied CSV, campaign briefs, SQLite evidence stores and local media. It uses date-cutoff-aware evidence retrieval, settled primary/secondary reports, empirical efficiency scoring, spend caps, A/B arm reconstruction, and creative metadata/video-segment inspection. Numerical constraints are computed in Python; an optional vision-language model inspects selected image assets when explicitly enabled.

## Run

From repository root:

```bash
python3 code/main.py
python3 code/evaluation/main.py
```

Or run a sample:

```bash
python3 code/main.py --input dataset/sample_marketing_requests.csv --output sample_agent_output.csv
```

## Architecture

- `adscope/data.py`: SQLite and campaign-brief retrieval.
- `adscope/agent.py`: per-request investigation, metric reconstruction, comparisons, budget allocation and rationale.
- `adscope/creative.py`: local creative metadata and optional VLM inspection.
- `evaluation/main.py`: independent structural, eligibility, budget and constraint checks.
- `traces/`: JSONL decision traces and run summary.

## Important limitations

- Offline mode does not call a hosted LLM or VLM. The campaign-local ExtraTrees model supplies an additional performance estimate; creative inspection uses observed ad copy, local image metadata and video segment metrics.
- The local scoring engine is an evidence-ranking heuristic, not a validated causal or future-performance model. Historical performance is not proof that additional spend will reproduce the same results.
- When no eligible option has settled qualifying outcomes, the agent leaves budget unallocated.
- Completed A/B tests are reconstructed from their assigned delivery arms; conclusions are descriptive and do not claim causality beyond the supplied assignment design.
- Any enabled remote model usage must be measured and reflected in `evaluation/usage_report.md`.

## Reproducibility

Input datasets are read-only. The full run writes `output.csv` at repository root and a JSONL trace plus summary under `code/traces/`. The evaluator writes one verdict per case to `code/evaluation/evaluation.md`.
