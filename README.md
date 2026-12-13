# AdScope – AI-Powered Marketing Budget Allocation Agent

AdScope is an AI-powered marketing budget allocation agent designed to support data-driven advertising decisions. It analyzes campaign evidence, predicts performance, evaluates constraints, and generates budget allocation recommendations with supporting explanations.

The goal is to help marketers make more informed decisions about where to allocate advertising budgets while accounting for evidence reliability and campaign-specific constraints.

## Key Features

- **Data-driven allocation:** Processes marketing campaign data to generate budget allocation recommendations.
- **Machine Learning:** Uses an Extra Trees model to estimate campaign performance.
- **Evidence-aware decisions:** Distinguishes between confirmed and pending evidence using different confidence weights.
- **Constraint checking:** Considers campaign objectives and secondary performance metrics when making allocation decisions.
- **Creative recommendations:** Suggests creative improvements and controlled A/B testing opportunities.
- **Decision explanations:** Produces rationales and supporting evidence for allocation recommendations.
- **Evaluation workflow:** Includes structural and constraint validation for generated outputs.

## Architecture

AdScope follows a hybrid approach that combines machine learning with deterministic decision-making logic.

```text
          Marketing Input Data
                   |
                   v
             Data Processing
                   |
                   v
          Feature Preparation
                   |
                   v
          Extra Trees Model
                   |
                   v
        Performance Estimation
                   |
                   v
        Deterministic Planner
                   |
          +--------+--------+
          |                 |
          v                 v
    Constraint Checks   Evidence Weighting
          |                 |
          +--------+--------+
                   |
                   v
          Budget Allocation
                   |
          +--------+--------+
          |        |        |
          v        v        v
       Rationale  Creative  Comparisons
                 Suggestions
                   |
                   v
              output.csv
```

## Technology Stack

- **Language:** Python
- **Machine Learning:** Scikit-learn
- **Model:** Extra Trees
- **Data Processing:** Pandas, NumPy
- **Evaluation:** Custom validation workflow

## Project Structure

The repository contains the agent implementation, model-related code, evaluation workflow, and supporting documentation.

```text
AdScope/
├── README.md
├── agent/
├── evaluation/
├── models/
├── docs/
└── requirements.txt
```

*The structure above is illustrative; actual directories may differ.*

## Output

The agent generates an `output.csv` containing structured decision information, including:

- Case and allocation details
- Allocated and unallocated budget
- Decision metrics
- Creative recommendations
- Campaign comparisons
- Evidence references
- Decision rationale

## Evaluation

The current evaluation workflow focuses on:

- Output schema validation
- Structural correctness
- Budget and allocation constraints
- Required decision fields
- Output consistency

**Important:** Structural validation does not establish that AdScope produces better business outcomes than alternative allocation strategies. A historical backtesting comparison against an equal-budget allocation baseline is a planned improvement.

## Current Limitations

- Heuristic evidence weights and penalties require further statistical calibration.
- Funding decisions do not yet have a fully explicit, quantified flip-threshold explanation.
- Performance has not yet been demonstrated to outperform an equal-split baseline.
- Client-facing explanations can be made more specific and traceable to underlying evidence.

## Future Improvements

- Implement historical backtesting.
- Compare allocations against equal-split and other baseline strategies.
- Add confidence intervals and statistical significance testing.
- Calibrate evidence weights using historical performance.
- Introduce explicit decision thresholds and counterfactual explanations.
- Improve the traceability of recommendations to source evidence.

## Motivation

AdScope explores how machine learning, evidence-based decision-making, and deterministic business rules can work together to solve a practical marketing optimization problem.

It is a prototype intended to demonstrate an approach to intelligent marketing budget allocation, with further validation and improvements needed before production deployment.

## Author

**Ghanashyam B**  
B.Tech – Artificial Intelligence and Data Science

GitHub: [Ghanashyam-bit-beep](https://github.com/Ghanashyam-bit-beep)

---

*Built as a machine learning and decision-support project.*
