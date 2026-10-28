# Phase 1 — Official Baseline Reproduction

**Status:** Not started  
**Source:** Google BigQuery ML purchase prediction tutorial  
**SQL:** `sql/01_official_baseline.sql`

## 1. Purpose

Reproduce the official baseline before designing the independent Python
machine-learning workflow.

The objective is to understand the official workflow, not to treat it as the
final project design.

## 2. Official Business Question

How does the official tutorial describe the prediction problem?

[TODO]

## 3. Prediction Unit

What does one model row represent?

[TODO]

## 4. Label

| Item | Definition |
|---|---|
| Label field | `[TODO]` |
| Positive class | `[TODO]` |
| Negative class | `[TODO]` |
| Time at which label is known | `[TODO]` |

## 5. Features

| Feature | Meaning | Available at Prediction Time? | Concern |
|---|---|---:|---|
| TODO | TODO | TODO | TODO |

## 6. Data Split

How does the official tutorial divide training and evaluation data?

[TODO]

Questions:

- Is the split temporal?
- Is the split random?
- Can the same user appear in multiple splits?
- Is there a separate final test period?

## 7. Model

| Item | Value |
|---|---|
| BigQuery ML model type | `[TODO]` |
| Important configuration | `[TODO]` |
| Class imbalance handling | `[TODO]` |

## 8. Evaluation Metrics

| Metric | Official Result | Our Result | Interpretation |
|---|---:|---:|---|
| TODO | TODO | TODO | TODO |

## 9. Reproduction Log

| Date | Query Section | Result | Notes |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

## 10. Differences From Official Result

[TODO]

Possible causes:

- Dataset version
- Date boundaries
- Query modifications
- Default model settings
- Evaluation query differences

## 11. Prediction-Time Audit

For every feature, ask:

1. When is the value generated?
2. Would it exist when the model is called?
3. Could it contain behavior occurring after the intended prediction moment?
4. Is it a predictor, label, or post-outcome field?

Findings:

[TODO]

## 12. Strengths of the Official Baseline

[TODO]

## 13. Limitations for Our Use Case

[TODO]

## 14. Reproduction Instructions

1. [TODO]
2. [TODO]
3. [TODO]

## 15. Completion Checklist

- [ ] Official tutorial read completely
- [ ] SQL sections understood
- [ ] Baseline query executed
- [ ] Model trained successfully
- [ ] Evaluation reproduced
- [ ] Features and label documented
- [ ] Prediction timing audited
- [ ] Limitations documented