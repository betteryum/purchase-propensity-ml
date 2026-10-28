# Project Charter

**Status:** Draft  
**Phase:** Phase 1 — Problem Definition and Official Baseline  
**Last updated:** YYYY-MM-DD

## 1. Project Summary

This project develops a leakage-safe purchase propensity model using
Google Analytics ecommerce session data.

The model will use browsing behavior available before a prediction cutoff
to estimate whether a user will purchase during a future label window.

## 2. Business Problem

### Decision Maker

Who would use the model output?

[TODO]

### Business Action

What action would be taken using the prediction?

Example: rank users for a limited marketing campaign.

[TODO]

### Prediction Output

What will the model produce?

Example: one purchase probability for each eligible user.

[TODO]

## 3. Prediction Question

> Using information available before a defined prediction cutoff, can we
> predict whether an eligible user will purchase during a future label window?

## 4. Unit of Prediction

Possible options:

- User
- Session
- User at a specific prediction cutoff

**Current decision:** [TODO]

**Reason:** [TODO]

## 5. Prediction Timing

### Observation Window

What historical period will be used to create features?

[TODO — finalized during Phase 2]

### Prediction Cutoff

At what moment would the model run?

[TODO]

### Label Window

What future period will define whether a purchase occurred?

[TODO — finalized during Phase 2]

## 6. Target Definition

Preliminary target:

- `1`: user completes at least one transaction during the future label window
- `0`: user completes no transaction during the future label window

This definition is provisional until the prediction timing audit is complete.

## 7. Eligible Population

Which users should receive a prediction?

[TODO]

Possible considerations:

- Minimum observable history
- Anonymous versus identified users
- Users who already purchased
- Users with no activity during the observation period

## 8. Costs of Prediction Errors

### False Positive

A user is targeted but does not purchase.

Possible cost:

- Wasted marketing budget
- Customer annoyance

### False Negative

A user is not targeted but would have purchased after receiving an offer.

Possible cost:

- Missed incremental revenue

## 9. Success Criteria

### Business-Oriented Criteria

- Model ranks likely purchasers above unlikely purchasers
- Top-ranked users show higher purchase rates than the overall population
- Scores can support a limited marketing capacity

### Technical Criteria

- No feature uses information produced after the prediction cutoff
- Dataset construction is reproducible
- Models use temporal validation
- Experiments are tracked
- Batch scoring can run from a documented command

## 10. In Scope

- BigQuery SQL data preparation
- Python machine-learning pipelines
- Controlled model and feature experiments
- Ranking and probability evaluation
- Batch scoring
- Tests and CI
- Documentation and portfolio presentation

## 11. Out of Scope

- Real-time serving
- Causal estimation of marketing treatment effects
- Production advertising platform integration
- Distributed processing infrastructure without demonstrated need
- Claiming that purchase propensity equals campaign incrementality

## 12. Constraints

- Public historical dataset
- Limited compute budget
- No live marketing intervention data
- No verified customer identity beyond available dataset identifiers
- Project timeline of approximately one to two months

## 13. Open Questions

- What is the correct unit of prediction?
- When exactly should the prediction be made?
- What observation and label windows are appropriate?
- Which fields are available at prediction time?
- Does the official baseline contain prediction-time leakage?
- Which metric best represents marketing usefulness?

## 14. Phase 1 Exit Criteria

- [ ] Business problem is clearly stated
- [ ] Decision maker and model action are identified
- [ ] Preliminary prediction unit is documented
- [ ] Official baseline has been reproduced
- [ ] Prediction-time limitations have been audited
- [ ] Remaining Phase 2 decisions are documented