# Decision 001 — Prediction Timing

**Status:** Proposed  
**Date:** YYYY-MM-DD  
**Decision owner:** Youming Li  
**Related phase:** Phase 1

## Context

The official Google tutorial predicts whether a session contains a
transaction using information from that session.

Our intended business problem is different: use previously observed behavior
to decide which users should be selected for future marketing activity.

A prediction-time definition is required before feature engineering begins.

## Decision Required

Define:

- Unit of prediction
- Prediction cutoff
- Observation window
- Label window
- Eligible population
- Fields available at prediction time

## Options

### Option 1 — Same-Session Prediction

Use behavior within the current session to predict whether the same session
will contain a transaction.

**Advantages**

- Similar to the official tutorial
- Straightforward baseline
- Easier dataset construction

**Disadvantages**

- Prediction moment may be ambiguous
- Some features may occur after purchase intent is already evident
- Limited fit with pre-campaign audience selection

### Option 2 — User-Level Future Purchase Prediction

Use behavior before a cutoff to predict whether the user purchases during a
future label window.

**Advantages**

- Better aligned with marketing audience selection
- Clear separation between features and labels
- Supports leakage-safe feature construction

**Disadvantages**

- More complex SQL
- Requires choices about observation and label windows
- Some users may not have enough history

### Option 3 — Session-Start Prediction

Use only information available at the beginning of a session to predict
whether that session converts.

**Advantages**

- Clear operational prediction time
- Could support session-level personalization

**Disadvantages**

- Fewer behavioral features available
- Different business action from campaign audience selection

## Evidence

### Official Documentation

- [TODO]

### Official Baseline Behavior

- [TODO]

### Dataset Inspection

- [TODO]

### Industry or GitHub Reference

- [TODO]

### Our Experiment Results

Not yet available.

## Decision

[TODO after baseline and leakage audit]

## Reason

[TODO]

## Consequences

### Enables

[TODO]

### Limitations

[TODO]

## Revisit Trigger

Reconsider this decision if:

- User history is too sparse
- The selected windows produce too few positive labels
- Dataset date coverage prevents temporal validation
- The intended business action changes

## Related Work

- Related issue: `[TODO]`
- Related experiment: Not applicable yet
- Related pull request: `[TODO]`