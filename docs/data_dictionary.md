# Data Dictionary

**Status:** Draft  
**Dataset:** Google Analytics Sample Ecommerce Dataset  
**Phase:** Phase 1

> Do not complete field definitions from memory. Every definition should be
> checked against the official schema or verified using a query.

## 1. Dataset Overview

### Official Dataset Name

[TODO]

### BigQuery Location

[TODO]

### Available Date Range

[TODO]

### Table Pattern

[TODO]

### Dataset Description

[TODO]

## 2. Table Grain

What does one row represent?

[TODO]

Possible interpretation to verify:

- One row may represent one session
- Repeated records may contain hits, products, promotions, or custom dimensions

## 3. Important Identifiers

| Field | Meaning | Level | Null Allowed? | Official Source |
|---|---|---|---:|---|
| `fullVisitorId` | TODO | TODO | TODO | TODO |
| `visitId` | TODO | TODO | TODO | TODO |
| `visitStartTime` | TODO | TODO | TODO | TODO |
| `date` | TODO | TODO | TODO | TODO |

## 4. Outcome Fields

| Field | Meaning | When Available | Leakage Risk | Notes |
|---|---|---|---|---|
| TODO | TODO | TODO | TODO | TODO |

Questions to answer:

- Which field indicates a transaction?
- Is the transaction field defined at session or hit level?
- When does the field become available?
- Can the field be used only as a label?

## 5. Candidate Feature Groups

### Traffic Acquisition

| Field | Meaning | Prediction-Time Availability | Notes |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

### Device

| Field | Meaning | Prediction-Time Availability | Notes |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

### Geography

| Field | Meaning | Prediction-Time Availability | Notes |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

### Session Behavior

| Field | Meaning | Prediction-Time Availability | Notes |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

### Historical User Behavior

These fields may need to be constructed by aggregating earlier sessions.

| Derived Feature | Definition | Required History | Notes |
|---|---|---|---|
| TODO | TODO | TODO | TODO |

## 6. Potential Leakage Fields

| Field | Why It May Leak | Allowed Use |
|---|---|---|
| TODO | TODO | Label only / excluded / under investigation |

## 7. Missing Values

For each important field, determine whether missing means:

- Not applicable
- Not observed
- Unknown
- Zero activity
- Data collection limitation

| Field | Missing Rate | Likely Meaning | Planned Treatment |
|---|---:|---|---|
| TODO | TODO | TODO | TODO |

## 8. Initial Data Quality Checks

- [ ] Date range verified
- [ ] Row grain verified
- [ ] User identifier inspected
- [ ] Session identifier inspected
- [ ] Duplicate logic checked
- [ ] Transaction frequency calculated
- [ ] Missingness summarized
- [ ] Nested and repeated fields identified
- [ ] Prediction-time availability documented

## 9. References

See [`references/references.md`](../references/references.md).