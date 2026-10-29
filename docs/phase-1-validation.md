# Phase 1 — Modeling Dataset Validation

**SQL:** `sql/05_validate_modeling_dataset.sql`
**Table under test:** `ml-project-513100.purchase_propensity.modeling_dataset_v1`
**Status:** Passed

## 1. Why validation is a separate stage

A SQL query can finish successfully and still create the wrong dataset. Phase 1
already produced an example: the first partitioned staging job reported success
while its historical partitions expired and the table exposed zero rows.

Therefore, “the query ran” is not the acceptance criterion.

Stage 05 translates the prediction contract into executable checks:

1. Is every row uniquely identified?
2. Were features calculated only from permitted historical dates?
3. Was the label calculated only from the intended future interval?
4. Are train, validation, and test outcome periods separated?
5. Are related feature values logically consistent?
6. Does the population change over time in ways that affect evaluation?

Most checks return violation counts. Zero means that the tested failure mode was
not found. It does not mean the entire dataset is universally perfect.

## 2. Check 1 — Shape, class balance, and split coverage

| Split | Modeling rows | Positive rows | Positive rate | First cutoff | Last cutoff |
|---|---:|---:|---:|---|---|
| Train | 2,216,532 | 3,635 | 0.1640% | 2016-09-05 | 2017-04-24 |
| Purged | 161,097 | 349 | 0.2166% | 2017-05-01 | 2017-06-12 |
| Validation | 205,112 | 403 | 0.1965% | 2017-05-15 | 2017-06-05 |
| Test | 259,007 | 551 | 0.2127% | 2017-06-19 | 2017-07-17 |

This proves that every expected split has rows, the cutoff boundaries were
assigned, validation and test contain positive examples, and purged rows are
explicitly identifiable.

### Why the positive rate matters

Training prevalence is approximately 0.164%: about 1.64 positives per 1,000
rows. A model predicting `0` for everyone would therefore achieve roughly
99.84% accuracy while identifying no future purchasers.

Accuracy cannot be the primary metric. Phase 2 should emphasize ranking and
capacity metrics such as PR AUC, precision/recall at Top-K, lift, and captured
positives at a fixed marketing selection rate.

Positive rates also change across splits. This may reflect seasonality, traffic
composition, or changing shopping behavior and supports chronological testing.

## 3. Check 2 — Primary-key uniqueness

| Measure | Result |
|---|---:|
| Row count | 2,841,748 |
| Distinct `(visitor_id, cutoff_date)` keys | 2,841,748 |
| Duplicate rows | 0 |

The declared grain is one row per visitor per cutoff. A duplicated key would
give that visitor extra training weight and could produce two scores in one
weekly marketing list.

This differs from the Stage 03 key check:

- Stage 03 tests uniqueness of session rows.
- Stage 05 tests uniqueness after sessions become visitor-cutoff rows.

`duplicate_rows = 0` confirms that aggregation and the future-label join did not
multiply modeling examples.

## 4. Check 3 — Feature-window boundaries

| Violation | Result |
|---|---:|
| Feature before historical window | 0 |
| Feature at or after window end | 0 |
| Feature at or after cutoff | 0 |
| Row without historical activity | 0 |

The table retains the minimum and maximum session dates used in each historical
aggregation. The checks compare those observed dates with the contract:

```text
[t - 31 days, t - 1 day)
```

- A minimum before the start would mean too-old history was included.
- A maximum at or after the exclusive end would use the availability-gap day or
  something later.
- A maximum at or after the cutoff would be direct future leakage.
- `sessions_30d < 1` would violate the eligibility rule.

All are zero, so every row follows the declared historical window and
eligibility rule.

Two upper-bound checks are retained deliberately. The feature-window-end check
protects the one-day engineering gap; the cutoff check protects the fundamental
past-versus-future boundary.

## 5. Check 4 — Label validity and label-window boundaries

| Violation | Result |
|---|---:|
| Label outside `{0, 1}` | 0 |
| Positive without future purchase date | 0 |
| Negative with future purchase date | 0 |
| Purchase before label-window start | 0 |
| Purchase at or after label-window end | 0 |

The binary label must be 0 or 1. A positive row must have supporting purchase
evidence, and a negative row must not have a stored future purchase date.

Every first purchase must satisfy:

```text
label_window_start <= purchase date < label_window_end_exclusive
```

For a 2017-06-19 cutoff, July 2 is included and July 3 is excluded. The
exclusive upper bound makes the boundary unambiguous.

All five counts are zero, so label, future purchase count, and first purchase
date agree with the 14-day definition.

## 6. Check 5 — Critical identifiers and categorical values

| Violation | Result |
|---|---:|
| Missing visitor ID | 0 |
| Missing cutoff date | 0 |
| Unassigned split | 0 |
| Missing last operating system | 0 |
| Missing last country | 0 |

Missing identifiers would prevent joins and audits. An `unassigned` row would
mean the CASE expression failed to cover an expected cutoff.

Last OS and country are non-null because Stage 03 maps source nulls to the
explicit `unknown` category and every eligible row has historical activity.
`unknown` can still occur; this check proves only that Python receives a defined
category instead of SQL null.

## 7. Check 6 — Separation of outcome periods

| Split | Minimum label start | Maximum label end, exclusive |
|---|---|---|
| Train | 2016-09-05 | 2017-05-08 |
| Validation | 2017-05-15 | 2017-06-19 |
| Test | 2017-06-19 | 2017-07-31 |

### Train versus validation

Training outcomes end before 2017-05-08. Validation outcomes begin on
2017-05-15. The label periods do not overlap.

### Validation versus test

Validation ends on 2017-06-19 exclusive. Test begins on 2017-06-19 inclusive.
The intervals touch at a boundary but share no date: validation includes only
through June 18, while June 19 belongs to test.

Purged cutoffs prevent 14-day label windows from bridging these boundaries.
They must be excluded from fitting, feature selection, hyperparameter selection,
calibration, threshold/policy selection, and final metrics.

This check does not prove that a visitor appears in only one split. Repeat
visitors are expected in chronological scoring. It proves that outcome periods
used for model development and testing do not overlap.

## 8. Check 7 — Weekly stability report

| Measure | Minimum | Maximum |
|---|---:|---:|
| Modeling rows per cutoff | 45,312 | 98,816 |
| Positive rows per cutoff | 67 | 203 |
| Weekly positive rate | 0.1052% | 0.2314% |
| Mean 30-day sessions | approximately 1.13 | approximately 1.25 |
| Mean 30-day pageviews | approximately 3.39 | approximately 5.76 |

These are not pass/fail invariants; they are a drift report.

Eligible population size changes by more than two times between some weeks, and
event prevalence changes substantially relative to its small baseline. A random
split would average away these calendar changes and mix earlier and later
regimes.

Chronological validation asks the realistic question: if the model were built
on the earlier period, how well would it rank visitors in a later period with a
different population and purchase rate?

The same report suggests production monitoring: track eligible population,
feature distributions, score distributions, and realized purchase rates by
cutoff.

## 9. Check 8 — Cross-feature logical invariants

| Violation | Result |
|---|---:|
| `sessions_7d > sessions_30d` | 0 |
| `pageviews_7d > pageviews_30d` | 0 |
| Active days outside 1–30 | 0 |
| Purchase sessions exceed all sessions | 0 |
| Mobile rate outside 0–1 | 0 |
| Bounce rate outside 0–1 | 0 |
| Recency outside 2–31 days | 0 |
| Label inconsistent with future purchase count | 0 |

These tests use relationships that must hold even when the exact expected value
of each individual row is unknown.

### Nested-window checks

The 7-day window is contained in the 30-day window. Therefore, 7-day session and
pageview totals cannot exceed their 30-day counterparts. A violation would
indicate inconsistent boundaries or aggregation.

### Rate checks

Mobile and bounce rates are proportions. Values outside `[0, 1]` would indicate
a numerator, denominator, or duplication error.

### Recency check

The newest permitted feature date is `cutoff - 2`, so minimum recency is 2. The
oldest is `cutoff - 31`, so maximum recency is 31. This explains why the valid
range is 2–31 rather than 0–30 and directly tests the availability gap.

### Label-count consistency

The binary label must equal:

```sql
IF(future_purchase_sessions_14d > 0, 1, 0)
```

This independently checks that `MAX(IF(...))` and `COUNTIF(...)` tell the same
story.

All invariant violation counts are zero.

## 10. Final acceptance decision

`modeling_dataset_v1` passes the tested contracts:

- 2,841,748 unique visitor-cutoff rows;
- no detected feature-window leakage;
- no detected label-window inconsistency;
- no missing critical identifiers or split assignments;
- non-overlapping train, validation, and test label periods; and
- no cross-feature logical violations.

It is accepted as input to the first Python modeling pipeline.

## 11. What passing Stage 05 does not prove

These tests establish internal consistency, not universal correctness. They do
not prove that:

- `fullVisitorId` perfectly identifies a human across devices or cookie resets;
- 30 historical days is the optimal observation window;
- 14 days is the best business outcome horizon;
- a one-day gap matches every production export delay;
- features are causally related to purchase;
- the model generalizes beyond the sample store; or
- pooled metrics fully account for repeat visitors and overlapping windows.

Those are assumptions and experiment questions, not integrity checks.

The correct conclusion is:

> The dataset faithfully implements the documented version 1 prediction
> contract and passes the defined leakage and integrity checks. Business and
> modeling assumptions remain open to controlled experiments.
