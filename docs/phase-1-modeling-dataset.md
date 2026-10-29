# Phase 1 — User-Cutoff Modeling Dataset

**SQL:** `sql/04_build_modeling_dataset.sql`
**Cloud table:** `ml-project-513100.purchase_propensity.modeling_dataset_v1`
**Status:** Completed

## 1. Why the session table is not yet a modeling dataset

`sessions_v1` contains one row per website session. Our business question is:

> At a weekly scoring time, which currently eligible visitors are most likely
> to purchase during the following 14 days?

A model cannot answer that from an arbitrary session row. It needs a training
example that recreates the information available at a real scoring time.

The modeling grain is:

```text
one row = one visitor observed at one cutoff date
```

The primary key is `(visitor_id, cutoff_date)`. The same visitor may produce
several valid examples:

| visitor_id | cutoff_date | historical sessions | buys in next 14 days |
|---|---|---:|---:|
| A | 2017-01-02 | 2 | 0 |
| A | 2017-01-09 | 3 | 1 |
| A | 2017-01-16 | 2 | 1 |

These are not duplicates. They represent how the weekly scoring system would
view visitor A on three different Mondays.

## 2. The prediction timeline

For cutoff `t`, version 1 uses three distinct intervals:

```text
feature history                  unavailable day       future outcome
[t - 31 days, t - 1 day)         [t - 1, t)            [t, t + 14 days)
30 complete dates                1-day gap              14 complete dates
```

The square bracket includes the boundary; the parenthesis excludes it.

For a Monday cutoff of 2017-06-19:

| Component | Dates used |
|---|---|
| 30-day feature window | 2017-05-19 through 2017-06-17 |
| Availability gap | 2017-06-18 |
| 14-day label window | 2017-06-19 through 2017-07-02 |

Sunday is not a feature date and Monday begins the future label period. The gap
prevents the feature code from using activity that is not assumed to be ready
when the Monday batch list is produced.

The one-day gap is a conservative project decision based on daily export
availability, not proof of a Google delivery SLA. It remains an operational
assumption to test later.

## 3. How the SQL constructs the rows

### 3.1 Generate weekly scoring dates

```sql
GENERATE_DATE_ARRAY(
  DATE '2016-09-05',
  DATE '2017-07-17',
  INTERVAL 7 DAY
)
```

This creates 46 Monday cutoffs.

- The first cutoff is late enough to have a complete 30-day history plus gap.
- The last cutoff is early enough to have a complete 14-day outcome before the
  source ends on 2017-08-01.

Rows are not created when features or outcomes would be partially observed.

### 3.2 Establish eligibility with an inner join

```sql
FROM cutoffs AS c
JOIN sessions_v1 AS s
  ON s.session_date >= DATE_SUB(c.cutoff_date, INTERVAL 31 DAY)
 AND s.session_date <  DATE_SUB(c.cutoff_date, INTERVAL 1 DAY)
```

This join both attaches historical sessions and defines the scoring population.
Because it is an inner join, a visitor receives a row only when they had at
least one session in the permitted 30-day history.

The included dates are `t-31` through `t-2`: exactly 30 dates. Date `t-1` is the
excluded availability gap.

### 3.3 Aggregate sessions to one visitor-cutoff row

```sql
GROUP BY s.visitor_id, c.cutoff_date
```

Before grouping, one visitor can have several historical session rows. After
grouping, they become one feature vector.

| date | pageviews | mobile | transaction |
|---|---:|---:|---:|
| June 1 | 2 | 0 | 0 |
| June 8 | 5 | 1 | 0 |
| June 16 | 10 | 1 | 1 |

The aggregate includes:

```text
sessions_30d = 3
pageviews_30d = 17
mobile_sessions_30d = 2
mobile_session_rate_30d = 2 / 3
prior_purchase_sessions_30d = 1
```

The past purchase is legal because it occurred before the cutoff. A historical
purchase feature is not the same as the future-purchase label.

## 4. Feature groups and meanings

### 4.1 Recency and frequency

| Feature | Meaning |
|---|---|
| `sessions_7d` | Sessions during the most recent seven available dates |
| `sessions_30d` | Sessions during all 30 historical dates |
| `days_since_last_session` | Days from cutoff to most recent available session |
| `active_days_30d` | Distinct historical dates with activity |

The seven-day condition uses `t-8` through `t-2`: exactly seven dates before
the one-day gap.

Frequency and recency differ. Two visitors may both have three sessions, but
one returned recently while the other was last active weeks ago.

### 4.2 Engagement

| Feature | Meaning |
|---|---|
| `pageviews_7d`, `pageviews_30d` | Total pages viewed |
| `hits_30d` | Total session-level hit counts |
| `time_on_site_seconds_30d` | Total observed time on site |
| `avg_pageviews_per_session_30d` | Typical depth per session |
| `max_pageviews_in_session_30d` | Deepest historical session |
| `bounced_sessions_30d` | Historical bounced sessions |
| `bounce_rate_30d` | Bounced sessions divided by sessions |

Totals describe volume; averages and rates help separate behavior from number
of visits. Twenty pageviews could mean one deep session or ten shallow ones.

`SAFE_DIVIDE` avoids a division error if a future eligibility rule permits a
zero denominator. Under the current rule, `sessions_30d` is at least one.

### 4.3 Device, geography, and acquisition

Counts such as `distinct_countries_30d` summarize diversity over the window.
“Last” categorical features use the newest historical session:

```sql
ARRAY_AGG(
  s.operating_system
  ORDER BY s.session_start_utc DESC, s.session_id DESC
  LIMIT 1
)[OFFSET(0)]
```

The code collects values, orders sessions newest first, uses `session_id` as a
deterministic tie-breaker, and keeps the first. Without explicit ordering,
“last operating system” would be undefined and could change across runs.

### 4.4 Historical purchase behavior

| Feature | Meaning |
|---|---|
| `prior_purchase_sessions_30d` | Historical sessions with a transaction |
| `prior_transactions_30d` | Historical transaction count |
| `prior_revenue_30d` | Historical revenue converted from micros |

These are allowed because they come only from the feature window. Corresponding
future fields must never enter the model.

## 5. How the future label is constructed

After features are frozen, SQL performs a separate left join:

```sql
LEFT JOIN sessions_v1 AS s
  ON h.visitor_id = s.visitor_id
 AND s.session_date >= h.cutoff_date
 AND s.session_date < DATE_ADD(h.cutoff_date, INTERVAL 14 DAY)
```

The left join is essential. An inner join would retain only visitors with future
activity and remove many true negatives. The left join preserves every eligible
visitor-cutoff row, including visitors with no future session.

The label is:

```sql
MAX(IF(s.transactions > 0, 1, 0)) AS future_purchase_14d
```

- At least one purchasing session makes the maximum `1`.
- No purchasing session leaves the maximum at `0`.

The table also stores `future_purchase_sessions_14d` and
`future_first_purchase_date`. They support validation but are not model inputs.

## 6. Why this is point-in-time safe

For every row:

```text
feature dates < feature-window end < cutoff <= label dates
```

The model does not receive future-window sessions, pageviews, transaction
counts, purchase dates, or revenue.

This is the key difference from the official same-session baseline. The
official baseline can use the complete pageview count of the same session whose
transaction it predicts. Our dataset freezes behavior before the marketing list
is generated and observes purchase only afterward.

## 7. Audit columns versus model features

| Column type | Examples | Model input? |
|---|---|---:|
| Entity/key | `visitor_id`, `cutoff_date` | No |
| Historical feature | `sessions_30d`, `last_country` | Yes, after review |
| Label | `future_purchase_14d` | Target only |
| Future audit | `future_first_purchase_date` | No |
| Window audit | `feature_max_session_date` | No |
| Split assignment | `data_split` | No |

Audit columns make leakage visible in SQL, but their presence creates a Python
risk. Phase 2 must use an explicit feature allowlist rather than “drop a few
columns and use everything else.”

## 8. Chronological split and purge logic

Random row splitting would mix early and late cutoffs and could place very
similar observations of the same visitor on both sides. It would not simulate
training in the past and scoring in the future.

| Split | Cutoffs | Rows | Positives | Positive rate |
|---|---|---:|---:|---:|
| Train | 2016-09-05 to 2017-04-24 | 2,216,532 | 3,635 | 0.1640% |
| Purged | 2017-05-01, 2017-05-08 | 110,745 | 238 | 0.2149% |
| Validation | 2017-05-15 to 2017-06-05 | 205,112 | 403 | 0.1965% |
| Purged | 2017-06-12 | 50,352 | 111 | 0.2205% |
| Test | 2017-06-19 to 2017-07-17 | 259,007 | 551 | 0.2127% |

Across all three purged cutoffs there are 161,097 rows and 349 positives.

The last training cutoff, 2017-04-24, has a label window ending 2017-05-08
exclusive. Validation starts 2017-05-15. May 1 and May 8 cutoffs would create
label windows bridging the train/validation boundary, so they are purged.

Validation's last label window ends 2017-06-19 exclusive, exactly when test
starts. The June 12 cutoff would bridge that boundary and is also purged.

Purging prevents label-period overlap across model splits. It does not claim
that every visitor appears in only one split, nor make weekly rows independent.

Purged rows must be excluded from fitting, feature selection, hyperparameter
selection, calibration, operating-policy selection, and final metrics.

## 9. Why there are 2.84 million rows

| Measure | Result |
|---|---:|
| Weekly cutoffs | 46 |
| Total visitor-cutoff rows | 2,841,748 |
| Positive rows | 4,938 |
| Overall positive rate | 0.1738% |

This is not 2.84 million unique people. A visitor can appear at many cutoffs.
The row count comes from replaying the scoring decision through time.

This produces useful historical scoring occasions but also dependence:

- the same visitor can appear repeatedly;
- adjacent 30-day feature windows overlap heavily; and
- adjacent 14-day label windows overlap by seven days.

This is not feature leakage because each row uses only its own past. It does
mean rows are correlated, so evaluation should report metrics by cutoff as well
as pooled metrics.

### 9.1 Does the model remember the same visitor across cutoffs?

A visitor can legitimately appear at several weekly cutoffs:

| visitor_id | cutoff_date | Meaning |
|---|---|---|
| A | June 5 | Visitor A as observed on June 5 |
| A | June 12 | Visitor A as observed on June 12 |
| A | June 19 | Visitor A as observed on June 19 |

These rows are different historical scoring occasions. Each row freezes the
information available before its own cutoff and creates its own future 14-day
label.

A standard scikit-learn logistic-regression model does not maintain a visitor
database or automatically remember that these rows belong to visitor A. The
estimator receives approved behavior features such as `sessions_30d`,
`pageviews_30d`, and `days_since_last_session`.

The following columns must not enter the estimator:

```text
visitor_id
cutoff_date
future_first_purchase_date
future_purchase_sessions_14d
feature and label window boundaries
data_split
```

`visitor_id` can remain in the extracted dataset for auditing and per-visitor
analysis, but it must be excluded from the model feature matrix. Phase 2 will
enforce this with an explicit feature allowlist and automated tests.

Repeated visitors do not automatically create point-in-time leakage. Every row
still uses only sessions before its own cutoff. However, they create correlated
observations because the same visitor can appear repeatedly, adjacent 30-day
feature windows share many sessions, and adjacent 14-day label windows overlap
by seven days.

This correlation means that 2,841,748 rows do not represent 2,841,748
independent humans or independent pieces of information.

A random row split would be unsafe. It could place a later cutoff for visitor A
in training and an earlier cutoff for the same visitor in validation. The model
would then be trained using a future calendar period before being evaluated on
an earlier period.

Version 1 prevents that error with chronological splits:

```text
earlier cutoffs       -> train
later cutoffs         -> validation
latest cutoffs        -> test
boundary cutoffs      -> purged
```

This ensures that validation and test cutoffs occur after training cutoffs.

Window overlap within a split is still present. It is not feature leakage, but
it reduces statistical independence and can make one pooled metric appear more
stable than it really is. Evaluation must therefore include:

1. pooled metrics across all visitor-cutoff rows;
2. metrics calculated separately for each cutoff;
3. variation of Top-K precision, recall, and lift across cutoffs; and
4. a later sensitivity experiment using non-overlapping 14-day cutoffs.

The correct interpretation is:

> Repeated weekly scoring matches the intended operational workflow. It is
> allowed in the dataset, protected by chronological splitting, and explicitly
> accounted for during evaluation.

## 10. Sandbox storage layout

Partitioning by historical `cutoff_date` would repeat Stage 03's immediate
expiration problem. The table is unpartitioned and clustered by:

```text
data_split, cutoff_date, visitor_id
```

This affects physical storage, not feature or label semantics.

## 11. What this stage accomplished

```text
many session rows
        ↓ aggregate only pre-cutoff history
one visitor-cutoff feature row
        ↓ observe the next 14 days separately
binary future-purchase label
```

The result is a proposed supervised-learning dataset with a realistic decision
point. Stage 05 must still test that the implementation actually obeys the
contract.
