# Phase 1 — Session-Level Staging Table

**SQL:** `sql/03a_create_session_table.sql` and
`sql/03b_validate_session_table.sql`
**Cloud table:** `ml-project-513100.purchase_propensity.sessions_v1`
**Status:** Completed

## 1. Why this stage exists

The public source is convenient for exploration, but it is not yet a stable
modeling input. It consists of many date-sharded tables such as
`ga_sessions_20160801`, contains nested records such as `totals`, `device`, and
`geoNetwork`, and uses source-specific names and null conventions.

This stage creates one deliberately simple contract:

> One row in `sessions_v1` represents one observed website session.

The staging table does not create machine-learning labels or aggregate users.
Its job is narrower: preserve every eligible source session, flatten the fields
needed later, standardize missing values, create an audited internal key, and
give downstream SQL one stable table to read.

Keeping this step separate is important. If feature engineering were performed
directly from the public source in every experiment, source cleaning, temporal
logic, and model changes would be mixed together. A changed model result could
then be caused by an unnoticed data-extraction change rather than a genuine
experimental change.

## 2. Input and output grain

### Input

`bigquery-public-data.google_analytics_sample.ga_sessions_*`

Source suffix range:

`20160801` through `20170801`

The wildcard reads all matching daily tables. `_TABLE_SUFFIX` identifies which
daily table supplied each row.

### Output

`ml-project-513100.purchase_propensity.sessions_v1`

Output grain:

`one row = one session`

This is not yet one row per visitor. A visitor can return on several dates and
therefore appear in several rows.

| visitor_id | session_date | pageviews | transactions |
|---|---|---:|---:|
| A | 2017-01-03 | 2 | 0 |
| A | 2017-01-18 | 9 | 0 |
| A | 2017-02-02 | 24 | 1 |

These are three different sessions belonging to the same observed visitor.
They must remain separate because later feature engineering needs to decide
which sessions occurred before each prediction cutoff.

## 3. What `03a_create_session_table.sql` does

### 3.1 Create the destination dataset

```sql
CREATE SCHEMA IF NOT EXISTS `ml-project-513100.purchase_propensity`
OPTIONS(location = 'US');
```

The public dataset is in the US multi-region, so the destination is also created
in `US`. BigQuery query inputs and destinations must be in compatible locations.

### 3.2 Rebuild the table deterministically

```sql
DROP TABLE IF EXISTS `...sessions_v1`;

CREATE TABLE `...sessions_v1`
CLUSTER BY session_date, visitor_id AS
SELECT ...
```

`DROP` followed by `CREATE` makes this a full refresh. Running the file again
rebuilds the same logical table rather than appending a second copy of the data.

The table is intentionally not partitioned in the Sandbox environment. The
reason is documented in the debugging section below.

Clustering by `session_date, visitor_id` physically groups similar values. This
can reduce scanning for later date- and visitor-based joins, but clustering does
not change the meaning or number of rows.

### 3.3 Flatten nested session-level fields

The source stores related columns inside `STRUCT`/`RECORD` values:

```sql
totals.pageviews
device.operatingSystem
geoNetwork.country
trafficSource.source
```

Each still provides at most one value for a source session row, so it can be
selected with dot notation without changing the grain.

By contrast, `hits` is a repeated array. `UNNEST(hits)` would create one row per
hit and could multiply session rows. Version 1 does not require hit-level
features, so it deliberately does not unnest `hits`. It uses the session-level
summary `totals.hits` instead.

A session with 20 hits must still contribute one row—not 20 rows—to
`sessions_v1`. This prevents row explosion and double-counted totals.

### 3.4 Standardize identifiers and dates

```sql
fullVisitorId AS visitor_id
visitId AS visit_id
PARSE_DATE('%Y%m%d', _TABLE_SUFFIX) AS session_date
TIMESTAMP_SECONDS(visitStartTime) AS session_start_utc
```

- `visitor_id` identifies the observed browser/client, not necessarily a known
  human being across every device.
- `visit_id` retains the source session identifier for audit purposes.
- `session_date` comes from the daily table suffix and is used for daily feature
  and label windows.
- `session_start_utc` is the precise start timestamp used to order sessions.

### 3.5 Standardize missing values

Many Universal Analytics totals are null when an event did not occur. A session
without a transaction may have `totals.transactions = NULL` rather than zero.

```sql
IFNULL(totals.transactions, 0) AS transactions
IFNULL(totals.pageviews, 0) AS pageviews
IFNULL(device.operatingSystem, 'unknown') AS operating_system
```

This makes later sums and counts predictable. `unknown` remains a real category;
it does not mean that the original value was recovered.

## 4. The session-key audit

### 4.1 Initial expectation

The first internal key concatenated `fullVisitorId + visitId`. The expectation
was that visitor plus source session identifier would uniquely identify every
source row.

### 4.2 What the data showed

| Measure | Result |
|---|---:|
| Source rows | 903,653 |
| Distinct initial session IDs | 902,755 |
| Excess rows beyond distinct IDs | 898 |
| Missing visitor IDs | 0 |
| Missing visit IDs | 0 |
| Missing session start timestamps | 0 |

The calculation

```sql
COUNT(*) - COUNT(DISTINCT session_id)
```

was `898`. This does not mean that 898 rows should be deleted. It means the
proposed identifier was not unique enough for this public sample. Deleting them
would discard observed sessions without proving they were duplicate records.

### 4.3 Revised internal key

The combination `(fullVisitorId, visitStartTime)` was empirically unique across
all 903,653 rows. Version 1 therefore defines:

```sql
CONCAT(fullVisitorId, '-', CAST(visitStartTime AS STRING)) AS session_id
```

The original `visit_id` remains in a separate column. This follows an important
engineering pattern:

- do not overwrite the source identifier;
- create an internal identifier when needed;
- test it against the actual data; and
- document that the decision is dataset-specific.

The internal key is a tested technical row key, not a claim that Google
guarantees this construction for every Universal Analytics export.

### 4.4 Two different kinds of repetition

It is important not to confuse a repeated visitor with a duplicated session
key.

A repeated `visitor_id` is expected. One observed visitor can return to the
website many times:

| visitor_id | visit_id | session_start_utc | Interpretation |
|---|---:|---|---|
| A | 100 | June 1, 10:00 | First observed session |
| A | 200 | June 8, 15:00 | Second observed session |
| A | 300 | June 16, 20:00 | Third observed session |

These rows must remain separate. The repeated visitor ID means that the same
observed browser/client returned to the website; it does not mean the rows are
duplicates.

The Stage 03 problem was different. The initial internal session key combined:

```text
fullVisitorId + visitId
```

`fullVisitorId` identifies the observed visitor/client, while `visitId` is the
source session identifier. We initially expected their combination to identify
every source row uniquely.

The audit returned:

```text
source rows                         903,653
distinct initial session IDs        902,755
excess rows beyond distinct IDs         898
```

The value 898 was calculated as:

```sql
COUNT(*) - COUNT(DISTINCT session_id)
```

It means that the proposed key was reused by more than one source row. It does
not prove that 898 rows were complete duplicates and safe to delete. For
example, if three rows shared one proposed key, they would contribute two
excess rows: `3 rows - 1 distinct key = 2 excess rows`.

We therefore did not remove any source rows. Instead, we tested another
combination:

```text
fullVisitorId + visitStartTime
```

`visitStartTime` records the session start timestamp in Unix seconds. This
combination produced 903,653 distinct values across 903,653 source rows.

Version 1 therefore uses:

```sql
CONCAT(fullVisitorId, '-', CAST(visitStartTime AS STRING)) AS session_id
```

while retaining the original `visitId` as `visit_id`.

The final result is:

```text
903,653 source rows
903,653 staged rows
903,653 distinct internal session IDs
0 rows deleted
```

The action was not “remove repeated visitors.” It was “preserve every session
and replace a colliding technical key with an empirically unique internal key.”

## 5. Debugging case study: CTAS succeeded but the table had zero rows

This was the most important engineering failure in Phase 1 because the SQL job
appeared successful while the stored table was empty.

### 5.1 The symptom

The source query reported `903,653` rows, but the created table reported `0`.
At first, this looked like a filter or transformation bug.

### 5.2 Competing explanations

A zero-row target could mean:

1. the source filter selected no rows;
2. a join or `WHERE` clause removed the rows;
3. a transformation failed;
4. write permission was missing;
5. the destination name was wrong; or
6. a storage lifecycle rule removed successfully written data.

Good debugging changes one uncertainty at a time. Rewriting the entire SELECT
would have mixed these possibilities together.

### 5.3 Evidence collected

#### Evidence A — the source was not empty

An independent source count returned 903,653 rows. The wildcard, suffix range,
and `fullVisitorId IS NOT NULL` filter were therefore not the cause.

#### Evidence B — simple writes worked

A minimal table created from `SELECT 1 AS test_value` contained one row. The
project and dataset were correct, and general table-creation permission worked.

#### Evidence C — a minimal historical-date probe still became empty

A reduced CTAS selected only visitor ID, visit ID, and parsed session date. Job
history showed `CREATE_TABLE_AS_SELECT`, state `DONE`, no error, approximately
26 MB processed, and the expected destination table. Nevertheless, its
subsequent `COUNT(*)` returned zero.

This ruled out most feature transformations. The major difference between the
successful one-row test and the failing probe was the historical date-partition
layout.

#### Evidence D — partition metadata was empty

The target scan returned zero rows and `INFORMATION_SCHEMA.PARTITIONS` showed no
stored historical partitions. This was consistent with immediate lifecycle
expiration rather than a SELECT that never executed.

### 5.4 Root cause

The first table used:

```sql
PARTITION BY session_date
```

BigQuery Sandbox automatically expires tables, views, and partitions after 60
days. BigQuery calculates time-partition expiration from each partition's UTC
boundary, not simply from the time when the CTAS job runs.

Our partition values were in 2016 and 2017. In 2026, every partition was already
far older than the Sandbox retention period. BigQuery could complete the CTAS
successfully and then expire those historical partitions. The query executed;
the physical storage design was incompatible with the environment.

Official references:

- [BigQuery Sandbox limitations](https://cloud.google.com/bigquery/docs/sandbox#limitations)
- [Partition expiration calculation](https://cloud.google.com/bigquery/docs/managing-partitioned-tables#set_partition_expiration)

### 5.5 Fix and result

The Sandbox-compatible table is unpartitioned and clustered instead:

```sql
CREATE TABLE `...sessions_v1`
CLUSTER BY session_date, visitor_id AS
SELECT ...
```

After the change:

| Check | Result |
|---|---:|
| Source rows | 903,653 |
| Target rows | 903,653 |
| Row difference | 0 |

This changed physical storage, not the logical row definition. In a billed
production environment with an explicit retention policy, date partitioning
could again be appropriate.

### 5.6 What the debugging demonstrates

The lesson is not merely “remove `PARTITION BY`.” It is the method:

1. reproduce the symptom with counts;
2. confirm the source independently;
3. test the smallest possible write;
4. reduce the failing query to a minimal probe;
5. inspect job metadata instead of trusting only the green checkmark;
6. inspect physical storage metadata; and
7. change one design choice, then rerun the same acceptance check.

A successful job state does not by itself prove that the persisted artifact
contains the expected data.

## 6. What `03b_validate_session_table.sql` proves

| Check | Result | Interpretation |
|---|---:|---|
| Source rows | 903,653 | Expected eligible source population |
| Target rows | 903,653 | Every eligible source row was preserved |
| Distinct session IDs | 903,653 | Revised internal key is unique |
| Minimum date | 2016-08-01 | Beginning of expected coverage |
| Maximum date | 2017-08-01 | End of expected coverage |
| Transaction sessions | 11,552 | Purchase information survived staging |
| Source-target difference | 0 | No unexplained row loss or duplication |

Row equality alone is insufficient. A table could preserve 903,653 rows while
corrupting dates, duplicating IDs, or losing transactions. The validation checks
several independent properties.

## 7. Acceptance decision

`sessions_v1` is accepted as the sole upstream source for version 1 feature
engineering because it has one row per staged session, complete date coverage,
matching source and target counts, a unique internal key, retained transaction
information, and a storage layout that works in Sandbox.

Acceptance does not mean the source perfectly identifies human users. It means
the staging contract is explicit, reproducible, and sufficiently validated for
the next transformation.
