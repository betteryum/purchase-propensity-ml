-- Task 5B, job B: validate the session-level staging table.
-- Run only after 03a succeeds.

WITH source AS (
  SELECT COUNT(*) AS source_row_count
  FROM `bigquery-public-data.google_analytics_sample.ga_sessions_*`
  WHERE
    _TABLE_SUFFIX BETWEEN '20160801' AND '20170801'
    AND fullVisitorId IS NOT NULL
),
target AS (
  SELECT
    COUNT(*) AS target_row_count,
    COUNT(DISTINCT session_id) AS distinct_session_ids,
    MIN(session_date) AS min_session_date,
    MAX(session_date) AS max_session_date,
    COUNTIF(transactions > 0) AS transaction_sessions
  FROM `ml-project-513100.purchase_propensity.sessions_v1`
)
SELECT
  source.source_row_count,
  target.target_row_count,
  target.distinct_session_ids,
  target.min_session_date,
  target.max_session_date,
  target.transaction_sessions,
  source.source_row_count - target.target_row_count AS row_count_difference
FROM source
CROSS JOIN target;
