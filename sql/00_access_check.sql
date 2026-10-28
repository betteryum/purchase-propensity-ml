
-- Purpose:
-- Verify access to the public Google Analytics sample dataset.
--
-- Expected behavior:
-- Return a session count from one date-suffixed table.
--
-- Before running:
-- Review the estimated bytes processed in the BigQuery console.

SELECT
  COUNT(*) AS session_count
FROM
  `bigquery-public-data.google_analytics_sample.ga_sessions_20170801`;