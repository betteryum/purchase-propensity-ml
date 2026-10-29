-- Purpose:
-- Verify access to one daily table in the public
-- Google Analytics sample dataset.
--
-- Expected output:
-- One row containing the number of session records in the table.
--
-- Verified:
-- 2026-10-29 using BigQuery Sandbox.

SELECT
  COUNT(*) AS session_count
FROM
  `bigquery-public-data.google_analytics_sample.ga_sessions_20170801`;