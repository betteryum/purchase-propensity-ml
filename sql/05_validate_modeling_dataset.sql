-- Task 5D: Acceptance checks for modeling_dataset_v1.
-- Every violation count must be zero unless explicitly described otherwise.

-- ---------------------------------------------------------------------------
-- Check 1: Basic shape and split balance.
-- ---------------------------------------------------------------------------

SELECT
  data_split,
  COUNT(*) AS modeling_rows,
  SUM(future_purchase_14d) AS positive_rows,
  SAFE_DIVIDE(SUM(future_purchase_14d), COUNT(*)) AS positive_rate,
  MIN(cutoff_date) AS first_cutoff,
  MAX(cutoff_date) AS last_cutoff
FROM `ml-project-513100.purchase_propensity.modeling_dataset_v1`
GROUP BY data_split
ORDER BY first_cutoff;

-- ---------------------------------------------------------------------------
-- Check 2: One row per visitor-cutoff.
-- duplicate_rows must be 0.
-- ---------------------------------------------------------------------------

SELECT
  COUNT(*) AS row_count,
  COUNT(DISTINCT FORMAT('%s|%s', visitor_id, CAST(cutoff_date AS STRING)))
    AS distinct_visitor_cutoffs,
  COUNT(*) - COUNT(
    DISTINCT FORMAT('%s|%s', visitor_id, CAST(cutoff_date AS STRING))
  ) AS duplicate_rows
FROM `ml-project-513100.purchase_propensity.modeling_dataset_v1`;

-- ---------------------------------------------------------------------------
-- Check 3: Feature-window leakage.
-- All violation counts must be 0.
-- ---------------------------------------------------------------------------

SELECT
  COUNTIF(feature_min_session_date < feature_window_start)
    AS feature_before_window,
  COUNTIF(feature_max_session_date >= feature_window_end_exclusive)
    AS feature_at_or_after_window_end,
  COUNTIF(feature_max_session_date >= cutoff_date)
    AS feature_at_or_after_cutoff,
  COUNTIF(sessions_30d < 1) AS rows_without_history
FROM `ml-project-513100.purchase_propensity.modeling_dataset_v1`;

-- ---------------------------------------------------------------------------
-- Check 4: Label-window leakage and consistency.
-- All violation counts must be 0.
-- ---------------------------------------------------------------------------

SELECT
  COUNTIF(future_purchase_14d NOT IN (0, 1)) AS invalid_labels,
  COUNTIF(
    future_purchase_14d = 1
    AND future_first_purchase_date IS NULL
  ) AS positive_without_purchase_date,
  COUNTIF(
    future_purchase_14d = 0
    AND future_first_purchase_date IS NOT NULL
  ) AS negative_with_purchase_date,
  COUNTIF(
    future_first_purchase_date < label_window_start
  ) AS label_before_window,
  COUNTIF(
    future_first_purchase_date >= label_window_end_exclusive
  ) AS label_at_or_after_window_end
FROM `ml-project-513100.purchase_propensity.modeling_dataset_v1`;

-- ---------------------------------------------------------------------------
-- Check 5: Missing critical identifiers or split assignments.
-- All violation counts must be 0.
-- ---------------------------------------------------------------------------

SELECT
  COUNTIF(visitor_id IS NULL) AS missing_visitor_id,
  COUNTIF(cutoff_date IS NULL) AS missing_cutoff_date,
  COUNTIF(data_split = 'unassigned') AS unassigned_rows,
  COUNTIF(last_operating_system IS NULL) AS missing_last_os,
  COUNTIF(last_country IS NULL) AS missing_last_country
FROM `ml-project-513100.purchase_propensity.modeling_dataset_v1`;

-- ---------------------------------------------------------------------------
-- Check 6: Verify purge separation between model splits.
-- The reported intervals should not overlap.
-- ---------------------------------------------------------------------------

SELECT
  data_split,
  MIN(label_window_start) AS min_label_start,
  MAX(label_window_end_exclusive) AS max_label_end_exclusive
FROM `ml-project-513100.purchase_propensity.modeling_dataset_v1`
WHERE data_split IN ('train', 'validation', 'test')
GROUP BY data_split
ORDER BY min_label_start;

-- ---------------------------------------------------------------------------
-- Check 7: Weekly stability report for later documentation.
-- ---------------------------------------------------------------------------

SELECT
  cutoff_date,
  data_split,
  COUNT(*) AS modeling_rows,
  SUM(future_purchase_14d) AS positive_rows,
  SAFE_DIVIDE(SUM(future_purchase_14d), COUNT(*)) AS positive_rate,
  AVG(sessions_30d) AS mean_sessions_30d,
  AVG(pageviews_30d) AS mean_pageviews_30d
FROM `ml-project-513100.purchase_propensity.modeling_dataset_v1`
GROUP BY cutoff_date, data_split
ORDER BY cutoff_date;

