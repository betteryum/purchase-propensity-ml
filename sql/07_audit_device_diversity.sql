-- Phase 3 source-level audit for distinct_device_categories_30d.
--
-- Purpose:
-- Confirm whether the constant modeling feature is caused by an aggregation
-- defect or by the source visitor/device identity structure.

WITH visitor_device_counts AS (
  SELECT
    visitor_id,
    COUNT(DISTINCT device_category) AS distinct_device_categories
  FROM
    `ml-project-513100.purchase_propensity.sessions_v1`
  GROUP BY
    visitor_id
)

SELECT
  COUNT(*) AS visitor_count,
  COUNTIF(distinct_device_categories = 1)
    AS visitors_with_one_category,
  COUNTIF(distinct_device_categories > 1)
    AS visitors_with_multiple_categories,
  MAX(distinct_device_categories) AS maximum_categories
FROM
  visitor_device_counts;

-- Observed result on 2026-10-30:
-- visitor_count: 714167
-- visitors_with_one_category: 714167
-- visitors_with_multiple_categories: 0
-- maximum_categories: 1
