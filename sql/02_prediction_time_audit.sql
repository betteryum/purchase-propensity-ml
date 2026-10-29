-- Task 5A: Prediction-time and feasibility audit.
-- Run each numbered query separately in BigQuery so every result is visible.

-- ---------------------------------------------------------------------------
-- Query 1: Class balance in the official baseline periods.
-- ---------------------------------------------------------------------------

WITH sessions AS (
  SELECT
    CASE
      WHEN _TABLE_SUFFIX BETWEEN '20160801' AND '20170630'
        THEN 'official_train'
      WHEN _TABLE_SUFFIX BETWEEN '20170701' AND '20170801'
        THEN 'official_test'
    END AS period,
    IF(IFNULL(totals.transactions, 0) > 0, 1, 0) AS label
  FROM
    `bigquery-public-data.google_analytics_sample.ga_sessions_*`
  WHERE
    _TABLE_SUFFIX BETWEEN '20160801' AND '20170801'
)
SELECT
  period,
  COUNT(*) AS session_rows,
  SUM(label) AS positive_sessions,
  SAFE_DIVIDE(SUM(label), COUNT(*)) AS positive_rate
FROM sessions
GROUP BY period
ORDER BY period;

-- ---------------------------------------------------------------------------
-- Query 2: Relationship between completed-session pageviews and the label.
-- ---------------------------------------------------------------------------

WITH sessions AS (
  SELECT
    IF(IFNULL(totals.transactions, 0) > 0, 1, 0) AS label,
    IFNULL(totals.pageviews, 0) AS pageviews
  FROM
    `bigquery-public-data.google_analytics_sample.ga_sessions_*`
  WHERE
    _TABLE_SUFFIX BETWEEN '20160801' AND '20170630'
)
SELECT
  label,
  COUNT(*) AS session_rows,
  AVG(pageviews) AS mean_pageviews,
  APPROX_QUANTILES(pageviews, 100)[OFFSET(50)] AS median_pageviews,
  APPROX_QUANTILES(pageviews, 100)[OFFSET(90)] AS p90_pageviews,
  MAX(pageviews) AS max_pageviews
FROM sessions
GROUP BY label
ORDER BY label;

-- ---------------------------------------------------------------------------
-- Query 3: Weekly user-cutoff feasibility for 30-day history, 1-day
-- availability gap, and 14-day prediction horizon.
-- ---------------------------------------------------------------------------

WITH sessions AS (
  SELECT
    fullVisitorId AS visitor_id,
    PARSE_DATE('%Y%m%d', _TABLE_SUFFIX) AS session_date,
    IFNULL(totals.transactions, 0) AS transactions
  FROM
    `bigquery-public-data.google_analytics_sample.ga_sessions_*`
  WHERE
    _TABLE_SUFFIX BETWEEN '20160801' AND '20170801'
    AND fullVisitorId IS NOT NULL
),
cutoffs AS (
  SELECT cutoff_date
  FROM UNNEST(
    GENERATE_DATE_ARRAY(
      DATE '2016-09-05',
      DATE '2017-07-17',
      INTERVAL 7 DAY
    )
  ) AS cutoff_date
),
eligible_visitors AS (
  SELECT
    s.visitor_id,
    c.cutoff_date
  FROM cutoffs AS c
  JOIN sessions AS s
    ON s.session_date >= DATE_SUB(c.cutoff_date, INTERVAL 31 DAY)
   AND s.session_date < DATE_SUB(c.cutoff_date, INTERVAL 1 DAY)
  GROUP BY s.visitor_id, c.cutoff_date
),
labeled_examples AS (
  SELECT
    e.visitor_id,
    e.cutoff_date,
    MAX(IF(s.transactions > 0, 1, 0)) AS future_purchase_14d
  FROM eligible_visitors AS e
  LEFT JOIN sessions AS s
    ON e.visitor_id = s.visitor_id
   AND s.session_date >= e.cutoff_date
   AND s.session_date < DATE_ADD(e.cutoff_date, INTERVAL 14 DAY)
  GROUP BY e.visitor_id, e.cutoff_date
)
SELECT
  cutoff_date,
  COUNT(*) AS modeling_rows,
  SUM(future_purchase_14d) AS positive_rows,
  SAFE_DIVIDE(SUM(future_purchase_14d), COUNT(*)) AS positive_rate
FROM labeled_examples
GROUP BY cutoff_date
ORDER BY cutoff_date;

-- ---------------------------------------------------------------------------
-- Query 4: Summary of feasibility across all weekly cutoffs.
-- Repeat the CTEs from Query 3, then summarize. Kept as a standalone query so
-- it can be executed independently.
-- ---------------------------------------------------------------------------

WITH sessions AS (
  SELECT
    fullVisitorId AS visitor_id,
    PARSE_DATE('%Y%m%d', _TABLE_SUFFIX) AS session_date,
    IFNULL(totals.transactions, 0) AS transactions
  FROM
    `bigquery-public-data.google_analytics_sample.ga_sessions_*`
  WHERE
    _TABLE_SUFFIX BETWEEN '20160801' AND '20170801'
    AND fullVisitorId IS NOT NULL
),
cutoffs AS (
  SELECT cutoff_date
  FROM UNNEST(
    GENERATE_DATE_ARRAY(
      DATE '2016-09-05',
      DATE '2017-07-17',
      INTERVAL 7 DAY
    )
  ) AS cutoff_date
),
eligible_visitors AS (
  SELECT s.visitor_id, c.cutoff_date
  FROM cutoffs AS c
  JOIN sessions AS s
    ON s.session_date >= DATE_SUB(c.cutoff_date, INTERVAL 31 DAY)
   AND s.session_date < DATE_SUB(c.cutoff_date, INTERVAL 1 DAY)
  GROUP BY s.visitor_id, c.cutoff_date
),
labeled_examples AS (
  SELECT
    e.visitor_id,
    e.cutoff_date,
    MAX(IF(s.transactions > 0, 1, 0)) AS future_purchase_14d
  FROM eligible_visitors AS e
  LEFT JOIN sessions AS s
    ON e.visitor_id = s.visitor_id
   AND s.session_date >= e.cutoff_date
   AND s.session_date < DATE_ADD(e.cutoff_date, INTERVAL 14 DAY)
  GROUP BY e.visitor_id, e.cutoff_date
),
weekly AS (
  SELECT
    cutoff_date,
    COUNT(*) AS modeling_rows,
    SUM(future_purchase_14d) AS positive_rows,
    SAFE_DIVIDE(SUM(future_purchase_14d), COUNT(*)) AS positive_rate
  FROM labeled_examples
  GROUP BY cutoff_date
)
SELECT
  COUNT(*) AS cutoff_count,
  SUM(modeling_rows) AS total_modeling_rows,
  SUM(positive_rows) AS total_positive_rows,
  SAFE_DIVIDE(SUM(positive_rows), SUM(modeling_rows)) AS overall_positive_rate,
  MIN(modeling_rows) AS min_rows_per_cutoff,
  MAX(modeling_rows) AS max_rows_per_cutoff,
  MIN(positive_rows) AS min_positives_per_cutoff,
  MAX(positive_rows) AS max_positives_per_cutoff,
  MIN(positive_rate) AS min_weekly_positive_rate,
  MAX(positive_rate) AS max_weekly_positive_rate
FROM weekly;

