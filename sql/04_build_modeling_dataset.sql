-- Task 5C: Build the leakage-safe user-cutoff modeling dataset.
-- Grain: one row per (visitor_id, cutoff_date).

-- Sandbox automatically expires historical date partitions. Because cutoff
-- dates are in 2016-2017, use an unpartitioned clustered table.
DROP TABLE IF EXISTS
  `ml-project-513100.purchase_propensity.modeling_dataset_v1`;

CREATE TABLE
  `ml-project-513100.purchase_propensity.modeling_dataset_v1`
CLUSTER BY data_split, cutoff_date, visitor_id AS
WITH cutoffs AS (
  SELECT cutoff_date
  FROM UNNEST(
    GENERATE_DATE_ARRAY(
      DATE '2016-09-05',
      DATE '2017-07-17',
      INTERVAL 7 DAY
    )
  ) AS cutoff_date
),
historical_features AS (
  SELECT
    s.visitor_id,
    c.cutoff_date,

    DATE_SUB(c.cutoff_date, INTERVAL 31 DAY) AS feature_window_start,
    DATE_SUB(c.cutoff_date, INTERVAL 1 DAY) AS feature_window_end_exclusive,
    MIN(s.session_date) AS feature_min_session_date,
    MAX(s.session_date) AS feature_max_session_date,

    COUNT(*) AS sessions_30d,
    COUNTIF(
      s.session_date >= DATE_SUB(c.cutoff_date, INTERVAL 8 DAY)
    ) AS sessions_7d,

    SUM(s.pageviews) AS pageviews_30d,
    SUM(
      IF(
        s.session_date >= DATE_SUB(c.cutoff_date, INTERVAL 8 DAY),
        s.pageviews,
        0
      )
    ) AS pageviews_7d,

    SUM(s.hits) AS hits_30d,
    SUM(s.time_on_site_seconds) AS time_on_site_seconds_30d,
    AVG(s.pageviews) AS avg_pageviews_per_session_30d,
    MAX(s.pageviews) AS max_pageviews_in_session_30d,

    SUM(s.bounced) AS bounced_sessions_30d,
    SAFE_DIVIDE(SUM(s.bounced), COUNT(*)) AS bounce_rate_30d,
    COUNTIF(s.is_mobile) AS mobile_sessions_30d,
    SAFE_DIVIDE(COUNTIF(s.is_mobile), COUNT(*)) AS mobile_session_rate_30d,

    COUNTIF(s.transactions > 0) AS prior_purchase_sessions_30d,
    SUM(s.transactions) AS prior_transactions_30d,
    SAFE_DIVIDE(
      SUM(s.transaction_revenue_micros),
      1000000.0
    ) AS prior_revenue_30d,

    DATE_DIFF(c.cutoff_date, MAX(s.session_date), DAY) AS days_since_last_session,
    COUNT(DISTINCT s.session_date) AS active_days_30d,
    COUNT(DISTINCT s.country) AS distinct_countries_30d,
    COUNT(DISTINCT s.device_category) AS distinct_device_categories_30d,

    ARRAY_AGG(
      s.operating_system
      ORDER BY s.session_start_utc DESC, s.session_id DESC
      LIMIT 1
    )[OFFSET(0)] AS last_operating_system,
    ARRAY_AGG(
      s.device_category
      ORDER BY s.session_start_utc DESC, s.session_id DESC
      LIMIT 1
    )[OFFSET(0)] AS last_device_category,
    ARRAY_AGG(
      s.country
      ORDER BY s.session_start_utc DESC, s.session_id DESC
      LIMIT 1
    )[OFFSET(0)] AS last_country,
    ARRAY_AGG(
      s.channel_grouping
      ORDER BY s.session_start_utc DESC, s.session_id DESC
      LIMIT 1
    )[OFFSET(0)] AS last_channel_grouping,
    ARRAY_AGG(
      s.traffic_source
      ORDER BY s.session_start_utc DESC, s.session_id DESC
      LIMIT 1
    )[OFFSET(0)] AS last_traffic_source,
    ARRAY_AGG(
      s.traffic_medium
      ORDER BY s.session_start_utc DESC, s.session_id DESC
      LIMIT 1
    )[OFFSET(0)] AS last_traffic_medium

  FROM cutoffs AS c
  JOIN `ml-project-513100.purchase_propensity.sessions_v1` AS s
    ON s.session_date >= DATE_SUB(c.cutoff_date, INTERVAL 31 DAY)
   AND s.session_date < DATE_SUB(c.cutoff_date, INTERVAL 1 DAY)
  GROUP BY s.visitor_id, c.cutoff_date
),
labeled AS (
  SELECT
    h.*,
    h.cutoff_date AS label_window_start,
    DATE_ADD(h.cutoff_date, INTERVAL 14 DAY) AS label_window_end_exclusive,
    MAX(IF(s.transactions > 0, 1, 0)) AS future_purchase_14d,
    COUNTIF(s.transactions > 0) AS future_purchase_sessions_14d,
    MIN(IF(s.transactions > 0, s.session_date, NULL))
      AS future_first_purchase_date
  FROM historical_features AS h
  LEFT JOIN `ml-project-513100.purchase_propensity.sessions_v1` AS s
    ON h.visitor_id = s.visitor_id
   AND s.session_date >= h.cutoff_date
   AND s.session_date < DATE_ADD(h.cutoff_date, INTERVAL 14 DAY)
  GROUP BY ALL
)
SELECT
  *,
  CASE
    WHEN cutoff_date BETWEEN DATE '2016-09-05' AND DATE '2017-04-24'
      THEN 'train'
    WHEN cutoff_date IN (DATE '2017-05-01', DATE '2017-05-08')
      THEN 'purged'
    WHEN cutoff_date BETWEEN DATE '2017-05-15' AND DATE '2017-06-05'
      THEN 'validation'
    WHEN cutoff_date = DATE '2017-06-12'
      THEN 'purged'
    WHEN cutoff_date BETWEEN DATE '2017-06-19' AND DATE '2017-07-17'
      THEN 'test'
    ELSE 'unassigned'
  END AS data_split
FROM labeled;

