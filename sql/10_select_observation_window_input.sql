-- Sandbox-compatible Issue #23 input query.
-- This is a read-only query: no materialized intermediate table and no DML.
-- Parameters: @data_split STRING, @cutoff_date DATE.

WITH spine AS (
  SELECT
    visitor_id,
    cutoff_date,
    data_split,
    future_purchase_14d,
    feature_window_end_exclusive
  FROM
    `ml-project-513100.purchase_propensity.modeling_dataset_v1`
  WHERE
    data_split = @data_split
    AND cutoff_date = @cutoff_date
),

expanded AS (
  SELECT
    s.*,
    observation_window_days,
    DATE_SUB(
      s.feature_window_end_exclusive,
      INTERVAL observation_window_days DAY
    ) AS feature_window_start
  FROM
    spine AS s
  CROSS JOIN
    UNNEST([7, 14, 30]) AS observation_window_days
),

aggregated AS (
  SELECT
    e.visitor_id,
    e.cutoff_date,
    e.observation_window_days,
    e.data_split,
    e.future_purchase_14d,
    CAST(COUNT(s.session_id) > 0 AS INT64) AS has_history,
    COUNT(s.session_id) AS sessions,
    COALESCE(SUM(s.pageviews), 0) AS pageviews,
    COALESCE(SUM(s.hits), 0) AS hits,
    COALESCE(SUM(s.time_on_site_seconds), 0) AS time_on_site_seconds,
    COALESCE(
      SAFE_DIVIDE(SUM(s.pageviews), COUNT(s.session_id)), 0.0
    ) AS avg_pageviews_per_session,
    COALESCE(MAX(s.pageviews), 0) AS max_pageviews_in_session,
    COUNTIF(COALESCE(s.bounced, 0) > 0) AS bounced_sessions,
    COALESCE(
      SAFE_DIVIDE(
        COUNTIF(COALESCE(s.bounced, 0) > 0), COUNT(s.session_id)
      ),
      0.0
    ) AS bounce_rate,
    COUNTIF(COALESCE(s.is_mobile, FALSE)) AS mobile_sessions,
    COALESCE(
      SAFE_DIVIDE(
        COUNTIF(COALESCE(s.is_mobile, FALSE)), COUNT(s.session_id)
      ),
      0.0
    ) AS mobile_session_rate,
    COUNTIF(COALESCE(s.transactions, 0) > 0) AS prior_purchase_sessions,
    COALESCE(SUM(s.transactions), 0) AS prior_transactions,
    COALESCE(SUM(s.transaction_revenue_micros), 0) AS prior_revenue,
    COALESCE(
      DATE_DIFF(e.feature_window_end_exclusive, MAX(s.session_date), DAY),
      e.observation_window_days + 1
    ) AS days_since_last_session,
    COUNT(DISTINCT s.session_date) AS active_days,
    COUNT(DISTINCT s.country) AS distinct_countries,
    COALESCE(
      ARRAY_AGG(
        IF(s.session_id IS NULL, NULL, s.operating_system)
        IGNORE NULLS
        ORDER BY s.session_start_utc DESC, s.session_id DESC LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_operating_system,
    COALESCE(
      ARRAY_AGG(
        IF(s.session_id IS NULL, NULL, s.device_category)
        IGNORE NULLS
        ORDER BY s.session_start_utc DESC, s.session_id DESC LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_device_category,
    COALESCE(
      ARRAY_AGG(
        IF(s.session_id IS NULL, NULL, s.country)
        IGNORE NULLS
        ORDER BY s.session_start_utc DESC, s.session_id DESC LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_country,
    COALESCE(
      ARRAY_AGG(
        IF(s.session_id IS NULL, NULL, s.channel_grouping)
        IGNORE NULLS
        ORDER BY s.session_start_utc DESC, s.session_id DESC LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_channel_grouping,
    COALESCE(
      ARRAY_AGG(
        IF(s.session_id IS NULL, NULL, s.traffic_source)
        IGNORE NULLS
        ORDER BY s.session_start_utc DESC, s.session_id DESC LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_traffic_source,
    COALESCE(
      ARRAY_AGG(
        IF(s.session_id IS NULL, NULL, s.traffic_medium)
        IGNORE NULLS
        ORDER BY s.session_start_utc DESC, s.session_id DESC LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_traffic_medium
  FROM
    expanded AS e
  LEFT JOIN
    `ml-project-513100.purchase_propensity.sessions_v1` AS s
  ON
    s.visitor_id = e.visitor_id
    AND s.session_date >= e.feature_window_start
    AND s.session_date < e.feature_window_end_exclusive
  GROUP BY
    e.visitor_id,
    e.cutoff_date,
    e.observation_window_days,
    e.data_split,
    e.future_purchase_14d,
    e.feature_window_start,
    e.feature_window_end_exclusive
)

SELECT
  visitor_id,
  cutoff_date,
  observation_window_days,
  data_split,
  future_purchase_14d,
  has_history,
  sessions,
  pageviews,
  hits,
  time_on_site_seconds,
  avg_pageviews_per_session,
  max_pageviews_in_session,
  bounced_sessions,
  bounce_rate,
  mobile_sessions,
  mobile_session_rate,
  prior_purchase_sessions,
  prior_transactions,
  prior_revenue,
  days_since_last_session,
  active_days,
  distinct_countries,
  last_operating_system,
  last_device_category,
  last_country,
  last_channel_grouping,
  last_traffic_source,
  last_traffic_medium
FROM
  aggregated
ORDER BY
  observation_window_days,
  visitor_id;

