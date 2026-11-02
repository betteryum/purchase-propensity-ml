-- Issue #23: construct symmetric 7/14/30-day point-in-time features.
-- Use explicit DDL followed by INSERT rather than CTAS. This makes the write
-- observable as a DML child job and lets the script assert persisted rows
-- before reporting success.

CREATE OR REPLACE TABLE
  `ml-project-513100.purchase_propensity.observation_window_dataset_v1` (
    visitor_id STRING NOT NULL,
    cutoff_date DATE NOT NULL,
    observation_window_days INT64 NOT NULL,
    data_split STRING NOT NULL,
    future_purchase_14d INT64 NOT NULL,
    has_history INT64 NOT NULL,
    sessions INT64 NOT NULL,
    pageviews INT64 NOT NULL,
    hits INT64 NOT NULL,
    time_on_site_seconds INT64 NOT NULL,
    avg_pageviews_per_session FLOAT64 NOT NULL,
    max_pageviews_in_session INT64 NOT NULL,
    bounced_sessions INT64 NOT NULL,
    bounce_rate FLOAT64 NOT NULL,
    mobile_sessions INT64 NOT NULL,
    mobile_session_rate FLOAT64 NOT NULL,
    prior_purchase_sessions INT64 NOT NULL,
    prior_transactions INT64 NOT NULL,
    prior_revenue INT64 NOT NULL,
    days_since_last_session INT64 NOT NULL,
    active_days INT64 NOT NULL,
    distinct_countries INT64 NOT NULL,
    last_operating_system STRING NOT NULL,
    last_device_category STRING NOT NULL,
    last_country STRING NOT NULL,
    last_channel_grouping STRING NOT NULL,
    last_traffic_source STRING NOT NULL,
    last_traffic_medium STRING NOT NULL,
    feature_window_start DATE NOT NULL,
    feature_window_end_exclusive DATE NOT NULL,
    feature_min_session_date DATE,
    feature_max_session_date DATE
  )
PARTITION BY cutoff_date
CLUSTER BY observation_window_days, data_split, visitor_id;

INSERT INTO
  `ml-project-513100.purchase_propensity.observation_window_dataset_v1`

WITH spine AS (
  SELECT
    visitor_id,
    cutoff_date,
    data_split,
    future_purchase_14d,
    feature_window_end_exclusive
  FROM
    `ml-project-513100.purchase_propensity.modeling_dataset_v1`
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
      SAFE_DIVIDE(SUM(s.pageviews), COUNT(s.session_id)),
      0.0
    ) AS avg_pageviews_per_session,
    COALESCE(MAX(s.pageviews), 0) AS max_pageviews_in_session,
    COUNTIF(COALESCE(s.bounced, 0) > 0) AS bounced_sessions,
    COALESCE(
      SAFE_DIVIDE(
        COUNTIF(COALESCE(s.bounced, 0) > 0),
        COUNT(s.session_id)
      ),
      0.0
    ) AS bounce_rate,
    COUNTIF(COALESCE(s.is_mobile, FALSE)) AS mobile_sessions,
    COALESCE(
      SAFE_DIVIDE(
        COUNTIF(COALESCE(s.is_mobile, FALSE)),
        COUNT(s.session_id)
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
        ORDER BY s.session_start_utc DESC, s.session_id DESC
        LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_operating_system,
    COALESCE(
      ARRAY_AGG(
        IF(s.session_id IS NULL, NULL, s.device_category)
        IGNORE NULLS
        ORDER BY s.session_start_utc DESC, s.session_id DESC
        LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_device_category,
    COALESCE(
      ARRAY_AGG(
        IF(s.session_id IS NULL, NULL, s.country)
        IGNORE NULLS
        ORDER BY s.session_start_utc DESC, s.session_id DESC
        LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_country,
    COALESCE(
      ARRAY_AGG(
        IF(s.session_id IS NULL, NULL, s.channel_grouping)
        IGNORE NULLS
        ORDER BY s.session_start_utc DESC, s.session_id DESC
        LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_channel_grouping,
    COALESCE(
      ARRAY_AGG(
        IF(s.session_id IS NULL, NULL, s.traffic_source)
        IGNORE NULLS
        ORDER BY s.session_start_utc DESC, s.session_id DESC
        LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_traffic_source,
    COALESCE(
      ARRAY_AGG(
        IF(s.session_id IS NULL, NULL, s.traffic_medium)
        IGNORE NULLS
        ORDER BY s.session_start_utc DESC, s.session_id DESC
        LIMIT 1
      )[SAFE_OFFSET(0)],
      '__NO_HISTORY__'
    ) AS last_traffic_medium,

    e.feature_window_start,
    e.feature_window_end_exclusive,
    MIN(s.session_date) AS feature_min_session_date,
    MAX(s.session_date) AS feature_max_session_date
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

SELECT *
FROM aggregated;

ASSERT (
  SELECT COUNT(*)
  FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
) = 8525244 AS 'INSERT did not persist the expected 8,525,244 rows.';

ASSERT (
  SELECT COUNT(DISTINCT observation_window_days)
  FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
) = 3 AS 'INSERT did not persist all three observation windows.';

SELECT
  COUNT(*) AS persisted_row_count,
  COUNT(DISTINCT observation_window_days) AS persisted_window_count,
  MIN(cutoff_date) AS min_cutoff_date,
  MAX(cutoff_date) AS max_cutoff_date
FROM
  `ml-project-513100.purchase_propensity.observation_window_dataset_v1`;

