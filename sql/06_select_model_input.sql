-- Phase 3 model-input interface.
-- This query intentionally excludes all future and window audit columns.
-- Parameters:
--   @data_split  STRING
--   @cutoff_date DATE

SELECT
  visitor_id,
  cutoff_date,
  data_split,
  future_purchase_14d,

  sessions_7d,
  sessions_30d,
  pageviews_7d,
  pageviews_30d,
  hits_30d,
  time_on_site_seconds_30d,
  avg_pageviews_per_session_30d,
  max_pageviews_in_session_30d,
  bounced_sessions_30d,
  bounce_rate_30d,
  mobile_sessions_30d,
  mobile_session_rate_30d,
  prior_purchase_sessions_30d,
  prior_transactions_30d,
  prior_revenue_30d,
  days_since_last_session,
  active_days_30d,
  distinct_countries_30d,
  distinct_device_categories_30d,

  last_operating_system,
  last_device_category,
  last_country,
  last_channel_grouping,
  last_traffic_source,
  last_traffic_medium
FROM
  `ml-project-513100.purchase_propensity.modeling_dataset_v1`
WHERE
  data_split = @data_split
  AND cutoff_date = @cutoff_date
ORDER BY
  visitor_id;

