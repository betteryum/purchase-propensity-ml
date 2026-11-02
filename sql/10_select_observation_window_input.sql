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
  `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
WHERE
  data_split = @data_split
  AND cutoff_date = @cutoff_date
ORDER BY
  observation_window_days,
  visitor_id;

