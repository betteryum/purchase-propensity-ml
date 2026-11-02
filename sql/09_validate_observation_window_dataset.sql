-- Issue #23 acceptance checks. Any failed invariant aborts the script.

ASSERT (
  SELECT COUNT(*)
  FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
) = 8525244 AS 'Unexpected total row count.';

ASSERT (
  SELECT COUNT(*)
  FROM (
    SELECT visitor_id, cutoff_date, observation_window_days, COUNT(*) AS n
    FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
    GROUP BY visitor_id, cutoff_date, observation_window_days
    HAVING n != 1
  )
) = 0 AS 'Duplicate visitor-cutoff-window keys detected.';

ASSERT (
  SELECT COUNT(*)
  FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
  WHERE observation_window_days NOT IN (7, 14, 30)
) = 0 AS 'Unexpected observation window.';

ASSERT (
  SELECT COUNT(*)
  FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
  WHERE data_split NOT IN ('train', 'validation', 'test', 'purged')
) = 0 AS 'Unexpected split value.';

ASSERT (
  SELECT COUNT(*)
  FROM (
    SELECT observation_window_days, data_split
    FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
    GROUP BY observation_window_days, data_split
  )
) = 12 AS 'Expected exactly three windows by four splits.';

ASSERT (
  SELECT COUNT(*)
  FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
  WHERE
    feature_min_session_date < feature_window_start
    OR feature_max_session_date >= feature_window_end_exclusive
) = 0 AS 'Point-in-time window violation detected.';

ASSERT (
  SELECT COUNT(*)
  FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
  WHERE
    sessions < 0
    OR pageviews < 0
    OR hits < 0
    OR active_days < 0
    OR bounce_rate NOT BETWEEN 0 AND 1
    OR mobile_session_rate NOT BETWEEN 0 AND 1
) = 0 AS 'Invalid feature domain detected.';

ASSERT (
  SELECT COUNT(*)
  FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
  WHERE
    visitor_id IS NULL
    OR cutoff_date IS NULL
    OR data_split IS NULL
    OR future_purchase_14d IS NULL
    OR has_history IS NULL
    OR sessions IS NULL
    OR pageviews IS NULL
    OR hits IS NULL
    OR time_on_site_seconds IS NULL
    OR last_operating_system IS NULL
    OR last_device_category IS NULL
    OR last_country IS NULL
    OR last_channel_grouping IS NULL
    OR last_traffic_source IS NULL
    OR last_traffic_medium IS NULL
) = 0 AS 'Required modeling values contain NULL.';

ASSERT (
  SELECT COUNT(*)
  FROM (
    SELECT visitor_id, cutoff_date
    FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
    GROUP BY visitor_id, cutoff_date
    HAVING
      COUNT(*) != 3
      OR COUNT(DISTINCT future_purchase_14d) != 1
      OR COUNT(DISTINCT data_split) != 1
  )
) = 0 AS 'Window rows do not share one label and split.';

ASSERT (
  WITH wide AS (
    SELECT
      visitor_id,
      cutoff_date,
      MAX(IF(observation_window_days = 7, sessions, NULL)) AS sessions_7,
      MAX(IF(observation_window_days = 14, sessions, NULL)) AS sessions_14,
      MAX(IF(observation_window_days = 30, sessions, NULL)) AS sessions_30,
      MAX(IF(observation_window_days = 7, pageviews, NULL)) AS pageviews_7,
      MAX(IF(observation_window_days = 14, pageviews, NULL)) AS pageviews_14,
      MAX(IF(observation_window_days = 30, pageviews, NULL)) AS pageviews_30,
      MAX(IF(observation_window_days = 7, hits, NULL)) AS hits_7,
      MAX(IF(observation_window_days = 14, hits, NULL)) AS hits_14,
      MAX(IF(observation_window_days = 30, hits, NULL)) AS hits_30,
      MAX(IF(observation_window_days = 7, has_history, NULL)) AS history_7,
      MAX(IF(observation_window_days = 14, has_history, NULL)) AS history_14,
      MAX(IF(observation_window_days = 30, has_history, NULL)) AS history_30
    FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
    GROUP BY visitor_id, cutoff_date
  )
  SELECT COUNT(*)
  FROM wide
  WHERE
    sessions_7 > sessions_14 OR sessions_14 > sessions_30
    OR pageviews_7 > pageviews_14 OR pageviews_14 > pageviews_30
    OR hits_7 > hits_14 OR hits_14 > hits_30
    OR history_7 > history_14 OR history_14 > history_30
) = 0 AS 'Nested-window monotonicity violation detected.';

ASSERT (
  SELECT COUNT(*)
  FROM (
    SELECT
      observation_window_days,
      data_split,
      COUNT(*) AS row_count,
      SUM(future_purchase_14d) AS positives
    FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
    GROUP BY observation_window_days, data_split
  )
  WHERE
    (data_split = 'train' AND (row_count != 2216532 OR positives != 3635))
    OR (data_split = 'validation' AND (row_count != 205112 OR positives != 403))
    OR (data_split = 'test' AND (row_count != 259007 OR positives != 551))
    OR (data_split = 'purged' AND (row_count != 161097 OR positives != 349))
) = 0 AS 'Split/window row or positive totals changed.';

SELECT
  observation_window_days,
  data_split,
  COUNT(*) AS row_count,
  SUM(future_purchase_14d) AS positives,
  AVG(future_purchase_14d) AS positive_rate,
  AVG(has_history) AS history_coverage,
  AVG(sessions) AS mean_sessions,
  AVG(pageviews) AS mean_pageviews
FROM `ml-project-513100.purchase_propensity.observation_window_dataset_v1`
GROUP BY observation_window_days, data_split
ORDER BY observation_window_days, data_split;

