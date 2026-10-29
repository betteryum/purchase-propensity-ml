-- Task 5B, job A: create the session-level staging table.
-- Run this entire file as one BigQuery job.

CREATE SCHEMA IF NOT EXISTS `ml-project-513100.purchase_propensity`
OPTIONS(location = 'US');

-- Sandbox applies automatic partition expiration. Historical 2016-2017 date
-- partitions would expire immediately, so this table is deliberately
-- unpartitioned and clustered instead.
DROP TABLE IF EXISTS
  `ml-project-513100.purchase_propensity.sessions_v1`;

CREATE TABLE
  `ml-project-513100.purchase_propensity.sessions_v1`
CLUSTER BY session_date, visitor_id AS
SELECT
  fullVisitorId AS visitor_id,
  visitId AS visit_id,
  -- The public sample contains collisions in (fullVisitorId, visitId).
  -- (fullVisitorId, visitStartTime) is empirically unique across all rows.
  CONCAT(fullVisitorId, '-', CAST(visitStartTime AS STRING)) AS session_id,
  visitNumber AS visit_number,
  PARSE_DATE('%Y%m%d', _TABLE_SUFFIX) AS session_date,
  TIMESTAMP_SECONDS(visitStartTime) AS session_start_utc,
  IFNULL(totals.pageviews, 0) AS pageviews,
  IFNULL(totals.hits, 0) AS hits,
  IFNULL(totals.timeOnSite, 0) AS time_on_site_seconds,
  IFNULL(totals.bounces, 0) AS bounced,
  IFNULL(totals.transactions, 0) AS transactions,
  IFNULL(totals.totalTransactionRevenue, 0) AS transaction_revenue_micros,
  IFNULL(device.operatingSystem, 'unknown') AS operating_system,
  IFNULL(device.browser, 'unknown') AS browser,
  IFNULL(device.deviceCategory, 'unknown') AS device_category,
  IFNULL(device.isMobile, FALSE) AS is_mobile,
  IFNULL(geoNetwork.country, 'unknown') AS country,
  IFNULL(geoNetwork.region, 'unknown') AS region,
  IFNULL(geoNetwork.city, 'unknown') AS city,
  IFNULL(trafficSource.source, 'unknown') AS traffic_source,
  IFNULL(trafficSource.medium, 'unknown') AS traffic_medium,
  IFNULL(channelGrouping, 'unknown') AS channel_grouping
FROM
  `bigquery-public-data.google_analytics_sample.ga_sessions_*`
WHERE
  _TABLE_SUFFIX BETWEEN '20160801' AND '20170801'
  AND fullVisitorId IS NOT NULL;

