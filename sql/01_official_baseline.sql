#尝试训练官方 Logistic baseline
CREATE OR REPLACE MODEL
  `ml-project-513100.bqml_tutorial.sample_model`
OPTIONS(
  model_type = 'logistic_reg'
) AS

SELECT
  IF(totals.transactions IS NULL, 0, 1) AS label,
  IFNULL(device.operatingSystem, '') AS os,
  device.isMobile AS is_mobile,
  IFNULL(geoNetwork.country, '') AS country,
  IFNULL(totals.pageviews, 0) AS pageviews
FROM
  `bigquery-public-data.google_analytics_sample.ga_sessions_*`
WHERE
  _TABLE_SUFFIX BETWEEN '20160801' AND '20170630';

# 官方时间外的评估
SELECT
  *
FROM
  ML.EVALUATE(
    MODEL `ml-project-513100.bqml_tutorial.sample_model`,
    (
      SELECT
        IF(totals.transactions IS NULL, 0, 1) AS label,
        IFNULL(device.operatingSystem, '') AS os,
        device.isMobile AS is_mobile,
        IFNULL(geoNetwork.country, '') AS country,
        IFNULL(totals.pageviews, 0) AS pageviews
      FROM
        `bigquery-public-data.google_analytics_sample.ga_sessions_*`
      WHERE
        _TABLE_SUFFIX BETWEEN '20170701' AND '20170801'
    )
  );