-- Reference schema for the Phase 4 versioned prediction output.
-- The Python publisher creates and validates this same contract through the
-- BigQuery Tables API. Do not run this file after the table already contains
-- accepted prediction batches.

CREATE TABLE IF NOT EXISTS
  `ml-project-513100.purchase_propensity.predictions_v1` (
    visitor_id STRING NOT NULL,
    cutoff_date DATE NOT NULL,
    purchase_probability FLOAT64 NOT NULL,
    score_rank INT64 NOT NULL,
    score_rank_fraction FLOAT64 NOT NULL,
    selected_top_1pct BOOL NOT NULL,
    model_name STRING NOT NULL,
    artifact_sha256 STRING NOT NULL,
    batch_id STRING NOT NULL,
    scored_at_utc TIMESTAMP NOT NULL,
    scoring_run_id STRING NOT NULL,
    scoring_protocol STRING NOT NULL,
    input_sha256 STRING NOT NULL,
    local_output_sha256 STRING NOT NULL,
    output_schema_version STRING NOT NULL
  )
PARTITION BY
  DATE(scored_at_utc)
CLUSTER BY
  cutoff_date,
  model_name,
  batch_id,
  visitor_id
OPTIONS (
  description = 'Versioned batch purchase-propensity predictions',
  require_partition_filter = TRUE
);
