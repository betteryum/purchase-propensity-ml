# Data Dictionary — Deprecated Phase 1 Draft

**Status:** Deprecated
**Superseded:** 2026-11-06

This file was an early Phase 1 inventory of candidate Google Analytics source
fields. It is retained so that historical links remain valid, but it is no
longer an authoritative schema, feature definition, or modeling contract.

The original draft mixed three different layers:

1. raw Google Analytics export fields;
2. staged session-table columns;
3. model-ready visitor-cutoff features.

Those layers are now documented separately and validated against the
implemented SQL and Python contracts.

## Current Authoritative Sources

| Information needed | Authoritative source |
|---|---|
| Model-ready table schema | [Modeling data dictionary](modeling_data_dictionary.md) |
| Session staging and session identity | [Phase 1 session staging](phases/phase-1-session-staging.md) |
| Model feature inclusion and roles | [Feature contract](../configs/feature_contract.yaml) |
| Prediction-time availability | [Prediction contract](prediction_contract.md) |
| Leakage controls and audit results | [Leakage audit](leakage_audit.md) |
| Feature-quality findings | [Phase 3 feature experiments](phases/phase-3-feature-experiments.md) |

## Source Dataset

The public source remains:

`bigquery-public-data.google_analytics_sample.ga_sessions_*`

The source uses the legacy Universal Analytics export structure. One source row
generally represents one session and contains nested records including totals,
device, geography, traffic source, and hits.

Raw source fields must not be used as model features merely because they exist
in the export. A field is eligible only when the current contracts define:

- its prediction-time availability;
- its transformation;
- its missing-value semantics;
- its feature role;
- its leakage status.

## Layer Ownership

| Layer | Purpose | Primary implementation |
|---|---|---|
| Raw source | Public Google Analytics export | BigQuery public dataset |
| Session staging | One validated session row | `sql/03a_create_session_table.sql` |
| Visitor-cutoff modeling table | Point-in-time features and future label | `sql/04_build_modeling_dataset.sql` |
| Python feature contract | Training and scoring column roles | `configs/feature_contract.yaml` |
| Model artifact | Preprocessing and estimator behavior | MLflow model artifact |

## Historical Findings Preserved Elsewhere

The implemented documentation records several decisions that were unresolved
in this original draft:

- the prediction unit is `visitor_id × cutoff_date`;
- the session identifier was rebuilt after detecting collisions in the initial
  visitor-plus-visit-ID assumption;
- features use only permitted pre-cutoff information;
- the target is future purchase within 14 days;
- the final representation combines 7-day and 30-day history;
- `distinct_device_categories_30d` was identified as zero variance and excluded
  from the effective model feature set.

## Use of This File

Do not add new schema definitions to this deprecated file.

Update the corresponding authoritative contract instead:

- schema changes belong in `modeling_data_dictionary.md`;
- feature-role changes belong in `configs/feature_contract.yaml`;
- timing changes require a new version of `prediction_contract.md`;
- session-source changes belong in the session-staging documentation and SQL.
