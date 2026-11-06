# Phase 4 — Batch Scoring Command

**Issue:** #29
**Protocol:** `phase4-batch-scoring-v1`
**Status:** Implemented; final evidence is generated only from a clean commit.

## Purpose

Issue #29 turns the unified Issue #28 model artifact into a repeatable batch
inference command. It accepts one label-free visitor-cutoff feature batch and
produces one ranked prediction row per visitor.

This issue does not write to BigQuery. Issue #30 owns persistent, versioned
output-table writes. Separating inference from storage makes each component
testable and keeps database side effects out of the scoring core.

## Input contract

Each input batch must contain exactly:

- `visitor_id`;
- `cutoff_date`;
- the ordered 24 raw features embedded in the unified artifact.

The command rejects:

- target and label-window columns;
- `data_split`;
- missing or empty visitor IDs;
- duplicate visitor-cutoff rows;
- multiple or unexpected cutoff dates;
- missing or extra columns;
- infinite numeric values.

The Issue #29 evidence uses the 2016-09-05 train cutoff only. A preparation
command projects the historical source file to a label-free scoring input and
writes a SHA-256 receipt proving its provenance. Test is not accessed.

## Output contract

The output contains:

| Column | Meaning |
|---|---|
| `visitor_id` | Stable visitor identifier |
| `cutoff_date` | Scoring cutoff |
| `purchase_probability` | Predicted future-14-day purchase probability |
| `score_rank` | Deterministic descending rank |
| `score_rank_fraction` | Rank divided by batch size |
| `selected_top_1pct` | Exact-capacity marketing selection flag |
| `model_name` | Frozen model identity |
| `artifact_sha256` | Exact model artifact identity |
| `batch_id` | Content-addressed input/model/cutoff identity |

Ties are resolved by ascending `visitor_id`. This is an operational rule for
selecting an exact number of visitors, not a change to the tie-aware validation
metrics used in Phase 3.

For 59,752 rows, the selected Top 1% capacity is `ceil(597.52) = 598` visitors.

## Safety and reproducibility

- The artifact hash is verified before loading.
- The smoke input hash is verified before scoring.
- No `fit` method is called.
- The output is written atomically.
- Existing outputs require explicit `--overwrite`.
- Batch identity is deterministic from input hash, artifact hash, cutoff, and
  protocol.
- MLflow records artifact identity, input identity, cutoff, row count, runtime,
  and output evidence.
- Test remains untouched and no evaluation claim is made.

## Authoritative references

- scikit-learn, *Common pitfalls and recommended practices*.
- MLflow, *Model signatures and input examples*.
- Google Cloud Architecture Center, *Guidelines for developing high-quality,
  predictive ML solutions*.
- Google Cloud Architecture Center, *MLOps: Continuous delivery and automation
  pipelines in machine learning*.
