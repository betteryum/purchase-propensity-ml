# Phase 5 Evidence Map

**Status:** Current evidence baseline for the portfolio release

**Scope:** Documentation and release claims only

**Model boundary:** Frozen after Phase 3; the locked final test is consumed

## Purpose

Phase 5 must present existing evidence without retraining, rescoring the locked
test, selecting a new threshold, or creating a new predictive-performance
claim. This map identifies the committed source for the claims that may appear
in the README, diagrams, model card, reproduction guide, interview notes, and
release notes.

## Prediction Contract

| Item | Accepted value | Committed source |
|---|---|---|
| Prediction unit | One eligible visitor at one weekly cutoff | `docs/prediction_contract.md` |
| Observation | Mixed 7-day and 30-day history | `docs/prediction_contract.md` |
| Availability gap | The calendar day immediately before cutoff is excluded | `docs/prediction_contract.md` |
| Label | Purchase in `[cutoff, cutoff + 14 days)` | `docs/prediction_contract.md` |
| Cadence | Weekly | `docs/prediction_contract.md` |
| Identifier | Anonymous browser-level `fullVisitorId` | `docs/prediction_contract.md` |
| Selection metric | Validation average precision | `docs/phases/phase-3-final-model-selection.md` |
| Operational metric | Within-cutoff Lift@1% | `docs/phases/phase-3-evaluation-metrics.md` |

## Frozen Model

| Item | Accepted value | Committed source |
|---|---|---|
| Model | `lgbm_r4_stochastic_regularized` | `docs/decisions/0010-select-r4-final-model.md` |
| Family | LightGBM | `docs/decisions/0010-select-r4-final-model.md` |
| Seed | 42 | `docs/decisions/0010-select-r4-final-model.md` |
| Trees | 168 | `docs/phases/phase-3-final-model-selection.md` |
| Representation | Mixed 7-day and 30-day features | `docs/phases/phase-3-final-model-selection.md` |
| Probability representation | Raw, not calibrated | `docs/phases/phase-3-final-model-selection.md` |
| Source MLflow run | `85a0150d05bf4961a892b1379bdc88b0` | `reports/metrics/regularized_lightgbm_registry.json` |

## Validation Results

| Metric | Accepted value | Committed source |
|---|---:|---|
| Average precision | 0.063404 | `reports/metrics/regularized_lightgbm_registry.json` |
| Lift@1% | 29.998 | `reports/metrics/regularized_lightgbm_registry.json` |
| Weekly-min Lift@1% | 24.724 | `reports/metrics/regularized_lightgbm_registry.json` |
| Log loss | 0.010212 | `reports/metrics/regularized_lightgbm_registry.json` |
| Brier score | 0.001895 | `reports/metrics/regularized_lightgbm_registry.json` |

These values are validation evidence. They must not be described as live or
post-deployment performance.

## One-Time Locked Final Test

| Item | Accepted value | Committed source |
|---|---:|---|
| Final-test run | `2163929eb79444a3907508c54be514dc` | `reports/final_test/final_test_access_receipt.json` |
| Rows | 259,007 | `reports/final_test/final_test_metrics.json` |
| Positives | 551 | `reports/final_test/final_test_metrics.json` |
| Average precision | 0.053201 | `reports/final_test/final_test_metrics.json` |
| ROC AUC | 0.950665 | `reports/final_test/final_test_metrics.json` |
| Log loss | 0.010915 | `reports/final_test/final_test_metrics.json` |
| Brier score | 0.002063 | `reports/final_test/final_test_metrics.json` |
| Precision@1% | 0.062114 | `reports/final_test/final_test_metrics.json` |
| Recall@1% | 0.292196 | `reports/final_test/final_test_metrics.json` |
| Lift@1% | 29.198 | `reports/final_test/final_test_metrics.json` |
| Weekly-min Lift@1% | 20.146 | `reports/final_test/final_test_weekly_metrics.csv` |

The test is consumed. Phase 5 may quote committed results but may not access,
rescore, slice, recalibrate, or use the test for any new decision.

## Phase 3A Robustness and Uncertainty

| Evidence family | Primary committed source | Required interpretation |
|---|---|---|
| Rolling-origin temporal backtest | `reports/phase3a/rolling_origin_results.json` | Preserve all folds and individual-week downside |
| Five-seed stability | `reports/phase3a/r4_seed_stability_results.json` | Pooled metrics were stable; weekly-min Lift was more sensitive |
| Paired visitor bootstrap | `reports/phase3a/paired_cluster_bootstrap_summary.json` | The AP interval included zero |
| Predefined validation slices | `reports/phase3a/validation_slice_summary.json` | Unsupported and empty device slices remain limitations |

The narrative source of truth is
`docs/phases/phase-3a-closeout.md`. Phase 5 must retain null, unfavorable,
low-support, and unsupported findings.

## Phase 4 Engineering Evidence

| Issue | Evidence identity | Accepted claim |
|---:|---|---|
| #27 | MLflow `36408006d5684d9c88f0db4fd748dfd6` | Configuration-driven training on permitted fit splits |
| #28 | MLflow `bfb130e4d930436ebeacd0404874e409` | Unified preprocessing-plus-model artifact |
| #28 | SHA-256 `4e82e81d67d856ca8fc14506c7fc8723caa96a4eb39e0ea2ef341b7f8478c704` | Exact artifact identity |
| #29 | MLflow `8a3073a6ece44fd1ae764df3d3980f03` | Deterministic label-free batch scoring |
| #29 | Batch `9eadc9f80c5ab0058fdf4022` | 59,752 rows scored; 598 selected at 1% |
| #30 | MLflow `016b3241ddff4f36826d3969eefd9517` | Versioned and idempotent BigQuery demonstration |
| #34 | MLflow `d1d97cbbb7ac445a802bc0c0cdcf08ab` | 50 pre-label checks passed; delayed performance pending |
| #35 | MLflow `817e77598fff4c629ae7854947fbd005` | Non-editable clean-wheel reproduction |
| #35 | SHA-256 `5d8f3bbcf1d0a5275ab9d7e32e8b61a25a224a084e3147644235373c2f1e1c93` | Exact wheel identity |

The narrative source of truth is `docs/phases/phase-4-closeout.md`. The three
incident records under `docs/incidents/` are retained engineering evidence.

## Claim Classification

### Supported

- Leakage-safe, time-aware visitor-cutoff modeling.
- Controlled validation-only model selection followed by one locked test.
- Robustness audits that retain uncertainty and unsupported slices.
- A production-style batch pipeline with configuration, unified artifact,
  deterministic scoring, versioned output, tests, CI, pre-label monitoring,
  and clean-wheel reproduction.
- Lineage through Git, hashes, receipts, and MLflow Tracking.

### Future-data-only

- Post-label production AP, Lift, log loss, or Brier monitoring.
- Reliable production label-arrival service levels.
- Randomized campaign incrementality and campaign ROI.
- Operational alert routing and an on-call response process.
- Retraining, candidate promotion, rollback, or continuous scheduling.

These items belong in the Phase 5 limitations and future-data document. They
must be labeled as unimplemented and must not be simulated into a production
claim.

### Prohibited

- Fully production deployed.
- Real-time serving.
- Automatic retraining or promotion.
- Mature post-label performance monitoring.
- Enterprise orchestration, alert routing, or secrets management.
- Causal targeting or uplift modeling.
- Any new conclusion derived from the consumed locked test.

## Release Rule

Every portfolio number must resolve to a committed source listed here or to a
later Phase 5 artifact that itself validates against these sources. The final
public-readiness audit must run against the exact release commit.
