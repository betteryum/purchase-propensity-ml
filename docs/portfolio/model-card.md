# Model Card — Weekly Purchase Propensity R4

| Field | Value |
| --- | --- |
| Model | `lgbm_r4_stochastic_regularized` |
| Family | LightGBM binary classifier |
| Model-card version | `phase5-model-card-v1` |
| Decision status | Frozen after validation selection and one-time locked test |
| Primary use | Weekly within-cutoff ranking for a capacity-limited marketing list |
| Primary selection metric | Validation average precision |
| Primary operational metric | Within-cutoff Lift@1% |
| Probability representation | Raw and uncalibrated |

## 1. Model summary

The model ranks eligible browser-level visitors by their estimated probability
of purchasing during the next 14 days. At each weekly cutoff, the operational
demonstration selects the highest-ranked 1%.

This is a propensity model, not an uplift or causal model. A high score means
the observed browser history resembles histories associated with future
purchase; it does not mean marketing will cause that purchase.

The repository demonstrates a configuration-driven, production-style batch
pipeline. It does not demonstrate a continuously operated company production
system, real-time serving, live campaign integration, or automatic retraining.

## 2. Model identity

| Property | Frozen value |
| --- | --- |
| Model name | `lgbm_r4_stochastic_regularized` |
| Objective | Binary purchase prediction |
| Random seed | 42 |
| Trees | 168 |
| Learning rate | 0.05 |
| Leaves / maximum depth | 15 / 5 |
| Minimum child samples | 500 |
| L1 / L2 regularization | 0.5 / 5.0 |
| Row / column sampling | 0.8 / 0.8 |
| Representation | Mixed 7-day and 30-day features |
| Dropped feature | `distinct_device_categories_30d` |
| Rare-category minimum frequency | 500 |
| Probability output | Raw, uncalibrated |
| Phase 3 source MLflow run | `85a0150d05bf4961a892b1379bdc88b0` |
| Selection-decision MLflow run | `6975f1898cd94aeaae9b142b3defc623` |
| Locked final-test MLflow run | `2163929eb79444a3907508c54be514dc` |

The fixed specification uses LightGBM's deterministic CPU option with forced
column-wise histogram construction. Determinism is scoped to the recorded
data, parameters, software, and execution environment; it is not a claim of
bitwise identity across arbitrary LightGBM versions or platforms.

## 3. Intended use

### Supported use

- Score one eligible visitor at one weekly cutoff.
- Rank visitors within the same cutoff.
- Produce a human-reviewed shortlist when outreach capacity is approximately
  1% of eligible visitors.
- Support offline engineering demonstrations of batch scoring, lineage,
  monitoring, and versioned prediction output.

The score is a decision-support signal. Campaign owners remain responsible for
eligibility, consent and suppression rules, frequency caps, channel policy,
budget, customer experience, and human review.

### Out-of-scope use

Do not use this model for:

- causal targeting, uplift prediction, or incremental-purchase claims;
- automatic campaign execution or individual treatment assignment without an
  approved operational policy;
- credit, employment, housing, education, insurance, health care, or another
  high-impact eligibility decision;
- real-time scoring or cross-company identity resolution;
- interpreting `visitor_id` as a verified person, customer, or household;
- interpreting raw scores as guaranteed individual purchase probabilities;
- demographic fairness claims;
- automatic retraining, promotion, rollback, or alert response;
- any new decision based on the consumed locked test.

## 4. Prediction contract

| Contract item | Accepted definition |
| --- | --- |
| Prediction unit | One eligible visitor at one weekly cutoff |
| Entity | Anonymous browser-level `fullVisitorId`, represented as `visitor_id` |
| Eligibility | At least one observed session in the historical eligibility interval |
| Cadence | Weekly, at the beginning of Monday in the reporting calendar |
| Observation | Mixed recent 7-day and core 30-day history |
| Availability gap | The calendar day immediately before cutoff is excluded |
| Label | At least one purchase in `[cutoff, cutoff + 14 days)` |
| Historical purchasers | Remain eligible; prior behavior may be used if known before cutoff |
| Split design | Chronological train, purge, validation, purge, test |
| Ranking policy | Descending probability within cutoff; visitor ID is deterministic tie-breaker |
| Operational capacity | Top 1% within each cutoff |

The one-day availability gap is a conservative engineering assumption based on
the documented daily export schedule. The public dataset lacks original table
arrival timestamps, so it is not an observed source-system service level.

## 5. Inputs and features

The unified feature contract starts with 25 declared model features. The frozen
representation drops one zero-variance candidate, leaving 24 raw inputs:

- activity and engagement over 7-day and 30-day windows;
- recency and active-day measures;
- bounce, pageview, hit, and time-on-site summaries;
- prior purchase, transaction, and revenue history known before cutoff;
- device, operating-system, geography, channel, source, and medium context.

Identifiers, split fields, labels, label-window fields, feature audit columns,
and future-purchase fields are forbidden model inputs. The Phase 4 fitted
pipeline transformed the 24 raw features into 186 encoded features.

The model does not receive a verified person identity or protected-class
attributes. Absence of those attributes does not establish privacy or fairness.

## 6. Data

### Modeling dataset

The historical modeling table contains 2,841,748 visitor-cutoff rows and 4,938
positive outcomes. It covers approximately one year of the public Google
Analytics sample. The rare outcome and limited time span constrain weekly,
subgroup, seasonal, and long-term generalization claims.

### Selection and evaluation partitions

| Partition | Rows | Positives | Role |
| --- | ---: | ---: | --- |
| Train | 2,216,532 | 3,635 | Fit candidate models and preprocessing |
| Validation | 205,112 | 403 | Select model and representation |
| Purged | 161,097 | 349 | Prevent 14-day label windows crossing split boundaries |
| Locked test | 259,007 | 551 | One-time confirmation after selection |

The Phase 4 deployment candidate was fitted on train plus validation:
2,421,644 rows and 4,038 positives. That refit created an operational artifact;
it did not create a new evaluation claim.

## 7. Evaluation protocol

Candidate selection used validation average precision, subject to retained
Lift@1%, weekly-min Lift, log-loss, and Brier safeguards. The final test was
accessed once only after the model, representation, seed, tree count, and raw
probability choice were frozen.

The 1% operating point was declared before final-test access. Other capacity
figures are sensitivity descriptions, not post-test threshold selection. Phase
5 reads committed reports only; it does not reload, rescore, slice, or
recalibrate the final test.

### Primary results

| Metric | Validation | Locked test | Interpretation |
| --- | ---: | ---: | --- |
| Average precision | 0.063404 | 0.053201 | Primary selection metric weakened on test |
| ROC AUC | 0.946933 | 0.950665 | Secondary ranking metric |
| Log loss | 0.010212 | 0.010915 | Higher and therefore worse on test |
| Brier score | 0.001895 | 0.002063 | Higher and therefore worse on test |
| Precision@1% | 0.058938 | 0.062114 | Test top-1% purchase rate was 6.21% |
| Recall@1% | 0.300248 | 0.292196 | Test top 1% captured 161 of 551 purchasers |
| Lift@1% | 29.998 | 29.198 | Test concentration was 29.20 times random targeting |
| Weekly-min Lift@1% | 24.724 | 20.146 | Worst-week result weakened materially |

The test retained useful ranking concentration but did not reproduce every
validation result. AP fell 16.09%, Lift@1% fell 2.67%, and weekly-min Lift fell
18.52%; log loss and Brier score also worsened. These gaps remain visible.

Full tables and figures are in
[Results and uncertainty](results-and-uncertainty.md).

## 8. Robustness and uncertainty

Phase 3A audited the frozen decision without reopening selection:

- **Temporal:** all four rolling-origin fold aggregates favored R4 over
  Logistic, but individual weekly Lift was higher in 13 of 16 weeks, equal in
  one, and lower in two. Expanding-history folds are not independent future
  deployments.
- **Seed:** all five declared seeds exceeded Logistic on pooled AP and Lift;
  only seed 42 exceeded Logistic on weekly-min Lift.
- **Visitor-cluster bootstrap:** the R4-minus-Logistic Lift@1% and log-loss 95%
  intervals excluded zero. AP, Brier, and weekly-min Lift intervals included
  zero, so definitive superiority is not claimed for those metrics.
- **Slices:** six sufficiently supported purchase-history, desktop, and
  activity slices favored R4 descriptively. Mobile had only 13 positives,
  tablet had zero positives, and unknown/other was empty. No winner is declared
  for unsupported device slices.

These findings support ranking usefulness while preserving temporal downside,
worst-week sensitivity, uncertainty, and coverage gaps.

## 9. Ethical considerations and foreseeable risks

- A browser ID is not a verified person. One person may have multiple devices,
  while a device or browser may be shared, reset, blocked, or absent.
- Behavioral histories remain privacy-relevant even without direct names.
  Collection, retention, linking, inference, access, and deletion require
  organizational controls that this repository does not prove.
- Capacity-limited targeting produces false positives and false negatives and
  can repeatedly favor visitors with richer observable histories.
- Geography, device, and acquisition features can correlate with sensitive
  social conditions. Operational slices are not demographic fairness audits.
- High propensity does not imply persuadability. Selected-group conversion
  cannot establish incremental impact because selection favors visitors who
  already appear likely to purchase.

A real campaign would require opt-out and suppression handling, frequency
caps, privacy review, appropriate channel policy, support-aware monitoring, a
human owner, and a complaint or exception process. Incrementality and ROI
require a separate randomized campaign experiment and complete cost and value
definitions.

See [Limitations, ethical considerations, and future evidence
contract](limitations-and-ethics.md) for the full risk and mitigation analysis.

## 10. Packaged deployment candidate

Phase 4 fitted the frozen specification on permitted train and validation rows
and packaged preprocessing with the classifier as a single joblib artifact.

| Property | Recorded value |
| --- | --- |
| Training MLflow run | `36408006d5684d9c88f0db4fd748dfd6` |
| Unified-artifact MLflow run | `bfb130e4d930436ebeacd0404874e409` |
| Artifact format | `phase4-unified-artifact-v1` |
| Artifact SHA-256 | `4e82e81d67d856ca8fc14506c7fc8723caa96a4eb39e0ea2ef341b7f8478c704` |
| Pipeline steps | `preprocessor`, `classifier` |
| Reload parity probe | 512 train rows; maximum absolute difference 0.0 |
| Python | 3.11.18 |
| scikit-learn | 1.9.1 |
| LightGBM | 4.7.0 |
| pandas / NumPy | 2.3.3 / 2.4.6 |
| joblib | 1.6.0 |

This joblib artifact is pickle-based. It must be loaded only from a trusted,
hash-verified source in a compatible dependency environment. The receipt does
not establish safe loading of an untrusted artifact or cross-version
compatibility.

## 11. Engineering and operational evidence

| Evidence | Recorded outcome | Claim boundary |
| --- | --- | --- |
| Label-free batch scoring | 59,752 inputs and outputs; 598 selected; deterministic batch `9eadc9f80c5ab0058fdf4022` | Demonstration batch, not continuous operation |
| Versioned BigQuery output | 59,752 rows published to `predictions_v1`; idempotent retry validated | Sandbox demonstration, not enterprise deployment |
| Pre-label monitoring | 50 passed, 0 warnings, 0 failures | No labels; delayed performance is `pending_labels` |
| Feature tests | Point-in-time windows, availability gap, aggregations, categories, missingness, contract | Logic correctness, not predictive performance |
| Synthetic integration test | Train through persisted scoring output | Interface compatibility, not production load |
| GitHub Actions CI | Shared Python 3.11 quality gate | Software regression control, not deployment |
| Clean wheel reproduction | Non-editable wheel; 218 repository tests and one integration test | Software path without external services or test access |

The architecture and evidence planes are described in
[System architecture](architecture.md).

## 12. Monitoring and change management

Current monitoring covers schema, row count, identity uniqueness, missingness,
categorical and numeric drift, score-distribution drift, selection count, and
batch/model/artifact lineage. The recorded report contains no labels and states
`evaluation_performed=false`, `evaluation_claim=false`, and
`status=pending_labels`.

Future post-label monitoring would require a matured 14-day outcome window,
observed ingestion delay, join completeness checks, adequate positive support,
and approved thresholds. The existing policy is
`report_only_until_thresholds_are_approved`.

Any model change requires a new versioned contract, new future-period
evaluation, artifact and source lineage, review, and a separate promotion
decision. The consumed final test cannot be reused as a promotion set.

## 13. Known limitations

- approximately one year of historical data;
- rare positives and variable weekly support;
- mixed weekly outcomes despite favorable fold aggregates;
- seed sensitivity in worst-week Lift;
- several bootstrap intervals that include zero;
- unsupported mobile, tablet, and unknown-device performance claims;
- browser-level identity and selective tracking coverage;
- raw, uncalibrated probabilities;
- no protected-class fairness evaluation;
- no live labels, campaign incrementality, ROI, continuous scheduling, alert
  routing, rollback, automatic retraining, or on-call process;
- a pickle-based artifact requiring trusted provenance and compatible versions.

## 14. Lineage and versioning

| Identity | Purpose |
| --- | --- |
| Git commit | Exact source and documentation state |
| Phase 3 source run | Selected fitted model and validation evidence |
| Selection-decision run | Frozen model-decision record |
| Locked-test run | One-time final confirmation |
| Phase 4 training run | Train-plus-validation deployment-candidate fit |
| Artifact hash | Exact serialized pipeline identity |
| Batch ID | Exact logical scoring batch |
| Monitoring run | Exact pre-label monitoring execution |
| Model-card manifest | Machine-readable claims, boundaries, and evidence hashes |

This card describes the model and evidence available at the Issue #39 source
commit recorded in
[`model_card_manifest.json`](../../reports/phase5/model_card_manifest.json).
Later model, data, contract, dependency, or intended-use changes require a new
model-card version.

## 15. Authoritative references and project impact

- [Model Cards for Model Reporting](https://research.google/pubs/model-cards-for-model-reporting/)
  motivates the card's model details, intended use, evaluation conditions,
  subgroup evidence, ethical considerations, caveats, and recommendations.
- [NIST AI RMF Map](https://airc.nist.gov/airmf-resources/playbook/map/)
  motivates documenting purpose, users, assumptions, proxies, data lineage,
  foreseeable impacts, and misuse.
- [NIST AI RMF Measure](https://airc.nist.gov/airmf-resources/playbook/measure/)
  motivates stating generalization limits, unavailable fairness evidence,
  privacy risks, monitoring gaps, and post-alert responsibilities.
- [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)
  motivates the trusted-source, hash-verification, and compatible-environment
  requirements for the joblib artifact.
- [LightGBM parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html)
  defines the scope and limitations of deterministic CPU training and the
  `force_col_wise` setting.

This card is technical documentation for a portfolio project. It is not legal
advice, a completed organizational impact assessment, or authorization to
deploy the model in a new context.
