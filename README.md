# Purchase Propensity ML

A leakage-safe, time-aware purchase-propensity system built from the public
Google Analytics 360 ecommerce sample using BigQuery, Python, LightGBM, and
MLflow.

The model predicts whether an eligible visitor will purchase during the next
14 days using only behavior available before a weekly prediction cutoff. The
resulting scores rank visitors for capacity-constrained marketing outreach.

## Project Status

| Phase | Status | Outcome |
|---|---|---|
| Phase 1 — Problem Definition and Official Baseline | Complete | Reproduced and audited the official session-level baseline |
| Phase 2 — Leakage-Safe Training Dataset | Complete | Built a point-in-time visitor-cutoff modeling table |
| Phase 3 — Python Modeling and Controlled Experiments | Complete | Selected and evaluated the final LightGBM model |
| Phase 3A — Robustness and Uncertainty Audit | Complete | Audited temporal, seed, sampling, and slice stability |
| Phase 4 — Production-Style Batch Pipeline | Complete | Packaged the frozen model into a tested, monitored batch workflow |
| Phase 5 — Portfolio Release | Planned | Finalize architecture, model card, reproduction guide, and interview materials |

See [ROADMAP.md](ROADMAP.md) for the complete project plan.

## Business Problem

Every week, score eligible visitors by their probability of purchasing during
the following 14 days.

A marketing team can use these scores to select the highest-ranked visitors when
campaign capacity is limited.

This is a **propensity model**, not an uplift or causal model. It estimates who
is likely to purchase, not who will purchase because they receive a marketing
message.

## Prediction Contract

- **Prediction unit:** one eligible visitor at one weekly cutoff
- **Observation features:** mixed 7-day and 30-day historical behavior
- **Availability gap:** the calendar day immediately before the cutoff is excluded
- **Label:** at least one purchase during `[cutoff, cutoff + 14 days)`
- **Scoring cadence:** weekly
- **Identifier:** anonymous browser-level `fullVisitorId`, not a verified person
- **Primary business metric:** within-cutoff Lift@1%
- **Primary model-selection metric:** validation average precision

Detailed definitions:

- [Prediction contract](docs/prediction_contract.md)
- [Leakage audit](docs/leakage_audit.md)
- [Modeling data dictionary](docs/modeling_data_dictionary.md)

## Why the Official Baseline Was Not Enough

The official BigQuery ML tutorial predicts whether a completed session contains
a transaction using fields from that same session.

That tutorial does not answer this project's marketing question. A
future-purchase model must score visitors before the future purchase window
begins.

This project therefore changes the modeling unit from a completed session to a
visitor-cutoff occasion and reconstructs every feature using only historical
sessions available before that cutoff.

## Dataset

The modeling dataset contains 2,841,748 visitor-cutoff rows and 4,938 positive
labels.

| Split | Rows | Positives | Positive rate |
|---|---:|---:|---:|
| Train | 2,216,532 | 3,635 | 0.1640% |
| Validation | 205,112 | 403 | 0.1965% |
| Purged boundaries | 161,097 | 349 | 0.2166% |
| Locked temporal test | 259,007 | 551 | 0.2127% |

Cutoffs are split chronologically. Weekly cutoffs are purged between train,
validation, and test so that the 14-day label windows do not cross split
boundaries.

Raw data and credentials are not committed to this repository.

## Experimental Path

All candidate models used the same temporal data contract and shared evaluation
implementation.

| Model or study | Main result |
|---|---|
| Dummy prior | Established the random-ranking baseline |
| Logistic Regression | Established a strong interpretable baseline |
| Default LightGBM | Underperformed Logistic and was not promoted |
| Regularized LightGBM | R4 became the strongest eligible candidate |
| CatBoost | Improved over Logistic but did not exceed R4 |
| Learning-to-rank | Similar AP but weaker Lift@1% and weekly stability |
| FT-Transformer | Did not exceed R4 across three seeds |
| Tabular ResNet | Stopped under the predeclared screening protocol |
| Feature-group ablation | Identified informative feature groups |
| Observation-window study | Retained the mixed 7-day and 30-day representation |
| Probability calibration | Retained raw R4 probabilities |

The complete hypothesis-to-decision history is documented in the [experiment-selection ledger](docs/phases/phase-3-experiment-selection-ledger.md).

The final selection was made on validation only. Rejected candidates were not
scored on the final test.

## Selected Model

| Property | Value |
|---|---|
| Model | `lgbm_r4_stochastic_regularized` |
| Family | LightGBM |
| Random seed | 42 |
| Trees | 168 |
| Feature representation | Mixed 7-day and 30-day history |
| Probability representation | Raw |
| MLflow source run | `85a0150d05bf4961a892b1379bdc88b0` |

Validation comparison:

| Model | Average precision | Lift@1% | Weekly-min Lift@1% | Log loss |
|---|---:|---:|---:|---:|
| Dummy prior | 0.001965 | 1.000 | 1.000 | 0.014238 |
| Logistic Regression | 0.047894 | 25.287 | 23.649 | 0.010563 |
| Selected R4 LightGBM | 0.063404 | 29.998 | 24.724 | 0.010212 |

Relative to Logistic Regression, R4 improved validation average precision by
32.38% and Lift@1% by 18.63%.

## One-Time Locked Test Result

After model selection was frozen, the exact train-only R4 artifact was evaluated
once on the later temporal test period.

| Metric | Final test result |
|---|---:|
| Average precision | 0.053201 |
| ROC AUC | 0.950665 |
| Log loss | 0.010915 |
| Brier score | 0.002063 |
| Precision@1% | 6.211% |
| Recall@1% | 29.220% |
| Lift@1% | 29.198 |
| Weekly-min Lift@1% | 20.146 |

The final test is consumed. It may not be reused for model selection, tuning,
calibration, or new slice discovery.

Compared with validation, final-test AP declined by 16.09%, while Lift@1%
declined by 2.67%. Weekly-min Lift declined by 18.52%, demonstrating why pooled
metrics alone are insufficient.

## Campaign-Capacity Interpretation

The following capacity analysis was declared before final-test access and
generated during the single authorized test evaluation.

| Campaign capacity | Visitors selected | Purchasers captured | Precision | Recall | Lift |
|---:|---:|---:|---:|---:|---:|
| 0.1% | 262 | 33 | 12.60% | 5.99% | 59.20 |
| 0.5% | 1,297 | 108 | 8.33% | 19.60% | 39.14 |
| 1.0% | 2,592 | 161 | 6.21% | 29.22% | 29.20 |
| 2.0% | 5,183 | 240 | 4.63% | 43.56% | 21.77 |
| 5.0% | 12,953 | 355 | 2.74% | 64.43% | 12.88 |

The 1% operating point is a predeclared project scenario, not a measured budget
from a real marketing organization. Multiple capacities are reported so a
future stakeholder can choose an operating point based on campaign cost and
available outreach capacity.

## Robustness and Uncertainty

Phase 3A audited the selected R4 model without reopening model selection.

### Rolling-origin backtest

Across four earlier temporal origins, R4 exceeded Logistic on AP, Lift@1%,
weekly-min Lift, log loss, and Brier in all four folds.

At the individual-week level, R4 Lift@1% was higher in 13 of 16 weeks, equal in
one week, and lower in two weeks.

### Random-seed stability

Five predeclared R4 seeds produced:

| Stability metric | Result |
|---|---:|
| AP coefficient of variation | 1.56% |
| Lift@1% coefficient of variation | 1.41% |
| Weekly-min Lift coefficient of variation | 7.13% |

Pooled performance was stable, while worst-week performance was more sensitive
to the training seed. The original frozen seed 42 remained selected.

### Paired visitor-cluster bootstrap

Two thousand paired bootstrap samples resampled complete visitors instead of
treating repeated visitor-cutoff rows as independent.

| R4 minus Logistic difference | 95% percentile interval |
|---|---:|
| Lift@1% | `[+0.958, +8.577]` |
| Log loss | `[-0.000515, -0.000189]` |
| Average precision | `[-0.000801, +0.037400]` |

Lift@1% and log-loss improvements were comparatively stable. The AP point
estimate favored R4, but its interval included zero, so the project does not
claim definitive statistical superiority for AP.

### Predefined validation slices

R4 outperformed Logistic across all reported metrics in the six predefined
slices with sufficient positive support.

Mobile, tablet, and unknown-device slices did not contain enough positive
support for strong conclusions and are explicitly retained as limitations.

## Reproducibility and Governance

The project includes:

- version-controlled BigQuery SQL;
- point-in-time feature and label contracts;
- temporal train, validation, purge, and test boundaries;
- shared preprocessing and evaluation code;
- tie-aware within-cutoff Top-K metrics;
- MLflow parameters, metrics, tags, and artifacts;
- clean-Git requirements for final evidence;
- configuration files for controlled experiments;
- automated protocol validators;
- an atomic one-time final-test receipt;
- model and data artifact hashes.

Phase 4 converted the frozen workflow into a configuration-driven, testable,
and monitored batch-scoring pipeline. See
[the Phase 4 closeout](docs/phases/phase-4-closeout.md) for the evidence,
incidents, and remaining operational boundaries.

## Known Limitations

- The public dataset covers approximately one year and uses a legacy Universal
  Analytics export.
- `fullVisitorId` represents an anonymous browser, not necessarily one person.
- Cross-device behavior cannot be reliably joined.
- Historical export-arrival timestamps are unavailable; the one-day gap is a
  conservative engineering assumption based on the documented export schedule.
- Positive outcomes are rare, and several device slices have insufficient
  positive support.
- Weekly downside performance is less stable than pooled performance.
- The model estimates purchase propensity, not incremental campaign impact.
- Actual campaign cost, treatment response, and customer-contact constraints are
  unavailable in the public dataset.

## Technology

- BigQuery and SQL
- Python 3.11
- pandas and PyArrow
- scikit-learn
- LightGBM and CatBoost
- MLflow
- pytest
- Kaggle GPU for bounded deep-learning experiments
- Git and GitHub

## Repository Structure

| Directory | Purpose |
|---|---|
| `configs/` | Versioned experiment protocols |
| `data/` | Local-data interface documentation and manifests |
| `docs/` | Contracts, decisions, runbooks, and phase closeouts |
| `reports/` | Versioned metrics and robustness evidence |
| `sql/` | BigQuery staging, feature, label, and validation SQL |
| `src/` | Reusable Python package |
| `tests/` | Protocol, metric, model, and governance tests |

## Next Step

Phase 5 packages the completed system for independent review:

1. finalize the README and repository navigation;
2. publish architecture and results diagrams;
3. write the model card and reproduction guide;
4. prepare interview notes and evidence-based resume bullets;
5. run a portfolio-readiness audit and publish version 1.0.

Phase 5 is a communication and release phase. It does not reopen model selection,
access the consumed final test, or create new performance claims.
