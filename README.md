# Purchase Propensity ML

[![CI](https://github.com/betteryum/purchase-propensity-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/betteryum/purchase-propensity-ml/actions/workflows/ci.yml)

An evidence-backed, leakage-safe weekly purchase-propensity project built from
the public Google Analytics 360 ecommerce sample. It combines controlled
temporal evaluation with a tested, production-style batch scoring pipeline.

At the predeclared 1% weekly capacity, the frozen LightGBM model selected 2,592
visitor-cutoff rows and captured 161 of 551 purchasers on the one-time locked
test: 6.21% precision, 29.22% recall, and **29.20× Lift@1%**.

**Claim boundary:** this is a propensity model, not an uplift or causal model.
It ranks who is more likely to purchase; it does not estimate who will buy
because of marketing. The repository demonstrates a production-style batch
pipeline, not a continuously operated company production system.

## Project at a glance

| Item | Evidence-backed answer |
| --- | --- |
| Business task | Rank eligible visitors each week for capacity-limited outreach |
| Prediction target | Purchase during the next 14 days |
| Observation | Mixed 7-day and 30-day history with a one-day availability gap |
| Modeling unit | One anonymous browser-level visitor at one weekly cutoff |
| Selection metric | Validation average precision (AP) |
| Operational metric | Within-cutoff Lift@1% |
| Frozen model | Regularized LightGBM, seed 42, 168 trees, raw probabilities |
| Final confirmation | One-time locked temporal test, now consumed |
| Engineering scope | Configuration-driven training, unified artifact, batch scoring, versioned output, CI, pre-label monitoring, and clean-wheel reproduction |

The modeling table contains 2,841,748 visitor-cutoff rows and 4,938 positives.
All splits are chronological, and purge gaps prevent 14-day label windows from
crossing split boundaries. Raw data, cloud credentials, and runtime artifacts
are not committed.

## Business and prediction contract

The public BigQuery ML tutorial predicts whether a completed session contains a
transaction. That is useful as a learning baseline, but it cannot answer a
forward-looking marketing question because it observes the session in which the
outcome may already occur.

This project instead reconstructs features at weekly cutoffs using only earlier
sessions:

| Contract element | Definition |
| --- | --- |
| Eligibility | Visitor has observable history before the cutoff |
| Observation windows | Previous 7 and 30 days |
| Availability gap | Calendar day immediately before cutoff excluded |
| Label window | Purchase in `[cutoff, cutoff + 14 days)` |
| Cadence | Weekly |
| Ranking | Deterministic within each cutoff |
| Capacity rule | Highest-ranked 1% within each cutoff |
| Identifier | `fullVisitorId`, interpreted as a browser ID rather than a person |

See the [prediction contract](docs/prediction_contract.md),
[leakage audit](docs/leakage_audit.md), and
[modeling data dictionary](docs/modeling_data_dictionary.md) for exact
definitions.

## Project evolution

Each phase removes a different source of modeling or delivery risk:

| Phase | Question answered | Evidence delivered |
| --- | --- | --- |
| Phase 1 — Problem definition | Does the official session-level baseline match the intended marketing decision? | Reproduced the tutorial baseline, audited prediction timing, identified the target mismatch, and defined a forward-looking visitor-cutoff contract |
| Phase 2 — Leakage-safe dataset | Can every feature be reconstructed from information available at scoring time? | Built the 2,841,748-row point-in-time modeling table, enforced observation and label windows, and created chronological train, validation, purge, and test boundaries |
| Phase 3 — Controlled modeling | Which eligible model wins without consulting the final test? | Compared baselines and model families under one contract, froze R4 on validation, and consumed the locked test once |
| Phase 3A — Robustness audit | Does the frozen decision survive temporal, seed, sampling, and slice checks? | Retained favorable, null, unfavorable, low-support, and unsupported findings without replacing the model |
| Phase 4 — Batch engineering | Can the frozen workflow be trained, packaged, scored, tested, monitored, and reproduced? | Delivered the configuration-driven production-style batch pipeline and documented its operational boundaries |

This sequence matters: better model scores would not repair a misaligned target
or a leaked dataset, and packaging cannot make unsupported evaluation claims
valid.

## Results

Model selection used validation data only. The frozen winner was then evaluated
once on five later weekly cutoffs. Rejected candidates were not scored on the
locked test.

| Metric | Validation | Locked test | Test change |
| --- | ---: | ---: | ---: |
| Average precision ↑ | 0.063404 | 0.053201 | −16.09% |
| ROC AUC ↑ | 0.946933 | 0.950665 | +0.39% |
| Log loss ↓ | 0.010212 | 0.010915 | +6.88% (worse) |
| Brier score ↓ | 0.001895 | 0.002063 | +8.85% (worse) |
| Lift@1% ↑ | 29.998 | 29.198 | −2.67% |
| Weekly-min Lift@1% ↑ | 24.724 | 20.146 | −18.52% |

![Validation comparison of Dummy, Logistic, Default LightGBM, and frozen R4 on average precision and within-cutoff Lift at one percent](docs/assets/results/validation-model-comparison.svg)

R4 improved validation AP by 32.38% and Lift@1% by 18.63% relative
to Logistic Regression. The locked test retained strong ranking concentration,
but AP, probability losses, and worst-week Lift did not reproduce their
validation values. Those declines are part of the result, not exceptions to
hide.

The overall locked-test purchase rate was 0.213%; the selected 1% purchased at
6.21%. The 29.20× lift therefore describes concentration relative to random
selection within the same cutoffs. It does not measure incremental purchases
or campaign ROI.

Full tables, campaign-capacity sensitivity, and figure text equivalents are in
[Results and uncertainty](docs/portfolio/results-and-uncertainty.md).

## Robustness and uncertainty

Phase 3A audited the already-selected model without reopening model selection or
accessing the locked test.

| Audit | Evidence | Limitation retained |
| --- | --- | --- |
| Rolling-origin backtest | R4 beat Logistic on all five reported fold-level metrics in four earlier folds | Weekly Lift was higher in 13 of 16 weeks, equal in 1, and lower in 2 |
| Five-seed stability | AP CV 1.56%; Lift@1% CV 1.41% | Weekly-min Lift CV was 7.13%; only frozen seed 42 beat Logistic on weekly-min Lift |
| Paired visitor bootstrap | 2,000 visitor-cluster resamples; Lift difference 95% interval `[+0.958, +8.577]` | AP, Brier, and weekly-min Lift difference intervals included zero |
| Predefined validation slices | Six slices had at least 30 positives and favored R4 descriptively | Mobile had 13 positives, tablet had 0, and unknown/other was empty |

The evidence is strongest for ranking concentration and log-loss improvement. It
does not establish that R4 is superior on every metric, every week, or every
device group. See the [Phase 3A closeout](docs/phases/phase-3a-closeout.md) for
the full protocol and all unfavorable, null, and unsupported findings.

## System architecture

![Production-style batch architecture from versioned configuration and unified model artifact through weekly scoring, versioned BigQuery output, pre-label monitoring, and future-only labeled evaluation](docs/assets/architecture/batch-system-architecture.svg)

The implemented path separates model-development governance from label-free
weekly scoring:

1. versioned configuration fixes the feature contract, training splits, model
   parameters, and tracking metadata;
2. preprocessing and the LightGBM classifier are packaged as one hash-verified
   artifact;
3. a batch command validates label-free inputs, predicts raw probabilities,
   ranks visitors deterministically within each cutoff, and selects the top 1%;
4. versioned output carries model, artifact, batch, cutoff, and scoring lineage;
5. a bounded BigQuery demonstration validates schema and idempotent publication;
6. pre-label monitoring checks schema, data quality, drift, selection counts,
   and lineage before outcomes mature.

| Capability | Demonstrated evidence | Boundary |
| --- | --- | --- |
| Unified artifact | Reloaded predictions match the original pipeline | Trusted, hash-verified source and compatible environment required |
| Batch scoring | 59,752 input rows produced 59,752 outputs and 598 Top-1% selections | Demonstration batch, not continuous scheduling |
| BigQuery output | Versioned schema, scoring-time partition, clustering, and idempotent retry | Bounded Sandbox demonstration, not a live campaign integration |
| Monitoring | 50 pre-label checks passed with no warnings or failures | No mature labels; delayed performance remains `pending_labels` |
| Software assurance | Unit tests, synthetic train-to-score integration, read-only CI, and clean non-editable wheel reproduction | No real-time serving, automatic retraining, promotion, or rollback |

Read [Architecture and evidence flow](docs/portfolio/architecture.md) for the
evaluation-governance and engineering-assurance diagrams, code-to-evidence map,
and incident lessons.

## Reproduce the software checks

The repository supports Python 3.11. The following path installs the project as
a non-editable local build and runs the same lint, format, and test gate used by
GitHub Actions:

```bash
git clone https://github.com/betteryum/purchase-propensity-ml.git
cd purchase-propensity-ml

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install ".[dev,tree-lightgbm]"

bash scripts/quality_gate.sh
```

The quality gate runs:

```text
ruff check .
ruff format --check .
pytest
```

The accepted clean-environment evidence built a real wheel, installed it in an
isolated Python 3.11 environment, ran 218 repository tests plus the synthetic
integration test, and recorded 108 resolved packages and the wheel hash. The
current repository test count is higher because later portfolio safeguards were
added.

This command path verifies software contracts without cloud credentials,
external services, production snapshots, or locked-test authorization. Full
historical data reconstruction requires access to the public Google Analytics
sample in BigQuery and the documented cloud setup; it is intentionally not part
of CI. See the [Phase 4 closeout](docs/phases/phase-4-closeout.md) and
[BigQuery setup](docs/bigquery_setup.md).

## Repository map

| Path | Purpose |
| --- | --- |
| `configs/` | Versioned model, scoring, publishing, monitoring, and reproduction contracts |
| `sql/` | BigQuery staging, point-in-time features, labels, validation, and prediction-table schema |
| `src/purchase_propensity/` | Reusable feature, modeling, scoring, monitoring, and reproduction code |
| `tests/` | Metric, protocol, feature, artifact, integration, CI, and documentation safeguards |
| `reports/` | Committed metrics, receipts, manifests, and audit evidence |
| `docs/` | Prediction contracts, decisions, phase closeouts, incidents, and portfolio documentation |
| `.github/workflows/` | Read-only Python 3.11 continuous integration |

## Evidence and documentation

| Reader question | Primary document |
| --- | --- |
| What did the model achieve, and how uncertain is it? | [Results and uncertainty](docs/portfolio/results-and-uncertainty.md) |
| How do training, scoring, output, monitoring, and evidence connect? | [Architecture and evidence flow](docs/portfolio/architecture.md) |
| What is the model intended for, and when should it not be used? | [Model card](docs/portfolio/model-card.md) |
| What are the causal, privacy, fairness, data, and operational limits? | [Limitations and ethical considerations](docs/portfolio/limitations-and-ethics.md) |
| How were temporal, seed, sampling, and slice robustness audited? | [Phase 3A closeout](docs/phases/phase-3a-closeout.md) |
| What production-style engineering was actually demonstrated? | [Phase 4 closeout](docs/phases/phase-4-closeout.md) |
| How should I answer detailed technical interview questions? | [Technical interview question bank](docs/portfolio/technical-interview-question-bank.md) |
| Where does every Phase 5 claim come from? | [Phase 5 evidence map](docs/phases/phase-5-evidence-map.md) |
| What is the complete project sequence? | [Roadmap](ROADMAP.md) |

## Limitations and responsible use

- The data cover approximately one year and use a legacy Universal Analytics
  export.
- Browser-level identity is not verified person or household identity, and
  cross-device journeys are incomplete.
- Positive outcomes are rare; several predefined device slices lack sufficient
  support.
- Raw probabilities are used for ranking and are not guaranteed individual
  purchase probabilities.
- There are no protected-class attributes, so this project cannot claim a
  demographic fairness audit.
- Pre-label drift checks cannot establish live AP, Lift, log loss, Brier score,
  incrementality, or ROI.
- A real campaign would require consent and suppression rules, frequency caps,
  cost and value definitions, mature label joins, approved alert thresholds,
  operational ownership, and a randomized control group for causal impact.

The consumed locked test may be quoted from committed evidence but cannot be
reloaded, rescored, sliced, recalibrated, or reused for promotion. Detailed
safeguards are documented in
[Limitations and ethical considerations](docs/portfolio/limitations-and-ethics.md).

## Project status

Phases 1–5 are complete. This repository is the audited version 1.0 portfolio
release. Portfolio work presents frozen evidence; it does not retrain the model,
reopen the consumed test, or create new performance conclusions.

See the [roadmap](ROADMAP.md), [license](LICENSE), and current
[GitHub Actions workflow](.github/workflows/ci.yml).
