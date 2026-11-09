# Limitations, Ethical Considerations, and Future Evidence Contract

| Field | Value |
| --- | --- |
| Issue | #40 |
| Scope | Frozen portfolio evidence and responsible-use boundaries |
| System | Weekly purchase-propensity ranking for capacity-limited marketing |
| Status | Documents implemented safeguards, known limitations, and explicitly unimplemented future controls |

## Executive boundary

This project estimates which eligible browser-level visitors are more likely to
purchase in the next 14 days. It does **not** estimate who will purchase because
of a marketing intervention. The model is a propensity model, not an uplift or
causal model.

The repository demonstrates a configuration-driven, production-style batch
pipeline. It does not demonstrate a continuously operated company production
system. The current monitoring evidence is pre-label only; delayed predictive
performance is `pending_labels`.

These boundaries are part of the result, not disclaimers to hide at the end.

## 1. Decision context and affected parties

The intended decision is narrow: rank eligible visitors within each weekly
cutoff and select the highest-scoring 1% when marketing capacity is limited.
The output should support human-reviewed campaign planning, not determine
access to employment, credit, housing, health care, education, insurance, or a
similarly consequential service.

Potentially affected parties include:

- visitors whose browser activity is summarized into features;
- visitors selected or not selected for outreach;
- marketing operators interpreting scores and monitoring reports;
- data and ML practitioners responsible for data handling, evaluation, and
  model changes.

The score is a ranking signal. It is not a statement about a person's intent,
worth, identity, or response to treatment.

## 2. Evidence-status matrix

| Capability or claim | Status now | Evidence or requirement | Permitted statement |
| --- | --- | --- | --- |
| Offline validation and one-time final test | Completed, frozen | Committed Phase 3 and Phase 5 results evidence | Report the frozen estimates with their dataset and time boundaries |
| Temporal, seed, bootstrap, and slice audits | Completed | Phase 3A closeout and committed reports | Report favorable, null, unfavorable, and low-support findings together |
| Label-free batch scoring and lineage | Implemented and demonstrated | Phase 4 receipts, hashes, Git, and MLflow run identities | Describe a production-style batch pipeline |
| Pre-label integrity and drift monitoring | Implemented for one recorded demonstration batch | 50 checks passed; zero warnings and failures | Describe schema, data, drift, output, selection, and lineage checks |
| Live AP, Lift@1%, weekly-min Lift, log loss, or Brier score | Not available | Requires matured outcomes joined to scored batches | State `pending_labels`; do not report offline metrics as live metrics |
| Reliable recurring label arrival | Not implemented | Requires observed arrival timing, completeness checks, and an operational owner | Document a future label-maturity contract only |
| Incremental campaign effect | Not measured | Requires randomized treatment assignment and an estimand defined before analysis | Do not interpret propensity or campaign conversion as causal lift |
| Campaign ROI | Not measured | Requires randomized incremental outcomes plus complete cost and value data | Do not claim ROI |
| Automated alert routing, rollback, retraining, or promotion | Not implemented | Requires approved thresholds, orchestration, ownership, and response procedures | Describe these only as future controls |
| Demographic fairness | Not evaluated | Protected-class attributes and an approved fairness protocol are unavailable | Do not substitute device, activity, or purchase-history slices for demographic fairness |

## 3. Statistical and evaluation limitations

### Rare positive outcome

Purchases are rare in the modeling data. Average precision and operational
Lift@1% are therefore more informative for the ranking decision than accuracy.
Even so, rare positives make weekly and subgroup estimates noisy. A strong
pooled number can conceal a weak week or an unsupported group.

### Finite historical coverage

The public data covers approximately one year. It cannot establish long-term
stability across later years, major market changes, new tracking policies, or
new campaign strategies. The rolling-origin folds reuse expanding history and
are not independent future deployments.

### Preserved uncertainty and unfavorable findings

The Phase 3A evidence does not support a blanket statement that frozen R4 is
better under every metric and condition:

- R4 had higher weekly Lift@1% than Logistic in 13 of 16 rolling weeks, tied in
  one, and was lower in two.
- Across five seeds, pooled metrics were stable, but only seed 42 exceeded
  Logistic on weekly-min Lift@1%.
- The paired visitor-cluster bootstrap interval for the AP difference was
  `[-0.000801, +0.037400]`, which includes zero.
- The Brier difference interval was `[-0.0000381, +0.0000009]`, which includes
  zero.
- The weekly-min Lift difference interval was `[-3.702, +9.429]`, showing
  substantial downside uncertainty.

The evidence is strongest for campaign ranking Lift@1% and log-loss
improvement. It is weaker for definitive AP superiority, worst-week stability,
and some device slices.

### Low-support and unsupported slices

The predefined validation slices retained weak and empty groups:

| Device slice | Positive labels | Interpretation |
| --- | ---: | --- |
| Mobile | 13 | Insufficient positive support; model directions differed for some metrics, so no winner is declared |
| Tablet | 0 | Ranking and recall metrics are undefined |
| Unknown/other | 0 rows | Empty predefined slice remains visible |

Supported purchase-history, desktop, and activity slices are descriptive
comparisons. Separate confidence intervals were not estimated for every slice,
so they are not formal slice-level significance tests.

### Locked-test boundary

The final test was consumed once after model selection. Phase 5 quotes only the
already committed result. It does not reload, rescore, slice, recalibrate, or
use that test to choose a threshold or modify the model. The test is not a
reusable production acceptance dataset.

### Raw probabilities

The frozen representation uses raw, uncalibrated probabilities. The score is
used primarily for within-cutoff ranking. It should not be presented as a
guaranteed individual purchase probability, and the operational 1% capacity
rule is not a universal decision threshold.

## 4. Data, identity, and privacy limitations

### Browser identity is not person identity

`fullVisitorId` is represented in the pipeline as an anonymous browser-level
`visitor_id`. One person can use multiple browsers or devices, and a browser
identifier can be reset, shared, or absent. The model therefore ranks observed
browser histories, not verified people or households.

### Pseudonymous behavioral data still carries privacy risk

Removing direct names does not make behavioral histories risk-free. Session,
device, geography, acquisition, activity, and prior-purchase features can still
create privacy concerns through collection, retention, linking, inference, or
misuse. The appropriate claim is that the repository uses a browser-level
identifier and does not publish raw personal data—not that the data is
inherently anonymous or harmless.

For a real deployment, privacy controls would need to be set by the data owner
and applicable policy or law, including purpose limitation, access control,
retention and deletion rules, data minimization, and review of any additional
linkage. This portfolio repository does not prove those organizational controls.

### Behavioral coverage is selective

Only visitors with observable eligible history can be scored. Visitors with
blocked tracking, deleted identifiers, cross-device journeys, or little recent
activity may be missing or represented incompletely. Repeatedly prioritizing
well-observed visitors could reinforce a feedback loop in which already-visible
users receive more outreach and generate still more data.

## 5. Fairness and allocation risks

The project has no protected-class attributes and therefore cannot claim a
demographic fairness audit. Device, activity, country, and prior-purchase
slices may reveal operational heterogeneity, but they are not valid proxies for
race, ethnicity, sex, gender, disability, age, income, or other protected or
sensitive characteristics.

Capacity-limited targeting creates allocation errors:

- a false positive can receive unwanted or irrelevant outreach;
- a false negative can miss a potentially useful offer;
- low-history visitors can be systematically deprioritized;
- geographic, device, or acquisition features can correlate with social or
  economic conditions even when protected attributes are absent;
- repeated targeting can concentrate benefits, attention, or marketing burden
  on the same observable groups.

Reasonable safeguards for an actual campaign would include frequency caps,
opt-out and suppression handling, channel appropriateness, review of sensitive
proxies, support-aware slice reporting, and a human owner for exceptions and
complaints. These safeguards are deployment requirements, not implemented
claims of this repository.

## 6. Causal and business limitations

High purchase propensity does not imply high persuadability. A visitor can rank
high because they would purchase without marketing. Conversely, a lower-score
visitor might respond strongly to an intervention. The model therefore cannot
answer:

- whether outreach caused an additional purchase;
- whether the selected 1% has the largest treatment effect;
- whether a campaign is profitable;
- which message or channel causes the best outcome.

Observed conversion among targeted visitors is also not sufficient, because
selection deliberately chooses people who already appear likely to purchase.
A randomized controlled campaign experiment is required to estimate
incremental effect. ROI additionally requires complete treatment cost,
discount, contact, revenue or margin, and attribution definitions.

## 7. Current monitoring: what it can and cannot see

The recorded monitoring run evaluated one 59,752-row demonstration batch and
passed 50 checks with zero warnings or failures. It covers:

- batch row count and contract checks;
- feature missingness;
- categorical and numeric feature drift;
- prediction-distribution drift;
- selected-row count at the 1% capacity;
- batch, model, artifact, cutoff, and feature-contract lineage.

The report includes no labels and explicitly records:

```text
evaluation_performed=false
status=pending_labels
evaluation_claim=false
```

Consequently, feature or score drift is an investigation signal, not proof of
predictive-performance degradation. Passing pre-label checks is not evidence
that live AP, Lift, log loss, Brier score, campaign incrementality, or ROI is
healthy.

The current monitor also does not provide continuous scheduling, alert routing,
an on-call process, automatic rollback, automatic retraining, or automatic
model promotion.

## 8. Future evidence contract

The following is a design for future data, not an implemented production
workflow.

### 8.1 Label maturity and join

For each immutable scored batch, retain `visitor_id`, `cutoff_date`, `batch_id`,
model identity, artifact hash, score, and rank. Outcomes must not be evaluated
until the full label window `[cutoff, cutoff + 14 days)` has ended and the data
owner's observed ingestion delay has passed.

Before calculating performance, a future label job should report:

- expected and observed eligible-row counts;
- unmatched predictions and unmatched outcomes;
- duplicate visitor-cutoff keys;
- label completeness and latest available event time;
- positive count, prevalence, and represented cutoffs;
- batch, model, artifact, feature-contract, and label-source lineage.

The ingestion buffer must be estimated from real arrival data and approved; it
must not be invented from this historical dataset.

### 8.2 Delayed predictive performance

The existing configuration predeclares average precision, Lift@1%, log loss,
and Brier score, with at least 100 positive outcomes before delayed reporting.
That threshold is a reporting gate, not proof that every estimate is precise.
Reports should also retain per-cutoff Lift and supported slices, with row count,
positive count, prevalence, support status, and reasons for undefined metrics.

Until owners approve thresholds using multiple genuine batches, the policy
remains `report_only_until_thresholds_are_approved`. No metric should silently
trigger retraining or promotion. Threshold approval must define the baseline,
comparison window, severity, minimum support, owner, response, and rollback or
pause criteria.

### 8.3 Campaign incrementality and ROI

Predictive monitoring and campaign experimentation answer different questions.
A future campaign evaluation should predefine:

- eligible population and unit of randomization;
- treatment, control, exclusions, and interference assumptions;
- primary incremental outcome and analysis window;
- sample size and stopping rule;
- intent-to-treat analysis and missing-outcome handling;
- guardrail metrics such as unsubscribe or complaint rate;
- cost and value components required for ROI.

Randomization must occur within the operationally eligible population. The
propensity score may be used for stratification or capacity planning, but it
must not replace a concurrent control group.

### 8.4 Operational response

If this workflow were operated repeatedly, each alert would need an owner and
a documented response: inspect data freshness and schema, verify lineage,
compare cutoff-level and slice-level behavior, pause outreach when warranted,
and record the decision. Retraining would require new mature labels and new
future-period evaluation. The consumed final test must never be reused for
promotion.

## 9. Claim ledger

### Supported by committed evidence

- leakage-aware, time-based offline evaluation;
- a frozen LightGBM propensity model selected on validation;
- one consumed locked final test;
- robustness audits with uncertainty and unsupported slices retained;
- a configuration-driven, production-style batch pipeline;
- deterministic scoring, versioned output, lineage, tests, CI, pre-label
  monitoring, and clean-wheel reproduction.

### Future-data-only

- live predictive-performance monitoring after label maturity;
- measured recurring label-arrival reliability;
- campaign incrementality and ROI;
- approved alert thresholds and operational response;
- automatic retraining, promotion, or rollback;
- demographic fairness evaluation under an approved protocol.

### Prohibited descriptions

- uplift model, causal targeting, or incremental-purchase prediction;
- fully production deployed or real-time serving;
- mature post-label monitoring;
- automatic retraining, promotion, rollback, or enterprise orchestration;
- proven campaign ROI;
- demographic fairness established;
- a new conclusion from the consumed locked test.

## 10. Interview-safe description

> I built a production-style weekly propensity-scoring pipeline and was careful
> to separate what the evidence supports from what a real deployment would
> still require. The repository demonstrates point-in-time features, frozen
> evaluation, artifact and batch lineage, deterministic top-1% ranking,
> pre-label monitoring, tests, CI, and clean-environment reproduction. It does
> not claim live performance or causal marketing impact. With future labels, I
> would first validate label maturity and joins, then report AP, Lift, log loss,
> Brier score, cutoff downside, and supported slices. Incrementality and ROI
> would require a separate randomized campaign experiment.

## 11. Evidence links

- [Phase 3A closeout](../phases/phase-3a-closeout.md)
- [Phase 4 closeout](../phases/phase-4-closeout.md)
- [Results and uncertainty](results-and-uncertainty.md)
- [System architecture](architecture.md)
- [Monitoring configuration](../../configs/phase4_monitoring.yaml)
- [Monitoring report](../../reports/phase4/monitoring_report.json)
- [Validation-slice summary](../../reports/phase3a/validation_slice_summary.json)
- [Bootstrap summary](../../reports/phase3a/paired_cluster_bootstrap_summary.json)
- [Issue #40 evidence manifest](../../reports/phase5/limitations_manifest.json)

## 12. Authoritative references and design impact

- [NIST AI Risk Management Framework 1.0](https://doi.org/10.6028/NIST.AI.100-1)
  motivates documenting intended context, generalization limits, privacy,
  fairness, measurement gaps, and risk ownership rather than treating one test
  score as complete assurance.
- [NIST AI RMF Core](https://airc.nist.gov/airmf-resources/airmf/5-sec-core/)
  motivates the explicit current-versus-future control ledger and tracking
  risks even when a metric is not yet available.
- [NIST Privacy Framework](https://www.nist.gov/privacy-framework/privacy-framework)
  motivates treating behavioral-data collection, linkage, retention, use, and
  disposal as privacy-risk questions even without direct names.
- [Model Cards for Model Reporting](https://research.google/pubs/model-cards-for-model-reporting/)
  motivates intended-use, evaluation-condition, subgroup-support, limitation,
  and ethical-consideration sections that feed the next model-card issue.
- [Google Cloud guidance for high-quality predictive ML](https://cloud.google.com/architecture/guidelines-for-developing-high-quality-ml-solutions)
  distinguishes drift monitoring from performance evaluation and recommends
  joining predictions to ground truth when labels become available.
- [Google Cloud MLOps continuous delivery and automation](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
  motivates labeling scheduling, continuous training, deployment, and rollback
  as absent rather than implied by CI.
- [Online Experimentation at Microsoft](https://www.microsoft.com/en-us/research/publication/online-experimentation-at-microsoft/)
  motivates a randomized control group for causal campaign impact instead of
  interpreting selected-group conversion as incrementality.

This document is descriptive and technical. It is not legal advice, an impact
assessment for a real organization, or proof that an undeployed portfolio
system satisfies a jurisdiction-specific requirement.
