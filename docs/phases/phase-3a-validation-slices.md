# Phase 3A — Predefined validation-slice audit

## Objective

Pooled metrics average over different visitor histories, devices and activity
levels. Issue #59 asks whether that average conceals weak or concentrated model
behavior. The audit is deliberately limited to three business-relevant
partitions declared before results are inspected.

This is not exploratory slice mining. Automated search over many groups can
surface chance differences and invite post-result storytelling. Predeclaring
the nine groups keeps the analysis confirmatory about process, while allowing
any substantive performance outcome.

## Why this design is grounded in established practice

The design follows several authoritative sources:

1. Mitchell et al.'s *Model Cards for Model Reporting* recommends documenting
   intended use, evaluation conditions, performance characteristics and known
   limitations, including performance across relevant groups. The paper was
   published at FAT* 2019 and is available from Google Research and ACM:
   <https://research.google/pubs/model-cards-for-model-reporting/> and
   <https://doi.org/10.1145/3287560.3287596>.
2. TensorFlow Model Analysis uses `SlicingSpec` and slicing metrics to evaluate
   performance over declared data segments. Fairness Indicators explicitly
   supports comparing subgroup performance to a baseline or another model:
   <https://www.tensorflow.org/tfx/model_analysis/setup> and
   <https://www.tensorflow.org/responsible_ai/fairness_indicators/guide>.
3. NIST's AI Risk Management Framework Playbook recommends establishing,
   documenting and reporting performance and error metrics across demographic
   groups and other segments relevant to the deployment context:
   <https://airc.nist.gov/airmf-resources/playbook/measure/>.
4. Metric definitions follow the scikit-learn model-evaluation documentation
   for average precision, ROC AUC, log loss and Brier score:
   <https://scikit-learn.org/stable/modules/model_evaluation.html>.
5. MLflow Tracking records parameters, metrics, code versions, tags and output
   artifacts as a reproducible run:
   <https://mlflow.org/docs/latest/tracking/>.
6. Uber's open-source CausalML documentation defines uplift modeling as
   estimating conditional treatment effects. This audit predicts purchase
   outcome without a treatment variable or randomized intervention, so it
   cannot claim incremental campaign effect:
   <https://github.com/uber/causalml>.

These sources motivate slice-level reporting and reproducible evidence. They do
not prescribe this project's business groups or the 30-positive interpretation
threshold; those are project-specific choices frozen before execution.

## Data and prediction lineage

The runner loads only:

- validation identifiers and target;
- `prior_purchase_sessions_30d`;
- `last_device_category`;
- `sessions_30d`;
- the Issue #58 frozen prediction artifact from MLflow run
  `709af8f5af1d44b299f064cfa3a88803`.

The prediction snapshot already reproduced the selected R4 seed-42 and approved
Logistic source runs. Reusing it has three advantages:

- no new model or preprocessing execution can influence the audit;
- both models remain paired on the same visitor-cutoff rows;
- the prediction identity is already frozen by SHA-256.

The runner verifies the source run is finished, current, clean-worktree and
`test_accessed=false`. It joins features to predictions one-to-one on
`visitor_id` and `cutoff_date`, verifies identical targets, and fails if any row
is lost or duplicated.

## Frozen partitions

### Purchase history

- `prior_purchase_sessions_30d == 0` → `no_prior_purchase_30d`
- `prior_purchase_sessions_30d > 0` → `prior_purchase_30d`

### Last device category

Normalize by trimming whitespace and lowercasing:

- `desktop` → `desktop`
- `mobile` → `mobile`
- `tablet` → `tablet`
- every other value, including null and blank → `unknown_other`

### Thirty-day activity

- `sessions_30d == 1` → `exactly_1_session`
- `sessions_30d in {2, 3}` → `2_to_3_sessions`
- `sessions_30d >= 4` → `4_plus_sessions`

The underlying eligibility rule requires at least one session in the historical
window. Therefore zero, negative, missing, non-finite or fractional session
counts indicate contract drift and stop the audit.

## Ranking definition

The pooled production-style metric ranks independently by weekly cutoff. The
slice audit preserves that time boundary and applies the one-percent capacity
inside each slice-cutoff subset:

```text
selected rows = max(1, ceil(slice-cutoff rows × 0.01))
```

Boundary score ties use the project's existing tie-aware expected-positive
calculation. The resulting micro Precision@1%, Recall@1% and Lift@1% aggregate
selected counts and expected true positives across represented cutoffs.

This definition answers: “If this segment received a one-percent weekly
capacity, how concentrated are future purchasers within its ranking?” It does
not answer which segments occupy the pooled global marketing list.

## Support and undefined metrics

The target is very rare. Slice results can therefore look extreme with few
positives. A frozen descriptive support rule prevents overclaiming:

- 30 or more positives: `sufficient_positive_support`;
- fewer than 30: `insufficient_positive_support`.

The latter remains visible but cannot support a strong comparison.

ROC AUC is null when a slice contains one target class. AP, recall and lift are
null when a slice has no positives. Every null has a machine-readable reason.
Log loss and Brier remain computable with explicit binary labels. A null metric
is never silently converted to zero.

A predefined group may have no rows in the frozen validation period. Such a
group remains in the 18-row scorecard with zero counts, low-support status and
`empty_slice` as the reason for every null performance metric. This preserves
the predeclared schema without pretending that unobserved data provide model
evidence.

## Outputs

Repository evidence under `reports/phase3a/`:

- `validation_slice_scorecard.csv` — 18 model-slice rows;
- `validation_slice_scorecard.json` — JSON representation of the scorecard;
- `validation_slice_differences.csv` — nine paired R4-minus-Logistic rows;
- `validation_slice_summary.json` — coverage, support and lineage checks;
- `validation_slice_plot.png` — AP and Lift@1% comparison;
- `validation_slice_registry.json` — MLflow and Git identity.

MLflow additionally stores the row-level assignment/prediction snapshot as
compressed Parquet. It is evidence for validation, not a new model-selection
asset and is not committed to Git.

## Interpretation framework

### Valid outcomes

All of the following may pass process acceptance:

- R4 wins in every sufficiently supported slice;
- R4 and Logistic split wins by segment;
- one or more slices have fewer than 30 positives;
- a metric is undefined in a low-support slice;
- pooled R4 performance is driven mainly by one segment;
- unknown/other device behavior is materially weaker;
- performance varies strongly by historical activity.

### Supported claims

After execution, conclusions may describe validation performance for the frozen
groups, provided low-support flags and metric direction are respected.

### Unsupported claims

This audit cannot establish:

- causal benefit from sending marketing;
- fairness or absence of bias for protected groups not represented by these
  behavioral slices;
- future-period or production performance;
- statistical significance of every observed difference;
- a reason to retune by subgroup or change the selected model.

## Governance

Issue #59 is the last Phase 3A robustness addendum. It cannot replace:

```text
Selected model: lgbm_r4_stochastic_regularized
Selected seed: 42
Locked final-test AP: 0.053201
Locked final-test Lift@1%: 29.198
Locked final-test run: 2163929eb79444a3907508c54be514dc
```

Acceptance evaluates protocol integrity, complete retention, reproducibility
and honest interpretation—not whether R4 looks uniformly strong.

## Observed Issue #59 result

The audit completed in MLflow run `cf0560c621a8400b921d8ed1e1cb300c`
and passed independent process validation. All 205,112 validation rows and 403
positives were assigned exactly once within each family; all nine slices and 18
model-slice rows were retained; `test_accessed=false`.

Six slices had at least 30 positives: no prior purchase, prior purchase,
desktop, exactly one session, two to three sessions, and four or more sessions.
R4 outperformed Logistic on every reported ranking and probability metric in
all six. R4-minus-Logistic Lift@1% differences ranged from +2.158 to +4.162.

The device audit also revealed the main limitation. Mobile had only 13
positives and conflicting AP versus Lift directions; tablet had no positives;
unknown/other had no rows. These slices remain visible but cannot support
strong comparative claims.

The audit therefore supports broad descriptive R4 consistency across the
supported purchase-history, desktop and activity slices while leaving
non-desktop device robustness unresolved. It does not justify subgroup tuning
or change the selected R4 seed-42 artifact. Full results and limitations are in
`docs/issues/phase-3a/04-validation-slices-closeout.md`.
