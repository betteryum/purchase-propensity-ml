# Architecture and evidence flow

This page explains what the repository actually implements, how evidence moves
from model selection to batch prediction, and where the demonstrated system
stops. It is a **production-style batch pipeline**, not a claim that a company is
running it as a production service.

## Scope at a glance

| Area | Repository status | What that means |
| --- | --- | --- |
| Temporal model development | Implemented and evidenced | Model comparison used validation data; the final LightGBM R4 was frozen before test access. |
| Locked final test | Consumed once | It confirmed the frozen decision; it is not available for more experiments or architecture work. |
| Configuration-driven training | Implemented | A versioned command fits the frozen recipe on train plus validation and records a receipt. |
| Unified model artifact | Implemented | Preprocessing and the classifier travel together behind one validated scoring interface. |
| Weekly batch scoring | Implemented | Label-free visitor-cutoff rows receive raw probabilities, deterministic ranks, and a Top-1% flag. |
| Versioned BigQuery output | Demonstrated | One 59,752-row smoke batch was published with schema, partition, clustering, and idempotency checks. |
| Pre-label monitoring | Implemented | Data quality, drift, selection, and lineage are checked before outcomes mature. |
| CI and clean reproduction | Implemented | The shared quality gate runs locally and in read-only CI; a non-editable wheel was tested in a clean environment. |
| Live orchestration and post-label operations | Not implemented | There is no scheduler, real-time endpoint, automatic retraining, alert routing, rollback, or live outcome feed. |

The diagrams use solid borders and arrows for repository-backed behavior. A
dashed border or arrow means **future only**. “Demonstrated” means the repository
contains evidence for a bounded cloud write; it does not mean continuous company
operation.

## 1. Evaluation governance

![Evaluation governance from prediction contract through validation-only selection, frozen R4, one-time locked test, Phase 3A robustness audits, and Phase 5 evidence presentation](../assets/architecture/evaluation-governance.svg)

The model decision and the evidence used to describe it are separated on
purpose:

1. The [prediction contract](../prediction_contract.md) fixes the weekly
   visitor-cutoff unit, historical windows, one-day availability gap, and
   14-day label horizon.
2. Temporal splitting and purge gaps keep future examples out of training.
3. Candidate selection uses validation average precision as the primary metric
   and within-cutoff Lift@1% as the operational metric.
4. The R4 LightGBM recipe is frozen before the one authorized final-test run.
5. The locked test confirms that frozen decision once. It cannot be reused to
   change the model, features, calibration, or threshold.
6. Phase 3A robustness work uses train and validation evidence only. It retains
   temporal downside, bootstrap intervals that include zero, and low-support
   slices rather than filtering them out.
7. Phase 5 only reorganizes committed evidence for readers.

This issue performs no retraining, no rescoring, no threshold selection, and no
new evaluation claim.

The exact performance and uncertainty evidence is in
[Results and uncertainty](results-and-uncertainty.md). This architecture page
does not create a new evaluation conclusion.

## 2. Implemented batch system

![Production-style batch architecture showing versioned configuration, training, unified artifact, label-free scoring, deterministic ranking, versioned prediction output, BigQuery demonstration, pre-label monitoring, and dashed future-only operations](../assets/architecture/batch-system-architecture.svg)

### Model-build path

The [Phase 4 training configuration](../../configs/phase4_training.yaml) freezes
the selected R4 parameters, feature contract, fit splits, and tracking policy.
The [training command](../../src/purchase_propensity/training/train.py) validates
that contract, fits on train plus validation, and writes a receipt with Git and
MLflow lineage. It makes no evaluation claim and records
`test_accessed=false`.

The fitted preprocessing pipeline and classifier are then packaged into one
artifact. The [artifact interface](../../src/purchase_propensity/deployment/artifact.py)
requires the two pipeline steps, validates feature order, verifies SHA-256
before deserialization, and rejects artifacts whose packaging accessed test.
Bundling prevents training and scoring from silently applying different
transformations.

The persisted format is joblib-based. It therefore follows the scikit-learn
security boundary: only a trusted, hash-verified artifact should be loaded, and
runtime versions must be recorded because cross-version loading is not a
supported portability guarantee.

### Weekly score path

The [scoring configuration](../../configs/phase4_scoring.yaml) requires one
cutoff per batch and explicitly forbids labels, split indicators, and label
window columns. The [batch scoring command](../../src/purchase_propensity/scoring/score_batch.py)
loads the verified unified artifact, returns raw purchase probabilities, and
ranks probability descending with visitor ID ascending as the deterministic
tie-break.

The output contract carries:

| Business output | Lineage output |
| --- | --- |
| visitor ID, cutoff date | model name |
| purchase probability | artifact SHA-256 |
| score rank and rank fraction | deterministic batch ID |
| Top-1% selection flag | schema/protocol version in its receipt |

The batch ID identifies one logical scoring input and configuration. The
artifact hash identifies the exact serialized preprocessing-plus-model file.
The Git commit identifies source state. The MLflow run identifies an execution
and its logged parameters, metrics, tags, and artifacts. These identifiers are
complementary; none can replace the others.

### Publish and observe

The [prediction-table configuration](../../configs/phase4_prediction_table.yaml)
defines `prediction-output-v1`. The demonstrated table is partitioned by
`scored_at_utc` and clustered by cutoff, model, batch, and visitor. The scoring
time partition avoids relying on very old event-date partitions in BigQuery
Sandbox, while cutoff remains an explicit business field. The publish command
checks the remote table after writing and treats the same logical batch as an
idempotent retry.

This is bounded evidence of a versioned output design. It is not continuous
cloud scheduling, a service-level objective, or proof of sustained production
load.

The [monitoring configuration](../../configs/phase4_monitoring.yaml) and
[monitoring command](../../src/purchase_propensity/monitoring/run_monitoring.py)
cover what can be observed before labels mature:

- schema, row count, identity uniqueness, and missingness;
- categorical change and numeric feature drift;
- prediction-distribution drift and selection count;
- model, artifact, batch, and cutoff lineage.

The recorded smoke report passed 50 checks with no warnings or failures.
Delayed performance is explicitly `pending_labels`. The repository therefore
does **not** claim live AP, Lift@1%, weekly-min Lift, log loss, Brier score,
campaign incrementality, or ROI monitoring.

## 3. Engineering assurance

![Four engineering-assurance layers covering feature-logic unit tests, synthetic train-to-score integration, the shared local and CI quality gate, and clean non-editable wheel reproduction](../assets/architecture/engineering-assurance.svg)

These controls answer different questions:

| Control | Question it answers | What it does not prove |
| --- | --- | --- |
| Feature-logic unit tests | Are windows, availability gaps, aggregates, categories, missing values, and the feature contract calculated as specified? | Model effectiveness or cloud connectivity |
| Synthetic train-to-score integration | Can train, preprocess, fit, package, reload, validate, predict, rank, write Parquet, and reload connect through their real interfaces? | Performance on production or locked-test data |
| Shared quality gate and CI | Does the same lint, format, and regression suite pass locally and on Python 3.11 CI with repository read permission? | Deployment, secrets management, or runtime availability |
| Clean wheel reproduction | Does a fresh clone with a non-editable wheel avoid undeclared dependency and repository-path assumptions? | Cross-version model compatibility or distributed serving |

The integration test deliberately uses synthetic data. The clean reproduction
deliberately excludes cloud credentials, production snapshots, runtime
artifacts, and final-test authorization.

## 4. Data, control, and evidence planes

Separating the three planes makes the diagram easier to audit.

| Plane | Examples in this repository | Risk controlled |
| --- | --- | --- |
| Data plane | visitor-cutoff feature rows, probabilities, ranks, prediction table | leakage, schema mismatch, duplicate identities, unstable selection |
| Control plane | YAML configurations, feature contract, deterministic ranking policy, CI workflow | unreviewed parameter or behavior changes |
| Evidence plane | receipts, SHA-256 hashes, Git commits, MLflow run IDs, monitoring reports | inability to reconstruct which code, artifact, or batch produced an output |

## 5. Incident-driven design changes

The repository records three bounded engineering incidents. They are useful
because each changed a permanent control:

| Incident | Failure exposed | Permanent repository change |
| --- | --- | --- |
| BigQuery publishing | Local schema aliases and Sandbox partition behavior were mistaken for durable remote success | normalize schema aliases, verify the remote table after write, partition the demonstration by scoring time, retain cutoff as a business field |
| Repeated static-quality misses | Import order, formatting, lint, and shebang checks happened too late | one shared `scripts/quality_gate.sh` used locally and by CI |
| Installed-package path resolution | Editable installation hid repository-relative path assumptions | centralized project-root resolution plus non-editable wheel reproduction |

These are engineering lessons from this repository, not claims of large-scale
production incidents.

## 6. Explicit system boundary

### Supported description

> A configuration-driven, production-style batch pipeline that packages a
> frozen LightGBM model with preprocessing, performs deterministic label-free
> scoring, writes versioned predictions, records lineage, runs pre-label
> monitoring, and is tested in CI and a clean wheel environment.

### Not supported

- fully deployed production system or real-time serving;
- enterprise orchestration, continuous cloud scheduling, or Kubernetes;
- automatic retraining, model promotion, alert routing, rollback, or on-call
  response;
- mature post-label performance monitoring;
- campaign integration, causal targeting, uplift modeling, or ROI attribution.

When future outcome data becomes available, a separate delayed-label workflow
could join outcomes by visitor and cutoff, enforce label maturity, calculate
pre-approved metrics, and route alerts. A randomized campaign experiment would
still be required for incremental lift and ROI. Those components are shown as
dashed future-only work because they are not implemented here.

## 7. Evidence index

| Component | Configuration | Implementation | Committed receipt |
| --- | --- | --- | --- |
| Training | [phase4_training.yaml](../../configs/phase4_training.yaml) | [training/train.py](../../src/purchase_propensity/training/train.py) | [training_receipt.json](../../reports/phase4/training_receipt.json) |
| Unified artifact | [phase4_artifact.yaml](../../configs/phase4_artifact.yaml) | [deployment/artifact.py](../../src/purchase_propensity/deployment/artifact.py) | [artifact_receipt.json](../../reports/phase4/artifact_receipt.json) |
| Batch scoring | [phase4_scoring.yaml](../../configs/phase4_scoring.yaml) | [scoring/score_batch.py](../../src/purchase_propensity/scoring/score_batch.py) | [batch_scoring_receipt.json](../../reports/phase4/batch_scoring_receipt.json) |
| Prediction table | [phase4_prediction_table.yaml](../../configs/phase4_prediction_table.yaml) | [publishing/prediction_table.py](../../src/purchase_propensity/publishing/prediction_table.py) | [prediction_table_receipt.json](../../reports/phase4/prediction_table_receipt.json) |
| Monitoring | [phase4_monitoring.yaml](../../configs/phase4_monitoring.yaml) | [monitoring/run_monitoring.py](../../src/purchase_propensity/monitoring/run_monitoring.py) | [monitoring_receipt.json](../../reports/phase4/monitoring_receipt.json) |
| Clean reproduction | [phase4_reproduction.yaml](../../configs/phase4_reproduction.yaml) | [reproducibility/clean_environment.py](../../src/purchase_propensity/reproducibility/clean_environment.py) | [clean_environment_receipt.json](../../reports/phase4/clean_environment_receipt.json) |

The machine-readable
[architecture manifest](../../reports/phase5/architecture_manifest.json) pins
the source hashes behind these diagrams. The build script regenerates every SVG
and the manifest deterministically.

## 8. Reference decisions

- [Google Cloud: MLOps continuous delivery and automation pipelines](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
  separates continuous integration, delivery, triggering, serving, and
  monitoring. That separation is why this page marks CI as implemented but
  scheduling, deployment, and continuous training as absent.
- [MLflow Tracking](https://www.mlflow.org/docs/latest/tracking/) defines runs
  around parameters, code versions, metrics, and artifacts. Here MLflow run IDs
  are execution lineage, not a substitute for artifact hashes or Git commits.
- [BigQuery partitioned tables](https://cloud.google.com/bigquery/docs/partitioned-tables)
  explains partition pruning and combined partitioning and clustering. The
  repository records both choices as a bounded prediction-table design.
- [GitHub Actions workflow syntax](https://docs.github.com/actions/reference/workflows-and-actions/workflow-syntax)
  documents explicit token permissions. The CI workflow grants repository
  contents read access and no cloud credentials.
- [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html)
  documents the trust and environment-compatibility limits of joblib and other
  pickle-based formats. That guidance motivates hash verification, recorded
  package versions, and clean-environment reproduction.
