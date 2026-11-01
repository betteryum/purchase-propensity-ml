# Decision 0006: Do not promote the FT-Transformer challenger

**Status:** Accepted  
**Phase:** Phase 3 — Python Modeling & Controlled Experiments  
**Issue:** #53  
**Test accessed:** No

## Context

Issue #53 evaluated whether a GPU-trained FT-Transformer should replace or join
the tree-model shortlist for the purchase-propensity problem. The challenger
used the same leakage-safe train/validation split, prediction contract, and
evaluation protocol as the existing baselines and tree candidates.

The experiment ran in a private, versioned Kaggle GPU Kernel. Only the approved
train and validation splits were uploaded. The locked test split was not
uploaded or accessed. Kaggle produced a hashed evidence bundle containing the
configuration, training history, preprocessing state, model state, environment
versions, validation predictions, and remote metadata. Local code verified the
bundle, recomputed the canonical metrics, and registered the run in the existing
MLflow validation experiment.

## Evidence

- Kaggle Dataset:
  <https://www.kaggle.com/datasets/angelinli/purchase-propensity-ft-transformer-v1>
- Kaggle Kernel:
  <https://www.kaggle.com/code/angelinli/purchase-propensity-ft-transformer-gpu>
- MLflow run ID: `add5a4d2b6484735bd888af1e8d39e30`
- Validation rows: 205,112
- Validation positives: 403
- Test accessed: `false`

| Model | Average Precision | Lift@1% | Weekly minimum Lift@1% |
| --- | ---: | ---: | ---: |
| Logistic Regression | 0.047894 | 25.287 | 23.649 |
| LightGBM R2 | 0.055201 | 29.006 | **25.799** |
| LightGBM R4 | **0.063404** | **29.998** | 24.724 |
| CatBoost C2 | 0.059287 | 27.519 | 22.574 |
| FT-Transformer | 0.055083 | 27.023 | 24.724 |

Compared with Logistic Regression, the FT-Transformer improved Average
Precision by approximately 0.00719, or 15%. This confirms that the model learned
useful ranking signal.

Compared with LightGBM R4, the FT-Transformer reduced Average Precision by
approximately 0.00832, about 13% relative, and reduced Lift@1% by approximately
2.98. Its weekly minimum Lift@1% matched R4, but it did not exceed the R2
stability comparator.

## Decision

Do not promote the FT-Transformer as the leading model or add it to the final
shortlist. Retain it as an audited GPU challenger and as evidence that model
family selection was based on a common temporal validation protocol rather than
model complexity.

The current interpretation remains:

- LightGBM R4 is the pooled-performance leader.
- LightGBM R2 is the stability comparator.
- CatBoost C2 is the native-categorical challenger.
- FT-Transformer is a valid but non-promoted GPU challenger.

Final model selection remains deferred to Issue #25. The locked test set remains
reserved for the one-time evaluation in Issue #26.

## Engineering takeaway

The experiment demonstrated a reproducible remote-compute workflow:

1. private and versioned Kaggle Dataset and Kernel;
2. pinned FT-Transformer package version;
3. train/validation-only input contract;
4. temporal inner epoch selection with a purge cutoff;
5. full-train refit and one-time validation scoring;
6. Git commit, package, GPU, and artifact-hash provenance;
7. local recomputation of canonical probability and top-K metrics;
8. idempotent registration in the existing MLflow experiment.

The result also shows why a more complex GPU model should not be selected solely
because it is more sophisticated. In this dataset, the regularized gradient-
boosted tree remained the stronger choice under the business-aligned validation
metrics.
