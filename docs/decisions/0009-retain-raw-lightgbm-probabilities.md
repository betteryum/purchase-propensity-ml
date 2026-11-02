# ADR 0009: Retain raw LightGBM probabilities

- **Status:** Accepted
- **Date:** 2026-11-02
- **Issue:** #24

## Context

The final-model shortlist contains regularized LightGBM R2 and R4. Their ranking
metrics were strong, but ranking quality does not establish that predicted
probabilities correspond to observed purchase frequencies. Issue #24 compared
sigmoid and isotonic post-hoc calibration under a leakage-safe temporal protocol.

The calibrator used the final four training cutoffs, separated from the temporary
source-model training period by a one-cutoff purge. A further nested temporal split
selected the temporary source model's tree count without using calibration-tail
labels. The unchanged outer validation period was used only for evaluation, and the
test split remained locked.

## Decision

Retain the raw probability outputs of:

- `lgbm_r2_leaf_constrained`;
- `lgbm_r4_stochastic_regularized`.

Do not promote any Issue #24 sigmoid or isotonic representation.

## Evidence

| Base | Method | Log loss vs raw | ECE vs raw | AP | Lift@1% | Decision |
| --- | --- | --- | --- | ---: | ---: | --- |
| R2 | sigmoid | 0.010364 vs 0.010298 | 0.000462 vs 0.000162 | 0.055201 | 29.006 | reject |
| R2 | isotonic | 0.010604 vs 0.010298 | 0.000494 vs 0.000162 | 0.046792 | 28.647 | reject |
| R4 | sigmoid | 0.010262 vs 0.010212 | 0.000362 vs 0.000124 | 0.063404 | 29.998 | reject |
| R4 | isotonic | 0.010426 vs 0.010212 | 0.000521 vs 0.000124 | 0.054220 | 29.868 | reject |

No candidate achieved the required 0.5% relative log-loss improvement or 5% ECE
improvement. Isotonic also caused material AP degradation.

## Consequences

- The raw R4 representation remains the leading final-selection candidate.
- No calibrator artifact is required in the eventual scoring pipeline.
- The production path remains simpler: model probability can be emitted directly.
- Current validation evidence supports calibration only for this historical period;
  future production monitoring should still test calibration drift.
- Raw probability quality does not make this an uplift model and does not justify a
  causal claim about marketing treatment.

## Rejected alternatives

- **Sigmoid calibration:** ranking was preserved, but log loss and ECE worsened.
- **Isotonic calibration:** both calibration and discrimination deteriorated.
- **Further tuning against outer validation:** rejected because it would increase
  validation overfitting after the pre-registered methods failed.
