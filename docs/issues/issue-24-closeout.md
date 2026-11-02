## Issue #24 closeout

Probability-calibration experiments are complete and all integrity checks passed.

### Runs evaluated

- R2 + sigmoid
- R2 + isotonic
- R4 + sigmoid
- R4 + isotonic

All four runs used the approved outer validation set, recorded clean Git evidence,
linked to their current Issue #50 source model, and retained `test_accessed=false`.

### Result

No calibrated candidate passed the pre-registered adoption gates.

- R2 raw log loss/ECE: `0.010298 / 0.000162`
- R2 sigmoid: `0.010364 / 0.000462`
- R2 isotonic: `0.010604 / 0.000494`
- R4 raw log loss/ECE: `0.010212 / 0.000124`
- R4 sigmoid: `0.010262 / 0.000362`
- R4 isotonic: `0.010426 / 0.000521`

Sigmoid preserved ranking but worsened probability quality. Isotonic additionally
reduced AP substantially. Raw R2 and R4 probabilities are therefore retained, and
raw R4 continues to final model selection.

### Acceptance

- [x] Four current MLflow runs exist.
- [x] Raw metrics reproduce source-model metrics.
- [x] Probability and ranking diagnostics are recorded.
- [x] Calibrator and reliability artifacts are retained in MLflow.
- [x] Pre-registered gates were applied mechanically.
- [x] Test remained locked.
- [x] `Issue #24 acceptance checks passed`.

Decision: `docs/decisions/0009-retain-raw-lightgbm-probabilities.md`.
