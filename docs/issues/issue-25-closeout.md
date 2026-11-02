## Issue #25 closeout

Final validation model selection is complete.

### Frozen model

```text
Model: lgbm_r4_stochastic_regularized
Source run: 85a0150d05bf4961a892b1379bdc88b0
Decision run: 6975f1898cd94aeaae9b142b3defc623
Model URI: runs:/85a0150d05bf4961a892b1379bdc88b0/model
Representation: mixed 7d+30d, raw probability
```

### Validation evidence

```text
AP = 0.063404
Lift@1% = 29.998
Weekly-min Lift@1% = 24.724
Log loss = 0.010212
Brier = 0.001895
```

### Acceptance

- [x] Consolidated validation scorecard created from current MLflow runs.
- [x] Final shortlist restricted to R2 and R4.
- [x] Context challengers retained but marked non-eligible.
- [x] Deterministic selection rule reproduced the decision.
- [x] Exact source run and model artifact URI frozen.
- [x] Selected artifact exists.
- [x] Exactly one current Issue #25 decision run exists.
- [x] Source and decision runs have `git.dirty=false`.
- [x] Source and decision runs have `test_accessed=false`.
- [x] Validator printed `Issue #25 acceptance checks passed`.

ADR: `docs/decisions/0010-select-r4-final-model.md`.

The test split remains locked. It may be accessed only after Issue #26's protocol is
written, committed, and verified against this frozen manifest.
