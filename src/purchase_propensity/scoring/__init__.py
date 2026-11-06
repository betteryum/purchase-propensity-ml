"""Batch-scoring interfaces for the Phase 4 deployment pipeline."""

from purchase_propensity.scoring.score_batch import (
    build_ranked_predictions,
    validate_scoring_input,
)

__all__ = ["build_ranked_predictions", "validate_scoring_input"]
