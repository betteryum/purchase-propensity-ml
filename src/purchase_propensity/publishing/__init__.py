"""Versioned prediction-output publishing interfaces."""

from purchase_propensity.publishing.prediction_table import (
    build_upload_frame,
    prediction_table_schema,
)

__all__ = ["build_upload_frame", "prediction_table_schema"]
