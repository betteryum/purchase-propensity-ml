"""Deployment-facing model artifact interfaces."""

from purchase_propensity.deployment.artifact import (
    UnifiedModelArtifact,
    load_unified_artifact,
)

__all__ = ["UnifiedModelArtifact", "load_unified_artifact"]
