from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)


def evaluate_probability_scores(
    metadata: pd.DataFrame,
    y_true: pd.Series | np.ndarray,
    y_score: np.ndarray,
    *,
    cutoff_column: str = "cutoff_date",
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate probability predictions without fitting or choosing a model."""

    target = pd.Series(y_true, copy=False).astype("int8").reset_index(drop=True)
    scores = np.asarray(y_score, dtype="float64")
    aligned_metadata = metadata.reset_index(drop=True)

    if len(target) != len(scores) or len(target) != len(aligned_metadata):
        raise ValueError("Predictions, targets, and metadata are not row-aligned.")
    if target.empty:
        raise ValueError("Cannot evaluate an empty prediction set.")
    if set(target.unique().tolist()) - {0, 1}:
        raise ValueError("Evaluation target must be binary.")
    if not np.isfinite(scores).all():
        raise ValueError("Predicted probabilities contain NaN or infinity.")
    if ((scores < 0) | (scores > 1)).any():
        raise ValueError("Predicted probabilities fall outside [0, 1].")
    if not 0 < threshold < 1:
        raise ValueError("Classification threshold must be inside (0, 1).")
    if cutoff_column not in aligned_metadata:
        raise ValueError(f"Missing cutoff metadata column: {cutoff_column}")

    predicted = (scores >= threshold).astype("int8")
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    evaluation = pd.DataFrame(
        {
            "cutoff_date": pd.to_datetime(aligned_metadata[cutoff_column]),
            "target": target.to_numpy(),
            "score": scores,
        }
    )

    by_cutoff = []
    for cutoff, group in evaluation.groupby("cutoff_date", sort=True):
        if group["target"].nunique() != 2:
            raise ValueError(f"Cutoff {cutoff!s} does not contain both classes.")
        by_cutoff.append(
            {
                "cutoff_date": pd.Timestamp(cutoff).date().isoformat(),
                "rows": int(len(group)),
                "positives": int(group["target"].sum()),
                "positive_rate": float(group["target"].mean()),
                "average_precision": float(
                    average_precision_score(group["target"], group["score"])
                ),
                "roc_auc": float(
                    roc_auc_score(group["target"], group["score"])
                ),
                "log_loss": float(
                    log_loss(group["target"], group["score"], labels=[0, 1])
                ),
                "brier_score": float(
                    brier_score_loss(
                        group["target"], group["score"], pos_label=1
                    )
                ),
            }
        )

    quantile_levels = [0.0, 0.5, 0.9, 0.99, 0.999, 1.0]
    quantiles = np.quantile(scores, quantile_levels)
    result = {
        "validation_rows": int(len(target)),
        "validation_positives": int(target.sum()),
        "validation_positive_rate": float(target.mean()),
        "unique_score_count": int(np.unique(scores).size),
        "average_precision": float(average_precision_score(target, scores)),
        "roc_auc": float(roc_auc_score(target, scores)),
        "log_loss": float(log_loss(target, scores, labels=[0, 1])),
        "brier_score": float(brier_score_loss(target, scores, pos_label=1)),
        "threshold": float(threshold),
        "accuracy_at_threshold": float(accuracy_score(target, predicted)),
        "predicted_positive_rate_at_threshold": float(predicted.mean()),
        "confusion_matrix_at_threshold": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "score_quantiles": {
            str(level): float(value)
            for level, value in zip(quantile_levels, quantiles, strict=True)
        },
        "by_cutoff": by_cutoff,
    }
    if threshold == 0.5:
        result["accuracy_at_0_5"] = result["accuracy_at_threshold"]
        result["predicted_positive_rate_at_0_5"] = result[
            "predicted_positive_rate_at_threshold"
        ]
        result["confusion_matrix_at_0_5"] = result[
            "confusion_matrix_at_threshold"
        ]
    return result

