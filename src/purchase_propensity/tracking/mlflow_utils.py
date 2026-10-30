from __future__ import annotations

import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import mlflow
from mlflow import MlflowClient


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EXPERIMENT = "purchase-propensity-phase3-validation"
DEFAULT_MLFLOW_DIR = ROOT / ".mlflow"
DEFAULT_DB = DEFAULT_MLFLOW_DIR / "mlflow.db"
DEFAULT_ARTIFACT_ROOT = DEFAULT_MLFLOW_DIR / "artifacts"


def sqlite_tracking_uri(database_path: Path = DEFAULT_DB) -> str:
    """Build an absolute SQLite tracking URI for the local MLflow backend."""

    return f"sqlite:///{database_path.resolve().as_posix()}"


def configure_tracking(
    *,
    tracking_uri: str | None = None,
    experiment_name: str = DEFAULT_EXPERIMENT,
) -> tuple[MlflowClient, str]:
    """Configure the local backend and return client plus experiment ID."""

    DEFAULT_MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    uri = tracking_uri or sqlite_tracking_uri()
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        experiment_id = client.create_experiment(
            experiment_name,
            artifact_location=DEFAULT_ARTIFACT_ROOT.resolve().as_uri(),
            tags={
                "project": "purchase-propensity-ml",
                "stage": "validation",
                "test_policy": "locked",
            },
        )
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    return client, experiment_id


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def registration_key(
    model_name: str,
    scorecard_fingerprint: str,
    *,
    protocol_version: str = "probability-topk-v1",
) -> str:
    return f"{protocol_version}:{model_name}:{scorecard_fingerprint}"


def semantic_scorecard_fingerprint(payload: dict[str, Any]) -> str:
    """Hash stable evaluation content while excluding runtime-only fields."""

    stable_models = {}
    for model_name, result in sorted(payload["models"].items()):
        stable_models[model_name] = {
            "model_path": result["model_path"],
            "probability": result["probability"],
            "ranking": result["ranking"],
        }
    stable_payload = {
        "contract_version": payload["contract_version"],
        "source_table": payload["source_table"],
        "evaluation_split": payload["evaluation_split"],
        "test_accessed": payload["test_accessed"],
        "top_fractions": payload["top_fractions"],
        "models": stable_models,
    }
    encoded = json.dumps(
        stable_payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def git_metadata(repository_root: Path = ROOT) -> dict[str, str]:
    """Read commit and worktree state without mutating the repository."""

    def git(*arguments: str) -> str:
        return subprocess.run(
            ["git", *arguments],
            cwd=repository_root,
            check=True,
            text=True,
            capture_output=True,
        ).stdout.strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = "true" if git("status", "--porcelain") else "false"
        branch = git("branch", "--show-current") or "detached"
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit, dirty, branch = "unknown", "unknown", "unknown"
    return {"git.commit": commit, "git.dirty": dirty, "git.branch": branch}


def validate_scorecard(payload: dict[str, Any]) -> None:
    required_models = {
        "dummy_prior",
        "logistic_baseline",
        "lightgbm_baseline",
    }
    if payload.get("evaluation_split") != "validation":
        raise ValueError("Only the validation scorecard may enter this experiment.")
    if payload.get("test_accessed") is not False:
        raise ValueError("Refusing to register a scorecard that accessed test.")
    models = payload.get("models", {})
    if set(models) != required_models:
        raise ValueError(
            "Scorecard model set does not match the three approved baselines."
        )
    row_counts = {
        result["probability"]["validation_rows"]
        for result in models.values()
    }
    positive_counts = {
        result["probability"]["validation_positives"]
        for result in models.values()
    }
    if row_counts != {205112} or positive_counts != {403}:
        raise ValueError("Baseline runs are not aligned to the approved validation set.")


def _fraction_label(top_percent: float) -> str:
    return f"{top_percent:g}".replace(".", "_") + "pct"


def _finite_metrics(metrics: dict[str, float | int | None]) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in metrics.items()
        if value is not None and math.isfinite(float(value))
    }


def build_run_metrics(result: dict[str, Any]) -> dict[str, float]:
    """Flatten the shared scorecard into stable MLflow metric names."""

    probability = result["probability"]
    metrics: dict[str, float | int | None] = {
        "validation_average_precision": probability["average_precision"],
        "validation_roc_auc": probability["roc_auc"],
        "validation_log_loss": probability["log_loss"],
        "validation_brier_score": probability["brier_score"],
        "validation_positive_rate": probability["validation_positive_rate"],
        "validation_rows": probability["validation_rows"],
        "validation_positives": probability["validation_positives"],
        "validation_unique_score_count": probability["unique_score_count"],
        "scoring_seconds": result["scoring_seconds"],
    }
    for cutoff in probability["by_cutoff"]:
        date_label = cutoff["cutoff_date"].replace("-", "_")
        for metric_name in [
            "average_precision",
            "roc_auc",
            "log_loss",
            "brier_score",
        ]:
            metrics[f"cutoff_{date_label}_{metric_name}"] = cutoff[metric_name]

    for fraction in result["ranking"]["fractions"]:
        label = _fraction_label(fraction["top_percent"])
        micro = fraction["micro"]
        macro = fraction["macro"]
        metrics.update(
            {
                f"validation_precision_at_{label}": micro[
                    "deterministic_precision"
                ],
                f"validation_recall_at_{label}": micro[
                    "deterministic_recall"
                ],
                f"validation_lift_at_{label}": micro[
                    "deterministic_lift"
                ],
                f"validation_expected_precision_at_{label}": micro[
                    "tie_aware_expected_precision"
                ],
                f"validation_expected_recall_at_{label}": micro[
                    "tie_aware_expected_recall"
                ],
                f"validation_expected_lift_at_{label}": micro[
                    "tie_aware_expected_lift"
                ],
                f"validation_selected_count_at_{label}": micro[
                    "selected_count"
                ],
                f"macro_expected_lift_at_{label}": macro[
                    "tie_aware_expected_lift"
                ],
            }
        )
        weekly_lifts = [
            row["tie_aware_expected_lift"]
            for row in fraction["by_cutoff"]
            if row["tie_aware_expected_lift"] is not None
        ]
        metrics[f"weekly_min_expected_lift_at_{label}"] = min(weekly_lifts)
        metrics[f"weekly_max_expected_lift_at_{label}"] = max(weekly_lifts)

    return _finite_metrics(metrics)


def safe_parameter_value(value: Any, *, max_length: int = 500) -> str:
    if value is None or isinstance(value, (str, int, float, bool)):
        rendered = str(value)
    else:
        try:
            rendered = json.dumps(value, sort_keys=True, default=str)
        except TypeError:
            rendered = repr(value)
    return rendered[:max_length]


def model_parameters(model: Any) -> dict[str, str]:
    estimator = (
        model.named_steps.get("classifier", model)
        if hasattr(model, "named_steps")
        else model
    )
    if not hasattr(estimator, "get_params"):
        return {"model_class": type(estimator).__name__}
    parameters = {
        f"model__{key}": safe_parameter_value(value)
        for key, value in estimator.get_params(deep=False).items()
    }
    parameters["model_class"] = type(estimator).__name__
    return parameters
