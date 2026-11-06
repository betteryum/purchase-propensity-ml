from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ALLOWED_FIT_SPLITS = ("train", "validation")
LOCKED_SPLITS = {"test", "purged"}

EXPECTED_TOP_LEVEL_KEYS = {
    "version",
    "issue",
    "purpose",
    "evaluation_claim",
    "test_accessed",
    "source_selection",
    "data",
    "representation",
    "model",
    "tracking",
    "outputs",
}

EXPECTED_MODEL_KEYS = {
    "family",
    "objective",
    "boosting_type",
    "metric",
    "n_estimators",
    "learning_rate",
    "num_leaves",
    "max_depth",
    "min_child_samples",
    "min_child_weight",
    "reg_alpha",
    "reg_lambda",
    "subsample",
    "subsample_freq",
    "colsample_bytree",
    "scale_pos_weight",
    "random_state",
    "deterministic",
    "force_col_wise",
}


@dataclass(frozen=True)
class Phase4TrainingConfig:
    path: Path
    raw: dict[str, Any]

    @property
    def fit_splits(self) -> tuple[str, ...]:
        return tuple(self.raw["data"]["fit_splits"])

    @property
    def model_parameters(self) -> dict[str, Any]:
        return dict(self.raw["model"])

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(
            self.raw,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def resolve(self, repository_root: Path, value: str) -> Path:
        candidate = Path(value)
        if candidate.is_absolute():
            raise ValueError("Phase 4 configuration paths must be repository-relative.")
        resolved = (repository_root / candidate).resolve()
        try:
            resolved.relative_to(repository_root.resolve())
        except ValueError as error:
            raise ValueError("Configured path escapes the repository root.") from error
        return resolved

    def validate(self, repository_root: Path) -> None:
        unknown = set(self.raw) - EXPECTED_TOP_LEVEL_KEYS
        missing = EXPECTED_TOP_LEVEL_KEYS - set(self.raw)
        if unknown or missing:
            raise ValueError(
                f"Invalid top-level configuration keys. Missing={sorted(missing)}; "
                f"unknown={sorted(unknown)}"
            )
        if self.raw["version"] != "phase4-training-v1":
            raise ValueError("Unexpected Phase 4 training protocol version.")
        if self.raw["issue"] != 27:
            raise ValueError("This command is governed by Issue #27.")
        if self.raw["purpose"] != "deployment_candidate":
            raise ValueError("Training purpose must be deployment_candidate.")
        if self.raw["evaluation_claim"] is not False:
            raise ValueError("The deployment refit cannot make an evaluation claim.")
        if self.raw["test_accessed"] is not False:
            raise ValueError("The Phase 4 training command must not access test.")

        splits = self.fit_splits
        if splits != ALLOWED_FIT_SPLITS:
            raise ValueError(
                "The frozen Phase 4 fit splits must be exactly train + validation."
            )
        if set(splits) & LOCKED_SPLITS:
            raise ValueError("Locked splits cannot enter Phase 4 training.")

        source = self.raw["source_selection"]
        if source["model_name"] != "lgbm_r4_stochastic_regularized":
            raise ValueError("The selected R4 model identity is frozen.")
        if source["source_run_id"] != "85a0150d05bf4961a892b1379bdc88b0":
            raise ValueError("The Phase 3 source run identity is frozen.")

        model = self.raw["model"]
        model_unknown = set(model) - EXPECTED_MODEL_KEYS
        model_missing = EXPECTED_MODEL_KEYS - set(model)
        if model_unknown or model_missing:
            raise ValueError(
                f"Invalid model keys. Missing={sorted(model_missing)}; "
                f"unknown={sorted(model_unknown)}"
            )
        frozen = {
            "family": "lightgbm",
            "n_estimators": 168,
            "random_state": 42,
            "scale_pos_weight": 1.0,
            "deterministic": True,
            "force_col_wise": True,
        }
        for key, expected in frozen.items():
            if model[key] != expected:
                raise ValueError(
                    f"Frozen model parameter {key!r} must equal {expected!r}."
                )

        data = self.raw["data"]
        if int(data["expected_rows"]) != 2_421_644:
            raise ValueError("Unexpected train + validation row contract.")
        if int(data["expected_positives"]) != 4_038:
            raise ValueError("Unexpected train + validation positive contract.")

        representation = self.raw["representation"]
        expected_representation_keys = {
            "drop_features",
            "categorical_min_frequency",
            "expected_raw_features",
            "reference_train_only_transformed_features",
        }
        if set(representation) != expected_representation_keys:
            raise ValueError("Unexpected representation configuration keys.")
        if representation["drop_features"] != ["distinct_device_categories_30d"]:
            raise ValueError("The selected feature exclusion is frozen.")
        if int(representation["categorical_min_frequency"]) != 500:
            raise ValueError("The selected rare-category threshold is frozen.")
        if int(representation["reference_train_only_transformed_features"]) != 182:
            raise ValueError("The Phase 3 transformed-feature reference changed.")

        contract_path = self.resolve(repository_root, data["contract_path"])
        manifest_path = self.resolve(repository_root, data["manifest_path"])
        if not contract_path.exists():
            raise FileNotFoundError(contract_path)
        if not manifest_path.exists():
            raise FileNotFoundError(manifest_path)

        model_path = self.resolve(repository_root, self.raw["outputs"]["model_path"])
        receipt_path = self.resolve(
            repository_root, self.raw["outputs"]["receipt_path"]
        )
        if model_path.relative_to(repository_root.resolve()).parts[0] != "artifacts":
            raise ValueError("Model output must remain beneath artifacts/.")
        if receipt_path.relative_to(repository_root.resolve()).parts[:2] != (
            "reports",
            "phase4",
        ):
            raise ValueError("Training receipt must remain beneath reports/phase4/.")


def load_phase4_training_config(
    path: str | Path,
    *,
    repository_root: Path,
) -> Phase4TrainingConfig:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Phase 4 training configuration must be a mapping.")
    config = Phase4TrainingConfig(path=path, raw=raw)
    config.validate(repository_root)
    return config
