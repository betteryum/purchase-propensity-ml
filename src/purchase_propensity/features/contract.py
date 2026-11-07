from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class FeatureContract:
    version: str
    source: dict[str, Any]
    target: str
    split_column: str
    identifier_columns: tuple[str, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    audit_columns: tuple[str, ...]
    forbidden_model_columns: tuple[str, ...]
    allowed_download_splits: tuple[str, ...]
    locked_splits: tuple[str, ...]
    expected_split_rows: dict[str, int]
    expected_split_positives: dict[str, int]

    @property
    def model_features(self) -> tuple[str, ...]:
        return self.numeric_features + self.categorical_features

    @property
    def download_columns(self) -> tuple[str, ...]:
        return (
            self.identifier_columns
            + (self.split_column, self.target)
            + self.model_features
        )

    @property
    def source_columns(self) -> tuple[str, ...]:
        return self.download_columns + self.audit_columns

    @property
    def full_table_name(self) -> str:
        return ".".join(
            [
                self.source["project"],
                self.source["dataset"],
                self.source["table"],
            ]
        )

    def validate(self) -> None:
        groups = {
            "identifier": set(self.identifier_columns),
            "numeric": set(self.numeric_features),
            "categorical": set(self.categorical_features),
            "audit": set(self.audit_columns),
        }

        names = list(groups)
        for i, left_name in enumerate(names):
            for right_name in names[i + 1 :]:
                overlap = groups[left_name] & groups[right_name]
                if overlap:
                    raise ValueError(
                        f"Contract groups {left_name} and {right_name} overlap: "
                        f"{sorted(overlap)}"
                    )

        forbidden = set(self.forbidden_model_columns)
        leaked_features = set(self.model_features) & forbidden
        if leaked_features:
            raise ValueError(
                f"Forbidden columns appear in model features: {sorted(leaked_features)}"
            )

        required_forbidden = {
            *self.identifier_columns,
            self.target,
            self.split_column,
            *self.audit_columns,
        }
        missing_forbidden = required_forbidden - forbidden
        if missing_forbidden:
            raise ValueError(
                "Columns that must be forbidden are missing from the contract: "
                f"{sorted(missing_forbidden)}"
            )

        split_overlap = set(self.allowed_download_splits) & set(self.locked_splits)
        if split_overlap:
            raise ValueError(
                f"Splits cannot be both allowed and locked: {split_overlap}"
            )

        if len(self.source_columns) != self.source["expected_columns"]:
            raise ValueError(
                "Contract does not account for the expected number of source "
                f"columns: {len(self.source_columns)} != "
                f"{self.source['expected_columns']}"
            )


def load_feature_contract(path: str | Path) -> FeatureContract:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    contract = FeatureContract(
        version=raw["version"],
        source=raw["source"],
        target=raw["target"],
        split_column=raw["split_column"],
        identifier_columns=tuple(raw["identifier_columns"]),
        numeric_features=tuple(raw["numeric_features"]),
        categorical_features=tuple(raw["categorical_features"]),
        audit_columns=tuple(raw["audit_columns"]),
        forbidden_model_columns=tuple(raw["forbidden_model_columns"]),
        allowed_download_splits=tuple(raw["allowed_download_splits"]),
        locked_splits=tuple(raw["locked_splits"]),
        expected_split_rows=raw["expected_split_rows"],
        expected_split_positives=raw["expected_split_positives"],
    )
    contract.validate()
    return contract
