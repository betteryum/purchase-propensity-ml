from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from purchase_propensity.features.contract import FeatureContract
from purchase_propensity.project_paths import project_root

ROOT = project_root()
DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "modeling_v1.json"


def read_manifest(path: str | Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Snapshot manifest does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def validate_manifest(
    manifest: dict[str, Any],
    contract: FeatureContract,
) -> None:
    if manifest.get("contract_version") != contract.version:
        raise ValueError(
            "Manifest contract version does not match feature contract: "
            f"{manifest.get('contract_version')!r} != {contract.version!r}"
        )
    if manifest.get("source_table") != contract.full_table_name:
        raise ValueError(
            "Manifest source table does not match feature contract: "
            f"{manifest.get('source_table')!r} != {contract.full_table_name!r}"
        )


def records_for_split(
    manifest: dict[str, Any],
    contract: FeatureContract,
    split: str,
) -> list[dict[str, Any]]:
    if split in contract.locked_splits:
        raise ValueError(f"Refusing to load locked split: {split}")
    if split not in contract.allowed_download_splits:
        raise ValueError(f"Split is not approved for local modeling: {split}")

    records = sorted(
        (item for item in manifest.get("files", []) if item.get("split") == split),
        key=lambda item: item["cutoff_date"],
    )
    if not records:
        raise ValueError(f"Manifest contains no files for split={split!r}")

    row_count = sum(int(item["rows"]) for item in records)
    positive_count = sum(int(item["positives"]) for item in records)
    expected_rows = contract.expected_split_rows[split]
    expected_positives = contract.expected_split_positives[split]
    if row_count != expected_rows:
        raise ValueError(
            f"Incomplete {split} snapshot: rows={row_count:,}, "
            f"expected={expected_rows:,}"
        )
    if positive_count != expected_positives:
        raise ValueError(
            f"Incomplete {split} snapshot: positives={positive_count:,}, "
            f"expected={expected_positives:,}"
        )
    return records


def load_local_split(
    split: str,
    contract: FeatureContract,
    *,
    columns: Iterable[str],
    manifest_path: str | Path = DEFAULT_MANIFEST,
    root: str | Path = ROOT,
) -> pd.DataFrame:
    """Load a complete approved split after validating its manifest totals."""

    requested_columns = list(columns)
    invalid_columns = set(requested_columns) - set(contract.download_columns)
    if invalid_columns:
        raise ValueError(
            f"Requested columns are outside the download contract: "
            f"{sorted(invalid_columns)}"
        )

    manifest = read_manifest(manifest_path)
    validate_manifest(manifest, contract)
    records = records_for_split(manifest, contract, split)
    root = Path(root)

    frames = []
    for record in records:
        path = root / record["relative_path"]
        if not path.exists():
            raise FileNotFoundError(f"Manifest file is missing: {path}")
        frame = pd.read_parquet(path, columns=requested_columns)
        if len(frame) != int(record["rows"]):
            raise ValueError(
                f"Parquet row count differs from manifest for {path}: "
                f"{len(frame):,} != {int(record['rows']):,}"
            )
        frames.append(frame)

    result = pd.concat(frames, ignore_index=True)
    if len(result) != contract.expected_split_rows[split]:
        raise ValueError(f"Loaded {split} row count failed final validation.")
    if contract.target in result.columns:
        positives = int(result[contract.target].sum())
        if positives != contract.expected_split_positives[split]:
            raise ValueError(f"Loaded {split} positive count failed validation.")
    if contract.split_column in result.columns:
        values = set(result[contract.split_column].dropna().unique().tolist())
        if values != {split}:
            raise ValueError(
                f"Loaded split column contains unexpected values: {values}"
            )
    return result
