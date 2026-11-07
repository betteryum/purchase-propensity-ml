from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from purchase_propensity.data.local_snapshot import (
    read_manifest,
    records_for_split,
    validate_manifest,
)
from purchase_propensity.deployment.artifact import (
    file_sha256,
    load_unified_artifact,
)
from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.project_paths import project_root
from purchase_propensity.scoring.contracts import (
    SMOKE_INPUT_PROTOCOL,
    read_json,
    read_scoring_config,
)

ROOT = project_root()
DEFAULT_CONFIG = ROOT / "configs" / "phase4_scoring.yaml"


def atomic_parquet_write(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=path.parent,
            prefix=f".{path.stem}.",
            suffix=".parquet",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        frame.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def build_smoke_input(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    smoke = config["smoke_batch"]
    artifact_config = config["artifact"]
    artifact_receipt = read_json(ROOT / artifact_config["receipt_path"])
    if (
        artifact_receipt.get("artifact_sha256")
        != artifact_config["expected_artifact_sha256"]
    ):
        raise ValueError("Artifact receipt differs from the scoring config.")
    artifact = load_unified_artifact(
        ROOT / artifact_receipt["artifact_path"],
        expected_sha256=artifact_receipt["artifact_sha256"],
    )

    contract_path = ROOT / smoke["contract_path"]
    manifest_path = ROOT / smoke["manifest_path"]
    contract = load_feature_contract(contract_path)
    manifest = read_manifest(manifest_path)
    validate_manifest(manifest, contract)
    split = smoke["source_split"]
    if split != "train":
        raise ValueError("Issue #29 smoke evidence must use train only.")
    target_cutoff = str(smoke["cutoff_date"])
    matching = [
        record
        for record in records_for_split(manifest, contract, split)
        if record["cutoff_date"] == target_cutoff
    ]
    if len(matching) != 1:
        raise ValueError(
            f"Expected one train record for cutoff {target_cutoff}; "
            f"found {len(matching)}."
        )
    record = matching[0]
    source_path = ROOT / record["relative_path"]
    columns = [
        *contract.identifier_columns,
        *artifact.raw_features,
    ]
    frame = pd.read_parquet(source_path, columns=columns)
    expected_rows = int(smoke["expected_rows"])
    if len(frame) != expected_rows:
        raise ValueError(
            f"Smoke input rows differ from the config: "
            f"{len(frame):,} != {expected_rows:,}"
        )
    frame["cutoff_date"] = pd.to_datetime(frame["cutoff_date"]).dt.date
    if set(frame["cutoff_date"]) != {date.fromisoformat(target_cutoff)}:
        raise ValueError("Smoke input contains an unexpected cutoff date.")
    expected_columns = ["visitor_id", "cutoff_date", *artifact.raw_features]
    frame = frame.loc[:, expected_columns]
    forbidden = set(config["input_contract"]["forbidden_columns"])
    if forbidden & set(frame.columns):
        raise ValueError("Smoke input unexpectedly contains forbidden columns.")
    receipt = {
        "protocol_version": SMOKE_INPUT_PROTOCOL,
        "source_split": split,
        "source_cutoff": target_cutoff,
        "source_relative_path": record["relative_path"],
        "source_rows": len(frame),
        "source_file_sha256": record["sha256"],
        "columns": expected_columns,
        "labels_included": False,
        "test_accessed": False,
    }
    return frame, receipt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the label-free train-only Issue #29 smoke batch."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = read_scoring_config(args.config.resolve())
    smoke = config["smoke_batch"]
    output_path = ROOT / smoke["input_path"]
    receipt_path = ROOT / smoke["input_receipt_path"]
    frame, receipt = build_smoke_input(config)
    atomic_parquet_write(frame, output_path)
    receipt["input_path"] = output_path.relative_to(ROOT).as_posix()
    receipt["input_sha256"] = file_sha256(output_path)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print("Issue #29 label-free smoke input prepared")
    print(f"Input: {output_path}")
    print(f"Receipt: {receipt_path}")
    print(f"Rows: {len(frame):,}")
    print(f"Columns: {len(frame.columns)}")
    print(f"Cutoff: {receipt['source_cutoff']}")
    print(f"Input SHA-256: {receipt['input_sha256']}")
    print("Labels included: false")
    print("Test accessed: false")


if __name__ == "__main__":
    main()
