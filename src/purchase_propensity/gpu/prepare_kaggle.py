from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from purchase_propensity.data.local_snapshot import DEFAULT_MANIFEST, load_local_split
from purchase_propensity.features.contract import FeatureContract, load_feature_contract
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import git_metadata

ROOT = project_root()
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_CONFIG = ROOT / "configs" / "phase3_ft_transformer.yaml"
DEFAULT_DATA_ROOT = ROOT / "kaggle_upload" / "datasets" / "phase3-ft-transformer-v1"
DEFAULT_KERNEL_ROOT = ROOT / "kaggle_upload" / "kernels" / "phase3-ft-transformer-v1"
KERNEL_SOURCE = ROOT / "kaggle" / "ft_transformer" / "ft_transformer_gpu.py"


def modeling_contract(
    contract: FeatureContract, drop_features: list[str]
) -> FeatureContract:
    """Create the GPU feature view without importing a model-specific module."""

    dropped = set(drop_features)
    unknown = dropped - set(contract.model_features)
    if unknown:
        raise ValueError(f"Unknown dropped features: {sorted(unknown)}")
    return replace(
        contract,
        numeric_features=tuple(
            feature for feature in contract.numeric_features if feature not in dropped
        ),
        categorical_features=tuple(
            feature
            for feature in contract.categorical_features
            if feature not in dropped
        ),
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare private Kaggle GPU assets.")
    parser.add_argument("--kaggle-username", required=True)
    parser.add_argument(
        "--dataset-slug", default="purchase-propensity-ft-transformer-v1"
    )
    parser.add_argument(
        "--kernel-slug", default="purchase-propensity-ft-transformer-gpu"
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--kernel-root", type=Path, default=DEFAULT_KERNEL_ROOT)
    parser.add_argument("--skip-wheel-download", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    git = git_metadata()
    if git["git.dirty"] != "false":
        raise RuntimeError(
            "Commit and clean the Git worktree before packaging Kaggle assets."
        )
    contract = load_feature_contract(args.contract)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_contract = modeling_contract(
        contract, list(config["representation"]["drop_features"])
    )
    if (
        len(model_contract.numeric_features) != 18
        or len(model_contract.categorical_features) != 6
    ):
        raise ValueError("Unexpected FT-Transformer feature counts.")
    args.data_root.mkdir(parents=True, exist_ok=True)
    args.kernel_root.mkdir(parents=True, exist_ok=True)
    columns = model_contract.download_columns
    files: dict[str, dict[str, Any]] = {}
    for split in ("train", "validation"):
        print(f"Loading approved local split: {split}")
        frame = load_local_split(
            split, model_contract, columns=columns, manifest_path=args.manifest
        )
        if set(frame[model_contract.split_column].unique()) != {split}:
            raise ValueError(f"Unexpected split values in {split}.")
        output = args.data_root / f"{split}.parquet"
        frame.to_parquet(output, index=False, compression="zstd")
        files[split] = {
            "path": output.name,
            "rows": len(frame),
            "positives": int(frame[model_contract.target].sum()),
            "bytes": output.stat().st_size,
            "sha256": sha256(output),
        }
    if set(files) != {"train", "validation"}:
        raise ValueError("Only train and validation may enter the Kaggle package.")
    manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "protocol_version": config["version"],
        "contract_version": contract.version,
        "source_table": contract.full_table_name,
        "git_commit": git["git.commit"],
        "git_branch": git["git.branch"],
        "allowed_splits": ["train", "validation"],
        "locked_splits": list(contract.locked_splits),
        "test_included": False,
        "target": model_contract.target,
        "identifier_columns": list(model_contract.identifier_columns),
        "numeric_features": list(model_contract.numeric_features),
        "categorical_features": list(model_contract.categorical_features),
        "files": files,
    }
    write_json(args.data_root / "input_manifest.json", manifest)
    shutil.copy2(args.config, args.data_root / "phase3_ft_transformer.yaml")
    # Keep the wheel at the dataset root. Kaggle CLI skips subdirectories by
    # default, so a nested wheels/ directory could silently disappear from the
    # uploaded private Dataset.
    wheel_dir = args.data_root
    if not args.skip_wheel_download:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--no-deps",
                "--dest",
                str(wheel_dir),
                "rtdl_revisiting_models==0.0.2",
            ],
            check=True,
        )
    wheels = list(args.data_root.glob("rtdl_revisiting_models-0.0.2-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(
            "Expected exactly one pinned RTDL wheel in the data package."
        )
    dataset_ref = f"{args.kaggle_username}/{args.dataset_slug}"
    kernel_ref = f"{args.kaggle_username}/{args.kernel_slug}"
    dataset_metadata = {
        "title": "Purchase Propensity FT-Transformer Input v1",
        "id": dataset_ref,
        "licenses": [{"name": "other"}],
        "isPrivate": True,
    }
    write_json(args.data_root / "dataset-metadata.json", dataset_metadata)
    shutil.copy2(KERNEL_SOURCE, args.kernel_root / KERNEL_SOURCE.name)
    kernel_metadata = {
        "id": kernel_ref,
        "title": "Purchase Propensity FT-Transformer GPU",
        "code_file": KERNEL_SOURCE.name,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "dataset_sources": [dataset_ref],
        "competition_sources": [],
        "kernel_sources": [],
    }
    write_json(args.kernel_root / "kernel-metadata.json", kernel_metadata)
    remote = {
        "dataset_ref": dataset_ref,
        "dataset_url": f"https://www.kaggle.com/datasets/{dataset_ref}",
        "kernel_ref": kernel_ref,
        "kernel_url": f"https://www.kaggle.com/code/{kernel_ref}",
        "git_commit": git["git.commit"],
    }
    write_json(args.kernel_root / "remote_refs.json", remote)
    write_json(args.data_root / "remote_refs.json", remote)
    print("Kaggle assets prepared")
    print(f"Data directory: {args.data_root}")
    print(f"Kernel directory: {args.kernel_root}")
    print(f"Dataset: {remote['dataset_url']}")
    print(f"Kernel: {remote['kernel_url']}")


if __name__ == "__main__":
    main()
