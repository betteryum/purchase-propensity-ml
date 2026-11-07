from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from purchase_propensity.data.local_snapshot import DEFAULT_MANIFEST, load_local_split
from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.gpu.prepare_kaggle import modeling_contract, sha256, write_json
from purchase_propensity.project_paths import project_root
from purchase_propensity.tracking.mlflow_utils import git_metadata

ROOT = project_root()
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_CONFIG = ROOT / "configs" / "phase3_deep_sensitivity.yaml"
DEFAULT_DATA_ROOT = ROOT / "kaggle_upload" / "datasets" / "phase3-ft-transformer-v1"
DEFAULT_KERNEL_ROOT = ROOT / "kaggle_upload" / "kernels" / "phase3-deep-sensitivity-v1"
KERNEL_SOURCE = ROOT / "kaggle" / "deep_sensitivity" / "deep_sensitivity_gpu.py"
CONFIG_PLACEHOLDER = '"__ISSUE54_CONFIG_JSON__"'


def canonical_object_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare Issue #54 private Kaggle screening assets."
    )
    parser.add_argument("--kaggle-username", required=True)
    parser.add_argument(
        "--dataset-slug", default="purchase-propensity-ft-transformer-v1"
    )
    parser.add_argument(
        "--kernel-slug", default="purchase-propensity-deep-sensitivity-gpu"
    )
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--kernel-root", type=Path, default=DEFAULT_KERNEL_ROOT)
    parser.add_argument("--skip-wheel-download", action="store_true")
    return parser.parse_args()


def validate_config(config: dict[str, Any]) -> None:
    candidates = config["candidates"]
    identifiers = [candidate["candidate_id"] for candidate in candidates]
    if len(candidates) != 4 or len(set(identifiers)) != 4:
        raise ValueError("Issue #54 screening must contain four unique candidates.")
    expected = {
        "ft_reference_seed_628",
        "ft_reference_seed_2026",
        "ft_small_regularized_seed_42",
        "resnet_reference_seed_42",
    }
    if set(identifiers) != expected:
        raise ValueError("Issue #54 candidate set differs from the preregistration.")


def main() -> None:
    args = parse_args()
    git = git_metadata()
    if git["git.dirty"] != "false":
        raise RuntimeError("Commit and clean the worktree before packaging Issue #54.")

    contract = load_feature_contract(args.contract)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    validate_config(config)
    model_contract = modeling_contract(
        contract, list(config["representation"]["drop_features"])
    )
    if (
        len(model_contract.numeric_features) != 18
        or len(model_contract.categorical_features) != 6
    ):
        raise ValueError("Unexpected Issue #54 feature counts.")

    args.data_root.mkdir(parents=True, exist_ok=True)
    args.kernel_root.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict[str, Any]] = {}
    for split in ("train", "validation"):
        print(f"Loading approved local split: {split}")
        frame = load_local_split(
            split,
            model_contract,
            columns=model_contract.download_columns,
            manifest_path=args.manifest,
        )
        output = args.data_root / f"{split}.parquet"
        frame.to_parquet(output, index=False, compression="zstd")
        files[split] = {
            "path": output.name,
            "rows": len(frame),
            "positives": int(frame[model_contract.target].sum()),
            "bytes": output.stat().st_size,
            "sha256": sha256(output),
        }

    input_manifest = {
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
        "experiment_config_sha256": canonical_object_sha256(config),
        "files": files,
    }
    write_json(args.data_root / "input_manifest.json", input_manifest)
    shutil.copy2(args.config, args.data_root / "phase3_deep_sensitivity.yaml")

    if not args.skip_wheel_download:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "download",
                "--no-deps",
                "--dest",
                str(args.data_root),
                "rtdl_revisiting_models==0.0.2",
            ],
            check=True,
        )
    wheels = list(args.data_root.glob("rtdl_revisiting_models-0.0.2-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError("Expected one pinned RTDL wheel at the Dataset root.")

    dataset_ref = f"{args.kaggle_username}/{args.dataset_slug}"
    kernel_ref = f"{args.kaggle_username}/{args.kernel_slug}"
    write_json(
        args.data_root / "dataset-metadata.json",
        {
            "title": "Purchase Propensity GPU Inputs",
            "id": dataset_ref,
            "licenses": [{"name": "other"}],
            "isPrivate": True,
        },
    )
    kernel_source = KERNEL_SOURCE.read_text(encoding="utf-8")
    if CONFIG_PLACEHOLDER not in kernel_source:
        raise RuntimeError("Issue #54 Kernel configuration placeholder is missing.")
    rendered_kernel = kernel_source.replace(
        CONFIG_PLACEHOLDER,
        repr(json.dumps(config, sort_keys=True)),
        1,
    )
    (args.kernel_root / KERNEL_SOURCE.name).write_text(
        rendered_kernel, encoding="utf-8"
    )
    write_json(
        args.kernel_root / "kernel-metadata.json",
        {
            "id": kernel_ref,
            "title": "Purchase Propensity Deep Sensitivity GPU",
            "code_file": KERNEL_SOURCE.name,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": False,
            "dataset_sources": [dataset_ref],
            "competition_sources": [],
            "kernel_sources": [],
        },
    )
    remote = {
        "dataset_ref": dataset_ref,
        "dataset_url": f"https://www.kaggle.com/datasets/{dataset_ref}",
        "kernel_ref": kernel_ref,
        "kernel_url": f"https://www.kaggle.com/code/{kernel_ref}",
        "git_commit": git["git.commit"],
    }
    write_json(args.data_root / "remote_refs.json", remote)
    write_json(args.kernel_root / "remote_refs.json", remote)

    print("Issue #54 Kaggle screening assets prepared")
    print(f"Dataset directory: {args.data_root}")
    print(f"Kernel directory: {args.kernel_root}")
    print(f"Dataset: {remote['dataset_url']}")
    print(f"Kernel: {remote['kernel_url']}")


if __name__ == "__main__":
    main()
