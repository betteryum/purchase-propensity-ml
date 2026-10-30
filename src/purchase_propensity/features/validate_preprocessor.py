from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from purchase_propensity.features.contract import load_feature_contract
from purchase_propensity.features.preprocessing import (
    assert_transformed_matrix,
    build_linear_preprocessor,
    split_model_inputs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit and validate the linear preprocessor on one local cutoff."
    )
    parser.add_argument("--split", required=True, choices=["train", "validation"])
    parser.add_argument("--cutoff", required=True, help="Cutoff date, YYYY-MM-DD")
    parser.add_argument(
        "--data-dir",
        default="data/processed/modeling_v1",
    )
    parser.add_argument(
        "--contract",
        default="configs/feature_contract.yaml",
    )
    return parser.parse_args()


def locate_snapshot(data_dir: Path, split: str, cutoff: str) -> Path:
    split_dir = data_dir / f"split={split}"
    candidates = sorted(split_dir.glob(f"cutoff_date={cutoff}/*.parquet"))
    if not candidates:
        candidates = sorted(split_dir.glob("**/*.parquet"))
        candidates = [path for path in candidates if cutoff in str(path)]
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Expected exactly one parquet file for split={split}, "
            f"cutoff={cutoff}; found {len(candidates)}: {candidates}"
        )
    return candidates[0]


def main() -> None:
    args = parse_args()
    contract = load_feature_contract(args.contract)
    file_path = locate_snapshot(Path(args.data_dir), args.split, args.cutoff)

    frame = pd.read_parquet(file_path)
    inputs = split_model_inputs(
        frame,
        contract,
        expected_split=args.split,
    )
    preprocessor = build_linear_preprocessor(contract)
    matrix = preprocessor.fit_transform(inputs.X)
    assert_transformed_matrix(matrix, expected_rows=len(frame))

    feature_names = preprocessor.get_feature_names_out()
    if len(feature_names) != matrix.shape[1]:
        raise ValueError("Feature-name count does not match matrix column count.")
    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Transformed feature names are not unique.")

    density = matrix.nnz / (matrix.shape[0] * matrix.shape[1])
    matrix_mib = (
        matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    ) / 2**20

    print("Preprocessing smoke test passed")
    print(f"File: {file_path}")
    print(f"Input shape: {inputs.X.shape}")
    print(f"Output shape: {matrix.shape}")
    print(f"Sparse: {sparse.issparse(matrix)}")
    print(f"Finite stored values: {np.isfinite(matrix.data).all()}")
    print(f"Density: {density:.6f}")
    print(f"Approximate sparse matrix size: {matrix_mib:.2f} MiB")
    print(f"Target positives: {int(inputs.y.sum()):,}")
    print("First 10 output features:")
    for name in feature_names[:10]:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
