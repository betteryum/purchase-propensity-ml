from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from purchase_propensity.gpu.register_kaggle_run import extract_evidence, verify_bundle


def test_remote_bundle_rejects_test_split(tmp_path: Path) -> None:
    root = tmp_path / "bundle"
    root.mkdir()
    for name in [
        "phase3_ft_transformer.yaml",
        "preprocessor.json",
        "training_history.csv",
        "model_state.pt",
        "remote_refs.json",
    ]:
        (root / name).write_text("placeholder")
    (root / "validation_predictions.parquet").write_text("blocked before read")
    (root / "metrics.json").write_text(json.dumps({"probability": {}}))
    (root / "input_manifest.json").write_text(
        json.dumps({"test_included": True, "files": {"train": {}, "validation": {}}})
    )
    (root / "run_manifest.json").write_text(
        json.dumps(
            {
                "test_accessed": False,
                "execution_platform": "kaggle",
                "gpu_available": True,
                "artifact_sha256": {},
            }
        )
    )
    with pytest.raises(ValueError, match="included test"):
        verify_bundle(root)


def test_evidence_zip_never_contains_raw_train_or_validation_files(
    tmp_path: Path,
) -> None:
    archive = tmp_path / "evidence.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("validation_predictions.parquet", b"evidence")
        output.writestr("metrics.json", b"{}")
    with zipfile.ZipFile(archive) as source:
        names = set(source.namelist())
    assert "train.parquet" not in names
    assert "validation.parquet" not in names


def test_evidence_extraction_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../escaped.txt", b"unsafe")
    destination = tmp_path / "destination"
    destination.mkdir()
    with pytest.raises(ValueError, match="Unsafe evidence archive member"):
        extract_evidence(archive, destination)
