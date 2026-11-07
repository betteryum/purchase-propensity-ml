from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")
EVIDENCE_ROOT = WORK_ROOT / "issue54_screening_evidence"
EMBEDDED_CONFIG_JSON = "__ISSUE54_CONFIG_JSON__"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")


def canonical_object_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def locate_one(pattern: str) -> Path:
    matches = list(INPUT_ROOT.glob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected one Kaggle input for {pattern}; found {matches}")
    return matches[0]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TabularPreprocessor:
    def __init__(self, numeric: list[str], categorical: list[str]) -> None:
        self.numeric = numeric
        self.categorical = categorical

    def fit(self, frame: pd.DataFrame) -> TabularPreprocessor:
        numeric = frame[self.numeric].apply(pd.to_numeric, errors="coerce")
        self.medians = numeric.median().astype(float)
        filled = numeric.fillna(self.medians)
        self.means = filled.mean().astype(float)
        stds = filled.std(ddof=0).astype(float)
        self.stds = stds.where(stds > 0, 1.0)
        self.vocabularies: dict[str, dict[str, int]] = {}
        for column in self.categorical:
            values = frame[column].astype("string").fillna("__MISSING__")
            categories = sorted(values.unique().astype(str).tolist())
            self.vocabularies[column] = {
                value: index + 1 for index, value in enumerate(categories)
            }
        return self

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.vocabularies[column]) + 1 for column in self.categorical]

    def transform(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        numeric = frame[self.numeric].apply(pd.to_numeric, errors="coerce")
        x_num = ((numeric.fillna(self.medians) - self.means) / self.stds).to_numpy(
            dtype="float32"
        )
        x_cat = np.empty((len(frame), len(self.categorical)), dtype="int64")
        for index, column in enumerate(self.categorical):
            values = frame[column].astype("string").fillna("__MISSING__").astype(str)
            x_cat[:, index] = (
                values.map(self.vocabularies[column]).fillna(0).to_numpy(dtype="int64")
            )
        return x_num, x_cat

    def to_dict(self) -> dict[str, Any]:
        return {
            "numeric_features": self.numeric,
            "categorical_features": self.categorical,
            "numeric_medians": self.medians.to_dict(),
            "numeric_means": self.means.to_dict(),
            "numeric_stds": self.stds.to_dict(),
            "categorical_vocabularies": self.vocabularies,
            "categorical_cardinalities": self.cardinalities,
            "unknown_category_index": 0,
        }


def install_model_package() -> str:
    wheel = locate_one("**/rtdl_revisiting_models-0.0.2-*.whl")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-index", str(wheel)],
        check=True,
    )
    from importlib.metadata import version

    return version("rtdl_revisiting_models")


class TabularResNet(torch.nn.Module):
    def __init__(
        self, spec: dict[str, Any], cardinalities: list[int], n_num: int
    ) -> None:
        super().__init__()
        from rtdl_revisiting_models import ResNet

        architecture = spec["architecture"]
        self.cardinalities = cardinalities
        d_in = n_num + sum(cardinalities)
        self.backbone = ResNet(
            d_in=d_in,
            d_out=1,
            n_blocks=int(architecture["n_blocks"]),
            d_block=int(architecture["d_block"]),
            d_hidden=None,
            d_hidden_multiplier=float(architecture["d_hidden_multiplier"]),
            dropout1=float(architecture["dropout1"]),
            dropout2=float(architecture["dropout2"]),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        encoded = [
            torch.nn.functional.one_hot(x_cat[:, index], cardinality).to(x_num.dtype)
            for index, cardinality in enumerate(self.cardinalities)
        ]
        return self.backbone(torch.cat([x_num, *encoded], dim=1))


def build_model(
    spec: dict[str, Any], cardinalities: list[int], n_num: int
) -> torch.nn.Module:
    if spec["family"] == "tabular_resnet":
        return TabularResNet(spec, cardinalities, n_num)
    if spec["family"] != "ft_transformer":
        raise ValueError(f"Unsupported family: {spec['family']}")
    from rtdl_revisiting_models import FTTransformer

    architecture = spec["architecture"]
    return FTTransformer(
        n_cont_features=n_num,
        cat_cardinalities=cardinalities,
        d_out=1,
        n_blocks=int(architecture["n_blocks"]),
        d_block=int(architecture["d_block"]),
        attention_n_heads=int(architecture["attention_n_heads"]),
        attention_dropout=float(architecture["attention_dropout"]),
        ffn_d_hidden=None,
        ffn_d_hidden_multiplier=float(architecture["ffn_d_hidden_multiplier"]),
        ffn_dropout=float(architecture["ffn_dropout"]),
        residual_dropout=float(architecture["residual_dropout"]),
    )


def parameter_groups(model: torch.nn.Module) -> Any:
    maker = getattr(model, "make_parameter_groups", None)
    return maker() if maker is not None else model.parameters()


def tensor_loader(
    x_num: np.ndarray,
    x_cat: np.ndarray,
    y: np.ndarray,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(x_num),
        torch.from_numpy(x_cat),
        torch.from_numpy(y.astype("float32")),
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        generator=generator if shuffle else None,
        persistent_workers=num_workers > 0,
    )


@torch.no_grad()
def predict_scores(
    model: torch.nn.Module,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
) -> np.ndarray:
    loader = tensor_loader(
        x_num,
        x_cat,
        np.zeros(len(x_num), dtype="float32"),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        seed=seed,
    )
    model.eval()
    output = []
    for numeric, categorical, _ in loader:
        logits = model(
            numeric.to(device, non_blocking=True),
            categorical.to(device, non_blocking=True),
        ).squeeze(-1)
        output.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(output).astype("float64")


def train_epochs(
    model: torch.nn.Module,
    x_num: np.ndarray,
    x_cat: np.ndarray,
    y: np.ndarray,
    *,
    spec: dict[str, Any],
    config: dict[str, Any],
    epochs: int,
    device: torch.device,
    validation: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> tuple[list[dict[str, Any]], int]:
    training = config["training"]
    temporal = config["temporal_selection"]
    seed = int(spec["seed"])
    loader = tensor_loader(
        x_num,
        x_cat,
        y,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        num_workers=int(training["num_workers"]),
        seed=seed,
    )
    optimizer = torch.optim.AdamW(
        parameter_groups(model),
        lr=float(training["learning_rate"]),
        weight_decay=float(spec["weight_decay"]),
    )
    loss_function = torch.nn.BCEWithLogitsLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=bool(training["mixed_precision"]))
    history: list[dict[str, Any]] = []
    best_epoch, best_ap, stale = 1, -np.inf, 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        loss_sum, row_count = 0.0, 0
        for numeric, categorical, target in loader:
            numeric = numeric.to(device, non_blocking=True)
            categorical = categorical.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=bool(training["mixed_precision"])):
                logits = model(numeric, categorical).squeeze(-1)
                loss = loss_function(logits, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_sum += float(loss.detach().cpu()) * len(target)
            row_count += len(target)

        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": loss_sum / row_count,
            "epoch_seconds": time.perf_counter() - started,
        }
        if validation is not None:
            val_num, val_cat, val_y = validation
            scores = predict_scores(
                model,
                val_num,
                val_cat,
                batch_size=int(training["inference_batch_size"]),
                num_workers=int(training["num_workers"]),
                seed=seed,
                device=device,
            )
            ap = float(average_precision_score(val_y, scores))
            row["inner_validation_average_precision"] = ap
            if ap > best_ap + float(temporal["min_delta"]):
                best_ap, best_epoch, stale = ap, epoch, 0
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
            else:
                stale += 1
        history.append(row)
        print({"candidate": spec["candidate_id"], **row}, flush=True)
        if validation is not None and stale >= int(temporal["patience"]):
            break

    if validation is not None:
        if best_state is None:
            raise RuntimeError("Inner validation did not produce a model state.")
        model.load_state_dict(best_state)
    return history, best_epoch


def probability_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "average_precision": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "log_loss": float(log_loss(y, scores, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y, scores)),
    }


def weekly_top_one_percent(frame: pd.DataFrame) -> dict[str, Any]:
    rows = []
    for cutoff, group in frame.groupby("cutoff_date", sort=True):
        work = group.assign(
            tie=pd.util.hash_pandas_object(
                group["visitor_id"].astype("string"), index=False
            ).to_numpy()
        ).sort_values(["score", "tie"], ascending=[False, True], kind="stable")
        selected_count = max(1, math.ceil(len(work) * 0.01))
        selected = work.iloc[:selected_count]
        positives = int(work["target"].sum())
        precision = float(selected["target"].mean())
        prevalence = float(work["target"].mean())
        rows.append(
            {
                "cutoff_date": pd.Timestamp(cutoff).date().isoformat(),
                "rows": len(work),
                "positives": positives,
                "selected_count": selected_count,
                "precision": precision,
                "recall": float(selected["target"].sum() / positives),
                "lift": float(precision / prevalence),
            }
        )
    return {
        "by_cutoff": rows,
        "minimum_lift": float(min(row["lift"] for row in rows)),
        "maximum_lift": float(max(row["lift"] for row in rows)),
    }


def run_candidate(
    spec: dict[str, Any],
    config: dict[str, Any],
    preprocessor_inner: TabularPreprocessor,
    preprocessor_full: TabularPreprocessor,
    arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    validation_metadata: pd.DataFrame,
    temporal_metadata: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    seed = int(spec["seed"])
    set_seed(seed)
    fit_num, fit_cat, fit_y = arrays["inner_fit"]
    stop_num, stop_cat, stop_y = arrays["inner_stop"]
    model = build_model(spec, preprocessor_inner.cardinalities, fit_num.shape[1]).to(
        device
    )
    selection_history, selected_epochs = train_epochs(
        model,
        fit_num,
        fit_cat,
        fit_y,
        spec=spec,
        config=config,
        epochs=int(config["temporal_selection"]["max_epochs"]),
        device=device,
        validation=(stop_num, stop_cat, stop_y),
    )
    del model
    torch.cuda.empty_cache()

    train_num, train_cat, train_y = arrays["full_train"]
    validation_num, validation_cat, validation_y = arrays["validation"]
    set_seed(seed)
    final_model = build_model(
        spec, preprocessor_full.cardinalities, train_num.shape[1]
    ).to(device)
    refit_history, _ = train_epochs(
        final_model,
        train_num,
        train_cat,
        train_y,
        spec=spec,
        config=config,
        epochs=selected_epochs,
        device=device,
        validation=None,
    )
    scores = predict_scores(
        final_model,
        validation_num,
        validation_cat,
        batch_size=int(config["training"]["inference_batch_size"]),
        num_workers=int(config["training"]["num_workers"]),
        seed=seed,
        device=device,
    )

    candidate_root = EVIDENCE_ROOT / spec["candidate_id"]
    candidate_root.mkdir(parents=True, exist_ok=True)
    predictions = validation_metadata.copy()
    predictions["target"] = validation_y.astype("int8")
    predictions["score"] = scores
    predictions.to_parquet(
        candidate_root / "validation_predictions.parquet",
        index=False,
        compression="zstd",
    )
    metrics = {
        "candidate_id": spec["candidate_id"],
        "family": spec["family"],
        "variant": spec["variant"],
        "seed": seed,
        "selected_epochs": int(selected_epochs),
        "validation_rows": len(validation_y),
        "validation_positives": int(validation_y.sum()),
        "probability": probability_metrics(validation_y, scores),
        "top_one_percent": weekly_top_one_percent(predictions),
        "temporal_selection": temporal_metadata,
    }
    write_json(candidate_root / "metrics.json", metrics)
    pd.DataFrame(
        [{"stage": "selection", **row} for row in selection_history]
        + [{"stage": "full_refit", **row} for row in refit_history]
    ).to_csv(candidate_root / "training_history.csv", index=False)
    torch.save(
        {
            "candidate_spec": spec,
            "state_dict": {
                key: value.detach().cpu()
                for key, value in final_model.state_dict().items()
            },
            "cardinalities": preprocessor_full.cardinalities,
            "numeric_feature_count": train_num.shape[1],
        },
        candidate_root / "model_state.pt",
    )
    del final_model, predictions, scores
    torch.cuda.empty_cache()
    gc.collect()
    return metrics


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Issue #54 requires a Kaggle GPU accelerator.")
    EVIDENCE_ROOT.mkdir(parents=True, exist_ok=True)
    package_version = install_model_package()
    manifest_path = locate_one("**/input_manifest.json")
    input_root = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if EMBEDDED_CONFIG_JSON == "__ISSUE54_CONFIG_JSON__":
        raise RuntimeError("Kernel source was not rendered with the committed config.")
    config = json.loads(EMBEDDED_CONFIG_JSON)
    if canonical_object_sha256(config) != manifest["experiment_config_sha256"]:
        raise RuntimeError(
            "Embedded experiment config does not match the input manifest."
        )
    if manifest["test_included"] or set(manifest["files"]) != {"train", "validation"}:
        raise RuntimeError("Refusing an input package containing locked splits.")
    for split, evidence in manifest["files"].items():
        if sha256(input_root / evidence["path"]) != evidence["sha256"]:
            raise RuntimeError(f"Input hash mismatch: {split}")

    train = pd.read_parquet(input_root / manifest["files"]["train"]["path"])
    validation = pd.read_parquet(input_root / manifest["files"]["validation"]["path"])
    if set(train["data_split"].unique()) != {"train"}:
        raise RuntimeError("Unexpected train split values.")
    if set(validation["data_split"].unique()) != {"validation"}:
        raise RuntimeError("Unexpected validation split values.")

    numeric = manifest["numeric_features"]
    categorical = manifest["categorical_features"]
    target = manifest["target"]
    cutoffs = sorted(pd.to_datetime(train["cutoff_date"]).dt.normalize().unique())
    temporal = config["temporal_selection"]
    stop_count = int(temporal["early_stopping_cutoffs"])
    purge_count = int(temporal["purge_cutoffs"])
    stop_cutoffs = cutoffs[-stop_count:]
    purge_index = -(stop_count + purge_count)
    purge_cutoffs = cutoffs[purge_index:-stop_count]
    fit_cutoffs = cutoffs[:purge_index]
    train_dates = pd.to_datetime(train["cutoff_date"]).dt.normalize()
    fit_frame = train[train_dates.isin(fit_cutoffs)].reset_index(drop=True)
    stop_frame = train[train_dates.isin(stop_cutoffs)].reset_index(drop=True)

    inner_preprocessor = TabularPreprocessor(numeric, categorical).fit(fit_frame)
    full_preprocessor = TabularPreprocessor(numeric, categorical).fit(train)
    fit_num, fit_cat = inner_preprocessor.transform(fit_frame)
    stop_num, stop_cat = inner_preprocessor.transform(stop_frame)
    train_num, train_cat = full_preprocessor.transform(train)
    validation_num, validation_cat = full_preprocessor.transform(validation)
    arrays = {
        "inner_fit": (
            fit_num,
            fit_cat,
            fit_frame[target].to_numpy(dtype="float32"),
        ),
        "inner_stop": (
            stop_num,
            stop_cat,
            stop_frame[target].to_numpy(dtype="float32"),
        ),
        "full_train": (
            train_num,
            train_cat,
            train[target].to_numpy(dtype="float32"),
        ),
        "validation": (
            validation_num,
            validation_cat,
            validation[target].to_numpy(dtype="int8"),
        ),
    }
    validation_metadata = validation[["visitor_id", "cutoff_date", "data_split"]].copy()
    temporal_metadata = {
        "fit_first_cutoff": pd.Timestamp(fit_cutoffs[0]).date().isoformat(),
        "fit_last_cutoff": pd.Timestamp(fit_cutoffs[-1]).date().isoformat(),
        "purged_cutoffs": [
            pd.Timestamp(value).date().isoformat() for value in purge_cutoffs
        ],
        "early_stopping_cutoffs": [
            pd.Timestamp(value).date().isoformat() for value in stop_cutoffs
        ],
    }
    write_json(EVIDENCE_ROOT / "preprocessor.json", full_preprocessor.to_dict())

    device = torch.device("cuda")
    candidate_metrics = []
    for spec in config["candidates"]:
        print(f"Starting {spec['candidate_id']}", flush=True)
        candidate_metrics.append(
            run_candidate(
                spec,
                config,
                inner_preprocessor,
                full_preprocessor,
                arrays,
                validation_metadata,
                temporal_metadata,
                device,
            )
        )

    write_json(EVIDENCE_ROOT / "candidate_metrics.json", candidate_metrics)
    shutil.copy2(manifest_path, EVIDENCE_ROOT / "input_manifest.json")
    (EVIDENCE_ROOT / "phase3_deep_sensitivity.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8",
    )
    shutil.copy2(input_root / "remote_refs.json", EVIDENCE_ROOT / "remote_refs.json")
    artifact_hashes = {
        path.relative_to(EVIDENCE_ROOT).as_posix(): sha256(path)
        for path in EVIDENCE_ROOT.rglob("*")
        if path.is_file()
    }
    run_manifest = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "issue": 54,
        "protocol_version": config["version"],
        "git_commit": manifest["git_commit"],
        "test_accessed": False,
        "execution_platform": "kaggle",
        "gpu_available": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "rtdl_revisiting_models_version": package_version,
        "kaggle_kernel_run_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "unknown"),
        "candidate_ids": [spec["candidate_id"] for spec in config["candidates"]],
        "artifact_sha256": artifact_hashes,
        "remote_refs": json.loads((input_root / "remote_refs.json").read_text()),
    }
    write_json(EVIDENCE_ROOT / "run_manifest.json", run_manifest)
    archive = shutil.make_archive(
        str(WORK_ROOT / "issue54_screening_evidence"), "zip", EVIDENCE_ROOT
    )
    print("Issue #54 Kaggle screening completed")
    print(json.dumps(candidate_metrics, indent=2))
    print(f"Evidence bundle: {archive}")


if __name__ == "__main__":
    main()
