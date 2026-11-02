from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = ROOT / "configs" / "phase3_observation_windows.yaml"
DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "observation_windows_v1.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_window_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, Any]:
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    windows = tuple(int(value) for value in config["windows_days"])
    if windows != (7, 14, 30):
        raise ValueError(f"Unexpected observation windows: {windows}")
    if config["adoption_rule"]["test_policy"] != "locked":
        raise ValueError("Issue #23 requires a locked test policy.")
    return config


def source_table(config: dict[str, Any]) -> str:
    source = config["source"]
    return ".".join([source["project"], source["dataset"], source["table"]])


def sessions_table(config: dict[str, Any]) -> str:
    source = config["source"]
    return ".".join(
        [source["project"], source["dataset"], source["sessions_table"]]
    )


def download_columns(config: dict[str, Any]) -> list[str]:
    return [
        *config["identifier_columns"],
        "observation_window_days",
        config["split_column"],
        config["target"],
        *config["numeric_features"],
        *config["categorical_features"],
    ]


def validate_window_frame(
    frame: pd.DataFrame,
    config: dict[str, Any],
    *,
    expected_split: str,
    expected_cutoff: str | None = None,
) -> None:
    expected_columns = download_columns(config)
    if list(frame.columns) != expected_columns:
        raise ValueError(
            "Observation-window schema mismatch.\n"
            f"Expected: {expected_columns}\nActual: {list(frame.columns)}"
        )
    if frame.empty:
        raise ValueError("Observation-window frame is empty.")
    if set(frame[config["split_column"]].unique()) != {expected_split}:
        raise ValueError("Unexpected split values in observation-window frame.")
    if set(frame["observation_window_days"].unique()) != set(
        config["windows_days"]
    ):
        raise ValueError("A cutoff does not contain every preregistered window.")
    if expected_cutoff is not None:
        dates = pd.to_datetime(frame["cutoff_date"]).dt.date.astype(str)
        if set(dates) != {expected_cutoff}:
            raise ValueError("Unexpected cutoff values in downloaded frame.")
    keys = [*config["identifier_columns"], "observation_window_days"]
    if frame.duplicated(keys).any():
        raise ValueError("Duplicate visitor-cutoff-window rows detected.")
    if frame[config["target"]].isna().any():
        raise ValueError("Target contains missing values.")
    if set(frame[config["target"]].unique()) - {0, 1, False, True}:
        raise ValueError("Target contains values outside {0, 1}.")
    if frame[config["numeric_features"]].isna().any().any():
        raise ValueError("Numeric window features contain missing values.")
    if frame[config["categorical_features"]].isna().any().any():
        raise ValueError("Categorical window features contain missing values.")
    nonnegative = [
        "has_history",
        "sessions",
        "pageviews",
        "hits",
        "time_on_site_seconds",
        "max_pageviews_in_session",
        "bounced_sessions",
        "mobile_sessions",
        "prior_purchase_sessions",
        "prior_transactions",
        "prior_revenue",
        "days_since_last_session",
        "active_days",
        "distinct_countries",
    ]
    if (frame[nonnegative] < 0).any().any():
        raise ValueError("Observation-window count features must be nonnegative.")
    for rate in ("bounce_rate", "mobile_session_rate"):
        if not frame[rate].between(0, 1, inclusive="both").all():
            raise ValueError(f"{rate} contains values outside [0, 1].")
    counts = frame.groupby("observation_window_days", observed=True).size()
    positives = frame.groupby("observation_window_days", observed=True)[
        config["target"]
    ].sum()
    if counts.nunique() != 1 or positives.nunique() != 1:
        raise ValueError("Window variants do not share identical row/label totals.")
    nested_features = [
        "has_history",
        "sessions",
        "pageviews",
        "hits",
        "time_on_site_seconds",
        "bounced_sessions",
        "mobile_sessions",
        "prior_purchase_sessions",
        "prior_transactions",
        "prior_revenue",
        "active_days",
        "distinct_countries",
    ]
    for feature in nested_features:
        wide = frame.pivot(
            index=config["identifier_columns"],
            columns="observation_window_days",
            values=feature,
        )
        if ((wide[7] > wide[14]) | (wide[14] > wide[30])).any():
            raise ValueError(f"Nested-window monotonicity failed for {feature}.")


def load_window_split(
    split: str,
    window_days: int,
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    manifest_path: str | Path = DEFAULT_MANIFEST,
    root: str | Path = ROOT,
) -> pd.DataFrame:
    config = load_window_config(config_path)
    if split in config["locked_splits"]:
        raise ValueError(f"Refusing to load locked split: {split}")
    if split not in config["allowed_download_splits"]:
        raise ValueError(f"Split is not approved for local modeling: {split}")
    if window_days not in config["windows_days"]:
        raise ValueError(f"Unexpected window: {window_days}")

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest["protocol_version"] != config["version"]:
        raise ValueError("Manifest protocol differs from window config.")
    if manifest["source_table"] != source_table(config):
        raise ValueError("Manifest source differs from window config.")
    if manifest["sessions_table"] != sessions_table(config):
        raise ValueError("Manifest session source differs from window config.")
    records = sorted(
        [item for item in manifest["files"] if item["split"] == split],
        key=lambda item: item["cutoff_date"],
    )
    if not records:
        raise ValueError(f"No local observation-window files for split={split}.")
    expected_total = int(config["expected_split_rows_per_window"][split]) * len(
        config["windows_days"]
    )
    if sum(int(item["rows"]) for item in records) != expected_total:
        raise ValueError(f"Incomplete local observation-window split: {split}")

    root = Path(root)
    frames = []
    for record in records:
        path = root / record["relative_path"]
        if not path.exists():
            raise FileNotFoundError(path)
        if sha256_file(path) != record["sha256"]:
            raise ValueError(f"Snapshot checksum mismatch: {path}")
        frame = pd.read_parquet(path)
        validate_window_frame(
            frame,
            config,
            expected_split=split,
            expected_cutoff=record["cutoff_date"],
        )
        frames.append(frame.loc[frame["observation_window_days"] == window_days])
    result = pd.concat(frames, ignore_index=True)
    expected_rows = int(config["expected_split_rows_per_window"][split])
    expected_positives = int(
        config["expected_split_positives_per_window"][split]
    )
    if len(result) != expected_rows:
        raise ValueError(f"Window {window_days} row total failed validation.")
    if int(result[config["target"]].sum()) != expected_positives:
        raise ValueError(f"Window {window_days} positive total failed validation.")
    return result

