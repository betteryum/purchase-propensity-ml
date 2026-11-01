from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from purchase_propensity.data.local_snapshot import DEFAULT_MANIFEST, load_local_split
from purchase_propensity.features.contract import FeatureContract, load_feature_contract


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_TABLE = ROOT / "reports" / "data_quality" / "feature_quality_train.csv"
DEFAULT_TIME_AUDIT = (
    ROOT / "reports" / "data_quality" / "time_on_site_audit_train.json"
)


def _json_number(value: Any) -> float | int | None:
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer, int)):
        return int(value)
    return float(value)


def feature_quality_table(
    frame: pd.DataFrame,
    contract: FeatureContract,
    *,
    rare_threshold: int,
) -> pd.DataFrame:
    """Profile predictors using training rows only.

    The audit is deliberately target-free: zero variance and category support
    are data properties, not supervised feature-selection decisions.
    """

    rows: list[dict[str, Any]] = []
    numeric = set(contract.numeric_features)
    for feature in contract.model_features:
        values = frame[feature]
        non_missing = values.dropna()
        counts = non_missing.value_counts(dropna=False)
        record: dict[str, Any] = {
            "feature": feature,
            "feature_type": "numeric" if feature in numeric else "categorical",
            "rows": int(len(values)),
            "missing_count": int(values.isna().sum()),
            "missing_rate": float(values.isna().mean()),
            "unique_non_null": int(non_missing.nunique()),
            "is_zero_variance": bool(non_missing.nunique() <= 1),
            "most_frequent_count": int(counts.iloc[0]) if len(counts) else 0,
            "most_frequent_rate": (
                float(counts.iloc[0] / len(values)) if len(counts) else 0.0
            ),
            "rare_level_count": None,
            "rows_in_rare_levels": None,
            "rare_row_rate": None,
            "minimum": None,
            "q01": None,
            "median": None,
            "q99": None,
            "maximum": None,
        }
        if feature in numeric:
            quantiles = non_missing.quantile([0.01, 0.5, 0.99])
            record.update(
                {
                    "minimum": _json_number(non_missing.min()),
                    "q01": _json_number(quantiles.loc[0.01]),
                    "median": _json_number(quantiles.loc[0.5]),
                    "q99": _json_number(quantiles.loc[0.99]),
                    "maximum": _json_number(non_missing.max()),
                }
            )
        else:
            rare = counts[counts < rare_threshold]
            record.update(
                {
                    "rare_level_count": int(len(rare)),
                    "rows_in_rare_levels": int(rare.sum()),
                    "rare_row_rate": float(rare.sum() / len(values)),
                }
            )
        rows.append(record)
    return pd.DataFrame(rows)


def time_on_site_audit(frame: pd.DataFrame, target: str) -> dict[str, Any]:
    feature = "time_on_site_seconds_30d"
    values = frame[feature].astype("float64")
    quantile_levels = [0.0, 0.5, 0.9, 0.99, 0.999, 1.0]

    def describe(series: pd.Series) -> dict[str, Any]:
        quantiles = series.quantile(quantile_levels)
        return {
            "rows": int(len(series)),
            "zero_count": int(series.eq(0).sum()),
            "zero_rate": float(series.eq(0).mean()),
            "negative_count": int(series.lt(0).sum()),
            "minimum": float(series.min()),
            "mean": float(series.mean()),
            "maximum": float(series.max()),
            "quantiles": {
                str(level): float(quantiles.loc[level])
                for level in quantile_levels
            },
        }

    correlations = frame[
        [feature, "hits_30d", "pageviews_30d", "sessions_30d"]
    ].corr(method="spearman")[feature]
    return {
        "feature": feature,
        "source_definition": "sum of session totals.timeOnSite over 30 days",
        "known_provenance_caveat": (
            "session staging used IFNULL(totals.timeOnSite, 0), so aggregate "
            "zero cannot distinguish measured zero from source NULL"
        ),
        "all_train": describe(values),
        "negative_class": describe(values[frame[target] == 0]),
        "positive_class": describe(values[frame[target] == 1]),
        "spearman_correlations": {
            key: float(value) for key, value in correlations.items()
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit Phase 3 feature quality.")
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--rare-threshold", type=int, default=500)
    parser.add_argument("--table-output", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--time-output", type=Path, default=DEFAULT_TIME_AUDIT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = load_feature_contract(args.contract)
    train = load_local_split(
        "train",
        contract,
        columns=contract.download_columns,
        manifest_path=args.manifest,
    )
    quality = feature_quality_table(
        train, contract, rare_threshold=args.rare_threshold
    )
    time_audit = time_on_site_audit(train, contract.target)
    args.table_output.parent.mkdir(parents=True, exist_ok=True)
    quality.to_csv(args.table_output, index=False)
    args.time_output.write_text(
        json.dumps(time_audit, indent=2, sort_keys=True), encoding="utf-8"
    )

    constants = quality.loc[quality["is_zero_variance"], "feature"].tolist()
    print("Feature-quality audit completed")
    print(f"Train rows: {len(train):,}")
    print(f"Zero-variance features: {constants}")
    print(
        "time_on_site zero rate: "
        f"{time_audit['all_train']['zero_rate']:.6f}"
    )
    print(f"Feature table: {args.table_output}")
    print(f"Time-on-site audit: {args.time_output}")


if __name__ == "__main__":
    main()
