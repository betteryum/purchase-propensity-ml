from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from google.cloud import bigquery

from purchase_propensity.features.contract import FeatureContract, load_feature_contract


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONTRACT = ROOT / "configs" / "feature_contract.yaml"
DEFAULT_SQL = ROOT / "sql" / "06_select_model_input.sql"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "modeling_v1"
DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "modeling_v1.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_cutoffs(
    client: bigquery.Client,
    contract: FeatureContract,
    split: str,
) -> list[date]:
    sql = f"""
    SELECT DISTINCT cutoff_date
    FROM `{contract.full_table_name}`
    WHERE data_split = @data_split
    ORDER BY cutoff_date
    """
    config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("data_split", "STRING", split)
        ]
    )
    rows = client.query(sql, job_config=config).result()
    return [row.cutoff_date for row in rows]


def download_cutoff(
    client: bigquery.Client,
    contract: FeatureContract,
    query: str,
    split: str,
    cutoff: date,
    output_root: Path,
    overwrite: bool,
) -> dict[str, Any]:
    destination = (
        output_root
        / f"split={split}"
        / f"cutoff_date={cutoff.isoformat()}"
        / "part-000.parquet"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing snapshot: {destination}. "
            "Use --overwrite only after confirming the source version."
        )

    config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("data_split", "STRING", split),
            bigquery.ScalarQueryParameter("cutoff_date", "DATE", cutoff),
        ]
    )
    query_job = client.query(query, job_config=config)
    # BigQuery DATE defaults to the Google-specific pandas `dbdate` extension
    # dtype. Persist a standard datetime64 representation so the Parquet file
    # can be read without requiring dtype-registration side effects.
    frame = query_job.result().to_dataframe(
        create_bqstorage_client=False,
        date_dtype=None,
    )

    expected_columns = list(contract.download_columns)
    if list(frame.columns) != expected_columns:
        raise ValueError(
            "Downloaded schema does not match the feature contract.\n"
            f"Expected: {expected_columns}\n"
            f"Actual:   {list(frame.columns)}"
        )

    if frame.empty:
        raise ValueError(f"Downloaded zero rows for {split=} and {cutoff=}")
    if not pd.api.types.is_datetime64_any_dtype(frame["cutoff_date"]):
        raise TypeError(
            "cutoff_date must use a standard pandas datetime64 dtype before "
            "the local Parquet snapshot is written"
        )
    if set(frame[contract.split_column].dropna().unique()) != {split}:
        raise ValueError("Downloaded rows contain an unexpected split")
    if set(frame[contract.target].dropna().unique()) - {0, 1}:
        raise ValueError("Target contains values outside {0, 1}")
    if frame.duplicated(list(contract.identifier_columns)).any():
        raise ValueError("Duplicate visitor-cutoff keys detected")

    temporary = destination.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(destination)

    return {
        "split": split,
        "cutoff_date": cutoff.isoformat(),
        "rows": int(len(frame)),
        "positives": int(frame[contract.target].sum()),
        "positive_rate": float(frame[contract.target].mean()),
        "columns": len(frame.columns),
        "bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "relative_path": str(destination.relative_to(ROOT)),
        "bigquery_job_id": query_job.job_id,
        "total_bytes_processed": int(query_job.total_bytes_processed or 0),
    }


def write_manifest(
    path: Path,
    contract: FeatureContract,
    client: bigquery.Client,
    files: list[dict[str, Any]],
) -> None:
    table = client.get_table(contract.full_table_name)
    source_modified = table.modified.isoformat() if table.modified else None

    existing_files: list[dict[str, Any]] = []
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("source_table") != contract.full_table_name:
            raise ValueError("Existing manifest references a different source table")
        if existing.get("source_modified") != source_modified:
            raise ValueError(
                "The BigQuery source changed after the existing local snapshot "
                "was created. Start a new snapshot instead of mixing versions."
            )
        existing_files = existing.get("files", [])

    merged = {
        (item["split"], item["cutoff_date"]): item for item in existing_files
    }
    merged.update({(item["split"], item["cutoff_date"]): item for item in files})
    all_files = sorted(
        merged.values(), key=lambda item: (item["split"], item["cutoff_date"])
    )

    payload = {
        "contract_version": contract.version,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_table": contract.full_table_name,
        "source_modified": source_modified,
        "source_rows": table.num_rows,
        "source_bytes": table.num_bytes,
        "downloaded_splits": sorted({item["split"] for item in all_files}),
        "total_downloaded_rows": sum(item["rows"] for item in all_files),
        "total_downloaded_positives": sum(
            item["positives"] for item in all_files
        ),
        "files": all_files,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download point-in-time-safe model inputs by cutoff."
    )
    parser.add_argument(
        "--split",
        required=True,
        choices=["train", "validation", "test"],
    )
    parser.add_argument(
        "--cutoff",
        help="One ISO date for a smoke test. Omit to download every cutoff.",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Explicitly unlock the test split after model selection.",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    parser.add_argument("--sql", type=Path, default=DEFAULT_SQL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    contract = load_feature_contract(args.contract)

    if args.split in contract.locked_splits:
        if args.split != "test" or not args.allow_test:
            raise ValueError(
                f"Split {args.split!r} is locked by the feature contract. "
                "Test requires --allow-test after model selection; purged data "
                "must never be downloaded for modeling."
            )

    client = bigquery.Client(project=contract.source["project"])
    table = client.get_table(contract.full_table_name)
    actual_source_columns = {field.name for field in table.schema}
    expected_source_columns = set(contract.source_columns)
    if actual_source_columns != expected_source_columns:
        raise ValueError(
            "BigQuery source schema does not match the feature contract.\n"
            f"Missing: {sorted(expected_source_columns - actual_source_columns)}\n"
            f"Unexpected: {sorted(actual_source_columns - expected_source_columns)}"
        )
    if table.num_rows != contract.source["expected_rows"]:
        raise ValueError(
            f"BigQuery row count changed: {table.num_rows} != "
            f"{contract.source['expected_rows']}"
        )
    query = args.sql.read_text(encoding="utf-8")

    if args.cutoff:
        cutoffs = [date.fromisoformat(args.cutoff)]
    else:
        cutoffs = list_cutoffs(client, contract, args.split)

    records = []
    for cutoff in cutoffs:
        print(f"Downloading split={args.split} cutoff={cutoff} ...")
        record = download_cutoff(
            client=client,
            contract=contract,
            query=query,
            split=args.split,
            cutoff=cutoff,
            output_root=args.output,
            overwrite=args.overwrite,
        )
        records.append(record)
        print(
            f"  rows={record['rows']:,} positives={record['positives']:,} "
            f"size={record['bytes'] / 1024**2:.2f} MiB"
        )

    write_manifest(args.manifest, contract, client, records)
    print(f"Manifest written to {args.manifest}")


if __name__ == "__main__":
    main()

