from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from google.cloud import bigquery

from purchase_propensity.data.observation_windows import (
    DEFAULT_CONFIG,
    download_columns,
    load_window_config,
    sessions_table,
    source_table,
    validate_window_frame,
)
from purchase_propensity.project_paths import project_root

ROOT = project_root()
DEFAULT_SQL = ROOT / "sql" / "10_select_observation_window_input.sql"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "observation_windows_v1"
DEFAULT_MANIFEST = ROOT / "data" / "manifests" / "observation_windows_v1.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Issue #23 symmetric window inputs by cutoff."
    )
    parser.add_argument("--split", required=True, choices=["train", "validation"])
    parser.add_argument("--cutoff", help="One ISO cutoff for a smoke test.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--sql", type=Path, default=DEFAULT_SQL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    return parser.parse_args()


def list_cutoffs(client: bigquery.Client, table: str, split: str) -> list[date]:
    query = f"""
    SELECT DISTINCT cutoff_date
    FROM `{table}`
    WHERE data_split = @data_split
    ORDER BY cutoff_date
    """
    job_config = bigquery.QueryJobConfig(
        query_parameters=[bigquery.ScalarQueryParameter("data_split", "STRING", split)]
    )
    return [
        row.cutoff_date for row in client.query(query, job_config=job_config).result()
    ]


def download_one(
    client: bigquery.Client,
    query: str,
    config: dict[str, Any],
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
        raise FileExistsError(f"Refusing to overwrite {destination}")
    job_config = bigquery.QueryJobConfig(
        query_parameters=[
            bigquery.ScalarQueryParameter("data_split", "STRING", split),
            bigquery.ScalarQueryParameter("cutoff_date", "DATE", cutoff),
        ]
    )
    job = client.query(query, job_config=job_config)
    frame = job.result().to_dataframe(
        create_bqstorage_client=False,
        date_dtype=None,
    )
    if list(frame.columns) != download_columns(config):
        raise ValueError("Downloaded columns differ from Issue #23 config.")
    validate_window_frame(
        frame,
        config,
        expected_split=split,
        expected_cutoff=cutoff.isoformat(),
    )
    temporary = destination.with_suffix(".parquet.tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(destination)
    by_window = {
        str(int(window)): {
            "rows": len(group),
            "positives": int(group[config["target"]].sum()),
        }
        for window, group in frame.groupby("observation_window_days", observed=True)
    }
    return {
        "split": split,
        "cutoff_date": cutoff.isoformat(),
        "rows": len(frame),
        "positives": int(frame[config["target"]].sum()),
        "by_window": by_window,
        "columns": len(frame.columns),
        "bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
        "relative_path": destination.relative_to(ROOT).as_posix(),
        "bigquery_job_id": job.job_id,
        "total_bytes_processed": int(job.total_bytes_processed or 0),
    }


def write_manifest(
    path: Path,
    config: dict[str, Any],
    spine: bigquery.Table,
    sessions: bigquery.Table,
    new_records: list[dict[str, Any]],
) -> None:
    spine_modified = spine.modified.isoformat() if spine.modified else None
    sessions_modified = sessions.modified.isoformat() if sessions.modified else None
    modified = f"spine={spine_modified}|sessions={sessions_modified}"
    existing_records: list[dict[str, Any]] = []
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing["source_table"] != source_table(config):
            raise ValueError("Existing manifest uses another source table.")
        if existing["sessions_table"] != sessions_table(config):
            raise ValueError("Existing manifest uses another session table.")
        if existing["source_modified"] != modified:
            raise ValueError(
                "A BigQuery source table changed. Remove the old local snapshot "
                "only after explicitly starting a new dataset version."
            )
        existing_records = list(existing["files"])
    merged = {(item["split"], item["cutoff_date"]): item for item in existing_records}
    merged.update({(item["split"], item["cutoff_date"]): item for item in new_records})
    records = sorted(
        merged.values(), key=lambda item: (item["split"], item["cutoff_date"])
    )
    payload = {
        "protocol_version": config["version"],
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source_table": source_table(config),
        "sessions_table": sessions_table(config),
        "source_modified": modified,
        "source_rows": int(spine.num_rows),
        "source_bytes": int(spine.num_bytes),
        "sessions_rows": int(sessions.num_rows),
        "sessions_bytes": int(sessions.num_bytes),
        "downloaded_splits": sorted({item["split"] for item in records}),
        "total_downloaded_rows": sum(item["rows"] for item in records),
        "total_downloaded_positives": sum(item["positives"] for item in records),
        "files": records,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    args = parse_args()
    config = load_window_config(args.config)
    if args.split in config["locked_splits"]:
        raise ValueError(f"Split {args.split!r} remains locked.")
    client = bigquery.Client(project=config["source"]["project"])
    table_name = source_table(config)
    spine = client.get_table(table_name)
    sessions = client.get_table(sessions_table(config))
    if int(spine.num_rows) != int(config["source"]["expected_rows"]):
        raise ValueError("BigQuery modeling spine row count changed.")
    if len(spine.schema) != int(config["source"]["expected_columns"]):
        raise ValueError("BigQuery modeling spine schema width changed.")
    if int(sessions.num_rows) != int(config["source"]["expected_sessions_rows"]):
        raise ValueError("BigQuery session source row count changed.")
    query = args.sql.read_text(encoding="utf-8")
    cutoffs = (
        [date.fromisoformat(args.cutoff)]
        if args.cutoff
        else list_cutoffs(client, table_name, args.split)
    )
    records = []
    for cutoff in cutoffs:
        print(f"Downloading split={args.split} cutoff={cutoff} ...")
        record = download_one(
            client, query, config, args.split, cutoff, args.output, args.overwrite
        )
        records.append(record)
        print(
            f"  rows={record['rows']:,} "
            f"positives={record['positives']:,} "
            f"size={record['bytes'] / 1024**2:.2f} MiB"
        )
    write_manifest(args.manifest, config, spine, sessions, records)
    print(f"Manifest written to {args.manifest}")


if __name__ == "__main__":
    main()
