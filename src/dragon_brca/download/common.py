"""Shared Parquet writing and cleanup for the small datasets.

Clinical data comes from a single query. The other small datasets cache
one file each under ``data/python/downloads/<dataset>/`` and remove it after
writing ``data/python/parquet/<dataset>.parquet``."""

import datetime
import os
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from dragon_brca import paths
from dragon_brca.http import part_path


def today() -> str:
    """Today's date as YYYY-MM-DD, recorded in the parquet metadata."""
    return datetime.date.today().isoformat()


def write_table(table: pa.Table, dataset: str, metadata: dict[str, str]) -> Path:
    """Write ``table`` to ``data/python/parquet/<dataset>.parquet``.

    Replace the table's schema metadata with ``metadata``, which records
    details such as the source URL and download date. Write to a ``.part``
    file and rename it after the write completes.
    """
    parquet_file = paths.parquet_path(dataset)
    part = part_path(parquet_file)
    table = table.replace_schema_metadata(metadata)
    pq.write_table(table, part, compression="zstd")
    os.replace(part, parquet_file)
    print(f"{dataset}: wrote {table.num_rows} rows to {parquet_file}")
    return parquet_file


def remove_downloads(dataset: str) -> None:
    """Delete ``data/python/downloads/<dataset>/`` once the parquet is written."""
    shutil.rmtree(paths.downloads_dir(dataset))
