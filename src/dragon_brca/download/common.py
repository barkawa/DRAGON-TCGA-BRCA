"""Helpers shared by the small datasets (clinical, probe annotation, TF names, subtypes).

Each small dataset is a single file (or a single query) of at most a few
megabytes. It is downloaded to ``data/python/downloads/<dataset>/``, parsed
into one PyArrow table and written to ``data/python/parquet/<dataset>.parquet``.
The download is deleted afterwards, as for the GDC datasets.
"""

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

    ``metadata`` is stored as parquet key-value metadata (for example the
    source URL and the download date), so the file records where it came
    from. It replaces any metadata the table already has. The table is
    written to a ``.part`` file first and renamed when complete, so a
    parquet file with the final name is always complete.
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
