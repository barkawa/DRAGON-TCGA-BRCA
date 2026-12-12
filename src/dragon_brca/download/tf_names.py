"""Human transcription factors from Lambert et al. (2018, Cell).

Version 1.01 of the Human Transcription Factors database lists 1,639 gene
symbols, one per line with CRLF line endings and no header. The R script
``3.calculateMeanMethylation-script.R`` uses the same file. It starts with::

    AC008770.3
    AC023509.3
    ...

The output, ``data/python/parquet/tf_names.parquet``, has one column named
``tf_name`` and one row per TF."""

import pyarrow as pa
from pyarrow import csv

from dragon_brca import paths
from dragon_brca.download import common
from dragon_brca.http import download_file

DATASET = "tf_names"

FILE_NAME = "TF_names_v_1.01.txt"
URL = f"https://humantfs.ccbr.utoronto.ca/download/v_1.01/{FILE_NAME}"


def parse(content: bytes) -> pa.Table:
    """Parse the name list (one name per line) into a one-column table."""
    # PyArrow handles CRLF line endings without adding CR to the gene symbols.
    return csv.read_csv(
        pa.py_buffer(content),
        read_options=csv.ReadOptions(column_names=["tf_name"]),
        convert_options=csv.ConvertOptions(column_types={"tf_name": pa.string()}),
    )


def download() -> None:
    """Download the TF list and write it as parquet (skipped if present)."""
    parquet_file = paths.parquet_path(DATASET)
    if parquet_file.exists():
        print(f"{parquet_file} exists, nothing to do")
        return

    dest = download_file(URL, paths.downloads_dir(DATASET) / FILE_NAME)
    table = parse(dest.read_bytes())
    common.write_table(table, DATASET, {"source_url": URL, "download_date": common.today()})
    common.remove_downloads(DATASET)
