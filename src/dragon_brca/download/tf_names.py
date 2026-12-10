"""The list of human transcription factors (Lambert et al. 2018, Cell).

Source: the Human Transcription Factors database, version 1.01, the same file
the R pipeline reads in ``3.calculateMeanMethylation-script.R``. This file is
only the list of the 1,639 proteins the authors classified as TFs: one gene
symbol per line, no header, Windows line endings (CRLF), for example::

    AC008770.3
    AC023509.3
    ...

Result: ``data/python/parquet/tf_names.parquet`` with a single column
``tf_name``, one row per TF.
"""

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
    # PyArrow's CSV reader accepts \n and \r\n line endings, so the CR is
    # not part of the names.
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
