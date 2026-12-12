"""450K probe positions (hg38) and nearby genes (GENCODE v36).

The InfiniumAnnotation manifest is the same gzipped TSV that
``2.mapProbes.R`` uses. It produces one row per probe (485,577 rows) in
``data/python/parquet/probe_annotation.parquet``.
https://zwdzwd.github.io/InfiniumAnnotation

The TSV uses semicolons to separate values for multiple transcripts::

    probeID     geneNames                       transcriptTypes         ...  distToTSS
    cg14008030  MIR6859-1;WASH7P                miRNA;unprocessed_...   ...  -1390;10744

Entries at the same position in ``geneNames``, ``transcriptTypes``,
``transcriptIDs``, and ``distToTSS`` describe the same transcript. The notebook
can explode these aligned lists to get one row per probe and transcript.
``genesUniq`` holds the distinct gene names as a separate list.

``distToTSS`` stores base-pair distances from the CpG to each transcription
start site as ``list<int32>``. Negative values mark upstream positions on
either strand. Probes without a nearby gene and the 30 probes that fail to
map to hg38 have ``NA`` distances, which become nulls."""

import gzip

import httpx
import pyarrow as pa
import pyarrow.compute as pc
from pyarrow import csv

from dragon_brca import paths
from dragon_brca.download import common
from dragon_brca.http import download_file

DATASET = "probe_annotation"

FILE_NAME = "HM450.hg38.manifest.gencode.v36.tsv.gz"
URL = f"https://zhouserver.research.chop.edu/InfiniumAnnotation/20210615/HM450/{FILE_NAME}"
# The same file (identical MD5) in the project's GitHub repository, in case the
# lab server is down.
FALLBACK_URL = f"https://raw.githubusercontent.com/zhou-lab/InfiniumAnnotationV1/main/Anno/HM450/{FILE_NAME}"

# Columns with ;-separated values, and the type of one list element.
LIST_COLUMNS = {
    "genesUniq": pa.string(),
    "geneNames": pa.string(),
    "transcriptTypes": pa.string(),
    "transcriptIDs": pa.string(),
    "distToTSS": pa.int32(),
}

# Types of the plain columns. Positions fit into int32 (the longest
# chromosome has about 249 million base pairs).
PLAIN_COLUMNS = {
    "CpG_chrm": pa.string(),  # chr1, ..., chrX, chrY, chrM, or null if unmapped
    "CpG_beg": pa.int32(),  # 0-based start of the CpG
    "CpG_end": pa.int32(),
    "probe_strand": pa.string(),  # +, -, or * if unmapped
    "probeID": pa.string(),
    "CGI": pa.string(),  # CpG island the probe lies in or near, e.g. CGI:chr1:28735-29737
    "CGIposition": pa.string(),  # Island, N_Shore, S_Shelf, ...
}


def parse(content: bytes) -> pa.Table:
    """Parse the uncompressed TSV into a table with list columns."""
    # Read list columns as strings, then split and cast them below.
    column_types = {**PLAIN_COLUMNS, **{name: pa.string() for name in LIST_COLUMNS}}
    table = csv.read_csv(
        pa.py_buffer(content),
        parse_options=csv.ParseOptions(delimiter="\t"),
        convert_options=csv.ConvertOptions(
            column_types=column_types,
            null_values=["NA"],
            strings_can_be_null=True,
        ),
    )

    for name, element_type in LIST_COLUMNS.items():
        values = pc.split_pattern(table[name], pattern=";").cast(pa.list_(element_type))
        column_index = table.schema.get_field_index(name)
        table = table.set_column(column_index, name, values)
    return table


def download() -> None:
    """Download the manifest and write it as parquet (skipped if present)."""
    parquet_file = paths.parquet_path(DATASET)
    if parquet_file.exists():
        print(f"{parquet_file} exists, nothing to do")
        return

    dest = paths.downloads_dir(DATASET) / FILE_NAME
    try:
        download_file(URL, dest)
        source_url = URL
    except httpx.HTTPError as error:
        print(f"{DATASET}: {URL} failed ({error}), trying {FALLBACK_URL}")
        download_file(FALLBACK_URL, dest)
        source_url = FALLBACK_URL

    table = parse(gzip.decompress(dest.read_bytes()))
    common.write_table(table, DATASET, {"source_url": source_url, "download_date": common.today()})
    common.remove_downloads(DATASET)
