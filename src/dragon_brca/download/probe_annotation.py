"""Annotation of the 450K probes: genome position (hg38) and nearby genes (GENCODE v36).

Source: the InfiniumAnnotation manifests by Wanding Zhou
(https://zwdzwd.github.io/InfiniumAnnotation), the same file the R pipeline
uses in ``2.mapProbes.R``. Result: ``data/python/parquet/probe_annotation.parquet``,
one row per probe (485,577 rows).

The file is a gzipped TSV with a header. Columns that list several
transcripts hold ``;``-separated values, in the same order across columns::

    probeID     geneNames                       transcriptTypes         ...  distToTSS
    cg14008030  MIR6859-1;WASH7P                miRNA;unprocessed_...   ...  -1390;10744

so the i-th entry of ``geneNames``, ``transcriptTypes``, ``transcriptIDs``
and ``distToTSS`` describe the same transcript. ``genesUniq`` is the list of
distinct gene names and is not aligned with the others. We turn these five
columns into list columns, so the probe-to-promoter mapping in the notebook
can work on them directly (for example by exploding the aligned lists into one
row per probe and transcript).

``distToTSS`` is the distance from the CpG to the transcript's TSS in base
pairs, signed by the transcript's strand: negative means upstream. It becomes
``list<int32>``. Probes without a nearby gene, and the 30 probes that do not map
to hg38, have ``NA`` there, which becomes null.
"""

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
    "CpG_chrm": pa.string(),  # chr1, ..., chrX, chrY, chrM; null if unmapped
    "CpG_beg": pa.int32(),  # 0-based start of the CpG
    "CpG_end": pa.int32(),
    "probe_strand": pa.string(),  # +, -, or * if unmapped
    "probeID": pa.string(),
    "CGI": pa.string(),  # CpG island the probe lies in or near, e.g. CGI:chr1:28735-29737
    "CGIposition": pa.string(),  # Island, N_Shore, S_Shelf, ...
}


def parse(content: bytes) -> pa.Table:
    """Parse the uncompressed TSV into a table with list columns."""
    # Every column is read as text first; the list columns are split below and
    # get their element type then.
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
        # "a;b;c" -> ["a", "b", "c"]; a null stays null.
        split = pc.split_pattern(table[name], pattern=";")
        split = split.cast(pa.list_(element_type))
        table = table.set_column(table.schema.get_field_index(name), name, split)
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
    except httpx.HTTPError as error:  # the lab server is down or unreachable
        print(f"{DATASET}: {URL} failed ({error}), trying {FALLBACK_URL}")
        download_file(FALLBACK_URL, dest)
        source_url = FALLBACK_URL

    table = parse(gzip.decompress(dest.read_bytes()))
    common.write_table(table, DATASET, {"source_url": source_url, "download_date": common.today()})
    common.remove_downloads(DATASET)
