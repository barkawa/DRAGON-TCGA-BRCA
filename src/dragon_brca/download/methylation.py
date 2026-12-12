"""TCGA-BRCA DNA methylation (Illumina 450K, SeSAMe beta values) from the GDC.

The output, ``data/python/parquet/methylation.parquet``, holds one row per
file and probe. Each row has the file metadata
(``gdc.FILE_METADATA_SCHEMA``), ``probe_id``, and ``beta``. The 895 files
contain 486,427 probes each, for about 435 million rows.

Each GDC file (``*.methylation_array.sesame.level3betas.txt``) is a
two-column, tab-separated text file **without a header line**::

    cg00000029	0.103123189972398
    cg00000108	0.972491584649377
    ...
    rs9839873	NA

SeSAMe marks masked probes as ``NA``, for example after failed detection
or because of poor probe design. These values become nulls and account
for about 14% of each file.
"""

import pyarrow as pa
from pyarrow import csv

from dragon_brca import gdc

DATASET = "methylation"

# The data type narrows the platform and workflow match from 2,685 files to
# 895. The notebook uses the sex_at_birth column to select the cohort.
FILTERS = {
    "op": "and",
    "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-BRCA"]}},
        {"op": "in", "content": {"field": "access", "value": ["open"]}},
        {"op": "in", "content": {"field": "state", "value": ["released"]}},
        {"op": "in", "content": {"field": "data_type", "value": ["Methylation Beta Value"]}},
        {"op": "in", "content": {"field": "platform", "value": ["Illumina Human Methylation 450"]}},
        {
            "op": "in",
            "content": {"field": "analysis.workflow_type", "value": ["SeSAMe Methylation Beta Estimation"]},
        },
    ],
}

# Preserve the beta values' 15 significant digits with float64.
SCHEMA = pa.schema(
    list(gdc.FILE_METADATA_SCHEMA)
    + [
        ("probe_id", gdc.DICT_STRING),
        ("beta", pa.float64()),
    ]
)


def parse_file(file: dict, content: bytes) -> pa.Table:
    """Parse one beta-value file into the columns of ``SCHEMA``."""
    table = csv.read_csv(
        pa.py_buffer(content),
        # No header line in the file, so we name the columns ourselves.
        read_options=csv.ReadOptions(column_names=["probe_id", "beta"]),
        parse_options=csv.ParseOptions(delimiter="\t"),
        convert_options=csv.ConvertOptions(
            column_types={"probe_id": gdc.DICT_STRING, "beta": pa.float64()},
            null_values=["NA"],
        ),
    )
    return gdc.add_file_metadata(file, table)


def download(connections: int = gdc.DEFAULT_CONNECTIONS, limit: int | None = None):
    """Query, download and convert all files (or the first ``limit`` by file_id)."""
    files = gdc.query_files(FILTERS, gdc.FILE_METADATA_FIELDS)
    print(f"{DATASET}: {len(files)} files found")
    if limit is not None:
        # query_files sorts by file_id, so the first files are always the same.
        files = files[:limit]
    return gdc.build_parquet(files, DATASET, parse_file, SCHEMA, connections)
