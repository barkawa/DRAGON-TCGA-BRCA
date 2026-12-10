"""TCGA-BRCA gene expression (STAR - Counts, GENCODE v36) from the GDC.

Result: ``data/python/parquet/expression.parquet``, in long format with one
row per (file, gene): the file's metadata columns (see
``gdc.FILE_METADATA_SCHEMA``), then the columns of the STAR file. With 1231
files of 60,664 rows each that is about 75 million rows.

Each GDC file (``*.rna_seq.augmented_star_gene_counts.tsv``) is a
tab-separated text file that starts with a comment line, then a header::

    # gene-model: GENCODE v36
    gene_id	gene_name	gene_type	unstranded	stranded_first	...
    N_unmapped			1884156	1884156	1884156
    N_multimapping			5772894	5772894	5772894
    N_noFeature			3331800	41101584	41057602
    N_ambiguous			6974507	1651293	1654961
    ENSG00000000003.15	TSPAN6	protein_coding	4370	2153	2217	56.2216	13.5542	13.0317
    ...

The four ``N_*`` rows are STAR's counters of reads that were not assigned to
a gene. They have no gene name, type, TPM or FPKM (empty fields, which become
nulls). We keep them: later steps can use them for quality control, and they
are easy to drop with ``gene_id.str.starts_with("N_")``.

The three count columns are the read counts for the three possible library
strandedness settings; TPM and the FPKM variants are computed from the
unstranded counts.
"""

import pyarrow as pa
from pyarrow import csv

from dragon_brca import gdc

DATASET = "expression"

FILTERS = {
    "op": "and",
    "content": [
        {"op": "in", "content": {"field": "cases.project.project_id", "value": ["TCGA-BRCA"]}},
        {"op": "in", "content": {"field": "access", "value": ["open"]}},
        {"op": "in", "content": {"field": "state", "value": ["released"]}},
        {"op": "in", "content": {"field": "data_type", "value": ["Gene Expression Quantification"]}},
        {"op": "in", "content": {"field": "analysis.workflow_type", "value": ["STAR - Counts"]}},
    ],
}

# The columns of a STAR file, with their types. Counts are whole numbers below
# 2^31, so int32 is enough. TPM and FPKM are measured values: float64.
STAR_COLUMNS = pa.schema(
    [
        ("gene_id", gdc.DICT_STRING),  # Ensembl ID with version, e.g. ENSG00000000003.15
        ("gene_name", gdc.DICT_STRING),  # null on the N_* rows
        ("gene_type", gdc.DICT_STRING),  # null on the N_* rows
        ("unstranded", pa.int32()),
        ("stranded_first", pa.int32()),
        ("stranded_second", pa.int32()),
        ("tpm_unstranded", pa.float64()),
        ("fpkm_unstranded", pa.float64()),
        ("fpkm_uq_unstranded", pa.float64()),
    ]
)

SCHEMA = pa.schema(list(gdc.FILE_METADATA_SCHEMA) + list(STAR_COLUMNS))


def count_comment_lines(content: bytes) -> int:
    """Number of lines at the start of ``content`` that begin with '#'."""
    count = 0
    for line in content.split(b"\n", maxsplit=10):
        if not line.startswith(b"#"):
            break
        count += 1
    return count


def parse_file(file: dict, content: bytes) -> pa.Table:
    """Parse one STAR gene counts file into the columns of ``SCHEMA``."""
    table = csv.read_csv(
        pa.py_buffer(content),
        # Skip the "# gene-model: ..." line; the next line is the header.
        read_options=csv.ReadOptions(skip_rows=count_comment_lines(content)),
        parse_options=csv.ParseOptions(delimiter="\t"),
        convert_options=csv.ConvertOptions(
            column_types={field.name: field.type for field in STAR_COLUMNS},
            # Only empty fields are missing. The default null markers include
            # "NA" and "NULL", which could be gene names.
            null_values=[""],
            strings_can_be_null=True,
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
