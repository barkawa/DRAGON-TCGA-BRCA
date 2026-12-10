"""Tests of the dataset parsers, on tiny snippets in the real file formats (no network).

The snippets copy the first lines of real files (checked against the live
sources), plus the special cases the parsers must handle: NA betas, the STAR
comment line and N_* counter rows, ;-separated annotation lists, CRLF lines.
"""

import gzip

import pyarrow as pa
import pyarrow.parquet as pq

from dragon_brca import gdc
from dragon_brca.download import clinical, expression, methylation, probe_annotation, tf_names


def file_hit(file_id: str, sex_at_birth: str | None = "female") -> dict:
    """A file hit as ``gdc.query_files`` returns it (only the fields we use)."""
    case = {
        "case_id": f"case-{file_id}",
        "submitter_id": "TCGA-E2-A1LG",
        "samples": [{"submitter_id": "TCGA-E2-A1LG-01A", "sample_type": "Primary Tumor"}],
    }
    if sex_at_birth is not None:
        case["demographic"] = {"sex_at_birth": sex_at_birth}
    return {
        "file_id": file_id,
        "cases": [case],
        "associated_entities": [{"entity_submitter_id": "TCGA-E2-A1LG-01A-21D-A14N-05"}],
    }


# ---------------------------------------------------------------------------
# Methylation
# ---------------------------------------------------------------------------

METHYLATION_SNIPPET = b"cg00000029\t0.103123189972398\ncg00000108\t0.972491584649377\nrs9839873\tNA\n"


def test_methylation_parses_into_schema():
    table = methylation.parse_file(file_hit("f1"), METHYLATION_SNIPPET).cast(methylation.SCHEMA)
    assert table.schema == methylation.SCHEMA
    assert table["probe_id"].to_pylist() == ["cg00000029", "cg00000108", "rs9839873"]
    # Full float64 precision, and NA becomes null.
    assert table["beta"].to_pylist() == [0.103123189972398, 0.972491584649377, None]
    # Every row carries the file's metadata.
    assert table["file_id"].to_pylist() == ["f1"] * 3
    assert table["aliquot_submitter_id"].to_pylist() == ["TCGA-E2-A1LG-01A-21D-A14N-05"] * 3


def test_missing_demographic_gives_null_sex():
    table = methylation.parse_file(file_hit("f1", sex_at_birth=None), METHYLATION_SNIPPET)
    assert table["sex_at_birth"].null_count == 3


def test_methylation_round_trip_through_parquet(tmp_path):
    # Two files with different metadata in one parquet file, as in phase 2:
    # the dictionary columns must survive the round trip.
    path = tmp_path / "methylation.parquet"
    with pq.ParquetWriter(path, methylation.SCHEMA, compression="zstd") as writer:
        for file_id in ["f1", "f2"]:
            writer.write_table(methylation.parse_file(file_hit(file_id), METHYLATION_SNIPPET).cast(methylation.SCHEMA))
    table = pq.read_table(path)
    assert table.schema == methylation.SCHEMA
    assert table["file_id"].to_pylist() == ["f1"] * 3 + ["f2"] * 3


# ---------------------------------------------------------------------------
# Expression
# ---------------------------------------------------------------------------

EXPRESSION_SNIPPET = (
    b"# gene-model: GENCODE v36\n"
    b"gene_id\tgene_name\tgene_type\tunstranded\tstranded_first\tstranded_second\t"
    b"tpm_unstranded\tfpkm_unstranded\tfpkm_uq_unstranded\n"
    b"N_unmapped\t\t\t1884156\t1884156\t1884156\t\t\t\n"
    b"N_multimapping\t\t\t5772894\t5772894\t5772894\t\t\t\n"
    b"N_noFeature\t\t\t3331800\t41101584\t41057602\t\t\t\n"
    b"N_ambiguous\t\t\t6974507\t1651293\t1654961\t\t\t\n"
    b"ENSG00000000003.15\tTSPAN6\tprotein_coding\t4370\t2153\t2217\t56.2216\t13.5542\t13.0317\n"
    b"ENSG00000000005.6\tTNMD\tprotein_coding\t7\t2\t5\t0.2768\t0.0667\t0.0642\n"
)


def test_expression_parses_into_schema():
    table = expression.parse_file(file_hit("f1"), EXPRESSION_SNIPPET).cast(expression.SCHEMA)
    assert table.schema == expression.SCHEMA
    # The comment line is skipped and the header is used; the N_* rows are kept.
    assert table["gene_id"].to_pylist() == [
        "N_unmapped",
        "N_multimapping",
        "N_noFeature",
        "N_ambiguous",
        "ENSG00000000003.15",
        "ENSG00000000005.6",
    ]
    # N_* rows: null name, type, TPM and FPKM, but real counts.
    assert table["gene_name"].to_pylist() == [None] * 4 + ["TSPAN6", "TNMD"]
    assert table["tpm_unstranded"].to_pylist() == [None] * 4 + [56.2216, 0.2768]
    assert table["stranded_first"].to_pylist()[2] == 41101584
    assert table["sample_type"].to_pylist() == ["Primary Tumor"] * 6


def test_expression_keeps_gene_named_na():
    # "NA" must stay a gene name, not become null (only empty fields are null).
    snippet = EXPRESSION_SNIPPET + b"ENSG00000999999.1\tNA\tlncRNA\t1\t1\t1\t0.1\t0.1\t0.1\n"
    table = expression.parse_file(file_hit("f1"), snippet)
    assert table["gene_name"].to_pylist()[-1] == "NA"


def test_count_comment_lines():
    assert expression.count_comment_lines(b"# a\n# b\nheader\n") == 2
    assert expression.count_comment_lines(b"header\n") == 0


# ---------------------------------------------------------------------------
# Small datasets
# ---------------------------------------------------------------------------

PROBE_ANNOTATION_SNIPPET = (
    b"CpG_chrm\tCpG_beg\tCpG_end\tprobe_strand\tprobeID\tgenesUniq\tgeneNames\ttranscriptTypes\t"
    b"transcriptIDs\tdistToTSS\tCGI\tCGIposition\n"
    b"chr1\t18826\t18828\t-\tcg14008030\tMIR6859-1;WASH7P\tMIR6859-1;WASH7P\t"
    b"miRNA;unprocessed_pseudogene\tENST00000619216.1;ENST00000488147.1\t-1390;10744\tNA\tNA\n"
    b"NA\tNA\tNA\t*\tcg22940546\tNA\tNA\tNA\tNA\tNA\tNA\tNA\n"
)


def test_probe_annotation_splits_list_columns():
    table = probe_annotation.parse(PROBE_ANNOTATION_SNIPPET)
    assert table.schema.field("distToTSS").type == pa.list_(pa.int32())
    assert table.schema.field("geneNames").type == pa.list_(pa.string())
    first, unmapped = table.to_pylist()
    assert first["geneNames"] == ["MIR6859-1", "WASH7P"]
    assert first["distToTSS"] == [-1390, 10744]
    assert first["CGI"] is None
    # A probe that does not map to hg38: nulls everywhere except ID and strand.
    assert unmapped["probeID"] == "cg22940546"
    assert unmapped["CpG_beg"] is None
    assert unmapped["distToTSS"] is None


def test_probe_annotation_snippet_survives_gzip():
    # download() decompresses the gz file before parsing.
    table = probe_annotation.parse(gzip.decompress(gzip.compress(PROBE_ANNOTATION_SNIPPET)))
    assert table.num_rows == 2


def test_tf_names_strips_crlf():
    table = tf_names.parse(b"AC008770.3\r\nAC023509.3\r\nZNF91\r\n")
    assert table["tf_name"].to_pylist() == ["AC008770.3", "AC023509.3", "ZNF91"]


def test_clinical_flattens_cases():
    cases = [
        {
            "case_id": "c1",
            "submitter_id": "TCGA-E2-A1IU",
            "demographic": {"sex_at_birth": "female", "age_at_index": 60, "state": "released"},
        },
        {"case_id": "c2", "submitter_id": "TCGA-XX-0000"},  # no demographic record
    ]
    table = pa.Table.from_pylist([clinical.flatten_case(case) for case in cases], schema=clinical.SCHEMA)
    assert table.column_names == clinical.SCHEMA.names  # bookkeeping fields such as "state" are dropped
    assert table["age_at_index"].to_pylist() == [60, None]
    assert table["sex_at_birth"].to_pylist() == ["female", None]


def test_file_metadata_flattens_hit():
    assert gdc.file_metadata(file_hit("f1")) == {
        "file_id": "f1",
        "case_id": "case-f1",
        "case_submitter_id": "TCGA-E2-A1LG",
        "sample_submitter_id": "TCGA-E2-A1LG-01A",
        "sample_type": "Primary Tumor",
        "aliquot_submitter_id": "TCGA-E2-A1LG-01A-21D-A14N-05",
        "sex_at_birth": "female",
    }
