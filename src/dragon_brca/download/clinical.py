"""Demographics for TCGA-BRCA cases from the GDC.

A paginated ``POST /cases`` query with ``expand=demographic`` returns the case
IDs and a nested demographic record for each patient::

    {"case_id": "001cef41-...", "submitter_id": "TCGA-E2-A1IU",
     "demographic": {"sex_at_birth": "female", "race": "white",
                     "vital_status": "Alive", "age_at_index": 60, ...}}

The output, ``data/python/parquet/clinical.parquet``, has one row per case.
The fixed schema flattens the demographic fields into columns and stores
missing fields as nulls. The R script ``5.getClinicalData.R`` selected female
cases. The Python notebook makes that selection using the assay metadata
and keeps this demographics table available for postprocessing."""

import pyarrow as pa

from dragon_brca import gdc, paths
from dragon_brca.download import common

DATASET = "clinical"

FILTERS = {"op": "in", "content": {"field": "project.project_id", "value": ["TCGA-BRCA"]}}

# Keep demographic fields for postprocessing and omit record bookkeeping.
DEMOGRAPHIC_COLUMNS = pa.schema(
    [
        ("sex_at_birth", pa.string()),
        ("race", pa.string()),
        ("ethnicity", pa.string()),
        ("vital_status", pa.string()),  # Alive / Dead
        ("age_at_index", pa.int32()),  # age in years at the index date (usually diagnosis)
        ("days_to_birth", pa.int32()),  # birth relative to the index date, so negative
        ("days_to_death", pa.int32()),  # from the index date, for deceased cases
        ("year_of_birth", pa.int32()),
        ("year_of_death", pa.int32()),
        ("age_is_obfuscated", pa.bool_()),  # True if the age was capped for privacy
        ("country_of_residence_at_enrollment", pa.string()),
    ]
)

SCHEMA = pa.schema(
    [("case_id", pa.string()), ("submitter_id", pa.string())] + list(DEMOGRAPHIC_COLUMNS)
)


def flatten_case(case: dict) -> dict:
    """Flatten one GDC case record into a row keyed by column name."""
    demographic = case.get("demographic", {})
    row = {"case_id": case["case_id"], "submitter_id": case["submitter_id"]}
    for name in DEMOGRAPHIC_COLUMNS.names:
        row[name] = demographic.get(name)
    return row


def download() -> None:
    """Query the cases and write them as parquet (skipped if present)."""
    parquet_file = paths.parquet_path(DATASET)
    if parquet_file.exists():
        print(f"{parquet_file} exists, nothing to do")
        return

    # Sort by case_id to keep pagination stable on the cases endpoint.
    cases = gdc.query(
        "cases",
        FILTERS,
        ["case_id", "submitter_id"],
        sort="case_id:asc",
        expand=["demographic"],
    )
    table = pa.Table.from_pylist([flatten_case(case) for case in cases], schema=SCHEMA)
    metadata = {
        "source_url": f"{gdc.GDC_API}/cases",
        "gdc_data_release": gdc.data_release(),
        "download_date": common.today(),
    }
    common.write_table(table, DATASET, metadata)
