"""Demographic data of all TCGA-BRCA cases (patients) from the GDC.

One ``POST /cases`` query (paged) with ``expand=demographic`` returns, for
every case, its IDs and a nested ``demographic`` record::

    {"case_id": "001cef41-...", "submitter_id": "TCGA-E2-A1IU",
     "demographic": {"sex_at_birth": "female", "race": "white",
                     "vital_status": "Alive", "age_at_index": 60, ...}}

Result: ``data/python/parquet/clinical.parquet``, one row per case, with
``case_id``, ``submitter_id`` and the demographic fields as flat columns.
The R pipeline (``5.getClinicalData.R``) kept only female cases; we keep all
of them and leave the selection to the notebook. The assay tables already
carry ``sex_at_birth``, so steps A2 and B do not need this table; it is kept
for postprocessing.

Not every case has every field (one case has no demographic record at all),
so the schema is fixed here instead of being guessed from the records; a
missing field becomes null.
"""

import pyarrow as pa

from dragon_brca import gdc, paths
from dragon_brca.download import common

DATASET = "clinical"

FILTERS = {"op": "in", "content": {"field": "project.project_id", "value": ["TCGA-BRCA"]}}

# The demographic fields we keep, with their types. Left out are the GDC's
# bookkeeping fields (demographic_id, its submitter_id, state, created and
# updated timestamps).
DEMOGRAPHIC_COLUMNS = pa.schema(
    [
        ("sex_at_birth", pa.string()),
        ("race", pa.string()),
        ("ethnicity", pa.string()),
        ("vital_status", pa.string()),  # Alive / Dead
        ("age_at_index", pa.int32()),  # age in years at the index date (usually diagnosis)
        ("days_to_birth", pa.int32()),  # birth relative to the index date, so negative
        ("days_to_death", pa.int32()),  # from the index date; only for deceased cases
        ("year_of_birth", pa.int32()),
        ("year_of_death", pa.int32()),
        ("age_is_obfuscated", pa.bool_()),  # True if the age was capped for privacy
        ("country_of_residence_at_enrollment", pa.string()),
    ]
)

SCHEMA = pa.schema([("case_id", pa.string()), ("submitter_id", pa.string())] + list(DEMOGRAPHIC_COLUMNS))


def flatten_case(case: dict) -> dict:
    """One case record from the GDC as a flat row (a dict of column -> value)."""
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

    # The GDC cannot sort cases by "id", so we sort by case_id to make the
    # pages stable.
    cases = gdc.query("cases", FILTERS, ["case_id", "submitter_id"], sort="case_id:asc", expand=["demographic"])
    table = pa.Table.from_pylist([flatten_case(case) for case in cases], schema=SCHEMA)
    metadata = {
        "source_url": f"{gdc.GDC_API}/cases",
        "gdc_data_release": gdc.data_release(),
        "download_date": common.today(),
    }
    common.write_table(table, DATASET, metadata)
