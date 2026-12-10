"""PanCancer Atlas molecular subtypes of the TCGA-BRCA samples (incl. PAM50).

The table comes from TCGAbiolinks: its function ``PanCancerAtlas_subtypes()``
returns the object ``pancan2018`` stored in the package's ``R/sysdata.rda``.
We download that file from GitHub at a fixed commit (the same one that
``exploration/tools/get_brca_subtypes.R`` uses), so the result does not change
when the package changes, and read it with the ``rdata`` package, without R.

``pancan2018`` has one row per TCGA sample of all cancer types, with the
columns ``pan.samplesID``, ``cancer.type`` and one column per subtype
classification (``Subtype_mRNA`` holds PAM50 for BRCA). For BRCA,
``pan.samplesID`` is the full 28-character aliquot barcode, for example
``TCGA-E2-A158-11A-22R-A12D-07``; its first 16 characters are the sample
(``-01A`` tumor, ``-11A`` normal tissue, which is also classified). We keep
all columns and the rows with ``cancer.type == "BRCA"`` (1218 rows).
Derived columns, such as the 16-character ``shortID`` the R scripts add, are
left to the notebook.

Result: ``data/python/parquet/subtypes.parquet``.
"""

import warnings

import pyarrow as pa
import rdata

from dragon_brca import paths
from dragon_brca.download import common
from dragon_brca.http import download_file

DATASET = "subtypes"

TCGABIOLINKS_COMMIT = "f43e902d183671b165ff1eec94271c7e9b9719c9"
URL = f"https://raw.githubusercontent.com/BioinformaticsFMRP/TCGAbiolinks/{TCGABIOLINKS_COMMIT}/R/sysdata.rda"

OBJECT_NAME = "pancan2018"


def parse(rda_file) -> pa.Table:
    """Read ``pancan2018`` from the ``.rda`` file and keep the BRCA rows."""
    # sysdata.rda holds many objects with R classes (tibbles, readr column
    # specs) that rdata has no special converter for. It falls back to plain
    # data frames and lists and warns for every class; the warnings are
    # harmless here, so we silence them.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        objects = rdata.read_rda(rda_file)

    pancan = objects[OBJECT_NAME]  # a pandas DataFrame
    brca = pancan[pancan["cancer.type"] == "BRCA"]
    # The row names of the R data frame (1, 2, ...) carry no information.
    table = pa.Table.from_pandas(brca, preserve_index=False)

    # pandas hands its text columns to PyArrow as large_string (64-bit
    # offsets, for huge columns). Plain string is enough here and matches the
    # other parquet files.
    schema = pa.schema(
        [(field.name, pa.string() if field.type == pa.large_string() else field.type) for field in table.schema]
    )
    return table.cast(schema)


def download() -> None:
    """Download sysdata.rda and write the BRCA subtypes as parquet (skipped if present)."""
    parquet_file = paths.parquet_path(DATASET)
    if parquet_file.exists():
        print(f"{parquet_file} exists, nothing to do")
        return

    dest = download_file(URL, paths.downloads_dir(DATASET) / "sysdata.rda")
    table = parse(dest)
    metadata = {
        "source_url": URL,
        "source_object": OBJECT_NAME,
        "download_date": common.today(),
    }
    common.write_table(table, DATASET, metadata)
    common.remove_downloads(DATASET)
