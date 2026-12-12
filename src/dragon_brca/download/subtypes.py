"""PanCancer Atlas molecular subtypes for TCGA-BRCA, including PAM50.

The R pipeline's ``6.getSubtypes.R`` calls TCGAbiolinks'
``PanCancerAtlas_subtypes()``, which returns ``pancan2018`` from
``R/sysdata.rda``. The Python downloader reads the same object with
``rdata`` and pins the package's GitHub commit for reproducible labels.

``pancan2018`` has one row per sample across cancer types. In BRCA,
``Subtype_mRNA`` holds PAM50 and ``pan.samplesID`` holds the 28-character
aliquot barcode, for example ``TCGA-E2-A158-11A-22R-A12D-07``. The first
16 characters identify the sample, including the sample type
(``-01A`` for primary tumor, ``-11A`` for normal tissue).

The output, ``data/python/parquet/subtypes.parquet``, keeps all columns for
the 1,218 rows with ``cancer.type == "BRCA"``. The notebook derives the
16-character barcode when it joins PAM50 labels to the assay data."""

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
    # rdata warns when it falls back to plain data frames and lists for R
    # classes such as tibbles. That conversion suffices for pancan2018.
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
    fields = [
        (field.name, pa.string() if field.type == pa.large_string() else field.type)
        for field in table.schema
    ]
    schema = pa.schema(fields)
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
