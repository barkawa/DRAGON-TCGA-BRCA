"""Download one dataset or all datasets from the command line.

Run the CLI from the repository root::

    uv run python -m dragon_brca.download all

For another TCGA project, fetch just the two assays. Both the temporary
archives and the final tables use the project ID as a prefix::

    uv run python -m dragon_brca.download assays --project TCGA-UVM

Use ``--connections`` to set GDC download concurrency and ``--limit`` to
download the first N GDC files for testing. Run a limited download in a
disposable checkout::

    uv run python -m dragon_brca.download methylation --connections 16 --limit 8

An existing ``data/python/parquet/<dataset>.parquet`` is reused. Rerunning
the same GDC command after an interruption reuses completed batch archives.
To download a dataset again, remove its Parquet file first.
"""

import argparse
import time

# Set thread limits before the dataset modules load PyArrow.
from dragon_brca.resources import set_thread_limits

set_thread_limits()

from dragon_brca import gdc
from dragon_brca.download import (
    clinical,
    expression,
    methylation,
    probe_annotation,
    subtypes,
    tf_names,
)

# The GDC file datasets take --connections and --limit.
GDC_DATASETS = {
    "methylation": methylation.download,
    "expression": expression.download,
}

# Download the small datasets first so they are available sooner.
SMALL_DATASETS = {
    "clinical": clinical.download,
    "probe_annotation": probe_annotation.download,
    "tf_names": tf_names.download,
    "subtypes": subtypes.download,
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m dragon_brca.download",
        description="Download external datasets into data/python/parquet/<dataset>.parquet.",
    )
    parser.add_argument(
        "dataset",
        choices=["all", "assays", *SMALL_DATASETS, *GDC_DATASETS],
        help="dataset to download, or 'assays' for methylation and expression, or 'all'",
    )
    parser.add_argument(
        "--connections",
        type=int,
        default=gdc.DEFAULT_CONNECTIONS,
        help=f"parallel downloads for the GDC datasets (default {gdc.DEFAULT_CONNECTIONS})",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="download the first N GDC files in file_id order for testing",
    )
    parser.add_argument("--project", default="TCGA-BRCA", help="TCGA project ID for assays")
    arguments = parser.parse_args()
    if arguments.project != "TCGA-BRCA" and arguments.dataset not in ("assays", *GDC_DATASETS):
        parser.error("--project only applies to assays, methylation or expression")
    if arguments.limit is not None and arguments.limit < 1:
        parser.error("--limit must be positive")
    return arguments


def main() -> None:
    arguments = parse_arguments()
    if arguments.dataset == "all":
        names = [*SMALL_DATASETS, *GDC_DATASETS]
    elif arguments.dataset == "assays":
        names = list(GDC_DATASETS)
    else:
        names = [arguments.dataset]

    for name in names:
        print(f"== {name}")
        start = time.perf_counter()
        if name in GDC_DATASETS:
            GDC_DATASETS[name](
                connections=arguments.connections, limit=arguments.limit, project=arguments.project
            )
        else:
            SMALL_DATASETS[name]()
        print(f"== {name} done in {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
